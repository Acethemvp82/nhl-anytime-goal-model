import streamlit as st
import pandas as pd
import numpy as np
import hashlib
import logging
import requests
import base64
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from email.utils import parsedate_to_datetime
from datetime import datetime
from zoneinfo import ZoneInfo
st.set_page_config(
    page_title="NHL Anytime Goal Model",
    page_icon="🏒",
    layout="wide"
)

st.markdown("""<style>
.block-container {padding-top: 2rem}
h1 {letter-spacing: -1px}
[data-testid="stMetric"] {background: #172236; padding: 16px; border-radius: 12px}
div[data-testid="stCaptionContainer"] {color: #a9b8cc}
.stTabs [role="tab"][aria-selected="true"] {color: #bfdbfe}
</style>""", unsafe_allow_html=True)

st.title("🏒 NHL Anytime Goal Scorer Model")
st.caption("Goal Threat • Goal Match • Goalie Match • Final Anytime")

def style_board_navy(value):
    """First Basket navy background for non-score cells; keep score colors intact."""
    return "background-color: #0b1120; color: #eef4fa; font-weight: 500"


def style_board_score(value):
    """Classic high-contrast red/orange/yellow/green score bands."""
    if pd.isna(value):
        return "color: #94a3b8"
    if value >= 70:
        return "background-color: #00c853; color: #101010; font-weight: bold"
    if value >= 60:
        return "background-color: #76d937; color: #101010; font-weight: bold"
    if value >= 50:
        return "background-color: #ffd600; color: #101010; font-weight: bold"
    if value >= 40:
        return "background-color: #ff9100; color: #101010; font-weight: bold"
    return "background-color: #e53935; color: white; font-weight: bold"


def style_board_tier(value):
    palette = {
        "ELITE": ("#00c853", "#101010"),
        "STRONG": ("#76d937", "#101010"),
        "GOOD": ("#ffd600", "#101010"),
        "LEAN": ("#ff9100", "#101010"),
        "PASS": ("#e53935", "#ffffff"),
    }
    background, color = palette.get(str(value), palette["PASS"])
    return f"background-color: {background}; color: {color}; font-weight: bold"


@st.cache_data(ttl=1800, show_spinner=False)
def run_goal_monte_carlo(records, slate_date, simulations=10000):
    """Experimental shots-to-goals simulation; independent of board rankings."""
    if isinstance(simulations, bool) or not isinstance(simulations, int) or not 1 <= simulations <= 100_000:
        raise ValueError("simulations must be an integer between 1 and 100,000")
    results = []
    for item in records:
        (player_id, player, team, overall_rank, team_rank, hammer,
         goals, shots, gp, season_spg, recent_spg, opp_ga, goalie_match,
         goal_match, goal_threat, final_anytime, lineup_status, shot_trend) = item
        def finite_number(value):
            try:
                number = float(value)
                return number if np.isfinite(number) else None
            except (TypeError, ValueError, OverflowError):
                return None

        gp, goals, shots, season_spg = map(finite_number, (gp, goals, shots, season_spg))
        recent_spg = finite_number(recent_spg)
        recent_spg = recent_spg if recent_spg is not None and recent_spg >= 0 else np.nan
        result = {
            "Overall Rank": overall_rank, "Team Rank": team_rank,
            "Player": player, "Team": team, "Hammer": hammer,
            "Longshot": "", "Sim Goal %": np.nan, "Sim Avg Goals": np.nan,
            "Goal Match": goal_match, "Goal Threat": goal_threat,
            "Final Anytime": final_anytime, "Goalie Match": goalie_match,
            "Lineup Status": lineup_status,
            "Sim Status": "Insufficient data", "Sim Trials": simulations,
        }
        if (any(value is None for value in (gp, goals, shots, season_spg))
                or gp < 5 or shots < 10 or goals < 0 or goals > shots or season_spg < 0):
            results.append(result)
            continue
        # Each player's random stream stays fixed when other rows move or disappear.
        identity = f"{slate_date}|{player_id}|{team}|{simulations}"
        seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        # Shrink small samples toward a conservative 10% shot conversion baseline.
        shot_conversion = np.clip((goals + 3.0) / (shots + 30.0), 0.02, 0.30)
        volume = season_spg if not np.isfinite(recent_spg) else 0.65 * season_spg + 0.35 * max(0, recent_spg)
        # Moderate opponent/goalie modifiers to avoid treating heuristic scores as probabilities.
        opp_ga = finite_number(opp_ga) or 0
        goalie_value = finite_number(goalie_match)
        goalie_value = 50 if goalie_value is None else goalie_value
        defense_factor = np.clip(opp_ga / 3.0, 0.85, 1.15) if opp_ga > 0 else 1.0
        goalie_factor = np.clip(1.0 + (goalie_value - 50) / 250.0, 0.8, 1.2)
        shot_lambda = np.clip(volume * defense_factor, 0, 12)
        shots_simulated = rng.poisson(shot_lambda, size=simulations)
        goals_simulated = rng.binomial(shots_simulated, np.clip(shot_conversion * goalie_factor, 0.01, 0.4))
        hit_rate = float(np.mean(goals_simulated >= 1))
        longshot = (
            pd.notna(team_rank) and float(team_rank) >= 6
            and float(goal_match or 0) >= 55 and goalie_value >= 45
            and np.isfinite(recent_spg) and recent_spg >= 2
            and pd.notna(shot_trend) and float(shot_trend) > 0
        )
        result.update({
            "Longshot": "💎" if longshot else "",
            "Sim Goal %": round(hit_rate * 100, 1),
            "Sim Avg Goals": round(float(np.mean(goals_simulated)), 2),
            "Sim Status": "Ready" if np.isfinite(recent_spg) else "Season shots fallback",
        })
        results.append(result)
    return pd.DataFrame(results)


def skater_position(*codes):
    labels = {"L": "LW", "R": "RW", "LW": "LW", "RW": "RW", "C": "C", "D": "D"}
    for code in codes:
        label = labels.get(str(code).strip().upper())
        if label:
            return label
    return "—"


def add_pregame_qualifiers(frame):
    """Preserve recorded flags; derive only for legacy snapshots with sufficient fields."""
    view = frame.copy()
    if "Pos" not in view:
        view["Pos"] = view["Position"].map(skater_position) if "Position" in view else "—"
    required = {"Team Rank", "Final Anytime", "Goal Match", "Goalie Match", "L5 S/GP", "Shot Trend"}
    if "Hammer" not in view:
        view["Hammer"] = ""
    if "Longshot" not in view:
        view["Longshot"] = ""
    if not required.issubset(view.columns):
        return view
    def metric(name):
        return pd.to_numeric(view[name], errors="coerce")
    hammer = (
        (metric("Team Rank") <= 3) & (metric("Final Anytime") >= 65)
        & (metric("Goal Match") >= 60) & (metric("Goalie Match") >= 45)
        & (metric("L5 S/GP") >= 2)
    ).fillna(False)
    diamond = (
        (metric("Team Rank") >= 6) & (metric("Goal Match") >= 55)
        & (metric("Goalie Match") >= 45) & (metric("L5 S/GP") >= 2)
        & (metric("Shot Trend") > 0)
    ).fillna(False)
    # Existing snapshot labels take precedence over recomputation.
    view["Hammer"] = view["Hammer"].fillna("").astype(str).where(
        view["Hammer"].fillna("").astype(str).str.len() > 0,
        hammer.map({True: "🔨", False: ""}),
    )
    view["Longshot"] = view["Longshot"].fillna("").astype(str).where(
        view["Longshot"].fillna("").astype(str).str.len() > 0,
        diamond.map({True: "💎", False: ""}),
    )
    return view


def render_qualifier_performance(scored):
    """Hit rates are per eligible completed-game player appearance, not betting ROI."""
    if scored.empty:
        return
    st.markdown("**🔨 Hammer / 💎 Longshot Performance**")
    categories = [
        ("🔨 Hammer", scored["Hammer"].eq("🔨")),
        ("💎 Longshot", scored["Longshot"].eq("💎")),
        ("Team #1–3", pd.to_numeric(scored["Team Rank"], errors="coerce").between(1, 3)),
        ("Team #6+", pd.to_numeric(scored["Team Rank"], errors="coerce") >= 6),
    ]
    rows = []
    for name, mask in categories:
        subset = scored.loc[mask]
        rows.append({
            "Category": name, "Selections": len(subset),
            "Scored": int(subset["Scored"].sum()),
            "Missed": int((~subset["Scored"]).sum()),
            "Hit Rate": round(100 * subset["Scored"].mean(), 1) if len(subset) else None,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Completed games only. Categories overlap; no odds or ROI are inferred.")


def nhl_request(url, timeout):
    """Reserve capacity alongside background player jobs across all sessions."""
    feed = player_feed("paced-v3")
    deadline = time.monotonic() + 10
    while True:
        with feed.lock:
            now = time.monotonic()
            delay = max(feed.cooldown, feed.next_request) - now
            if delay <= 0:
                feed.next_request = now + 0.35
                break
            if now + delay > deadline:
                raise requests.RequestException("NHL rate limit cooldown")
        time.sleep(delay)
    response = requests.get(url, timeout=timeout)
    if response.status_code == 429:
        retry = response.headers.get("Retry-After", "")
        try:
            seconds = int(retry) if retry.isdigit() else parsedate_to_datetime(retry).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            seconds = 30
        with feed.lock:
            feed.cooldown = max(feed.cooldown, time.monotonic() + max(3, seconds))
    response.raise_for_status()
    return response


@st.cache_data(ttl=300, show_spinner=False)
def get_nhl_schedule():
    return nhl_request("https://api-web.nhle.com/v1/schedule/now", 12).json()


@st.cache_data(ttl=21600, show_spinner=False)
def get_team_roster(team, season_id=None):
    roster = nhl_request(f"https://api-web.nhle.com/v1/roster/{team}/current", 10).json()
    if not (roster.get("forwards") or roster.get("defensemen")):
        raise ValueError("Empty NHL roster")
    return roster


@st.cache_data(ttl=3600, show_spinner=False)
def get_recent_opponent_defense(team, season_id, before_date):
    """Completed regular-season team games strictly before the selected slate."""
    url = f"https://api-web.nhle.com/v1/club-schedule-season/{team}/{season_id}"
    try:
        response = nhl_request(url, timeout=12)
        response.raise_for_status()
        games = response.json().get("games", [])
    except (requests.RequestException, ValueError, AttributeError):
        return None
    allowed = []
    for game in games:
        if (str(game.get("gameDate", "")) >= str(before_date)
                or game.get("gameType") != 2
                or str(game.get("gameState", "")).upper() not in ("OFF", "FINAL")):
            continue
        home = game.get("homeTeam") or {}
        away = game.get("awayTeam") or {}
        home_code = (home.get("abbrev") or "").upper()
        away_code = (away.get("abbrev") or "").upper()
        if team.upper() == home_code:
            conceded = away.get("score")
        elif team.upper() == away_code:
            conceded = home.get("score")
        else:
            continue
        if isinstance(conceded, (int, float)) and conceded >= 0:
            allowed.append((str(game["gameDate"]), float(conceded)))
    allowed.sort(key=lambda x: x[0], reverse=True)
    if not allowed:
        return None
    last_ten = allowed[:10]
    return {"L10 Opp GA/GP": round(sum(x[1] for x in last_ten) / len(last_ten), 2),
            "L10 Opp Games": len(last_ten)}


@st.cache_data(ttl=120, show_spinner=False)
def fetch_boxscore(game_id):
    url = f"https://api-web.nhle.com/v1/gamecenter/{game_id}/boxscore"
    box = nhl_request(url, 10).json()
    if not isinstance(box, dict) or not box.get("awayTeam") or not box.get("homeTeam"):
        raise ValueError("Invalid GameCenter teams")
    return box


def read_boxscore(game_id):
    try:
        box = fetch_boxscore(int(game_id))
        if not isinstance(box, dict) or box.get("id", int(game_id)) != int(game_id):
            return {}, "Invalid response"
        stats = box.get("playerByGameStats") or {}
        for side in ("awayTeam", "homeTeam"):
            if not box.get(side, {}).get("abbrev"):
                return {}, "Invalid team data"
            group = stats.get(side, {})
            for key in ("forwards", "defense", "goalies"):
                players = group.get(key, [])
                if not isinstance(players, list) or any(not isinstance(p, dict) or not p.get("playerId") for p in players):
                    return {}, "Invalid player data"
        return box, ""
    except requests.RequestException as exc:
        code = getattr(exc.response, "status_code", None)
        if code and code >= 400:
            return {}, f"HTTP {code}"
        return {}, "Rate limit" if "cooldown" in str(exc) else "Request failed"
    except (ValueError, TypeError, AttributeError):
        return {}, "Invalid response"


def game_skaters(box, team):
    """Return unique GameCenter skaters for one team, excluding goalies."""
    for side in ("awayTeam", "homeTeam"):
        if (box.get(side) or {}).get("abbrev") != team:
            continue
        stats = (box.get("playerByGameStats") or {}).get(side) or {}
        players = {}
        for group in ("forwards", "defense"):
            for p in stats.get(group, []):
                pid = p.get("playerId")
                if isinstance(pid, int) and pid > 0 and p.get("position") != "G":
                    players[pid] = p
        return players
    return {}


@st.cache_data(ttl=900, show_spinner=False)
def previous_game(team, season, before_date):
    data = nhl_request(
        f"https://api-web.nhle.com/v1/club-schedule-season/{team}/{season}", 10
    ).json()
    games = [
        (g["gameDate"], int(g["id"])) for g in data["games"]
        if g.get("gameDate") and g["gameDate"] < before_date
        and g.get("gameType") == 2 and g.get("gameState") in {"OFF", "FINAL", "FINAL_OT", "FINAL_SO"}
        and team in {(g.get(side) or {}).get("abbrev") for side in ("awayTeam", "homeTeam")}
    ]
    return max(games, default=None)


@st.cache_data(ttl=86400, show_spinner=False)
def completed_box(game_id):
    box, error = read_boxscore(game_id)
    if error or box.get("gameState") not in {"OFF", "FINAL", "FINAL_OT", "FINAL_SO"}:
        raise ValueError("Previous game not verified")
    return box


def select_lineup(team, roster, box, pregame, season, date):
    current = {p["id"]: p for group in ("forwards", "defensemen")
               for p in roster.get(group, []) if p.get("id") and p.get("positionCode") != "G"}
    listed = game_skaters(box, team)
    if len(listed) > 18:
        return [], "Check oversized GameCenter list"
    if listed:
        players = []
        for pid, p in listed.items():
            row = dict(current.get(pid) or p, id=pid)
            row["positionCode"] = p.get("position") or row.get("positionCode")
            players.append(row)
        return players, "Dressed (GameCenter)"
    if not pregame or not current:
        return [], "Awaiting GameCenter"
    try:
        prior = previous_game(team, season, date)
        if prior:
            prior_date, gid = prior
            last = game_skaters(completed_box(gid), team)
            if 0 < len(last) <= 18:
                players = [p for pid, p in current.items() if pid in last]
                if players:
                    return players, f"Projected · {prior_date}"
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        pass
    return [], "Awaiting verified lineup"


def before_puck_drop(status, box, start):
    return (status in {"FUT", "PRE"} and box.get("gameState", status) in {"FUT", "PRE"}
            and pd.notna(start) and pd.Timestamp.now(tz="UTC") < start)


def verified_lineup(feed, gid, team, box, state):
    # Keep only complete, game-specific skater lists. Never reuse old goals or clocks.
    key = (int(gid), team)
    rows = game_skaters(box, team)
    live = {"LIVE", "CRIT", "FINAL", "OFF", "FINAL_OT", "FINAL_SO"}
    actual = box.get("gameState") in live
    with feed.lock:
        if len(rows) == 18:
            feed.lineups[key] = (actual, rows)
            feed.lineups.move_to_end(key)
            if len(feed.lineups) > 256:
                feed.lineups.popitem(last=False)
        prior = feed.lineups.get(key)
    if rows or not prior or (state in live and not prior[0]):
        return box, False
    return {"awayTeam": {"abbrev": team}, "playerByGameStats": {
        "awayTeam": {"forwards": list(prior[1].values())}
    }}, True


def get_game_data(game_id):
    return read_boxscore(game_id)[0]


@st.cache_data(ttl=1800, show_spinner=False)
def get_club_data(team, season, day):
    """A single club request keeps season scoring available during player API outages."""
    response = nhl_request(
        f"https://api-web.nhle.com/v1/club-stats/{team}/{season}/2", timeout=(3, 8)
    )
    response.raise_for_status()
    payload = response.json()
    if str(payload.get("season")) != season or str(payload.get("gameType")) != "2":
        raise ValueError("Unexpected club season")
    return {str(g["playerId"]): g for g in (payload.get("goalies") or []) if isinstance(g, dict) and g.get("playerId")}, {
        row["playerId"]: row for row in payload["skaters"]
        if row.get("playerId") and (row.get("gamesPlayed") or 0) > 0
        and row.get("goals") is not None and row.get("shots") is not None
    }


def club_player_stats(row, season_id):
    if not row:
        return None
    return {**row, "featuredStats": {
        "season": season_id, "regularSeason": {"subSeason": dict(row)}
    }}


class PlayerFeed:
    """Share a bounded worker pool, successful responses and cooldown across sessions."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.priority = ThreadPoolExecutor(max_workers=1)
        self.jobs = OrderedDict()
        self.lock = Lock()
        self.responses = OrderedDict()
        self.next_request = 0
        self.cooldown = 0
        self.lineups = OrderedDict()
        self.pause_players_until = 0

    def submit(self, player_id, season, slate, today, row):
        # Share work between page refreshes. Invalidate results when club totals change.
        key = (player_id, season, slate, today, (row or {}).get("gamesPlayed"),
               (row or {}).get("goals"), (row or {}).get("shots"))
        with self.lock:
            now = time.monotonic()
            if key in self.jobs:
                started, job = self.jobs[key]
                if not job.done() or now - started < 21600:
                    self.jobs.move_to_end(key)
                    return job
            pool = self.pool if row else self.priority
            job = pool.submit(self.load, player_id, season, slate, today, row)
            self.jobs[key] = (now, job)
            if len(self.jobs) > 3000:
                self.jobs.popitem(last=False)
            return job

    def retry_incomplete(self):
        with self.lock:
            for key, (_, job) in list(self.jobs.items()):
                if job.done() and (job.exception() or job.result()[1] is None):
                    del self.jobs[key]

    def fetch(self, path, day):
        key = (path, day)
        # Allow normal Retry-After windows to expire without abandoning the queue.
        for attempt in range(3):
            while True:
                with self.lock:
                    now = time.monotonic()
                    cached = self.responses.get(key)
                    if cached and cached[0] > now:
                        self.responses.move_to_end(key)
                        return cached[1]
                    delay = max(self.cooldown, self.next_request, self.pause_players_until) - now
                    if delay <= 0:
                        self.next_request = now + 0.75
                        break
                time.sleep(delay)
            try:
                response = requests.get(f"https://api-web.nhle.com/v1/player/{path}", timeout=(3, 6))
                if response.status_code == 429:
                    retry = response.headers.get("Retry-After", "")
                    try:
                        seconds = int(retry) if retry.isdigit() else parsedate_to_datetime(retry).timestamp() - time.time()
                    except (ValueError, TypeError, OverflowError):
                        seconds = 30
                    with self.lock:
                        self.cooldown = max(self.cooldown, time.monotonic() + max(2, seconds))
                    continue
                if 400 <= response.status_code < 500:
                    return None
                response.raise_for_status()
                data = response.json()
                if "/game-log/" in path:
                    data = data.get("gameLog") if isinstance(data, dict) else None
                    if not isinstance(data, list):
                        return None
                elif not isinstance(data, dict) or not data.get("featuredStats"):
                    return None
                with self.lock:
                    self.responses[key] = (time.monotonic() + 21600, data)
                    self.responses.move_to_end(key)
                    if len(self.responses) > 3000:
                        self.responses.popitem(last=False)
                return data
            except (requests.RequestException, ValueError):
                if attempt == 0:
                    time.sleep(0.5)
        return None

    def load(self, player_id, season_id, before_date, day, club_row):
        if club_row:
            stats = club_player_stats(club_row, season_id)
        else:
            stats = self.fetch(f"{player_id}/landing", day)
            if not stats:
                return None, None
        try:
            logs = self.fetch(f"{player_id}/game-log/{season_id}/2", day)
            if logs is None:
                return stats, None
            if club_row and len(logs) >= club_row["gamesPlayed"]:
                # Club totals can omit an earlier team after a trade.
                totals = stats["featuredStats"]["regularSeason"]["subSeason"]
                if len(logs) == club_row["gamesPlayed"] or len({g.get("teamAbbrev") for g in logs}) > 1:
                    if all(g.get("shots") is not None and g.get("goals") is not None for g in logs):
                        totals["gamesPlayed"] = len(logs)
                        for field in ("goals", "shots", "powerPlayGoals", "powerPlayPoints"):
                            if all(g.get(field) is not None for g in logs):
                                totals[field] = sum(g[field] for g in logs)
            return stats, get_recent_shots(self, player_id, season_id, before_date, day, logs)
        except (TypeError, ValueError, AttributeError, KeyError):
            return stats, None


@st.cache_resource
def player_feed(loader_version):
    """Include the worker interface in the cache key across Streamlit hot reloads."""
    return PlayerFeed()


def expire_incomplete(feed, season, slate, day):
    """Recheck up to eight incomplete records per pass, preserving successful jobs."""
    with feed.lock:
        now = time.monotonic()
        if now < feed.cooldown:
            return
        budget = 8
        for key, (started, job) in list(feed.jobs.items()):
            if key[1:4] != (season, slate, day) or now - started < 600 or not job.done():
                continue
            if not job.cancelled() and not job.exception():
                stats, shots = job.result()
                if stats and shots is not None:
                    continue
            pid = key[0]
            for path in (f"{pid}/game-log/{season}/2", f"{pid}/game-log/{int(season)-10001}/2"):
                feed.responses.pop((path, day), None)
            del feed.jobs[key]
            budget -= 1
            if not budget:
                break


def get_recent_shots(feed, player_id, season_id, before_date, day, current_logs):
    """Use completed regular-season games before the slate, across seasons."""
    logs = []
    seasons = [season_id]
    prior_start = int(season_id[:4]) - 1
    seasons.append(f"{prior_start}{prior_start + 1}")
    for season in seasons:
        season_logs = current_logs if season == season_id else feed.fetch(f"{player_id}/game-log/{season}/2", day)
        if season_logs is None:
            return None
        logs.extend(
            row for row in season_logs
            if str(row.get("gameDate", "")) < str(before_date)
            and row.get("shots") is not None
        )
        if len(logs) >= 10:
            break
    logs.sort(key=lambda row: str(row.get("gameDate", "")), reverse=True)
    if not logs:
        return None
    sample = logs[:10]
    shots = [float(row["shots"]) for row in sample]
    l5 = shots[:5]
    # Goals are a separate research signal. Never treat missing goal
    # fields as zero or infer them from points.
    goal_l5 = [float(row["goals"]) for row in sample[:5]
               if row.get("goals") is not None]
    goal_l10 = [float(row["goals"]) for row in sample
                if row.get("goals") is not None]
    return {
        "L5 S/GP": round(sum(l5) / 5, 2) if len(l5) == 5 else None,
        "L10 S/GP": round(sum(shots) / 10, 2) if len(shots) == 10 else None,
        "Shot Trend": round(sum(l5) / 5 - sum(shots) / 10, 2) if len(shots) == 10 else None,
        "Shot Games": len(shots),
        "L5 Goals": int(sum(goal_l5)) if len(goal_l5) == 5 else None,
        "L10 Goals": int(sum(goal_l10)) if len(goal_l10) == 10 else None,
        "L5 G/GP": round(sum(goal_l5) / 5, 2) if len(goal_l5) == 5 else None,
        "L10 G/GP": round(sum(goal_l10) / 10, 2) if len(goal_l10) == 10 else None,
    }


@st.cache_data(ttl=1800, show_spinner=False)
def standings_defense(as_of, season):
    response = nhl_request(f"https://api-web.nhle.com/v1/standings/{as_of}", timeout=(3, 8))
    response.raise_for_status()
    rates = {}
    for row in response.json()["standings"]:
        if str(row.get("seasonId")) != season or row.get("date", "") > as_of:
            continue
        team = row.get("teamAbbrev", {}).get("default")
        games = row.get("gamesPlayed") or 0
        against = row.get("goalAgainst")
        if team and games > 0 and against is not None and against >= 0:
            rates[team] = round(against / games, 2)
    if not rates:
        raise ValueError("No matching standings")
    return rates


@st.cache_data(ttl=1800, show_spinner=False)
def league_goalie_stats(season):
    response = requests.get("https://api.nhle.com/stats/rest/en/goalie/summary",
        params={"cayenneExp": f"seasonId={season} and gameTypeId=2", "limit": -1},
        timeout=(3, 6))
    response.raise_for_status()
    rows = response.json()["data"]
    return {str(g["playerId"]): g for g in rows if g.get("playerId")
            and str(g.get("seasonId", season)) == str(season)}


def played_goalies(goalies, state):
    if state not in ("LIVE", "CRIT", "FINAL", "OFF"):
        return []
    played = []
    for goalie in goalies:
        parts = str(goalie.get("toi", "")).split(":")
        if len(parts) in (2, 3) and all(p.isdigit() for p in parts) and any(int(p) for p in parts):
            played.append(goalie)
    return played


def goalie_numbers(row, source):
    try:
        games = int(row.get("gamesPlayed") or 0)
        pct = next((row[k] for k in ("savePercentage", "savePct", "savePctg", "savePercentageAll")
                    if row.get(k) is not None), None)
        if pct is None:
            shots = float(row["shotsAgainst"])
            saves = float(row["saves"]) if row.get("saves") is not None else shots - float(row["goalsAgainst"])
            pct = saves / shots
        pct = float(str(pct).rstrip("%"))
        if pct > 1:
            pct /= 100
        if games < 1 or not 0.5 <= pct <= 1:
            return None
        return {"SV%": pct, "GP": games, "GAA": row.get("goalsAgainstAverage") or 0,
                "Source": source}
    except (TypeError, ValueError, KeyError, ZeroDivisionError, OverflowError):
        return None


def goalie_season_numbers(player_id, season, club, summaries):
    pid = str(player_id)
    current = goalie_numbers(club.get(pid, {}), "Current season SV%")
    if current:
        return current
    for year, label in [(int(season), "Current season SV%"), (int(season)-10001, "Prior season SV%")]:
        if year not in summaries:
            try:
                summaries[year] = league_goalie_stats(year)
            except (requests.RequestException, ValueError, AttributeError, KeyError, TypeError):
                summaries[year] = {}
        result = goalie_numbers(summaries[year].get(pid, {}), label)
        if result:
            return result
    return None


def snapshot_is_pregame(schedule, game_ids, now):
    games_by_id = {
        game.get("id"): game
        for week in schedule.get("gameWeek", [])
        for game in week.get("games", [])
    }
    if not game_ids:
        return False
    for game_id in game_ids:
        game = games_by_id.get(game_id, {})
        if str(game.get("gameState", "")).upper() not in {"FUT", "PRE"}:
            return False
        try:
            start = datetime.fromisoformat(game["startTimeUTC"].replace("Z", "+00:00"))
            if start.tzinfo is None or now >= start:
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True

game_starts = {}
games = []
try:
    schedule_data = get_nhl_schedule()
    
    for week in schedule_data.get("gameWeek", []):   
        game_date = week.get("date", "")
        
        for game in week.get("games", []):
            away = game.get("awayTeam", {}).get("abbrev", "TBD")
            home = game.get("homeTeam", {}).get("abbrev", "TBD")
            start_time_utc = game.get("startTimeUTC", "")
            game_starts[game.get("id")] = pd.to_datetime(start_time_utc, utc=True, errors="coerce")
            if start_time_utc:
                start_dt = pd.to_datetime(start_time_utc, utc=True).tz_convert(ZoneInfo("America/New_York"))
                start_time = start_dt.strftime("%-I:%M %p")
            else:
                start_time = "TBD"
            games.append({
                "Game_ID": game.get("id"),
                "Date": game_date,
                "Away": away,
                "Home": home,
                "Time": start_time,
                "Status": game.get("gameState", "")
            })
except (requests.RequestException, ValueError) as e:
    st.error(f"Could not load NHL schedule: {e}")
                

if games:
    schedule_df = pd.DataFrame(games)

    available_dates = sorted(schedule_df["Date"].unique())
    today_str = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")

    default_index = (
        available_dates.index(today_str)
        if today_str in available_dates
        else len(available_dates) - 1
    )
    selected_date = st.selectbox(
    "📅 Select Game Date",
    available_dates,
    index=default_index
        )

    feed = player_feed("paced-v3")
    st.button(
        "Refresh lineups",
        help="Recheck failed games and reuse successful checks for up to two minutes.",
        key="nhl_refresh_lineups",
    )

    daily_schedule = schedule_df[
            schedule_df["Date"] == selected_date
        ].copy()

    st.subheader(f"🏒 NHL Schedule — {selected_date}")
    st.dataframe(
            daily_schedule.drop(columns=["Game_ID"]),
            use_container_width=True,
            hide_index=True
        )
    slate_teams = sorted(
    set(daily_schedule["Away"].tolist() + daily_schedule["Home"].tolist())
    )
    opponent_map = {}
    game_id_map = {} 
    game_time_map = {}
    for _, game in daily_schedule.iterrows():
            away_team = game["Away"]
            home_team = game["Home"]
            game_id_map[away_team] = game["Game_ID"]
            game_id_map[home_team] = game["Game_ID"]
            game_time_map[away_team] = game["Time"]
            game_time_map[home_team] = game["Time"]
            opponent_map[away_team] = home_team
            opponent_map[home_team] = away_team
            # Opponent goals-against per game
    opp_ga_map = {}


    boxscores_by_id = {}
    goalie_map = {}
    club_goalies = {}
    league_goalies = {}
    season_start_roster = int(selected_date[:4]) - (int(selected_date[5:7]) < 7)
    season_id_roster = f"{season_start_roster}{season_start_roster + 1}"
    skaters = []
    finished = {"OFF", "FINAL", "FINAL_OT", "FINAL_SO"}
    done_games = set(daily_schedule.loc[daily_schedule["Status"].isin(finished), "Game_ID"])
    active = [team for team in slate_teams if game_id_map[team] not in done_games]
    ended = [team for team in slate_teams if game_id_map[team] in done_games]
    pending = []
    active_pending = []
    # Use the last completed day so results on this slate cannot change opponent rates.
    cutoff = min(today_str, str((pd.Timestamp(selected_date) - pd.Timedelta(days=1)).date()))
    for as_of in (cutoff, str((pd.Timestamp(cutoff) - pd.Timedelta(days=1)).date())):
        try:
            rates = standings_defense(as_of, season_id_roster)
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
            continue
        for team, rate in rates.items():
            opp_ga_map.setdefault(team, rate)
        if all(team in opp_ga_map for team in slate_teams):
            break
    missing_defense = set(slate_teams) - opp_ga_map.keys()
    if missing_defense:
        st.warning("Opponent defense unavailable for " + ", ".join(sorted(missing_defense))
                   + ". Affected matchups use a neutral rating and have no pick flags.")
    completed = missing_stats = missing_logs = 0
    progress = st.progress(0, text="Loading NHL matchups…")
    rosters, clubs = {}, {}
    # Load the whole slate before starting individual player requests.
    feed_errors = {}
    # Check games near puck drop first. Never flush all games on a manual refresh.
    early = daily_schedule.loc[daily_schedule["Status"].isin(["PRE", "LIVE", "CRIT"]), "Game_ID"].tolist()
    with feed.lock:
        known = set(feed.lineups)
        feed.pause_players_until = time.monotonic() + 15
    def needs_lineup(gid):
        return any((int(gid), t) not in known for t in slate_teams if game_id_map[t] == gid)
    game_order = dict.fromkeys(early + list(game_id_map.values()))
    for game_id in sorted(game_order, key=lambda gid: not needs_lineup(gid)):
        box, reason = read_boxscore(game_id)
        expected = {team for team, gid in game_id_map.items() if gid == game_id}
        if reason or {box[side]["abbrev"] for side in ("homeTeam", "awayTeam")} != expected:
            feed_errors.update(dict.fromkeys(expected, reason or "Team mismatch"))
            box = {}
        boxscores_by_id[game_id] = box
        for t in expected:
            if box:
                verified_lineup(feed, game_id, t, box, box.get("gameState"))
    if feed_errors:
        st.warning("GameCenter check failed for " + ", ".join(sorted(feed_errors))
                   + ". Checking saved game lineups. See the lineup audit for details. Failed checks retry automatically.")
    for index, team in enumerate(active + ended):
        progress.progress(0, text=f"Checking rosters · {index + 1}/{len(slate_teams)}")
        try:
            rosters[team] = get_team_roster(team, season_id_roster)
        except (requests.RequestException, ValueError, AttributeError):
            rosters[team] = {}
    for index, team in enumerate(active + ended):
        progress.progress(0, text=f"Checking team stats · {index + 1}/{len(slate_teams)}")
        try:
            club_goalies[team], clubs[team] = get_club_data(team, season_id_roster, today_str)
        except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
            club_goalies[team], clubs[team] = {}, {}
    # A failed refresh should not discard a verified same-day roster or team summary.
    backup_key = ("nhl_team_data", today_str, season_id_roster)
    backup = st.session_state.setdefault(str(backup_key), {})
    reused = set()
    for team in slate_teams:
        for kind, collection in (("roster", rosters), ("stats", clubs)):
            key = (kind, team)
            if collection[team]:
                backup[key] = collection[team]
            elif key in backup:
                collection[team] = backup[key]
                reused.add(team)
    if reused:
        st.warning("Using earlier team data from today for " + ", ".join(sorted(reused)))
    game_data_map = {team: boxscores_by_id[game_id_map[team]] for team in slate_teams}
    missing_clubs = [team for team in slate_teams if not clubs[team]]
    if missing_clubs and feed.cooldown > time.monotonic():
        progress.empty()
        st.error("Rankings paused. NHL team stats unavailable for " + ", ".join(missing_clubs))
        st.info("Retrying team data automatically after the NHL cooldown.")
        retry_at = max(time.monotonic() + 45, feed.cooldown)
        @st.fragment(run_every="10s")
        def retry_teams():
            if time.monotonic() >= max(retry_at, feed.cooldown):
                st.rerun()
        retry_teams()
        st.stop()
    statuses = dict(zip(daily_schedule["Game_ID"], daily_schedule["Status"]))
    lineups, lineup_labels = {}, {}
    recovered = []
    for team in active + ended:
        gid = game_id_map[team]
        box = game_data_map[team]
        pregame = before_puck_drop(statuses[gid], box, game_starts.get(gid))
        source, saved = verified_lineup(feed, gid, team, box, statuses[gid])
        lineups[team], lineup_labels[team] = select_lineup(
            team, rosters[team], source, pregame, season_id_roster, selected_date
        )
        if saved:
            recovered.append(team)
    if recovered:
        st.caption("Using previously listed GameCenter skaters for this game: " + ", ".join(recovered))
    with feed.lock:
        feed.pause_players_until = time.monotonic() + 2
    projected = {t for t in slate_teams if lineup_labels[t].startswith("Projected")}
    incomplete = [t for t in slate_teams if len(lineups[t]) != 18]
    if incomplete:
        st.warning("Incomplete lineups · only identified skaters included: " +
                   ", ".join(f"{t} ({len(lineups[t])}/18)" for t in incomplete))
    if feed_errors or incomplete or projected or (selected_date == today_str and early):
        next_check = time.monotonic() + (45 if feed_errors else 125)
        @st.fragment(run_every="10s")
        def watch_lineups():
            now = time.monotonic()
            remaining = max(next_check, feed.cooldown + 2) - now
            crossed_start = any(
                not before_puck_drop("FUT", {}, game_starts.get(game_id_map[t])) for t in projected
            )
            if remaining <= 0 or crossed_start:
                st.rerun()
            st.caption(f"Next automatic lineup check in {int(remaining) + 1}s · successful checks cached for up to 2 minutes")
        watch_lineups()
    expire_incomplete(feed, season_id_roster, selected_date, today_str)
    gaps = []
    preview = st.empty()
    for batch, phase in [(active, "Live and upcoming"), (ended, "Completed games")]:
        if not batch:
            continue
        progress.progress(completed / len(slate_teams), text=f"{phase} · loading teams and goalies…")
        # GameCenter starters take priority. Before lineups appear, select the
        # most-used roster goalie as an explicitly UNCONFIRMED proxy.

        for team in batch:
            goalie_map[team] = {
                "Goalie": "Unknown", "Player_ID": None, "SV%": 0,
                "GAA": 0, "Status": "Unknown", "Source": "Neutral fallback (no SV%)"
            }
            game_data = game_data_map.get(team, {})
            by_game = game_data.get("playerByGameStats") or {}
            side = "awayTeam" if team == game_data.get("awayTeam", {}).get("abbrev") else "homeTeam"
            game_goalies = by_game.get(side, {}).get("goalies", [])
            starter = next((g for g in game_goalies if g.get("starter") is True), None)
            played = played_goalies(game_goalies, game_data.get("gameState"))
            if len(played) == 1 and not starter:
                candidates = played
                status = "GameCenter ice time"
            elif starter:
                candidates = [starter]
                status = "GameCenter starter"
            elif game_goalies:
                candidates = game_goalies
                status = "GameCenter listed (unconfirmed)"
            else:
                roster = rosters[team]
                candidates = roster.get("goalies", [])
                status = "Roster proxy (unconfirmed)"

            evaluated = []
            for goalie in candidates:
                goalie_id = goalie.get("playerId") or goalie.get("id")
                if not goalie_id:
                    continue
                stats = goalie_season_numbers(goalie_id, season_id_roster, club_goalies[team], league_goalies)
                if stats:
                    evaluated.append((stats["GP"], goalie, goalie_id, stats))
            if not evaluated:
                continue
            # Choose the goalie with the largest relevant-season sample, never
            # call a roster proxy a confirmed starter.
            _, goalie, goalie_id, stats = max(evaluated, key=lambda item: (item[3]["Source"] == "Current season SV%", item[0]))
            name = goalie.get("name", {})
            name = name.get("default", "") if isinstance(name, dict) else str(name or "")
            if not name:
                first, last = goalie.get("firstName", {}), goalie.get("lastName", {})
                first = first.get("default", "") if isinstance(first, dict) else str(first or "")
                last = last.get("default", "") if isinstance(last, dict) else str(last or "")
                name = f"{first} {last}".strip()
            goalie_map[team] = {
                "Goalie": name or "Unknown", "Player_ID": goalie_id,
                "SV%": stats["SV%"], "GAA": stats["GAA"],
                "Status": status, "Source": stats["Source"],
            }





        for team in batch:
            eligible = lineups[team]
            lineup_status = lineup_labels[team]
            club = clubs[team]
            completed += 1
            progress.progress(completed / len(slate_teams), text=f"{phase} · {team}")
            for player in eligible:
                player_id = player["id"]
                row = club.get(player_id)
                position = skater_position(player.get("positionCode"),
                                           (row or {}).get("positionCode"))
                job = feed.submit(player_id, season_id_roster, selected_date, today_str, row)
                player_stats = club_player_stats(row, season_id_roster)
                recent_shots = None
                ready = job.done()
                if ready:
                    try:
                        player_stats, recent_shots = job.result()
                    except Exception:
                        logging.exception("NHL player load failed for %s", player_id)
                    if player_stats and recent_shots is None:
                        missing_logs += 1
                else:
                    pending.append(job)
                    if batch is active:
                        active_pending.append(job)
                # GameCenter entries may omit firstName/lastName, but include
                # name.default; player landing also supplies fullName.
                def readable_name(value):
                    if isinstance(value, dict):
                        return str(value.get("default") or "").strip()
                    return str(value or "").strip()
                first_name = readable_name(player.get("firstName"))
                last_name = readable_name(player.get("lastName"))
                full_name = f"{first_name} {last_name}".strip()
                if not full_name:
                    full_name = readable_name(player.get("name"))
                if ready and (not player_stats or recent_shots is None):
                    gaps.append({"Team": team, "Player": full_name or f"Player ID {player_id}",
                                 "Pos": position, "Lineup": lineup_status,
                                 "Issue": "No stats · excluded" if not player_stats else "Recent shots unavailable"})
                if not player_stats:
                    missing_stats += 1
                    continue
                recent_shots = recent_shots or {}
                if not full_name:
                    full_name = readable_name(player_stats.get("fullName"))
                if not full_name:
                    full_name = (
                        f"{readable_name(player_stats.get('firstName'))} "
                        f"{readable_name(player_stats.get('lastName'))}"
                    ).strip()
                if not full_name:
                    full_name = f"Player ID {player_id}"


                # Dressed skater eligibility was checked before API requests.


                featured = player_stats.get("featuredStats", {})
                season_stats = featured.get("regularSeason", {}).get("subSeason", {})

                if str(featured.get("season", season_id_roster)) != season_id_roster:
                    season_stats = {}
                games_played = season_stats.get("gamesPlayed") or 0
                goals = season_stats.get("goals") or 0
                shots = season_stats.get("shots") or 0

                stat_source = "Current season" if games_played else "Career fallback (no season games)"
                if player_id in club:
                    stat_source = "Current season (club)"
                if games_played == 0:
                    career_stats = featured.get("regularSeason", {}).get("career", {})
                    games_played = career_stats.get("gamesPlayed") or 0
                    goals = career_stats.get("goals") or 0
                    shots = career_stats.get("shots") or 0

                # Research-only power-play usage indicators from the same NHL
                # player landing response. Missing fields stay missing.
                pp_goals = season_stats.get("powerPlayGoals")
                pp_points = season_stats.get("powerPlayPoints")
                pp_goals_per_game = (
                    round(float(pp_goals) / games_played, 3)
                    if pp_goals is not None and games_played else None
                )
                pp_points_per_game = (
                    round(float(pp_points) / games_played, 3)
                    if pp_points is not None and games_played else None
                )
                goals_per_game = round(goals / games_played, 3) if games_played else 0
                shots_per_game = round(shots / games_played, 2) if games_played else 0
                opponent = opponent_map.get(team, "TBD")
                opp_ga_per_game = opp_ga_map.get(opponent)

                goal_rate_score = min(goals_per_game / 0.60, 1.0) * 50
                shot_rate_score = min(shots_per_game / 4.0, 1.0) * 50

                goal_threat = round(goal_rate_score + shot_rate_score, 1)
                matchup_score = 50 if opp_ga_per_game is None else min(opp_ga_per_game / 4.0, 1.0) * 100

                goal_match = round(
                    (goal_threat * 0.70) +
                    (matchup_score * 0.30),
                    1
                )

                opponent = opponent_map.get(team, "TBD")
                opp_goalie = goalie_map.get(opponent, {"SV%": 0, "GAA": 0})
                opp_goalie_name = opp_goalie.get("Goalie", "Unknown")
                game_data = game_data_map.get(team, {})
                game_id = game_id_map.get(team)

                # Identify opponent goalie from this game's data
                opp_goalie_name = "Unknown"

                if game_data:
                    away_team = game_data.get("awayTeam", {}).get("abbrev", "")
                    home_team = game_data.get("homeTeam", {}).get("abbrev", "")

                    if team == away_team:
                        opponent_side = game_data.get("homeTeam", {})
                    else:
                        opponent_side = game_data.get("awayTeam", {})

                # Use current-season goalie stats when available
                if opponent in goalie_map:
                    opp_goalie = goalie_map[opponent]
                    opp_goalie_name = opp_goalie.get("Goalie", "Unknown")
                else:
                    opp_goalie = {"SV%": 0, "GAA": 0}

                goalie_sv = opp_goalie.get("SV%", 0) or 0
                goalie_gaa = opp_goalie.get("GAA", 0) or 0

                if goalie_sv > 0:
                    sv_weakness = max(0, min((0.920 - goalie_sv) / 0.050, 1.0))
                    raw_goalie_match = sv_weakness * 100
                    # Shrink uncertain goalie estimates toward neutral (50).
                    # The goalie is a proxy until GameCenter identifies a starter.
                    goalie_status = opp_goalie.get("Status", "Unknown")
                    goalie_source = opp_goalie.get("Source", "")
                    if goalie_status not in ("GameCenter starter", "GameCenter ice time"):
                        goalie_reliability = 0.35
                    elif goalie_source == "Prior season SV%":
                        goalie_reliability = 0.60
                    else:
                        goalie_reliability = 1.0
                    goalie_match = round(
                        50 + (raw_goalie_match - 50) * goalie_reliability, 1
                    )
                else:
                    goalie_match = 50

                final_anytime = round(
                    (goal_match * 0.75) +
                    (goalie_match * 0.25),
                    1
                )

                skaters.append({
                    "Player": full_name.strip(),
                    "Team": team,
                    "Opponent": opponent_map.get(team, "TBD"),
                    "Game Time": game_time_map.get(team, "TBD"),
                    "Opp GA/GP": opp_ga_per_game,
                    "Goal Threat": goal_threat,
                    "Goal Match": goal_match,
                    "Final Anytime": final_anytime,
                    "Goals": goals,
                    "Goalie Match": goalie_match,
                    "Opp Goalie": opp_goalie_name,
                    "Goalie Status": opp_goalie.get("Status", "Unknown"),
                    "Goalie Data": opp_goalie.get("Source", "Neutral fallback (no SV%)"),
                    "Lineup Status": lineup_status,
                    "Pos": position,
                    "Stats Source": stat_source,
                    "GP": games_played,
                    "G/GP": goals_per_game,
                    "Shots": shots,
                    "S/GP": shots_per_game,
                    "PP Goals": pp_goals,
                    "PP Points": pp_points,
                    "PP G/GP": pp_goals_per_game,
                    "PP P/GP": pp_points_per_game,
                    "L5 S/GP": recent_shots.get("L5 S/GP"),
                    "L10 S/GP": recent_shots.get("L10 S/GP"),
                    "Shot Trend": recent_shots.get("Shot Trend"),
                    "Shot Games": recent_shots.get("Shot Games", 0),
                    "L5 Goals": recent_shots.get("L5 Goals"),
                    "L10 Goals": recent_shots.get("L10 Goals"),
                    "L5 G/GP": recent_shots.get("L5 G/GP"),
                    "L10 G/GP": recent_shots.get("L10 G/GP"),
                    "Player_ID": player_id
                })

        if batch is active and ended and skaters:
            early = pd.DataFrame(skaters).sort_values(
                ["Final Anytime", "Goal Match", "Goal Threat"], ascending=False
            )
            with preview.container():
                st.caption("Live and upcoming preview · full-slate ranks and tracker loading")
                st.dataframe(early[["Player", "Pos", "Team", "Goal Threat", "Goal Match", "Final Anytime", "Lineup Status"]],
                             hide_index=True, width="stretch")

    progress.empty()
    preview.empty()
    if pending:
        @st.fragment(run_every="4s")
        def watch_player_data():
            remaining = sum(not job.done() for job in pending)
            if not remaining or (active_pending and all(job.done() for job in active_pending)):
                st.rerun()
            pause = int(feed.cooldown - time.monotonic())
            if pause > 0:
                st.caption(f"NHL requests paused for {pause}s · {remaining} records queued · picks provisional")
            else:
                st.caption(f"Updating {remaining} player records · ranks and 🔨 picks are provisional.")
        watch_player_data()
    elif missing_stats or missing_logs:
        listed_gaps = sum(g["Lineup"] == "Dressed (GameCenter)" for g in gaps)
        st.warning(f"Partial rankings · {missing_stats} excluded for missing stats · "
                   f"{missing_logs} missing shot histories · {listed_gaps} of these players listed by GameCenter. "
                   "Ranks and picks may change.")
    if gaps:
        with st.expander("Player data gaps by team"):
            st.dataframe(pd.DataFrame(gaps), hide_index=True, use_container_width=True)
            st.caption("Incomplete records are eligible for retry after 10 minutes on the next board update. Players without NHL history may remain unavailable.")
    # Restore original tie order after prioritizing active matchups.
    skaters.sort(key=lambda row: row["Team"])
    if skaters:
        skaters_df = pd.DataFrame(skaters)
        # Audit all scheduled teams before displaying rankings.
        coverage = pd.DataFrame({"Team": slate_teams})
        counts = skaters_df.groupby("Team")["Player_ID"].nunique().rename("Skaters")
        coverage = coverage.join(counts, on="Team")
        coverage["Skaters"] = coverage["Skaters"].fillna(0).astype(int)
        coverage["Lineup Status"] = coverage["Team"].map(lineup_labels)
        coverage["Game Time"] = coverage["Team"].map(game_time_map)
        coverage["Team goalie"] = coverage["Team"].map(lambda t: goalie_map[t]["Goalie"])
        coverage["Goalie status"] = coverage["Team"].map(lambda t: goalie_map[t]["Status"])
        coverage["SV%"] = coverage["Team"].map(lambda t: f'{goalie_map[t]["SV%"]:.3f}' if goalie_map[t]["SV%"] else "—")
        coverage["Goalie source"] = coverage["Team"].map(lambda t: goalie_map[t]["Source"])
        rated = sum(bool(g["SV%"]) for g in goalie_map.values())
        starters = sum(g["Status"] == "GameCenter starter" for g in goalie_map.values())
        observed = sum(g["Status"] == "GameCenter ice time" for g in goalie_map.values())
        st.caption(f"Goalie SV% available for {rated} of {len(coverage)} teams · {starters} GameCenter starters · {observed} identified by ice time · see lineup audit")
        coverage["Feed error"] = coverage["Team"].map(feed_errors).fillna("")
        def lineup_coverage(row):
            if row["Skaters"] == 0:
                return "MISSING"
            if row["Team"] in projected:
                return "PROJECTED"
            if row["Skaters"] == 18:
                return "18 DRESSED"
            return "VERIFY GAMECENTER COUNT"

        coverage["Coverage"] = coverage.apply(lineup_coverage, axis=1)
        missing = coverage.loc[coverage["Skaters"] == 0, "Team"].tolist()
        if missing and not pending:
            st.error("Scheduled teams missing from rankings: " + ", ".join(missing))
        missing_active = sorted(set(missing).intersection(active))
        listed = int(coverage["Lineup Status"].eq("Dressed (GameCenter)").sum())
        st.caption(f"GameCenter skaters listed for {listed} of {len(coverage)} teams · {len(feed_errors)} teams with feed errors")
        if projected:
            st.caption(f"{len(projected)} projected teams · last game’s skaters still on the roster. Scratches and replacements may change.")
        with st.expander("🔎 Slate Coverage / Lineup Audit", expanded=bool(missing)):
            st.caption("Projected dates identify the previous game. Once play begins, only GameCenter skaters are eligible.")
            st.dataframe(coverage, hide_index=True, use_container_width=True)


        # Rank players by the model's strongest scoring signal
        skaters_df = skaters_df.sort_values(
            by=["Final Anytime", "Goal Match", "Goal Threat"],
            ascending=[False, False, False]
        ).reset_index(drop=True)

        for col in ["Rank", "Overall Rank", "Team Rank"]:
            if col in skaters_df.columns:
                skaters_df = skaters_df.drop(columns=[col])

        skaters_df.insert(
            0,
            "Overall Rank",
            range(1, len(skaters_df) + 1)
        )
    
        skaters_df.insert(
            1,
            "Team Rank",
            skaters_df.groupby("Team").cumcount() + 1
        )
        def color_final_anytime(val):
            if val >= 70:
                return "background-color: #00c853; color: white; font-weight: bold"
            elif val >= 60:
                 return "background-color: #64dd17; color: black; font-weight: bold"
            elif val >= 50:
                return "background-color: #ffd600; color: black; font-weight: bold"
            elif val >= 40:
                return "background-color: #ff9100; color: black; font-weight: bold"
            else:
                return ""
        def color_goal_threat(val):
            if val >= 70:
                return "background-color: #00c853; color: white; font-weight: bold"
            elif val >= 60:
                return "background-color: #64dd17; color: black; font-weight: bold"
            elif val >= 50:
                return "background-color: #ffd600; color: black; font-weight: bold"
            elif val >= 40:
                return "background-color: #ff9100; color: black; font-weight: bold"
            else:
                return ""
        
        
        def color_goal_match(val):
            if val >= 70:
                return "background-color: #00c853; color: white; font-weight: bold"
            elif val >= 60:
                return "background-color: #64dd17; color: black; font-weight: bold"
            elif val >= 50:
                return "background-color: #ffd600; color: black; font-weight: bold"
            elif val >= 40:
                return "background-color: #ff9100; color: black; font-weight: bold"
            else:
                return ""
        def color_goalie_match(val):
            if val >= 70:
                return "background-color: #00c853; color: white; font-weight: bold"
            elif val >= 60:
                return "background-color: #64dd17; color: black; font-weight: bold"
            elif val >= 50:
                return "background-color: #ffd600; color: black; font-weight: bold"
            elif val >= 40:
                return "background-color: #ff9100; color: black; font-weight: bold"
            else:
                return ""    
        
        def anytime_tier(val):
            if val >= 80:
                return "🔥 ELITE"
            elif val >= 70:
                return "🟢 STRONG"
            elif val >= 60:
                return "🟡 GOOD"
            elif val >= 50:
                return "🟠 LEAN"
            else:
                return "PASS"

        skaters_df["Bet Tier"] = skaters_df["Final Anytime"].apply(anytime_tier)
        # Informational hammer only: scores, tiers and rankings stay unchanged.
        # Missing shot data does not qualify as a pass.
        hammer_rules = {
            "Top 3 team rank": pd.to_numeric(skaters_df["Team Rank"], errors="coerce") <= 3,
            "Final Anytime >= 65": pd.to_numeric(skaters_df["Final Anytime"], errors="coerce") >= 65,
            "Goal Match >= 60": pd.to_numeric(skaters_df["Goal Match"], errors="coerce") >= 60,
            "Goalie Match >= 45": pd.to_numeric(skaters_df["Goalie Match"], errors="coerce") >= 45,
            "L5 shots/game >= 2": pd.to_numeric(skaters_df["L5 S/GP"], errors="coerce") >= 2,
        }
        skaters_df = add_pregame_qualifiers(skaters_df)
        skaters_df.loc[skaters_df["Opponent"].isin(missing_defense), ["Hammer", "Longshot"]] = ""

        for col in ["Opp GA/GP", "Goal Threat", "Goal Match", "Goalie Match", "Final Anytime"]:
            if col in skaters_df.columns:
                skaters_df[col] = skaters_df[col].round(1)
        main_columns = [
            "Overall Rank", "Game Time", "Team Rank", "Player", "Pos", "Team", "Hammer", "Longshot",
            "Goal Threat", "Goal Match", "Final Anytime", "Goalie Match",
            "Bet Tier", "L5 S/GP", "Shot Trend", "Lineup Status",
        ]
        # Research is loaded only on request, after the main board is visible.
        skaters_df["L10 Opp GA/GP"] = None
        skaters_df["L10 Opp Games"] = None
        advanced_columns = [
            "Overall Rank", "Team Rank", "Player", "Pos", "Team", "Opponent",
            "Game Time", "Goals", "GP", "G/GP", "Shots", "S/GP", "L5 S/GP", "L10 S/GP", "Shot Trend", "Shot Games",
            "Opp GA/GP", "L10 Opp GA/GP", "L10 Opp Games", "Stats Source", "Player_ID", "Goalie Status", "Goalie Data",
            "L5 Goals", "L10 Goals", "L5 G/GP", "L10 G/GP",
            "PP Goals", "PP Points", "PP G/GP", "PP P/GP",
            "Goal Threat", "Goal Match", "Goalie Match", "Final Anytime",
            "Bet Tier", "Opp Goalie", "Lineup Status",
        ]
        def check_projected_games(states):
            if any(states.get(game_id_map[t]) not in ("FUT", "PRE", None)
                   and statuses.get(game_id_map[t]) in ("FUT", "PRE")
                   for t in projected):
                get_nhl_schedule.clear()
                st.rerun()

        def refresh_board_game_states():
            finished = {"OFF", "FINAL", "FINAL_OT", "FINAL_SO"}
            state_key = f"nhl_game_states_{selected_date}"
            states = {
                row["Game_ID"]: str(row["Status"]).upper()
                for _, row in daily_schedule.iterrows()
            }
            for box in game_data_map.values():
                game_id = box.get("id")
                state = str(box.get("gameState") or "").upper()
                if game_id in states and state and states[game_id] not in finished:
                    states[game_id] = state
            states.update(st.session_state.get(state_key, {}))
            try:
                schedule = get_nhl_schedule()
                fresh = {
                    game.get("id"): str(game.get("gameState") or "").upper()
                    for week in schedule.get("gameWeek", [])
                    for game in week.get("games", [])
                    if game.get("id") in states and game.get("gameState")
                }
            except (requests.RequestException, ValueError, KeyError):
                fresh = {}
            for game_id, state in fresh.items():
                if states.get(game_id) not in finished:
                    states[game_id] = state
            st.session_state[state_key] = states
            check_projected_games(fresh)
            return states, len(fresh) == len(states) and bool(states)

        @st.fragment(run_every="5m")
        def render_active_top_five():
            # The full slate and its frozen rankings remain unchanged.
            # Refresh game states so completed games roll off the shortlist.
            latest_states, status_refreshed = refresh_board_game_states()
            finished_states = {"OFF", "FINAL", "FINAL_OT", "FINAL_SO"}
            finished_teams = {
                team for team, game_id in game_id_map.items()
                if latest_states.get(game_id, "").upper() in finished_states
            }
            st.subheader("🎯 Top 5 Goal Scorer Shortlist")
            if missing_active:
                st.warning("Top 5 paused until these teams load: " + ", ".join(missing_active))
                return
            st.caption(
                "Top five remaining players by the existing Final Anytime ranking. "
                "Completed games automatically roll off (refreshes every 5 minutes). "
                "Original model scores and ranks remain unchanged."
            )
            remaining = skaters_df[
                ~skaters_df["Team"].isin(finished_teams)
            ].copy()
            shortlist = remaining.head(5).copy()
            if finished_teams:
                st.caption(
                    f"Excluded {len(finished_teams) // 2} completed games from the shortlist."
                )
            if not status_refreshed:
                st.warning("Using last available game statuses. Newly finished games may remain until the feed recovers.")
            if shortlist.empty:
                st.info("No remaining goal scorer candidates for today's slate.")
                return
            shortlist["Lineup Check"] = shortlist["Lineup Status"].apply(
                lambda status: "GameCenter dressed" if status == "Dressed (GameCenter)"
                else status
            )
            shortlist["Goalie Check"] = shortlist.apply(
                lambda r: "⚠️ Neutral fallback" if str(r["Goalie Data"]).startswith("Neutral")
                else {"GameCenter starter": "Starter", "GameCenter ice time": "Played"}.get(r["Goalie Status"], "Unconfirmed")
                + (" · prior SV%" if r["Goalie Data"] == "Prior season SV%" else " · current SV%"), axis=1
            )
            shortlist["Sample Check"] = shortlist["GP"].apply(
                lambda gp: "⚠️ <10 GP" if pd.notna(gp) and gp < 10
                else ("Limited: 10–19 GP" if pd.notna(gp) and gp < 20
                      else "20+ GP")
            )
            st.dataframe(
                shortlist[[
                    "Overall Rank", "Player", "Pos", "Team", "Game Time", "Hammer", "Longshot", "Goal Threat",
                    "Goal Match", "Final Anytime", "Bet Tier",
                    "Lineup Check", "Goalie Check", "Sample Check",
                ]].rename(columns={"Game Time": "Time (ET)"}).style
                .map(style_board_navy)
                .map(style_board_score, subset=[
                    "Goal Threat", "Goal Match", "Final Anytime",
                ])
                .format({
                    "Overall Rank": "{:.0f}",
                    "Goal Threat": "{:.0f}",
                    "Goal Match": "{:.0f}",
                    "Final Anytime": "{:.0f}",
                }, na_rep="—"),
                use_container_width=True,
                hide_index=True,
            )
        render_active_top_five()
        @st.fragment(run_every="5m")
        def render_active_goal_board():
            # Refresh only the visible board. Full slate and snapshots remain untouched.
            latest_states, status_refreshed = refresh_board_game_states()
            finished_states = {"OFF", "FINAL", "FINAL_OT", "FINAL_SO"}
            finished_teams = {
                team for team, game_id in game_id_map.items()
                if latest_states.get(game_id, "").upper() in finished_states
            }
            st.subheader("Today's Goal Board")
            if missing_active:
                st.warning("Partial slate · ranks cover loaded skaters only. Missing: " + ", ".join(missing_active))
            if not status_refreshed:
                st.caption("Using last available game statuses while the live feed is unavailable.")
            st.caption("Goal scorer rankings · Scores are model ratings, not goal probabilities · Use the table toolbar to expand; click a column heading to sort")
            filter_team, filter_search, filter_hammer = st.columns([2, 3, 2])
            with filter_team:
                board_teams = st.multiselect("Teams", sorted(skaters_df["Team"].unique()), key="goal_board_teams")
            with filter_search:
                board_search = st.text_input("Find a player", placeholder="Player name", key="goal_board_search")
            with filter_hammer:
                board_hammers = st.checkbox("Hammer qualifiers only", key="goal_board_hammers")
            hide_finished = st.checkbox("Hide finished games", value=True, key="goal_board_hide_finished")
            board_view = skaters_df.copy()
            if hide_finished and finished_teams:
                board_view = board_view[~board_view["Team"].isin(finished_teams)]
            if board_teams:
                board_view = board_view[board_view["Team"].isin(board_teams)]
            if board_search.strip():
                board_view = board_view[board_view["Player"].str.contains(board_search.strip(), case=False, regex=False, na=False)]
            if board_hammers:
                board_view = board_view[board_view["Hammer"].eq("🔨")]
            if hide_finished and finished_teams:
                st.caption(f"Hidden {len(finished_teams) // 2} finished games · Uncheck to show them again")
            visible_hammers = int(board_view["Hammer"].eq("🔨").sum())
            visible_longshots = int(board_view["Longshot"].eq("💎").sum())
            st.caption(f"Showing {len(board_view)} of {len(skaters_df)} skaters · "
                       f"🔨 {visible_hammers} · 💎 {visible_longshots}"
                       + (" · Updating" if pending else ""))
            with st.expander("Board guide and data checks"):
                st.caption("🔨 Hammer: team rank 1–3, Final Anytime ≥65, Goal Match ≥60, Goalie Match ≥45, and L5 shots/game ≥2. Informational only; rankings unchanged.")
                st.caption("💎 Longshot: team rank 6+, Goal Match ≥55, Goalie Match ≥45, L5 shots/game ≥2 and rising shot trend.")
                with st.expander("🔨 Hammer Filter Diagnostics"):
                    st.caption("Counts passing each requirement independently. Missing data does not pass a requirement.")
                    st.dataframe(
                        pd.DataFrame({
                            "Requirement": list(hammer_rules.keys()),
                            "Players Passing": [int(rule.fillna(False).sum()) for rule in hammer_rules.values()],
                            "Total Skaters": [len(skaters_df)] * len(hammer_rules),
                        }),
                        hide_index=True,
                        use_container_width=True,
                    )
    
                # Recent-shot feed health is informational and never changes rankings.
                shot_available = int(skaters_df["Shot Trend"].notna().sum())
                shot_total = len(skaters_df)
                st.caption(
                    f"Full 10-game shot samples (including prior season if needed): {shot_available}/{shot_total} skaters. "
                    "Missing values are shown as — and are not treated as zero."
                )
                if shot_available < shot_total:
                    st.caption(
                        "Missing shot values mean insufficient accessible game history "
                        "or unavailable player logs; they are not zero-shot games."
                    )
                if shot_available == 0 and not pending:
                    st.warning(
                        "Recent shot logs are unavailable for this slate. "
                        "Existing model rankings are unaffected."
                    )
    
            # Normalize missing shot values for clean numeric formatting.
            for shot_col in ("L5 S/GP", "L10 S/GP", "Shot Trend"):
                skaters_df[shot_col] = pd.to_numeric(
                    skaters_df[shot_col], errors="coerce"
                )
            if board_view.empty:
                st.info("No skaters match these filters. Clear the filters to see the full board.")
            else:
                # Keep native table controls: fullscreen, sorting, search and download.
                # Only the display copy changes; snapshots and model values stay intact.
                board_display = board_view[main_columns].copy()
                board_display["Bet Tier"] = board_display["Bet Tier"].map(
                    lambda tier: next((name for name in ("ELITE", "STRONG", "GOOD", "LEAN")
                                       if name in str(tier)), "PASS")
                )
                st.dataframe(
                    board_display.style
                    .map(style_board_navy)
                    .map(style_board_score, subset=[
                        "Goal Threat", "Goal Match", "Final Anytime", "Goalie Match",
                    ])
                    .map(style_board_tier, subset=["Bet Tier"])
                    .format({
                        "Overall Rank": "{:.0f}", "Team Rank": "{:.0f}",
                        "Goal Threat": "{:.0f}", "Goal Match": "{:.0f}",
                        "Final Anytime": "{:.0f}", "Goalie Match": "{:.0f}",
                        "L5 S/GP": "{:.0f}", "Shot Trend": "{:+.0f}",
                    }, na_rep="—"),
                    use_container_width=True,
                    hide_index=True,
                    key="nhl_goal_board_player_pos_team_v2",
                    column_order=main_columns,
                    column_config={
                        "Pos": st.column_config.TextColumn("Pos", width="small"),
                        "Team": st.column_config.TextColumn("Team", width="small"),
                    },
                )
        render_active_goal_board()
        st.divider()
        st.subheader("🎲 Monte Carlo Goal Simulator")
        st.caption(
            "Experimental, separate from the official board. Simulates shot volume and "
            "shot-to-goal conversion using NHL season data, recent shots and conservative "
            "opponent/goalie adjustments. Percentages are uncalibrated estimates, NOT "
            "sportsbook odds or validated goal probabilities. Original ranks and qualifiers stay unchanged."
        )
        @st.fragment(run_every="5m")
        def render_goal_simulator():
            with st.expander("🎲 View Monte Carlo results", expanded=False):
                if missing_active:
                    st.warning("Partial slate · missing teams: " + ", ".join(missing_active))
                st.caption("Fixed player seeds make results reproducible for each run count. Requires 5 games and 10 shots; missing recent shots use season volume.")
                st.caption(
                    "Upcoming and in-progress games only. Game status refreshes every five minutes. "
                    "Estimates for live games use full-game inputs."
                )
                try:
                    fresh_schedule = get_nhl_schedule()
                    latest_states = {
                        game.get("id"): str(game.get("gameState", "")).upper()
                        for week in fresh_schedule.get("gameWeek", [])
                        for game in week.get("games", [])
                    }
                except (requests.RequestException, ValueError, KeyError):
                    latest_states = {}
                if not latest_states:
                    st.warning("Game status is unavailable. The simulator will retry on refresh.")
                    return

                check_projected_games(latest_states)
                active_states = {"FUT", "PRE", "LIVE", "CRIT"}
                active_game_ids = {
                    game_id for game_id in game_id_map.values()
                    if latest_states.get(game_id) in active_states
                }
                simulation_skaters = skaters_df[skaters_df["Team"].map(game_id_map).isin(active_game_ids)]
                if simulation_skaters.empty:
                    st.info("No upcoming or in-progress games with model skaters on this slate.")
                    return

                simulations = st.radio(
                    "Simulations per player",
                    options=(10_000, 50_000),
                    format_func=lambda count: "10,000 (Default)" if count == 10_000 else "50,000 (Closer look)",
                    horizontal=True,
                    key="nhl_sim_run_count",
                )
                simulation_records = []
                for _, player_row in simulation_skaters.iterrows():
                    def numeric_or(value, fallback=0):
                        parsed = pd.to_numeric(value, errors="coerce")
                        return float(parsed) if pd.notna(parsed) else fallback
                    simulation_records.append((
                        str(player_row["Player_ID"]), player_row["Player"], player_row["Team"],
                        numeric_or(player_row["Overall Rank"]), numeric_or(player_row["Team Rank"]),
                        player_row["Hammer"], numeric_or(player_row["Goals"], None),
                        numeric_or(player_row["Shots"], None), numeric_or(player_row["GP"], None),
                        numeric_or(player_row["S/GP"], None),
                        numeric_or(player_row["L5 S/GP"], None),
                        numeric_or(player_row["Opp GA/GP"]),
                        numeric_or(player_row["Goalie Match"], 50),
                        numeric_or(player_row["Goal Match"]),
                        numeric_or(player_row["Goal Threat"]),
                        numeric_or(player_row["Final Anytime"]),
                        player_row["Lineup Status"],
                        numeric_or(player_row["Shot Trend"], None),
                    ))
                simulation_signature = hashlib.sha256(
                    repr((selected_date, sorted(active_game_ids), simulations, simulation_records)).encode("utf-8")
                ).hexdigest()
                if st.button(f"Run {simulations:,} simulations", key="nhl_run_monte_carlo"):
                    with st.spinner("Simulating the NHL slate..."):
                        st.session_state["nhl_sim_results"] = run_goal_monte_carlo(
                            tuple(simulation_records), selected_date, simulations
                        )
                        st.session_state["nhl_sim_signature"] = simulation_signature
                sim_results = st.session_state.get("nhl_sim_results")
                if sim_results is not None and st.session_state.get("nhl_sim_signature") == simulation_signature:
                    # Simulation emits one row per input skater in input order.
                    sim_sorted = sim_results.copy()
                    sim_sorted.insert(sim_sorted.columns.get_loc("Player") + 1, "Pos",
                                      simulation_skaters["Pos"].to_numpy())
                    sim_sorted = sim_sorted.sort_values(
                        ["Sim Goal %", "Final Anytime"], ascending=[False, False]
                    )
                    sim_sorted = sim_sorted.copy()
                    sim_sorted.insert(0, "Sim Rank", sim_sorted["Sim Goal %"].rank(
                        method="min", ascending=False, na_option="keep"
                    ).astype("Int64"))
                    coverage = int(sim_sorted["Sim Goal %"].notna().sum())
                    st.caption(f"Simulation coverage: {coverage}/{len(sim_sorted)} skaters. Missing results appear as —.")
                    st.dataframe(
                        sim_sorted.style
                        .map(style_board_score, subset=["Goal Match", "Goal Threat", "Final Anytime", "Goalie Match"])
                        .format({
                            "Sim Goal %": "{:.1f}%", "Sim Avg Goals": "{:.2f}",
                            "Overall Rank": "{:.0f}", "Team Rank": "{:.0f}",
                            "Goal Match": "{:.0f}", "Goal Threat": "{:.0f}",
                            "Final Anytime": "{:.0f}", "Goalie Match": "{:.0f}",
                        }, na_rep="—"),
                        use_container_width=True, hide_index=True
                    )
                    sim_export = sim_sorted.copy()
                    sim_export["Date"] = selected_date
                    sim_export["Player_ID"] = sim_export["Player"].map(
                        simulation_skaters.drop_duplicates("Player").set_index("Player")["Player_ID"]
                    )
                    sim_export["Game_ID"] = sim_export["Team"].map(game_id_map)
                    st.download_button(
                        "📥 Download simulation results",
                        sim_export.to_csv(index=False).encode("utf-8"),
                        file_name=f"nhl_monte_carlo_{selected_date}.csv", mime="text/csv",
                    )
                    st.caption("Use these exploratory estimates alongside the board; do not interpret the ranking as a proven betting edge.")
                else:
                    st.info("Run the simulator to see a separate ranking for this slate.")
        render_goal_simulator()
        with st.expander("🛡️ Opponent L10 Defense & Goalie Confirmation — research only"):
            st.caption(
                "Opponent last-10 goals allowed per game uses completed regular-season games "
                "before the selected slate. Smaller samples show their game count. "
                "Goalie status distinguishes confirmed GameCenter starters from unconfirmed proxies. "
                "Career fallback is explicitly flagged. None of these research fields changes scores or ranks."
            )
            if st.checkbox("Load opponent research", key="nhl_load_research"):
                recent_defense = {
                    team: get_recent_opponent_defense(team, season_id_roster, selected_date)
                    for team in sorted(set(opponent_map.values()))
                    if team and team != "TBD"
                }
                for column in ("L10 Opp GA/GP", "L10 Opp Games"):
                    skaters_df[column] = skaters_df["Opponent"].map(
                        lambda team: (recent_defense.get(team) or {}).get(column)
                    )
                st.dataframe(
                    skaters_df[[
                        "Player", "Pos", "Team", "Opponent", "Opp GA/GP",
                        "L10 Opp GA/GP", "L10 Opp Games",
                        "Opp Goalie", "Goalie Status", "Goalie Data",
                        "Stats Source", "Lineup Status",
                    ]],
                    use_container_width=True, hide_index=True,
                )
        with st.expander("📊 Advanced Stats — Full Player Data"):
            st.caption("Includes L10 shots/game, opponent goalie, goalie-data source, and season statistics.")
            st.dataframe(
                skaters_df[advanced_columns],
                use_container_width=True,
                hide_index=True,
            )
        # Keep scorer tables aligned with the main board without changing model data.
        def goal_scorer_display(rows):
            view = rows.copy()
            display_columns = [
                "Overall Rank", "Team Rank", "Player", "Pos", "Team", "Actual Goals",
                "Hammer", "Longshot", "Goal Threat", "Goal Match",
                "Final Anytime", "Goalie Match", "Bet Tier",
                "L5 S/GP", "Shot Trend", "Lineup Status", "Model Match",
            ]
            return view[display_columns]

        @st.fragment(run_every="5m")
        def render_live_goal_tracker():
            scored_rows = []
            for game_id in sorted(set(game_id_map.values())):
                if not game_id:
                    continue
                boxscore = get_game_data(game_id)
                by_game = boxscore.get("playerByGameStats") or {}
                for side in ("awayTeam", "homeTeam"):
                    team_abbrev = boxscore.get(side, {}).get("abbrev", "")
                    for group in ("forwards", "defense"):
                        for skater in by_game.get(side, {}).get(group, []):
                            goals_scored = int(skater.get("goals") or 0)
                            if goals_scored > 0:
                                scored_rows.append({
                                    "Game_ID": game_id,
                                    "Player_ID": skater.get("playerId"),
                                    "Team": team_abbrev,
                                    "GamePos": skater.get("position"),
                                    "Actual Goals": goals_scored,
                                })
            live_tracker = None
            if scored_rows:
                actual = pd.DataFrame(scored_rows).drop_duplicates(
                    subset=["Game_ID", "Player_ID"]
                )
                live_tracker = actual.merge(
                    skaters_df, on=["Player_ID", "Team"], how="left",
                    indicator=True
                )
                live_tracker["Pos"] = [
                    skater_position(game_pos, roster_pos)
                    for game_pos, roster_pos in zip(live_tracker["GamePos"], live_tracker["Pos"])
                ]
                live_tracker["Model Match"] = live_tracker["_merge"].map({
                    "both": "✅ In Model", "left_only": "❌ Not In Model"
                }).astype(str)
                live_tracker["Player"] = live_tracker["Player"].fillna("Not on current board")
            st.divider()
            st.caption("Totals from available GameCenter boxscores for the selected slate, including games in progress.")
            goal_total, scorer_total = st.columns(2)
            goal_total.metric("Goals recorded", int(actual["Actual Goals"].sum()) if scored_rows else 0)
            scorer_total.metric(
                "Scorers in current model",
                int(live_tracker.loc[live_tracker["_merge"] == "both", "Player_ID"].nunique())
                if live_tracker is not None else 0,
            )

            st.subheader("🏒 Live Goal Tracker")
            st.caption("Automatically matches GameCenter goal scorers with the current model board. Rankings are live, not frozen pregame snapshots.")
            if live_tracker is not None:
                st.dataframe(
                    goal_scorer_display(live_tracker.sort_values(
                        ["Actual Goals", "Overall Rank"], ascending=[False, True]
                    ))
                    .style.map(style_board_navy)
                    .map(style_board_score, subset=[
                        "Goal Match", "Goal Threat", "Final Anytime", "Goalie Match",
                    ])
                    .format({
                        "Overall Rank": "{:.0f}", "Team Rank": "{:.0f}",
                        "Actual Goals": "{:.0f}",
                        "Goal Match": "{:.0f}", "Goal Threat": "{:.0f}",
                        "Final Anytime": "{:.0f}", "Goalie Match": "{:.0f}",
                        "L5 S/GP": "{:.1f}", "Shot Trend": "{:+.1f}",
                    }, na_rep="—"),
                    use_container_width=True, hide_index=True
                )
                st.caption("Goal totals and results refresh every 5 minutes while this page is open. Rankings reflect the current loaded board.")
            else:
                st.info("No goal scorers available in the selected slate's GameCenter boxscores yet.")

        render_live_goal_tracker()

        # A CSV snapshot preserves the pregame rankings independently of Streamlit reruns.
        st.divider()
        st.subheader("📊 Goal Results / Model Tracking")
        st.caption("Download a pregame snapshot BEFORE puck drop. Upload that same file after the games finish to score the frozen predictions.")
        tracking_cols = [
            "Date", "Game_ID", "Player_ID", "Player", "Pos", "Team", "Opponent",
            "Overall Rank", "Team Rank", "Goal Threat", "Goal Match",
            "Final Anytime", "Bet Tier", "Goalie Match", "Opp Goalie",
            "Goalie Status", "Lineup Status", "Hammer", "Longshot",
            "L5 S/GP", "Shot Trend"
        ]
        snapshot_df = skaters_df.copy()
        snapshot_df["Date"] = selected_date
        snapshot_df["Game_ID"] = snapshot_df["Team"].map(game_id_map)
        snapshot_df = snapshot_df[tracking_cols]
        # Persistent pregame snapshots live in GitHub, not Streamlit's ephemeral disk.
        # Set GITHUB_TOKEN in Streamlit Secrets with repository Contents read/write
        # access. Once a snapshot exists it is never overwritten by reruns.
        snapshot_path = f"pregame_snapshots/{selected_date}.csv"
        snapshot_api = (
            "https://api.github.com/repos/Acethemvp82/"
            f"nhl-anytime-goal-model/contents/{snapshot_path}"
        )
        try:
            github_token = st.secrets.get("GITHUB_TOKEN", "")
        except FileNotFoundError:
            github_token = ""
        snapshot_headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {github_token}",
            "X-GitHub-Api-Version": "2022-11-28",
        } if github_token else {}
        stored_snapshot = None
        snapshot_status = "Manual CSV only (GITHUB_TOKEN not configured)"
        snapshot_cache_key = f"nhl_frozen_snapshot_{selected_date}"
        if snapshot_cache_key in st.session_state:
            stored_snapshot = st.session_state[snapshot_cache_key].copy()
            snapshot_status = "Saved pregame snapshot loaded"
        elif github_token:
            try:
                existing = requests.get(snapshot_api, headers=snapshot_headers, timeout=12)
                if existing.status_code == 200:
                    stored_snapshot = pd.read_csv(
                        __import__("io").BytesIO(
                            base64.b64decode(existing.json()["content"])
                        )
                    )
                    snapshot_status = "Saved pregame snapshot loaded"
                elif existing.status_code == 404:
                    # Do not save if any scheduled game has already started.
                    # Schedule statuses are more reliable than device time zones.
                    get_nhl_schedule.clear()
                    fresh_schedule = get_nhl_schedule()
                    all_pregame = snapshot_is_pregame(
                        fresh_schedule, set(daily_schedule["Game_ID"]),
                        datetime.now(ZoneInfo("UTC")),
                    )
                    if all_pregame and not (incomplete or reused or missing_defense or pending or missing_stats or missing_logs or missing):
                        payload = {
                            "message": f"Freeze NHL pregame rankings for {selected_date}",
                            "content": base64.b64encode(
                                snapshot_df.to_csv(index=False).encode("utf-8")
                            ).decode("ascii"),
                        }
                        created = requests.put(
                            snapshot_api, headers=snapshot_headers,
                            json=payload, timeout=15,
                        )
                        if created.status_code == 201:
                            stored_snapshot = snapshot_df.copy()
                            snapshot_status = "Pregame snapshot saved automatically"
                        else:
                            snapshot_status = (
                                f"Automatic save unavailable (HTTP {created.status_code})"
                            )
                    elif all_pregame:
                        snapshot_status = "Pregame save paused while NHL data is incomplete"
                    else:
                        snapshot_status = "No frozen snapshot: slate started or pregame status could not be verified"
                else:
                    snapshot_status = (
                        f"Snapshot lookup unavailable (HTTP {existing.status_code})"
                    )
            except (requests.RequestException, ValueError, KeyError) as exc:
                snapshot_status = f"Snapshot service unavailable: {type(exc).__name__}"
        if stored_snapshot is not None:
            st.session_state[snapshot_cache_key] = stored_snapshot.copy()
        st.caption(f"Automatic tracking: {snapshot_status}. Snapshots are never overwritten.")
        st.caption(
            "Automatic saving requires GITHUB_TOKEN in Streamlit Secrets and "
            "the app to run before the first game starts. Manual CSV remains available."
        )
        if stored_snapshot is not None:
            st.subheader("🎯 Frozen Pregame Performance")
            try:
                completed = {}
                for gid in pd.to_numeric(
                    stored_snapshot["Game_ID"], errors="coerce"
                ).dropna().astype(int).unique():
                    box = get_game_data(int(gid))
                    if str(box.get("gameState", "")).upper() not in ("OFF", "FINAL"):
                        continue
                    by_game = box.get("playerByGameStats") or {}
                    if not by_game:
                        continue
                    goals = {}
                    for side in ("awayTeam", "homeTeam"):
                        for group in ("forwards", "defense"):
                            for p in by_game.get(side, {}).get(group, []):
                                if p.get("playerId") is not None:
                                    goals[int(p["playerId"])] = int(p.get("goals") or 0)
                    completed[int(gid)] = goals
                frozen = stored_snapshot.copy()
                frozen["Game_ID"] = pd.to_numeric(frozen["Game_ID"], errors="coerce")
                frozen["Player_ID"] = pd.to_numeric(frozen["Player_ID"], errors="coerce")
                frozen = frozen.dropna(subset=["Game_ID", "Player_ID"])
                frozen = frozen[frozen["Game_ID"].isin(completed)].copy()
                if frozen.empty:
                    st.info("Frozen rankings saved; waiting for completed games.")
                else:
                    frozen["Actual Goals"] = frozen.apply(
                        lambda row: completed[int(row["Game_ID"])].get(
                            int(row["Player_ID"]), 0
                        ), axis=1
                    )
                    frozen["Scored"] = frozen["Actual Goals"] > 0
                    frozen = add_pregame_qualifiers(frozen)
                    render_qualifier_performance(frozen)
                    for label, mask in (
                        ("Overall Top 5", frozen["Overall Rank"] <= 5),
                        ("Top 3 per team", frozen["Team Rank"] <= 3),
                    ):
                        group = frozen[mask]
                        if len(group):
                            st.write(
                                f"{label}: {int(group['Scored'].sum())}/"
                                f"{len(group)} scored ({group['Scored'].mean():.1%})"
                            )
                    st.dataframe(
                        frozen[[
                            "Player", "Pos", "Team", "Overall Rank", "Team Rank",
                            "Hammer", "Longshot", "Goal Match", "Goal Threat",
                            "Final Anytime", "Bet Tier", "Actual Goals", "Scored"
                        ]].sort_values("Overall Rank"),
                        use_container_width=True, hide_index=True,
                    )
            except (KeyError, ValueError, TypeError) as exc:
                st.warning(f"Frozen snapshot could not be scored: {exc}")

        st.download_button(
            "💾 Save Pregame Rankings (CSV)",
            data=snapshot_df.to_csv(index=False).encode("utf-8"),
            file_name=f"nhl_pregame_{selected_date}.csv",
            mime="text/csv",
            help="Save before games start; downloading again later may capture updated rankings.",
        )

        uploaded_snapshot = st.file_uploader(
            "Upload a saved pregame rankings CSV to check actual goals",
            type=["csv"],
            key="nhl_goal_tracking_upload",
        )
        if uploaded_snapshot is not None:
            try:
                saved = pd.read_csv(uploaded_snapshot)
                required = {"Date", "Game_ID", "Player_ID", "Player", "Team",
                            "Overall Rank", "Team Rank", "Bet Tier", "Goal Threat",
                            "Goal Match", "Final Anytime", "Goalie Match"}
                missing = required - set(saved.columns)
                if missing:
                    st.error("Snapshot is missing columns: " + ", ".join(sorted(missing)))
                else:
                    saved["Game_ID"] = pd.to_numeric(saved["Game_ID"], errors="coerce")
                    saved["Player_ID"] = pd.to_numeric(saved["Player_ID"], errors="coerce")
                    if saved["Game_ID"].isna().any() or saved["Player_ID"].isna().any():
                        st.error("Snapshot contains missing or invalid game/player IDs.")
                    else:
                        saved["Game_ID"] = saved["Game_ID"].astype(int)
                        saved["Player_ID"] = saved["Player_ID"].astype(int)
                        game_goals = {}
                        incomplete = []
                        for gid in saved["Game_ID"].unique():
                            result = get_game_data(int(gid))
                            state = str(result.get("gameState", "")).upper()
                            by_game = result.get("playerByGameStats") or {}
                            if state not in ("OFF", "FINAL") or not by_game:
                                incomplete.append(str(gid))
                                continue
                            goals_by_id = {}
                            for side in ("awayTeam", "homeTeam"):
                                for group in ("forwards", "defense"):
                                    for skater in by_game.get(side, {}).get(group, []):
                                        pid = skater.get("playerId")
                                        if pid is not None:
                                            goals_by_id[int(pid)] = int(skater.get("goals") or 0)
                            game_goals[int(gid)] = goals_by_id
                        if incomplete:
                            st.warning(
                                "Results not final for game IDs: " + ", ".join(incomplete)
                                + ". Only completed games are included below."
                            )
                        checked = saved[saved["Game_ID"].isin(game_goals)].copy()
                        if checked.empty:
                            st.info("No completed games with available boxscore stats yet.")
                        else:
                            checked["Actual Goals"] = checked.apply(
                                lambda row: game_goals[row["Game_ID"]].get(row["Player_ID"], 0),
                                axis=1,
                            )
                            checked["Scored"] = checked["Actual Goals"] > 0
                            checked = add_pregame_qualifiers(checked)
                            render_qualifier_performance(checked)
                            st.metric("Tracked players", len(checked))
                            st.metric("Goal scorers in snapshot", int(checked["Scored"].sum()))
                            top_five = checked[checked["Team Rank"] <= 5]
                            elite = checked[checked["Bet Tier"].astype(str).str.contains("ELITE", na=False)]
                            strong = checked[checked["Bet Tier"].astype(str).str.contains("STRONG", na=False)]
                            st.write(
                                f"Top-5 hit rate: {top_five['Scored'].mean():.1%} "
                                f"({int(top_five['Scored'].sum())}/{len(top_five)})"
                                if len(top_five) else "Top-5 hit rate: N/A"
                            )
                            st.write(
                                f"Elite hit rate: {elite['Scored'].mean():.1%} "
                                f"({int(elite['Scored'].sum())}/{len(elite)})"
                                if len(elite) else "Elite hit rate: N/A"
                            )
                            st.write(
                                f"Strong hit rate: {strong['Scored'].mean():.1%} "
                                f"({int(strong['Scored'].sum())}/{len(strong)})"
                                if len(strong) else "Strong hit rate: N/A"
                            )
                            result_cols = [
                                "Date", "Player", "Pos", "Team", "Team Rank", "Overall Rank",
                                "Hammer", "Longshot", "Goal Match", "Goal Threat",
                                "Final Anytime", "Bet Tier", "Goalie Match", "Actual Goals", "Scored"
                            ]
                            st.dataframe(
                                checked[result_cols].sort_values(
                                    ["Actual Goals", "Overall Rank"], ascending=[False, True]
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                            st.download_button(
                                "📥 Download Scored Results",
                                checked.to_csv(index=False).encode("utf-8"),
                                file_name="nhl_scored_results.csv",
                                mime="text/csv",
                            )
            except (ValueError, KeyError, pd.errors.ParserError) as exc:
                st.error(f"Could not process the snapshot: {exc}")
    elif not pending:
        st.warning("No skater data available. Refresh to retry the NHL feed.")
       

  




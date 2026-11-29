#!/usr/bin/env python3
"""Scott Graph MCP server — unified 'what Scott said, where, and when'.

DUMMY-PROOF DESIGN (for small/weak models):
  * Every tool is wrapped so it can NEVER throw — errors become plain-text replies.
  * Tool docstrings are plain English with clear "USE THIS WHEN..." guidance + examples.
  * All inputs are simple strings with safe defaults; dates accept YYYY-MM-DD.
  * Outputs are short, scannable plain text (hard-capped) a small model can read.
  * A `scott_help` tool lets a model discover the right tool without guessing.

Graph: (Scott:Person)-[:SPOKE]->(Utterance) etc., built by enrich_scott_unify.py.
Run: python scott_graph_mcp.py   (stdio MCP server)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("scott-graph")


# ---------------------------------------------------------------------------
# Read-only enforcement — this server is a VIEW of the graph. Tools pick a
# fixed query, but a future edit (or a prompt-injected tool result) must never
# be able to write. Every query funnels through one choke point below.
# ---------------------------------------------------------------------------
_MUTATING_CYPHER = re.compile(
    r"\b(?:CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|COPY|LOAD\s+CSV|FOREACH)\b",
    re.IGNORECASE,
)


def _assert_readonly(query: str) -> str:
    """Fail closed on mutating Cypher; return a valid read query unchanged."""
    if not isinstance(query, str):
        raise ValueError("Cypher query must be a string")
    hit = _MUTATING_CYPHER.search(query)
    if hit:
        raise ValueError(f"read-only violation: mutating Cypher keyword {hit.group(0).upper()!r}")
    return query


class _ReadOnlySession:
    """Session proxy that validates every query before it reaches Neo4j."""

    def __init__(self, session):
        self._session = session

    def run(self, query, **parameters):
        return self._session.run(_assert_readonly(query), **parameters)

    def __getattr__(self, name):
        return getattr(self._session, name)


class _ReadOnlyDriver:
    """Driver proxy: every ``session()`` handed to a tool is read-only."""

    def __init__(self, driver):
        self._driver = driver

    def session(self, *args, **kwargs):
        return _ReadOnlySession(self._driver.session(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._driver, name)


# ---------------------------------------------------------------------------
# Safe DB helpers — a weak model must never see a stack trace.
# ---------------------------------------------------------------------------
def _driver():
    import neo4j

    from auto_ingest_config import get_neo4j_config
    cfg = get_neo4j_config()
    drv = neo4j.GraphDatabase.driver(cfg["uri"], auth=(cfg["user"], cfg["password"]))
    return _ReadOnlyDriver(drv), cfg.get("db")


def _safe(fn):
    """Wrap a tool body: catch ALL errors, return a helpful plain-text string."""
    import functools
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - intentionally swallow for dumb models
            return (f"[scott-graph error] Could not answer. Reason: {type(e).__name__}: "
                    f"{str(e)[:200]}\nTry a simpler query, or call scott_help.")
    return wrapped


def _cap(n, lo=1, hi=100):
    try:
        return int(max(lo, min(hi, int(n))))
    except Exception:
        return 20


def _norm_date(s: str) -> str:
    """Accept '2026-06-14' or 'June 14 2026' etc. Best-effort -> YYYY-MM-DD.

    Invalid / impossible dates return "" so callers reply with the friendly
    "give a date" hint instead of sending nonsense to Neo4j (weak models often
    emit things like '2026-13-45' or '2026-06-14??').
    """
    s = (s or "").strip()
    if not s:
        return ""
    from datetime import datetime
    # Already ISO-shaped: validate it really is a calendar date.
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            return ""
    # Try month-name / slash parsing
    for fmt in ("%B %d %Y", "%b %d %Y", "%B %d, %Y", "%b %d, %Y", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""  # unparseable -> caller shows friendly "give a date" message


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@mcp.tool()
@_safe
def scott_help() -> str:
    """USE THIS FIRST if you are unsure which tool to call. Lists the available
    tools in plain English with examples. Call scott_help when you don't know
    what to do, or before answering a question about Scott."""
    return (
        "SCOTT GRAPH — what Scott said, where, and when.\n"
        "Available tools (call ONE that matches the question):\n"
        "1) scott_said_about(concept) — 'What did Scott say about X?'\n"
        "     example: scott_said_about('audio')\n"
        "2) scott_said_at(place) — 'What did Scott say in/at X?'\n"
        "     example: scott_said_at('Park City')\n"
        "3) scott_activity_on(date) — 'What did Scott do on DATE?'\n"
        "     example: scott_activity_on('2026-06-14')\n"
        "4) scott_search_said(words) — 'Find when Scott said these words'\n"
        "     example: scott_search_said('the call')\n"
        "5) scott_timeline() — 'Where has Scott been? List his places.'\n"
        "6) find_speaker(name, trip?) — 'Who is SPEAKER X / find a speaker in TRIP?'\n"
        "     example: find_speaker('Scott')\n"
        "7) who_was_with(date) — 'Who was Scott WITH on DATE?'\n"
        "     example: who_was_with('2026-06-14')\n"
        "8) scott_help() — show this list again.\n"
        "All inputs are simple words or a date like 2026-06-14. Keep limit small (5-20)."
    )


@mcp.tool()
@_safe
def scott_said_about(concept: str, limit: int = 10) -> str:
    """USE WHEN: someone asks what Scott SPOKE or SAID about a topic, subject,
    skill, or concept (e.g. 'audio', 'neo4j', 'skiing').
    Inputs: concept = the topic word(s); limit = max results (default 10, max 100).
    Example: scott_said_about('audio')"""
    concept = (concept or "").strip()
    if not concept:
        return "Please give a topic, e.g. scott_said_about('audio')."
    limit = _cap(limit)
    drv, db = _driver()
    try:
        rows = drv.session(database=db).run(
            """
            MATCH (s:Person {name:'Scott'})-[:SPOKE]->(u:Utterance)-[m:MENTIONS]->(c:Concept)
            WHERE c.name CONTAINS $c
            RETURN u.text AS text, u.created_at AS when, round(m.score,3) AS score
            ORDER BY m.score DESC LIMIT $lim
            """, c=concept, lim=limit,
        ).data()
    finally:
        drv.close()
    if not rows:
        return f"Scott did not speak about '{concept}' in the linked graph."
    out = [f"Scott spoke about '{concept}' — {len(rows)} result(s):"]
    for r in rows:
        when = r["when"].isoformat()[:19] if r.get("when") else "unknown date"
        out.append(f"- [{when}] {r['text'][:300]}")
    return "\n".join(out)


@mcp.tool()
@_safe
def scott_said_at(place: str, limit: int = 10) -> str:
    """USE WHEN: someone asks what Scott SAID at a location/place (e.g. 'Park City',
    'Boone', 'South End', 'Denver'). Finds utterances whose time matches a PhoneLog
    recorded at that place.
    Inputs: place = place name word(s); limit = max results (default 10, max 100).
    Example: scott_said_at('Park City')"""
    place = (place or "").strip()
    if not place:
        return "Please give a place, e.g. scott_said_at('Boone')."
    limit = _cap(limit)
    drv, db = _driver()
    try:
        # Primary: use materialized Utterance->AT_PLACE edges (Phase 2, DST-correct).
        rows = drv.session(database=db).run(
            """
            MATCH (s:Person {name:'Scott'})-[:SPOKE]->(u:Utterance)-[:AT_PLACE]->(pl:SummaryPlace)
            WHERE pl.name CONTAINS $place
            RETURN u.text AS text, u.created_at AS when, pl.name AS place
            LIMIT $lim
            """, place=place, lim=limit,
        ).data()
        # Fallback (utterances with no place edge yet): time-resolved join via PhoneLog.
        if not rows:
            rows = drv.session(database=db).run(
                """
                MATCH (s:Person {name:'Scott'})-[:SPOKE]->(u:Utterance)
                  WHERE NOT (u)-[:AT_PLACE]->()
                MATCH (p:PhoneLog)-[:AT_PLACE]->(pl:SummaryPlace)
                WHERE pl.name CONTAINS $place
                  AND p.epoch_millis >= datetime(u.created_at).epochMillis - 3600000
                  AND p.epoch_millis <= datetime(u.created_at).epochMillis + 3600000
                WITH u, pl, abs(p.epoch_millis - datetime(u.created_at).epochMillis) AS d
                ORDER BY d
                RETURN DISTINCT u.text AS text, u.created_at AS when, pl.name AS place
                LIMIT $lim
                """, place=place, lim=limit,
            ).data()
    finally:
        drv.close()
    if not rows:
        return f"No utterances resolved to a place matching '{place}'."
    out = [f"What Scott said at '{place}' — {len(rows)} result(s):"]
    for r in rows:
        when = r["when"].isoformat()[:19] if r.get("when") else "unknown date"
        out.append(f"- [{when}] {r['text'][:300]}")
    return "\n".join(out)


@mcp.tool()
@_safe
def scott_activity_on(date_str: str, limit: int = 10) -> str:
    """USE WHEN: someone asks what Scott did / said / wrote ON a specific date.
    Inputs: date_str = a date like '2026-06-14' (also accepts 'June 14 2026');
    limit = max results (default 10, max 100).
    Example: scott_activity_on('2026-06-14')"""
    d = _norm_date(date_str)
    if not d:
        return "Please give a date, e.g. scott_activity_on('2026-06-14')."
    limit = _cap(limit)
    drv, db = _driver()
    try:
        spoke = drv.session(database=db).run(
            """
            MATCH (s:Person {name:'Scott'})-[:SPOKE]->(u:Utterance)
            WITH u, substring(toString(u.created_at), 0, 10) AS ud
            WHERE ud = $d
            RETURN u.text AS text, u.created_at AS when
            ORDER BY u.created_at LIMIT $lim
            """, d=d, lim=limit,
        ).data()
        wrote = drv.session(database=db).run(
            """
            MATCH (s:Person {name:'Scott'})-[:WROTE]->(sm:Summary)
            WITH sm, substring(toString(sm.created_at), 0, 10) AS sd
            WHERE sd = $d
            RETURN sm.text AS text, sm.created_at AS when
            ORDER BY sm.created_at LIMIT $lim
            """, d=d, lim=limit,
        ).data()
    finally:
        drv.close()
    if not spoke and not wrote:
        return f"No activity found for {d}."
    out = [f"Scott on {d}:"]
    out.append(f"SAID ({len(spoke)}):")
    for r in spoke:
        when = r["when"].isoformat()[:19] if r.get("when") else "?"
        out.append(f"- [{when}] {r['text'][:300]}")
    out.append(f"WROTE ({len(wrote)}):")
    for r in wrote:
        when = r["when"].isoformat()[:19] if r.get("when") else "?"
        out.append(f"- [{when}] {r['text'][:300]}")
    return "\n".join(out)


@mcp.tool()
@_safe
def scott_search_said(query: str, limit: int = 10) -> str:
    """USE WHEN: you want to FIND a specific thing Scott said by searching his
    spoken words (e.g. 'the call', 'Junior', 'ski').
    Inputs: query = the words to find; limit = max results (default 10, max 100).
    Example: scott_search_said('the call')"""
    query = (query or "").strip()
    if not query:
        return "Please give words to search, e.g. scott_search_said('ski')."
    limit = _cap(limit)
    drv, db = _driver()
    try:
        rows = drv.session(database=db).run(
            """
            MATCH (s:Person {name:'Scott'})-[:SPOKE]->(u:Utterance)
            WHERE u.text CONTAINS $q
            RETURN u.text AS text, u.created_at AS when
            ORDER BY u.created_at DESC LIMIT $lim
            """, q=query, lim=limit,
        ).data()
    finally:
        drv.close()
    if not rows:
        return f"No spoken utterances match '{query}'."
    out = [f"Scott said (matching '{query}') — {len(rows)} result(s):"]
    for r in rows:
        when = r["when"].isoformat()[:19] if r.get("when") else "unknown date"
        out.append(f"- [{when}] {r['text'][:300]}")
    return "\n".join(out)


@mcp.tool()
@_safe
def scott_timeline(limit: int = 15) -> str:
    """USE WHEN: someone asks WHERE Scott has been, or for his list of places /
    travel history. No inputs needed (limit optional, default 15, max 200).
    Example: scott_timeline()"""
    limit = _cap(limit, lo=1, hi=200)
    drv, db = _driver()
    try:
        rows = drv.session(database=db).run(
            """
            MATCH (s:Person {name:'Scott'})-[:COMMUNICATED_VIA]->(p:PhoneLog)-[:AT_PLACE]->(pl:SummaryPlace)
            RETURN pl.name AS place, pl.place_role AS role, count(p) AS pings
            ORDER BY pings DESC LIMIT $lim
            """, lim=limit,
        ).data()
    finally:
        drv.close()
    if not rows:
        return "No place history yet (PhoneLog->AT_PLACE may still be running)."
    out = ["Scott's places (by how much time spent):"]
    for r in rows:
        role = r.get("role") or "place"
        out.append(f"- {r['place']} [{role}]: {r['pings']:,} pings")
    return "\n".join(out)


@mcp.tool()
@_safe
def find_speaker(name: str, trip: str = "") -> str:
    """USE WHEN: you want to find a specific person/speaker and where they appear,
    optionally scoped to one Trip (e.g. 'Dashcam_1756390890239'). Uses the existing
    IN_TRIP edges and is_me anchor so it resolves global speaker identity.
    Inputs: name = speaker name/label to match (e.g. 'Scott'); trip = optional Trip
    key to scope the search. Example: find_speaker('Scott', 'Dashcam_1756390890239')"""
    name = (name or "").strip()
    if not name:
        return "Please give a speaker name, e.g. find_speaker('Scott')."
    trip = (trip or "").strip()
    drv, db = _driver()
    try:
        if trip:
            rows = drv.session(database=db).run(
                """
                MATCH (t:Trip {key:$trip})
                MATCH (c:DashcamClip)-[:IN_TRIP]->(t)
                MATCH (tr:Transcription)-[:FOR_CLIP]->(c)
                MATCH (tr)-[:HAS_SEGMENT]->(s:Segment)-[m:SPOKEN_BY]->(sp:Speaker)
                MATCH (sp)-[:SAME_PERSON]->(g:GlobalSpeaker)
                WHERE g.label CONTAINS $name OR g.name CONTAINS $name
                   OR g.person_id CONTAINS $name OR sp.label CONTAINS $name
                RETURN DISTINCT g.id AS gid, coalesce(g.label, g.name) AS who,
                       coalesce(g.is_me, false) AS is_me, count(s) AS segs
                ORDER BY segs DESC LIMIT 20
                """, name=name, trip=trip,
            ).data()
        else:
            rows = drv.session(database=db).run(
                """
                MATCH (g:GlobalSpeaker)
                WHERE g.label CONTAINS $name OR g.name CONTAINS $name
                   OR g.person_id CONTAINS $name
                OPTIONAL MATCH (g)<-[:SAME_PERSON]-(sp:Speaker)
                WITH g, count(sp) AS spk
                RETURN g.id AS gid, coalesce(g.label, g.name) AS who,
                       coalesce(g.is_me, false) AS is_me, spk AS segs
                ORDER BY spk DESC LIMIT 20
                """, name=name,
            ).data()
    finally:
        drv.close()
    if not rows:
        scope = f" in trip {trip}" if trip else ""
        return f"No GlobalSpeaker matching '{name}'{scope}."
    out = [f"Speakers matching '{name}'" + (f" in {trip}" if trip else "") + ":"]
    for r in rows:
        me = " [is_me]" if r.get("is_me") else ""
        out.append(f"- {r['who']}{me} (gid={r['gid']}, linked Speakers={r['segs']})")
    return "\n".join(out)


@mcp.tool()
@_safe
def who_was_with(scott_date: str, limit: int = 20) -> str:
    """USE WHEN: someone asks who Scott was with / which other speakers shared
    clips with him on a given DATE. Uses the Scott is_me anchor + IN_TRIP + per-clip
    co-occurrence.
    Inputs: scott_date = a date like '2026-06-14'; limit = max companions (max 100).
    Example: who_was_with('2026-06-14')"""
    d = _norm_date(scott_date)
    if not d:
        return "Please give a date, e.g. who_was_with('2026-06-14')."
    limit = _cap(limit)
    drv, db = _driver()
    try:
        # 1) find clips containing the Scott is_me anchor on the date
        # 2) find other speakers in those same clips
        rows = drv.session(database=db).run(
            """
            MATCH (me:GlobalSpeaker {is_me:true})<-[:SAME_PERSON]-(sp_me:Speaker)
            MATCH (sp_me)<-[:SPOKEN_BY]-(s0:Segment)<-[:HAS_SEGMENT]-(tr0:Transcription)-[:FOR_CLIP]->(c:DashcamClip)
            WHERE substring(toString(tr0.started_at),0,10) = $d
            MATCH (c)<-[:FOR_CLIP]-(tr:Transcription)-[:HAS_SEGMENT]->(s:Segment)<-[m:SPOKEN_BY]-(sp:Speaker)
            WHERE sp <> sp_me
            MATCH (sp)-[:SAME_PERSON]->(g:GlobalSpeaker)
            RETURN coalesce(g.label, g.name, sp.label) AS who, g.id AS gid,
                   coalesce(g.is_me, false) AS is_me, count(DISTINCT c) AS clips
            ORDER BY clips DESC LIMIT $lim
            """, d=d, lim=limit,
        ).data()
    finally:
        drv.close()
    if not rows:
        return f"No co-occurring speakers found with Scott on {d}."
    out = [f"Who was with Scott on {d}:"]
    for r in rows:
        me = " [is_me]" if r.get("is_me") else ""
        out.append(f"- {r['who']}{me} (clips={r['clips']}, gid={r['gid']})")
    return "\n".join(out)


if __name__ == "__main__":
    mcp.run(transport="stdio")

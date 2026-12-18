#!/usr/bin/env python3
"""
soulpatch — let an AI agent slowly learn a person's voice, preferences and
projects from real conversations, and grow a *bounded* persona that the human
reviews and can veto.

Design rules (the whole point of the tool):
  * Nothing becomes durable without an explicit human approval.
  * Every learned line keeps its evidence (the quote it came from).
  * The persona is a small, capped file — it cannot bloat the prompt.
  * Every apply is snapshotted, so any drift can be reverted.

Stdlib only. Works with a local Ollama server (default) or any OpenAI-compatible
/v1/chat/completions endpoint.

Usage
-----
  soulpatch.py collect [--days 14]          # read recent sessions -> digest
  soulpatch.py distill                      # digest -> candidate proposals
  soulpatch.py run [--days 14]              # collect + distill (stages, never applies)
  soulpatch.py list                         # pending proposals
  soulpatch.py approve 3 5 | reject 4       # decide on proposals by id
  soulpatch.py apply [--dry-run]            # merge approved -> persona.md
  soulpatch.py show | install | history | revert [N]
  soulpatch.py stats
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sqlite3
import sys
import textwrap
import urllib.error
import urllib.request
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state"
PERSONA = STATE / "persona.md"
PROPOSALS = STATE / "proposals.json"
DIGEST = STATE / "digest.json"
HISTORY = STATE / "history"
CONFIG = ROOT / "config.json"

HERMES_DB = HOME / ".hermes" / "state.db"
SOUL = HOME / ".hermes" / "SOUL.md"
MARK_START = "<!-- soulpatch:start -->"
MARK_END = "<!-- soulpatch:end -->"

SECTIONS = ["Voice", "Working style", "Projects", "Preferences"]

DEFAULTS = {
    "backend": "ollama",                     # ollama | openai
    "ollama_url": "http://127.0.0.1:11434",
    "model": "abliterated-3b-40k",
    "openai_url": "http://127.0.0.1:11434/v1",
    "openai_key": "ollama",
    "days": 14,
    "max_digest_chars": 12000,
    "messages_per_session": 10,
    "max_persona_lines": 28,
    "min_confidence": 0.5,
    "max_line_chars": 180,
}


# --------------------------------------------------------------------------- #
# config / state helpers
# --------------------------------------------------------------------------- #
def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        try:
            cfg.update(json.loads(CONFIG.read_text()))
        except json.JSONDecodeError as e:
            die(f"config.json is not valid JSON: {e}")
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n")


def die(msg: str, code: int = 1):
    print(f"soulpatch: {msg}", file=sys.stderr)
    raise SystemExit(code)


def ensure_state() -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    HISTORY.mkdir(parents=True, exist_ok=True)
    if not PERSONA.exists():
        PERSONA.write_text(render_persona({}))


def today() -> str:
    return dt.date.today().isoformat()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


# --------------------------------------------------------------------------- #
# 1. collect — read Hermes sessions, build a compact digest
# --------------------------------------------------------------------------- #
USER_NOISE = re.compile(
    r"^(?:\[(?:IMPORTANT|CONTEXT|System|MODE|SILENT)[^\]]*\]|@file:|<memory-context>|"
    r"\[SILENT\]|\[IMPORTANT:|You are running as a scheduled cron|System note:|"
    r"Context from the interrupted|Cronjob Response|\[OUT-OF-BAND|OUT-OF-BAND USER MESSAGE)",
    re.I,
)


def read_sessions(days: int) -> list[dict]:
    if not HERMES_DB.exists():
        die(f"no Hermes database at {HERMES_DB}")
    since = (dt.datetime.now() - dt.timedelta(days=days)).timestamp()
    uri = f"file:{HERMES_DB}?immutable=1"
    con = sqlite3.connect(uri, uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    seen: set[str] = set()
    try:
        rows = con.execute(
            """
            SELECT s.id, s.title, s.started_at, s.cwd, s.model,
                   MAX(m.timestamp) AS last, COUNT(m.id) AS n
              FROM sessions s
              JOIN messages m ON m.session_id = s.id
             WHERE m.timestamp >= ?
               AND m.role = 'user'
             GROUP BY s.id
             ORDER BY last DESC
             LIMIT 80
            """,
            (since,),
        ).fetchall()
        out = []
        for r in rows:
            msgs = con.execute(
                """
                SELECT content, timestamp FROM messages
                 WHERE session_id = ? AND role = 'user'
                 ORDER BY timestamp
                """,
                (r["id"],),
            ).fetchall()
            texts, hours = [], []
            for m in msgs:
                if not m["content"]:
                    continue
                t = " ".join(str(m["content"]).split())
                if len(t) < 12 or USER_NOISE.match(t):
                    continue
                n = norm(t)
                if n in seen:
                    continue
                seen.add(n)
                texts.append(t[:400])
                try:
                    hours.append(dt.datetime.fromtimestamp(m["timestamp"]).hour)
                except (TypeError, ValueError, OSError):
                    pass
            if not texts:
                continue
            out.append(
                {
                    "id": r["id"],
                    "title": r["title"] or "",
                    "date": dt.datetime.fromtimestamp(r["started_at"]).strftime("%Y-%m-%d"),
                    "cwd": r["cwd"] or "",
                    "user_messages": texts,
                    "hours": hours,
                }
            )
        return out
    finally:
        con.close()


def cmd_collect(args, cfg):
    ensure_state()
    days = args.days or cfg["days"]
    sessions = read_sessions(days)
    if not sessions:
        die(f"no user messages in the last {days} days")
    budget = cfg["max_digest_chars"]
    chunks, used = [], 0
    for s in sessions:                                   # newest first
        head = f"### {s['date']} — {s['title'][:70] or s['id']}"
        body = "\n".join(f"- {t}" for t in s["user_messages"][: cfg["messages_per_session"]])
        block = head + "\n" + body
        if used + len(block) > budget:
            if not chunks:
                chunks.append(block[:budget])
            break
        chunks.append(block)
        used += len(block)
    digest = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "days": days,
        "session_count": len(chunks),
        "message_count": sum(len(s["user_messages"]) for s in sessions),
        "text": "\n\n".join(chunks),
    }
    DIGEST.write_text(json.dumps(digest, indent=2))
    print(
        f"digest: {digest['session_count']} sessions, "
        f"{digest['message_count']} user messages, {len(digest['text'])} chars "
        f"-> {DIGEST.relative_to(ROOT)}"
    )


# --------------------------------------------------------------------------- #
# 1b. signals — deterministic, measurable traits (no model, no guessing)
# --------------------------------------------------------------------------- #
STOP = set("""the a an and or but if then so to of in on at for with from by as is are was were be been
this that these those it its i me my we you your he she they them do does did done can could would should
will just about like get got have has had not no yes ok okay please thanks thank make made want need
what when where which who how why all any some more most very much many also too only than there here
out up down over under again once now new old use used using one two three""".split())

JUNK_WORDS = set("""cron user users output input file files error image images message messages session
job jobs json md html png mp4 pdf zip data test tests log logs id ids dashboard
sudo https http wlan ping curl ssh apt git npm bash bin usr var tmp dev devtools
dont cant thats im ive youre lets gonna wanna""".split())

TOOL_WORDS = {
    "smartscan": "SmartScan (browser extension)",
    "zphisher": "zphisher phishing-simulation lab",
    "kali": "the Kali ARM vm",
    "ollama": "Ollama / local models",
    "hermes": "Hermes agent",
    "nmap": "nmap / LAN recon",
    "hashcat": "hashcat / WPA cracking",
    "wifite": "wifite",
    "ffmpeg": "ffmpeg / video work",
    "playwright": "Playwright",
    "firefox": "Firefox add-ons",
    "chrome": "Chrome extensions",
    "tiktok": "TikTok content",
    "roku": "Roku",
    "vmware": "VMware Fusion",
    "ethereum": "eth/crypto",
    "gumroad": "Gumroad",
}

CORRECTION = re.compile(r"\b(no|nope|stop|wrong|not that|i meant|instead|don't|dont|do not)\b", re.I)
BUILD_FIRST = re.compile(r"\b(just build|go ahead|build it|build out|do it|make it|ship it)\b", re.I)


def cmd_signals(args, cfg):
    ensure_state()
    days = args.days or cfg["days"]
    sessions = read_sessions(days)
    if not sessions:
        die("no sessions to measure")
    msgs = [t for s_ in sessions for t in s_["user_messages"]]
    n = len(msgs)
    if n < 20:
        die(f"only {n} messages — need at least 20 for honest measurements")

    cands = []

    def add(section, text, evidence, conf):
        cands.append({"section": section, "text": text, "evidence": evidence[:150], "confidence": conf})

    words = [len(m.split()) for m in msgs]
    words.sort()
    med = words[len(words) // 2]

    # voice: register
    lower = sum(1 for m in msgs if m[:1].islower()) / n
    punct_end = sum(1 for m in msgs if m.rstrip().endswith((".", "?", "!"))) / n
    if med <= 10:
        add("Voice", f"types short messages (median {med} words) — keep replies compact and skip preamble",
            min(msgs, key=len), 0.9)
    if lower > 0.6:
        add("Voice", f"usually types in lowercase ({lower:.0%} of messages) — casual register, no need for formal caps",
            next(m for m in msgs if m[:1].islower()), 0.85)
    if punct_end < 0.35:
        add("Voice", f"rarely ends messages with punctuation ({punct_end:.0%}) — terse, telegram style",
            next(m for m in msgs if not m.rstrip().endswith((".", "?", "!"))), 0.8)

    emoji = sum(1 for m in msgs if re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", m))
    if emoji >= 3:
        add("Voice", f"uses emoji occasionally ({emoji} of {n} messages) — matching one back is welcome", "", 0.75)

    swear = sum(1 for m in msgs if re.search(r"\b(fuck|shit|damn|hell|ass)\b", m, re.I))
    if swear >= 3:
        add("Voice", "swears casually — do not moralize or soften their language", "", 0.8)

    # working style
    corr = sum(1 for m in msgs if CORRECTION.search(m))
    if corr / n > 0.06:
        add("Working style", f"corrects with short 'no / stop / i meant' {corr} times — restate assumptions before acting",
            next(m for m in msgs if CORRECTION.search(m)), 0.85)
    bf = sum(1 for m in msgs if BUILD_FIRST.search(m))
    if bf >= 3:
        add("Working style", f"says 'go ahead / just build it' {bf} times — prefers execution over proposals",
            next(m for m in msgs if BUILD_FIRST.search(m)), 0.85)
    asks = sum(1 for m in msgs if re.match(r"^(can|could|would) you\b", m, re.I))
    if asks / n > 0.25:
        add("Working style", f"phrases most work as 'can you …' ({asks / n:.0%}) — treat them as direct instructions, not questions",
            next(m for m in msgs if re.match(r"^(can|could) you\b", m, re.I)), 0.8)

    # projects: tool / topic mentions
    for key, label in TOOL_WORDS.items():
        hit = [m for m in msgs if key in m.lower()]
        if len(hit) >= 4:
            add("Projects", f"works on {label} ({len(hit)} mentions)", hit[0], 0.85)

    # keywords that are not tool names
    freq = {}
    for m in msgs:
        for w in re.findall(r"[a-z][a-z-]{3,}", m.lower()):
            if w in STOP or w in TOOL_WORDS or w in JUNK_WORDS:
                continue
            freq[w] = freq.get(w, 0) + 1
    for w, c in sorted(freq.items(), key=lambda kv: -kv[1])[:3]:
        if c >= max(6, n // 30) and len(w) >= 4:
            add("Preferences", f"keeps coming back to “{w}” ({c} mentions) — expect follow-up work there",
                next(m for m in msgs if w in m.lower()), 0.7)

    # time of day: measured from message timestamps
    hours = [h for s_ in sessions for h in s_.get("hours", [])]
    if len(hours) >= 30:
        late = sum(1 for h in hours if h >= 21 or h < 4)
        night_share = late / len(hours)
        if night_share >= 0.35:
            add("Preferences", f"works late — {night_share:.0%} of messages land between 21:00 and 04:00", "", 0.8)
        morning = sum(1 for h in hours if 5 <= h < 11) / len(hours)
        if morning >= 0.5:
            add("Preferences", f"does most work in the morning ({morning:.0%} of messages before 11:00)", "", 0.75)
    props = json.loads(PROPOSALS.read_text()) if PROPOSALS.exists() else []
    known = {norm(p["text"]) for p in props} | existing_lines()
    added = 0
    for c in cands:
        if looks_secret(c["text"]):
            continue
        if norm(c["text"]) in known:
            continue
        known.add(norm(c["text"]))
        c["id"] = next_id(props)
        c["status"] = "pending"
        c["proposed"] = today()
        c["source"] = f"measured from {n} messages / {len(sessions)} sessions"
        props.append(c)
        added += 1
    for i, p_ in enumerate(props, 1):
        p_["id"] = i
    PROPOSALS.write_text(json.dumps(props, indent=2) + "\n")
    print(f"signals: measured {n} messages across {len(sessions)} sessions -> {added} new candidate(s)")


# --------------------------------------------------------------------------- #
# 2. distill — ask a local model for candidate persona lines
# --------------------------------------------------------------------------- #
PROMPT = """You are a careful behaviour analyst. Below are real messages the USER typed to their AI assistant over the last {days} days.

Extract only things that are STABLE about this person and would change how an assistant should behave next time:
- Voice: how they like replies to sound (length, tone, emoji, profanity, directness).
- Working style: how they like work done (build first vs ask first, verification habits, pace).
- Projects: what they are actually building or working on, named concretely.
- Preferences: tools, formats, people, constraints, dislikes.

Hard rules:
- Max 8 items. Quality over quantity.
- Every item must be supported by a quote from the messages.
- NEVER include secrets: passwords, Wi-Fi keys, API keys, tokens, card numbers.
- No one-off task details ("fix the router today"). Only durable signal.
- If nothing is stable, return [].

Reply with ONLY a JSON array, no prose, no markdown fences:
[{{"section":"Voice|Working style|Projects|Preferences","text":"one short sentence, max 160 chars, written as a rule for the assistant","evidence":"quote from the messages, max 120 chars","confidence":0.0}}]

USER MESSAGES:
{digest}
"""

BULLET_PROMPT = """You are a careful behaviour analyst reading messages a USER typed to their AI assistant over the last {days} days.

Write up to 8 one-line rules describing what an assistant should know about this person. Use exactly this format, one rule per line, no numbering, no prose:

SECTION | rule for the assistant | evidence: short quote from the messages

SECTION must be exactly one of: Voice, Working style, Projects, Preferences
- Voice = how they want replies to sound (length, tone, emoji, directness, profanity)
- Working style = how they want work done (build first vs ask first, verify, pace)
- Projects = what they are actually building, named concretely
- Preferences = tools, formats, constraints, dislikes

Rules: each rule under 160 characters. Never include passwords, keys, tokens, Wi-Fi credentials, card numbers, or anything that looks like a secret. No one-off task chatter. If nothing is stable, output nothing.

MESSAGES:
{digest}
"""


def parse_bullets(raw: str) -> list[dict]:
    out = []
    for line in raw.splitlines():
        line = line.strip().lstrip("-*0123456789. ").strip()
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            continue
        section = parts[0].strip().title()
        if section not in SECTIONS:
            continue
        text = parts[1].strip()
        evidence = ""
        if len(parts) > 2:
            evidence = re.sub(r"^evidence\s*:\s*", "", parts[2], flags=re.I).strip().strip('"')
        if len(text) < 12:
            continue
        out.append({"section": section, "text": text[:200],
                    "evidence": evidence[:160], "confidence": 0.7})
    return out


def call_model(cfg, prompt: str, timeout: int = 240) -> str:
    if cfg["backend"] == "ollama":
        url = cfg["ollama_url"].rstrip("/") + "/api/chat"
        payload = {
            "model": cfg["model"],
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 16384},
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"Content-Type": "application/json"}
    else:
        url = cfg["openai_url"].rstrip("/") + "/chat/completions"
        payload = {
            "model": cfg["model"],
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['openai_key']}",
        }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except urllib.error.URLError as e:
        die(f"model call failed ({url}): {e}")
    if cfg["backend"] == "ollama":
        return (data.get("message") or {}).get("content", "")
    return ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")


def _fields_from_blob(blob: str) -> dict:
    """Last-resort parse: pull the fields out of a malformed JSON object."""
    def grab(name, cast=str):
        m = re.search(rf'"{name}"\s*:\s*"([^"]*)"', blob)
        if m:
            return cast(m.group(1))
        m = re.search(rf'"{name}"\s*:\s*([0-9.]+)', blob)
        return cast(m.group(1)) if m else None
    return {
        "section": grab("section"),
        "text": grab("text"),
        "evidence": grab("evidence"),
        "confidence": grab("confidence", float),
    }


def parse_candidates(raw: str) -> list[dict]:
    """Be forgiving: models wrap JSON in fences, add prose, or break quotes."""
    if not raw.strip():
        return []
    txt = re.sub(r"```(?:json)?", "", raw).strip()
    start, end = txt.find("["), txt.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []
    blob = txt[start : end + 1]
    items = None
    try:
        items = json.loads(blob)
    except json.JSONDecodeError:
        fixed = re.sub(r",\s*([\]}])", r"\1", blob)
        try:
            items = json.loads(fixed)
        except json.JSONDecodeError:
            items = None
    if items is None:
        # salvage object-by-object; a 3B model often emits one stray quote
        chunks = re.findall(r"\{[^{}]*\}", blob, re.S)
        items = [f for f in (_fields_from_blob(c) for c in chunks) if f.get("text")]
    if not isinstance(items, list):
        return []
    clean = []
    for it in items:
        if not isinstance(it, dict):
            continue
        section = str(it.get("section", "")).strip().title()
        text = " ".join(str(it.get("text", "")).split())
        if section not in SECTIONS or len(text) < 12:
            continue
        try:
            conf = float(it.get("confidence", 0.6))
        except (TypeError, ValueError):
            conf = 0.6
        clean.append(
            {
                "section": section,
                "text": text[:200],
                "evidence": " ".join(str(it.get("evidence", "")).split())[:160],
                "confidence": max(0.0, min(1.0, conf)),
            }
        )
    return clean


SECRET_PAT = re.compile(
    r"(passw|passwd|psk|wifi|wi-fi key|api[_ -]?key|token|secret|bearer |"
    r"sk-[A-Za-z0-9]|\b4[0-9]{12,18}\b|BEGIN [A-Z ]*KEY)",
    re.I,
)


def looks_secret(s: str) -> bool:
    return bool(SECRET_PAT.search(s))


def cmd_distill(args, cfg):
    ensure_state()
    if not DIGEST.exists():
        die("no digest yet — run `soulpatch.py collect` first")
    digest = json.loads(DIGEST.read_text())
    days = digest["days"]
    prompt = BULLET_PROMPT.format(days=days, digest=digest["text"])
    print(f"asking {cfg['model']} …", flush=True)
    raw = call_model(cfg, prompt)
    cands = parse_bullets(raw)
    if len(cands) < 2:                     # model ignored the bullet format
        raw2 = call_model(cfg, PROMPT.format(days=days, digest=digest["text"]))
        cands = cands + parse_candidates(raw2)
    if not cands:
        print("model returned no usable candidates. Raw head:")
        print(textwrap.indent(raw[:600] or "(empty)", "  "))
        return

    existing = existing_lines()
    props = json.loads(PROPOSALS.read_text()) if PROPOSALS.exists() else []
    known = {norm(p["text"]) for p in props} | existing
    added = 0
    for c in cands:
        if c["confidence"] < cfg["min_confidence"]:
            continue
        if looks_secret(c["text"]) or looks_secret(c["evidence"]):
            continue
        if norm(c["text"]) in known:
            continue
        known.add(norm(c["text"]))
        c["id"] = next_id(props)
        c["status"] = "pending"
        c["proposed"] = today()
        c["source"] = f"{digest['session_count']} sessions / {digest['days']}d"
        props.append(c)
        added += 1
    for i, p in enumerate(props, 1):
        p["id"] = i
    PROPOSALS.write_text(json.dumps(props, indent=2) + "\n")
    print(f"{added} new candidate(s) staged — review with `soulpatch.py list`")


def next_id(props: list[dict]) -> int:
    return max((p.get("id", 0) for p in props), default=0) + 1


# --------------------------------------------------------------------------- #
# 3. review — list / approve / reject
# --------------------------------------------------------------------------- #
def cmd_list(args, cfg):
    ensure_state()
    if not PROPOSALS.exists():
        print("nothing staged — run `soulpatch.py run`")
        return
    props = [p for p in json.loads(PROPOSALS.read_text()) if p.get("status") == "pending"]
    if not props:
        print("no pending proposals")
        return
    for p in props:
        print(f"[{p['id']}] {p['section']}  (conf {p['confidence']:.2f})")
        print(f"     + {p['text']}")
        if p.get("evidence"):
            print(f"     “{p['evidence']}”")
    print(f"\n{len(props)} pending · approve with `soulpatch.py approve <id…>`")


def set_status(ids: list[int], status: str) -> None:
    if not PROPOSALS.exists():
        die("nothing staged")
    props = json.loads(PROPOSALS.read_text())
    hit = 0
    for p in props:
        if p["id"] in ids:
            p["status"] = status
            p[f"{status}_on"] = today()
            hit += 1
    PROPOSALS.write_text(json.dumps(props, indent=2) + "\n")
    print(f"{hit} proposal(s) -> {status}")


def cmd_approve(args, cfg):
    set_status(args.ids, "approved")


def cmd_reject(args, cfg):
    set_status(args.ids, "rejected")


# --------------------------------------------------------------------------- #
# 4. persona file — render, parse, apply
# --------------------------------------------------------------------------- #
def render_persona(by_section: dict[str, list[dict]]) -> str:
    out = ["# Persona (learned, human-approved)", ""]
    out.append(
        "Each line below was proposed by the agent from real conversations and\n"
        "approved by the human. Keep it short — every line costs prompt space."
    )
    for sec in SECTIONS:
        out.append("")
        out.append(f"## {sec}")
        items = by_section.get(sec, [])
        if not items:
            out.append("_(nothing yet)_")
        for it in items:
            out.append(f"- {it['text']}  _(learned {it.get('added', '?')}, conf {it.get('confidence', 0):.2f})_")
    out.append("")
    return "\n".join(out)


def parse_persona(text: str) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {s: [] for s in SECTIONS}
    sec = None
    for line in text.splitlines():
        m = re.match(r"^## (.+)$", line.strip())
        if m:
            sec = m.group(1).strip()
            by.setdefault(sec, [])
            continue
        m = re.match(r"^- (.+?)\s+_\(learned ([^,]+), conf ([0-9.]+)\)_$", line.strip())
        if m and sec in by:
            by[sec].append(
                {"text": m.group(1).strip(), "added": m.group(2), "confidence": float(m.group(3))}
            )
    return by


def existing_lines() -> set[str]:
    if not PERSONA.exists():
        return set()
    by = parse_persona(PERSONA.read_text())
    return {norm(it["text"]) for items in by.values() for it in items}


def snapshot(reason: str) -> Path:
    HISTORY.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    dest = HISTORY / f"{stamp}-{reason}.md"
    if PERSONA.exists():
        shutil.copy2(PERSONA, dest)
    return dest


def cmd_apply(args, cfg):
    ensure_state()
    if not PROPOSALS.exists():
        die("nothing staged")
    props = json.loads(PROPOSALS.read_text())
    approved = [p for p in props if p.get("status") == "approved"]
    if not approved:
        print("nothing approved yet — `soulpatch.py approve <id>` first")
        return
    by = parse_persona(PERSONA.read_text()) if PERSONA.exists() else {s: [] for s in SECTIONS}
    have = {norm(it["text"]) for items in by.values() for it in items}
    added = 0
    for p in approved:
        if norm(p["text"]) in have:
            continue
        by.setdefault(p["section"], []).append(
            {"text": p["text"], "added": today(), "confidence": p["confidence"]}
        )
        have.add(norm(p["text"]))
        added += 1

    # cap the file so it can never bloat the prompt: keep highest confidence
    total = sum(len(v) for v in by.values())
    if total > cfg["max_persona_lines"]:
        flat = [(s, it) for s, items in by.items() for it in items]
        flat.sort(key=lambda t: -t[1].get("confidence", 0))
        keep = flat[: cfg["max_persona_lines"]]
        by = {s: [] for s in SECTIONS}
        for s, it in sorted(keep, key=lambda t: (SECTIONS.index(t[0]) if t[0] in SECTIONS else 9)):
            by.setdefault(s, []).append(it)

    rendered = render_persona(by)
    if args.dry_run:
        print("--- would write ---")
        print(rendered)
        return

    snapshot("apply")
    PERSONA.write_text(rendered)
    for p in props:
        if p.get("status") == "approved":
            p["status"] = "applied"
            p["applied_on"] = today()
    PROPOSALS.write_text(json.dumps(props, indent=2) + "\n")
    print(f"applied {added} line(s) -> {PERSONA.relative_to(ROOT)}  ({total} total)")
    if len(approved) != added:
        print(f"({len(approved) - added} were duplicates of existing lines)")


def cmd_show(args, cfg):
    ensure_state()
    print(PERSONA.read_text())


# --------------------------------------------------------------------------- #
# 5. install — inject a compact block into SOUL.md
# --------------------------------------------------------------------------- #
def persona_block() -> str:
    by = parse_persona(PERSONA.read_text()) if PERSONA.exists() else {}
    lines = []
    for sec in SECTIONS:
        items = by.get(sec, [])
        if not items:
            continue
        lines.append(f"{sec}:")
        lines.extend(f"  - {it['text']}" for it in items)
    if not lines:
        return ""
    body = "\n".join(lines)
    return (
        f"{MARK_START}\n"
        "# What this agent has learned about its person (human-approved)\n"
        f"{body}\n"
        f"{MARK_END}"
    )


def cmd_install(args, cfg):
    ensure_state()
    block = persona_block()
    if not block:
        die("persona is empty — nothing to install")
    text = SOUL.read_text() if SOUL.exists() else ""
    if MARK_START in text and MARK_END in text:
        pre = text.split(MARK_START)[0]
        post = text.split(MARK_END, 1)[1]
        new = pre + block + post
    else:
        new = text.rstrip() + "\n\n" + block + "\n"
    backup = SOUL.with_suffix(".md.bak-persona")
    shutil.copy2(SOUL, backup)
    SOUL.write_text(new)
    print(f"installed into {SOUL} (backup: {backup.name})")


# --------------------------------------------------------------------------- #
# 6. history / revert / stats
# --------------------------------------------------------------------------- #
def cmd_history(args, cfg):
    if not HISTORY.exists():
        print("no snapshots yet")
        return
    snaps = sorted(HISTORY.glob("*.md"))
    if not snaps:
        print("no snapshots yet")
        return
    for s in snaps[-20:]:
        print(f"{s.name}  ({s.stat().st_size} B)")


def cmd_revert(args, cfg):
    snaps = sorted(HISTORY.glob("*.md")) if HISTORY.exists() else []
    if not snaps:
        die("no snapshots to revert to")
    n = args.n or 1
    target = snaps[-n]
    snapshot("pre-revert")
    shutil.copy2(target, PERSONA)
    print(f"persona reverted to {target.name}")


def cmd_stats(args, cfg):
    ensure_state()
    by = parse_persona(PERSONA.read_text()) if PERSONA.exists() else {}
    total = sum(len(v) for v in by.values())
    props = json.loads(PROPOSALS.read_text()) if PROPOSALS.exists() else []
    pend = sum(1 for p in props if p.get("status") == "pending")
    print(f"persona lines : {total} / {cfg['max_persona_lines']}")
    for sec in SECTIONS:
        print(f"  {sec:<14} {len(by.get(sec, []))}")
    print(f"pending       : {pend}")
    print(f"installed     : {'yes' if SOUL.exists() and MARK_START in SOUL.read_text() else 'no'}")
    if DIGEST.exists():
        d = json.loads(DIGEST.read_text())
        print(f"last digest   : {d['generated']} · {d['session_count']} sessions")


def cmd_run(args, cfg):
    cmd_collect(args, cfg)
    cmd_signals(args, cfg)
    if not getattr(args, "no_llm", False):
        cmd_distill(args, cfg)
    print()
    cmd_list(args, cfg)


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(prog="soulpatch.py", description=__doc__.splitlines()[1])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("collect"); p.add_argument("--days", type=int); p.set_defaults(fn=cmd_collect)
    p = sub.add_parser("signals"); p.add_argument("--days", type=int); p.set_defaults(fn=cmd_signals)
    p = sub.add_parser("distill"); p.set_defaults(fn=cmd_distill)
    p = sub.add_parser("run"); p.add_argument("--days", type=int); p.add_argument("--no-llm", action="store_true"); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("list"); p.set_defaults(fn=cmd_list)
    p = sub.add_parser("approve"); p.add_argument("ids", nargs="+", type=int); p.set_defaults(fn=cmd_approve)
    p = sub.add_parser("reject"); p.add_argument("ids", nargs="+", type=int); p.set_defaults(fn=cmd_reject)
    p = sub.add_parser("apply"); p.add_argument("--dry-run", action="store_true"); p.set_defaults(fn=cmd_apply)
    p = sub.add_parser("show"); p.set_defaults(fn=cmd_show)
    p = sub.add_parser("install"); p.set_defaults(fn=cmd_install)
    p = sub.add_parser("history"); p.set_defaults(fn=cmd_history)
    p = sub.add_parser("revert"); p.add_argument("n", nargs="?", type=int); p.set_defaults(fn=cmd_revert)
    p = sub.add_parser("stats"); p.set_defaults(fn=cmd_stats)

    args = ap.parse_args(argv)
    cfg = load_config()
    ensure_state()
    args.fn(args, cfg)


if __name__ == "__main__":
    main()

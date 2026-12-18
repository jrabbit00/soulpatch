# soulpatch 🩹

**Your agent grows a soul — one approved line at a time.**

An agent that learns you slowly, with receipts, and only with your permission.

![soulpatch demo](demo/demo.gif)

Most "AI memory" tools store facts. `soulpatch` grows a *persona*: how you want
replies to sound, how you want work done, what you're actually building. It reads
your real conversations, proposes short rules, and waits. Nothing becomes permanent
until you approve it.

```
$ soulpatch run            # measure + propose (never applies)
[1] Voice  (conf 0.86)
     + usually types in lowercase (84% of messages) — casual register
     “how is the memory on my device”
[5] Working style  (conf 0.85)
     + says 'go ahead / just build it' 9 times — prefers execution over proposals
     “yes go ahead i changed my mind”
[7] Projects  (conf 0.85)
     + works on an ARM64 security VM (7 mentions)
     “my vm wont shut down normally”

$ soulpatch approve 1 5 7
$ soulpatch apply
applied 3 line(s) -> state/persona.md (8 total)

$ soulpatch install
installed into ~/.hermes/SOUL.md (backup: SOUL.md.bak-persona)
```

## Why it's different

| Most memory tools | soulpatch |
|---|---|
| Auto-write facts into a vector DB | Proposes rules, human approves each one |
| "Trust the model" | Measured signals first (deterministic, auditable) |
| Unbounded growth, silent drift | Capped file (28 lines), every line dated + confidence |
| Cloud-only | Runs against a local model; nothing leaves the machine by default |
| No undo | Every apply is snapshotted; `revert` restores any earlier state |

## Two extraction layers

1. **Signals (deterministic, no model)** — measures your messages: median length,
   lowercase ratio, punctuation habit, emoji/profanity use, correction rate,
   "just build it" rate, tool/topic mentions, time-of-day pattern. Evidence is the
   literal quote. Confidence 0.7–0.9 because it's counted, not guessed.
2. **Distillation (local LLM, optional)** — asks a small model for up to 8 durable
   rules in `SECTION | rule | evidence` form. Confidence 0.6–0.7. Runs on Ollama;
   tolerant parser survives the broken JSON small models emit.

## See it work

The GIF above is the real CLI: `run` measures and proposes, `approve` records your
decision, `apply` merges it, `install` writes the block into `~/.hermes/SOUL.md`.

It's generated from `demo/terminal.html` (a 17-second animated frame loop):

```bash
cd demo && python3 render.py          # needs playwright + chromium
ffmpeg -framerate 12 -i frames/f%04d.png \
  -vf "fps=12,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 demo.gif
```

## Install

```bash
# no dependencies — Python 3.10+ stdlib only
cd soulpatch
python3 soulpatch.py collect      # read ~/.hermes/state.db, build a digest
python3 soulpatch.py signals      # measured candidates
python3 soulpatch.py distill      # LLM candidates (optional)
python3 soulpatch.py list         # review
```

Config lives in `config.json`:

```json
{
  "backend": "ollama",              // or "openai" for any /v1/chat/completions endpoint
  "ollama_url": "http://127.0.0.1:11434",
  "model": "abliterated-3b-40k",
  "days": 14,
  "max_digest_chars": 12000,
  "messages_per_session": 10,
  "max_persona_lines": 28,
  "min_confidence": 0.5
}
```

## Commands

| command | what it does |
|---|---|
| `collect [--days N]` | read recent Hermes sessions → `state/digest.json` |
| `signals [--days N]` | deterministic trait measurement → proposals |
| `distill` | local-LLM candidate extraction → proposals |
| `run [--days N] [--no-llm]` | collect + signals (+ distill) — stages only |
| `list` / `approve <id…>` / `reject <id…>` | the review gate |
| `apply [--dry-run]` | merge approved → `state/persona.md`, snapshot first |
| `install` | inject a compact block into `~/.hermes/SOUL.md` between markers |
| `show` / `history` / `revert [N]` | inspect and undo |
| `stats` | line budget, pending count, install state |

## Safety rules baked in

- **Secrets never land in the persona.** Anything matching password/PSK/API-key/
  token/BEGIN KEY/card-number patterns is dropped before staging.
- **Prompt space is capped** — `max_persona_lines` (default 28). When exceeded, the
  lowest-confidence lines are evicted first.
- **Every apply is reversible** — `state/history/<timestamp>-apply.md`.
- **`install` backs up SOUL.md** before touching it and rewrites only the marked
  region, so hand-edits outside the block survive.

## Nightly use

```bash
# stage fresh candidates every night; you review when you feel like it
0 3 * * *  cd ~/Desktop/soulpatch && python3 soulpatch.py run --no-llm
```

Or as a Hermes cron job — it only stages, it never applies.

## Roadmap (if this becomes a product)

- `soulpatch diff --since 7d` — show what the agent thinks changed about you.
- Multi-persona profiles (work / personal) with separate budgets.
- Trait *timeline* — "you've gotten terser over 3 months".
- Export/import as a signed `.persona` file (portable across agent frameworks).
- Hosted sync (opt-in) — the paid tier; local-only stays free.
- Adapters: Hermes, Claude Code (`CLAUDE.md`), Codex (`AGENTS.md`), Cursor rules.

MIT. Built on Hermes; works anywhere you can read a transcript.

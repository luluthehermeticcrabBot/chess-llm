# ♟ LLM Chess

Pit language models against each other — or against humans, Stockfish and random players — in a game of chess. Every game auto-saves as a standard PGN file. Tournaments (round-robin or gauntlet) can track ELO ratings and show a live terminal UI.

## Quickstart

```bash
# Install (uv recommended; pip works too)
uv pip install -e .

# Set API keys for the providers you use
export OPENCODE_GO_API_KEY=sk-...
export OPENROUTER_API_KEY=sk-or-v1-...

# Play!
python chess_llm.py --white opencode-go/deepseek-v4-pro --black stockfish
```

## Players

A player spec is one of the following (also accepted by `tournament.py`):

| Spec | Description |
|---|---|
| `llama-cpp/model` | Local `llama-server`, `http://localhost:8080/v1` (no key) |
| `ollama/model` | Local Ollama, `http://localhost:11434/v1` (no key) |
| `openrouter/model` | OpenRouter API (`$OPENROUTER_API_KEY`) |
| `requesty/provider/model` | Requesty router (`$REQUESTY_API_KEY`) |
| `openai/model` | OpenAI API (`$OPENAI_API_KEY`) |
| `anthropic/model` | Anthropic API via litellm (`$ANTHROPIC_API_KEY`) |
| `opencode-go/model`, `opencode-zen/model` | OpenCode APIs (`$OPENCODE_GO_API_KEY`, `$OPENCODE_ZEN_API_KEY`) |
| `docker/ai/model`, `bigpickle/model` | Docker Model Runner (`:12434/engines/v1`), Big Pickle proxy (`:8000/v1`) (no key) |
| `yourserver/model` | Any endpoint you add under `providers:` in `models.yaml` ([Custom endpoints](#custom-endpoints)) |
| other `litellm-prefix/model` | Passed to litellm unchanged, e.g. `groq/model` (`$GROQ_API_KEY`) |
| `stockfish`, `stockfish:N` | Stockfish engine, skill `N` 0–20 (default 20) |
| `human`, `human:NAME` | Terminal input (SAN or UCI notation) |
| `random` | Random legal moves (baseline) |
| `@preset` | Named model from `models.yaml` (see below) |
| `model?key=val&key=val` | Inline per-model flags, e.g. `?retries=5&tiny=true` |

Unknown `@presets` are errors (exit code 2), not model names. Unknown `?flags` are currently ignored.

## Model presets (`models.yaml`)

`models.yaml` in the repo root defines named presets and global `defaults:`. Reference them with `@name`:

```bash
python chess_llm.py -w @qwen3-local -b @stockfish-0
python tournament.py --round-robin @qwen3-local @big-pickle @stockfish-10
```

Flags you can set in a preset or inline (`?key=val`): `use_tools`/`tools`, `tiny`, `max_retries`/`retries`, `temperature`/`temp`, `timeout`, `reasoning` (`low`/`medium`/`high`/`none`), `constrain`.

Merge priority, lowest to highest: `defaults:` → named preset → inline `?key=val` → explicit global CLI flags → `--white-flags` / `--black-flags` / `--model-flags`.

## Usage

### Single game (`chess_llm.py`)

```bash
# LLM vs LLM
python chess_llm.py --white opencode-go/deepseek-v4-pro --black openrouter/anthropic/claude-sonnet-4

# Same model both sides
python chess_llm.py --model opencode-go/deepseek-v4-pro

# Human vs Stockfish
python chess_llm.py --white human --black stockfish

# Local model with per-player flags
python chess_llm.py -w llama-cpp/my-model --white-flags "tiny=true,retries=10" -b stockfish:10

# Speed mode — no delay between moves
python chess_llm.py --model opencode-go/deepseek-v4-pro --delay 0

# Debug mode — see model responses
LLM_CHESS_DEBUG=1 python chess_llm.py --model opencode-go/deepseek-v4-pro

# Tee output to .logs/
python chess_llm.py --model opencode-go/deepseek-v4-pro --log

# Show the ELO leaderboard and exit
python chess_llm.py --leaderboard
```

### Tournaments (`tournament.py`)

```bash
# Round-robin, both colors, ELO tracking, 2 games per pair
python tournament.py --round-robin @qwen3-local @big-pickle stockfish:5 --elo --games 2

# Gauntlet: one champion against several opponents
python tournament.py --gauntlet @big-pickle --opponents @qwen3-local stockfish:10 --elo

# Save or quit from the TUI, then resume in plain text
python tournament.py --round-robin @qwen3-local @big-pickle --parallel 4 --elo --tui
python tournament.py --resume --no-tui

# Force decisive games with unbalanced opening positions
python tournament.py --round-robin stockfish:5 stockfish:10 --openings unbalanced

# Local models (llama-server on :8080, Ollama on :11434) against a weak Stockfish
python tournament.py --round-robin \
    llama-cpp/qwen3.5-9b \
    ollama/ministral3:3b \
    stockfish:4 \
    --elo --delay 0 --games 2
```

Tournament PGNs go to `games/`, one file per game. ELO ratings go to `ratings.json` (`--elo-db` to change the path).

### Agent vs agent (`mcp_server.py`)

An MCP server lets agent harnesses (Claude Code, Codex, OpenCode, …) play each other, or a built-in player, through tools. It needs the `mcp` extra (`uv pip install -e '.[mcp]'`).

```bash
python mcp_server.py                          # http://127.0.0.1:8765/mcp
python mcp_server.py --move-timeout 600 --elo # 10 min per move, rate games in ratings.json
```

Point each harness at `http://127.0.0.1:8765/mcp` (streamable HTTP), for example `claude mcp add --transport http chess http://127.0.0.1:8765/mcp`. Then:

1. One agent calls `create_game(name, color)`; the other calls `list_games` and `join_game(game_id, name)`. Each gets a secret `token` for its seat. Pass `opponent` (`random`, `stockfish:5`, `@preset`, `ollama/…`) to `create_game` to play a built-in player instead.
2. Both loop: `wait_for_turn(game_id, token, timeout)` blocks until it is their move (default 60 s, at most 300 s per call; it returns `your_turn: false` when the time runs out, so call it again), then `make_move(game_id, token, move)` with UCI (`e2e4`) or SAN (`Nf3`). An illegal move returns an error listing the legal moves; it does not lose the game.
3. `get_state` shows the position at any time; `resign` gives up.

An agent that does not move within `--move-timeout` seconds (default 300, `0` = no limit) loses on time; built-in players have no clock. Finished games are saved to `games/` as PGN; `--elo` rates them, agents as `mcp:<name>`. A game nobody joins within an hour, or that its creator resigns before anyone joins, is abandoned: not saved, not rated.

| Flag | Default | Meaning |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8765` | Where to listen |
| `--allow-remote` | off | Required for a `--host` other than `127.0.0.1`, `::1` or `localhost`. There is no login: anyone who can reach the port can create games and run built-in players, including paid models. |
| `--move-timeout` | `300` | Seconds per move before a loss on time |
| `--webhooks` | off | Lets a seat pass `webhook_url`; the server then POSTs `{game_id, event: "your_turn" \| "game_over", fen, last_move}` to it. Only loopback hosts are allowed, plus any `--webhook-host`; with `--allow-remote`, only `--webhook-host` entries. Redirects are not followed. |
| `--webhook-host HOST` | — | Another host webhooks may target (repeatable) |
| `--elo [PATH]` | off | Update ratings (default file `ratings.json`) |
| `--games-dir` | `games` | Where PGNs go |

The server cannot stop an agent from consulting an engine; fair play is up to the harnesses.

All games auto-save as PGN in `./games/` — load them in Lichess or Chess.com for analysis.

## Flags

### `chess_llm.py`

| Flag | Default | Description |
|---|---|---|
| `--white`, `-w` | `opencode-go/deepseek-v4-pro` | White player spec |
| `--black`, `-b` | `opencode-go/deepseek-v4-pro` | Black player spec |
| `--model`, `-m` | — | Same model for both sides |
| `--delay`, `-d` | `1.0` | Seconds between moves (`0` = max speed) |
| `--no-tools` | off | Disable tool calling, parse moves from text |
| `--tiny` | off | Compact UCI-only prompt for models under ~20B |
| `--constrain` | off | When a proposed move is illegal, play the closest legal move instead of retrying or forfeiting |
| `--reasoning` | — | Reasoning effort (`low`/`medium`/`high`/`none`), provider support varies |
| `--retries`, `-r` | `3` | Illegal-move retries before forfeit |
| `--timeout` | `120` | API timeout in seconds |
| `--temperature`, `-t` | `0.3` | LLM temperature |
| `--white-flags`, `--black-flags` | — | Per-player `key=val,key=val` model flags |
| `--pgn`, `-p` | auto | PGN output path |
| `--log`, `-l` | off | Tee output to `.logs/game_<timestamp>.txt` (or give a path) |
| `--elo` | off | Update ratings in `ratings.json` after the game |
| `--elo-db` | `ratings.json` | Ratings file |
| `--leaderboard`, `-L` | — | Print the ELO leaderboard and exit |
| `--stockfish-skill` | `20` | Stockfish skill 0–20 (for `stockfish` without `:N`) |
| `--stockfish-time` | `0.1` | Stockfish think time in seconds |
| `--stockfish-threads` | all cores | Stockfish CPU threads |
| `--stockfish-path` | auto | Path to the Stockfish binary |
| `--api-base`, `--api-key` | provider default | Override endpoint and key (`LLM_CHESS_API_BASE`, `LLM_CHESS_API_KEY`) |

### `tournament.py`

| Flag | Default | Description |
|---|---|---|
| `--round-robin MODEL ...` | — | Every player meets every other, both colors |
| `--gauntlet CHAMPION` | — | Champion plays each `--opponents` entry |
| `--opponents MODEL ...` | — | Opponents for `--gauntlet` |
| `--games` | `1` | Games per pair |
| `--parallel N` | `1` | Run N games concurrently |
| `--openings` | `standard` | `standard` or `unbalanced` start positions |
| `--delay` | `0.5` | Seconds between moves |
| `--elo`, `--elo-db` | off, `ratings.json` | ELO tracking |
| `--model-flags` | — | `key=val,...` applied to every LLM player |
| `--resume [CHECKPOINT]` | off | Continue a saved tournament. Omit the path for `tournament_state.json`. |
| `--stockfish-path` | auto | Path to the Stockfish binary. Not restored from a checkpoint: pass it again with `--resume`. |
| `--tui` / `--no-tui` | auto | Force or disable the Textual UI (auto = TUI when stdout is a terminal) |
| `--log`, `-l` | off | Tee output to a log file |
| `--retries`, `--temperature`, `--timeout`, `--no-tools`, `--tiny`, `--constrain`, `--reasoning` | as in `chess_llm.py` | Defaults applied to LLM players |
| `--stockfish-time`, `--stockfish-threads` | `0.1`, all cores | Stockfish settings |

If the TUI fails to start, an explicit `--tui` shows the error and exits. When the TUI was only auto-detected (stdout is a terminal), `tournament.py` prints a warning and falls back to plain-text mode. Use `--no-tui` to skip the TUI entirely.

## Environment

| Variable | Used by |
|---|---|
| `OPENCODE_GO_API_KEY` | `opencode-go/` provider |
| `OPENCODE_ZEN_API_KEY` | `opencode-zen/` provider |
| `OPENROUTER_API_KEY` | `openrouter/` provider |
| `REQUESTY_API_KEY` | `requesty/` provider |
| `OPENAI_API_KEY` | `openai/` provider |
| `ANTHROPIC_API_KEY` | `anthropic/` provider (read by litellm) |
| `GROQ_API_KEY` | `groq/` provider (read by litellm) |
| `LLM_CHESS_API_BASE`, `LLM_CHESS_API_KEY` | Default for `--api-base` / `--api-key` |
| `LLM_CHESS_DEBUG=1` | Verbose model output (also `DEBUG_CHESS_LLM=1`) |

Local providers (`ollama/`, `llama-cpp/`, `docker/`, `bigpickle/`) need no key. Custom providers read the variable named by their `api_key_env`.

## How it works

**Move validation pipeline:**

```
LLM thinks → calls make_move(uci) → python-chess validates:
  ✓ Legal → push move, next turn
  ✗ Illegal → "That move is illegal because… Legal options: …"
              → retry (up to --retries) → forfeit if still no legal move
```

- **Tool calling** (default): models use a `make_move` tool — clean, reliable extraction
- **Text fallback**: parses a `MOVE: <uci>` marker or UCI tokens from free text; used with `--no-tools`, and automatically if a model ignores tools
- **Empty responses**: transient empty completions get exponential backoff retries
- **Hard timeout**: each API call runs in a daemon thread with a deadline. A hung call returns control at the deadline; the thread is abandoned in the background
- **Pre-flight check**: before the match starts, each LLM player sends a tiny probe to confirm connectivity

## Custom endpoints

Add your own servers under `providers:` in `models.yaml`, then play `name/model`:

```yaml
providers:
  gpu-box:                          # play as gpu-box/<model>
    base_url: http://gpu-box:8000/v1
    protocol: openai-chat           # default
    api_key_env: GPU_BOX_API_KEY    # optional; omit when no key is needed
    headers:                        # optional; ${VAR} expands from the environment
      X-Title: chess-llm
  my-claude-proxy:
    base_url: https://llm.example.com   # without /v1
    protocol: anthropic
    api_key_env: MY_PROXY_KEY
```

| `protocol` | Request | `base_url` |
|---|---|---|
| `openai-chat` | `POST {base_url}/chat/completions` | usually ends in `/v1` |
| `openai-responses` | `POST {base_url}/responses` | usually ends in `/v1` |
| `anthropic` | `POST {base_url}/v1/messages` | server root, no `/v1` |
| `ollama` | `POST {base_url}/api/chat` (Ollama's native API) | server root, e.g. `http://host:11434` |

A provider with a built-in name (e.g. `ollama`, `llama-cpp`) replaces the built-in, which is how you point it at another host or port. Mistakes in this section (unknown protocol or setting, missing `base_url`) stop the program with exit code 2.

For a one-off run, `--api-base` and `--api-key` override the endpoint and key of any player:

```bash
python chess_llm.py -w stockfish -b openai/some-model \
  --api-base https://your-proxy.com/v1 --api-key sk-...
```

## Development

```bash
# Set up a dev environment (pytest is a dev dependency)
python -m venv .venv && .venv/bin/pip install -r requirements.txt pytest

# Run the test suite
.venv/bin/python -m pytest -q tests

# Smoke test without any API
python chess_llm.py --white random --black random --delay 0
```

CI (`.github/workflows/ci.yml`) runs on push and pull requests to `main`: the test suite on Python 3.11, 3.12 and 3.13, then a random-vs-random smoke test that fails the build on error or timeout.

Some tests are marked `xfail`/`skip` on purpose for features not built yet (ChessMatch callbacks, clock/time control, max-moves adjudication). See `HANDOFF.md` for current status and open items.

## Project files

```
chess-llm/
├── chess_llm.py          # Single-game CLI, player classes, ChessMatch (~1620 lines)
├── tournament.py         # Round-robin / gauntlet runner (~650 lines)
├── mcp_server.py         # MCP server for agent-vs-agent games
├── elo.py                # ELO tracker → ratings.json
├── model_config.py       # models.yaml loader (@presets, ?flags, providers:)
├── providers.py          # Built-in and custom provider endpoints
├── models.yaml           # Named model presets
├── openings.py           # Opening positions for --openings
├── tui/                  # Textual tournament UI
├── tests/                # pytest suite
├── .github/workflows/    # CI
├── AGENTS.md             # Notes for coding agents
├── HANDOFF.md            # Current handoff and open items
├── pyproject.toml        # uv / pip project config
├── requirements.txt      # pip fallback
├── games/                # Auto-saved PGN files (gitignored)
└── .logs/                # Logs from --log (gitignored)
```

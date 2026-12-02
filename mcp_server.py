"""
chess-llm MCP server: agent harnesses play chess against each other (or
against a built-in player) through MCP tools.

    python mcp_server.py                      # http://127.0.0.1:8765/mcp
    python mcp_server.py --move-timeout 600 --elo

One long-lived process over streamable HTTP (not stdio: two harnesses must
share one server, and the built-in players print to stdout).

Flow for an agent:
    create_game(name, color, opponent?) → game_id, token
    (second agent) join_game(game_id, name) → token
    loop: wait_for_turn(game_id, token) → make_move(game_id, token, move)

The token is the seat's only credential; keep it out of shared logs.
wait_for_turn blocks until it is your move (up to `timeout` seconds), so no
webhooks are needed. With --webhooks, a seat may also give a webhook_url that
receives a POST on "your_turn" and "game_over" (off by default: the server
would POST to any URL a client names).

Not enforced: whether the agent consults an engine. Fair play is up to the
harnesses.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import random
import re
import secrets
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from typing import Any

import chess
import chess.pgn

DEFAULT_PORT = 8765
MAX_WAIT = 300          # longest single wait_for_turn call, seconds
MAX_OPEN_GAMES = 100    # unfinished games held at once
KEEP_FINISHED = 200     # finished games kept for get_state/list_games
WAITING_TTL = 3600      # a game nobody joins is abandoned after this, seconds
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,39}$")


class GameError(Exception):
    """A request the caller can fix (bad token, illegal move, …)."""


@dataclass
class Seat:
    name: str
    elo_id: str
    token: str | None = None          # None for built-in players
    player: Any = None                 # built-in player object, else None
    webhook_url: str | None = None
    busy: bool = False                 # built-in move running in a worker thread

    @property
    def builtin(self) -> bool:
        return self.player is not None


@dataclass
class Game:
    id: str
    board: chess.Board = field(default_factory=chess.Board)
    seats: dict[bool, Seat] = field(default_factory=dict)   # chess.WHITE/BLACK → Seat
    status: str = "waiting"            # waiting | active | over
    result: str | None = None          # 1-0 | 0-1 | 1/2-1/2
    termination: str | None = None
    created: float = field(default_factory=time.time)
    turn_deadline: float | None = None  # time.monotonic(), agent seats only
    finished_at: float | None = None
    pgn_path: str | None = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    clock_task: asyncio.Task | None = None

    def seat_for(self, token: str) -> bool:
        """The colour this token sits on. Raises GameError."""
        for color, seat in self.seats.items():
            # Bytes: compare_digest rejects non-ASCII str with TypeError.
            if seat.token and secrets.compare_digest(seat.token.encode(), token.encode()):
                return color
        raise GameError("Invalid token for this game.")

    def pgn(self) -> chess.pgn.Game:
        game = chess.pgn.Game.from_board(self.board)
        game.headers["Event"] = "chess-llm MCP game"
        game.headers["Site"] = "chess-llm MCP server"
        game.headers["Date"] = datetime.date.fromtimestamp(self.created).isoformat()
        for color, tag in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
            if color in self.seats:
                game.headers[tag] = _clean_tag(self.seats[color].name)
        game.headers["Result"] = self.result or "*"
        if self.termination:
            game.headers["Termination"] = _clean_tag(self.termination)
        return game

    def history_text(self) -> str:
        if not self.board.move_stack:
            return ""
        exporter = chess.pgn.StringExporter(headers=False, variations=False, comments=False)
        return self.pgn().accept(exporter)


def _clean_tag(text: str) -> str:
    """A PGN tag value: one line, no quotes or backslashes."""
    return re.sub(r'[\x00-\x1f\x7f"\\]+', " ", text).strip()[:80]


def _color_name(color: bool) -> str:
    return "white" if color == chess.WHITE else "black"


def parse_move(board: chess.Board, text: str) -> chess.Move:
    """UCI (e2e4, e7e8q) or SAN (Nf3, O-O). Raises GameError if illegal."""
    text = text.strip()
    for parse in (chess.Move.from_uci, board.parse_san):
        try:
            move = parse(text)
        except ValueError:
            continue
        if move in board.legal_moves:
            return move
    legal = ", ".join(sorted(m.uci() for m in board.legal_moves))
    raise GameError(f"Illegal or unparseable move '{text}'. Legal moves (UCI): {legal}")


def validate_webhook_url(url: str, allowed_hosts=LOOPBACK_HOSTS) -> str:
    try:
        parsed = urllib.parse.urlparse(url)
        hostname = parsed.hostname    # raises on a malformed IPv6 host
    except ValueError:
        raise GameError("webhook_url is not a valid URL.") from None
    if parsed.scheme not in ("http", "https") or not hostname:
        raise GameError("webhook_url must be an http(s) URL.")
    if hostname.lower() not in allowed_hosts:
        raise GameError(f"webhook_url host '{hostname}' is not allowed on this server "
                        "(the operator adds hosts with --webhook-host).")
    return url


class Lobby:
    """All games on this server. Every method runs on the server's event loop;
    only built-in players' moves and webhook POSTs run in worker threads."""

    def __init__(self, *, move_timeout: float = 300, webhooks: bool = False,
                 webhook_hosts=(), loopback_webhooks: bool = True, elo_path: str | None = None,
                 games_dir: str | None = "games", player_factory=None):
        self.games: dict[str, Game] = {}
        self.move_timeout = move_timeout
        self.webhooks = webhooks
        # A remote client must not reach the server's own localhost services,
        # so --allow-remote drops the loopback default (main passes False).
        base = LOOPBACK_HOSTS if loopback_webhooks else frozenset()
        self.webhook_hosts = base | {h.lower() for h in webhook_hosts}
        self.games_dir = games_dir
        self.elo = None
        if elo_path:
            from elo import EloTracker
            self.elo = EloTracker(elo_path)
        self._player_factory = player_factory or _builtin_player
        self._tasks: set[asyncio.Task] = set()

    # ── lookups ──────────────────────────────────────────────────────────

    def game(self, game_id: str) -> Game:
        try:
            return self.games[game_id]
        except KeyError:
            raise GameError(f"No game with id '{game_id}'.") from None

    def _check_name(self, name: str) -> str:
        name = name.strip()
        if not _NAME_RE.match(name):
            raise GameError("name: 1–40 characters, letters, digits, space, '.', '_', '-'.")
        return name

    def _webhook(self, url: str | None) -> str | None:
        if url is None:
            return None
        if not self.webhooks:
            raise GameError("Webhooks are disabled on this server (start it with --webhooks); "
                            "use wait_for_turn instead.")
        return validate_webhook_url(url, self.webhook_hosts)

    # ── state ────────────────────────────────────────────────────────────

    def state(self, game: Game, color: bool | None = None) -> dict:
        board = game.board
        out: dict[str, Any] = {
            "game_id": game.id,
            "status": game.status,
            "fen": board.fen(),
            "turn": _color_name(board.turn),
            "white": game.seats[chess.WHITE].name if chess.WHITE in game.seats else None,
            "black": game.seats[chess.BLACK].name if chess.BLACK in game.seats else None,
            "moves_uci": [m.uci() for m in board.move_stack],
            "pgn": game.history_text(),
            "last_move": board.move_stack[-1].uci() if board.move_stack else None,
        }
        if game.status == "over":
            out["result"] = game.result
            out["termination"] = game.termination
            if game.pgn_path:
                out["pgn_file"] = game.pgn_path
        if color is not None:
            out["you"] = _color_name(color)
            your_turn = game.status == "active" and board.turn == color
            out["your_turn"] = your_turn
            if your_turn:
                out["legal_moves"] = sorted(m.uci() for m in board.legal_moves)
                if game.turn_deadline is not None:
                    out["seconds_left"] = max(0, round(game.turn_deadline - time.monotonic()))
        return out

    def list_games(self) -> list[dict]:
        return [{
            "game_id": g.id,
            "status": g.status,
            "white": g.seats[chess.WHITE].name if chess.WHITE in g.seats else None,
            "black": g.seats[chess.BLACK].name if chess.BLACK in g.seats else None,
            "moves": len(g.board.move_stack),
            "result": g.result,
        } for g in self.games.values()]

    # ── game lifecycle ───────────────────────────────────────────────────

    def create_game(self, name: str, color: str = "white", opponent: str | None = None,
                    webhook_url: str | None = None) -> dict:
        name = self._check_name(name)
        webhook_url = self._webhook(webhook_url)
        if color not in ("white", "black", "random"):
            raise GameError("color must be 'white', 'black' or 'random'.")
        self._prune()
        if sum(g.status != "over" for g in self.games.values()) >= MAX_OPEN_GAMES:
            raise GameError(f"Server already holds {MAX_OPEN_GAMES} unfinished games.")
        mine = {"white": chess.WHITE, "black": chess.BLACK}.get(color, random.choice([True, False]))

        builtin = None
        if opponent:
            builtin = self._player_factory(opponent)   # GameError on a bad spec

        game = Game(id=secrets.token_hex(4))
        while game.id in self.games:
            game.id = secrets.token_hex(4)
        token = secrets.token_urlsafe(24)
        game.seats[mine] = Seat(name, f"mcp:{name}", token=token, webhook_url=webhook_url)
        if builtin:
            player, elo_id = builtin
            game.seats[not mine] = Seat(player.name, elo_id, player=player)
        self.games[game.id] = game
        print(f"[mcp] game {game.id} created by {name} ({_color_name(mine)})", file=sys.stderr)
        if builtin:
            self._start(game)
        return {"game_id": game.id, "token": token, "color": _color_name(mine),
                "status": game.status}

    def join_game(self, game_id: str, name: str, webhook_url: str | None = None) -> dict:
        game = self.game(game_id)
        name = self._check_name(name)
        webhook_url = self._webhook(webhook_url)
        if game.status != "waiting":
            raise GameError("This game already has two players.")
        color = chess.BLACK if chess.WHITE in game.seats else chess.WHITE
        token = secrets.token_urlsafe(24)
        game.seats[color] = Seat(name, f"mcp:{name}", token=token, webhook_url=webhook_url)
        print(f"[mcp] game {game.id}: {name} joined ({_color_name(color)})", file=sys.stderr)
        self._start(game)
        return {"game_id": game.id, "token": token, "color": _color_name(color),
                "status": game.status}

    def _prune(self):
        """Abandon games nobody joined in time; forget the oldest finished games."""
        now = time.time()
        for game in list(self.games.values()):
            if game.status == "waiting" and now - game.created > WAITING_TTL:
                self._abandon(game)
        finished = sorted((g for g in self.games.values() if g.status == "over"),
                          key=lambda g: g.finished_at or 0)
        for game in finished[:max(0, len(finished) - KEEP_FINISHED)]:
            del self.games[game.id]

    def _abandon(self, game: Game):
        game.status, game.termination = "over", "abandoned"
        game.finished_at = time.time()
        self._notify(game)

    def _start(self, game: Game):
        game.status = "active"
        self._turn_changed(game)

    def make_move(self, game_id: str, token: str, move: str) -> dict:
        game = self.game(game_id)
        color = game.seat_for(token)
        if game.status != "active":
            raise GameError(f"Game is {game.status}; no moves accepted.")
        if game.board.turn != color:
            raise GameError("It is not your turn. Call wait_for_turn.")
        if game.turn_deadline is not None and time.monotonic() >= game.turn_deadline:
            self._lose_on_time(game)
            raise GameError("Too late: you lost on time.")
        self._push(game, parse_move(game.board, move))
        return self.state(game, color)

    def resign(self, game_id: str, token: str) -> dict:
        game = self.game(game_id)
        color = game.seat_for(token)
        if game.status == "over":
            raise GameError("Game is already over.")
        if game.status == "waiting":
            self._abandon(game)
            return self.state(game, color)
        self._finish(game, "0-1" if color == chess.WHITE else "1-0",
                     f"{_color_name(color)} resigned")
        return self.state(game, color)

    async def wait_for_turn(self, game_id: str, token: str, timeout: float = 60) -> dict:
        game = self.game(game_id)
        color = game.seat_for(token)
        deadline = time.monotonic() + max(0.0, min(float(timeout), MAX_WAIT))
        while not (game.status == "over" or
                   (game.status == "active" and game.board.turn == color)):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            event = game.changed
            try:
                await asyncio.wait_for(event.wait(), remaining)
            except TimeoutError:
                break
        return self.state(game, color)

    # ── internals ────────────────────────────────────────────────────────

    def _push(self, game: Game, move: chess.Move):
        side = game.seats[game.board.turn]
        print(f"[mcp] game {game.id}: {side.name} {game.board.san(move)}", file=sys.stderr)
        game.board.push(move)
        outcome = game.board.outcome(claim_draw=True)
        if outcome:
            self._finish(game, outcome.result(), outcome.termination.name.lower().replace("_", " "))
        else:
            self._turn_changed(game)

    def _notify(self, game: Game):
        """Wake every wait_for_turn on this game."""
        game.changed.set()
        game.changed = asyncio.Event()

    def _turn_changed(self, game: Game):
        if game.clock_task:
            game.clock_task.cancel()
            game.clock_task = None
        game.turn_deadline = None
        seat = game.seats[game.board.turn]
        if seat.builtin:
            self._spawn(self._builtin_move(game, len(game.board.move_stack)))
        else:
            if self.move_timeout > 0:
                game.turn_deadline = time.monotonic() + self.move_timeout
                game.clock_task = self._spawn(
                    self._clock(game, len(game.board.move_stack)))
            self._webhook_post(game, seat, "your_turn")
        self._notify(game)

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _clock(self, game: Game, ply: int):
        await asyncio.sleep(max(0.0, game.turn_deadline - time.monotonic()))
        if game.status == "active" and len(game.board.move_stack) == ply:
            game.clock_task = None   # don't cancel ourselves in _finish
            self._lose_on_time(game)

    def _lose_on_time(self, game: Game):
        loser = game.board.turn
        self._finish(game, "0-1" if loser == chess.WHITE else "1-0",
                     f"{_color_name(loser)} lost on time")

    async def _builtin_move(self, game: Game, ply: int):
        if game.status != "active" or len(game.board.move_stack) != ply:
            return
        seat = game.seats[game.board.turn]
        board, history = game.board.copy(), game.history_text()
        seat.busy = True
        try:
            move = await asyncio.to_thread(seat.player.get_move, board, history)
        except Exception as e:  # IllegalMoveForfeit, engine crash, provider error
            if game.status == "active" and len(game.board.move_stack) == ply:
                loser = game.board.turn
                # Full error to the server log only: it may contain provider details.
                print(f"[mcp] game {game.id}: {seat.name} failed: {e!r}", file=sys.stderr)
                self._finish(game, "0-1" if loser == chess.WHITE else "1-0",
                             f"{_color_name(loser)} forfeited ({type(e).__name__})")
            return
        finally:
            seat.busy = False
            if game.status == "over":
                self._close_player(seat)   # deferred by _finish while we were busy
        if game.status != "active" or len(game.board.move_stack) != ply:
            return   # game ended (resign/timeout) while the player was thinking
        if move not in game.board.legal_moves:
            self._finish(game, "0-1" if game.board.turn == chess.WHITE else "1-0",
                         f"{seat.name} returned an illegal move")
            return
        self._push(game, move)

    def _finish(self, game: Game, result: str, termination: str):
        if game.clock_task:
            game.clock_task.cancel()
            game.clock_task = None
        game.status, game.result, game.termination = "over", result, termination
        game.turn_deadline = None
        game.finished_at = time.time()
        print(f"[mcp] game {game.id}: {result} ({termination})", file=sys.stderr)
        self._notify(game)
        # Saving and rating must not stop cleanup or leave the game half-finished.
        try:
            self._save_pgn(game)
        except Exception as e:
            print(f"[mcp] game {game.id}: saving PGN failed: {e}", file=sys.stderr)
        if self.elo and len(game.seats) == 2:
            try:
                self.elo.update(game.seats[chess.WHITE].elo_id,
                                game.seats[chess.BLACK].elo_id, result)
            except Exception as e:
                print(f"[mcp] game {game.id}: rating failed: {e}", file=sys.stderr)
        for seat in game.seats.values():
            if not seat.busy:            # a running move closes its player when it returns
                self._close_player(seat)
            self._webhook_post(game, seat, "game_over")

    def _close_player(self, seat: Seat):
        if seat.builtin and hasattr(seat.player, "close"):
            self._spawn(asyncio.to_thread(_close_quietly, seat.player))

    def close_all(self):
        """Close every built-in player (server shutdown)."""
        for game in self.games.values():
            for seat in game.seats.values():
                if seat.builtin and hasattr(seat.player, "close"):
                    _close_quietly(seat.player)

    def _save_pgn(self, game: Game):
        if not self.games_dir:
            return
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        names = [re.sub(r"[^A-Za-z0-9._-]", "_", game.seats[c].name)[:40]
                 for c in (chess.WHITE, chess.BLACK)]
        os.makedirs(self.games_dir, exist_ok=True)
        stem = f"{ts}_{names[0]}_vs_{names[1]}"
        for index in count():
            path = Path(self.games_dir) / f"{stem}{f'_{index}' if index else ''}.pgn"
            try:
                with path.open("x", encoding="utf-8") as f:
                    print(game.pgn(), file=f)
            except FileExistsError:
                continue
            game.pgn_path = str(path)
            return

    def _webhook_post(self, game: Game, seat: Seat, event: str):
        if not (self.webhooks and seat.webhook_url):
            return
        payload = {"game_id": game.id, "event": event, "fen": game.board.fen(),
                   "last_move": game.board.move_stack[-1].uci() if game.board.move_stack else None}
        if event == "game_over":
            payload.update(result=game.result, termination=game.termination)
        self._spawn(asyncio.to_thread(_post_json, seat.webhook_url, payload))



def _close_quietly(player):
    try:
        player.close()
    except Exception as e:
        print(f"⚠ Failed to close {getattr(player, 'name', player)}: {e}", file=sys.stderr)


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None   # a redirect could point past the webhook host allowlist


_NO_REDIRECTS = urllib.request.build_opener(_RefuseRedirect)


def _post_json(url: str, payload: dict):
    """POST a webhook. Failures are logged, never raised: the agent can still
    poll with wait_for_turn."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with _NO_REDIRECTS.open(req, timeout=5) as resp:
            resp.read(1024)
    except Exception as e:
        print(f"[mcp] webhook {payload['event']} to {url} failed: {e}", file=sys.stderr)


def _builtin_player(spec: str):
    """Build a built-in opponent from a player spec. Returns (player, elo_id)."""
    from tournament import parse_player_spec
    try:
        ptype, player, elo_id, _ = parse_player_spec(spec)
    except ValueError as e:
        raise GameError(str(e)) from None
    if ptype == "human":
        raise GameError("A 'human' opponent would wait for terminal input; "
                        "have the second player call join_game instead.")
    return player, elo_id


# ── MCP binding ──────────────────────────────────────────────────────────────

INSTRUCTIONS = """\
Chess server. To play: create_game (or join_game on an id from list_games),
keep the token it returns, then loop: wait_for_turn → make_move, until status
is "over". Moves are UCI (e2e4, e7e8q) or SAN (Nf3, O-O). An illegal move
returns an error listing the legal moves; it does not lose the game. Each move
has a time limit (seconds_left); running out loses the game."""


def build_server(lobby: Lobby):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    mcp = MCPServer("chess-llm", instructions=INSTRUCTIONS)

    # Every tool is async: sync tools run in worker threads, but the lobby
    # must only be touched from the event loop.

    def call(fn, *args):
        try:
            return fn(*args)
        except GameError as e:
            raise ToolError(str(e)) from None

    @mcp.tool()
    async def create_game(name: str, color: str = "white", opponent: str | None = None,
                    webhook_url: str | None = None) -> dict:
        """Create a game and take a seat. color: white | black | random.
        opponent: optional built-in player (random, stockfish:N, @preset or
        provider/model); without it the game waits for join_game.
        Returns game_id and your secret token."""
        return call(lobby.create_game, name, color, opponent, webhook_url)

    @mcp.tool()
    async def join_game(game_id: str, name: str, webhook_url: str | None = None) -> dict:
        """Take the free seat of a waiting game. Returns your secret token."""
        return call(lobby.join_game, game_id, name, webhook_url)

    @mcp.tool()
    async def list_games() -> list[dict]:
        """All games: waiting ones can be joined."""
        return lobby.list_games()

    @mcp.tool()
    async def get_state(game_id: str, token: str | None = None) -> dict:
        """Position (FEN), moves, status and result. With your token it also
        says whether it is your turn and lists the legal moves."""
        game = call(lobby.game, game_id)
        color = call(game.seat_for, token) if token else None
        return lobby.state(game, color)

    @mcp.tool()
    async def wait_for_turn(game_id: str, token: str, timeout: float = 60) -> dict:
        """Block until it is your move or the game is over, at most `timeout`
        seconds (max 300). Check your_turn and status in the result; if
        neither changed, call again."""
        try:
            return await lobby.wait_for_turn(game_id, token, timeout)
        except GameError as e:
            raise ToolError(str(e)) from None

    @mcp.tool()
    async def make_move(game_id: str, token: str, move: str) -> dict:
        """Play your move (UCI like e2e4 or SAN like Nf3). Returns the new state."""
        return call(lobby.make_move, game_id, token, move)

    @mcp.tool()
    async def resign(game_id: str, token: str) -> dict:
        """Resign (or abandon a game nobody has joined yet)."""
        return call(lobby.resign, game_id, token)

    return mcp


def _is_loopback(host: str) -> bool:
    # Exactly the hosts for which the MCP SDK turns on DNS-rebinding protection.
    return host in LOOPBACK_HOSTS


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="chess-llm MCP server (streamable HTTP)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--move-timeout", type=float, default=300,
                        help="seconds an agent has per move before losing on time "
                             "(0 = no limit; default 300)")
    parser.add_argument("--allow-remote", action="store_true",
                        help="allow --host other than 127.0.0.1/::1/localhost; there is "
                             "no login, so anyone who reaches the port can play")
    parser.add_argument("--webhooks", action="store_true",
                        help="allow seats to register a webhook_url (off by default)")
    parser.add_argument("--webhook-host", action="append", default=[], metavar="HOST",
                        help="extra host webhooks may target (repeatable; loopback "
                             "is allowed by default, but not with --allow-remote)")
    parser.add_argument("--elo", nargs="?", const="ratings.json", default=None,
                        metavar="PATH", help="rate finished games (default file ratings.json)")
    parser.add_argument("--games-dir", default="games", help="where PGNs are saved")
    args = parser.parse_args(argv)

    try:
        import mcp  # noqa: F401
    except ImportError:
        parser.error("the 'mcp' package is not installed: pip install 'chess-llm[mcp]'")
    if not _is_loopback(args.host):
        if not args.allow_remote:
            parser.error(f"--host {args.host} is not loopback; add --allow-remote to "
                         "accept that anyone who reaches the port can create games and "
                         "run built-in players (including paid LLM models)")
        print(f"⚠ Listening on {args.host} without authentication.", file=sys.stderr)

    lobby = Lobby(move_timeout=args.move_timeout, webhooks=args.webhooks,
                  webhook_hosts=args.webhook_host,
                  loopback_webhooks=not args.allow_remote, elo_path=args.elo,
                  games_dir=args.games_dir)
    server = build_server(lobby)
    print(f"chess-llm MCP server on http://{args.host}:{args.port}/mcp", file=sys.stderr)
    try:
        server.run(transport="streamable-http", host=args.host, port=args.port)
    finally:
        lobby.close_all()


if __name__ == "__main__":
    main()

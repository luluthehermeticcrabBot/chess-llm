"""Tests for mcp_server.py: lobby rules, the MCP tool surface and CLI helpers.

Built-in opponents are replaced with FakePlayer (or RandomPlayer) so no LLM or
Stockfish is needed. Every Lobby gets a tmp_path games_dir so PGNs never land
in the repository.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import chess  # noqa: E402
from mcp import Client  # noqa: E402

import mcp_server  # noqa: E402
from mcp_server import GameError, Lobby, _is_loopback, build_server, main  # noqa: E402


# ── helpers ──────────────────────────────────────────────────────────────────


class FakePlayer:
    """Built-in opponent stand-in. Plays the first legal move in UCI order.

    gate:  optional threading.Event that get_move waits on before answering.
    error: exception raised instead of returning a move.
    """

    def __init__(self, name="FakeBot", *, error=None, gate=None):
        self.name = name
        self.error = error
        self.gate = gate
        self.entered = threading.Event()
        self.calls = 0
        self.closed = 0

    def get_move(self, board, history_text):
        self.calls += 1
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(5)
        if self.error is not None:
            raise self.error
        return min(board.legal_moves, key=lambda m: m.uci())

    def close(self):
        self.closed += 1


def factory_for(player, elo_id="fake:bot"):
    return lambda spec: (player, elo_id)


def make_lobby(tmp_path, **kwargs):
    kwargs.setdefault("games_dir", str(tmp_path / "games"))
    kwargs.setdefault("move_timeout", 0)
    return Lobby(**kwargs)


def _data(result):
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


def _error_text(result):
    assert result.is_error, f"expected a tool error, got: {result.content[0].text}"
    return result.content[0].text


async def eventually(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(0.01)
    return True


async def _idle_tasks(lobby, timeout=2.0):
    """Wait until the lobby has no background tasks (builtin moves, clocks, closes)."""
    return await eventually(lambda: not lobby._tasks, timeout)


# ── 1. two agents, fool's mate, PGN ──────────────────────────────────────────


def test_two_agents_fools_mate_mixed_notation_writes_pgn(tmp_path):
    async def scenario():
        lobby = make_lobby(tmp_path)
        async with Client(build_server(lobby), raise_exceptions=True) as c:
            created = _data(await c.call_tool("create_game", {"name": "alice", "color": "white"}))
            assert created["color"] == "white"
            assert created["status"] == "waiting"
            gid, alice = created["game_id"], created["token"]

            joined = _data(await c.call_tool("join_game", {"game_id": gid, "name": "bob"}))
            assert joined["color"] == "black"
            assert joined["status"] == "active"
            bob = joined["token"]

            state = None
            for token, move in [(alice, "f3"), (bob, "e5"), (alice, "g4"), (bob, "Qh4#")]:
                state = _data(await c.call_tool(
                    "make_move", {"game_id": gid, "token": token, "move": move}))
            return state

    state = asyncio.run(scenario())
    assert state["status"] == "over"
    assert state["result"] == "0-1"
    assert state["termination"] == "checkmate"
    assert state["moves_uci"] == ["f2f3", "e7e5", "g2g4", "d8h4"]

    pgn_file = Path(state["pgn_file"])
    assert pgn_file.parent == tmp_path / "games"
    assert pgn_file.suffix == ".pgn"
    assert "alice_vs_bob" in pgn_file.name
    text = pgn_file.read_text(encoding="utf-8")
    assert '[White "alice"]' in text
    assert '[Black "bob"]' in text
    assert '[Result "0-1"]' in text


# ── 2. make_move errors ──────────────────────────────────────────────────────


def test_make_move_errors_over_mcp(tmp_path):
    async def scenario():
        lobby = make_lobby(tmp_path)
        async with Client(build_server(lobby), raise_exceptions=True) as c:
            created = _data(await c.call_tool("create_game", {"name": "alice"}))
            gid, alice = created["game_id"], created["token"]
            bob = _data(await c.call_tool("join_game", {"game_id": gid, "name": "bob"}))["token"]

            bogus = await c.call_tool(
                "make_move", {"game_id": gid, "token": "not-a-real-token", "move": "e2e4"})
            assert "Invalid token" in _error_text(bogus)

            wrong_turn = await c.call_tool(
                "make_move", {"game_id": gid, "token": bob, "move": "e7e5"})
            assert "not your turn" in _error_text(wrong_turn)

            illegal = await c.call_tool(
                "make_move", {"game_id": gid, "token": alice, "move": "e2e5"})
            text = _error_text(illegal)
            assert "Illegal" in text
            assert "e2e4" in text  # the error lists the legal moves

            # An illegal move does not end or change the game.
            still = _data(await c.call_tool("get_state", {"game_id": gid}))
            assert still["status"] == "active"
            assert still["turn"] == "white"
            assert still["moves_uci"] == []
            _data(await c.call_tool("make_move", {"game_id": gid, "token": alice, "move": "e2e4"}))

            unknown = await c.call_tool(
                "make_move", {"game_id": "ffffffff", "token": alice, "move": "e7e5"})
            assert "No game with id" in _error_text(unknown)

            # Finish a second game, then try to move in it.
            created2 = _data(await c.call_tool("create_game", {"name": "carol"}))
            gid2, carol = created2["game_id"], created2["token"]
            dave = _data(await c.call_tool("join_game", {"game_id": gid2, "name": "dave"}))["token"]
            for token, move in [(carol, "f3"), (dave, "e5"), (carol, "g4"), (dave, "Qh4#")]:
                _data(await c.call_tool("make_move", {"game_id": gid2, "token": token, "move": move}))
            after_over = await c.call_tool(
                "make_move", {"game_id": gid2, "token": carol, "move": "e2e4"})
            assert "over" in _error_text(after_over)

    asyncio.run(scenario())


# ── 3. wait_for_turn ─────────────────────────────────────────────────────────


def test_wait_for_turn_returns_immediately_on_your_turn(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", "white")
        lobby.join_game(created["game_id"], "bob")
        t0 = time.monotonic()
        state = await lobby.wait_for_turn(created["game_id"], created["token"], timeout=5)
        elapsed = time.monotonic() - t0
        assert state["your_turn"] is True
        assert elapsed < 1

    asyncio.run(go())


def test_wait_for_turn_times_out_without_your_turn(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", "white")
        joined = lobby.join_game(created["game_id"], "bob")
        t0 = time.monotonic()
        state = await lobby.wait_for_turn(created["game_id"], joined["token"], timeout=0.2)
        elapsed = time.monotonic() - t0
        assert state["your_turn"] is False
        assert state["status"] == "active"
        assert 0.15 <= elapsed < 2

    asyncio.run(go())


def test_wait_for_turn_wakes_when_opponent_moves(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", "white")
        gid, alice = created["game_id"], created["token"]
        bob = lobby.join_game(gid, "bob")["token"]

        async def play_later():
            await asyncio.sleep(0.1)
            lobby.make_move(gid, alice, "e2e4")

        t0 = time.monotonic()
        state, _ = await asyncio.gather(
            lobby.wait_for_turn(gid, bob, timeout=5), play_later())
        elapsed = time.monotonic() - t0
        assert state["your_turn"] is True
        assert state["last_move"] == "e2e4"
        assert 0.08 <= elapsed < 3

    asyncio.run(go())


def test_wait_for_turn_over_mcp_timeout_returns_not_your_turn(tmp_path):
    async def scenario():
        lobby = make_lobby(tmp_path)
        async with Client(build_server(lobby), raise_exceptions=True) as c:
            created = _data(await c.call_tool("create_game", {"name": "alice"}))
            gid = created["game_id"]
            bob = _data(await c.call_tool("join_game", {"game_id": gid, "name": "bob"}))["token"]
            return _data(await c.call_tool(
                "wait_for_turn", {"game_id": gid, "token": bob, "timeout": 0.2}))

    state = asyncio.run(scenario())
    assert state["your_turn"] is False


# ── 4. move timeout ──────────────────────────────────────────────────────────


def test_side_to_move_loses_on_time(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path, move_timeout=0.2)
        created = lobby.create_game("alice", "white")
        gid = created["game_id"]
        bob = lobby.join_game(gid, "bob")["token"]
        state = await lobby.wait_for_turn(gid, bob, timeout=5)
        assert state["status"] == "over"
        assert state["result"] == "0-1"
        assert state["termination"] == "white lost on time"

    asyncio.run(go())


def test_black_loses_on_time_after_white_moves(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path, move_timeout=0.2)
        created = lobby.create_game("alice", "white")
        gid, alice = created["game_id"], created["token"]
        lobby.join_game(gid, "bob")
        lobby.make_move(gid, alice, "e2e4")
        state = await lobby.wait_for_turn(gid, alice, timeout=5)
        assert state["status"] == "over"
        assert state["result"] == "1-0"
        assert state["termination"] == "black lost on time"

    asyncio.run(go())


def test_no_clock_when_move_timeout_is_zero(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path, move_timeout=0)
        created = lobby.create_game("alice", "white")
        gid, alice = created["game_id"], created["token"]
        lobby.join_game(gid, "bob")
        state = await lobby.wait_for_turn(gid, alice, timeout=0.3)
        assert state["your_turn"] is True
        assert state["status"] == "active"
        assert "seconds_left" not in state

    asyncio.run(go())


def test_seconds_left_reported_when_clock_runs(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path, move_timeout=60)
        created = lobby.create_game("alice", "white")
        gid, alice = created["game_id"], created["token"]
        lobby.join_game(gid, "bob")
        state = lobby.state(lobby.game(gid), chess.WHITE)
        assert 0 <= state["seconds_left"] <= 60
        lobby.resign(gid, alice)  # cancels the clock task

    asyncio.run(go())


# ── 5. built-in opponents ────────────────────────────────────────────────────


def test_builtin_white_moves_first_when_agent_is_black(tmp_path):
    async def go():
        player = FakePlayer()
        lobby = make_lobby(tmp_path, player_factory=factory_for(player))
        created = lobby.create_game("alice", color="black", opponent="fake")
        assert created["color"] == "black"
        state = await lobby.wait_for_turn(created["game_id"], created["token"], timeout=5)
        assert state["your_turn"] is True
        assert len(state["moves_uci"]) == 1
        assert state["white"] == "FakeBot"
        assert state["black"] == "alice"
        assert player.calls == 1

    asyncio.run(go())


def test_builtin_that_raises_forfeits_the_game(tmp_path):
    async def go():
        player = FakePlayer(error=RuntimeError("boom"))
        lobby = make_lobby(tmp_path, player_factory=factory_for(player))
        created = lobby.create_game("alice", color="white", opponent="fake")
        gid, alice = created["game_id"], created["token"]
        lobby.make_move(gid, alice, "e2e4")  # builtin (black) now has to move and raises
        state = await lobby.wait_for_turn(gid, alice, timeout=5)
        assert state["status"] == "over"
        assert state["result"] == "1-0"
        assert state["termination"] == "black forfeited (RuntimeError)"
        assert "boom" not in state["termination"]   # provider details stay in the server log

    asyncio.run(go())


def test_builtin_close_is_called_after_game_ends(tmp_path):
    async def go():
        player = FakePlayer()
        lobby = make_lobby(tmp_path, player_factory=factory_for(player))
        created = lobby.create_game("alice", color="white", opponent="fake")
        lobby.resign(created["game_id"], created["token"])
        assert await eventually(lambda: player.closed == 1)
        assert player.calls == 0  # it never had to move

    asyncio.run(go())


def test_builtin_answer_after_resign_is_not_pushed(tmp_path):
    async def go():
        gate = threading.Event()
        player = FakePlayer(gate=gate)
        lobby = make_lobby(tmp_path, player_factory=factory_for(player))
        created = lobby.create_game("alice", color="white", opponent="fake")
        gid, alice = created["game_id"], created["token"]
        lobby.make_move(gid, alice, "e2e4")
        # Wait until the builtin is actually thinking (inside get_move).
        assert await asyncio.to_thread(player.entered.wait, 5)

        state = lobby.resign(gid, alice)
        assert state["status"] == "over"
        assert state["termination"] == "white resigned"

        gate.set()  # let the builtin's thread return a move now
        assert await _idle_tasks(lobby)
        final = lobby.state(lobby.game(gid))
        assert final["moves_uci"] == ["e2e4"]
        assert final["result"] == "0-1"
        assert final["termination"] == "white resigned"
        assert player.closed == 1

    asyncio.run(go())


def test_random_opponent_from_default_factory(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", color="black", opponent="random")
        state = await lobby.wait_for_turn(created["game_id"], created["token"], timeout=5)
        assert state["your_turn"] is True
        assert len(state["moves_uci"]) == 1

    asyncio.run(go())


# ── 6. opponent factory rejects bad specs ────────────────────────────────────


def test_default_factory_rejects_human_and_unknown_preset(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        with pytest.raises(GameError, match="human"):
            lobby.create_game("alice", opponent="human")
        with pytest.raises(GameError, match="Unknown preset"):
            lobby.create_game("alice", opponent="@no-such-preset")
        assert lobby.games == {}

    asyncio.run(go())


def test_factory_rejection_surfaces_as_tool_error(tmp_path):
    async def scenario():
        lobby = make_lobby(tmp_path)
        async with Client(build_server(lobby), raise_exceptions=True) as c:
            human = await c.call_tool("create_game", {"name": "alice", "opponent": "human"})
            assert "human" in _error_text(human)
            preset = await c.call_tool("create_game", {"name": "alice", "opponent": "@no-such-preset"})
            assert "Unknown preset" in _error_text(preset)

    asyncio.run(scenario())


# ── 7. webhooks ──────────────────────────────────────────────────────────────


def test_webhook_url_rejected_when_webhooks_disabled(tmp_path):
    lobby = make_lobby(tmp_path)  # webhooks default to off
    with pytest.raises(GameError, match="Webhooks are disabled"):
        lobby.create_game("alice", webhook_url="http://example.com/hook")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/hook", "http:///no-host"])
def test_webhook_url_must_be_http_when_enabled(tmp_path, url):
    lobby = make_lobby(tmp_path, webhooks=True)
    with pytest.raises(GameError, match="http"):
        lobby.create_game("alice", webhook_url=url)


def test_webhooks_post_your_turn_and_game_over(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_server, "_post_json", lambda url, payload: calls.append((url, payload)))
    hook_alice = "http://127.0.0.1:9/alice"
    hook_bob = "http://127.0.0.1:9/bob"

    async def go():
        lobby = make_lobby(tmp_path, webhooks=True)
        created = lobby.create_game("alice", "white", webhook_url=hook_alice)
        gid, alice = created["game_id"], created["token"]
        joined = lobby.join_game(gid, "bob", webhook_url=hook_bob)
        lobby.make_move(gid, alice, "e2e4")      # bob's turn now
        lobby.resign(gid, joined["token"])       # black resigns, white wins
        assert await eventually(lambda: len(calls) >= 4)
        return gid

    gid = asyncio.run(go())
    assert len(calls) == 4
    seen = {(url, payload["event"]) for url, payload in calls}
    assert seen == {
        (hook_alice, "your_turn"),
        (hook_bob, "your_turn"),
        (hook_alice, "game_over"),
        (hook_bob, "game_over"),
    }
    assert all(payload["game_id"] == gid for _, payload in calls)
    game_over = [p for _, p in calls if p["event"] == "game_over"]
    assert all(p["result"] == "1-0" for p in game_over)


# ── 8. resign ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("who", "result", "termination"), [
    ("white", "0-1", "white resigned"),
    ("black", "1-0", "black resigned"),
])
def test_resign_result_per_colour(tmp_path, who, result, termination):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", "white")
        gid = created["game_id"]
        bob = lobby.join_game(gid, "bob")["token"]
        token = created["token"] if who == "white" else bob
        state = lobby.resign(gid, token)
        assert state["status"] == "over"
        assert state["result"] == result
        assert state["termination"] == termination

    asyncio.run(go())


def test_resign_waiting_game_is_abandoned(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", "white")
        state = lobby.resign(created["game_id"], created["token"])
        assert state["status"] == "over"
        assert state["termination"] == "abandoned"
        with pytest.raises(GameError, match="already has two players|over"):
            lobby.join_game(created["game_id"], "bob")

    asyncio.run(go())


def test_resign_twice_is_an_error(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", "white")
        gid, alice = created["game_id"], created["token"]
        lobby.join_game(gid, "bob")
        lobby.resign(gid, alice)
        with pytest.raises(GameError, match="already over"):
            lobby.resign(gid, alice)

    asyncio.run(go())


# ── 9. joining, names, colours ───────────────────────────────────────────────


def test_join_full_game_is_an_error(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", "white")
        gid = created["game_id"]
        lobby.join_game(gid, "bob")
        with pytest.raises(GameError, match="already has two players"):
            lobby.join_game(gid, "carol")

    asyncio.run(go())


@pytest.mark.parametrize("name", [
    "",
    "   ",
    "a/b",
    "-leading-dash",
    ".dot",
    "x" * 41,
    "bad\nname",
    "<script>",
    "émile",
])
def test_invalid_names_rejected(tmp_path, name):
    async def go():
        lobby = make_lobby(tmp_path)
        with pytest.raises(GameError, match="name"):
            lobby.create_game(name)
        created = lobby.create_game("alice", "white")
        gid = created["game_id"]
        with pytest.raises(GameError, match="name"):
            lobby.join_game(gid, name)
        # The failed join left the seat free.
        assert lobby.game(gid).status == "waiting"

    asyncio.run(go())


def test_forty_character_name_is_accepted(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("a" * 40, "white")
        assert created["status"] == "waiting"

    asyncio.run(go())


def test_unknown_colour_rejected(tmp_path):
    lobby = make_lobby(tmp_path)
    with pytest.raises(GameError, match="color"):
        lobby.create_game("alice", color="green")


def test_random_colour_gives_opposite_colours(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", color="random")
        joined = lobby.join_game(created["game_id"], "bob")
        assert {created["color"], joined["color"]} == {"white", "black"}

    asyncio.run(go())


# ── 10. ELO ──────────────────────────────────────────────────────────────────


def test_elo_file_gets_mcp_entries_after_finished_game(tmp_path):
    elo_path = tmp_path / "r.json"

    async def go():
        lobby = make_lobby(tmp_path, elo_path=str(elo_path))
        created = lobby.create_game("alice", "white")
        gid, alice = created["game_id"], created["token"]
        bob = lobby.join_game(gid, "bob")["token"]
        for token, move in [(alice, "f3"), (bob, "e5"), (alice, "g4"), (bob, "Qh4#")]:
            lobby.make_move(gid, token, move)

    asyncio.run(go())
    ratings = json.loads(elo_path.read_text(encoding="utf-8"))
    assert "mcp:alice" in ratings
    assert "mcp:bob" in ratings


# ── 11. get_state visibility ─────────────────────────────────────────────────


def test_get_state_hides_turn_info_without_token_and_shows_legal_moves_on_turn(tmp_path):
    async def scenario():
        lobby = make_lobby(tmp_path)
        async with Client(build_server(lobby), raise_exceptions=True) as c:
            created = _data(await c.call_tool("create_game", {"name": "alice"}))
            gid, alice = created["game_id"], created["token"]
            bob = _data(await c.call_tool("join_game", {"game_id": gid, "name": "bob"}))["token"]

            public = _data(await c.call_tool("get_state", {"game_id": gid}))
            assert "your_turn" not in public
            assert "you" not in public
            assert "legal_moves" not in public

            mine = _data(await c.call_tool("get_state", {"game_id": gid, "token": alice}))
            assert mine["your_turn"] is True
            assert "e2e4" in mine["legal_moves"]
            assert len(mine["legal_moves"]) == 20  # start position

            theirs = _data(await c.call_tool("get_state", {"game_id": gid, "token": bob}))
            assert theirs["your_turn"] is False
            assert "legal_moves" not in theirs

            bad = await c.call_tool("get_state", {"game_id": gid, "token": "nope"})
            assert "Invalid token" in _error_text(bad)

    asyncio.run(scenario())


# ── 12. MCP surface, resign over MCP, CLI helpers ────────────────────────────


def test_tool_surface_is_registered(tmp_path):
    async def scenario():
        lobby = make_lobby(tmp_path)
        async with Client(build_server(lobby), raise_exceptions=True) as c:
            listed = await c.list_tools()
            return {tool.name for tool in listed.tools}

    names = asyncio.run(scenario())
    assert names == {
        "create_game", "join_game", "list_games", "get_state",
        "wait_for_turn", "make_move", "resign",
    }


def test_resign_over_mcp(tmp_path):
    async def scenario():
        lobby = make_lobby(tmp_path)
        async with Client(build_server(lobby), raise_exceptions=True) as c:
            created = _data(await c.call_tool("create_game", {"name": "alice"}))
            gid, alice = created["game_id"], created["token"]
            _data(await c.call_tool("join_game", {"game_id": gid, "name": "bob"}))
            return _data(await c.call_tool("resign", {"game_id": gid, "token": alice}))

    state = asyncio.run(scenario())
    assert state["status"] == "over"
    assert state["result"] == "0-1"
    assert state["termination"] == "white resigned"


def test_cli_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "--webhooks" in capsys.readouterr().out


@pytest.mark.parametrize(("host", "expected"), [
    ("127.0.0.1", True),
    ("::1", True),
    ("localhost", True),
    ("0.0.0.0", False),      # bind-all address, not loopback
    ("192.168.1.5", False),
    ("example.com", False),
])
def test_is_loopback(host, expected):
    assert _is_loopback(host) is expected


# ── input edge cases ─────────────────────────────────────────────────────────


def test_non_ascii_token_is_a_game_error(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path)
        created = lobby.create_game("alice", "white")
        with pytest.raises(GameError, match="Invalid token"):
            lobby.make_move(created["game_id"], "tökén", "e2e4")

    asyncio.run(go())


def test_malformed_webhook_url_is_a_game_error(tmp_path):
    lobby = make_lobby(tmp_path, webhooks=True)
    with pytest.raises(GameError):
        lobby.create_game("alice", webhook_url="http://[::1")


# ── review hardening ─────────────────────────────────────────────────────────


def test_webhook_host_must_be_allowlisted(tmp_path):
    lobby = make_lobby(tmp_path, webhooks=True)
    with pytest.raises(GameError, match="not allowed"):
        lobby.create_game("alice", webhook_url="http://169.254.169.254/latest")
    lobby.create_game("bob", webhook_url="http://localhost:9/hook")   # loopback is fine


def test_operator_can_allow_extra_webhook_host(tmp_path):
    lobby = make_lobby(tmp_path, webhooks=True, webhook_hosts=["Agents.example"])
    lobby.create_game("alice", webhook_url="https://agents.example/hook")


def test_webhook_post_refuses_redirects():
    import urllib.request
    handler = mcp_server._RefuseRedirect()
    req = urllib.request.Request("http://127.0.0.1:9/hook")
    assert handler.redirect_request(req, None, 302, "Found", {}, "http://10.0.0.1/") is None


def test_move_after_deadline_loses_on_time(tmp_path):
    async def go():
        lobby = make_lobby(tmp_path, move_timeout=60)
        created = lobby.create_game("alice", "white")
        gid, alice = created["game_id"], created["token"]
        lobby.join_game(gid, "bob")
        game = lobby.game(gid)
        game.turn_deadline = time.monotonic() - 1     # clock task not yet run
        with pytest.raises(GameError, match="lost on time"):
            lobby.make_move(gid, alice, "e2e4")
        assert game.status == "over"
        assert game.result == "0-1"
        assert game.termination == "white lost on time"
        assert not game.board.move_stack

    asyncio.run(go())


def test_stale_waiting_games_are_abandoned_and_finished_games_pruned(tmp_path, monkeypatch):
    async def go():
        monkeypatch.setattr(mcp_server, "KEEP_FINISHED", 1)
        lobby = make_lobby(tmp_path)
        stale = lobby.create_game("alice")["game_id"]
        lobby.game(stale).created -= mcp_server.WAITING_TTL + 1
        finished = []
        for name in ("p1", "p2"):
            c = lobby.create_game(name, "white")
            lobby.join_game(c["game_id"], name + "x")
            lobby.resign(c["game_id"], c["token"])
            finished.append(c["game_id"])
        lobby.create_game("carol")                 # triggers pruning
        # stale abandoned + 2 resigned = 3 finished; only the newest is kept
        assert stale not in lobby.games
        assert finished[0] not in lobby.games
        assert finished[1] in lobby.games

    asyncio.run(go())


def test_pgn_failure_does_not_block_finish(tmp_path, monkeypatch):
    async def go():
        lobby = make_lobby(tmp_path)
        monkeypatch.setattr(lobby, "_save_pgn", lambda game: 1 / 0)
        c = lobby.create_game("alice", "white")
        lobby.join_game(c["game_id"], "bob")
        state = lobby.resign(c["game_id"], c["token"])
        assert state["status"] == "over"

    asyncio.run(go())


def test_pgn_headers_are_sanitised(tmp_path):
    game = mcp_server.Game(id="x", board=chess.Board())
    game.seats[chess.WHITE] = mcp_server.Seat('evil"]\n[Foo "bar', "id", "t")
    game.seats[chess.BLACK] = mcp_server.Seat("bob", "id2", "t2")
    game.termination = "line1\nline2"
    headers = game.pgn().headers
    assert '"' not in headers["White"] and "\n" not in headers["White"]
    assert "\n" not in headers["Termination"]


def test_busy_builtin_is_closed_only_after_its_move_returns(tmp_path):
    async def go():
        gate = threading.Event()
        player = FakePlayer(gate=gate)
        lobby = make_lobby(tmp_path, player_factory=factory_for(player))
        c = lobby.create_game("alice", "white", opponent="fake")
        lobby.make_move(c["game_id"], c["token"], "e2e4")
        assert await eventually(player.entered.is_set)
        lobby.resign(c["game_id"], c["token"])
        await asyncio.sleep(0.05)
        assert player.closed == 0          # still thinking: no close underneath it
        gate.set()
        assert await eventually(lambda: player.closed == 1)

    asyncio.run(go())


def test_non_loopback_host_needs_allow_remote(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--host", "0.0.0.0"])
    assert exc.value.code == 2
    assert "--allow-remote" in capsys.readouterr().err


def test_remote_server_does_not_allow_loopback_webhooks(tmp_path):
    lobby = make_lobby(tmp_path, webhooks=True, loopback_webhooks=False,
                       webhook_hosts=["agents.example"])
    with pytest.raises(GameError, match="not allowed"):
        lobby.create_game("alice", webhook_url="http://127.0.0.1:6379/")
    lobby.create_game("bob", webhook_url="https://agents.example/hook")

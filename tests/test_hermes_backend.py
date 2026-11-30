"""Unit & integration tests for the hermes backend (wechatbridge.hermes_agent)."""

import asyncio
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from unittest import mock

from wechatbridge.config import config
from wechatbridge.hermes_agent import (
    _MAX_ARG_BYTES,
    _SESSION_STATE_FILE,
    _VALID_REASONING_LEVELS,
    _build_hermes_command,
    handle_hermes_slash_command,
    reset_session,
    run_hermes,
)
from wechatbridge.main import _cmd_backend, _handle_slash, _run_llm
from wechatbridge.runner_common import (
    KNOWN_BACKENDS,
    _host_home,
    default_prefs,
    get_session_dir,
    load_prefs,
    switch_backend_prefs,
    update_active_prefs,
)

FAKE_HERMES_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_hermes.py")


def _make_hermes_shim(directory: str) -> str:
    """Create a small executable wrapper invoking fake_hermes.py with sys.executable."""
    shim = os.path.join(directory, "hermes_shim")
    with open(shim, "w", encoding="utf-8") as f:
        f.write(f"#!/bin/sh\nexec {sys.executable!r} {FAKE_HERMES_PY!r} \"$@\"\n")
    os.chmod(shim, 0o755)
    return shim


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


class _HermesTestBase(unittest.IsolatedAsyncioTestCase):
    """Shared isolated fixture: temp session_base_dir + fake_hermes shim + JSONL log."""

    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="wcb_hermes_test_")
        self.addCleanup(lambda: shutil.rmtree(self.td, ignore_errors=True))

        self.sessions_dir = os.path.join(self.td, "sessions")
        os.makedirs(self.sessions_dir, exist_ok=True)
        self.log_path = os.path.join(self.td, "invocations.jsonl")
        self.shim = _make_hermes_shim(self.td)

        self._patchers = [
            mock.patch.object(config, "session_base_dir", self.sessions_dir),
            mock.patch.object(config, "hermes_binary_path", self.shim),
            mock.patch.object(config, "hermes_timeout", 30),
            mock.patch.dict(
                os.environ,
                {
                    "FAKE_HERMES_LOG": self.log_path,
                    "FAKE_HERMES_MODE": "ok",
                },
                clear=False,
            ),
        ]
        for p in self._patchers:
            p.start()
            self.addCleanup(p.stop)

    def _invocations(self) -> list[dict]:
        return _read_jsonl(self.log_path)


class TestHermesRegistration(unittest.TestCase):
    """Verify hermes is registered in KNOWN_BACKENDS, prefs, and config."""

    def test_known_backends_appends_hermes_last(self):
        self.assertEqual(KNOWN_BACKENDS[-1], "hermes")
        self.assertEqual(
            KNOWN_BACKENDS,
            ("agy", "grok", "codex", "dsh", "pig", "hermes"),
        )

    def test_default_prefs_and_switch(self):
        prefs = default_prefs()
        self.assertIn("hermes", prefs["by_backend"])
        old, new = switch_backend_prefs(prefs, "hermes")
        self.assertEqual(new, "hermes")
        self.assertEqual(prefs["backend"], "hermes")

    def test_config_fields_exist(self):
        self.assertTrue(hasattr(config, "hermes_binary_path"))
        self.assertTrue(hasattr(config, "hermes_timeout"))
        self.assertIsInstance(config.hermes_timeout, int)

    def test_reasoning_level_whitelist(self):
        uid = "u_reason_check"
        for lvl in ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"):
            self.assertIn(lvl, _VALID_REASONING_LEVELS)
            cmd = _build_hermes_command(
                "hi", "/tmp/s", "wx-u", create_if_missing=True, effort=lvl, user_id=uid,
            )
            self.assertIn("--reasoning", cmd)
            self.assertEqual(cmd[cmd.index("--reasoning") + 1], lvl)

        bad_cmd = _build_hermes_command(
            "hi", "/tmp/s", "wx-u", create_if_missing=True, effort="turbo", user_id=uid,
        )
        self.assertNotIn("--reasoning", bad_cmd)


class TestHermesExecution(_HermesTestBase):
    """Integration tests driving fake_hermes.py through run_hermes."""

    async def test_first_turn_creates_and_second_turn_continues(self):
        uid = "wx_user_alpha"
        reply1, arts1 = await run_hermes("你好 Hermes", uid)
        self.assertIn("你好 Hermes", reply1)
        self.assertEqual(arts1, [])

        reply2, arts2 = await run_hermes("第二轮追问", uid)
        self.assertIn("第二轮追问", reply2)
        self.assertEqual(arts2, [])

        calls = self._invocations()
        self.assertEqual(len(calls), 2)

        # Turn 1: has --create-if-missing
        self.assertIn("--create-if-missing", calls[0]["argv"])
        title1 = calls[0]["parsed"]["title"]
        self.assertTrue(title1.startswith("wx-"))

        # Turn 2: same title, NO --create-if-missing
        self.assertNotIn("--create-if-missing", calls[1]["argv"])
        self.assertEqual(calls[1]["parsed"]["title"], title1)
        self.assertIn("#2]", reply2)

        # Session state persisted on disk
        state_path = os.path.join(get_session_dir(uid), _SESSION_STATE_FILE)
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.assertEqual(state["title"], title1)
        self.assertEqual(state["generation"], 0)
        self.assertTrue(state["started"])

    async def test_env_home_is_host_home_and_cwd_is_session_dir(self):
        uid = "wx_user_env"
        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-should-be-stripped",
                "FAKE_SECRET_TOKEN": "tok-should-be-stripped",
            },
            clear=False,
        ):
            reply, _ = await run_hermes("check env", uid)
        self.assertIn("check env", reply)

        calls = self._invocations()
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(os.path.realpath(call["HOME"]), os.path.realpath(_host_home()))
        self.assertEqual(os.path.realpath(call["cwd"]), os.path.realpath(get_session_dir(uid)))
        self.assertEqual(os.path.realpath(call["parsed"]["in_dir"]), os.path.realpath(get_session_dir(uid)))
        self.assertFalse(call["has_secret_env"])

        # Explicit WECHATBRIDGE_HOST_HOME override is honored as child HOME
        custom_home = os.path.join(self.td, "custom_host_home")
        os.makedirs(custom_home, exist_ok=True)
        with mock.patch.dict(os.environ, {"WECHATBRIDGE_HOST_HOME": custom_home}, clear=False):
            await run_hermes("check host home override", uid)
        calls = self._invocations()
        self.assertEqual(len(calls), 2)
        self.assertEqual(os.path.realpath(calls[1]["HOME"]), os.path.realpath(custom_home))

    async def test_new_command_advances_title_and_restores_create(self):
        uid = "wx_user_reset"
        await run_hermes("round 1", uid)
        msg = await handle_hermes_slash_command("/new", uid)
        self.assertIn("对话已重置", msg)

        await run_hermes("round 2 after new", uid)
        calls = self._invocations()
        self.assertEqual(len(calls), 2)

        title1 = calls[0]["parsed"]["title"]
        title2 = calls[1]["parsed"]["title"]
        self.assertNotEqual(title1, title2)
        self.assertTrue(title2.endswith("-1"))
        self.assertIn("--create-if-missing", calls[1]["argv"])

        # /clear also increments generation again
        msg2 = await handle_hermes_slash_command("/clear", uid)
        self.assertIn("对话已重置", msg2)
        await run_hermes("round 3 after clear", uid)
        calls = self._invocations()
        self.assertEqual(len(calls), 3)
        self.assertTrue(calls[2]["parsed"]["title"].endswith("-2"))
        self.assertIn("--create-if-missing", calls[2]["argv"])

    async def test_missing_session_auto_retries_once_with_create(self):
        uid = "wx_user_missing"
        # Turn 1 creates session
        await run_hermes("init", uid)
        # Simulate gateway losing/pruning the session on disk
        marker = os.path.join(get_session_dir(uid), ".fake_hermes_sessions.json")
        os.unlink(marker)

        # Turn 2: first attempt omits --create-if-missing → fails with "No session found matching",
        # runner automatically retries once with --create-if-missing and succeeds.
        reply, _ = await run_hermes("recover me", uid)
        self.assertIn("recover me", reply)

        calls = self._invocations()
        self.assertEqual(len(calls), 3)
        self.assertIn("--create-if-missing", calls[0]["argv"])
        self.assertNotIn("--create-if-missing", calls[1]["argv"])
        self.assertIn("--create-if-missing", calls[2]["argv"])
        self.assertEqual(calls[1]["parsed"]["title"], calls[2]["parsed"]["title"])

    async def test_gateway_unreachable_returns_actionable_notice(self):
        uid = "wx_user_gw"
        for mode in ("gateway_down", "gateway_noninteractive"):
            with mock.patch.dict(os.environ, {"FAKE_HERMES_MODE": mode}, clear=False):
                reply, arts = await run_hermes("ping", uid)
            self.assertEqual(arts, [])
            self.assertIn("Hermes 未就绪", reply)
            self.assertIn("gateway", reply.lower())
            self.assertNotIn("Traceback", reply)
            self.assertNotIn("/home/", reply)

    async def test_timeout_returns_timeout_reply_and_kills_process(self):
        uid = "wx_user_timeout"
        with mock.patch.dict(
            os.environ,
            {"FAKE_HERMES_MODE": "timeout", "FAKE_HERMES_SLEEP": "30"},
            clear=False,
        ):
            reply, arts = await run_hermes("slow task", uid, timeout=1)
        self.assertEqual(arts, [])
        self.assertIn("处理超时", reply)
        self.assertIn("1", reply)

    async def test_oversized_prompt_rejected_without_spawning(self):
        uid = "wx_user_big"
        big_prompt = "a" * (_MAX_ARG_BYTES + 1024)
        reply, arts = await run_hermes(big_prompt, uid)
        self.assertEqual(arts, [])
        self.assertIn("消息过长", reply)
        self.assertEqual(self._invocations(), [])

    async def test_fallback_artifact_collected_and_state_file_excluded(self):
        uid = "wx_user_art"
        with mock.patch.dict(
            os.environ,
            {
                "FAKE_HERMES_MODE": "produce_file",
                "FAKE_HERMES_ARTIFACT_NAME": "summary.pdf",
            },
            clear=False,
        ):
            reply, arts = await run_hermes("make pdf", uid)
        self.assertIn("summary.pdf", reply)
        names = [name for name, _ in arts]
        self.assertIn("summary.pdf", names)
        self.assertNotIn(_SESSION_STATE_FILE, names)
        self.assertNotIn(".fake_hermes_sessions.json", names)

    async def test_binary_not_found_hints_env_var_without_host_path(self):
        uid = "wx_user_nobin"
        fake_missing = "/opt/nonexistent/secret-dir/hermes"
        with mock.patch.object(config, "hermes_binary_path", fake_missing):
            reply, arts = await run_hermes("hello", uid)
        self.assertEqual(arts, [])
        self.assertIn("HERMES_BIN_PATH", reply)
        self.assertNotIn("/opt/nonexistent", reply)

    async def test_generic_failure_hides_traceback_and_host_paths(self):
        uid = "wx_user_fail"
        with mock.patch.dict(os.environ, {"FAKE_HERMES_MODE": "fail"}, clear=False):
            reply, arts = await run_hermes("cause error", uid)
        self.assertEqual(arts, [])
        self.assertNotIn("Traceback", reply)
        self.assertNotIn("/home/operator", reply)

    async def test_at_path_outside_session_is_sanitized(self):
        uid = "wx_user_at"
        reply, _ = await run_hermes("read @/etc/passwd please", uid)
        calls = self._invocations()
        self.assertEqual(len(calls), 1)
        sent_prompt = calls[0]["parsed"]["prompt"]
        self.assertNotIn("/etc/passwd", sent_prompt)
        self.assertIn("[blocked-path]", sent_prompt)


class TestHermesSlashAndBackendSwitch(_HermesTestBase):
    """Test /model, /fast, /help, unsupported/forbidden commands, and /backend hermes."""

    async def test_model_and_fast_flags_passed_to_cli(self):
        uid = "wx_user_prefs"
        # Switch user to hermes so update_active_prefs stores under hermes slot
        sw = _cmd_backend("hermes", uid)
        self.assertIn("hermes", sw)

        # /model with no arg shows default
        show0 = await handle_hermes_slash_command("/model", uid)
        self.assertIn("默认", show0)

        # /model sets model
        set_m = await handle_hermes_slash_command("/model anthropic/claude-sonnet-4", uid)
        self.assertIn("anthropic/claude-sonnet-4", set_m)

        # /fast enables effort=low
        fast_on = await handle_hermes_slash_command("/fast", uid)
        self.assertIn("已开启快速模式", fast_on)

        await run_hermes("test flags", uid)
        calls = self._invocations()
        self.assertEqual(len(calls), 1)
        argv = calls[0]["argv"]
        self.assertIn("-m", argv)
        self.assertEqual(argv[argv.index("-m") + 1], "anthropic/claude-sonnet-4")
        self.assertIn("--reasoning", argv)
        self.assertEqual(argv[argv.index("--reasoning") + 1], "low")

        # Second bare /fast toggles off
        fast_off = await handle_hermes_slash_command("/fast", uid)
        self.assertIn("已关闭快速模式", fast_off)

        # /model default clears model
        clear_m = await handle_hermes_slash_command("/model default", uid)
        self.assertIn("默认", clear_m)

        await run_hermes("test cleared flags", uid)
        calls = self._invocations()
        self.assertEqual(len(calls), 2)
        self.assertNotIn("-m", calls[1]["argv"])
        self.assertNotIn("--reasoning", calls[1]["argv"])

        # Explicit off variants for /fast
        for off_arg in ("off", "0", "false", "no", "normal", "default", "reset", "clear"):
            await handle_hermes_slash_command("/fast", uid)
            self.assertEqual(load_prefs(uid)["effort"], "low")
            res = await handle_hermes_slash_command(f"/fast {off_arg}", uid)
            self.assertIn("已关闭快速模式", res)
            self.assertEqual(load_prefs(uid)["effort"], "")

        # /model reset and /model clear also clear
        for reset_arg in ("reset", "clear"):
            await handle_hermes_slash_command("/model gpt-5", uid)
            self.assertEqual(load_prefs(uid)["model"], "gpt-5")
            await handle_hermes_slash_command(f"/model {reset_arg}", uid)
            self.assertEqual(load_prefs(uid)["model"], "")

    async def test_slash_command_classification(self):
        uid = "wx_user_slash"
        help_text = await handle_hermes_slash_command("/help", uid)
        self.assertIn("hermes", help_text.lower())
        self.assertIn("/model", help_text)
        self.assertIn("/fast", help_text)
        self.assertIn("/new", help_text)
        self.assertIn("不支持", help_text)

        for cmd in ("/exit", "/quit", "/logout"):
            res = await handle_hermes_slash_command(cmd, uid)
            self.assertIn("微信端禁用", res)

        for cmd in ("/add-dir", "/persona", "/planning", "/models", "/agents", "/mcp"):
            res = await handle_hermes_slash_command(cmd, uid)
            self.assertIn("Hermes 后端不支持", res)

        # Unknown / commands return None for passthrough
        self.assertIsNone(await handle_hermes_slash_command("/custom-skill arg", uid))
        self.assertIsNone(await handle_hermes_slash_command("普通文本", uid))

    async def test_backend_switch_resets_session_and_dispatches(self):
        uid = "wx_user_dispatch"
        # Start on agy, switch to hermes via _cmd_backend
        res = _cmd_backend("hermes", uid)
        self.assertIn("助手引擎已切换", res)
        self.assertIn("hermes", res)
        self.assertEqual(load_prefs(uid)["backend"], "hermes")

        # Switching should have called reset_session (generation=1, started=False)
        state_path = os.path.join(get_session_dir(uid), _SESSION_STATE_FILE)
        self.assertTrue(os.path.isfile(state_path))
        with open(state_path, "r", encoding="utf-8") as f:
            state1 = json.load(f)
        self.assertEqual(state1["generation"], 1)
        self.assertFalse(state1["started"])

        # _run_llm routes to hermes_agent.run_hermes
        reply, _ = await _run_llm("via dispatcher", uid)
        self.assertIn("via dispatcher", reply)

        # _handle_slash routes to handle_hermes_slash_command
        slash_res = await _handle_slash(None, "/persona test", uid, "")
        self.assertIn("Hermes 后端不支持", slash_res)

        # Switch away and back → resets session again (generation=2)
        _cmd_backend("agy", uid)
        _cmd_backend("hermes", uid)
        with open(state_path, "r", encoding="utf-8") as f:
            state2 = json.load(f)
        self.assertEqual(state2["generation"], 2)
        self.assertFalse(state2["started"])


if __name__ == "__main__":
    unittest.main()

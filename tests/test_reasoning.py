"""Unit tests for the /reasoning slash command across all backends."""

import os
import shutil
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from wechatbridge import agy as agy_mod
from wechatbridge import codex as codex_mod
from wechatbridge import dsh as dsh_mod
from wechatbridge import grok as grok_mod
from wechatbridge import hermes_agent as hermes_mod
from wechatbridge import pig as pig_mod
from wechatbridge.config import config
from wechatbridge.main import _handle_slash, _is_instant_slash_command
from wechatbridge.runner_common import (
    format_error,
    load_prefs,
    parse_model_effort,
    save_prefs,
)

SAMPLE_LIVE_AGY_MODELS = """\
Fetching available models...
gemini-4-neon-high\tGemini 4 Neon (High)
gemini-4-neon-xhigh\tGemini 4 Neon (XHigh)
gemini-4-neon-medium\tGemini 4 Neon (Medium)
gemini-4-neon-low\tGemini 4 Neon (Low)
gemini-4-carbon-high\tGemini 4 Carbon (High)
gemini-4-carbon-medium\tGemini 4 Carbon (Medium)
gemini-4-carbon-low\tGemini 4 Carbon (Low)
gemini-pro-orchestrator-neon\tOrchestrator (Neon)
claude-opus-5-5-low\tClaude Opus 5.5 (Low)
claude-opus-5-5-medium\tClaude Opus 5.5 (Medium)
claude-opus-5-5-high\tClaude Opus 5.5 (High)
"""


class TestParseModelEffort(unittest.TestCase):
    def test_parses_all_recognized_suffixes(self):
        self.assertEqual(parse_model_effort("gemini-4-neon-xhigh"), ("gemini-4-neon", "xhigh"))
        self.assertEqual(parse_model_effort("gemini-4-neon-high"), ("gemini-4-neon", "high"))
        self.assertEqual(parse_model_effort("gemini-4-neon-medium"), ("gemini-4-neon", "medium"))
        self.assertEqual(parse_model_effort("gemini-4-neon-low"), ("gemini-4-neon", "low"))
        self.assertEqual(parse_model_effort("some-model-max"), ("some-model", "max"))
        self.assertEqual(parse_model_effort("gemini-pro-orchestrator-neon"), ("gemini-pro-orchestrator-neon", None))
        # Bare suffix token without a model base must not be split into empty base
        self.assertEqual(parse_model_effort("-high"), ("-high", None))
        self.assertEqual(parse_model_effort("-xhigh"), ("-xhigh", None))


class TestInstantSlashReasoning(unittest.TestCase):
    def test_bare_reasoning_is_instant_but_with_args_is_not(self):
        self.assertTrue(_is_instant_slash_command("/reasoning"))
        self.assertTrue(_is_instant_slash_command("  /REASONING  "))
        self.assertFalse(_is_instant_slash_command("/reasoning high"))
        self.assertFalse(_is_instant_slash_command("/effort low"))


class TestReasoningSlashCommand(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="wb-reasoning-")
        self._patchers = [
            patch.object(config, "session_base_dir", self.td),
            patch.object(config, "backend", "agy"),
        ]
        for p in self._patchers:
            p.start()

    def tearDown(self):
        for p in self._patchers:
            p.stop()
        shutil.rmtree(self.td, ignore_errors=True)

    # --- agy backend ---

    async def test_agy_global_default_model_reasoning_and_reset(self):
        """Code-level global default (gemini-4-neon-high) works seamlessly with
        /reasoning, /model, and /models out of the box."""
        uid = "u_agy_global_default"

        with patch.object(config, "agy_default_model", "gemini-4-neon-high"):
            # Bare /reasoning reflects global default model & effort
            r_show = await agy_mod.handle_slash_command("/reasoning", uid)
            self.assertIn("`gemini-4-neon-high`（全局默认）", r_show)
            self.assertIn("`high`（全局默认）", r_show)
            self.assertIn("`low` / `medium` / `high` / `xhigh`", r_show)

            # Bare /model also shows global default
            r_model = await agy_mod.handle_slash_command("/model", uid)
            self.assertIn("`gemini-4-neon-high`（全局默认）", r_model)

            # /reasoning xhigh upgrades global default family to gemini-4-neon-xhigh
            with patch(
                "wechatbridge.agy._run_agy_subcommand",
                new=AsyncMock(return_value=SAMPLE_LIVE_AGY_MODELS),
            ):
                r_xhigh = await agy_mod.handle_slash_command("/reasoning xhigh", uid)
            self.assertIn("gemini-4-neon-xhigh", r_xhigh)
            self.assertEqual(load_prefs(uid)["model"], "gemini-4-neon-xhigh")
            self.assertEqual(load_prefs(uid)["effort"], "")

            # /reasoning default returns to global default (clears per-user override)
            r_reset = await agy_mod.handle_slash_command("/reasoning default", uid)
            self.assertIn("已恢复全局默认 `gemini-4-neon-high`", r_reset)
            self.assertEqual(load_prefs(uid)["model"], "")
            self.assertEqual(load_prefs(uid)["effort"], "")

            # /model default restores global default from another family
            save_prefs(uid, {"backend": "agy", "model": "claude-opus-5-5-low", "effort": ""})
            r_mreset = await agy_mod.handle_slash_command("/model default", uid)
            self.assertIn("模型已恢复默认", r_mreset)
            self.assertIn("gemini-4-neon-high", r_mreset)
            self.assertEqual(load_prefs(uid)["model"], "")

    async def test_agy_no_model_show_set_reset_and_invalid(self):
        uid = "u_agy_nomodel"

        with patch.object(config, "agy_default_model", ""):
            # Show default
            r_show = await agy_mod.handle_slash_command("/reasoning", uid)
            self.assertIn("当前思考强度 (agy)", r_show)
            self.assertIn("默认（未指定）", r_show)
            self.assertIn("`xhigh`", r_show)

            # Set valid effort without calling `agy models`
            with patch("wechatbridge.agy._run_agy_subcommand", new=AsyncMock()) as mock_sub:
                r_set = await agy_mod.handle_slash_command("/reasoning XHIGH", uid)
            mock_sub.assert_not_awaited()
            self.assertIn("思考强度已切换", r_set)
            self.assertIn("`xhigh`", r_set)
            self.assertEqual(load_prefs(uid)["effort"], "xhigh")

            # Show reflects stored effort
            r_show2 = await agy_mod.handle_slash_command("/reasoning", uid)
            self.assertIn("`xhigh`", r_show2)

            # Invalid value rejected without mutating prefs
            r_bad = await agy_mod.handle_slash_command("/reasoning turbo", uid)
            self.assertIn("不支持的思考强度", r_bad)
            self.assertEqual(load_prefs(uid)["effort"], "xhigh")

            # Reset back to default
            r_reset = await agy_mod.handle_slash_command("/reasoning default", uid)
            self.assertIn("已恢复默认", r_reset)
            self.assertEqual(load_prefs(uid)["effort"], "")

            # /effort is intentionally NOT supported as an alias
            self.assertIsNone(await agy_mod.handle_slash_command("/effort low", uid))

    async def test_agy_with_suffixed_model_switches_model_id_and_validates(self):
        uid = "u_agy_model"
        save_prefs(uid, {"backend": "agy", "model": "gemini-4-neon-high", "effort": ""})

        # Show reflects embedded suffix from model id
        r_show = await agy_mod.handle_slash_command("/reasoning", uid)
        self.assertIn("gemini-4-neon-high", r_show)
        self.assertIn("`high`", r_show)
        self.assertIn("`xhigh`", r_show)

        # Switch to xhigh via live `agy models`
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=SAMPLE_LIVE_AGY_MODELS),
        ) as mock_sub:
            r_xhigh = await agy_mod.handle_slash_command("/reasoning xhigh", uid)
        mock_sub.assert_awaited_once_with(["models"], uid)
        self.assertIn("思考强度已切换", r_xhigh)
        self.assertIn("gemini-4-neon-xhigh", r_xhigh)
        prefs = load_prefs(uid)
        self.assertEqual(prefs["model"], "gemini-4-neon-xhigh")
        self.assertEqual(prefs["effort"], "")

        # Reset strips suffix back to bare family alias (or global default for default family)
        with patch.object(config, "agy_default_model", ""):
            r_reset = await agy_mod.handle_slash_command("/reasoning reset", uid)
        self.assertIn("已恢复默认", r_reset)
        self.assertIn("`gemini-4-neon`", r_reset)
        prefs = load_prefs(uid)
        self.assertEqual(prefs["model"], "gemini-4-neon")
        self.assertEqual(prefs["effort"], "")

    async def test_agy_rejects_unshipped_level_for_family_and_nonsuffixed_models(self):
        uid = "u_agy_reject"
        save_prefs(uid, {"backend": "agy", "model": "claude-opus-5-5-high", "effort": ""})

        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=SAMPLE_LIVE_AGY_MODELS),
        ):
            r_err = await agy_mod.handle_slash_command("/reasoning xhigh", uid)
        self.assertIn("当前模型不支持该思考强度", r_err)
        self.assertIn("`low` / `medium` / `high`", r_err)
        self.assertEqual(load_prefs(uid)["model"], "claude-opus-5-5-high")

        # Non-suffixed model (orchestrator)
        save_prefs(uid, {"backend": "agy", "model": "gemini-pro-orchestrator-neon", "effort": ""})
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=SAMPLE_LIVE_AGY_MODELS),
        ):
            r_orch = await agy_mod.handle_slash_command("/reasoning low", uid)
        self.assertIn("当前模型不支持调整思考强度", r_orch)
        self.assertEqual(load_prefs(uid)["model"], "gemini-pro-orchestrator-neon")

    async def test_agy_falls_back_to_local_family_table_when_models_call_fails(self):
        uid = "u_agy_fallback"
        err_reply = format_error("查询超时", "查询超时，请稍后再试。")

        # Known family succeeds via fallback table
        save_prefs(uid, {"backend": "agy", "model": "gemini-4-neon-high", "effort": ""})
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=err_reply),
        ):
            r_ok = await agy_mod.handle_slash_command("/reasoning low", uid)
        self.assertIn("gemini-4-neon-low", r_ok)
        self.assertEqual(load_prefs(uid)["model"], "gemini-4-neon-low")

        # Known family rejects unsupported level via fallback table
        save_prefs(uid, {"backend": "agy", "model": "claude-opus-5-5-high", "effort": ""})
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=err_reply),
        ):
            r_no = await agy_mod.handle_slash_command("/reasoning xhigh", uid)
        self.assertIn("当前模型不支持该思考强度", r_no)

        # Unknown model cannot be verified when `agy models` fails
        save_prefs(uid, {"backend": "agy", "model": "some-unknown-model", "effort": ""})
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=err_reply),
        ):
            r_fail = await agy_mod.handle_slash_command("/reasoning low", uid)
        self.assertIn("无法校验当前模型支持的思考强度", r_fail)

    # --- codex backend ---

    async def test_codex_reasoning_and_command_flag(self):
        uid = "u_codex_reason"
        save_prefs(uid, {"backend": "codex", "model": "gpt-5-codex", "effort": ""})

        r_set = await codex_mod.handle_codex_slash_command("/reasoning xhigh", uid)
        self.assertIn("思考强度已切换", r_set)
        prefs = load_prefs(uid)
        self.assertEqual(prefs["effort"], "xhigh")

        cmd = codex_mod._build_codex_command("hello", prefs, first=True)
        self.assertIn("model_reasoning_effort=xhigh", cmd)

        r_bad = await codex_mod.handle_codex_slash_command("/reasoning max", uid)
        self.assertIn("不支持的思考强度", r_bad)
        self.assertEqual(load_prefs(uid)["effort"], "xhigh")

        r_reset = await codex_mod.handle_codex_slash_command("/reasoning default", uid)
        self.assertIn("已恢复默认", r_reset)
        self.assertEqual(load_prefs(uid)["effort"], "")

    # --- grok backend ---

    async def test_grok_reasoning_and_command_flag(self):
        uid = "u_grok_reason"
        save_prefs(uid, {"backend": "grok", "model": "grok-4", "effort": ""})

        r_set = await grok_mod.handle_grok_slash_command("/reasoning medium", uid)
        self.assertIn("思考强度已切换", r_set)
        prefs = load_prefs(uid)
        self.assertEqual(prefs["effort"], "medium")

        cmd = grok_mod._build_grok_command("hello", prefs, first=True)
        self.assertIn("--reasoning-effort", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-effort") + 1], "medium")

        r_bad = await grok_mod.handle_grok_slash_command("/reasoning xhigh", uid)
        self.assertIn("不支持的思考强度", r_bad)
        self.assertEqual(load_prefs(uid)["effort"], "medium")

    # --- pig backend ---

    async def test_pig_reasoning_and_command_flag(self):
        uid = "u_pig_reason"
        save_prefs(uid, {"backend": "pig", "model": "", "effort": ""})

        r_show = await pig_mod.handle_pig_slash_command("/reasoning", uid)
        self.assertIn(pig_mod.PIG_MODEL_ID, r_show)
        self.assertIn("`high`（默认）", r_show)

        r_set = await pig_mod.handle_pig_slash_command("/reasoning medium", uid)
        self.assertIn("思考强度已切换", r_set)
        prefs = load_prefs(uid)
        self.assertEqual(prefs["effort"], "medium")

        cmd = pig_mod._build_pig_command("hello", [], prefs, use_continue=False, append_prompt_arg="")
        self.assertIn("--thinking", cmd)
        self.assertEqual(cmd[cmd.index("--thinking") + 1], "medium")

        r_bad = await pig_mod.handle_pig_slash_command("/reasoning xhigh", uid)
        self.assertIn("不支持的思考强度", r_bad)

    # --- hermes backend ---

    async def test_hermes_reasoning_includes_none_and_ultra(self):
        uid = "u_hermes_reason"
        save_prefs(uid, {"backend": "hermes", "model": "", "effort": ""})

        # 'none' is a valid hermes reasoning level, not a reset keyword
        r_none = await hermes_mod.handle_hermes_slash_command("/reasoning none", uid)
        self.assertIn("思考强度已切换", r_none)
        self.assertEqual(load_prefs(uid)["effort"], "none")

        r_ultra = await hermes_mod.handle_hermes_slash_command("/reasoning ultra", uid)
        self.assertIn("思考强度已切换", r_ultra)
        self.assertEqual(load_prefs(uid)["effort"], "ultra")

        cmd = hermes_mod._build_hermes_command(
            "hi", uid, title="t1", create_if_missing=True, effort="ultra"
        )
        self.assertIn("--reasoning", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning") + 1], "ultra")

        r_reset = await hermes_mod.handle_hermes_slash_command("/reasoning default", uid)
        self.assertIn("已恢复默认", r_reset)
        self.assertEqual(load_prefs(uid)["effort"], "")

    # --- dsh backend ---

    async def test_dsh_reasoning_is_explicitly_unsupported(self):
        uid = "u_dsh_reason"
        r1 = await dsh_mod.handle_dsh_slash_command("/reasoning", uid)
        r2 = await dsh_mod.handle_dsh_slash_command("/reasoning high", uid)
        self.assertIn("不支持 dsh 引擎", r1)
        self.assertIn("不支持 dsh 引擎", r2)

    # --- help & per-backend persistence ---

    async def test_help_lists_reasoning_and_backend_switch_preserves_effort(self):
        self.assertIn("/reasoning", agy_mod._cmd_help())
        self.assertIn("/reasoning", codex_mod._cmd_help())
        self.assertIn("/reasoning", grok_mod._cmd_help())
        self.assertIn("/reasoning", pig_mod._cmd_pig_help())
        self.assertIn("/reasoning", hermes_mod._cmd_help())

        uid = "u_backend_mem"
        # Set agy effort/model, switch to codex, set codex effort=xhigh, switch back to agy
        with patch.object(config, "agy_default_model", ""):
            await _handle_slash(None, "/reasoning high", uid, "ctx")
            self.assertEqual(load_prefs(uid)["effort"], "high")

            await _handle_slash(None, "/backend codex", uid, "ctx")
            self.assertEqual(load_prefs(uid)["effort"], "")
            await _handle_slash(None, "/reasoning xhigh", uid, "ctx")
            self.assertEqual(load_prefs(uid)["effort"], "xhigh")

            await _handle_slash(None, "/backend agy", uid, "ctx")
            self.assertEqual(load_prefs(uid)["effort"], "high")


if __name__ == "__main__":
    unittest.main()

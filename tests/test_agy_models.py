"""Unit tests for agy /models WeChat formatting and deduplication."""

import unittest
from unittest.mock import AsyncMock, patch

from wechatbridge.agy import (
    _cmd_models,
    _display_name_is_redundant,
    _format_agy_models,
    _parse_agy_model_ids,
    handle_slash_command,
)
from wechatbridge.runner_common import EMPTY_REPLY, format_error


SAMPLE_AGY_MODELS_OUTPUT = """\
Fetching available models...
gemini-4-neon-high\tGemini 4 Neon (High)
gemini-4-neon-xhigh\tGemini 4 Neon (XHigh)
gemini-4-neon-medium\tGemini 4 Neon (Medium)
gemini-4-neon-low\tGemini 4 Neon (Low)
gemini-4-carbon-medium\tGemini 4 Carbon (Medium)
gemini-pro-orchestrator-neon\tOrchestrator (Neon)
gemini-pro-orchestrator\tOrchestrator (Carbon)
claude-opus-5-5-low\tClaude Opus 5.5 (Low)
gpt-oss-120b-medium\tGPT-OSS 120B (Medium)
"""


class TestFormatAgyModels(unittest.TestCase):
    def test_redundant_display_name_detection(self):
        self.assertTrue(_display_name_is_redundant("gemini-4-neon-high", "Gemini 4 Neon (High)"))
        self.assertTrue(_display_name_is_redundant("claude-opus-5-5-low", "Claude Opus 5.5 (Low)"))
        self.assertTrue(_display_name_is_redundant("gpt-oss-120b-medium", "GPT-OSS 120B (Medium)"))
        self.assertTrue(_display_name_is_redundant("gemini-pro-orchestrator-neon", "Orchestrator (Neon)"))
        self.assertFalse(_display_name_is_redundant("gemini-pro-orchestrator", "Orchestrator (Carbon)"))

    def test_formats_bullet_list_without_tabs_or_redundant_names(self):
        formatted = _format_agy_models(
            SAMPLE_AGY_MODELS_OUTPUT,
            current_model="gemini-4-neon-high",
        )
        self.assertNotIn("\t", formatted)
        self.assertNotIn("Fetching available models", formatted)
        self.assertIn("可用模型 (agy)", formatted)
        self.assertIn("- `gemini-4-neon-high`（当前）", formatted)
        self.assertIn("- `gemini-4-neon-xhigh`\n- `gemini-4-neon-medium`", formatted)
        # Redundant display names are omitted
        self.assertNotIn("Gemini 4 Neon (High)", formatted)
        self.assertNotIn("Claude Opus 5.5 (Low)", formatted)
        self.assertNotIn("GPT-OSS 120B (Medium)", formatted)
        self.assertNotIn("Orchestrator (Neon)", formatted)
        # Non-redundant label is preserved
        self.assertIn("- `gemini-pro-orchestrator` — Orchestrator (Carbon)", formatted)
        self.assertIn("用 `/model <名称>` 切换", formatted)

    def test_deduplicates_repeated_model_ids(self):
        dup_raw = (
            "gemini-4-neon-high\tGemini 4 Neon (High)\n"
            "gemini-4-neon-high\tGemini 4 Neon (High)\n"
            "gemini-4-neon-low\tGemini 4 Neon (Low)\n"
        )
        self.assertEqual(
            _parse_agy_model_ids(dup_raw),
            ["gemini-4-neon-high", "gemini-4-neon-low"],
        )
        formatted = _format_agy_models(dup_raw)
        self.assertEqual(formatted.count("gemini-4-neon-high"), 1)

    def test_empty_and_unstructured_fallback(self):
        self.assertEqual(_format_agy_models("   \n"), EMPTY_REPLY)
        fallback = _format_agy_models("some custom header\nanother note")
        self.assertIn("- some custom header\n- another note", fallback)


class TestAgyModelsSlashCommand(unittest.IsolatedAsyncioTestCase):
    async def test_models_slash_command_formats_output(self):
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=SAMPLE_AGY_MODELS_OUTPUT),
        ) as mock_sub, patch(
            "wechatbridge.agy.load_prefs",
            return_value={"model": "gemini-4-neon-high", "effort": ""},
        ):
            reply = await handle_slash_command("/models", "wx_u1")

        mock_sub.assert_awaited_once_with(["models"], "wx_u1")
        self.assertIn("- `gemini-4-neon-high`（当前）", reply)
        self.assertNotIn("\t", reply)

    async def test_models_error_passes_through(self):
        err = format_error("查询超时", "查询超时，请稍后再试。")
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=err),
        ):
            reply = await _cmd_models("wx_u1")
        self.assertEqual(reply, err)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for agy /usage (and /quota) slash command and output formatting."""

import unittest
from unittest.mock import AsyncMock, patch

from wechatbridge.agy import _cmd_help, _cmd_usage, _format_agy_usage, handle_slash_command
from wechatbridge.runner_common import EMPTY_REPLY, format_error


SAMPLE_AGY_QUOTA_OUTPUT = """\
Quota:
Gemini Models          Weekly Limit Remaining     36%   2026-12-03 22:23 HKT
Gemini Models          Five Hour Limit Remaining  78%   2026-11-30 15:34 HKT
Claude and GPT models  Weekly Limit Remaining     100%  1970-01-01 08:00 HKT
Claude and GPT models  Five Hour Limit Remaining  100%  1970-01-01 08:00 HKT
"""


class TestFormatAgyUsage(unittest.TestCase):
    def test_formats_standard_quota_table(self):
        formatted = _format_agy_usage(SAMPLE_AGY_QUOTA_OUTPUT)
        self.assertIn("模型配额 (agy)", formatted)
        self.assertIn("**Gemini Models**", formatted)
        self.assertIn("**Claude and GPT models**", formatted)

        # Five-hour window should appear before weekly window for the same group.
        idx_5h = formatted.index("5小时剩余：`78%`（重置：2026-11-30 15:34 HKT）")
        idx_wk = formatted.index("每周剩余：`36%`（重置：2026-12-03 22:23 HKT）")
        self.assertLess(idx_5h, idx_wk)

        # Epoch-0 reset timestamp at 100% renders cleanly without bogus 1970 date.
        self.assertNotIn("1970-01-01", formatted)
        self.assertIn("5小时剩余：`100%`（未开始计时）", formatted)
        self.assertIn("每周剩余：`100%`（未开始计时）", formatted)

    def test_formats_tsv_pipe_output_with_iso_utc_timestamps(self):
        tsv_raw = (
            "Gemini Models\tWeekly Limit Remaining\t34%\t2026-12-03T14:23:22Z\n"
            "Gemini Models\tFive Hour Limit Remaining\t74%\t2026-11-30T07:34:48Z\n"
            "Claude and GPT models\tWeekly Limit Remaining\t100%\t1970-01-01T00:00:00Z\n"
            "Claude and GPT models\tFive Hour Limit Remaining\t100%\t1970-01-01T00:00:00Z\n"
        )
        formatted = _format_agy_usage(tsv_raw)
        self.assertIn("**Gemini Models**", formatted)
        self.assertIn("5小时剩余：`74%`（重置：", formatted)
        self.assertIn("每周剩余：`34%`（重置：", formatted)
        self.assertLess(formatted.index("5小时剩余：`74%`"), formatted.index("每周剩余：`34%`"))
        self.assertNotIn("1970-01-01", formatted)
        self.assertIn("5小时剩余：`100%`（未开始计时）", formatted)

    def test_preserves_extra_summary_lines(self):
        raw = SAMPLE_AGY_QUOTA_OUTPUT + "\nAI Credits Remaining: 250\n"
        formatted = _format_agy_usage(raw)
        self.assertIn("AI Credits Remaining: 250", formatted)
        self.assertIn("**Gemini Models**", formatted)

    def test_unknown_format_falls_back_verbatim(self):
        raw = "Plan: Pro\nRemaining: plenty"
        formatted = _format_agy_usage(raw)
        self.assertIn("模型配额 (agy)", formatted)
        self.assertIn("Plan: Pro", formatted)
        self.assertIn("Remaining: plenty", formatted)

    def test_empty_output_returns_empty_reply(self):
        self.assertEqual(_format_agy_usage("   \n  "), EMPTY_REPLY)


class TestAgyUsageSlashCommand(unittest.IsolatedAsyncioTestCase):
    async def test_usage_and_quota_commands_call_agy_headless(self):
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=SAMPLE_AGY_QUOTA_OUTPUT),
        ) as mock_sub:
            reply_usage = await handle_slash_command("/usage", "wx_user_1")
            reply_quota = await handle_slash_command("/quota", "wx_user_1")

        self.assertEqual(mock_sub.await_count, 2)
        for call in mock_sub.await_args_list:
            self.assertEqual(call.args[0], ["-p", "/usage", "--print-timeout", "25s"])
            self.assertEqual(call.args[1], "wx_user_1")

        self.assertEqual(reply_usage, reply_quota)
        self.assertIn("5小时剩余：`78%`", reply_usage)
        self.assertNotIn("微信端不支持", reply_usage)

    async def test_error_bubble_passes_through_unmodified(self):
        err = format_error("查询超时", "查询超时，请稍后再试。")
        with patch(
            "wechatbridge.agy._run_agy_subcommand",
            new=AsyncMock(return_value=err),
        ):
            reply = await _cmd_usage("wx_user_1")
        self.assertEqual(reply, err)

    async def test_credits_stays_unsupported(self):
        reply = await handle_slash_command("/credits", "wx_user_1")
        self.assertIn("微信端不支持", reply)

    def test_help_lists_usage(self):
        help_text = _cmd_help()
        self.assertIn("/usage", help_text)
        self.assertIn("/quota", help_text)


if __name__ == "__main__":
    unittest.main()

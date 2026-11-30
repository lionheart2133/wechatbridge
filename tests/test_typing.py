"""Unit & integration tests for WeChat iLink typing indicator ("对方正在输入...")."""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from wechatbridge.config import config
from wechatbridge.ilink import ILinkClient, TYPING_START, TYPING_STOP
from wechatbridge.main import (
    _TypingController,
    _is_instant_slash_command,
    pending_confirms,
    process_message,
)


def _make_text_msg(text: str, user_id: str = "u_typing", ctx: str = "ctx-1") -> dict:
    return {
        "from_user_id": user_id,
        "context_token": ctx,
        "message_type": 1,
        "item_list": [{"type": 1, "text_item": {"text": text}}],
    }


def _mock_http_json(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json = MagicMock(return_value=payload)
    return resp


class TestILinkTypingProtocol(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = ILinkClient()
        self.client.state.baseurl = "https://ilink.example"
        self.client.state.bot_token = "tok-secret"

    async def asyncTearDown(self):
        await self.client.close()

    async def test_getconfig_and_sendtyping_payloads_and_caching(self):
        post_calls = []

        async def _fake_post(url, headers=None, json=None, timeout=None):
            post_calls.append((url, headers, json, timeout))
            if url.endswith("/ilink/bot/getconfig"):
                return _mock_http_json({"ret": 0, "typing_ticket": "ticket-abc"})
            if url.endswith("/ilink/bot/sendtyping"):
                return _mock_http_json({"ret": 0})
            raise AssertionError(f"Unexpected URL: {url}")

        self.client.http_client.post = AsyncMock(side_effect=_fake_post)

        ok1 = await self.client.send_typing(
            to_user_id="wx-1",
            baseurl="https://ilink.example",
            bot_token="tok-secret",
            status=TYPING_START,
            context_token="ctx-xyz",
        )
        ok2 = await self.client.send_typing(
            to_user_id="wx-1",
            baseurl="https://ilink.example",
            bot_token="tok-secret",
            status=TYPING_STOP,
            context_token="ctx-xyz",
        )

        self.assertTrue(ok1)
        self.assertTrue(ok2)
        # 1 getconfig + 2 sendtyping (second call hits cache)
        self.assertEqual(len(post_calls), 3)

        cfg_url, cfg_headers, cfg_body, _ = post_calls[0]
        self.assertEqual(cfg_url, "https://ilink.example/ilink/bot/getconfig")
        self.assertEqual(cfg_headers["Authorization"], "Bearer tok-secret")
        self.assertEqual(cfg_body["ilink_user_id"], "wx-1")
        self.assertEqual(cfg_body["context_token"], "ctx-xyz")
        self.assertIn("base_info", cfg_body)

        start_url, _, start_body, _ = post_calls[1]
        self.assertEqual(start_url, "https://ilink.example/ilink/bot/sendtyping")
        self.assertEqual(start_body["ilink_user_id"], "wx-1")
        self.assertEqual(start_body["typing_ticket"], "ticket-abc")
        self.assertEqual(start_body["status"], TYPING_START)
        self.assertIn("base_info", start_body)

        stop_url, _, stop_body, _ = post_calls[2]
        self.assertEqual(stop_url, "https://ilink.example/ilink/bot/sendtyping")
        self.assertEqual(stop_body["typing_ticket"], "ticket-abc")
        self.assertEqual(stop_body["status"], TYPING_STOP)

    async def test_ticket_refreshes_after_ttl_expiry_on_stop(self):
        ticket_seq = iter(["ticket-1", "ticket-2"])
        getconfig_count = 0
        seen_tickets = []

        async def _fake_post(url, headers=None, json=None, timeout=None):
            nonlocal getconfig_count
            if url.endswith("/ilink/bot/getconfig"):
                getconfig_count += 1
                return _mock_http_json({"ret": 0, "typing_ticket": next(ticket_seq)})
            seen_tickets.append((json["status"], json["typing_ticket"]))
            return _mock_http_json({"ret": 0})

        self.client.http_client.post = AsyncMock(side_effect=_fake_post)

        t_now = 1000.0
        with patch.object(config, "typing_ticket_ttl", 60.0), patch(
            "wechatbridge.ilink.time.monotonic", side_effect=lambda: t_now
        ):
            await self.client.send_typing(
                "wx-1", "https://ilink.example", "tok-secret", status=TYPING_START
            )
            # Advance past TTL so stop_typing must refresh ticket rather than no-op
            t_now = 1100.0
            await self.client.send_typing(
                "wx-1", "https://ilink.example", "tok-secret", status=TYPING_STOP
            )

        self.assertEqual(getconfig_count, 2)
        self.assertEqual(seen_tickets, [(TYPING_START, "ticket-1"), (TYPING_STOP, "ticket-2")])

    async def test_nonzero_ret_invalidates_cached_ticket(self):
        getconfig_count = 0

        async def _fake_post(url, headers=None, json=None, timeout=None):
            nonlocal getconfig_count
            if url.endswith("/ilink/bot/getconfig"):
                getconfig_count += 1
                return _mock_http_json({"ret": 0, "typing_ticket": f"ticket-{getconfig_count}"})
            if json["typing_ticket"] == "ticket-1":
                return _mock_http_json({"ret": -2})
            return _mock_http_json({"ret": 0})

        self.client.http_client.post = AsyncMock(side_effect=_fake_post)

        ok1 = await self.client.send_typing(
            "wx-1", "https://ilink.example", "tok-secret", status=TYPING_START
        )
        ok2 = await self.client.send_typing(
            "wx-1", "https://ilink.example", "tok-secret", status=TYPING_START
        )

        self.assertFalse(ok1)
        self.assertTrue(ok2)
        self.assertEqual(getconfig_count, 2)

    async def test_network_error_is_nonfatal_and_preserves_auth_state(self):
        self.client.http_client.post = AsyncMock(side_effect=RuntimeError("boom"))
        ok = await self.client.send_typing(
            "wx-1", "https://ilink.example", "tok-secret", status=TYPING_START
        )
        self.assertFalse(ok)
        self.assertEqual(self.client.state.bot_token, "tok-secret")


class TestTypingLifecycleIntegration(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        pending_confirms.clear()

    def tearDown(self):
        pending_confirms.clear()

    def test_instant_slash_classifier(self):
        self.assertTrue(_is_instant_slash_command("/help"))
        self.assertTrue(_is_instant_slash_command("/version"))
        self.assertTrue(_is_instant_slash_command("/clear"))
        self.assertTrue(_is_instant_slash_command("/model"))
        self.assertFalse(_is_instant_slash_command("/model gemini-4-neon-high"))
        self.assertFalse(_is_instant_slash_command("/usage"))
        self.assertFalse(_is_instant_slash_command("/quota"))
        self.assertFalse(_is_instant_slash_command("/models"))
        self.assertFalse(_is_instant_slash_command("hello"))

    async def test_controller_sends_periodic_heartbeats_then_stop(self):
        statuses = []

        class _FakeClient:
            state = MagicMock(baseurl="https://ilink.example", bot_token="tok")

            async def send_typing(self, to_user_id, baseurl, bot_token, *, status, context_token=""):
                statuses.append(status)
                return True

        ctrl = _TypingController(_FakeClient(), "u1", "ctx1")
        # Override interval after clamping for fast deterministic unit test
        ctrl.interval = 0.03
        with patch.object(config, "typing_indicator", True):
            ctrl.start()
            await asyncio.sleep(0.08)
            await ctrl.stop()
            # Idempotent second stop must not emit another TYPING_STOP
            await ctrl.stop()

        self.assertGreaterEqual(statuses.count(TYPING_START), 2)
        self.assertEqual(statuses[-1], TYPING_STOP)
        self.assertEqual(statuses.count(TYPING_STOP), 1)

    async def test_normal_message_starts_and_stops_typing(self):
        events = []

        class _FakeClient:
            state = MagicMock(baseurl="https://ilink.example", bot_token="tok")

            async def send_typing(self, to_user_id, baseurl, bot_token, *, status, context_token=""):
                events.append(("typing", status))
                return True

            async def send_message(self, to_user_id, text, context_token, baseurl, bot_token):
                events.append(("msg", text))
                return True

        async def _slow_llm(client, from_user, context_token, prompt):
            await asyncio.sleep(0.02)
            return "hello back", []

        with patch.object(config, "allowed_senders", ["*"]), \
             patch.object(config, "progress_notice", False), \
             patch.object(config, "typing_indicator", True), \
             patch("wechatbridge.main.maybe_notify_admin", new=AsyncMock()), \
             patch("wechatbridge.main.is_dangerous", return_value=False), \
             patch("wechatbridge.main._run_llm_with_guard", side_effect=_slow_llm):
            await process_message(_FakeClient(), _make_text_msg("hi"))

        self.assertIn(("typing", TYPING_START), events)
        self.assertIn(("msg", "hello back"), events)
        self.assertEqual(events[-1], ("typing", TYPING_STOP))
        # TYPING_START happened before reply was sent; TYPING_STOP after reply finished.
        self.assertLess(events.index(("typing", TYPING_START)), events.index(("msg", "hello back")))

    async def test_instant_slash_skips_typing_while_usage_enables_it(self):
        typing_calls = []

        class _FakeClient:
            state = MagicMock(baseurl="https://ilink.example", bot_token="tok")

            async def send_typing(self, to_user_id, baseurl, bot_token, *, status, context_token=""):
                typing_calls.append(status)
                return True

            async def send_message(self, to_user_id, text, context_token, baseurl, bot_token):
                return True

        async def _fake_slash(client, text, user_id, context_token):
            await asyncio.sleep(0.01)
            return f"handled:{text}"

        with patch.object(config, "allowed_senders", ["*"]), \
             patch.object(config, "progress_notice", False), \
             patch.object(config, "typing_indicator", True), \
             patch("wechatbridge.main.maybe_notify_admin", new=AsyncMock()), \
             patch("wechatbridge.main._handle_slash", side_effect=_fake_slash):
            await process_message(_FakeClient(), _make_text_msg("/help"))
            self.assertEqual(typing_calls, [])

            await process_message(_FakeClient(), _make_text_msg("/usage"))
            self.assertIn(TYPING_START, typing_calls)
            self.assertEqual(typing_calls[-1], TYPING_STOP)

    async def test_dangerous_confirm_stops_typing_before_prompting_user(self):
        events = []

        class _FakeClient:
            state = MagicMock(baseurl="https://ilink.example", bot_token="tok")

            async def send_typing(self, to_user_id, baseurl, bot_token, *, status, context_token=""):
                events.append(("typing", status))
                return True

            async def send_message(self, to_user_id, text, context_token, baseurl, bot_token):
                events.append(("msg", text))
                return True

        with patch.object(config, "allowed_senders", ["*"]), \
             patch.object(config, "progress_notice", False), \
             patch.object(config, "typing_indicator", True), \
             patch("wechatbridge.main.maybe_notify_admin", new=AsyncMock()), \
             patch("wechatbridge.main.is_dangerous", return_value=True):
            await process_message(_FakeClient(), _make_text_msg("rm -rf /tmp/x"))

        msg_idx = next(i for i, e in enumerate(events) if e[0] == "msg")
        stop_idx = next(i for i, e in enumerate(events) if e == ("typing", TYPING_STOP))
        self.assertLess(stop_idx, msg_idx)

    async def test_typing_disabled_via_config_or_unauthorized_sender(self):
        typing_calls = []

        class _FakeClient:
            state = MagicMock(baseurl="https://ilink.example", bot_token="tok")

            async def send_typing(self, to_user_id, baseurl, bot_token, *, status, context_token=""):
                typing_calls.append(status)
                return True

            async def send_message(self, to_user_id, text, context_token, baseurl, bot_token):
                return True

        with patch.object(config, "allowed_senders", ["*"]), \
             patch.object(config, "progress_notice", False), \
             patch.object(config, "typing_indicator", False), \
             patch("wechatbridge.main.maybe_notify_admin", new=AsyncMock()), \
             patch("wechatbridge.main.is_dangerous", return_value=False), \
             patch("wechatbridge.main._run_llm_with_guard", new=AsyncMock(return_value=("ok", []))):
            await process_message(_FakeClient(), _make_text_msg("hello"))
        self.assertEqual(typing_calls, [])

        with patch.object(config, "allowed_senders", ["other_user"]), \
             patch.object(config, "progress_notice", False), \
             patch.object(config, "typing_indicator", True):
            await process_message(_FakeClient(), _make_text_msg("hello", user_id="stranger"))
        self.assertEqual(typing_calls, [])

    async def test_legacy_magicmock_client_without_async_send_typing_is_safe(self):
        client = MagicMock()
        client.state = MagicMock(baseurl="https://ilink.example", bot_token="tok")
        client.send_message = AsyncMock(return_value=True)

        with patch.object(config, "allowed_senders", ["*"]), \
             patch.object(config, "progress_notice", False), \
             patch.object(config, "typing_indicator", True), \
             patch("wechatbridge.main.maybe_notify_admin", new=AsyncMock()), \
             patch("wechatbridge.main.is_dangerous", return_value=False), \
             patch("wechatbridge.main._run_llm_with_guard", new=AsyncMock(return_value=("ok", []))):
            await process_message(client, _make_text_msg("hello"))

        client.send_message.assert_awaited_once()
        client.send_typing.assert_not_called()


if __name__ == "__main__":
    unittest.main()

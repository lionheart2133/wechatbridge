"""Regression tests for attachment snapshot pruning, turn freshness filtering, and CDN upload retries."""

import os
import shutil
import tempfile
import time
import unittest
from unittest import mock
from unittest.mock import AsyncMock

import httpx

from wechatbridge import agy as agy_mod
from wechatbridge.config import config
from wechatbridge.ilink import ILinkClient
from wechatbridge.runner_common import (
    _snapshot_regular_files,
    collect_session_fallback_artifacts,
    filter_turn_extracted_artifacts,
)


class _FakeProc:
    def __init__(self, stdout: str, stderr: str = "", rc: int = 0):
        self._stdout = stdout.encode("utf-8")
        self._stderr = stderr.encode("utf-8")
        self.returncode = rc
        self.pid = 424242

    async def communicate(self):
        return self._stdout, self._stderr


class TestGeminiSnapshotPruning(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="wb-snap-prune-")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_gemini_internal_dirs_pruned_scratch_and_top_level_kept(self):
        # Populate >250 files and >60 directories across non-scratch .gemini
        # subtrees plus other dot-dirs (.local, .npm, .config, .hermes).
        cli_root = os.path.join(self.td, ".gemini", "antigravity-cli")
        for sub in ("brain", "log", "conversations", "annotations"):
            for i in range(18):
                d = os.path.join(cli_root, sub, f"item_{i}")
                os.makedirs(d, exist_ok=True)
                for j in range(4):
                    with open(os.path.join(d, f"f_{j}.jsonl"), "w") as f:
                        f.write("x")
        for dot in (".local", ".npm", ".config", ".hermes"):
            d = os.path.join(self.td, dot, "nested")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "cache.bin"), "w") as f:
                f.write("x")
        # Intermediate container files that must not enter snapshot or consume budget
        with open(os.path.join(cli_root, "cli.log"), "w") as f:
            f.write("log")
        with open(os.path.join(cli_root, "antigravity-oauth-token"), "w") as f:
            f.write("tok")

        # Legitimate deliverables: top-level and .gemini/antigravity-cli/scratch
        top_pdf = os.path.join(self.td, "deliverable.pdf")
        with open(top_pdf, "wb") as f:
            f.write(b"%PDF-1.4")
        scratch_dir = os.path.join(cli_root, "scratch", "sub")
        os.makedirs(scratch_dir, exist_ok=True)
        scratch_png = os.path.join(scratch_dir, "chart.png")
        with open(scratch_png, "wb") as f:
            f.write(b"PNG")

        snap = _snapshot_regular_files([self.td])
        self.assertIn(os.path.realpath(top_pdf), snap)
        self.assertIn(os.path.realpath(scratch_png), snap)
        self.assertTrue(all("brain" not in p.split(os.sep) for p in snap))
        self.assertTrue(all("log" not in p.split(os.sep) for p in snap))
        self.assertTrue(all("conversations" not in p.split(os.sep) for p in snap))
        self.assertTrue(all(".local" not in p.split(os.sep) for p in snap))
        self.assertNotIn(os.path.realpath(os.path.join(cli_root, "cli.log")), snap)


class TestTurnArtifactFiltering(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="wb-art-filter-")
        self.session = os.path.join(self.td, "sess", "u-test")
        self.scratch = os.path.join(self.td, "scratch")
        self.extra_dir = os.path.join(self.td, "extra")
        os.makedirs(os.path.join(self.session, "images"), exist_ok=True)
        os.makedirs(os.path.join(self.session, "files"), exist_ok=True)
        os.makedirs(self.scratch, exist_ok=True)
        os.makedirs(self.extra_dir, exist_ok=True)

        self._patchers = [
            mock.patch.object(config, "session_base_dir", os.path.join(self.td, "sess")),
            mock.patch.object(config, "agy_scratch_dir", self.scratch),
            mock.patch.object(config, "agy_binary_path", "agy"),
            mock.patch.object(config, "add_dir_roots", [self.extra_dir]),
            mock.patch.dict(
                os.environ,
                {"HOME": self.td, "WECHATBRIDGE_HOST_HOME": self.td},
                clear=False,
            ),
        ]
        for p in self._patchers:
            p.start()

    def tearDown(self):
        for p in reversed(self._patchers):
            p.stop()
        shutil.rmtree(self.td, ignore_errors=True)

    def _mk(self, path: str, age_sec: float = 0.0) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"data")
        if age_sec:
            ts = time.time() - age_sec
            os.utime(path, (ts, ts))
        return path

    def test_inbound_and_historical_files_filtered_while_fresh_and_updated_kept(self):
        img_in = self._mk(os.path.join(self.session, "images", "in.jpg"), age_sec=0.05)
        file_in = self._mk(os.path.join(self.session, "files", "in.gif"), age_sec=0.05)
        old_doc = self._mk(os.path.join(self.session, "old_report.pdf"), age_sec=300.0)
        old_extra = self._mk(os.path.join(self.extra_dir, "old_extra.zip"), age_sec=300.0)
        updated_doc = self._mk(os.path.join(self.session, "updated.docx"), age_sec=300.0)

        t0 = time.time()
        snap_before = _snapshot_regular_files([self.session])

        # Simulate turn actions: overwrite updated_doc, create new_out.mp4 and new_img.png
        with open(updated_doc, "wb") as f:
            f.write(b"new-content")
        os.utime(updated_doc, (t0 + 0.5, t0 + 0.5))
        new_out = self._mk(os.path.join(self.session, "new_out.zip"))
        os.utime(new_out, (t0 + 0.5, t0 + 0.5))
        new_img = self._mk(os.path.join(self.session, "images", "generated.png"))
        os.utime(new_img, (t0 + 0.5, t0 + 0.5))

        raw_artifacts = [
            ("in.jpg", os.path.realpath(img_in)),
            ("in.gif", os.path.realpath(file_in)),
            ("old_report.pdf", os.path.realpath(old_doc)),
            ("old_extra.zip", os.path.realpath(old_extra)),
            ("updated.docx", os.path.realpath(updated_doc)),
            ("new_out.zip", os.path.realpath(new_out)),
            ("generated.png", os.path.realpath(new_img)),
        ]

        filtered = filter_turn_extracted_artifacts(
            raw_artifacts,
            session_dir=self.session,
            snapshot_before=snap_before,
            t0=t0,
            prompt=f"请看 @{img_in}",
            extra_roots=[self.extra_dir],
        )
        kept_paths = {p for _, p in filtered}
        self.assertEqual(
            kept_paths,
            {
                os.path.realpath(updated_doc),
                os.path.realpath(new_out),
                os.path.realpath(new_img),
            },
        )

    def test_inbound_skipped_even_when_snapshot_before_aborted(self):
        file_in = self._mk(os.path.join(self.session, "files", "just_saved.gif"), age_sec=0.01)
        prompt_ref = self._mk(os.path.join(self.session, "referenced.pdf"), age_sec=0.01)
        t0 = time.time()

        filtered = filter_turn_extracted_artifacts(
            [
                ("just_saved.gif", os.path.realpath(file_in)),
                ("referenced.pdf", os.path.realpath(prompt_ref)),
            ],
            session_dir=self.session,
            snapshot_before={},
            t0=t0,
            prompt=f"analyze @{prompt_ref}",
        )
        self.assertEqual(filtered, [])

        # Fallback collection must also skip inbound media saved <= t0
        fb = collect_session_fallback_artifacts(self.session, {}, t0)
        self.assertNotIn(os.path.realpath(file_in), {p for _, p in fb})

    async def test_run_agy_does_not_echo_inbound_or_stale_links(self):
        img_in = self._mk(os.path.join(self.session, "images", "user_pic.jpg"), age_sec=0.2)
        old_html = self._mk(os.path.join(self.session, "stale.html"), age_sec=600.0)

        async def spawn(*_a, **_k):
            stdout = (
                f"看了你发的 [user_pic.jpg](file://{img_in})，"
                f"另外之前的 [stale.html](file://{old_html}) 也还保留着。"
            )
            return _FakeProc(stdout, "", rc=0)

        with mock.patch("asyncio.create_subprocess_exec", side_effect=spawn), \
             mock.patch.object(agy_mod, "terminate_process", new=AsyncMock()):
            display, arts = await agy_mod.run_agy(
                f"分析图片 @{img_in}", "u-test"
            )

        self.assertIn("[user_pic.jpg]", display)
        self.assertNotIn("file://", display)
        self.assertEqual(arts, [])


class TestILinkCDNUploadRetry(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.td = tempfile.mkdtemp(prefix="wb-ilink-retry-")
        self.sample = os.path.join(self.td, "bundle.zip")
        with open(self.sample, "wb") as f:
            f.write(b"PK\x03\x04payload")
        self.client = ILinkClient()
        self.client.state.baseurl = "https://ilink.example"
        self.client.state.bot_token = "tok"

    async def asyncTearDown(self):
        await self.client.close()
        shutil.rmtree(self.td, ignore_errors=True)

    async def test_retry_succeeds_after_read_error_with_fresh_filekey(self):
        filekeys = []
        upload_calls = 0

        async def fake_get_upload_url(**kwargs):
            filekeys.append(kwargs["filekey"])
            return "up_param", f"https://cdn.example/upload?k={kwargs['filekey']}"

        async def fake_upload_ciphertext(**_kwargs):
            nonlocal upload_calls
            upload_calls += 1
            if upload_calls == 1:
                raise httpx.ReadError("peer reset")
            return "enc-param-ok"

        self.client.get_upload_url = AsyncMock(side_effect=fake_get_upload_url)
        self.client.upload_ciphertext = AsyncMock(side_effect=fake_upload_ciphertext)
        self.client.send_media_message = AsyncMock(return_value=True)

        with mock.patch("wechatbridge.ilink.asyncio.sleep", new=AsyncMock()) as mock_sleep, \
             mock.patch.object(config, "cdn_upload_retries", 3):
            ok = await self.client.send_media(
                to_user_id="wx-user",
                baseurl="https://ilink.example",
                bot_token="tok",
                context_token="ctx",
                path=self.sample,
            )

        self.assertTrue(ok)
        self.assertEqual(upload_calls, 2)
        self.assertEqual(len(filekeys), 2)
        self.assertNotEqual(filekeys[0], filekeys[1])
        mock_sleep.assert_awaited_once()

    async def test_retry_succeeds_after_http_500(self):
        req = httpx.Request("POST", "https://cdn.example/upload")
        resp_500 = httpx.Response(500, request=req)
        err_500 = httpx.HTTPStatusError("500", request=req, response=resp_500)

        self.client.get_upload_url = AsyncMock(
            return_value=("up_param", "https://cdn.example/upload")
        )
        self.client.upload_ciphertext = AsyncMock(
            side_effect=[err_500, "enc-param-500-ok"]
        )
        self.client.send_media_message = AsyncMock(return_value=True)

        with mock.patch("wechatbridge.ilink.asyncio.sleep", new=AsyncMock()) as mock_sleep, \
             mock.patch.object(config, "cdn_upload_retries", 3):
            ok = await self.client.send_media(
                to_user_id="wx-user",
                baseurl="https://ilink.example",
                bot_token="tok",
                context_token="ctx",
                path=self.sample,
            )

        self.assertTrue(ok)
        self.assertEqual(self.client.upload_ciphertext.await_count, 2)
        mock_sleep.assert_awaited_once()

    async def test_fails_fast_on_http_403_without_retry(self):
        req = httpx.Request("POST", "https://cdn.example/upload")
        resp_403 = httpx.Response(403, request=req)
        err_403 = httpx.HTTPStatusError("403", request=req, response=resp_403)

        self.client.get_upload_url = AsyncMock(
            return_value=("up_param", "https://cdn.example/upload")
        )
        self.client.upload_ciphertext = AsyncMock(side_effect=err_403)

        with mock.patch("wechatbridge.ilink.asyncio.sleep", new=AsyncMock()) as mock_sleep, \
             mock.patch.object(config, "cdn_upload_retries", 3):
            with self.assertRaises(httpx.HTTPStatusError):
                await self.client.send_media(
                    to_user_id="wx-user",
                    baseurl="https://ilink.example",
                    bot_token="tok",
                    context_token="ctx",
                    path=self.sample,
                )

        self.assertEqual(self.client.upload_ciphertext.await_count, 1)
        mock_sleep.assert_not_awaited()

    async def test_raises_after_exhausting_retries(self):
        self.client.get_upload_url = AsyncMock(
            return_value=("up_param", "https://cdn.example/upload")
        )
        self.client.upload_ciphertext = AsyncMock(
            side_effect=httpx.ReadError("persistent reset")
        )

        with mock.patch("wechatbridge.ilink.asyncio.sleep", new=AsyncMock()) as mock_sleep, \
             mock.patch.object(config, "cdn_upload_retries", 3):
            with self.assertRaises(httpx.ReadError):
                await self.client.send_media(
                    to_user_id="wx-user",
                    baseurl="https://ilink.example",
                    bot_token="tok",
                    context_token="ctx",
                    path=self.sample,
                )

        self.assertEqual(self.client.upload_ciphertext.await_count, 3)
        self.assertEqual(mock_sleep.await_count, 2)


if __name__ == "__main__":
    unittest.main()

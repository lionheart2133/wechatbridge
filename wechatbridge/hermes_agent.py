"""
Hermes Agent CLI runner with per-user workspace isolation and session tracking.

Drives the local ``hermes`` CLI in headless oneshot mode::

    hermes chat -q <prompt> --oneshot -Q --in <session_dir> -c <title> [--create-if-missing] [-m <model>] [--reasoning <level>]

Because ``--create-if-missing`` creates a new session rather than resuming an
existing one, the runner persists per-user session state in
``<session_dir>/.hermes_session.json`` (``{"title", "generation", "started"}``):
- First turn passes ``--create-if-missing`` and marks ``started=true`` on success.
- Subsequent turns omit ``--create-if-missing`` to continue the same titled session.
- If a continuation turn fails with ``No session found matching``, the runner
  falls back and retries once with ``--create-if-missing``.
- ``/new`` and ``/clear`` increment ``generation`` and reset ``started=false``.

Environment note: ``hermes chat`` is a client of the local ``hermes-gateway``
and reads host configuration under ``~/.hermes``. The subprocess starts from
``runner_common.sanitize_env(session_dir)`` (stripping secret-like env vars)
and restores ``HOME`` (plus ``USERPROFILE`` on Windows) to ``_host_home()``,
while keeping ``cwd`` pinned to the per-user ``session_dir``.
"""

import asyncio
import json
import logging
import os
import re
import stat
import sys
import tempfile
import time
from urllib.parse import unquote

from .config import config
from .runner_common import (
    ARTIFACT_FALLBACK_EXTENSIONS,
    EMPTY_REPLY,
    KNOWN_BACKENDS,
    _BARE_FILE_URI_RE,
    _host_home,
    _is_cli_binary_missing,
    _parse_bare_file_uri,
    _redact_live_key,
    _sanitize_prompt_at_paths,
    _snapshot_regular_files,
    _strip_file_links,
    clean_output,
    clear_initialized,
    collect_session_fallback_artifacts,
    ensure_session_dir,
    format_cli_error,
    format_error,
    format_model_label,
    format_timeout_error,
    get_session_dir,
    handle_simple_reasoning,
    is_bridge_formatted_reply,
    is_dangerous,
    is_sensitive_artifact_path,
    load_prefs,
    mark_initialized,
    merge_artifact_groups,
    path_is_under,
    sanitize_env,
    sanitize_user_id,
    terminate_process,
    update_active_prefs,
)

logger = logging.getLogger("hermes_runner")

# argv single-argument safety cap (100KB)
_MAX_ARG_BYTES = 100 * 1024

_SESSION_STATE_FILE = ".hermes_session.json"

_HERMES_REASONING_LEVELS = (
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
)

_VALID_REASONING_LEVELS = frozenset(_HERMES_REASONING_LEVELS)

_OFF_ARGS = frozenset({
    "off", "0", "false", "no", "normal", "default", "reset", "clear",
})

_MODEL_RESET_ARGS = frozenset({"default", "reset", "clear"})

_UNSUPPORTED_SLASH_CMDS = frozenset({
    "/add-dir", "/persona", "/planning", "/models", "/agents", "/mcp",
})

_FORBIDDEN_SLASH_CMDS = frozenset({"/exit", "/quit", "/logout"})

# Markdown [name](file:///abs | /abs | ./rel | ../rel) link matcher (same shape as agy/dsh)
_FILE_LINK_RE = re.compile(
    r"\[((?:[^\[\]]|\[[^\[\]]*\])+)\]\("
    r"(file:///(?:[^()\s]|\([^()\s]*\))+|/(?:[^()\s]|\([^()\s]*\))*|\.\.?/(?:[^()\s]|\([^()\s]*\))+)\)"
)

_GATEWAY_UNAVAILABLE_MARKERS = (
    "gateway connection/read failed",
    "noninteractive chat requires",
)

_MISSING_SESSION_MARKER = "no session found matching"


# ---------------------------------------------------------------------------
# Per-user session state (.hermes_session.json)
# ---------------------------------------------------------------------------

def _user_slug(user_id: str) -> str:
    """Build a deterministic, CLI-safe lowercase slug for a WeChat user ID."""
    safe = sanitize_user_id(user_id).lower()
    slug = re.sub(r"[^a-z0-9-]+", "-", safe).strip("-")
    return slug or "user"


def _make_session_title(user_id: str, generation: int = 0) -> str:
    """Format Hermes session title: ``wx-<slug>`` or ``wx-<slug>-<gen>``."""
    slug = _user_slug(user_id)
    if generation > 0:
        return f"wx-{slug}-{generation}"
    return f"wx-{slug}"


def _session_state_path(session_dir: str) -> str:
    return os.path.join(session_dir, _SESSION_STATE_FILE)


def _load_session_state(user_id: str, session_dir: str) -> dict:
    """Load ``.hermes_session.json`` or return fresh default state."""
    path = _session_state_path(session_dir)
    default = {
        "title": _make_session_title(user_id, 0),
        "generation": 0,
        "started": False,
    }
    try:
        if not os.path.isfile(path):
            return default
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default
        raw_gen = data.get("generation", 0)
        generation = raw_gen if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) and raw_gen >= 0 else 0
        raw_title = data.get("title")
        title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else _make_session_title(user_id, generation)
        started = bool(data.get("started", False))
        return {
            "title": title,
            "generation": generation,
            "started": started,
        }
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
        logger.warning("Failed to load hermes session state for %s: %s", user_id, e)
        return default


def _save_session_state(session_dir: str, state: dict) -> None:
    """Atomically persist ``.hermes_session.json`` with 0600 permissions."""
    path = _session_state_path(session_dir)
    payload = {
        "title": str(state["title"]),
        "generation": int(state["generation"]),
        "started": bool(state["started"]),
    }
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=".hermes_session_", suffix=".tmp", dir=session_dir)
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
        tmp_path = None
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    except OSError as e:
        logger.warning("Failed to save hermes session state in %s: %s", session_dir, e)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def reset_session(user_id: str) -> str:
    """Advance generation by 1, mark ``started=false``, and return new title."""
    session_dir = ensure_session_dir(user_id)
    state = _load_session_state(user_id, session_dir)
    new_gen = state["generation"] + 1
    new_title = _make_session_title(user_id, new_gen)
    _save_session_state(
        session_dir,
        {
            "title": new_title,
            "generation": new_gen,
            "started": False,
        },
    )
    clear_initialized(session_dir, backend="hermes")
    logger.info("Reset hermes session for user %s -> title=%s gen=%d", user_id, new_title, new_gen)
    return new_title


# ---------------------------------------------------------------------------
# Command, environment, output, and artifact helpers
# ---------------------------------------------------------------------------

def _build_hermes_env(session_dir: str) -> dict:
    """Build sanitized child env with host HOME restored for ~/.hermes access."""
    env = sanitize_env(session_dir)
    host_home = _host_home()
    env["HOME"] = host_home
    if sys.platform == "win32":
        env["USERPROFILE"] = host_home
    env["PAGER"] = "cat"
    env["CI"] = "true"
    env["NONINTERACTIVE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # A gateway-spawned agent must not think this child is nested inside its own turn.
    for key in ("HERMES_SESSION_ID", "HERMES_PARENT_SESSION_ID"):
        env.pop(key, None)
    return env


def _build_hermes_command(
    prompt: str,
    session_dir: str,
    title: str,
    *,
    create_if_missing: bool,
    model: str = "",
    effort: str = "",
    user_id: str = "",
) -> list[str]:
    """Construct argv for ``hermes chat -q ... --oneshot -Q``."""
    cmd = [
        config.hermes_binary_path,
        "chat",
        "-q", prompt,
        "--oneshot",
        "-Q",
        "--in", session_dir,
        "-c", title,
    ]
    if create_if_missing:
        cmd.append("--create-if-missing")
    clean_model = (model or "").strip()
    if clean_model:
        cmd += ["-m", clean_model]
    clean_effort = (effort or "").strip().lower()
    if clean_effort:
        if clean_effort in _VALID_REASONING_LEVELS:
            cmd += ["--reasoning", clean_effort]
        else:
            logger.warning(
                "Ignoring unrecognized hermes reasoning level %r for user %s",
                effort, user_id,
            )
    return cmd


def _is_gateway_unavailable(stderr_text: str, stdout_text: str = "") -> bool:
    combined = f"{stderr_text}\n{stdout_text}".lower()
    return any(marker in combined for marker in _GATEWAY_UNAVAILABLE_MARKERS)


def _is_missing_session_error(stderr_text: str) -> bool:
    return _MISSING_SESSION_MARKER in (stderr_text or "").lower()


def _format_gateway_error() -> str:
    return format_error(
        "Hermes 未就绪",
        "本机 hermes-gateway 未运行或无法连接，请先启动 gateway 服务后再试，或发送 `/backend` 切换其它引擎。",
    )


def _format_binary_missing_error() -> str:
    return format_error(
        "Hermes 不可用",
        "未找到 Hermes CLI 可执行文件，请检查 `HERMES_BIN_PATH` 配置或确认 `hermes` 已加入 PATH，也可发送 `/backend` 切换其它引擎。",
    )


def _pgid_of(process) -> int | None:
    if process and getattr(process, "pid", None) and hasattr(os, "killpg"):
        return process.pid
    return None


async def _spawn_hermes(cmd: list[str], env: dict, session_dir: str):
    """Spawn hermes in its own process group so timeouts kill the whole tree."""
    kwargs = {}
    if hasattr(os, "setsid"):
        kwargs["start_new_session"] = True
    return await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=session_dir,
        env=env,
        **kwargs,
    )


def extract_artifacts(text: str, session_dir: str) -> list[tuple[str, str]]:
    """Extract (name, realpath) tuples referenced inside *text* within *session_dir*."""
    if not text or not session_dir:
        return []
    try:
        sess_real = os.path.realpath(session_dir)
    except OSError:
        return []

    seen: set[str] = set()
    result: list[tuple[str, str]] = []

    def _add(name: str, path: str) -> None:
        if path.startswith("file://"):
            path = path[len("file://"):]
        if not path.startswith("/"):
            if path.startswith("./") or path.startswith("../"):
                path = os.path.normpath(os.path.join(session_dir, path))
            else:
                return
        name = unquote(name.split("#")[0])
        path = unquote(path.split("#")[0])
        abs_path = os.path.normpath(path)
        while abs_path.startswith("//"):
            abs_path = abs_path[1:]
        try:
            real_path = os.path.realpath(abs_path)
        except OSError:
            return
        if not path_is_under(real_path, sess_real) or real_path == sess_real:
            return
        try:
            st = os.stat(real_path)
        except OSError:
            return
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            return
        if is_sensitive_artifact_path(real_path, sess_real):
            return
        if real_path not in seen:
            seen.add(real_path)
            result.append((name, real_path))

    for m in _FILE_LINK_RE.finditer(text):
        _add(m.group(1), m.group(2))
    for m in _BARE_FILE_URI_RE.finditer(text):
        if m.start() > 0 and text[m.start() - 1] == "(":
            continue
        clean_uri, _ = _parse_bare_file_uri(m.group(0))
        path_part = clean_uri[len("file://"):]
        if path_part.startswith("/"):
            _add(os.path.basename(path_part), clean_uri)

    return result


def _clean_display(stdout_text: str) -> str:
    display = clean_output(stdout_text) or EMPTY_REPLY
    display = _strip_file_links(display)
    return _redact_live_key(display)


# ---------------------------------------------------------------------------
# Hermes CLI execution
# ---------------------------------------------------------------------------

async def _exec_once(
    cmd: list[str],
    env: dict,
    session_dir: str,
    timeout: float,
) -> tuple[int, str, str]:
    """Run one hermes subprocess invocation with timeout and group kill."""
    process = None
    try:
        process = await _spawn_hermes(cmd, env, session_dir)
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout,
        )
        stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        return process.returncode or 0, stdout_text, stderr_text
    except asyncio.TimeoutError:
        await terminate_process(process, graceful=True, pgid=_pgid_of(process))
        raise
    except asyncio.CancelledError:
        await terminate_process(process, graceful=False, pgid=_pgid_of(process))
        raise
    except Exception:
        await terminate_process(process, graceful=False, pgid=_pgid_of(process))
        raise


async def run_hermes(
    prompt: str,
    user_id: str,
    timeout: int | None = None,
) -> tuple[str, list]:
    """Execute Hermes Agent CLI for a single WeChat user message.

    Returns:
        tuple[str, list]: (cleaned_display_text, list_of_(name, abs_path)_artifacts)
    """
    if timeout is None:
        timeout = int(getattr(config, "hermes_timeout", 600) or 600)

    if len(prompt.encode("utf-8", errors="replace")) > _MAX_ARG_BYTES:
        logger.warning("Prompt too large for argv from user %s", user_id)
        return format_error(
            "消息过长",
            f"这条消息太长了（超过 {_MAX_ARG_BYTES // 1024}KB），请精简或分段发送。",
        ), []

    t0 = time.time()
    t_mono = time.monotonic()
    session_dir = ensure_session_dir(user_id)

    logger.info("[AUDIT] user=%s prompt=%.200s", user_id, prompt)
    if is_dangerous(prompt):
        logger.warning("[AUDIT] dangerous keyword in prompt from user=%s", user_id)

    safe_prompt = _sanitize_prompt_at_paths(prompt, session_dir)
    if len(safe_prompt.encode("utf-8", errors="replace")) > _MAX_ARG_BYTES:
        logger.warning("Sanitized prompt too large for argv from user %s", user_id)
        return format_error(
            "消息过长",
            f"这条消息太长了（超过 {_MAX_ARG_BYTES // 1024}KB），请精简或分段发送。",
        ), []

    prefs = load_prefs(user_id)
    model = (prefs.get("model") or "").strip()
    effort = (prefs.get("effort") or "").strip()

    state = _load_session_state(user_id, session_dir)
    title = state["title"]
    create_flag = not state["started"]

    cmd = _build_hermes_command(
        safe_prompt,
        session_dir,
        title,
        create_if_missing=create_flag,
        model=model,
        effort=effort,
        user_id=user_id,
    )

    logger.info(
        "Running hermes for user %s (title=%s, create=%s, model=%s, effort=%s)",
        user_id, title, create_flag, model or "<default>", effort or "<default>",
    )

    snapshot_before = _snapshot_regular_files([session_dir])
    env = _build_hermes_env(session_dir)

    try:
        rc, stdout_text, stderr_text = await _exec_once(
            cmd, env, session_dir, float(timeout),
        )

        # Fallback retry once if a continued session disappeared on the gateway side.
        if rc != 0 and (not create_flag) and _is_missing_session_error(stderr_text):
            logger.warning(
                "hermes session %r missing for user %s; retrying once with --create-if-missing",
                title, user_id,
            )
            retry_cmd = _build_hermes_command(
                safe_prompt,
                session_dir,
                title,
                create_if_missing=True,
                model=model,
                effort=effort,
                user_id=user_id,
            )
            remaining = max(1.0, float(timeout) - (time.monotonic() - t_mono))
            rc, stdout_text, stderr_text = await _exec_once(
                retry_cmd, env, session_dir, remaining,
            )
            if rc != 0:
                state["started"] = False
                _save_session_state(session_dir, state)

        if rc != 0:
            logger.warning(
                "hermes exited with code %s for user %s: %.300s",
                rc, user_id, stderr_text,
            )
            if _is_gateway_unavailable(stderr_text, stdout_text):
                return _format_gateway_error(), []
            raw = stderr_text or stdout_text or "process exited abnormally"
            return format_cli_error(raw, backend="hermes"), []

        display = _clean_display(stdout_text)

        if display != EMPTY_REPLY and not is_bridge_formatted_reply(display):
            if not state["started"]:
                state["started"] = True
                _save_session_state(session_dir, state)
            mark_initialized(session_dir, backend="hermes")

        link_artifacts = extract_artifacts(stdout_text, session_dir)
        fallback_artifacts = collect_session_fallback_artifacts(
            session_dir,
            snapshot_before,
            t0,
            ext_whitelist=ARTIFACT_FALLBACK_EXTENSIONS,
        )
        artifacts = merge_artifact_groups(link_artifacts, fallback_artifacts)

        elapsed = time.time() - t0
        logger.info(
            "hermes done: user=%s title=%s elapsed=%.1fs artifacts=%d output=%d chars",
            user_id, title, elapsed, len(artifacts), len(display),
        )
        return display, artifacts

    except asyncio.TimeoutError:
        logger.warning(
            "hermes execution timed out after %ss for user %s",
            timeout, user_id,
        )
        return format_timeout_error(timeout, backend="hermes"), []

    except asyncio.CancelledError:
        raise

    except FileNotFoundError as e:
        if _is_cli_binary_missing(e, config.hermes_binary_path) or (
            getattr(e, "filename", None) == config.hermes_binary_path
        ):
            logger.error("CLI binary not found for hermes (%s): %s", config.hermes_binary_path, e)
            return _format_binary_missing_error(), []
        logger.exception("Unexpected FileNotFoundError running hermes: %s", e)
        return format_error(
            "执行出错",
            "这次没处理好，请稍后再试。若一直失败，请联系管理员。",
        ), []

    except Exception as e:
        logger.exception("Unexpected error running hermes: %s", e)
        return format_error(
            "执行出错",
            "这次没处理好，请稍后再试。若一直失败，请联系管理员。",
        ), []


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------

def _cmd_help() -> str:
    backend_choices = "|".join(KNOWN_BACKENDS)
    lines = [
        "📋 **wechatbridge 支持指令 (hermes)** 📋",
        "",
        "**引擎与模型**",
        f"- `/backend <{backend_choices}>` — 切换助手引擎",
        "- `/model` — 查看当前模型；`/model <名称>` 指定模型；`/model default` 恢复默认",
        "- `/reasoning [档位|default]` — 查看/调整模型思考强度",
        "",
        "**对话控制**",
        "- `/new` 或 `/clear` — 重置对话（开启全新会话）",
        "- `/fast` — 开启/关闭**快速模式**（`--reasoning low`，可带 on/off）",
        "",
        "**其他**",
        "- `/help` — 显示本帮助",
        "- `/version` — 查看版本与更新状态",
    ]
    try:
        from .price import price_feature_ready
        if price_feature_ready():
            lines.append("- `/price <链接/口令/词>` — 京东/淘宝查券比价")
    except ImportError:
        pass
    lines += [
        "",
        "**Hermes 后端不支持**",
        "- `/add-dir`、`/persona`、`/planning`、`/models`、`/agents`、`/mcp`",
        "",
        "提示：其他 `/` 指令会直接交给 Hermes 处理；使用本后端需确保本机 `hermes-gateway` 正在运行。",
    ]
    return "\n".join(lines)


def _cmd_model(args: str, user_id: str) -> str:
    name = (args or "").strip()
    if not name:
        prefs = load_prefs(user_id)
        return (
            "📋 **当前模型** 📋\n\n"
            f"`{format_model_label(prefs.get('model', ''))}`\n\n"
            "用法：`/model <名称>` 指定模型，`/model default` 恢复默认。"
        )
    if name.lower() in _MODEL_RESET_ARGS:
        update_active_prefs(user_id, model="")
        return "✅ **模型已恢复默认** ✅"
    if name.startswith("-") or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        return format_error("模型名称无效", "模型名称不能包含空格、控制字符或以 `-` 开头。")
    update_active_prefs(user_id, model=name)
    return f"✅ **模型已切换** ✅\n\n`{name}`"


def _cmd_fast(user_id: str, args: str = "") -> str:
    sub = (args or "").strip().lower()
    prefs = load_prefs(user_id)
    if sub in _OFF_ARGS or (not sub and prefs.get("effort") == "low"):
        update_active_prefs(user_id, effort="")
        return "✅ **已关闭快速模式** ✅"
    update_active_prefs(user_id, effort="low")
    return "✅ **已开启快速模式** ✅"


async def handle_hermes_slash_command(text: str, user_id: str) -> str | None:
    """Handle /-slash commands for the hermes backend.

    Returns:
        str: user reply when handled here
        None: passthrough to ``run_hermes`` as a normal prompt
    """
    stripped = (text or "").strip()
    if not stripped.startswith("/"):
        return None

    parts = stripped.split(maxsplit=1)
    cmd = parts[0].lower()
    args = parts[1] if len(parts) > 1 else ""

    if cmd in _FORBIDDEN_SLASH_CMDS:
        return "⛔ **该指令在微信端禁用** ⛔"

    if cmd in _UNSUPPORTED_SLASH_CMDS:
        return (
            f"ℹ️ **Hermes 后端不支持 `{cmd}`** ℹ️\n\n"
            "可发送 `/help` 查看可用指令，或用 `/backend` 切换其它引擎。"
        )

    if cmd == "/help":
        return _cmd_help()

    if cmd == "/model":
        return _cmd_model(args, user_id)

    if cmd == "/reasoning":
        return handle_simple_reasoning(
            args,
            user_id,
            backend="hermes",
            allowed_levels=_HERMES_REASONING_LEVELS,
        )

    if cmd == "/fast":
        return _cmd_fast(user_id, args)

    if cmd in ("/new", "/clear"):
        reset_session(user_id)
        return "✅ **对话已重置** ✅\n\n已开始全新会话，下次提问将不带历史上下文。"

    return None

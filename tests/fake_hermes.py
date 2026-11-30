#!/usr/bin/env python3
"""Fake ``hermes`` CLI for unit/integration tests of wechatbridge.hermes_agent.

Simulates the ``hermes chat -q <prompt> --oneshot -Q --in <dir> -c <title>``
headless contract:
- stdout emits ONLY the final assistant reply.
- diagnostics/errors go to stderr with a non-zero exit code.
- tracks created sessions via a dotfile ``.fake_hermes_sessions.json`` inside
  the ``--in`` directory:
  * when ``--create-if-missing`` is passed, creates/resets the titled session.
  * when ``--create-if-missing`` is omitted and the title does not exist,
    writes ``No session found matching '<title>'.`` to stderr and exits 1.
- logs each invocation as one JSONL line to ``FAKE_HERMES_LOG`` (when set)
  containing ``argv``, ``cwd``, ``HOME``, ``env_keys``, and parsed flags.
- supports ``FAKE_HERMES_MODE``:
  * ``ok`` (default)          — print reply, exit 0
  * ``gateway_down``          — stderr ``Gateway connection/read failed``, exit 1
  * ``gateway_noninteractive``— stderr ``Noninteractive chat requires ...``, exit 1
  * ``fail``                  — stderr with fake traceback/path, exit 1
  * ``slow`` / ``timeout``    — sleep ``FAKE_HERMES_SLEEP`` (default 30) seconds
  * ``produce_file``          — write deliverable in cwd + print reply, exit 0
  * ``empty``                 — empty stdout, exit 0
"""

import json
import os
import sys
import time


_SESSIONS_MARKER = ".fake_hermes_sessions.json"


def _parse_args(argv: list[str]) -> tuple[dict, str | None]:
    if not argv or argv[0] != "chat":
        return {}, "fake_hermes: expected 'chat' subcommand"
    parsed = {
        "prompt": "",
        "oneshot": False,
        "quiet": False,
        "in_dir": "",
        "title": "",
        "create_if_missing": False,
        "model": "",
        "reasoning": "",
    }
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg == "-q":
            if i + 1 >= len(argv):
                return {}, "fake_hermes: -q requires an argument"
            parsed["prompt"] = argv[i + 1]
            i += 2
        elif arg == "--oneshot":
            parsed["oneshot"] = True
            i += 1
        elif arg == "-Q":
            parsed["quiet"] = True
            i += 1
        elif arg == "--in":
            if i + 1 >= len(argv):
                return {}, "fake_hermes: --in requires an argument"
            parsed["in_dir"] = argv[i + 1]
            i += 2
        elif arg == "-c":
            if i + 1 >= len(argv):
                return {}, "fake_hermes: -c requires an argument"
            parsed["title"] = argv[i + 1]
            i += 2
        elif arg == "--create-if-missing":
            parsed["create_if_missing"] = True
            i += 1
        elif arg == "-m":
            if i + 1 >= len(argv):
                return {}, "fake_hermes: -m requires an argument"
            parsed["model"] = argv[i + 1]
            i += 2
        elif arg == "--reasoning":
            if i + 1 >= len(argv):
                return {}, "fake_hermes: --reasoning requires an argument"
            parsed["reasoning"] = argv[i + 1]
            i += 2
        else:
            return {}, f"fake_hermes: unrecognized argument: {arg}"
    return parsed, None


def _log_invocation(argv: list[str], parsed: dict) -> None:
    log_path = os.environ.get("FAKE_HERMES_LOG", "")
    if not log_path:
        return
    record = {
        "argv": argv,
        "cwd": os.getcwd(),
        "HOME": os.environ.get("HOME", ""),
        "parsed": parsed,
        "has_secret_env": "FAKE_SECRET_TOKEN" in os.environ or "OPENAI_API_KEY" in os.environ,
    }
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _load_sessions(in_dir: str) -> dict:
    marker = os.path.join(in_dir, _SESSIONS_MARKER)
    try:
        if os.path.isfile(marker):
            with open(marker, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_sessions(in_dir: str, sessions: dict) -> None:
    marker = os.path.join(in_dir, _SESSIONS_MARKER)
    try:
        with open(marker, "w", encoding="utf-8") as f:
            json.dump(sessions, f, ensure_ascii=False)
    except OSError:
        pass


def main() -> int:
    argv = sys.argv[1:]
    parsed, err = _parse_args(argv)
    _log_invocation(argv, parsed)
    if err:
        sys.stderr.write(err + "\n")
        sys.stderr.flush()
        return 2

    mode = os.environ.get("FAKE_HERMES_MODE", "ok").strip().lower()

    if mode in ("slow", "timeout"):
        delay = float(os.environ.get("FAKE_HERMES_SLEEP", "30"))
        time.sleep(delay)
        return 0

    if mode == "gateway_down":
        sys.stderr.write("Error: Gateway connection/read failed: [Errno 111] Connection refused\n")
        sys.stderr.flush()
        return 1

    if mode == "gateway_noninteractive":
        sys.stderr.write("Error: Noninteractive chat requires hermes-gateway to be running.\n")
        sys.stderr.flush()
        return 1

    if mode == "fail":
        sys.stderr.write(
            "Traceback (most recent call last):\n"
            "  File \"/home/operator/.hermes/cli.py\", line 42, in main\n"
            "RuntimeError: unexpected failure in /home/operator/secret\n"
        )
        sys.stderr.flush()
        return 1

    in_dir = parsed["in_dir"] or os.getcwd()
    title = parsed["title"]
    sessions = _load_sessions(in_dir)

    if parsed["create_if_missing"]:
        sessions[title] = 1
        _save_sessions(in_dir, sessions)
        turn = 1
    else:
        if title not in sessions:
            sys.stderr.write(f"No session found matching '{title}'.\n")
            sys.stderr.flush()
            return 1
        sessions[title] = int(sessions.get(title, 0)) + 1
        _save_sessions(in_dir, sessions)
        turn = sessions[title]

    if mode == "empty":
        return 0

    if mode == "produce_file":
        fname = os.environ.get("FAKE_HERMES_ARTIFACT_NAME", "report.pdf")
        out_path = os.path.join(os.getcwd(), fname)
        with open(out_path, "wb") as f:
            f.write(b"%PDF-1.4\nfake hermes artifact\n")
        sys.stdout.write(f"已生成文件 {fname} (turn {turn})\n")
        sys.stdout.flush()
        return 0

    sys.stdout.write(f"reply[{title}#{turn}]: {parsed['prompt']}\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())

# 2026-11-30: 新增 `hermes` 后端实现笔记

## 变更范围

- **注册与配置**：
  - `wechatbridge/runner_common.py`：`KNOWN_BACKENDS` 末尾追加 `"hermes"`；`_SENSITIVE_ARTIFACT_FILE_NAMES` 增加 `".hermes_session.json"`。
  - `wechatbridge/config.py`：`backend` 合法值加入 `"hermes"`；新增 `hermes_binary_path`（`HERMES_BIN_PATH`，默认 `"hermes"`）与 `hermes_timeout`（`HERMES_TIMEOUT`，默认 `600`）。
  - `wechatbridge/main.py`：`_run_llm`、`_handle_slash` 与 `_cmd_backend`（依赖预检 + 切换重置）补齐 `hermes` 分支；未改动现有 5 个后端行为。
- **新模块 `wechatbridge/hermes_agent.py`**：
  - 实现 `run_hermes(prompt, user_id, timeout=None)`、`handle_hermes_slash_command(text, user_id)`、`reset_session(user_id)`。
  - 调用 `hermes chat -q <prompt> --oneshot -Q --in <session_dir> -c <title>`，首轮附带 `--create-if-missing`，续聊轮省略该参数；若续聊收到 `No session found matching`，自动带 `--create-if-missing` 兜底重试一次。
  - 会话状态原子落盘到 `<session_dir>/.hermes_session.json`（`title`、`generation`、`started`）；`/new`、`/clear` 及引擎切换时递增 `generation` 并重置 `started=false`。
  - 子进程环境以 `sanitize_env(session_dir)` 起底并剥离敏感环境变量，再将 `HOME`（Windows 含 `USERPROFILE`）恢复为 `_host_home()` 以读取 `~/.hermes`，`cwd` 保持为用户 `session_dir`。
  - 支持 `HERMES_BIN_PATH` 缺失提示、`hermes-gateway` 不可达提示（`Hermes 未就绪`）、超时进程组清理（`start_new_session=True` + `terminate_process`）、100KB 参数上限、`@路径` 消毒与成功退出后的会话目录快照产物收集。
- **测试与文档**：
  - 新增 `tests/fake_hermes.py` 与 `tests/test_hermes_backend.py`，通过临时目录和假 CLI 覆盖全量契约与异常分支，不调用系统真实 `hermes`。
  - 更新 `README.zh-CN.md`、`README.md`、`deploy/wechatbridge.env.example`、`CHANGELOG.md`（`1.11.0`）、`wechatbridge/__init__.py`、`pyproject.toml`。

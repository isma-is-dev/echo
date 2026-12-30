"""Tests for the async OpenCode V2 bridge (no external network)."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
from pathlib import Path

import httpx
import pytest

from freefall.orchestrator.opencode_bridge import (
    CodeTaskRequest,
    ModelResolution,
    OpenCodeBridge,
    OpenCodeEndpoint,
    OpenCodeError,
    _classify_messages,
    _message_text,
    discover_service,
    parse_messages_summary,
    parse_sse_events,
)


ENDPOINT = OpenCodeEndpoint("http://127.0.0.1:4096")


def git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


def make_repo(path: Path, name: str = "demo") -> Path:
    repo = path / name
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init")
    git(repo, "config", "user.name", "Echo Test")
    git(repo, "config", "user.email", "echo@example.test")
    (repo / "README.md").write_text("# demo\n", encoding="utf-8")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "init")
    return repo


def current_branch(cwd: Path) -> str:
    return git(cwd, "rev-parse", "--abbrev-ref", "HEAD")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def test_discover_service_reads_first_valid_file_and_normalizes(tmp_path):
    missing = tmp_path / "missing.json"
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    svc = tmp_path / "service.json"
    svc.write_text(
        json.dumps(
            {
                "url": "http://127.0.0.1:4096/",
                "password": "pw",
                "pid": 1234,
                "version": "2.5.1",
            }
        ),
        encoding="utf-8",
    )
    endpoint = discover_service([missing, corrupt, svc])
    assert endpoint == OpenCodeEndpoint(
        base_url="http://127.0.0.1:4096",
        password="pw",
        pid=1234,
        version="2.5.1",
    )
    assert endpoint is not None and endpoint.url == "http://127.0.0.1:4096"
    assert discover_service([corrupt, missing]) is None
    assert discover_service([tmp_path / "none"]) is None


def test_discover_service_env_override_and_invalid_shapes(tmp_path, monkeypatch):
    svc = tmp_path / "custom-service.json"
    svc.write_text(json.dumps({"url": "http://127.0.0.1:5555/"}), encoding="utf-8")
    monkeypatch.setenv("OPENCODE_SERVICE_JSON", str(svc))
    endpoint = discover_service()
    assert endpoint is not None
    assert endpoint.base_url == "http://127.0.0.1:5555"
    assert endpoint.password is None
    assert endpoint.pid is None

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"url": 42}), encoding="utf-8")
    assert discover_service([bad]) is None

    host_port = tmp_path / "host-port.json"
    host_port.write_text(
        json.dumps({"hostname": "0.0.0.0", "port": 49374, "password": "x"}),
        encoding="utf-8",
    )
    fallback = discover_service([host_port])
    assert fallback is not None
    assert fallback.base_url == "http://127.0.0.1:49374"
    assert fallback.password == "x"


# ---------------------------------------------------------------------------
# HTTP API basics
# ---------------------------------------------------------------------------


def test_bridge_without_service_raises_clear_error_when_used(monkeypatch):
    monkeypatch.delenv("OPENCODE_SERVICE_JSON", raising=False)
    monkeypatch.setattr(
        "freefall.orchestrator.opencode_bridge.discover_service",
        lambda *args, **kwargs: None,
    )
    bridge = OpenCodeBridge()
    assert bridge.endpoint is None
    with pytest.raises(OpenCodeError) as excinfo:
        asyncio.run(bridge.health())
    message = str(excinfo.value)
    assert "OpenCode" in message
    assert "service.json" in message
    asyncio.run(bridge.aclose())


def test_health_sends_basic_auth_and_works_without_password():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.headers.get("authorization"), request.url.path))
        return httpx.Response(200, json={"version": "2.5.1", "pid": 7})

    async def check() -> None:
        async with OpenCodeBridge(
            OpenCodeEndpoint("http://127.0.0.1:4096/", password="s3cret"),
            transport=httpx.MockTransport(handler),
        ) as bridge:
            info = await bridge.health()
        assert info == {"version": "2.5.1", "pid": 7}
        async with OpenCodeBridge(
            OpenCodeEndpoint("http://127.0.0.1:4096"),
            transport=httpx.MockTransport(handler),
        ) as anon:
            assert await anon.health() == {"version": "2.5.1", "pid": 7}

    asyncio.run(check())
    expected = "Basic " + base64.b64encode(b"opencode:s3cret").decode("ascii")
    assert seen[0] == (expected, "/api/info")
    assert seen[1] == (None, "/api/info")


def test_http_error_raises_opencode_error_with_status():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"message": "Authentication required"})

    async def check() -> None:
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            await bridge.health()
        finally:
            await bridge.aclose()

    with pytest.raises(OpenCodeError) as excinfo:
        asyncio.run(check())
    assert excinfo.value.status == 401
    assert excinfo.value.status_code == 401
    assert "401" in str(excinfo.value)


def test_create_session_send_prompt_get_messages_bodies():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/api/session":
            return httpx.Response(200, json={"data": {"id": "ses_abc"}})
        if request.method == "POST" and path == "/api/session/ses_abc/prompt":
            return httpx.Response(200, json={"data": {"id": "msg_1"}})
        if request.method == "GET" and path == "/api/session/ses_abc/message":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"info": {"role": "user"}, "parts": [{"type": "text", "text": "hola"}]},
                        {"info": {"role": "assistant"}, "parts": [{"type": "text", "text": "hecho"}]},
                    ]
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    async def check() -> None:
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            session_id = await bridge.create_session(
                "Fix login",
                "/tmp/wt",
                model_ref={"providerID": "opencode", "id": "deepseek", "variant": "high"},
            )
            assert session_id == "ses_abc"
            sent = await bridge.send_prompt(
                session_id,
                "Hazlo",
                files=["/tmp/a.png", "/tmp/b.txt"],
                agent="build",
            )
            assert sent == {"data": {"id": "msg_1"}}
            messages = await bridge.get_messages(session_id)
            assert [m["info"]["role"] for m in messages] == ["user", "assistant"]
        finally:
            await bridge.aclose()

    asyncio.run(check())

    create = calls[0]
    assert create.method == "POST"
    assert create.url.path == "/api/session"
    assert json.loads(create.content) == {
        "title": "Fix login",
        "location": {"directory": "/tmp/wt"},
        "model": {"providerID": "opencode", "id": "deepseek", "variant": "high"},
    }

    prompt = calls[1]
    assert prompt.method == "POST"
    assert prompt.url.path == "/api/session/ses_abc/prompt"
    assert json.loads(prompt.content) == {
        "text": "Hazlo",
        "files": ["/tmp/a.png", "/tmp/b.txt"],
        "agent": "build",
    }

    listing = calls[2]
    assert listing.url.path == "/api/session/ses_abc/message"
    assert listing.url.params["limit"] == "200"
    assert listing.url.params["order"] == "asc"


def test_create_session_accepts_direct_id_and_wrapped_messages():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/session":
            return httpx.Response(200, json={"id": "ses_direct"})
        if request.url.path == "/api/session/ses_direct/message":
            return httpx.Response(200, json={"messages": [{"role": "assistant", "content": "ok"}]})
        return httpx.Response(404)

    async def check() -> None:
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            sid = await bridge.create_session("t", "/tmp/x")
            assert sid == "ses_direct"
            assert await bridge.get_messages(sid) == [{"role": "assistant", "content": "ok"}]
        finally:
            await bridge.aclose()

    asyncio.run(check())


def test_interrupt_posts_body_and_resume_flag():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"interrupted": True})

    async def check() -> tuple[bool, bool]:
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            first = await bridge.interrupt("ses_1")
            second = await bridge.interrupt("ses_1", resume=True)
            return first, second
        finally:
            await bridge.aclose()

    first, second = asyncio.run(check())
    assert first is True and second is True
    assert calls[0].method == "POST"
    assert calls[0].url.path == "/api/session/ses_1/interrupt"
    assert calls[0].url.params["resume"] == "false"
    assert json.loads(calls[0].content) == {}
    assert calls[1].url.params["resume"] == "true"


# ---------------------------------------------------------------------------
# Worktrees
# ---------------------------------------------------------------------------


def test_prepare_worktree_creates_real_worktree_and_reuses_it(tmp_path):
    repo = make_repo(tmp_path)
    bridge = OpenCodeBridge(ENDPOINT)
    worktree = bridge.prepare_worktree(repo, "echo/fix-login")

    expected = (repo.parent / ".echo-worktrees" / "demo" / "echo-fix-login").resolve()
    assert worktree == expected
    assert worktree.is_dir()
    assert current_branch(worktree) == "echo/fix-login"
    assert (worktree / "README.md").is_file()

    again = bridge.prepare_worktree(repo, "echo/fix-login")
    assert again == worktree

    # Existing branch (created beforehand) is checked out into the worktree.
    git(repo, "branch", "echo/already-there")
    existing = bridge.prepare_worktree(repo, "echo/already-there")
    assert existing.is_dir()
    assert current_branch(existing) == "echo/already-there"


def test_prepare_worktree_uses_base_branch_repo_name_and_root(tmp_path):
    repo = make_repo(tmp_path)
    git(repo, "branch", "develop")
    git(repo, "checkout", "develop")
    (repo / "develop.txt").write_text("from develop\n", encoding="utf-8")
    git(repo, "add", "develop.txt")
    git(repo, "commit", "-m", "develop commit")
    git(repo, "checkout", "-")

    root = tmp_path / "custom-wt"
    bridge = OpenCodeBridge(ENDPOINT, worktree_root=root)
    worktree = bridge.prepare_worktree(
        repo,
        "echo/from-develop",
        base_branch="develop",
        repo_name="mirepo",
    )
    assert worktree == (root / "mirepo" / "echo-from-develop").resolve()
    assert (worktree / "develop.txt").is_file()
    assert current_branch(worktree) == "echo/from-develop"


def test_prepare_worktree_defaults_branch_and_rejects_non_git(tmp_path):
    repo = make_repo(tmp_path)
    bridge = OpenCodeBridge(ENDPOINT)
    worktree = bridge.prepare_worktree(repo, None, prompt="Arregla el login roto")
    assert current_branch(worktree) == "echo/arregla-el-login-roto"

    not_repo = tmp_path / "plain"
    not_repo.mkdir()
    with pytest.raises(OpenCodeError) as excinfo:
        bridge.prepare_worktree(not_repo, "echo/x")
    assert "git" in str(excinfo.value).lower()

    with pytest.raises(OpenCodeError):
        bridge.prepare_worktree(tmp_path / "missing", "echo/x")


# ---------------------------------------------------------------------------
# Images / context files
# ---------------------------------------------------------------------------


def test_save_images_data_url_bytes_and_path(tmp_path):
    bridge = OpenCodeBridge(ENDPOINT, context_root=tmp_path / "ctx")
    png = b"\x89PNG\r\n\x1a\nfake-png"
    data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    source = tmp_path / "origen.png"
    source.write_bytes(b"source-image")

    saved = bridge.save_images(
        "task-1",
        [
            {"name": "pantalla.png", "data_url": data_url},
            {"name": "../evil foto.jpg", "bytes": b"jpeg-bytes"},
            {"name": "no-valida.png"},
            {"name": "desde-ruta.png", "path": str(source)},
        ],
    )
    assert len(saved) == 3
    assert all(Path(path).is_absolute() for path in saved)
    task_dir = (tmp_path / "ctx" / "task-1").resolve()
    assert Path(saved[0]).parent == task_dir
    assert Path(saved[1]).parent == task_dir
    assert Path(saved[0]).name == "pantalla.png"
    assert Path(saved[0]).read_bytes() == png
    assert Path(saved[1]).name == "evil_foto.jpg"
    assert Path(saved[1]).read_bytes() == b"jpeg-bytes"
    assert Path(saved[2]) == source.resolve()

    assert bridge.save_images("task-1", []) == []


def test_save_images_strict_raises_on_invalid(tmp_path):
    bridge = OpenCodeBridge(ENDPOINT, context_root=tmp_path / "ctx")
    with pytest.raises(OpenCodeError):
        bridge.save_images("task-1", [{"name": "mala.png"}], strict=True)
    with pytest.raises(OpenCodeError):
        bridge.save_images(
            "task-1",
            [{"name": "mala.png", "data_url": "data:image/png;base64,@@@"}],
            strict=True,
        )


def test_save_images_uses_worktree_context_dir_when_no_context_root(tmp_path):
    bridge = OpenCodeBridge(ENDPOINT)
    worktree = tmp_path / "wt"
    paths = bridge.save_images(
        "task-2",
        [{"name": "a.webp", "data_url": "data:image/webp;base64," + base64.b64encode(b"webp").decode("ascii")}],
        worktree=worktree,
    )
    assert paths == [str((worktree / ".echo-context" / "task-2" / "a.webp").resolve())]
    assert Path(paths[0]).read_bytes() == b"webp"


# ---------------------------------------------------------------------------
# Prompt building and summary parsing
# ---------------------------------------------------------------------------


def test_build_task_prompt_includes_context_commands_files_and_rules(tmp_path):
    bridge = OpenCodeBridge(ENDPOINT)
    request = CodeTaskRequest(
        prompt="Añade modo oscuro",
        repo_path=str(tmp_path / "repo"),
        repo_name="web",
        title="Dark mode",
        branch="echo/dark",
        base_branch="develop",
        context={
            "front_title": "Mi web",
            "url": "http://localhost:5173",
            "commands": {"test": "npm test", "build": "npm run build", "preview": "npm run dev"},
            "deploy_preview": True,
        },
        files=["/tmp/notes.md"],
    )
    prompt = bridge.build_task_prompt(request, ["/tmp/shot.png"])
    for needle in (
        "Añade modo oscuro",
        "web",
        "echo/dark",
        "develop",
        "Mi web",
        "http://localhost:5173",
        "npm test",
        "npm run build",
        "npm run dev",
        "/tmp/shot.png",
        "/tmp/notes.md",
        "credenciales",
        "worktree",
        "PR",
        "Preview:",
    ):
        assert needle in prompt


def test_parse_messages_summary_extracts_preview_and_pr_urls():
    messages = [
        {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Arregla el botón"}]},
        {
            "info": {"role": "assistant", "finish": "stop"},
            "parts": [
                {
                    "type": "text",
                    "text": "Hecho.\nPreview: http://localhost:5173/app.\nPR: https://github.com/acme/demo/pull/42",
                }
            ],
        },
    ]
    last, summary, preview, pr = parse_messages_summary(messages)
    assert last == summary
    assert "Hecho." in last
    assert preview == "http://localhost:5173/app"
    assert pr == "https://github.com/acme/demo/pull/42"


def test_parse_messages_summary_supports_content_blocks_and_truncates():
    long_text = "x" * 2500
    messages = [
        {
            "type": "assistant",
            "content": [
                {"type": "reasoning", "text": "pensando"},
                {"type": "text", "text": long_text},
            ],
        }
    ]
    last, summary, preview, pr = parse_messages_summary(messages)
    assert last == long_text
    assert 0 < len(summary) <= 1200
    assert summary.endswith("…")
    assert preview is None and pr is None

    _, _, preview, pr = parse_messages_summary(
        [{"role": "assistant", "content": "Listo: https://app-preview.dokploy.example.com y https://github.com/a/b/pull/9/files"}]
    )
    assert preview == "https://app-preview.dokploy.example.com"
    assert pr == "https://github.com/a/b/pull/9/files"


# ---------------------------------------------------------------------------
# End-to-end task lifecycle with mocked OpenCode
# ---------------------------------------------------------------------------


def test_start_and_wait_task_completed_end_to_end(tmp_path):
    repo = make_repo(tmp_path)
    attachment = tmp_path / "ref.png"
    attachment.write_bytes(b"attachment-bytes")
    calls = []
    state = {"messages": []}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/api/session":
            return httpx.Response(200, json={"data": {"id": "ses_task"}})
        if request.method == "POST" and path == "/api/session/ses_task/prompt":
            state["messages"] = [
                {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Arregla el botón"}]},
                {
                    "info": {"role": "assistant", "finish": "stop", "time": {"completed": 123}},
                    "parts": [
                        {
                            "type": "text",
                            "text": "Listo.\nPreview: http://localhost:3000\nPR: https://github.com/acme/demo/pull/3",
                        }
                    ],
                },
            ]
            return httpx.Response(200, json={"data": {"id": "msg_1"}})
        if request.method == "POST" and path == "/api/experimental/session/ses_task/wait":
            return httpx.Response(204)
        if request.method == "GET" and path == "/api/session/ses_task/message":
            return httpx.Response(200, json={"data": state["messages"]})
        return httpx.Response(404, json={"message": "not found"})

    request = CodeTaskRequest(
        prompt="Arregla el botón de login",
        repo_path=str(repo),
        title="Fix login",
        model_ref={"providerID": "opencode", "id": "deepseek-v4.1-flash-free", "variant": "high"},
        context={
            "front_title": "Demo",
            "url": "http://localhost:5173",
            "test": "pytest -q",
            "build": "npm run build",
        },
        images=[{"name": "pantalla.png", "bytes": b"img-bytes"}],
        files=[str(attachment)],
        agent="build",
    )

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            task = await bridge.start_task(request)
            assert task.status == "running"
            assert task.session_id == "ses_task"
            assert task.branch == "echo/fix-login"
            assert task.repo_name == "demo"
            assert Path(task.worktree).is_dir()
            assert current_branch(Path(task.worktree)) == "echo/fix-login"
            assert len(task.context_files) == 2
            progress = []
            done = await bridge.wait_task(
                task, timeout=2, poll_interval=0.05, on_progress=progress.append
            )
            return task, done, progress
        finally:
            await bridge.aclose()

    task, done, progress = asyncio.run(check())
    assert done.status == "completed"
    assert done.error == ""
    assert done.preview_url == "http://localhost:3000"
    assert done.pr_url == "https://github.com/acme/demo/pull/3"
    assert "Listo." in done.summary
    assert done.last_message.startswith("Listo.")
    assert done.raw_messages
    assert progress and progress[-1].status == "completed"

    session_call = next(c for c in calls if c.url.path == "/api/session")
    session_body = json.loads(session_call.content)
    assert session_body["title"] == "Fix login"
    assert session_body["location"] == {"directory": task.worktree}
    assert session_body["model"] == request.model_ref

    prompt_call = next(c for c in calls if c.url.path == "/api/session/ses_task/prompt")
    prompt_body = json.loads(prompt_call.content)
    assert prompt_body["agent"] == "build"
    prompt_text = prompt_body["text"]
    for needle in (
        "Arregla el botón de login",
        "echo/fix-login",
        task.worktree,
        "Demo",
        "http://localhost:5173",
        "pytest -q",
        "npm run build",
        "No inventes credenciales",
    ):
        assert needle in prompt_text
    saved_image = next(p for p in task.context_files if Path(p).name == "pantalla.png")
    assert saved_image in prompt_body["files"]
    assert str(attachment) in prompt_body["files"]
    assert saved_image in prompt_text
    assert Path(saved_image).read_bytes() == b"img-bytes"

    wait_call = next(c for c in calls if c.url.path.endswith("/wait"))
    assert wait_call.method == "POST"
    assert json.loads(wait_call.content) == {}


def test_wait_task_failed_after_wait_falls_back_to_message_polling(tmp_path):
    repo = make_repo(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/api/session":
            return httpx.Response(200, json={"id": "ses_fail"})
        if request.method == "POST" and path == "/api/session/ses_fail/prompt":
            return httpx.Response(200, json={})
        if path == "/api/experimental/session/ses_fail/wait":
            return httpx.Response(404, json={"message": "experimental endpoint missing"})
        if request.method == "GET" and path == "/api/session/ses_fail/message":
            return httpx.Response(
                200,
                json={
                    "messages": [
                        {
                            "type": "assistant",
                            "content": [{"type": "text", "text": "Voy a intentarlo"}],
                            "error": {"name": "APIError", "data": {"message": "rate limit exceeded"}},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            task = await bridge.start_task(
                CodeTaskRequest(prompt="Haz algo", repo_path=str(repo))
            )
            return await bridge.wait_task(task, timeout=1.0, poll_interval=0.05)
        finally:
            await bridge.aclose()

    done = asyncio.run(check())
    assert done.status == "failed"
    assert "rate limit" in done.error


def test_wait_task_polling_completes_from_finish_stop(tmp_path):
    repo = make_repo(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/api/session":
            return httpx.Response(200, json={"data": {"id": "ses_poll"}})
        if request.method == "POST" and path == "/api/session/ses_poll/prompt":
            return httpx.Response(200, json={})
        if path == "/api/experimental/session/ses_poll/wait":
            return httpx.Response(404)
        if request.method == "GET" and path == "/api/session/ses_poll/message":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "info": {"role": "assistant", "finish": "stop"},
                            "parts": [{"type": "text", "text": "Terminado: http://127.0.0.1:8080"}],
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            task = await bridge.start_task(
                CodeTaskRequest(prompt="Revisa esto", repo_path=str(repo))
            )
            return await bridge.wait_task(task, timeout=1.0, poll_interval=0.05)
        finally:
            await bridge.aclose()

    done = asyncio.run(check())
    assert done.status == "completed"
    assert done.preview_url == "http://127.0.0.1:8080"


def test_run_task_reports_progress_and_completes(tmp_path):
    repo = make_repo(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/api/session":
            return httpx.Response(200, json={"data": {"id": "ses_run"}})
        if request.method == "POST" and path == "/api/session/ses_run/prompt":
            return httpx.Response(200, json={})
        if path == "/api/experimental/session/ses_run/wait":
            return httpx.Response(204)
        if request.method == "GET" and path == "/api/session/ses_run/message":
            return httpx.Response(
                200,
                json={"data": [{"role": "assistant", "content": "Hecho"}]},
            )
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            statuses = []
            task = await bridge.run_task(
                CodeTaskRequest(prompt="Tarea rápida", repo_path=str(repo)),
                timeout=1.0,
                poll_interval=0.05,
                on_progress=lambda t: statuses.append(t.status),
            )
            return task, statuses
        finally:
            await bridge.aclose()

    task, statuses = asyncio.run(check())
    assert task.status == "completed"
    assert statuses[0] == "running"
    assert statuses[-1] == "completed"


# ---------------------------------------------------------------------------
# SSE parser and event stream
# ---------------------------------------------------------------------------


def test_parse_sse_events_multiline_comments_and_invalid_json():
    lines = [
        ": heartbeat",
        'data: {"id":"evt_1","type":"server.connected","data":{}}',
        "",
        'data: {"type":"session.text.delta",',
        'data: "data":{"sessionID":"s1","delta":"Ho"}}',
        "",
        "data: not-json",
        "",
        "data: [DONE]",
        "",
        ": another heartbeat",
        'data: {"type":"session.idle","data":{"sessionID":"s1"}}',
        "",
    ]
    events = parse_sse_events(lines)
    assert [event["type"] for event in events] == [
        "server.connected",
        "session.text.delta",
        "session.idle",
    ]
    assert events[1]["data"]["delta"] == "Ho"
    assert OpenCodeBridge.parse_sse_events(['data: {"a": 1}', ""]) == [{"a": 1}]
    assert parse_sse_events([]) == []


def test_subscribe_events_streams_sse_from_mock_transport():
    body = (
        b'data: {"type":"server.connected","data":{}}\n\n'
        b": heartbeat\n"
        b'data: {"type":"session.text.delta","data":{"sessionID":"s1","delta":"Hi"}}\n\n'
    )
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["accept"] = request.headers.get("accept")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
        )

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            events = []
            async for event in bridge.subscribe_events():
                events.append(event)
            return events
        finally:
            await bridge.aclose()

    events = asyncio.run(check())
    assert seen["path"] == "/api/event"
    assert seen["accept"] == "text/event-stream"
    assert [event["type"] for event in events] == ["server.connected", "session.text.delta"]
    assert events[1]["data"]["delta"] == "Hi"


# ---------------------------------------------------------------------------
# Dev Rust service: server info, model catalog and endpoints fallback
# ---------------------------------------------------------------------------


def _model_catalog() -> dict:
    return {
        "data": [
            {
                "id": "deepseek-v4.1-flash-free",
                "providerID": "opencode",
                "name": "DeepSeek V4.1 Flash Free",
                "variants": [{"id": "low"}, {"id": "high"}, {"id": "max"}],
                "cost": [
                    {
                        "input": 0,
                        "output": 0,
                        "cache": {"read": 0, "write": 0},
                    }
                ],
            },
            {
                "id": "crux-alpha-free",
                "providerID": "opencode",
                "variants": [
                    {"id": "none"},
                    {"id": "low"},
                    {"id": "medium"},
                    {"id": "high"},
                    {"id": "xhigh"},
                    {"id": "max"},
                ],
                "cost": [
                    {
                        "input": 0,
                        "output": 0,
                        "cache": {"read": 0, "write": 0},
                    }
                ],
            },
            {
                "id": "deepseek-v4.1-flash",
                "providerID": "opencode-go",
                "variants": [],
                "cost": [{"input": 1.0, "output": 2.0, "cache": {"read": 0.1, "write": 0.2}}],
            },
        ]
    }


def test_server_info_caches_and_refreshes_and_updates_endpoint_version():
    calls = {"info": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/info":
            calls["info"] += 1
            return httpx.Response(
                200,
                json={
                    "version": f"0.0.0-dev-{1639 + calls['info']}",
                    "pid": 99,
                    "capabilities": {"persistentPty": True},
                },
            )
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            first = await bridge.server_info()
            second = await bridge.server_info()
            refreshed = await bridge.server_info(refresh=True)
            return first, second, refreshed, bridge.endpoint.version if bridge.endpoint else None
        finally:
            await bridge.aclose()

    first, second, refreshed, endpoint_version = asyncio.run(check())
    assert calls["info"] == 2
    assert first == second
    assert first["version"] == "0.0.0-dev-1640"
    assert first["capabilities"] == {"persistentPty": True}
    assert refreshed["version"] == "0.0.0-dev-1641"
    assert endpoint_version == "0.0.0-dev-1641"


def test_server_info_returns_empty_on_failure_without_breaking_health():
    calls = {"info": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["info"] += 1
        if calls["info"] == 1:
            return httpx.Response(
                200,
                json={"version": "0.0.0-dev-1640", "capabilities": {"persistentPty": True}},
            )
        return httpx.Response(503, json={"message": "down"})

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            info = await bridge.server_info()
            failed = await bridge.server_info(refresh=True)
            cached = await bridge.server_info()
            return info, failed, cached
        finally:
            await bridge.aclose()

    info, failed, cached = asyncio.run(check())
    assert info["version"] == "0.0.0-dev-1640"
    assert failed == {}
    assert cached["version"] == "0.0.0-dev-1640"


def test_list_models_extracts_data_models_and_items():
    payloads = [
        _model_catalog(),
        {"models": [{"id": "a", "providerID": "opencode"}]},
        {"items": [{"id": "b", "providerID": "opencode"}]},
        [{"id": "c", "providerID": "opencode"}],
    ]
    seen = {"index": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/model"
        payload = payloads[seen["index"]]
        seen["index"] += 1
        return httpx.Response(200, json=payload)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            results = []
            for _ in payloads:
                results.append(await bridge.list_models())
            return results
        finally:
            await bridge.aclose()

    results = asyncio.run(check())
    assert [m["id"] for m in results[0]] == [
        "deepseek-v4.1-flash-free",
        "crux-alpha-free",
        "deepseek-v4.1-flash",
    ]
    assert results[1] == [{"id": "a", "providerID": "opencode"}]
    assert results[2] == [{"id": "b", "providerID": "opencode"}]
    assert results[3] == [{"id": "c", "providerID": "opencode"}]


def _run_resolve(
    preferred,
    *,
    catalog=None,
    fallback_ids=(),
    allow_any_free=True,
    status=200,
):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path == "/api/model":
            if status != 200:
                return httpx.Response(status, json={"message": "boom"})
            return httpx.Response(200, json=catalog if catalog is not None else _model_catalog())
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            return await bridge.resolve_model_ref(
                preferred,
                fallback_ids=fallback_ids,
                allow_any_free=allow_any_free,
            )
        finally:
            await bridge.aclose()

    return asyncio.run(check()), calls


def test_resolve_model_ref_exact_model_and_variant():
    resolution, calls = _run_resolve(
        {"providerID": "opencode", "id": "deepseek-v4.1-flash-free", "variant": "high"}
    )
    assert isinstance(resolution, ModelResolution)
    assert resolution.available is True
    assert resolution.fallback is False
    assert resolution.provider_id == "opencode"
    assert resolution.model_id == "deepseek-v4.1-flash-free"
    assert resolution.model_name == "DeepSeek V4.1 Flash Free"
    assert resolution.variant == "high"
    assert resolution.reason == ""
    assert resolution.model_ref == {
        "providerID": "opencode",
        "id": "deepseek-v4.1-flash-free",
        "variant": "high",
    }
    assert [c.url.path for c in calls] == ["/api/model"]


def test_resolve_model_ref_chooses_closest_variant_and_drops_missing_variants():
    catalog = {
        "data": [
            {
                "id": "model-a",
                "providerID": "opencode",
                "variants": [{"id": "minimal"}, {"id": "high"}],
                "cost": [{"input": 0, "output": 0}],
            },
            {
                "id": "model-b",
                "providerID": "opencode",
                "variants": [{"id": "low"}, {"id": "medium"}, {"id": "max"}],
                "cost": [{"input": 0, "output": 0}],
            },
            {
                "id": "model-novariants",
                "providerID": "opencode",
                "variants": [],
                "cost": [{"input": 0, "output": 0}],
            },
        ]
    }
    low, _ = _run_resolve(
        {"providerID": "opencode", "id": "model-a", "variant": "low"}, catalog=catalog
    )
    assert low.fallback is False
    assert low.variant == "minimal"
    assert low.model_ref["variant"] == "minimal"
    assert "Variante" in low.reason

    high, _ = _run_resolve(
        {"providerID": "opencode", "id": "model-b", "variant": "high"}, catalog=catalog
    )
    assert high.variant == "medium"
    assert high.model_ref["variant"] == "medium"

    novar, _ = _run_resolve(
        {"providerID": "opencode", "id": "model-novariants", "variant": "high"},
        catalog=catalog,
    )
    assert novar.variant is None
    assert "variant" not in novar.model_ref
    assert novar.fallback is False
    assert novar.reason


def test_resolve_model_ref_model_missing_falls_back_to_free_fallback_ids():
    catalog = {"data": [m for m in _model_catalog()["data"] if m["id"] != "deepseek-v4.1-flash-free"]}
    resolution, _ = _run_resolve(
        {"providerID": "opencode", "id": "deepseek-v4.1-flash-free", "variant": "low"},
        catalog=catalog,
        fallback_ids=(
            "missing-model",
            "opencode-go/deepseek-v4.1-flash",
            "crux-alpha-free",
        ),
    )
    assert resolution.available is True
    assert resolution.fallback is True
    assert resolution.provider_id == "opencode"
    assert resolution.model_id == "crux-alpha-free"
    assert resolution.variant == "low"
    assert resolution.model_ref == {
        "providerID": "opencode",
        "id": "crux-alpha-free",
        "variant": "low",
    }
    assert "crux-alpha-free" in resolution.reason

    explicit, _ = _run_resolve(
        {"providerID": "opencode", "id": "ghost-free", "variant": "max"},
        catalog=catalog,
        fallback_ids=("opencode/crux-alpha-free",),
    )
    assert explicit.model_id == "crux-alpha-free"
    assert explicit.variant == "max"
    assert explicit.fallback is True


def test_resolve_model_ref_dynamic_fallback_prefers_deepseek_then_catalog_order():
    catalog = {
        "data": [
            {
                "id": "crux-alpha-free",
                "providerID": "opencode",
                "variants": [],
                "cost": [{"input": 0, "output": 0}],
            },
            {
                "id": "zeta-free",
                "providerID": "opencode",
                "cost": [{"input": 0, "output": 0}],
            },
            {
                "id": "deepseek-v9-free",
                "providerID": "opencode",
                "variants": [{"id": "high"}],
                "cost": [{"input": 0, "output": 0}],
            },
            {
                "id": "paid-model",
                "providerID": "opencode-go",
                "cost": [{"input": 5, "output": 5}],
            },
        ]
    }
    resolution, _ = _run_resolve(
        {"providerID": "opencode", "id": "deepseek-v4.1-flash-free", "variant": "high"},
        catalog=catalog,
    )
    assert resolution.available is True
    assert resolution.fallback is True
    assert resolution.model_id == "deepseek-v9-free"
    assert resolution.variant == "high"
    assert "deepseek-v9-free" in resolution.reason

    without_deepseek = {"data": [m for m in catalog["data"] if "deepseek" not in m["id"]]}
    crux, _ = _run_resolve(
        {"providerID": "opencode", "id": "deepseek-v4.1-flash-free", "variant": "low"},
        catalog=without_deepseek,
    )
    assert crux.fallback is True
    assert crux.model_id == "crux-alpha-free"


def test_resolve_model_ref_never_selects_opencode_go_or_paid_models():
    catalog = {
        "data": [
            {
                "id": "deepseek-v4.1-flash",
                "providerID": "opencode-go",
                "variants": [],
                "cost": [{"input": 0, "output": 0}],
            },
            {
                "id": "free-looking-but-paid",
                "providerID": "opencode",
                "variants": [{"id": "high"}],
                "cost": [{"input": 1, "output": 0}],
            },
            {
                "id": "crux-free-paid",
                "providerID": "opencode",
                "cost": [{"input": 0.0001, "output": 0}],
            },
        ]
    }
    with pytest.raises(OpenCodeError) as excinfo:
        _run_resolve(
            {"providerID": "opencode-go", "id": "deepseek-v4.1-flash", "variant": "high"},
            catalog=catalog,
            fallback_ids=("deepseek-v4.1-flash", "crux-free-paid", "free-looking-but-paid"),
        )
    assert "Ningún modelo gratuito permitido disponible en OpenCode" in str(excinfo.value)

    with pytest.raises(OpenCodeError):
        _run_resolve(
            {"providerID": "opencode", "id": "free-looking-but-paid", "variant": "high"},
            catalog=catalog,
        )

    with pytest.raises(OpenCodeError):
        _run_resolve(
            {"providerID": "opencode", "id": "ghost-free"},
            catalog=_model_catalog(),
            allow_any_free=False,
        )


@pytest.mark.parametrize(
    "status,catalog",
    [
        (200, {"data": []}),
        (200, {}),
        (500, {"message": "boom"}),
    ],
)
def test_resolve_model_ref_unavailable_catalog_returns_unavailable(status, catalog):
    preferred = {"providerID": "opencode", "id": "deepseek-v4.1-flash-free", "variant": "high"}
    resolution, _ = _run_resolve(preferred, catalog=catalog, status=status)
    assert resolution.available is False
    assert resolution.fallback is False
    assert resolution.reason == "models endpoint unavailable"
    assert resolution.model_ref == preferred


def test_delete_session_handles_success_not_found_and_network_errors():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/session/ses_ok":
            return httpx.Response(204)
        if request.url.path == "/api/session/ses_missing":
            return httpx.Response(404, json={"message": "not found"})
        if request.url.path == "/api/session/ses_err":
            return httpx.Response(500, json={"message": "boom"})
        return httpx.Response(200)

    def network_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            ok = await bridge.delete_session("ses_ok")
            missing = await bridge.delete_session("ses_missing")
            err = await bridge.delete_session("ses_err")
        finally:
            await bridge.aclose()
        broken = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(network_handler))
        try:
            offline = await broken.delete_session("ses_x")
        finally:
            await broken.aclose()
        return ok, missing, err, offline

    ok, missing, err, offline = asyncio.run(check())
    assert ok is True
    assert missing is True
    assert err is False
    assert offline is False
    assert calls == [
        ("DELETE", "/api/session/ses_ok"),
        ("DELETE", "/api/session/ses_missing"),
        ("DELETE", "/api/session/ses_err"),
    ]


@pytest.mark.parametrize("first_status", [404, 405])
def test_wait_session_falls_back_to_non_experimental_endpoint(first_status):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, request.content))
        if request.url.path == "/api/experimental/session/ses_1/wait":
            return httpx.Response(first_status, json={"message": "missing"})
        if request.url.path == "/api/session/ses_1/wait":
            return httpx.Response(204)
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            return await bridge.wait_session("ses_1", timeout=1)
        finally:
            await bridge.aclose()

    assert asyncio.run(check()) is True
    assert [call[1] for call in calls] == [
        "/api/experimental/session/ses_1/wait",
        "/api/session/ses_1/wait",
    ]
    assert all(call[0] == "POST" and call[2] == b"{}" for call in calls)


def test_wait_session_returns_false_when_both_endpoints_fail():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            return await bridge.wait_session("ses_1", timeout=1)
        finally:
            await bridge.aclose()

    assert asyncio.run(check()) is False
    assert calls == [
        "/api/experimental/session/ses_1/wait",
        "/api/session/ses_1/wait",
    ]


@pytest.mark.parametrize("first_status", [404, 405])
def test_get_messages_falls_back_to_plural_endpoint_keeping_params(first_status):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path == "/api/session/ses_1/message":
            return httpx.Response(first_status, json={"message": "missing"})
        if request.url.path == "/api/session/ses_1/messages":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "type": "assistant",
                            "content": [{"type": "text", "text": "hola"}],
                            "finish": "stop",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            return await bridge.get_messages("ses_1")
        finally:
            await bridge.aclose()

    messages = asyncio.run(check())
    assert messages[0]["type"] == "assistant"
    assert [call.url.path for call in calls] == [
        "/api/session/ses_1/message",
        "/api/session/ses_1/messages",
    ]
    for call in calls:
        assert call.url.params["limit"] == "200"
        assert call.url.params["order"] == "asc"


# ---------------------------------------------------------------------------
# Dev Rust messages: reasoning + text + synthetic
# ---------------------------------------------------------------------------


def test_message_text_reads_text_parts_and_direct_text_ignoring_reasoning_and_tools():
    assert (
        _message_text(
            {
                "type": "assistant",
                "content": [
                    {"type": "reasoning", "text": "no"},
                    {"type": "tool-call", "text": "tampoco"},
                    {"type": "text", "text": "sí"},
                ],
            }
        )
        == "sí"
    )
    assert _message_text({"type": "synthetic", "text": "directo"}) == "directo"
    assert (
        _message_text(
            {
                "type": "assistant",
                "content": [{"type": "reasoning", "text": "x"}],
                "text": "directo2",
            }
        )
        == "directo2"
    )


def test_parse_messages_summary_dev_1640_ignores_reasoning_and_synthetic():
    messages = [
        {"type": "synthetic", "text": "Prompt interno https://internal.example/preview"},
        {
            "type": "assistant",
            "content": [
                {"type": "reasoning", "text": "Pensando en https://reasoning.example/x"},
                {
                    "type": "text",
                    "text": (
                        "Hecho.\nPreview: http://localhost:5173/app\n"
                        "PR: https://github.com/acme/demo/pull/42."
                    ),
                },
            ],
            "finish": "stop",
        },
        {
            "type": "synthetic",
            "text": (
                "Resumen interno con https://internal.example/secret y "
                "https://github.com/acme/demo/pull/99"
            ),
        },
    ]
    last, summary, preview, pr = parse_messages_summary(messages)
    assert last.startswith("Hecho.")
    assert "internal.example" not in last
    assert "reasoning.example" not in last
    assert summary == last
    assert "internal.example" not in summary
    assert preview == "http://localhost:5173/app"
    assert pr == "https://github.com/acme/demo/pull/42"


def test_parse_messages_summary_prefers_last_assistant_over_later_user_and_synthetic():
    messages = [
        {"type": "assistant", "content": [{"type": "text", "text": "Respuesta final"}]},
        {"type": "user", "content": [{"type": "text", "text": "Prompt tardío"}]},
        {"type": "synthetic", "text": "interno"},
        {"role": "user", "content": "otro user"},
    ]
    last, summary, preview, pr = parse_messages_summary(messages)
    assert last == "Respuesta final"
    assert summary == "Respuesta final"
    assert preview is None and pr is None


def test_classify_messages_dev_1640_shapes_and_synthetic_handling():
    assert _classify_messages(
        [
            {
                "type": "assistant",
                "content": [
                    {"type": "reasoning", "text": "r"},
                    {"type": "text", "text": "ok"},
                ],
                "finish": "stop",
            },
            {"type": "synthetic", "text": "prompt interno"},
        ]
    ) == ("completed", "")

    assert _classify_messages(
        [
            {
                "type": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "finish": "length",
            }
        ]
    ) == ("completed", "")

    status, error = _classify_messages(
        [
            {
                "type": "assistant",
                "content": [{"type": "text", "text": "parcial"}],
                "finish": "error",
            }
        ]
    )
    assert status == "failed"
    assert "parcial" in error

    assert _classify_messages(
        [
            {
                "type": "assistant",
                "content": [{"type": "text", "text": "usando herramienta"}],
                "finish": "tool-calls",
            }
        ]
    ) == ("running", "")

    assert _classify_messages(
        [
            {
                "type": "assistant",
                "content": [{"type": "text", "text": "paso 1"}],
                "finish": "tool-calls",
            },
            {
                "type": "assistant",
                "content": [{"type": "text", "text": "listo"}],
                "finish": "stop",
            },
            {"type": "synthetic", "text": "interno"},
        ]
    ) == ("completed", "")

    # A synthetic message is never treated as an assistant message.
    assert _classify_messages([{"type": "synthetic", "text": "interno"}]) == ("running", "")
    assert _classify_messages(
        [{"type": "synthetic", "text": "interno"}], assume_done=True
    ) == ("completed", "")


def test_wait_task_dev_1640_ignores_trailing_synthetic_prompt(tmp_path):
    repo = make_repo(tmp_path)
    messages = [
        {
            "type": "assistant",
            "content": [
                {"type": "reasoning", "text": "pensando"},
                {
                    "type": "text",
                    "text": (
                        "Hecho.\nPreview: http://localhost:5173/app\n"
                        "PR: https://github.com/acme/demo/pull/42"
                    ),
                },
            ],
            "finish": "stop",
        },
        {
            "type": "synthetic",
            "text": "Prompt interno con https://internal.example/secret y https://github.com/acme/demo/pull/99",
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/api/session":
            return httpx.Response(200, json={"data": {"id": "ses_dev"}})
        if request.method == "POST" and path == "/api/session/ses_dev/prompt":
            return httpx.Response(200, json={})
        if request.method == "POST" and path == "/api/experimental/session/ses_dev/wait":
            return httpx.Response(204)
        if request.method == "GET" and path == "/api/session/ses_dev/message":
            return httpx.Response(200, json={"data": messages})
        return httpx.Response(404)

    async def check():
        bridge = OpenCodeBridge(ENDPOINT, transport=httpx.MockTransport(handler))
        try:
            task = await bridge.start_task(
                CodeTaskRequest(prompt="Haz algo", repo_path=str(repo))
            )
            return await bridge.wait_task(task, timeout=1.0, poll_interval=0.05)
        finally:
            await bridge.aclose()

    done = asyncio.run(check())
    assert done.status == "completed"
    assert done.error == ""
    assert done.last_message.startswith("Hecho.")
    assert "synthetic" not in done.last_message
    assert "internal.example" not in done.last_message
    assert done.summary == done.last_message
    assert done.preview_url == "http://localhost:5173/app"
    assert done.pr_url == "https://github.com/acme/demo/pull/42"

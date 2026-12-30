"""Compatibility, safety and UX improvements for the voice orchestrator.

Covers foreground-window repo detection, destructive-task confirmation,
call/text voice mode commands and OpenCode model resolution fallbacks.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from freefall.live.agent import LiveAgent
from freefall.live.local import LocalLiveBackend
from freefall.orchestrator.model_policy import ModelPolicy
from freefall.orchestrator.opencode_bridge import CodeTask
from freefall.orchestrator.repo_registry import RepoConfig, RepoRegistry
from freefall.orchestrator.service import OrchestratorService
from freefall.types import ToolSpec


def _backend(**kwargs):
    b = LocalLiveBackend(**kwargs)
    if "tts" not in kwargs:
        b.tts = None
    return b


async def _drain(events, count: int, timeout: float = 2.0):
    return [await asyncio.wait_for(anext(events), timeout) for _ in range(count)]


def test_repo_registry_detects_front_window_title_and_preview_url(tmp_path):
    reg = RepoRegistry(tmp_path / "repos.json")
    atlas = RepoConfig(
        name="Atlas",
        path=str(tmp_path / "Atlas"),
        aliases=("web de Zemios",),
        preview_url="http://localhost:4321",
    )
    reg.add(atlas)
    assert reg.detect_from_context({"front_title": "Atlas — Google Chrome"}) == atlas
    assert reg.detect_from_context({"front_title": "Documento sin título - Bloc de notas"}) is None
    assert reg.detect_from_context({"front_url": "http://localhost:4321/precios"}) == atlas
    assert reg.detect_from_context({"url": "http://localhost:9999/otra"}) is None


def test_destructive_code_task_requires_spoken_confirmation():
    async def run():
        b = _backend()
        await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events = b.events()
        await b.send_text("despliega el repo demo en producción")
        ask = await anext(events)
        assert ask.kind == "transcript_out"
        assert "delicadas" in ask.text and "sí o no" in ask.text.lower()
        assert (await anext(events)).kind == "turn_complete"
        assert b._q.empty()  # no code job started yet
        await b.send_text("sí, hazlo")
        call = await anext(events)
        assert call.kind == "tool_call" and call.name == "code"
        assert call.args["op"] == "start"
        assert "despliega" in call.args["instruction"]
        await b.send_tool_result(call.call_id, "code", {"ok": True, "summary": "Lanzado.", "active_count": 1})
        evs = await _drain(events, 2)
        assert evs[0].kind == "transcript_out" and evs[1].kind == "turn_complete"
        await b.close()

    asyncio.run(run())


def test_destructive_code_task_can_be_declined():
    async def run():
        b = _backend()
        await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events = b.events()
        await b.send_text("haz push y fusiona en main")
        ask = await anext(events)
        assert ask.kind == "transcript_out" and "sí o no" in ask.text.lower()
        await anext(events)  # turn_complete
        await b.send_text("no")
        denied = await anext(events)
        assert denied.kind == "transcript_out" and "no lanzo" in denied.text.lower()
        assert (await anext(events)).kind == "turn_complete"
        assert b._q.empty()
        assert b._pending_code is None
        await b.close()

    asyncio.run(run())


def test_call_mode_voice_commands_toggle_spoken_audio():
    async def tts(text):
        return b"\x01\x00" * 8

    async def run():
        b = LocalLiveBackend(tts=tts, call_mode=False)
        await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events = b.events()
        await b.send_text("modo llamada")
        evs = await _drain(events, 3)
        assert b.call_mode is True
        assert [e.kind for e in evs] == ["transcript_out", "audio_out", "turn_complete"]
        await b.send_text("modo texto")
        evs2 = await _drain(events, 2)
        assert b.call_mode is False
        assert [e.kind for e in evs2] == ["transcript_out", "turn_complete"]
        await b.close()

    asyncio.run(run())


class _ResolvingBridge:
    def __init__(self, resolution):
        self.resolution = resolution
        self.calls = []

    async def resolve_model_ref(self, preferred, *, fallback_ids=(), allow_any_free=True):
        self.calls.append((dict(preferred), tuple(fallback_ids), allow_any_free))
        if isinstance(self.resolution, Exception):
            raise self.resolution
        return self.resolution

    async def aclose(self):
        return None


def _service(tmp_path, bridge):
    reg = RepoRegistry(tmp_path / "repos.json")
    reg.add(RepoConfig(name="demo", path=str(tmp_path / "demo")))
    cfg = SimpleNamespace(
        orchestrator_opencode_provider="opencode",
        orchestrator_opencode_model="deepseek-v4.1-flash-free",
    )
    return OrchestratorService(cfg, policy=ModelPolicy(), registry=reg, bridge=bridge)


def test_resolve_repo_explicit_mention_beats_foreground_cwd(tmp_path):
    import subprocess

    other = tmp_path / "Echo"
    other.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(other)], check=True, capture_output=True)
    reg = RepoRegistry(tmp_path / "repos.json")
    atlas = RepoConfig(name="Atlas", path=str(tmp_path / "Atlas"), aliases=("web de Zemios",))
    echo = RepoConfig(name="Echo", path=str(other))
    reg.add(atlas)
    reg.add(echo)
    cfg = SimpleNamespace(
        orchestrator_opencode_provider="opencode",
        orchestrator_opencode_model="deepseek-v4.1-flash-free",
    )
    svc = OrchestratorService(cfg, policy=ModelPolicy(), registry=reg, bridge=_ResolvingBridge(RuntimeError("unused")))
    repo = svc.resolve_repo("Hazme cambios en Atlas: cambia el hero", {"cwd": str(other)})
    assert repo is not None and repo.name == "Atlas"
    repo2 = svc.resolve_repo("Hazme cambios en este repo", {"cwd": str(other)})
    assert repo2 is not None and repo2.name == "Echo"


def test_service_resolves_live_opencode_model_and_variant(tmp_path):
    async def run():
        resolution = SimpleNamespace(
            available=True,
            model_ref={"providerID": "opencode", "id": "crux-alpha-free", "variant": "max"},
        )
        bridge = _ResolvingBridge(resolution)
        svc = _service(tmp_path, bridge)
        ref = await svc.resolve_opencode_model_ref("max")
        assert ref == {"providerID": "opencode", "id": "crux-alpha-free", "variant": "max"}
        assert bridge.calls and bridge.calls[0][0]["variant"] == "max"
        assert "deepseek-v4.1-flash-free" in bridge.calls[0][1]
        req = svc.build_request(
            instruction="Hazme cambios en el repo demo",
            repo=svc.registry.get("demo"),
            context={},
            tier="max",
            model_ref=ref,
        )
        assert req.model_ref == ref
        await svc.aclose()

    asyncio.run(run())


def test_service_falls_back_to_static_ref_when_catalog_unavailable(tmp_path):
    async def run():
        bridge = _ResolvingBridge(RuntimeError("catalog down"))
        svc = _service(tmp_path, bridge)
        ref = await svc.resolve_opencode_model_ref("low")
        assert ref == {"providerID": "opencode", "id": "deepseek-v4.1-flash-free", "variant": "low"}
        await svc.aclose()

    asyncio.run(run())


def test_agent_refuses_unconfirmed_destructive_tool_call(tmp_path):
    async def run():
        reg = RepoRegistry(tmp_path / "repos.json")
        reg.add(RepoConfig(name="demo", path=str(tmp_path / "demo")))
        cfg = SimpleNamespace(
            orchestrator_opencode_provider="opencode",
            orchestrator_opencode_model="deepseek-v4.1-flash-free",
        )
        service = OrchestratorService(cfg, policy=ModelPolicy(), registry=reg, bridge=_ResolvingBridge(RuntimeError("unused")))
        backend = _backend()
        backend.announce = AsyncMock()
        session = SimpleNamespace(
            cfg=SimpleNamespace(provider="openai-compatible:deepseek-v4.1-flash-free"),
            ring=None,
            emit=AsyncMock(),
            clock=SimpleNamespace(now=lambda: 0.0),
        )
        agent = LiveAgent(session, backend, resolver=None, decider=None)
        agent._orchestrator_service = service
        res = await agent.tool_code(
            op="start",
            instruction="Hazme cambios en el repo demo",
            needs_confirmation=True,
        )
        assert res["ok"] is False and res["needs_confirmation"] is True
        assert agent._code_jobs == {}
        await service.aclose()

    asyncio.run(run())


class _ProgressBridge:
    def __init__(self):
        self.interrupted = []

    async def start_task(self, request):
        return CodeTask(
            id="oc-1",
            session_id="ses_1",
            repo_name=request.repo_name,
            repo_path=request.repo_path,
            worktree=str(request.repo_path) + "-wt",
            branch=request.branch or "echo/demo",
            prompt=request.prompt,
            title=request.title,
            status="running",
        )

    async def wait_task(self, task, *, timeout=None, poll_interval=1.0, on_progress=None):
        task.last_message = "Editando src/app.ts (paso 2 de 4)"
        if on_progress is not None:
            on_progress(task)
        task.status = "completed"
        task.summary = "Cambio aplicado"
        return task

    async def interrupt(self, session_id, *, resume=False):
        self.interrupted.append(session_id)
        return True

    async def resolve_model_ref(self, preferred, *, fallback_ids=(), allow_any_free=True):
        return SimpleNamespace(available=True, model_ref={"providerID": "opencode", "id": "crux-alpha-free", "variant": "high"})

    async def aclose(self):
        return None


def test_background_job_tracks_progress_and_resolved_model(tmp_path):
    async def run():
        reg = RepoRegistry(tmp_path / "repos.json")
        reg.add(RepoConfig(name="demo", path=str(tmp_path / "demo")))
        cfg = SimpleNamespace(
            orchestrator_opencode_provider="opencode",
            orchestrator_opencode_model="deepseek-v4.1-flash-free",
        )
        bridge = _ProgressBridge()
        service = OrchestratorService(cfg, policy=ModelPolicy(), registry=reg, bridge=bridge)
        backend = _backend()
        backend.announce = AsyncMock()
        session = SimpleNamespace(
            cfg=SimpleNamespace(provider="openai-compatible:deepseek-v4.1-flash-free"),
            ring=None,
            emit=AsyncMock(),
            clock=SimpleNamespace(now=lambda: 0.0),
        )
        agent = LiveAgent(session, backend, resolver=None, decider=None)
        agent._orchestrator_service = service
        res = await agent.tool_code(op="start", instruction="Hazme cambios en el repo demo", tier="high")
        assert res["ok"] is True
        job = agent._code_jobs[res["task_id"]]
        await asyncio.gather(job["task_obj"])
        assert job["progress"].startswith("Editando src/app.ts")
        assert job["model_ref"]["id"] == "crux-alpha-free"
        assert job["status"] == "completed"
        await service.aclose()

    asyncio.run(run())

"""Integration tests for the voice orchestrator in Echo's live loop.

These tests are fully offline: no real OpenCode service, git remote or TTS
server is touched.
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


async def _drain(events, count: int, timeout: float = 2.0):
    out = []
    for _ in range(count):
        out.append(await asyncio.wait_for(anext(events), timeout))
    return out


def _connected_backend(**kwargs):
    b = LocalLiveBackend(**kwargs)
    b.tts = None
    return b


def test_local_backend_routes_repo_change_to_code_tool():
    async def run():
        b = _connected_backend()
        await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events = b.events()
        await b.send_text("Hazme cambios en el repo demo: añade un botón de ajustes")
        ev = await anext(events)
        assert ev.kind == "tool_call" and ev.name == "code"
        assert ev.args["op"] == "start"
        assert "Hazme cambios en el repo demo" in ev.args["instruction"]
        assert ev.args["tier"] in ("high", "max")
        await b.send_tool_result(ev.call_id, "code", {"ok": True, "summary": "Lanzado en segundo plano.", "active_count": 1})
        said = await anext(events)
        assert said.kind == "transcript_out" and "Lanzado" in said.text
        assert (await anext(events)).kind == "turn_complete"
        await b.close()

    asyncio.run(run())


def test_local_backend_instant_commands_never_launch_code():
    async def run():
        for phrase in ("abre https://example.com", "hazme una captura de pantalla", "haz clic en el botón"):
            b = _connected_backend()
            await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
            events = b.events()
            await b.send_text(phrase)
            ev = await anext(events)
            assert ev.name != "code", phrase
            await b.close()

    asyncio.run(run())


def test_local_backend_ambient_mode_ignores_chatter():
    async def run():
        b = _connected_backend(mode="passive")
        await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events = b.events()
        await b.send_text("Ayer estuve hablando con Pedro sobre la película que vimos el sábado y me gustó mucho")
        # Ignored: no tool call, only turn_complete (or nothing).
        ev = await asyncio.wait_for(anext(events), 2.0)
        assert ev.kind == "turn_complete"
        assert b._q.empty()
        await b.close()

    asyncio.run(run())


def test_local_backend_transcription_records_and_delegates_analysis():
    async def run():
        b = _connected_backend()
        await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events = b.events()
        await b.send_text("transcribe esta conversación")
        start_evs = await _drain(events, 2)
        assert [e.kind for e in start_evs] == ["transcript_out", "turn_complete"]
        assert b.transcription.active
        await b.send_text("Hola, quedamos mañana a las diez")
        evs = await _drain(events, 2)
        assert evs[0].kind == "transcript_in" and "quedamos mañana" in evs[0].text
        assert evs[1].kind == "turn_complete"
        assert b.transcription.transcript.to_text().find("quedamos mañana") >= 0
        await b.send_text("deja de transcribir")
        code_ev = await anext(events)
        assert code_ev.kind == "tool_call" and code_ev.name == "code"
        assert code_ev.args["op"] == "start" and code_ev.args["analysis_only"] is True
        assert "quedamos mañana" in code_ev.args["instruction"]
        assert code_ev.args["context"]["kind"] == "conversation_analysis"
        assert not b.transcription.active
        await b.send_tool_result(code_ev.call_id, "code", {"ok": True, "summary": "Analizando.", "active_count": 1})
        tail = await _drain(events, 2)
        assert tail[0].kind == "transcript_out" and tail[1].kind == "turn_complete"
        await b.close()

    asyncio.run(run())


class _FakeBridge:
    def __init__(self):
        self.started = []
        self.interrupted = []
        self.block = False

    async def start_task(self, request):
        self.started.append(request)
        task = CodeTask(
            id="oc-1",
            session_id="ses_1",
            repo_name=request.repo_name,
            repo_path=request.repo_path,
            worktree=str(request.repo_path) + "-wt",
            branch=request.branch or "echo/test",
            prompt=request.prompt,
            title=request.title,
            status="running",
        )
        if self.block:
            task.status = "running"
            # Keep the task pending by storing a future marker on the test fake.
            task._block = True  # type: ignore[attr-defined]
        return task

    async def wait_task(self, task, timeout=None):
        if getattr(task, "_block", False):
            await asyncio.sleep(60)
        task.status = "completed"
        task.summary = "Botón añadido y tests en verde"
        task.preview_url = "https://preview.example.test/abc"
        task.pr_url = "https://github.com/acme/demo/pull/7"
        return task

    async def interrupt(self, session_id, *, resume=False):
        self.interrupted.append(session_id)
        return True

    async def aclose(self):
        return None


def _service(tmp_path, bridge):
    reg = RepoRegistry(tmp_path / "repos.json")
    reg.add(RepoConfig(name="demo", path=str(tmp_path / "demo"), aliases=("repo demo",)))
    cfg = SimpleNamespace(orchestrator_opencode_provider="opencode", orchestrator_opencode_model="deepseek-v4.1-flash-free")
    return OrchestratorService(cfg, policy=ModelPolicy(), registry=reg, bridge=bridge)


def _agent(tmp_path, bridge, block=False):
    bridge.block = block
    service = _service(tmp_path, bridge)
    backend = _connected_backend()
    backend.announce = AsyncMock()
    session = SimpleNamespace(
        cfg=SimpleNamespace(provider="openai-compatible:deepseek-v4.1-flash-free"),
        ring=None,
        emit=AsyncMock(),
        clock=SimpleNamespace(now=lambda: 0.0),
    )
    agent = LiveAgent(session, backend, resolver=None, decider=None)
    agent._orchestrator_service = service
    return agent, backend, service


def test_local_backend_routes_code_status_and_stop():
    async def run():
        b = _connected_backend()
        await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events = b.events()
        await b.send_text("¿Cómo va la tarea?")
        status_ev = await anext(events)
        assert status_ev.kind == "tool_call" and status_ev.name == "code"
        assert status_ev.args["op"] == "status"
        await b.send_tool_result(status_ev.call_id, "code", {"ok": True, "summary": "En marcha: code-1", "active_count": 1})
        await _drain(events, 2)
        await b.send_text("para el subagente")
        stop_ev = await anext(events)
        assert stop_ev.kind == "tool_call" and stop_ev.name == "code"
        assert stop_ev.args["op"] == "stop"
        await b.send_tool_result(stop_ev.call_id, "code", {"ok": True, "summary": "Detenida: code-1.", "active_count": 0})
        await _drain(events, 2)
        await b.close()

    asyncio.run(run())


def test_local_backend_call_mode_controls_spoken_audio():
    async def tts(text):
        return b"\x01\x00" * 10

    async def run():
        b = LocalLiveBackend(tts=tts)
        b.tts = tts
        b.call_mode = False
        await b.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events = b.events()
        await b.send_text("transcribe esta conversación")
        evs = await _drain(events, 2)
        assert [e.kind for e in evs] == ["transcript_out", "turn_complete"]
        await b.close()

        b2 = LocalLiveBackend(tts=tts, call_mode=True)
        b2.tts = tts
        await b2.connect("", [ToolSpec("operate", "", {}), ToolSpec("code", "", {})])
        events2 = b2.events()
        await b2.send_text("transcribe esta conversación")
        evs2 = await _drain(events2, 3)
        assert [e.kind for e in evs2] == ["transcript_out", "audio_out", "turn_complete"]
        await b2.close()

    asyncio.run(run())


def test_live_agent_code_job_starts_in_background_and_announces(tmp_path):
    async def run():
        bridge = _FakeBridge()
        agent, backend, _ = _agent(tmp_path, bridge)
        res = await agent.tool_code(op="start", instruction="Hazme cambios en el repo demo: añade un botón", tier="high")
        assert res["ok"] is True and res["task_id"].startswith("code-")
        assert res["branch"].startswith("echo/")
        assert res["active_count"] == 1
        job = agent._code_jobs[res["task_id"]]
        await asyncio.gather(job["task_obj"])
        assert bridge.started and bridge.started[0].model_ref == {
            "providerID": "opencode",
            "id": "deepseek-v4.1-flash-free",
            "variant": "high",
        }
        backend.announce.assert_awaited()
        announced = backend.announce.await_args.args[0]
        assert "completada" in announced and "pull/7" in announced and "preview.example.test" in announced
        status = await agent.tool_code(op="status")
        assert status["active_count"] == 0
        assert agent._code_jobs[res["task_id"]]["status"] == "completed"

    asyncio.run(run())


def test_live_agent_code_stop_interrupts_running_session(tmp_path):
    async def run():
        bridge = _FakeBridge()
        agent, backend, _ = _agent(tmp_path, bridge, block=True)
        res = await agent.tool_code(op="start", instruction="Hazme cambios en el repo demo: refactoriza todo", tier="max")
        assert res["ok"] is True
        # Let _run_code_job create the session and block in wait_task.
        for _ in range(50):
            job = agent._code_jobs[res["task_id"]]
            if job.get("session_id"):
                break
            await asyncio.sleep(0.01)
        assert job["session_id"] == "ses_1"
        stopped = await agent.tool_code(op="stop")
        assert stopped["ok"] is True
        assert bridge.interrupted == ["ses_1"]
        assert agent._code_jobs[res["task_id"]]["status"] == "interrupted"
        await asyncio.gather(job["task_obj"], return_exceptions=True)
        assert agent._code_active_jobs() == []

    asyncio.run(run())


def test_live_agent_code_without_repo_asks_for_repo(tmp_path):
    async def run():
        bridge = _FakeBridge()
        agent, backend, _ = _agent(tmp_path, bridge)
        res = await agent.tool_code(op="start", instruction="Hazme cambios en este repo", tier="high")
        assert res["ok"] is False
        assert "repo" in res["summary"].lower()
        assert bridge.started == []

    asyncio.run(run())

"""Tests for the ambient conversation transcript and background analysis."""

from __future__ import annotations

import json
from pathlib import Path

from freefall.orchestrator.transcript import (
    ConversationTranscript,
    TranscriptSegment,
    TranscriptionController,
)


def test_add_accumulates_segments_and_ignores_empty():
    transcript = ConversationTranscript(started_at=1000.0)
    first = transcript.add("Hola a todos", speaker="Ana", timestamp=1001.0)
    second = transcript.add("Buenos días", speaker="Luis", timestamp=1005.0)
    third = transcript.add("  ", speaker="Ana", timestamp=1006.0)
    fourth = transcript.add("", speaker="Ana", timestamp=1007.0)

    assert isinstance(first, TranscriptSegment)
    assert first.final is True
    assert second is not None and second.final is True
    assert third is None and fourth is None
    assert len(transcript.segments) == 2
    assert [s.text for s in transcript.segments] == ["Hola a todos", "Buenos días"]
    assert [s.speaker for s in transcript.segments] == ["Ana", "Luis"]


def test_default_speaker_and_stripping():
    transcript = ConversationTranscript()
    segment = transcript.add("  texto con espacios  ")
    assert segment is not None
    assert segment.speaker == "desconocido"
    assert segment.text == "texto con espacios"
    blank_speaker = transcript.add("otra cosa", speaker="   ")
    assert blank_speaker is not None
    assert blank_speaker.speaker == "desconocido"


def test_partial_replaced_without_duplicating():
    transcript = ConversationTranscript(started_at=100.0)
    a = transcript.add("Hola", speaker="Ana", timestamp=101.0, final=False)
    b = transcript.add("Hola, ¿qué tal", speaker="Ana", timestamp=102.0, final=False)
    c = transcript.add("Hola, ¿qué tal todos", speaker="Ana", timestamp=103.0, final=False)

    assert a is not None and b is not None and c is not None
    assert len(transcript.segments) == 1
    assert transcript.segments[0] is a
    assert b is a and c is a
    assert transcript.segments[0].text == "Hola, ¿qué tal todos"
    assert transcript.segments[0].final is False
    assert transcript.segments[0].timestamp == 103.0


def test_final_merges_pending_partial_of_same_speaker():
    transcript = ConversationTranscript(started_at=100.0)
    transcript.add("Vamos a", speaker="Ana", timestamp=101.0, final=False)
    transcript.add("Vamos a revisar", speaker="Ana", timestamp=102.0, final=False)
    final = transcript.add("Vamos a revisar el despliegue.", speaker="Ana", timestamp=104.0, final=True)

    assert final is not None
    assert len(transcript.segments) == 1
    segment = transcript.segments[0]
    assert segment.text == "Vamos a revisar el despliegue."
    assert segment.final is True
    assert segment.timestamp == 104.0

    # A second final from the same speaker is a new segment.
    transcript.add("Hecho.", speaker="Ana", timestamp=105.0, final=True)
    assert len(transcript.segments) == 2


def test_speaker_change_starts_new_segment():
    transcript = ConversationTranscript(started_at=100.0)
    transcript.add("Hola", speaker="Ana", timestamp=101.0, final=False)
    transcript.add("Hola Ana", speaker="Luis", timestamp=102.0, final=False)
    transcript.add("Hola Luis", speaker="Luis", timestamp=103.0, final=False)

    assert len(transcript.segments) == 2
    assert transcript.segments[0].speaker == "Ana"
    assert transcript.segments[0].text == "Hola"
    assert transcript.segments[0].final is False
    assert transcript.segments[1].speaker == "Luis"
    assert transcript.segments[1].text == "Hola Luis"
    assert transcript.segments[1].final is False

    # Final from a different speaker than the last partial appends a new one.
    transcript.add("Gracias", speaker="Ana", timestamp=104.0, final=True)
    assert len(transcript.segments) == 3
    assert transcript.segments[-1].speaker == "Ana"
    assert transcript.segments[-1].final is True


def test_finish_partial_all_and_by_speaker():
    transcript = ConversationTranscript(started_at=100.0)
    transcript.add("uno", speaker="Ana", timestamp=101.0, final=False)
    transcript.add("dos", speaker="Luis", timestamp=102.0, final=False)
    transcript.add("tres", speaker="Ana", timestamp=103.0, final=False)

    finalized = transcript.finish_partial(speaker="Luis")
    assert [s.text for s in finalized] == ["dos"]
    assert transcript.segments[1].final is True
    assert transcript.segments[0].final is False
    assert transcript.segments[2].final is False

    rest = transcript.finish_partial()
    assert [s.text for s in rest] == ["uno", "tres"]
    assert all(s.final for s in transcript.segments)

    # No pending partials: nothing changes.
    assert transcript.finish_partial() == []


def test_to_text_and_markdown():
    transcript = ConversationTranscript(started_at=1000.0)
    transcript.add("Hola equipo", speaker="Ana", timestamp=1005.0, final=True)
    transcript.add("Empezamos", speaker="Luis", timestamp=1062.0, final=False)
    transcript.add("  ", speaker="Luis", timestamp=1063.0, final=False)

    assert transcript.to_text() == "Ana: Hola equipo\nLuis: Empezamos"

    markdown = transcript.to_markdown()
    assert markdown.startswith("# Transcripción")
    assert "**Inicio:**" in markdown
    assert "- **Ana** (00:05): Hola equipo" in markdown
    assert "- **Luis** (01:02): Empezamos" in markdown
    assert "Segmentos:** 2" in markdown

    empty = ConversationTranscript(started_at=1000.0)
    assert empty.to_text() == ""
    assert "Sin intervenciones" in empty.to_markdown()


def test_recent_duration_clear_and_dict_roundtrip():
    transcript = ConversationTranscript(started_at=100.0)
    for i in range(5):
        transcript.add(f"frase {i}", speaker="Ana", timestamp=110.0 + i)

    assert [s.text for s in transcript.recent(2)] == ["frase 3", "frase 4"]
    assert transcript.recent(0) == []
    assert len(transcript.recent()) == 5
    assert transcript.duration() == 14.0
    assert transcript.duration(now=120.0) == 20.0
    assert transcript.duration(now=50.0) == 0.0

    data = transcript.to_dict()
    assert data["started_at"] == 100.0
    restored = ConversationTranscript.from_dict(data)
    assert restored.started_at == 100.0
    assert [s.to_dict() for s in restored.segments] == [s.to_dict() for s in transcript.segments]

    assert ConversationTranscript.from_dict({}).segments == []
    assert ConversationTranscript.from_dict({"segments": [{"text": ""}, "basura"]}).segments == []

    transcript.clear()
    assert transcript.segments == []
    assert transcript.duration(now=transcript.started_at) == 0.0


def test_timestamps_are_monotonic_and_use_wall_clock_by_default():
    transcript = ConversationTranscript(started_at=100.0)
    first = transcript.add("primero", speaker="Ana", timestamp=200.0)
    second = transcript.add("segundo", speaker="Ana", timestamp=150.0)
    assert first is not None and second is not None
    assert second.timestamp == 200.0

    # Partial replacement with an older timestamp never goes backwards either.
    third = transcript.add("tercero", speaker="Luis", timestamp=180.0, final=False)
    fourth = transcript.add("tercero bis", speaker="Luis", timestamp=120.0, final=False)
    assert third is not None and fourth is not None
    assert transcript.segments[-1].timestamp == 200.0

    before = __import__("time").time()
    default_ts = transcript.add("cuarto", speaker="Ana")
    after = __import__("time").time()
    assert default_ts is not None
    assert before - 1 <= default_ts.timestamp <= after + 1
    assert default_ts.timestamp >= transcript.segments[-2].timestamp


def test_controller_feed_inactive_and_lifecycle():
    controller = TranscriptionController()
    assert controller.active is False
    assert controller.feed("ignorado", speaker="Ana") is None
    assert controller.transcript.segments == []

    controller.start({"window": "Reunión", "repo": "freefall/Echo", "url": "https://meet.example/abc"})
    assert controller.active is True
    assert controller.transcript.active is True
    assert controller.start_context["repo"] == "freefall/Echo"
    assert controller.start_context["window"] == "Reunión"
    assert controller.start_context["url"] == "https://meet.example/abc"

    partial = controller.feed("Hola", speaker="Ana", final=False)
    assert partial is not None and partial.final is False
    assert controller.feed("Hola equipo", speaker="Ana", final=False) is partial
    controller.feed("Decidimos publicar el viernes.", speaker="Ana", final=True)
    controller.feed("Yo preparo las notas", speaker="Luis", final=False)

    markdown = controller.stop()
    assert controller.active is False
    assert controller.transcript.active is False
    assert all(s.final for s in controller.transcript.segments)
    assert "**Ana**" in markdown
    assert "Decidimos publicar el viernes." in markdown
    assert "**Luis**" in markdown
    assert controller.feed("después de parar", speaker="Ana") is None

    # A new start resets the transcript.
    controller.start()
    assert controller.transcript.segments == []
    assert controller.start_context == {}
    assert controller.active is True


def test_build_analysis_prompt_contains_sections_context_and_transcript():
    controller = TranscriptionController()
    controller.start({"title": "Sprint planning", "repo": "freefall/Echo", "url": "https://example.test/call"})
    controller.feed("Decidimos usar JSONL para guardar la transcripción.", speaker="Ana", final=True)
    controller.feed("Yo me encargo de los tests de persistencia.", speaker="Luis", final=True)
    controller.feed("¿Qué hacemos con los reintentos?", speaker="Ana", final=True)

    prompt = controller.build_analysis_prompt()
    lowered = prompt.lower()

    assert "segundo plano" in lowered
    assert "resumen ejecutivo" in lowered
    assert "decisiones" in lowered
    assert "tareas / action items" in lowered
    assert "responsable" in lowered
    assert "preguntas abiertas" in lowered
    assert "riesgos" in lowered
    assert "siguientes pasos" in lowered
    assert "no debes inventar" in lowered
    assert "Sprint planning" in prompt
    assert "freefall/Echo" in prompt
    assert "https://example.test/call" in prompt
    assert "Ana: Decidimos usar JSONL para guardar la transcripción." in prompt
    assert "Luis: Yo me encargo de los tests de persistencia." in prompt
    assert "¿Qué hacemos con los reintentos?" in prompt

    # Extra context passed at call time is included too.
    extra = controller.build_analysis_prompt({"window": "Zoom", "sala": "diseño"})
    assert "Zoom" in extra
    assert "sala: diseño" in extra

    empty = TranscriptionController().build_analysis_prompt()
    assert "(sin intervenciones)" in empty
    assert "Sin contexto adicional" in empty


def test_build_analysis_prompt_truncates_keeping_start_and_end():
    controller = TranscriptionController()
    controller.start({"title": "Larga"})
    controller.feed("PRIMERA " + ("a" * 300), speaker="Ana", final=True)
    controller.feed("MITAD " + ("b" * 300), speaker="Luis", final=True)
    controller.feed(("c" * 300) + " ULTIMA", speaker="Ana", final=True)

    full_prompt = controller.build_analysis_prompt(max_chars=10000)
    assert "MITAD" in full_prompt
    assert "PRIMERA" in full_prompt
    assert "ULTIMA" in full_prompt

    limit = 200
    prompt = controller.build_analysis_prompt(max_chars=limit)
    assert "recortada" in prompt
    assert "PRIMERA" in prompt
    assert "ULTIMA" in prompt
    assert "MITAD" not in prompt

    # The transcript block respects the configured limit.
    start = prompt.index("<<<TRANSCRIPCION\n") + len("<<<TRANSCRIPCION\n")
    end = prompt.index("\nTRANSCRIPCION>>>")
    assert len(prompt[start:end]) <= limit
    assert prompt[start:end].startswith("Ana: PRIMERA")
    assert prompt[start:end].endswith(" ULTIMA")

    # Constructor limit is used when max_chars is not passed.
    controller.max_chars = 120
    short = controller.build_analysis_prompt()
    block_start = short.index("<<<TRANSCRIPCION\n") + len("<<<TRANSCRIPCION\n")
    block_end = short.index("\nTRANSCRIPCION>>>")
    assert len(short[block_start:block_end]) <= 120
    assert "PRIMERA" in short
    assert "ULTIMA" in short

    # Tiny limits still preserve both ends and stay within the limit.
    tiny = controller.build_analysis_prompt(max_chars=10)
    block_start = tiny.index("<<<TRANSCRIPCION\n") + len("<<<TRANSCRIPCION\n")
    block_end = tiny.index("\nTRANSCRIPCION>>>")
    assert len(tiny[block_start:block_end]) <= 10
    assert tiny[block_start:block_end].startswith("A")
    assert tiny[block_start:block_end].endswith("A")

    assert controller.build_analysis_prompt(max_chars=0).split("<<<TRANSCRIPCION\n")[1].startswith("\nTRANSCRIPCION>>>")


def test_jsonl_persistence_roundtrip_and_utf8(tmp_path: Path):
    transcript = ConversationTranscript(started_at=100.0)
    transcript.add("Mañana revisamos la señalización y el diseño.", speaker="Ana", timestamp=101.0, final=True)
    transcript.add("Parcial sin terminar", speaker="Luis", timestamp=102.0, final=False)
    transcript.add("Vale, «perfecto».", speaker="Ana", timestamp=103.0, final=True)

    path = tmp_path / "sub" / "transcript.jsonl"
    saved = transcript.save_jsonl(path)
    assert saved == path
    assert path.exists()

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 3
    parsed = [json.loads(line) for line in raw_lines]
    assert parsed[0]["speaker"] == "Ana"
    assert parsed[0]["text"] == "Mañana revisamos la señalización y el diseño."
    assert parsed[1]["final"] is False
    assert "Mañana" in raw_lines[0]  # written as UTF-8, not escaped ASCII

    loaded = ConversationTranscript.load_jsonl(path)
    assert len(loaded.segments) == 3
    assert [s.to_dict() for s in loaded.segments] == [s.to_dict() for s in transcript.segments]
    assert loaded.started_at == 101.0
    assert loaded.active is False


def test_jsonl_tolerates_corrupt_lines_and_missing_file(tmp_path: Path):
    path = tmp_path / "corrupt.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"speaker": "Ana", "text": "primera", "timestamp": 10.0, "final": True}),
                "{esto no es json",
                json.dumps(["no", "es", "un", "objeto"]),
                json.dumps({"speaker": "Luis", "text": "   ", "timestamp": 11.0}),
                json.dumps({"speaker": "Luis", "text": "sin timestamp"}),
                "   ",
                json.dumps({"speaker": "", "text": "voz", "timestamp": 12.0, "final": "raro"}),
                json.dumps({"speaker": "Ana", "text": "final", "timestamp": 9.0, "final": True}),
            ]
        ),
        encoding="utf-8",
    )

    loaded = ConversationTranscript.load_jsonl(path)
    assert [s.text for s in loaded.segments] == ["primera", "sin timestamp", "voz", "final"]
    assert loaded.segments[0].speaker == "Ana"
    assert loaded.segments[1].speaker == "Luis"
    assert loaded.segments[2].speaker == "desconocido"
    assert loaded.segments[3].final is True
    # Timestamps stay non-decreasing even when the file has an older one.
    timestamps = [s.timestamp for s in loaded.segments]
    assert timestamps == sorted(timestamps)
    assert loaded.segments[-1].timestamp >= 12.0

    missing = ConversationTranscript.load_jsonl(tmp_path / "no-existe.jsonl")
    assert missing.segments == []


def test_controller_jsonl_helpers_and_analysis_request_context(tmp_path: Path):
    controller = TranscriptionController()
    controller.start({"title": "Daily", "repo": "freefall/Echo", "url": "https://example.test/daily"})
    controller.feed("Hola", speaker="Ana", final=True)
    controller.feed("Adiós", speaker="Luis", final=True)
    controller.stop()

    request = controller.analysis_request_context()
    assert request["kind"] == "conversation_analysis"
    assert request["repo"] == "freefall/Echo"
    assert request["url"] == "https://example.test/daily"
    assert request["title"] == "Daily"
    assert request["segments"] == 2
    assert request["duration"] >= 0

    bare = TranscriptionController()
    bare.start()
    bare_request = bare.analysis_request_context()
    assert bare_request["kind"] == "conversation_analysis"
    assert "repo" not in bare_request and "url" not in bare_request and "title" not in bare_request
    assert bare_request["segments"] == 0

    path = tmp_path / "controller.jsonl"
    assert controller.save_jsonl(path) == path
    loaded = TranscriptionController().load_jsonl(path)
    assert [s.text for s in loaded.segments] == ["Hola", "Adiós"]

    target = TranscriptionController()
    target.start()
    target.feed("algo")
    returned = target.load_jsonl(path)
    assert returned is target.transcript
    assert target.active is False
    assert [s.text for s in target.transcript.segments] == ["Hola", "Adiós"]

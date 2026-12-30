"""Ambient real-time conversation transcription and background analysis.

Pure standard library: the live loop, CLI and tests can import this module
without pulling optional audio/network dependencies.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SPEAKER = "desconocido"
DEFAULT_MAX_CHARS = 12000

_TRUNCATION_MARKER = "\n[... transcripción recortada ...]\n"
_SHORT_TRUNCATION_MARKER = "\n[...]\n"


def _format_offset(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def _format_started_at(timestamp: float) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp))
    except (OverflowError, OSError, ValueError):
        return str(timestamp)


def _coerce_timestamp(value: Any) -> float | None:
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ts):
        return None
    return ts


@dataclass
class TranscriptSegment:
    """One utterance (or partial utterance) in a conversation."""

    speaker: str
    text: str
    timestamp: float
    final: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "text": self.text,
            "timestamp": self.timestamp,
            "final": self.final,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        speaker = data.get("speaker")
        if not isinstance(speaker, str) or not speaker.strip():
            speaker = DEFAULT_SPEAKER
        text = data.get("text")
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        timestamp = _coerce_timestamp(data.get("timestamp"))
        if timestamp is None:
            timestamp = 0.0
        final = data.get("final", True)
        if not isinstance(final, (bool, int)):
            final = True
        return cls(
            speaker=speaker.strip(),
            text=text.strip(),
            timestamp=timestamp,
            final=bool(final),
        )


@dataclass
class ConversationTranscript:
    """Ordered transcript of a live conversation."""

    segments: list[TranscriptSegment] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    active: bool = False

    # -- building ---------------------------------------------------------

    def add(
        self,
        text: str,
        *,
        speaker: str = DEFAULT_SPEAKER,
        timestamp: float | None = None,
        final: bool = True,
    ) -> TranscriptSegment | None:
        """Add or update an utterance.

        Empty/blank text is ignored. A non-final partial replaces the last
        segment in place when that segment is also a partial from the same
        speaker (no duplicates). A final utterance finalizes that pending
        partial when the speaker matches, otherwise a new segment is appended.
        Timestamps never go backwards.
        """
        if text is None:
            return None
        cleaned = str(text).strip()
        if not cleaned:
            return None

        speaker_name = str(speaker).strip() if speaker is not None else ""
        if not speaker_name:
            speaker_name = DEFAULT_SPEAKER

        ts = time.time() if timestamp is None else _coerce_timestamp(timestamp)
        if ts is None:
            ts = time.time()
        if self.segments and ts < self.segments[-1].timestamp:
            ts = self.segments[-1].timestamp

        last = self.segments[-1] if self.segments else None
        if last is not None and not last.final and last.speaker == speaker_name:
            last.text = cleaned
            last.timestamp = ts
            last.final = bool(final)
            return last

        segment = TranscriptSegment(
            speaker=speaker_name,
            text=cleaned,
            timestamp=ts,
            final=bool(final),
        )
        self.segments.append(segment)
        return segment

    def finish_partial(self, speaker: str | None = None) -> list[TranscriptSegment]:
        """Mark pending partials as final (all, or only one speaker's)."""
        finalized: list[TranscriptSegment] = []
        for segment in self.segments:
            if segment.final:
                continue
            if speaker is not None and segment.speaker != speaker:
                continue
            segment.final = True
            finalized.append(segment)
        return finalized

    # -- views ------------------------------------------------------------

    def _visible_segments(self) -> list[TranscriptSegment]:
        return [seg for seg in self.segments if seg.text.strip()]

    def to_text(self) -> str:
        """Plain text: one `speaker: text` line per non-empty segment."""
        return "\n".join(
            f"{seg.speaker}: {seg.text}" for seg in self._visible_segments()
        )

    def to_markdown(self) -> str:
        """Readable Markdown transcript with start time and offsets."""
        visible = self._visible_segments()
        lines = [
            "# Transcripción de la conversación",
            "",
            f"- **Inicio:** {_format_started_at(self.started_at)}",
            f"- **Duración:** {_format_offset(self.duration())}",
            f"- **Segmentos:** {len(visible)}",
            "",
        ]
        if not visible:
            lines.append("_Sin intervenciones._")
            return "\n".join(lines)
        for seg in visible:
            offset = max(0.0, seg.timestamp - self.started_at)
            lines.append(
                f"- **{seg.speaker}** ({_format_offset(offset)}): {seg.text}"
            )
        return "\n".join(lines)

    def recent(self, n: int = 10) -> list[TranscriptSegment]:
        """Return the last `n` non-empty segments (oldest first)."""
        if n <= 0:
            return []
        visible = self._visible_segments()
        return list(visible[-int(n):])

    def duration(self, now: float | None = None) -> float:
        """Seconds since `started_at`.

        Active transcripts measure up to `now` (or the current time); stopped
        transcripts measure up to their last segment.
        """
        if now is not None:
            end = float(now)
        elif self.active:
            end = time.time()
        elif self.segments:
            end = self.segments[-1].timestamp
        else:
            end = self.started_at
        return max(0.0, end - self.started_at)

    def clear(self) -> None:
        self.segments.clear()
        self.started_at = time.time()

    # -- serialization ----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "active": self.active,
            "segments": [seg.to_dict() for seg in self.segments],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ConversationTranscript":
        if not isinstance(data, dict):
            return cls()
        started_at = _coerce_timestamp(data.get("started_at"))
        if started_at is None:
            started_at = time.time()
        transcript = cls(started_at=started_at, active=bool(data.get("active", False)))
        raw_segments = data.get("segments")
        if not isinstance(raw_segments, list):
            return transcript
        for item in raw_segments:
            if isinstance(item, TranscriptSegment):
                segment = TranscriptSegment(
                    item.speaker, item.text, item.timestamp, item.final
                )
            elif isinstance(item, dict):
                segment = TranscriptSegment.from_dict(item)
            else:
                continue
            if not segment.text.strip():
                continue
            segment.text = segment.text.strip()
            if transcript.segments and segment.timestamp < transcript.segments[-1].timestamp:
                segment.timestamp = transcript.segments[-1].timestamp
            transcript.segments.append(segment)
        return transcript

    def save_jsonl(self, path: str | Path) -> Path:
        """Write one UTF-8 JSON object per segment."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for seg in self.segments:
                handle.write(json.dumps(seg.to_dict(), ensure_ascii=False) + "\n")
        return target

    @classmethod
    def load_jsonl(cls, path: str | Path) -> "ConversationTranscript":
        """Read a JSONL transcript, skipping blank or corrupt lines."""
        source = Path(path)
        segments: list[TranscriptSegment] = []
        last_ts: float | None = None
        if source.exists():
            with source.open("r", encoding="utf-8", errors="replace") as handle:
                for raw in handle:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    if not isinstance(obj, dict):
                        continue
                    text = obj.get("text")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    speaker = obj.get("speaker", DEFAULT_SPEAKER)
                    if not isinstance(speaker, str) or not speaker.strip():
                        speaker = DEFAULT_SPEAKER
                    ts = _coerce_timestamp(obj.get("timestamp"))
                    if ts is None:
                        ts = last_ts if last_ts is not None else time.time()
                    if last_ts is not None and ts < last_ts:
                        ts = last_ts
                    final_raw = obj.get("final", True)
                    final = bool(final_raw) if isinstance(final_raw, (bool, int)) else True
                    segments.append(
                        TranscriptSegment(
                            speaker=speaker.strip(),
                            text=text.strip(),
                            timestamp=ts,
                            final=final,
                        )
                    )
                    last_ts = ts
        started_at = segments[0].timestamp if segments else time.time()
        return cls(segments=segments, started_at=started_at, active=False)


class TranscriptionController:
    """Starts/stops ambient transcription and builds background analysis jobs."""

    def __init__(self, max_chars: int = DEFAULT_MAX_CHARS) -> None:
        self.transcript = ConversationTranscript(active=False)
        self.active = False
        self.start_context: dict[str, Any] = {}
        self.max_chars = int(max_chars)

    # -- lifecycle --------------------------------------------------------

    def start(self, context: dict[str, Any] | None = None) -> None:
        self.start_context = {
            key: value
            for key, value in (context or {}).items()
            if value is not None
        }
        self.transcript = ConversationTranscript(started_at=time.time(), active=True)
        self.active = True

    def stop(self) -> str:
        self.transcript.finish_partial()
        self.transcript.active = False
        self.active = False
        return self.transcript.to_markdown()

    def feed(
        self,
        text: str,
        *,
        speaker: str = DEFAULT_SPEAKER,
        timestamp: float | None = None,
        final: bool = True,
    ) -> TranscriptSegment | None:
        if not self.active or not self.transcript.active:
            return None
        return self.transcript.add(
            text,
            speaker=speaker,
            timestamp=timestamp,
            final=final,
        )

    # -- background analysis ---------------------------------------------

    def _merged_context(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        merged = dict(self.start_context)
        if context:
            merged.update({k: v for k, v in context.items() if v is not None})
        return merged

    @staticmethod
    def _truncate_text(text: str, max_chars: int) -> str:
        """Trim `text` to `max_chars`, keeping the start and the end."""
        limit = int(max_chars)
        if limit <= 0:
            return ""
        if len(text) <= limit:
            return text
        for marker in (_TRUNCATION_MARKER, _SHORT_TRUNCATION_MARKER):
            if limit >= len(marker) + 2:
                remaining = limit - len(marker)
                head = remaining // 2
                tail = remaining - head
                return text[:head] + marker + text[len(text) - tail:]
        head = limit // 2
        tail = limit - head
        end = text[len(text) - tail:] if tail > 0 else ""
        return text[:head] + end

    def build_analysis_prompt(
        self,
        context: dict[str, Any] | None = None,
        max_chars: int | None = None,
    ) -> str:
        """Prompt (in Spanish) for a background OpenCode/analyst subagent."""
        limit = self.max_chars if max_chars is None else int(max_chars)
        merged = self._merged_context(context)

        context_lines: list[str] = []
        labels = (
            ("title", "Título"),
            ("repo", "Repositorio"),
            ("url", "URL"),
            ("window", "Ventana"),
        )
        used: set[str] = set()
        for key, label in labels:
            value = merged.get(key)
            if value not in (None, ""):
                context_lines.append(f"- {label}: {value}")
                used.add(key)
        for key in sorted(merged):
            if key in used:
                continue
            value = merged[key]
            if value in (None, ""):
                continue
            context_lines.append(f"- {key}: {value}")
        if not context_lines:
            context_lines.append("- Sin contexto adicional.")

        raw_transcript = self.transcript.to_text() or "(sin intervenciones)"
        transcript_text = self._truncate_text(raw_transcript, limit)

        lines = [
            "Eres un analista que prepara, en segundo plano, el análisis de una conversación transcrita en tiempo real.",
            "",
            "El análisis se ejecuta en segundo plano: no interrumpas la conversación ni pidas confirmación; entrega el informe completo cuando termines.",
            "",
            "## Contexto",
            *context_lines,
            f"- Inicio: {_format_started_at(self.transcript.started_at)}",
            f"- Duración: {_format_offset(self.transcript.duration())}",
            f"- Segmentos: {len(self.transcript.segments)}",
            "",
            "## Transcripción",
            "<<<TRANSCRIPCION",
            transcript_text,
            "TRANSCRIPCION>>>",
            "",
            "## Encargo",
            "Analiza la conversación y responde en español, en Markdown, con estas secciones:",
            "",
            "1. **Resumen ejecutivo**: ideas principales y resultado de la conversación.",
            "2. **Decisiones**: lo que se ha decidido explícitamente.",
            "3. **Tareas / action items**: cada tarea con su responsable si se deduce de la conversación y, si aparece, el plazo.",
            "4. **Preguntas abiertas**: dudas sin resolver o temas pendientes de aclarar.",
            "5. **Riesgos**: bloqueos, dependencias o riesgos mencionados o razonablemente implícitos.",
            "6. **Siguientes pasos**: próximas acciones concretas.",
            "",
            "Reglas:",
            "- No debes inventar datos, nombres, fechas, responsables ni acuerdos: básate solo en la transcripción y el contexto.",
            "- Si una sección no tiene información, escribe «Ninguna» o explica brevemente por qué.",
            "- Marca como inferencia cualquier responsable o plazo que deduzcas en lugar de leerlo literalmente.",
        ]
        return "\n".join(lines)

    def analysis_request_context(self) -> dict[str, Any]:
        """Compact descriptor for the background job that runs the analysis."""
        merged = self._merged_context(None)
        request: dict[str, Any] = {"kind": "conversation_analysis"}
        for key in ("repo", "url", "title"):
            value = merged.get(key)
            if value not in (None, ""):
                request[key] = value
        request["duration"] = round(self.transcript.duration(), 2)
        request["segments"] = len(self.transcript.segments)
        return request

    # -- persistence helpers ---------------------------------------------

    def save_jsonl(self, path: str | Path) -> Path:
        return self.transcript.save_jsonl(path)

    def load_jsonl(self, path: str | Path) -> ConversationTranscript:
        transcript = ConversationTranscript.load_jsonl(path)
        self.transcript = transcript
        self.active = False
        return transcript


__all__ = [
    "ConversationTranscript",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_SPEAKER",
    "TranscriptSegment",
    "TranscriptionController",
]

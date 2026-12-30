"""Async bridge from Echo's voice orchestrator to a local OpenCode V2 service.

This module owns the "background code task" surface of the orchestrator:

* discover the local OpenCode service (`service.json`),
* prepare a dedicated git worktree + branch for a task,
* store screenshot/image attachments in a task context directory,
* build a self-contained prompt for the OpenCode agent,
* create a session, send the prompt, wait for completion and extract the
  final summary plus preview/PR URLs.

Only `httpx` (already a project dependency) is required.  The bridge never
holds global per-task state: several `CodeTask` objects can run concurrently
as long as each task has its own worktree/branch/session.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
import re
import shutil
import subprocess
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Iterable, Sequence
from urllib.parse import quote, unquote_to_bytes

import httpx


# ---------------------------------------------------------------------------
# Errors and endpoint discovery
# ---------------------------------------------------------------------------


class OpenCodeError(RuntimeError):
    """Error talking to OpenCode or preparing/running a code task."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        # Convenience alias; some callers/tests read `status_code`.
        self.status_code = status


@dataclass
class OpenCodeEndpoint:
    """Resolved connection data for a local OpenCode V2 service."""

    base_url: str
    password: str | None = None
    pid: int | None = None
    version: str | None = None

    @property
    def url(self) -> str:
        """Alias for callers that name the field `url`."""
        return self.base_url


@dataclass(frozen=True)
class ModelResolution:
    """Result of resolving a preferred model against the live OpenCode catalog."""

    model_ref: dict[str, Any]
    model_name: str = ""
    model_id: str = ""
    provider_id: str = ""
    variant: str | None = None
    fallback: bool = False
    reason: str = ""
    available: bool = True


_DEFAULT_SERVICE_REL = Path(".local") / "state" / "opencode" / "service.json"


def _normalize_base_url(url: str) -> str:
    return url.strip().rstrip("/")


def discover_service(paths: Sequence[Path] | None = None) -> OpenCodeEndpoint | None:
    """Read an OpenCode `service.json` registration file.

    If *paths* is `None`, `OPENCODE_SERVICE_JSON` overrides the default
    `~/.local/state/opencode/service.json`.  Missing or corrupt files are
    tolerated and yield `None`; when several paths are given the first valid
    registration wins.
    """

    if paths is None:
        env_path = os.environ.get("OPENCODE_SERVICE_JSON", "").strip()
        candidates: Sequence[Path] = (
            [Path(env_path).expanduser()]
            if env_path
            else [Path.home() / _DEFAULT_SERVICE_REL]
        )
    else:
        candidates = list(paths)

    for candidate in candidates:
        try:
            raw = Path(candidate).expanduser().read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue

        url = data.get("url")
        if not isinstance(url, str) or not url.strip():
            # Tolerate the hostname/port registration variant used by the CLI.
            hostname = data.get("hostname")
            port = data.get("port")
            if (
                isinstance(hostname, str)
                and hostname.strip()
                and isinstance(port, (int, str))
                and str(port).strip().isdigit()
            ):
                host = hostname.strip()
                if host in ("0.0.0.0", "localhost", "[::1]", "::1", "::"):
                    host = "127.0.0.1"
                url = f"http://{host}:{int(port)}"
            else:
                continue
        if not isinstance(url, str):
            continue
        base_url = _normalize_base_url(url)
        if not base_url.lower().startswith(("http://", "https://")):
            continue

        password_raw = data.get("password")
        password: str | None = None
        if password_raw is not None and str(password_raw) != "":
            password = str(password_raw)

        pid_raw = data.get("pid")
        pid: int | None = None
        if isinstance(pid_raw, bool):
            pid = None
        elif isinstance(pid_raw, int):
            pid = pid_raw
        elif isinstance(pid_raw, str) and pid_raw.strip().isdigit():
            pid = int(pid_raw.strip())

        version_raw = data.get("version")
        version = str(version_raw) if version_raw is not None and str(version_raw) != "" else None

        return OpenCodeEndpoint(
            base_url=base_url,
            password=password,
            pid=pid,
            version=version,
        )
    return None


# ---------------------------------------------------------------------------
# Task dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CodeTaskRequest:
    """Everything the orchestrator knows when it asks for a code task."""

    prompt: str
    repo_path: str
    repo_name: str = ""
    title: str = ""
    base_branch: str | None = None
    branch: str | None = None
    agent: str | None = None
    model_ref: dict[str, Any] | None = None
    context: dict[str, Any] = field(default_factory=dict)
    images: list[dict[str, Any]] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    tier: str = "high"
    worktree_root: str | None = None


@dataclass
class CodeTask:
    """State of one background coding task."""

    id: str
    session_id: str
    repo_name: str
    repo_path: str
    worktree: str
    branch: str
    prompt: str
    title: str
    status: str = "queued"
    created_at: str = ""
    updated_at: str = ""
    summary: str = ""
    last_message: str = ""
    preview_url: str | None = None
    pr_url: str | None = None
    error: str = ""
    context_files: list[str] = field(default_factory=list)
    raw_messages: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        now = _now_iso()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = self.created_at


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slugify(text: str, *, max_len: int = 48) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    return slug or "task"


def _branch_slug(branch: str) -> str:
    slug = branch.strip().replace("\\", "-").replace("/", "-")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-.")
    return slug.lower() or "branch"


def _sanitize_filename(name: str, default: str = "archivo") -> str:
    base = (name or "").replace("\\", "/").split("/")[-1].strip()
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    base = base.strip("._")
    if not base or base in (".", ".."):
        base = default
    return base[:140]


def _sanitize_component(value: str, default: str = "task") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "").strip()).strip(".-")
    return cleaned or default


def _unique_path(directory: Path, filename: str) -> Path:
    target = directory / filename
    if not target.exists():
        return target
    stem = target.stem
    suffix = target.suffix
    for index in range(2, 10_000):
        candidate = directory / f"{stem}-{index}{suffix}"
        if not candidate.exists():
            return candidate
    # Practically unreachable; fall back to a random suffix.
    return directory / f"{stem}-{uuid.uuid4().hex[:8]}{suffix}"


_MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/svg+xml": ".svg",
}


def _decode_data_url(data_url: str) -> tuple[bytes, str | None]:
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        raise OpenCodeError("data_url de imagen inválida: debe empezar por 'data:'")
    header, sep, payload = data_url[5:].partition(",")
    if not sep:
        raise OpenCodeError("data_url de imagen inválida: falta la coma que separa cabecera y datos")
    meta = header.split(";")
    mime = meta[0].strip().lower() or None
    is_base64 = any(part.strip().lower() == "base64" for part in meta[1:])
    if is_base64:
        cleaned = "".join(payload.split())
        if not cleaned:
            raise OpenCodeError("data_url de imagen inválida: payload base64 vacío")
        padding = (-len(cleaned)) % 4
        try:
            raw = base64.b64decode(cleaned + "=" * padding, validate=True)
        except Exception as exc:  # binascii.Error, ValueError
            raise OpenCodeError(f"data_url de imagen inválida: base64 corrupto ({exc})") from exc
    else:
        raw = unquote_to_bytes(payload)
    if not raw:
        raise OpenCodeError("data_url de imagen inválida: contenido vacío")
    return raw, mime


def _decode_images_item(item: dict[str, Any], index: int) -> tuple[bytes | None, str, str | None, Path | None]:
    """Validate one image descriptor.

    Returns `(bytes, name, mime, existing_path)`.  For `path` items bytes is
    `None` and `existing_path` points to the source file (it is not copied).
    """

    if not isinstance(item, dict):
        raise OpenCodeError(f"Imagen #{index} inválida: se esperaba un objeto/dict")

    raw_name = item.get("name")
    raw_bytes = item.get("bytes")
    data_url = item.get("data_url")
    raw_path = item.get("path")

    if raw_bytes is not None:
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            raise OpenCodeError(f"Imagen #{index} inválida: 'bytes' debe ser bytes")
        data = bytes(raw_bytes)
        if not data:
            raise OpenCodeError(f"Imagen #{index} inválida: 'bytes' vacío")
        name = _sanitize_filename(str(raw_name) if raw_name else f"imagen-{index + 1}.png", f"imagen-{index + 1}.png")
        return data, name, None, None

    if data_url is not None:
        data, mime = _decode_data_url(data_url if isinstance(data_url, str) else "")
        name = _sanitize_filename(str(raw_name) if raw_name else f"imagen-{index + 1}", f"imagen-{index + 1}")
        if mime and not Path(name).suffix and mime in _MIME_EXTENSIONS:
            name += _MIME_EXTENSIONS[mime]
        return data, name, mime, None

    if raw_path is not None:
        if not isinstance(raw_path, (str, os.PathLike)):
            raise OpenCodeError(f"Imagen #{index} inválida: 'path' debe ser una ruta")
        src = Path(raw_path).expanduser()
        if not src.is_file():
            raise OpenCodeError(f"Imagen #{index} inválida: no existe el fichero {src}")
        name = _sanitize_filename(str(raw_name) if raw_name else src.name, src.name or f"imagen-{index + 1}")
        return None, name, None, src

    raise OpenCodeError(
        f"Imagen #{index} inválida: falta 'bytes', 'data_url' o 'path'"
    )


# ---------------------------------------------------------------------------
# Message / SSE parsing
# ---------------------------------------------------------------------------


_URL_RE = re.compile(r'https?://[^\s<>"\'`()\[\]{}]+', re.IGNORECASE)
_PR_PATH_RE = re.compile(
    r"/(?:pull|pull-requests?|merge_requests?|merge-requests?|pr)/\d+",
    re.IGNORECASE,
)
_PR_HOST_RE = re.compile(r"(?:github\.|gitlab\.|bitbucket\.|codeberg\.|gitea\.)", re.IGNORECASE)
_PREVIEW_KEYWORDS = (
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "[::1]",
    "preview",
    "opencode",
    "dokploy",
    "ngrok",
    "trycloudflare",
    "loca.lt",
)
_SUMMARY_LIMIT = 1200

_COMPLETED_STATUS = {"completed", "complete", "done", "finished", "succeeded", "success", "idle"}
_FAILED_STATUS = {"failed", "failure", "error", "errored"}
_INTERRUPTED_STATUS = {"interrupted", "aborted", "cancelled", "canceled", "stopped"}


def _message_info(msg: dict[str, Any]) -> dict[str, Any]:
    info = msg.get("info")
    return info if isinstance(info, dict) else {}


def _is_synthetic_message(msg: dict[str, Any]) -> bool:
    if not isinstance(msg, dict):
        return False
    info = _message_info(msg)
    for source in (info, msg):
        for key in ("role", "type"):
            value = source.get(key)
            if isinstance(value, str) and value.strip().lower() == "synthetic":
                return True
    return False


def _message_role(msg: dict[str, Any]) -> str:
    if _is_synthetic_message(msg):
        return "synthetic"
    info = _message_info(msg)
    for source in (info, msg):
        for key in ("role", "type"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    return "assistant"


def _message_parts(msg: dict[str, Any]) -> list[dict[str, Any]]:
    info = _message_info(msg)
    for source in (msg, info):
        for key in ("parts", "content"):
            value = source.get(key)
            if isinstance(value, list):
                return [part for part in value if isinstance(part, dict)]
    return []


def _message_text(msg: dict[str, Any]) -> str:
    if not isinstance(msg, dict):
        return ""
    info = _message_info(msg)
    parts = _message_parts(msg)
    texts: list[str] = []
    for part in parts:
        part_type = part.get("type")
        if part_type not in (None, "text", "output_text"):
            continue
        value = part.get("text")
        if not isinstance(value, str):
            value = part.get("content")
        if isinstance(value, str) and value:
            texts.append(value)
    if texts:
        return "\n".join(texts).strip()

    for source in (msg, info):
        content = source.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        text = source.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    return ""


def _clean_url(url: str) -> str:
    return url.rstrip(".,;:!?*_")


def _is_pr_url(url: str) -> bool:
    low = url.lower()
    if _PR_PATH_RE.search(low):
        return True
    if "/pull/" in low and _PR_HOST_RE.search(low):
        return True
    return False


def _is_preview_url(url: str) -> bool:
    if _is_pr_url(url):
        return False
    low = url.lower()
    return any(keyword in low for keyword in _PREVIEW_KEYWORDS)


def _truncate_summary(text: str, limit: int = _SUMMARY_LIMIT) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def parse_messages_summary(
    messages: Sequence[dict[str, Any]],
) -> tuple[str, str, str | None, str | None]:
    """Extract `(last_message, summary, preview_url, pr_url)` from messages.

    Supports both V2 shapes (`{"info": {"role": ...}, "parts": [...]}` /
    `{"type": "assistant", "content": [...]}`) and simple
    `{"role": "assistant", "content": "..."}` dictionaries.  Internal
    `synthetic` prompts are ignored for last_message, summary and URLs.
    """

    last_assistant = ""
    last_non_synthetic = ""
    assistant_texts: list[str] = []
    all_texts: list[str] = []

    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        if _is_synthetic_message(msg):
            continue
        role = _message_role(msg)
        text = _message_text(msg)
        if not text:
            continue
        all_texts.append(text)
        last_non_synthetic = text
        if role == "assistant":
            assistant_texts.append(text)
            last_assistant = text

    last_message = last_assistant or last_non_synthetic
    summary_source = assistant_texts[-1] if assistant_texts else last_message
    summary = _truncate_summary(summary_source)

    scan_texts = assistant_texts or all_texts
    urls: list[str] = []
    for text in scan_texts:
        for match in _URL_RE.finditer(text):
            url = _clean_url(match.group(0))
            if url and url not in urls:
                urls.append(url)

    pr_url: str | None = None
    preview_url: str | None = None
    for url in urls:
        if _is_pr_url(url):
            pr_url = url
        elif _is_preview_url(url):
            preview_url = url

    return last_message, summary, preview_url, pr_url


def _stringify_error(error: Any) -> str:
    if error is None or error is False:
        return ""
    if isinstance(error, str):
        return error.strip()
    if isinstance(error, dict):
        message = error.get("message")
        data = error.get("data")
        if not message and isinstance(data, dict):
            message = data.get("message")
        if isinstance(message, str) and message.strip():
            label = error.get("name") or error.get("type") or error.get("code")
            if isinstance(label, str) and label.strip() and label.strip().lower() not in message.lower():
                return f"{label.strip()}: {message.strip()}"
            return message.strip()
        for key in ("name", "type", "code", "detail", "reason"):
            value = error.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        try:
            return json.dumps(error, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(error)
    return str(error).strip()


def _extract_message_error(msg: dict[str, Any]) -> str:
    info = _message_info(msg)
    for source in (msg, info):
        for key in ("error", "failure"):
            if key in source:
                text = _stringify_error(source.get(key))
                if text:
                    return text
    for part in reversed(_message_parts(msg)):
        if part.get("type") == "step-finish":
            reason = part.get("reason") or part.get("finish")
            if isinstance(reason, str) and reason.lower() in ("error", "failed", "failure"):
                text = _stringify_error(part.get("error"))
                if text:
                    return text
    return ""


def _classify_messages(
    messages: Sequence[dict[str, Any]], *, assume_done: bool = False
) -> tuple[str, str]:
    """Return `(status, error)` where status is terminal or `"running"`."""

    all_messages = [m for m in (messages or []) if isinstance(m, dict)]
    assistant = [
        m
        for m in all_messages
        if not _is_synthetic_message(m) and _message_role(m) == "assistant"
    ]
    if assistant:
        candidates = assistant
    else:
        candidates = [m for m in all_messages if not _is_synthetic_message(m)]
    if not candidates:
        return ("completed" if assume_done else "running", "")

    last = candidates[-1]
    info = _message_info(last)

    error = _extract_message_error(last)
    if error:
        return "failed", error

    # Explicit status/state field on the message or its info block.
    for source in (last, info):
        for key in ("status", "state", "phase"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                lowered = value.strip().lower()
                if lowered in _FAILED_STATUS:
                    return "failed", _message_text(last) or f"La tarea falló (estado: {lowered})"
                if lowered in _INTERRUPTED_STATUS:
                    return "interrupted", ""
                if lowered in _COMPLETED_STATUS:
                    return "completed", ""

    # finish / stop reason
    for source in (last, info):
        for key in ("finish", "finishReason", "finish_reason", "stopReason"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                lowered = value.strip().lower()
                if lowered in _FAILED_STATUS:
                    return "failed", _message_text(last) or f"La tarea falló (finish: {lowered})"
                if lowered in _INTERRUPTED_STATUS:
                    return "interrupted", ""
                if lowered in {"tool-calls", "tool_calls", "tool-call", "tool_call"}:
                    return "running", ""
                if lowered in {"stop", "end_turn", "end-turn", "length", "completed", "complete"}:
                    return "completed", ""

    # OpenCode parts: a final step-finish with reason stop/error/aborted.
    for part in reversed(_message_parts(last)):
        if part.get("type") != "step-finish":
            continue
        reason = part.get("reason") or part.get("finish")
        if not isinstance(reason, str):
            continue
        lowered = reason.strip().lower()
        if lowered in _FAILED_STATUS:
            return "failed", _stringify_error(part.get("error")) or _message_text(last) or "La tarea falló"
        if lowered in _INTERRUPTED_STATUS:
            return "interrupted", ""
        if lowered in {"stop", "end_turn", "end-turn", "length", "completed", "complete"}:
            return "completed", ""
        if lowered in {"tool-calls", "tool_calls", "tool-call", "tool_call"}:
            # More steps may follow; not a terminal signal.
            break

    # Timestamps / boolean completion flags.
    for source in (last, info):
        if source.get("done") is True or source.get("completed") is True:
            return "completed", ""
        if source.get("done") is False or source.get("completed") is False:
            return "running", ""
        timestamp = source.get("time")
        if isinstance(timestamp, dict):
            if timestamp.get("completed") or timestamp.get("finished"):
                return "completed", ""
        finished_at = source.get("completedAt") or source.get("finishedAt")
        if finished_at:
            return "completed", ""

    if assume_done:
        return "completed", ""
    return "running", ""


def parse_sse_events(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Parse SSE text lines into decoded JSON event dictionaries.

    Handles `data:` payloads spread over multiple lines, comment/heartbeat
    lines (`: ...`), blank-line event boundaries, `[DONE]` and invalid JSON
    (ignored).  Non-object JSON payloads are wrapped as `{"data": payload}`.
    This is the testable parser used by :meth:`OpenCodeBridge.subscribe_events`.
    """

    events: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def flush() -> None:
        nonlocal data_lines
        if not data_lines:
            return
        raw = "\n".join(data_lines).strip()
        data_lines = []
        if not raw or raw == "[DONE]":
            return
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            return
        if isinstance(payload, dict):
            events.append(payload)
        else:
            events.append({"data": payload})

    for raw_line in lines:
        if raw_line is None:
            continue
        line = str(raw_line).rstrip("\r\n")
        if line == "":
            flush()
            continue
        if line.startswith(":"):
            continue
        if ":" in line:
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "data":
                data_lines.append(value)
        elif line == "data":
            data_lines.append("")

    flush()
    return events


# ---------------------------------------------------------------------------
# Prompt builder helpers
# ---------------------------------------------------------------------------


def _command_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " && ".join(str(item).strip() for item in value if str(item).strip())
    return ""


def _extract_project_commands(context: dict[str, Any]) -> dict[str, str]:
    commands: dict[str, str] = {}
    raw = context.get("commands")
    if isinstance(raw, dict):
        for key in ("test", "build", "preview", "deploy"):
            value = _command_value(raw.get(key))
            if value:
                commands[key] = value
    elif isinstance(raw, (list, tuple)):
        joined = _command_value(raw)
        if joined:
            commands["commands"] = joined
    for key in ("test", "build", "preview", "deploy"):
        for candidate_key in (f"{key}_command", key):
            value = _command_value(context.get(candidate_key))
            if value and not isinstance(context.get(candidate_key), bool):
                commands[key] = value
                break
    return commands


def _format_context_value(value: Any) -> str:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return str(value)
    if isinstance(value, Path):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _dedupe_strings(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


# ---------------------------------------------------------------------------
# Model catalog helpers
# ---------------------------------------------------------------------------

_VARIANT_PREFERENCES: dict[str, tuple[str, ...]] = {
    "low": ("low", "minimal", "none", "medium", "high", "xhigh", "max"),
    "high": ("high", "medium", "low", "xhigh", "max", "minimal", "none"),
    "max": ("max", "xhigh", "high", "medium", "low", "minimal", "none"),
}


def _model_provider(model: dict[str, Any], default: str = "") -> str:
    if isinstance(model, dict):
        for key in ("providerID", "provider"):
            value = model.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return str(default or "").strip()


def _model_id(model: dict[str, Any]) -> str:
    if isinstance(model, dict):
        for key in ("id", "modelID"):
            value = model.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _iter_model_costs(model: dict[str, Any]) -> list[dict[str, Any]]:
    raw = model.get("cost") if isinstance(model, dict) else None
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list):
        return [entry for entry in raw if isinstance(entry, dict)]
    return []


def _cost_is_positive(value: Any) -> bool:
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return False


def _model_has_positive_cost(model: dict[str, Any]) -> bool:
    for entry in _iter_model_costs(model):
        for key in ("input", "output"):
            if _cost_is_positive(entry.get(key)):
                return True
        cache = entry.get("cache")
        if isinstance(cache, dict):
            for key in ("read", "write"):
                if _cost_is_positive(cache.get(key)):
                    return True
    return False


def _model_costs_are_zero(model: dict[str, Any]) -> bool:
    entries = _iter_model_costs(model)
    if not entries:
        return False
    return not _model_has_positive_cost(model)


def _is_allowed_model(model: Any, *, provider: str | None = None) -> bool:
    """True when the model is not ``opencode-go`` and has no positive cost."""

    if not isinstance(model, dict):
        return False
    prov = _model_provider(model, provider or "").lower()
    if prov == "opencode-go":
        return False
    if _model_has_positive_cost(model):
        return False
    return True


def _is_free_model(model: Any, *, provider: str | None = None) -> bool:
    """Detect free models: non-``opencode-go`` with zero cost or a ``free`` id."""

    if not _is_allowed_model(model, provider=provider):
        return False
    assert isinstance(model, dict)
    if _model_costs_are_zero(model):
        return True
    model_id = _model_id(model).lower()
    return model_id.endswith("-free") or "free" in model_id


def _model_variant_ids(model: dict[str, Any]) -> list[str]:
    raw = model.get("variants") if isinstance(model, dict) else None
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = list(raw.keys())
    else:
        items = []
    result: list[str] = []
    for item in items:
        if isinstance(item, dict):
            value = item.get("id") or item.get("name")
        else:
            value = item
        if isinstance(value, str) and value.strip():
            result.append(value.strip())
    return result


def _choose_variant(model: dict[str, Any], requested: str | None) -> str | None:
    available = _model_variant_ids(model)
    if not available:
        return None
    if not requested:
        return None
    if requested in available:
        return requested
    lower_map = {variant.lower(): variant for variant in available}
    lowered = requested.lower()
    if lowered in lower_map:
        return lower_map[lowered]
    order = _VARIANT_PREFERENCES.get(lowered, _VARIANT_PREFERENCES["high"])
    for candidate in order:
        if candidate in lower_map:
            return lower_map[candidate]
    return available[0]


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------


class OpenCodeBridge:
    """Async client + worktree/context/prompt orchestration for OpenCode V2."""

    DEFAULT_WAIT_TIMEOUT = 1800.0

    def __init__(
        self,
        endpoint: OpenCodeEndpoint | None = None,
        *,
        worktree_root: str | Path | None = None,
        context_root: str | Path | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        resolved = endpoint if endpoint is not None else discover_service()
        if resolved is not None:
            resolved = OpenCodeEndpoint(
                base_url=_normalize_base_url(resolved.base_url),
                password=resolved.password,
                pid=resolved.pid,
                version=resolved.version,
            )
        self.endpoint: OpenCodeEndpoint | None = resolved
        self.worktree_root: Path | None = Path(worktree_root).expanduser() if worktree_root else None
        self.context_root: Path | None = Path(context_root).expanduser() if context_root else None
        self.timeout = float(timeout)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._server_info: dict[str, Any] = {}
        if resolved is not None:
            self._client = self._make_client(resolved)

    def _make_client(self, endpoint: OpenCodeEndpoint) -> httpx.AsyncClient:
        auth = (
            httpx.BasicAuth("opencode", endpoint.password)
            if endpoint.password
            else None
        )
        kwargs: dict[str, Any] = {
            "base_url": endpoint.base_url,
            "auth": auth,
            "timeout": self.timeout,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    @property
    def client(self) -> httpx.AsyncClient | None:
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def __aenter__(self) -> "OpenCodeBridge":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self.endpoint is None:
            raise OpenCodeError(
                "Servicio local de OpenCode no disponible: no se encontró service.json "
                "(~/.local/state/opencode/service.json o OPENCODE_SERVICE_JSON). "
                "Arranca OpenCode o define OPENCODE_SERVICE_JSON."
            )
        if self._client is None:
            self._client = self._make_client(self.endpoint)
        return self._client

    # -- HTTP plumbing -----------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: Any = None,
        timeout: Any = None,
    ) -> httpx.Response:
        client = self._ensure_client()
        request_kwargs: dict[str, Any] = {}
        if json_body is not None:
            request_kwargs["json"] = json_body
        if params is not None:
            request_kwargs["params"] = params
        if timeout is not None:
            request_kwargs["timeout"] = timeout
        try:
            response = await client.request(method, path, **request_kwargs)
        except httpx.HTTPError as exc:
            base = self.endpoint.base_url if self.endpoint else "?"
            raise OpenCodeError(
                f"No se pudo conectar con OpenCode en {base} ({method} {path}): {exc}"
            ) from exc
        if response.status_code >= 400:
            body = self._response_text(response)
            raise OpenCodeError(
                f"OpenCode {method} {path} respondió {response.status_code}: {body}",
                status=response.status_code,
            )
        return response

    @staticmethod
    def _response_text(response: httpx.Response) -> str:
        try:
            return response.text.strip()[:800]
        except Exception:
            return ""

    def _parse_response_json(self, response: httpx.Response) -> Any:
        if response.status_code == 204 or not response.content:
            return None
        try:
            return response.json()
        except (ValueError, TypeError) as exc:
            raise OpenCodeError(
                f"Respuesta JSON inválida de OpenCode ({response.request.method} "
                f"{response.request.url.path}): {self._response_text(response)}"
            ) from exc

    # -- Low-level API -----------------------------------------------------

    async def health(self) -> dict[str, Any]:
        response = await self._request("GET", "/api/info")
        payload = self._parse_response_json(response)
        if isinstance(payload, dict):
            info = payload
        elif payload is None:
            info = {}
        else:
            info = {"data": payload}
        if info:
            self._server_info = dict(info)
            version = info.get("version")
            if isinstance(version, str) and version.strip() and self.endpoint is not None:
                try:
                    self.endpoint.version = version.strip()
                except Exception:
                    pass
        return info

    async def server_info(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return cached `GET /api/info` metadata; failures yield `{}`."""

        if not refresh and self._server_info:
            return dict(self._server_info)
        try:
            response = await self._request("GET", "/api/info")
            payload = self._parse_response_json(response)
        except OpenCodeError:
            return {}
        if isinstance(payload, dict):
            info = dict(payload)
        elif payload is None:
            info = {}
        else:
            info = {"data": payload}
        if info:
            self._server_info = dict(info)
            version = info.get("version")
            if isinstance(version, str) and version.strip() and self.endpoint is not None:
                try:
                    self.endpoint.version = version.strip()
                except Exception:
                    pass
        return dict(info)

    async def list_models(self) -> list[dict[str, Any]]:
        """Return the model catalog from `GET /api/model`."""

        response = await self._request("GET", "/api/model")
        payload = self._parse_response_json(response)
        return self._extract_models(payload)

    @staticmethod
    def _extract_models(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ("data", "models", "items"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [item for item in value if isinstance(item, dict)]
            for key in ("data", "models", "items"):
                value = payload.get(key)
                if isinstance(value, dict):
                    nested = OpenCodeBridge._extract_models(value)
                    if nested:
                        return nested
        return []

    @staticmethod
    def _normalize_model_ref(ref: dict[str, Any] | None) -> dict[str, Any] | None:
        if ref is None:
            return None
        if not isinstance(ref, dict):
            raise OpenCodeError("model_ref debe ser un diccionario {providerID, id, variant?}")
        model = dict(ref)
        if "id" not in model and "modelID" in model:
            model["id"] = model.pop("modelID")
        if "providerID" not in model and "provider" in model:
            model["providerID"] = model.pop("provider")
        if "variant" in model and model.get("variant") is None:
            model.pop("variant")
        return model

    @staticmethod
    def _build_model_resolution(
        model: dict[str, Any],
        requested_variant: str | None,
        *,
        fallback: bool,
        reason: str = "",
    ) -> ModelResolution:
        provider_id = _model_provider(model)
        model_id = _model_id(model)
        variant = _choose_variant(model, requested_variant)
        notes: list[str] = []
        if reason:
            notes.append(reason)
        if requested_variant:
            if variant is None:
                notes.append(
                    f"El modelo {model_id} no tiene variantes; se omite la variante '{requested_variant}'."
                )
            elif variant != requested_variant:
                notes.append(
                    f"Variante '{requested_variant}' no disponible en {model_id}; se usa '{variant}'."
                )
        ref: dict[str, Any] = {"providerID": provider_id, "id": model_id}
        if variant:
            ref["variant"] = variant
        name = model.get("name")
        return ModelResolution(
            model_ref=ref,
            model_name=str(name).strip() if isinstance(name, str) and name.strip() else model_id,
            model_id=model_id,
            provider_id=provider_id,
            variant=variant,
            fallback=fallback,
            reason=" ".join(notes).strip(),
            available=True,
        )

    async def resolve_model_ref(
        self,
        preferred: dict[str, Any],
        *,
        fallback_ids: Sequence[str] = (),
        allow_any_free: bool = True,
    ) -> ModelResolution:
        """Resolve *preferred* against the live OpenCode model catalog.

        Only free models are ever accepted: never ``opencode-go/*`` and never
        models with positive cost.  If the catalog cannot be read, the
        preferred ref is returned with ``available=False`` for the caller to
        use as-is.
        """

        pref = self._normalize_model_ref(preferred) or {}
        preferred_provider = str(pref.get("providerID") or "opencode").strip() or "opencode"
        preferred_id = str(pref.get("id") or "").strip()
        raw_variant = pref.get("variant")
        preferred_variant = (
            str(raw_variant).strip()
            if raw_variant is not None and str(raw_variant).strip()
            else None
        )

        try:
            models = await self.list_models()
        except OpenCodeError:
            models = []
        if not models:
            return ModelResolution(
                model_ref=dict(pref),
                model_id=preferred_id,
                provider_id=preferred_provider,
                variant=preferred_variant,
                fallback=False,
                reason="models endpoint unavailable",
                available=False,
            )

        preferred_label = f"{preferred_provider}/{preferred_id}"
        exact: dict[str, Any] | None = None
        for model in models:
            if (
                _model_provider(model).lower() == preferred_provider.lower()
                and _model_id(model) == preferred_id
            ):
                exact = model
                break
        if exact is not None and _is_allowed_model(exact):
            return self._build_model_resolution(
                exact,
                preferred_variant,
                fallback=False,
            )

        if exact is not None:
            preferred_reason = (
                f"El modelo preferido {preferred_label} no está permitido "
                "(opencode-go o de pago)."
            )
        else:
            preferred_reason = f"El modelo preferido {preferred_label} no está disponible."

        if isinstance(fallback_ids, str):
            fallback_ids = (fallback_ids,)

        for candidate in fallback_ids or ():
            raw = str(candidate).strip()
            if not raw:
                continue
            if "/" in raw:
                prov_part, _, id_part = raw.partition("/")
                candidate_provider = prov_part.strip() or preferred_provider
                candidate_id = id_part.strip()
            else:
                candidate_provider = preferred_provider
                candidate_id = raw
            if not candidate_id:
                continue
            match: dict[str, Any] | None = None
            for model in models:
                if (
                    _model_provider(model).lower() == candidate_provider.lower()
                    and _model_id(model) == candidate_id
                ):
                    match = model
                    break
            if match is None:
                continue
            if not _is_free_model(match, provider=candidate_provider):
                continue
            return self._build_model_resolution(
                match,
                preferred_variant,
                fallback=True,
                reason=(
                    f"{preferred_reason} Se usa el fallback "
                    f"{candidate_provider}/{candidate_id}."
                ),
            )

        if allow_any_free:
            free_models = [
                model
                for model in models
                if _model_provider(model).lower() == "opencode"
                and _is_free_model(model)
            ]
            if free_models:
                deepseek = [
                    model
                    for model in free_models
                    if "deepseek" in _model_id(model).lower()
                ]
                chosen = deepseek[0] if deepseek else free_models[0]
                chosen_provider = _model_provider(chosen) or "opencode"
                chosen_id = _model_id(chosen)
                return self._build_model_resolution(
                    chosen,
                    preferred_variant,
                    fallback=True,
                    reason=(
                        f"{preferred_reason} Se usa el modelo gratuito "
                        f"{chosen_provider}/{chosen_id}."
                    ),
                )

        raise OpenCodeError(
            "Ningún modelo gratuito permitido disponible en OpenCode "
            f"(preferido: {preferred_provider}/{preferred_id})."
        )

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session (True on 2xx/404, False on network/other errors)."""

        if not session_id:
            return False
        path = f"/api/session/{quote(str(session_id), safe='')}"
        try:
            response = await self._request("DELETE", path)
        except OpenCodeError as exc:
            return exc.status == 404
        return 200 <= response.status_code < 300 or response.status_code == 404

    async def create_session(
        self,
        title: str,
        directory: str | Path | None = None,
        *,
        model: dict[str, Any] | None = None,
        model_ref: dict[str, Any] | None = None,
        location: str | Path | dict[str, Any] | None = None,
        worktree: str | Path | None = None,
        agent: str | None = None,
    ) -> str:
        """Create an OpenCode session rooted at *directory* and return its id."""

        target_dir: str | None = None
        if directory is not None:
            target_dir = str(directory)
        elif worktree is not None:
            target_dir = str(worktree)
        elif isinstance(location, dict):
            value = location.get("directory")
            if value is not None:
                target_dir = str(value)
        elif location is not None:
            target_dir = str(location)
        if not target_dir:
            raise OpenCodeError("create_session requiere un directorio (location.directory)")

        body: dict[str, Any] = {
            "title": title,
            "location": {"directory": target_dir},
        }
        ref = self._normalize_model_ref(model_ref if model_ref is not None else model)
        if ref is not None:
            body["model"] = ref
        if agent:
            body["agent"] = agent

        response = await self._request("POST", "/api/session", json_body=body)
        payload = self._parse_response_json(response)
        session_id = self._extract_session_id(payload)
        if not session_id:
            raise OpenCodeError(
                f"La respuesta de creación de sesión no contiene 'id': {str(payload)[:400]}"
            )
        return session_id

    @staticmethod
    def _extract_session_id(payload: Any) -> str | None:
        if isinstance(payload, dict):
            for key in ("id", "sessionID", "sessionId"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            data = payload.get("data")
            if isinstance(data, dict):
                found = OpenCodeBridge._extract_session_id(data)
                if found:
                    return found
            elif isinstance(data, str) and data.strip():
                return data.strip()
            session = payload.get("session")
            if isinstance(session, dict):
                found = OpenCodeBridge._extract_session_id(session)
                if found:
                    return found
            info = payload.get("info")
            if isinstance(info, dict):
                found = OpenCodeBridge._extract_session_id(info)
                if found:
                    return found
        elif isinstance(payload, str) and payload.strip():
            return payload.strip()
        return None

    async def send_prompt(
        self,
        session_id: str,
        text: str,
        *,
        files: Sequence[str] | None = None,
        agent: str | None = None,
    ) -> dict[str, Any]:
        if not session_id:
            raise OpenCodeError("send_prompt requiere session_id")
        body: dict[str, Any] = {"text": text}
        if files:
            body["files"] = [str(path) for path in files]
        if agent:
            body["agent"] = agent
        path = f"/api/session/{quote(str(session_id), safe='')}/prompt"
        response = await self._request("POST", path, json_body=body)
        payload = self._parse_response_json(response)
        if payload is None:
            return {}
        if isinstance(payload, dict):
            return payload
        return {"data": payload}

    async def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        sid = quote(str(session_id), safe='')
        params = {"limit": 200, "order": "asc"}
        try:
            response = await self._request(
                "GET", f"/api/session/{sid}/message", params=params
            )
        except OpenCodeError as exc:
            if exc.status not in (404, 405):
                raise
            response = await self._request(
                "GET", f"/api/session/{sid}/messages", params=params
            )
        payload = self._parse_response_json(response)
        return self._extract_messages(payload)

    @staticmethod
    def _extract_messages(payload: Any) -> list[dict[str, Any]]:
        items: Any = payload
        if isinstance(payload, dict):
            if "data" in payload:
                items = payload["data"]
            else:
                items = payload
            if isinstance(items, dict):
                for key in ("messages", "items", "data"):
                    if isinstance(items.get(key), list):
                        items = items[key]
                        break
                else:
                    items = []
            elif not isinstance(items, list):
                for key in ("messages", "items"):
                    if isinstance(payload.get(key), list):
                        items = payload[key]
                        break
                else:
                    items = []
        if not isinstance(items, list):
            return []
        return [item for item in items if isinstance(item, dict)]

    async def interrupt(self, session_id: str, *, resume: bool = False) -> bool:
        path = f"/api/session/{quote(str(session_id), safe='')}/interrupt"
        response = await self._request(
            "POST",
            path,
            json_body={},
            params={"resume": "true" if resume else "false"},
        )
        payload = self._parse_response_json(response)
        if isinstance(payload, dict):
            value = payload.get("interrupted")
            if isinstance(value, bool):
                return value
            data = payload.get("data")
            if isinstance(data, dict) and isinstance(data.get("interrupted"), bool):
                return bool(data["interrupted"])
        return True

    async def wait_session(self, session_id: str, timeout: float | None = None) -> bool:
        """Block on the experimental wait endpoint.

        Returns `True` when the server reports the session finished, `False`
        on timeout/unsupported endpoint/network error (callers fall back to
        polling messages).  Raises only when no endpoint is configured.
        """

        self._ensure_client()
        sid = quote(str(session_id), safe='')
        request_timeout = timeout if timeout is not None else self.timeout
        if request_timeout is not None and request_timeout <= 0:
            return False
        paths = (
            f"/api/experimental/session/{sid}/wait",
            f"/api/session/{sid}/wait",
        )
        for index, path in enumerate(paths):
            try:
                await self._request("POST", path, json_body={}, timeout=request_timeout)
                return True
            except OpenCodeError as exc:
                if index == 0 and exc.status in (404, 405):
                    continue
                return False
        return False

    async def subscribe_events(self) -> AsyncGenerator[dict[str, Any], None]:
        """Yield decoded JSON events from `GET /api/event` (SSE)."""

        client = self._ensure_client()
        timeout = httpx.Timeout(self.timeout, read=None)
        try:
            async with client.stream(
                "GET",
                "/api/event",
                headers={"Accept": "text/event-stream"},
                timeout=timeout,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    body = self._response_text(response)
                    raise OpenCodeError(
                        f"OpenCode GET /api/event respondió {response.status_code}: {body}",
                        status=response.status_code,
                    )
                data_lines: list[str] = []

                def decode_buffer() -> list[dict[str, Any]]:
                    nonlocal data_lines
                    if not data_lines:
                        return []
                    raw = "\n".join(data_lines).strip()
                    data_lines = []
                    if not raw or raw == "[DONE]":
                        return []
                    try:
                        payload = json.loads(raw)
                    except (ValueError, TypeError):
                        return []
                    if isinstance(payload, dict):
                        return [payload]
                    return [{"data": payload}]

                async for raw_line in response.aiter_lines():
                    line = raw_line.rstrip("\r\n")
                    if line == "":
                        for event in decode_buffer():
                            yield event
                        continue
                    if line.startswith(":"):
                        continue
                    if ":" in line:
                        field, _, value = line.partition(":")
                        if value.startswith(" "):
                            value = value[1:]
                        if field == "data":
                            data_lines.append(value)
                    elif line == "data":
                        data_lines.append("")
                for event in decode_buffer():
                    yield event
        except httpx.HTTPError as exc:
            base = self.endpoint.base_url if self.endpoint else "?"
            raise OpenCodeError(
                f"Error leyendo eventos SSE de OpenCode en {base}: {exc}"
            ) from exc

    # Testable parser aliases.
    parse_sse_events = staticmethod(parse_sse_events)
    parse_sse_lines = staticmethod(parse_sse_events)
    _parse_sse_events = staticmethod(parse_sse_events)
    parse_messages_summary = staticmethod(parse_messages_summary)

    # -- Git worktrees -----------------------------------------------------

    @staticmethod
    def _run_git(args: Sequence[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                check=False,
            )
        except FileNotFoundError as exc:
            raise OpenCodeError("No se encontró el ejecutable 'git' en PATH") from exc
        except OSError as exc:
            raise OpenCodeError(f"No se pudo ejecutar git: {exc}") from exc

    def prepare_worktree(
        self,
        repo_path: str | Path,
        branch: str | None = None,
        base_branch: str | None = None,
        *,
        worktree_root: str | Path | None = None,
        repo_name: str | None = None,
        prompt: str | None = None,
    ) -> Path:
        """Create (or reuse) a git worktree for *branch* and return its path.

        The default layout is
        `<parent of repo>/.echo-worktrees/<repo_name>/<branch_slug>`; an
        explicit `worktree_root` replaces the `<parent>/.echo-worktrees`
        base directory.
        """

        repo_input = Path(repo_path).expanduser()
        if not repo_input.exists():
            raise OpenCodeError(f"El repositorio no existe: {repo_input}")
        if not repo_input.is_dir():
            raise OpenCodeError(f"La ruta del repositorio no es un directorio: {repo_input}")

        proc = self._run_git(["rev-parse", "--show-toplevel"], cwd=repo_input)
        if proc.returncode != 0 or not proc.stdout.strip():
            detail = (proc.stderr or proc.stdout or "").strip()
            raise OpenCodeError(
                f"La ruta no es un repositorio git válido: {repo_input}"
                + (f" ({detail})" if detail else "")
            )
        try:
            repo = Path(proc.stdout.strip()).expanduser().resolve()
        except OSError:
            repo = repo_input.resolve()

        name = repo_name or repo.name

        if branch is None or not str(branch).strip():
            source = prompt or name or "task"
            branch = f"echo/{_slugify(source)}"
        branch = str(branch).strip()
        if branch.startswith("-"):
            raise OpenCodeError(f"Nombre de rama inválido: {branch!r}")
        if base_branch is not None:
            base_branch = str(base_branch).strip() or None
            if base_branch and base_branch.startswith("-"):
                raise OpenCodeError(f"Rama base inválida: {base_branch!r}")

        root = Path(worktree_root).expanduser() if worktree_root else self.worktree_root
        base_dir = Path(root).expanduser() if root else (repo.parent / ".echo-worktrees")
        wt = base_dir / _sanitize_component(name, repo.name or "repo") / _branch_slug(branch)
        wt = wt.resolve() if wt.is_absolute() else (wt.absolute())

        # Reuse an existing valid worktree.
        if wt.exists():
            if wt.is_dir():
                check = self._run_git(["rev-parse", "--is-inside-work-tree"], cwd=wt)
                if check.returncode == 0 and check.stdout.strip().lower() == "true":
                    return wt
                # An empty leftover directory is not a worktree; let git use it.
                try:
                    is_empty = not any(wt.iterdir())
                except OSError:
                    is_empty = False
                if is_empty:
                    try:
                        wt.rmdir()
                    except OSError as exc:
                        raise OpenCodeError(
                            f"No se pudo preparar el worktree {wt}: {exc}"
                        ) from exc
                else:
                    raise OpenCodeError(
                        f"La ruta del worktree ya existe y no es un worktree git válido: {wt}"
                    )
            else:
                raise OpenCodeError(
                    f"La ruta del worktree existe y no es un directorio: {wt}"
                )

        # Does the branch already exist?
        ref = self._run_git(
            ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=repo
        )
        branch_exists = ref.returncode == 0

        try:
            wt.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OpenCodeError(f"No se pudo crear el directorio del worktree {wt.parent}: {exc}") from exc

        if branch_exists:
            add = self._run_git(["worktree", "add", str(wt), branch], cwd=repo)
        else:
            base = base_branch
            if not base:
                current = self._run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo)
                base = current.stdout.strip() if current.returncode == 0 else ""
                if not base or base == "HEAD":
                    # Detached HEAD or unborn branch; let git report a clear error.
                    base = "HEAD"
            add = self._run_git(
                ["worktree", "add", "-b", branch, str(wt), base], cwd=repo
            )

        if add.returncode != 0:
            detail = (add.stderr or add.stdout or "").strip()
            raise OpenCodeError(
                f"git worktree add falló para la rama '{branch}' en {wt}: {detail}"
            )
        return wt.resolve()

    # -- Context files / images -------------------------------------------

    def _context_base(self, worktree: str | Path | None = None) -> Path:
        if self.context_root is not None:
            return self.context_root
        if worktree is not None:
            return Path(worktree).expanduser() / ".echo-context"
        if self.worktree_root is not None:
            return self.worktree_root / ".echo-context"
        return Path.cwd() / ".echo-context"

    def _task_context_dir(self, task_id: str, worktree: str | Path | None = None) -> Path:
        base = self._context_base(worktree)
        directory = base / _sanitize_component(task_id, "task")
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OpenCodeError(
                f"No se pudo crear el directorio de contexto {directory}: {exc}"
            ) from exc
        return directory

    def save_images(
        self,
        task_id: str,
        images: Sequence[dict[str, Any]],
        *,
        worktree: str | Path | None = None,
        strict: bool = False,
    ) -> list[str]:
        """Persist image attachments for *task_id* and return absolute paths.

        `bytes` and `data_url` items are written into
        `<context_root or worktree/.echo-context>/<task_id>/` with sanitized
        file names.  `path` items are validated and returned as absolute
        paths.  Invalid entries are omitted (with `strict=True` they raise
        `OpenCodeError` instead).
        """

        if not images:
            return []
        directory = self._task_context_dir(task_id, worktree)
        saved: list[str] = []
        for index, item in enumerate(images):
            try:
                data, name, _mime, existing = _decode_images_item(item, index)
                if existing is not None:
                    saved.append(str(existing.resolve()))
                    continue
                assert data is not None
                target = _unique_path(directory, name)
                try:
                    target.write_bytes(data)
                except OSError as exc:
                    raise OpenCodeError(
                        f"No se pudo guardar la imagen {name} en {directory}: {exc}"
                    ) from exc
                saved.append(str(target.resolve()))
            except OpenCodeError:
                if strict:
                    raise
                continue
        return saved

    def _copy_context_files(
        self,
        task_id: str,
        files: Sequence[str | Path],
        *,
        worktree: str | Path | None = None,
        strict: bool = True,
    ) -> list[str]:
        if not files:
            return []
        directory = self._task_context_dir(task_id, worktree)
        copied: list[str] = []
        for index, raw in enumerate(files):
            src = Path(raw).expanduser()
            if not src.is_file():
                if strict:
                    raise OpenCodeError(
                        f"Fichero adjunto #{index + 1} inválido: no existe {src}"
                    )
                continue
            name = _sanitize_filename(src.name, f"adjunto-{index + 1}")
            target = _unique_path(directory, name)
            try:
                shutil.copy2(src, target)
            except OSError as exc:
                raise OpenCodeError(
                    f"No se pudo copiar el adjunto {src} a {directory}: {exc}"
                ) from exc
            copied.append(str(target.resolve()))
        return copied

    # -- Prompt building ---------------------------------------------------

    def build_task_prompt(
        self,
        request: CodeTaskRequest,
        context_files: Sequence[str] | None = None,
        *,
        worktree: str | Path | None = None,
        branch: str | None = None,
    ) -> str:
        """Build a self-contained instruction prompt for the OpenCode agent."""

        context = request.context if isinstance(request.context, dict) else {}
        repo_name = request.repo_name or Path(request.repo_path).name
        worktree_text = str(worktree) if worktree is not None else (
            request.worktree_root or "(el worktree preparado para esta tarea)"
        )
        branch_text = branch or request.branch or f"echo/{_slugify(request.title or request.prompt)}"
        base_branch = request.base_branch or "(no especificada; parte de la rama actual del repo)"

        lines: list[str] = []
        lines.append("Eres un agente de código autónomo que trabaja en segundo plano para Echo (OpenCode).")
        lines.append("")
        lines.append("## Instrucción del usuario")
        lines.append((request.prompt or "").strip() or "(sin instrucción)")
        lines.append("")
        lines.append("## Repositorio y worktree")
        lines.append(f"- Repo: {repo_name}")
        lines.append(f"- Ruta original del repo (solo lectura/referencia, NO trabajes ahí): {request.repo_path}")
        lines.append(f"- Worktree de trabajo (ÚNICO directorio donde puedes editar): {worktree_text}")
        lines.append(f"- Rama de trabajo: {branch_text}")
        lines.append(f"- Rama base: {base_branch}")
        lines.append("")

        commands = _extract_project_commands(context)
        command_keys = {
            "commands",
            "test_command",
            "build_command",
            "preview_command",
            "deploy_command",
        }
        context_lines: list[str] = []
        for key, value in context.items():
            if key in command_keys:
                continue
            if key in ("test", "build", "preview") and not isinstance(value, bool) and _command_value(value):
                continue
            context_lines.append(f"- {key}: {_format_context_value(value)}")
        lines.append("## Contexto")
        if context_lines:
            lines.extend(context_lines)
        else:
            lines.append("- (sin contexto adicional)")
        lines.append("")

        if commands:
            lines.append("## Comandos del proyecto")
            for key, label in (
                ("test", "Tests"),
                ("build", "Build"),
                ("preview", "Preview"),
                ("deploy", "Deploy"),
            ):
                if key in commands:
                    lines.append(f"- {label}: `{commands[key]}`")
            if "commands" in commands:
                lines.append(f"- Comandos: `{commands['commands']}`")
            lines.append("Si falta algún comando, usa el estándar del proyecto y dilo en el resumen.")
            lines.append("")

        attachment_paths = _dedupe_strings(
            list(context_files or []) + list(request.files or [])
        )
        lines.append("## Imágenes y adjuntos")
        if attachment_paths:
            for path in attachment_paths:
                lines.append(f"- {path}")
            lines.append("Revisa estos adjuntos (capturas/imágenes/ficheros) antes de cambiar código.")
        else:
            lines.append("- (ninguno)")
        lines.append("")

        wants_pr = any(
            bool(context.get(key))
            for key in ("create_pr", "open_pr", "pr", "pull_request")
        ) or bool(re.search(r"\b(pr|pull request|merge request)\b", request.prompt or "", re.IGNORECASE))
        wants_preview = any(
            context.get(key) is True
            for key in ("deploy_preview", "preview_requested", "deploy", "preview")
        ) or bool(
            re.search(
                r"\b(preview|vista previa|despliega|desplegar|deploy)\b",
                request.prompt or "",
                re.IGNORECASE,
            )
        )

        lines.append("## Reglas obligatorias")
        lines.append(
            f"1. Trabaja SOLO dentro del worktree indicado ({worktree_text}) y en la rama indicada ({branch_text}). "
            "No toques la copia original del repositorio ni otros worktrees."
        )
        lines.append(
            "2. No hagas checkout, switch, merge, rebase ni push sobre main/master. "
            "No modifiques otras ramas."
        )
        lines.append(
            "3. Ejecuta los tests y el build del proyecto (usa los comandos indicados arriba si existen) "
            "y corrige los fallos que introduzcas antes de terminar."
        )
        lines.append(
            "4. Cuando el trabajo esté listo, haz commit de los cambios en la rama indicada con un mensaje claro."
        )
        if wants_pr or wants_preview:
            requested_bits: list[str] = []
            if wants_pr:
                requested_bits.append("crear el Pull Request (PR)")
            if wants_preview:
                requested_bits.append("desplegar/publicar una preview")
            lines.append(
                f"5. Se ha pedido {' y '.join(requested_bits)}: hazlo con las herramientas y credenciales "
                "ya configuradas en el entorno. Si falta algún permiso o credencial, NO lo inventes; "
                "indícalo claramente en el resumen."
            )
        else:
            lines.append(
                "5. Si el usuario pide un PR o una preview/despliegue, créalo/desplégalo con las herramientas "
                "ya configuradas. Si falta algún permiso o credencial, NO lo inventes; indícalo en el resumen."
            )
        lines.append(
            "6. No inventes credenciales, tokens, contraseñas, URLs ni resultados de tests. "
            "Usa solo lo que exista en el entorno y sé honesto con lo que no hayas podido verificar."
        )
        lines.append(
            "7. Termina con un resumen breve de lo hecho (cambios, tests/build ejecutados) y, si existen, "
            "las URLs finales con las etiquetas 'Preview: <url>' y 'PR: <url>'."
        )
        lines.append("")
        return "\n".join(lines)

    # -- Task lifecycle ----------------------------------------------------

    async def start_task(self, request: CodeTaskRequest) -> CodeTask:
        """Prepare worktree/context, create the OpenCode session and send prompt."""

        if not (request.prompt or "").strip():
            raise OpenCodeError("La petición de tarea no tiene prompt")

        repo_path = Path(request.repo_path).expanduser().resolve()
        repo_name = request.repo_name or repo_path.name
        title = (request.title or "").strip() or _derive_title(request.prompt)
        branch_source = title if (request.title or "").strip() else request.prompt
        branch = (request.branch or "").strip() or f"echo/{_slugify(branch_source)}"
        wt_root = request.worktree_root or self.worktree_root

        worktree = self.prepare_worktree(
            repo_path,
            branch,
            request.base_branch,
            worktree_root=wt_root,
            repo_name=repo_name,
            prompt=request.title or request.prompt,
        )

        task_id = f"task-{uuid.uuid4().hex[:12]}"
        context_files = self.save_images(
            task_id, request.images, worktree=worktree, strict=False
        )
        if request.files:
            copied = self._copy_context_files(
                task_id, request.files, worktree=worktree, strict=True
            )
            context_files.extend(copied)

        prompt_text = self.build_task_prompt(
            request,
            context_files,
            worktree=worktree,
            branch=branch,
        )
        files_payload = _dedupe_strings(list(context_files) + list(request.files))

        session_id = await self.create_session(
            title,
            worktree,
            model_ref=request.model_ref,
            agent=request.agent,
        )
        await self.send_prompt(
            session_id,
            prompt_text,
            files=files_payload or None,
            agent=request.agent,
        )

        now = _now_iso()
        return CodeTask(
            id=task_id,
            session_id=session_id,
            repo_name=repo_name,
            repo_path=str(repo_path),
            worktree=str(worktree),
            branch=branch,
            prompt=request.prompt,
            title=title,
            status="running",
            created_at=now,
            updated_at=now,
            context_files=context_files,
        )

    async def _notify_progress(self, callback: Any, task: CodeTask) -> None:
        if callback is None:
            return
        try:
            result = callback(task)
        except TypeError:
            # Support callbacks declared without parameters.
            result = callback()  # type: ignore[call-arg]
        if inspect.isawaitable(result):
            await result

    def _apply_messages(
        self,
        task: CodeTask,
        messages: Sequence[dict[str, Any]],
        *,
        assume_done: bool = False,
    ) -> tuple[str, str]:
        msg_list = [m for m in messages if isinstance(m, dict)]
        last_message, summary, preview_url, pr_url = parse_messages_summary(msg_list)
        status, error = _classify_messages(msg_list, assume_done=assume_done)

        task.raw_messages = list(msg_list)
        task.last_message = last_message
        task.summary = summary
        if preview_url:
            task.preview_url = preview_url
        if pr_url:
            task.pr_url = pr_url
        task.updated_at = _now_iso()

        if status == "failed":
            task.status = "failed"
            task.error = error or summary or last_message or "La tarea falló"
        elif status == "interrupted":
            task.status = "interrupted"
            task.error = ""
        elif status == "completed":
            task.status = "completed"
            task.error = ""
        else:
            task.status = "running"
        return status, error

    async def wait_task(
        self,
        task: CodeTask,
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        on_progress: Any = None,
    ) -> CodeTask:
        """Wait for *task* to finish and fill summary/URLs/error fields."""

        total_timeout = self.DEFAULT_WAIT_TIMEOUT if timeout is None else float(timeout)
        deadline = time.monotonic() + max(0.0, total_timeout)
        poll_interval = max(0.0, float(poll_interval))

        remaining = max(0.0, deadline - time.monotonic())
        waited = await self.wait_session(task.session_id, timeout=remaining if remaining > 0 else 0.001)

        if waited:
            try:
                messages = await self.get_messages(task.session_id)
            except OpenCodeError as exc:
                task.status = "failed"
                task.error = str(exc)
                task.updated_at = _now_iso()
                await self._notify_progress(on_progress, task)
                return task
            self._apply_messages(task, messages, assume_done=True)
            await self._notify_progress(on_progress, task)
            return task

        # Fallback: poll messages until terminal state or timeout.
        last_error = ""
        while True:
            try:
                messages = await self.get_messages(task.session_id)
            except OpenCodeError as exc:
                last_error = str(exc)
                # A missing endpoint / connection failure cannot resolve by polling.
                if exc.status is None:
                    task.status = "failed"
                    task.error = last_error
                    task.updated_at = _now_iso()
                    await self._notify_progress(on_progress, task)
                    return task
                messages = []

            if messages:
                status, _error = self._apply_messages(task, messages, assume_done=False)
                await self._notify_progress(on_progress, task)
                if status in ("completed", "failed", "interrupted"):
                    return task

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                task.status = "failed"
                timeout_msg = f"Timeout esperando a que termine la tarea ({total_timeout:g}s)"
                task.error = f"{timeout_msg}: {last_error}" if last_error else timeout_msg
                task.updated_at = _now_iso()
                await self._notify_progress(on_progress, task)
                return task
            await asyncio.sleep(min(poll_interval, remaining) if poll_interval > 0 else min(0.05, remaining))

    async def run_task(
        self,
        request: CodeTaskRequest,
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        on_progress: Any = None,
    ) -> CodeTask:
        task = await self.start_task(request)
        await self._notify_progress(on_progress, task)
        return await self.wait_task(
            task,
            timeout=timeout,
            poll_interval=poll_interval,
            on_progress=on_progress,
        )


def _derive_title(prompt: str) -> str:
    first_line = (prompt or "").strip().splitlines()[0] if (prompt or "").strip() else "Tarea"
    first_line = first_line.strip()
    if len(first_line) > 80:
        first_line = first_line[:77].rstrip() + "…"
    return first_line or "Tarea"


__all__ = [
    "CodeTask",
    "CodeTaskRequest",
    "ModelResolution",
    "OpenCodeBridge",
    "OpenCodeEndpoint",
    "OpenCodeError",
    "discover_service",
    "parse_messages_summary",
    "parse_sse_events",
]

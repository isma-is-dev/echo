"""Spanish (castellano) voice helpers for Echo's local speech server.

Pure Python and dependency-free so the STT/TTS server and the voice
orchestrator can share configuration, language detection, text cleanup and
call-mode decisions without loading any speech model.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

KOKORO_ES_VOICES = ("ef_dora", "em_alex", "em_santa")
TTS_ENGINES = ("kokoro", "piper")
DEFAULT_SPANISH_ENGINE = "kokoro"
DEFAULT_SPANISH_VOICE = "ef_dora"
DEFAULT_SPANISH_SPEED = 1.0
DEFAULT_SPANISH_PIPER = "es_ES-davefx-medium.onnx"
DEFAULT_ENGLISH_PIPER = "en_US-lessac-medium.onnx"
SPEED_MIN = 0.6
SPEED_MAX = 1.6
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_EN_FILE = "voices-v1.0.bin"
KOKORO_VOICES_ES_FILE = "voices-v1.0-es.bin"

_TRUE_VALUES = {"1", "true", "yes", "on", "si", "sí", "y", "t", "enabled"}
_ACCENTED_RE = re.compile(r"[áéíóúüÁÉÍÓÚÜ]")
_WORD_RE = re.compile(r"[a-záéíóúüñ]+", re.I)


@dataclass(frozen=True)
class SpanishVoiceConfig:
    """Settings for local Spanish speech (Kokoro ES with Piper fallback)."""

    engine: str = "kokoro"  # "kokoro" | "piper"
    voice: str = "ef_dora"  # ef_dora | em_alex | em_santa
    speed: float = 1.0
    piper_model: str = "es_ES-davefx-medium.onnx"
    call_mode: bool = False


def _env_value(env: Mapping[str, str] | None, key: str, default: str = "") -> str:
    source = os.environ if env is None else env
    value = source.get(key)
    if value is None:
        return default
    return str(value).strip()


def _env_flag(value: str | None) -> bool:
    return bool(value) and str(value).strip().lower() in _TRUE_VALUES


def _parse_speed(raw: str | None) -> float:
    if raw is None or not str(raw).strip():
        return DEFAULT_SPANISH_SPEED
    try:
        value = float(str(raw).strip().replace(",", "."))
    except (TypeError, ValueError):
        return DEFAULT_SPANISH_SPEED
    if not math.isfinite(value):
        return DEFAULT_SPANISH_SPEED
    return max(SPEED_MIN, min(SPEED_MAX, value))


def _safe_piper_model(raw: str) -> str:
    name = (raw or "").strip()
    if not name or name in {".", ".."}:
        return DEFAULT_SPANISH_PIPER
    # Never let an environment variable escape the local voices folder.
    if Path(name).name != name or "/" in name or "\\" in name:
        return DEFAULT_SPANISH_PIPER
    return name


def load_spanish_voice_config(env: Mapping[str, str] | None = None) -> SpanishVoiceConfig:
    """Read Spanish TTS settings from the environment with safe defaults."""
    engine = _env_value(env, "ECHO_TTS_ES_ENGINE", DEFAULT_SPANISH_ENGINE).lower()
    if engine not in TTS_ENGINES:
        engine = DEFAULT_SPANISH_ENGINE

    voice = _env_value(env, "ECHO_KOKORO_ES_VOICE", DEFAULT_SPANISH_VOICE).lower()
    if voice not in KOKORO_ES_VOICES:
        voice = DEFAULT_SPANISH_VOICE

    speed = _parse_speed(_env_value(env, "ECHO_KOKORO_ES_SPEED", ""))
    piper_model = _safe_piper_model(_env_value(env, "ECHO_TTS_ES_PIPER", DEFAULT_SPANISH_PIPER))
    call_mode = _env_flag(_env_value(env, "ECHO_CALL_MODE", ""))

    return SpanishVoiceConfig(
        engine=engine,
        voice=voice,
        speed=speed,
        piper_model=piper_model,
        call_mode=call_mode,
    )


def available_spanish_voices() -> tuple[str, ...]:
    """Kokoro Spanish voices shipped by the v1.0-es voice pack."""
    return KOKORO_ES_VOICES


def piper_model_for(lang: str = "es") -> str:
    """Default Piper model filename for a language."""
    key = (lang or "").strip().lower().replace("_", "-")
    if key.startswith("es"):
        return DEFAULT_SPANISH_PIPER
    return DEFAULT_ENGLISH_PIPER


def kokoro_voice_files(base_dir: Path) -> dict[str, Path]:
    """Paths to the Kokoro model and English/Spanish voice packs."""
    folder = Path(base_dir)
    return {
        "model": folder / KOKORO_MODEL_FILE,
        "voices_en": folder / KOKORO_VOICES_EN_FILE,
        "voices_es": folder / KOKORO_VOICES_ES_FILE,
    }


def _fold(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


# Unambiguous Spanish words (verbs, greetings, everyday vocabulary). A single
# one of these is enough to call the utterance Spanish.
_SPANISH_STRONG = {
    "abre", "abrir", "abras", "abreme", "cierra", "cerrar", "cierres",
    "busca", "buscar", "buscas", "encuentra", "encuentras",
    "haz", "hazme", "pon", "ponme", "dime", "cuentame", "ensename",
    "quiero", "quieres", "queria", "queremos", "puedes", "puedo", "puede",
    "podemos", "debo", "debemos", "necesito", "necesitas", "necesita",
    "entiendo", "entiendes", "entiende", "sabes", "sabe", "sabemos",
    "tengo", "tienes", "tiene", "tenemos", "vamos", "vaya",
    "listo", "lista", "hecho", "hecha", "vale", "claro", "perfecto",
    "tambien", "gracias", "hola", "adios", "buenos", "buenas",
    "muestra", "muestrame", "guarda", "guardar", "envia", "enviar",
    "escribe", "escribir", "sigue", "seguir", "habla", "hablar",
    "escucha", "escuchar", "ayuda", "ayudame", "explica", "explicame",
    "pausa", "sube", "baja",
    "activa", "desactiva", "recuerda", "olvida", "espera", "continua",
    "termina", "empieza", "detente", "oye", "mira", "gusta", "gustaria",
}

# Common Spanish function words and vocabulary. Shared English-looking
# tokens (no, me, mi, a, son, para, con...) are kept out or weighted lightly.
_SPANISH_COMMON = {
    "el", "la", "los", "las", "de", "del", "que", "y", "en", "un", "una",
    "unos", "unas", "por", "con", "sin", "se", "su", "sus", "lo", "al",
    "le", "les", "es", "hay", "muy", "mas", "pero", "si", "yo", "tu",
    "ella", "nosotros", "ellos", "ellas", "este", "esta", "estos", "estas",
    "eso", "esto", "ese", "esa", "como", "cuando", "donde", "porque",
    "sobre", "entre", "hasta", "desde", "hacia", "durante", "segun",
    "otro", "otra", "mismo", "misma", "nada", "algo", "mucho", "poco",
    "todo", "toda", "aqui", "alli", "ahi", "bien", "mal", "ahora", "hoy",
    "manana", "tarde", "noche", "archivo", "carpeta", "pantalla",
    "ventana", "correo", "mensaje", "usuario", "contrasena", "telefono",
    "musica", "cancion", "foto", "pagina", "pestana", "navegador",
    "ordenador", "escritorio", "ajustes", "configuracion", "aplicacion",
    "programa", "pregunta", "respuesta", "ejemplo", "resumen", "texto",
    "palabra", "frase", "numero", "hora", "tiempo", "dia", "semana",
    "mes", "persona", "gente", "casa", "calle", "ciudad", "mundo",
    "trabajo", "tarea", "proyecto", "codigo", "problema", "solucion",
    "favor", "hacer", "decir", "ver", "tener", "venir", "dar", "saber",
    "querer", "poder", "poner", "leer", "mirar", "escuchar", "hablar",
    "abrir", "cerrar", "buscar", "mostrar", "guardar", "enviar",
    "escribir", "seguir", "cambiar", "crear", "borrar", "eliminar",
    "ejecutar", "conocer", "pensar", "creer", "encontrar", "empezar",
    "terminar", "esperar", "recordar", "entender", "preguntar",
    "responder", "llamar", "usar", "necesitar", "gustar", "funciona",
    "resume", "traduce", "reproduce",
    "funcionar", "paso", "siguiente", "anterior", "primero", "ultimo",
    "nuevo", "nueva", "grande", "pequeno", "pequena", "rapido", "rapida",
    "facil", "dificil", "bueno", "buena", "malo", "mala", "mejor", "peor",
}

_ENGLISH_WORDS = {
    "the", "and", "or", "but", "is", "are", "am", "was", "were", "be",
    "been", "being", "to", "of", "in", "on", "at", "for", "with", "from",
    "by", "as", "this", "that", "these", "those", "it", "its", "i", "you",
    "he", "she", "we", "they", "me", "my", "your", "his", "her", "our",
    "their", "not", "no", "do", "does", "did", "have", "has", "had",
    "will", "would", "can", "could", "should", "open", "close", "search",
    "find", "show", "click", "type", "press", "please", "thanks", "thank",
    "hello", "hi", "yes", "okay", "ok", "what", "how", "when", "where",
    "why", "who", "now", "ready", "done", "file", "folder", "screen",
    "window", "message", "email", "today", "tomorrow", "good", "bad",
    "all", "nothing", "something", "much", "little", "here", "there",
    "over", "between", "until", "since", "toward", "during", "another",
    "same", "make", "say", "see", "get", "go", "come", "give", "know",
    "want", "need", "like", "look", "use", "work", "play", "run", "stop",
    "start", "one", "two", "three", "number", "time", "day", "week",
    "month", "year", "person", "people", "house", "street", "city",
    "world", "job", "task", "project", "code", "problem", "solution",
    "question", "answer", "example", "summary", "text", "word",
    "sentence", "photo", "page", "tab", "browser", "computer", "desktop",
    "settings", "configuration", "application", "program", "user",
    "password", "phone", "music", "song", "mail", "archive", "video",
    "error", "todo", "a", "an", "of", "off", "up", "down", "left",
    "resume", "traduce", "reproduce", "attach",
    "right", "next", "last", "first", "new", "old", "big", "small",
    "fast", "easy", "hard", "better", "worse",
}


def detect_spanish(text: str) -> bool:
    """Heuristic Spanish vs English detector for short spoken replies.

    Spanish-only marks (ñ, ¿, ¡) win immediately. Accented vowels count with a
    Spanish word or when there are several of them, and common Spanish words
    must outweigh English ones so English text with a loanword stays English.
    """
    if not text or not text.strip():
        return False
    if any(ch in text for ch in "ñÑ¿¡"):
        return True

    tokens = _WORD_RE.findall(text.lower())
    folded = [_fold(token) for token in tokens]
    strong = sum(1 for word in folded if word in _SPANISH_STRONG)
    common = sum(1 for word in folded if word in _SPANISH_COMMON)
    english = sum(1 for word in folded if word in _ENGLISH_WORDS)
    accents = len(_ACCENTED_RE.findall(text))

    if strong:
        return True
    if accents and ((common and common >= english) or english == 0):
        return True
    return common >= 2 and common > english


_FENCE_RE = re.compile(r"```.*?```", re.S)
_FENCE_OPEN_RE = re.compile(r"```[^\n]*")
_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()]+", re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_QUOTE_RE = re.compile(r"(?m)^\s{0,3}>\s?")
_LIST_RE = re.compile(r"(?m)^\s{0,3}(?:[-*+]\s+|\d+[.)]\s+)")
_HR_RE = re.compile(r"(?m)^\s{0,3}(?:[-*_]\s*){3,}$")
_EMPH_RE = re.compile(r"(\*\*|__|~~|\*|_)(?=\S)(.*?)(?<=\S)\1")
_SENTENCE_RE = re.compile(r"[.!?…]+")


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]

    # Prefer a sentence boundary whose punctuation is followed by whitespace
    # (so decimals like 3.14 and URLs are never cut in half).
    last_sentence = 0
    for match in _SENTENCE_RE.finditer(window):
        end = match.end()
        nxt = text[end : end + 1]
        if nxt and not nxt.isspace():
            continue
        last_sentence = end
    if last_sentence:
        return window[:last_sentence].rstrip()

    # Otherwise cut at the last word boundary; a token (number, sign, word)
    # is never split in the middle.
    cut = window.rfind(" ")
    if cut > 0:
        return window[:cut].rstrip()
    return window.rstrip()


def normalize_spanish_text(text: str, *, max_chars: int = 600) -> str:
    """Turn markdown-ish model output into clean, speakable Spanish text."""
    if not text:
        return ""
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _FENCE_RE.sub(" ", cleaned)
    cleaned = _FENCE_OPEN_RE.sub(" ", cleaned)
    cleaned = _LINK_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = _HR_RE.sub(" ", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _QUOTE_RE.sub("", cleaned)
    cleaned = _LIST_RE.sub("", cleaned)
    cleaned = _EMPH_RE.sub(lambda m: m.group(2), cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("~~", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return _truncate_text(cleaned, max_chars)


def one_line_for_speech(text: str) -> str:
    """Collapse a reply (newlines, bullets, extra spaces) into one spoken line."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


def should_speak_in_call_mode(
    text: str,
    *,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Whether a reply should be spoken aloud in optional call mode."""
    if enabled is None:
        enabled = _env_flag(_env_value(env, "ECHO_CALL_MODE", ""))
    if not enabled:
        return False
    return bool(one_line_for_speech(text))

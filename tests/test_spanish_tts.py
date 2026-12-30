"""Spanish voice helpers and local STT/TTS server syntax (no model loading)."""

from __future__ import annotations

import ast
import py_compile
from pathlib import Path

import pytest

from freefall.audio import spanish_tts
from freefall.audio.spanish_tts import (
    SpanishVoiceConfig,
    available_spanish_voices,
    detect_spanish,
    kokoro_voice_files,
    load_spanish_voice_config,
    normalize_spanish_text,
    one_line_for_speech,
    piper_model_for,
    should_speak_in_call_mode,
)

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------- config/env


def test_spanish_voice_config_defaults():
    cfg = load_spanish_voice_config({})
    assert cfg == SpanishVoiceConfig(
        engine="kokoro",
        voice="ef_dora",
        speed=1.0,
        piper_model="es_ES-davefx-medium.onnx",
        call_mode=False,
    )
    assert cfg.engine == "kokoro" and cfg.voice == "ef_dora"
    assert cfg.speed == 1.0 and cfg.call_mode is False


def test_spanish_voice_config_reads_environment():
    env = {
        "ECHO_TTS_ES_ENGINE": "Piper",
        "ECHO_KOKORO_ES_VOICE": "EM_ALEX",
        "ECHO_KOKORO_ES_SPEED": "1.3",
        "ECHO_TTS_ES_PIPER": "es_ES-custom-medium.onnx",
        "ECHO_CALL_MODE": "true",
    }
    cfg = load_spanish_voice_config(env)
    assert cfg == SpanishVoiceConfig(
        engine="piper",
        voice="em_alex",
        speed=1.3,
        piper_model="es_ES-custom-medium.onnx",
        call_mode=True,
    )


def test_spanish_voice_config_reads_os_environ_when_env_is_none(monkeypatch):
    monkeypatch.setenv("ECHO_TTS_ES_ENGINE", "piper")
    monkeypatch.setenv("ECHO_KOKORO_ES_VOICE", "em_santa")
    monkeypatch.setenv("ECHO_KOKORO_ES_SPEED", "0.9")
    monkeypatch.setenv("ECHO_CALL_MODE", "1")
    cfg = load_spanish_voice_config()
    assert (cfg.engine, cfg.voice, cfg.speed, cfg.call_mode) == ("piper", "em_santa", 0.9, True)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("0.1", 0.6),
        ("0.6", 0.6),
        ("1.25", 1.25),
        ("1,3", 1.3),
        ("1.6", 1.6),
        ("9", 1.6),
        ("", 1.0),
        ("abc", 1.0),
        ("nan", 1.0),
        ("inf", 1.0),
        ("-inf", 1.0),
    ],
)
def test_speed_is_clamped_and_invalid_values_use_default(raw, expected):
    assert load_spanish_voice_config({"ECHO_KOKORO_ES_SPEED": raw}).speed == expected


@pytest.mark.parametrize(
    "env",
    [
        {"ECHO_TTS_ES_ENGINE": "elevenlabs"},
        {"ECHO_TTS_ES_ENGINE": ""},
        {"ECHO_KOKORO_ES_VOICE": "af_heart"},
        {"ECHO_KOKORO_ES_VOICE": "unknown"},
        {"ECHO_TTS_ES_PIPER": "../../evil.onnx"},
        {"ECHO_TTS_ES_PIPER": "subdir/model.onnx"},
        {"ECHO_TTS_ES_PIPER": "C:\\evil.onnx"},
        {"ECHO_TTS_ES_PIPER": ""},
    ],
)
def test_invalid_env_values_fall_back_to_safe_defaults(env):
    cfg = load_spanish_voice_config(env)
    assert cfg.engine == "kokoro"
    assert cfg.voice == "ef_dora"
    assert cfg.piper_model == "es_ES-davefx-medium.onnx"


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", "si", "sí", "enabled"])
def test_call_mode_truthy_values(raw):
    assert load_spanish_voice_config({"ECHO_CALL_MODE": raw}).call_mode is True


@pytest.mark.parametrize("raw", ["", "0", "false", "no", "off", "nope"])
def test_call_mode_falsy_values(raw):
    assert load_spanish_voice_config({"ECHO_CALL_MODE": raw}).call_mode is False


# --------------------------------------------------------- language detection


@pytest.mark.parametrize(
    "text",
    [
        "Hola, ¿qué tal?",
        "Abre Gmail y busca el correo de ayer.",
        "Cierra la ventana",
        "mañana a las diez",
        "Está bien, gracias",
        "no entiendo",
        "sí",
        "Quiero que resumas este texto",
        "El archivo está en la carpeta",
        "¿Dónde está el botón de guardar?",
        "Vale, perfecto.",
        "Traduce esto al inglés",
        "Reproduce la canción",
        "Resume el documento",
        "Buenos días",
        "Pon el volumen más alto",
        "Necesito ayuda con el proyecto",
        "Haz clic en el enlace",
    ],
)
def test_detect_spanish_true(text):
    assert detect_spanish(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Open the browser and search for news",
        "Please close the window",
        "What is the weather today?",
        "I need a summary of the text",
        "Show me the video",
        "The error code is not ready",
        "No problem",
        "Hello, how are you?",
        "I love café",
        "Please attach my résumé",
        "Resume the task",
        "Reproduce the bug",
        "The project code is ready",
        "Play music",
        "Take a screenshot",
        "Turn on the lights",
        "Stop",
    ],
)
def test_detect_spanish_false_for_english(text):
    assert detect_spanish(text) is False


# ------------------------------------------------------- text normalization


def test_normalize_removes_code_fences_links_urls_and_markdown():
    raw = (
        "# Título\n"
        "Mira [la web](https://example.com/docs) y https://example.org/x.\n"
        "- Ejecuta `git status`\n"
        "- Esto es **muy** importante y *claro*\n"
        "```python\n"
        "print('no se dice')\n"
        "```\n"
        "> Listo."
    )
    assert normalize_spanish_text(raw) == "Título Mira la web y Ejecuta git status Esto es muy importante y claro Listo."


def test_normalize_keeps_numbers_and_signs():
    text = "Cuesta 3,50 € (IVA incluido): son -5 grados y el 21 % de 1.000 unidades."
    assert normalize_spanish_text(text) == text


def test_normalize_truncates_at_sentence_boundary():
    text = "Primera frase. Segunda frase que es mucho más larga."
    assert normalize_spanish_text(text, max_chars=20) == "Primera frase."
    assert len(normalize_spanish_text(text, max_chars=20)) <= 20


def test_normalize_truncates_at_word_boundary_without_splitting_numbers():
    text = "El valor es 3.14159 y sigue subiendo"
    out = normalize_spanish_text(text, max_chars=19)
    assert out == "El valor es"
    assert len(out) <= 19
    assert "3.141" not in out


def test_normalize_does_not_split_decimal_at_sentence_boundary():
    text = "Son 3.14 y 2.5, no 1.000."
    assert normalize_spanish_text(text, max_chars=12) == "Son 3.14 y"


def test_normalize_handles_empty_and_zero_max_chars():
    assert normalize_spanish_text("") == ""
    assert normalize_spanish_text("hola", max_chars=0) == ""
    assert normalize_spanish_text("hola", max_chars=4) == "hola"


# ----------------------------------------------------------------- voices


def test_available_spanish_voices_are_the_three_kokoro_es_voices():
    voices = available_spanish_voices()
    assert isinstance(voices, tuple)
    assert voices == ("ef_dora", "em_alex", "em_santa")
    assert set(voices) == {"ef_dora", "em_alex", "em_santa"}


def test_kokoro_voice_files_paths(tmp_path):
    files = kokoro_voice_files(tmp_path)
    assert set(files) == {"model", "voices_en", "voices_es"}
    assert files["model"] == tmp_path / "kokoro-v1.0.onnx"
    assert files["voices_en"] == tmp_path / "voices-v1.0.bin"
    assert files["voices_es"] == tmp_path / "voices-v1.0-es.bin"
    assert all(isinstance(p, Path) for p in files.values())


@pytest.mark.parametrize(
    "lang,expected",
    [
        ("es", "es_ES-davefx-medium.onnx"),
        ("ES", "es_ES-davefx-medium.onnx"),
        ("es_ES", "es_ES-davefx-medium.onnx"),
        ("es-MX", "es_ES-davefx-medium.onnx"),
        ("en", "en_US-lessac-medium.onnx"),
        ("en_US", "en_US-lessac-medium.onnx"),
        ("fr", "en_US-lessac-medium.onnx"),
        ("", "en_US-lessac-medium.onnx"),
    ],
)
def test_piper_model_for(lang, expected):
    assert piper_model_for(lang) == expected
    assert piper_model_for() == "es_ES-davefx-medium.onnx"


# ---------------------------------------------------------------- call mode


def test_one_line_for_speech_collapses_newlines_and_control_chars():
    assert one_line_for_speech("Hola\n\n  mundo\t cruel\x00.") == "Hola mundo cruel ."
    assert one_line_for_speech("  una   línea  ") == "una línea"
    assert one_line_for_speech("") == ""
    assert one_line_for_speech(None) == ""


def test_call_mode_requires_enabled_and_non_empty_text():
    assert should_speak_in_call_mode("Hola", enabled=True) is True
    assert should_speak_in_call_mode("Hola", enabled=False) is False
    assert should_speak_in_call_mode("   \n ", enabled=True) is False
    assert should_speak_in_call_mode("", enabled=True) is False


def test_call_mode_uses_env_when_enabled_is_none():
    assert should_speak_in_call_mode("Hola", env={"ECHO_CALL_MODE": "1"}) is True
    assert should_speak_in_call_mode("Hola", env={"ECHO_CALL_MODE": "true"}) is True
    assert should_speak_in_call_mode("Hola", env={"ECHO_CALL_MODE": "0"}) is False
    assert should_speak_in_call_mode("Hola", env={}) is False
    # Explicit argument wins over the environment.
    assert should_speak_in_call_mode("Hola", enabled=False, env={"ECHO_CALL_MODE": "1"}) is False
    assert should_speak_in_call_mode("Hola", enabled=True, env={"ECHO_CALL_MODE": "0"}) is True


def test_call_mode_reads_os_environ_when_env_is_none(monkeypatch):
    monkeypatch.setenv("ECHO_CALL_MODE", "on")
    assert should_speak_in_call_mode("Hola") is True
    monkeypatch.setenv("ECHO_CALL_MODE", "off")
    assert should_speak_in_call_mode("Hola") is False


# ------------------------------------------------------------- server syntax


def test_stt_server_compiles_without_starting_it(tmp_path):
    server = REPO / "local-ai" / "stt_server.py"
    source = server.read_text(encoding="utf-8")
    assert "from freefall.audio.spanish_tts import" in source
    assert "KOKORO_ES_VOICES" in source
    assert "def _load_kokoro_es" in source
    assert "def _speak_kokoro_es" in source
    assert "def speak(text: str, lang" in source
    py_compile.compile(str(server), cfile=str(tmp_path / "stt_server.pyc"), doraise=True)


def test_spanish_tts_module_has_no_heavy_imports():
    source = (REPO / "src" / "freefall" / "audio" / "spanish_tts.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "math", "os", "re", "unicodedata", "dataclasses", "pathlib", "typing"}
    assert spanish_tts.__file__.endswith("spanish_tts.py")

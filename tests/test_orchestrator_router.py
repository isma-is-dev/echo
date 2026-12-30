from __future__ import annotations

import pytest

from freefall.orchestrator.router import IntentRouter
from freefall.orchestrator.types import InteractionMode, ReasoningTier, Route, RouteDecision


@pytest.fixture()
def router() -> IntentRouter:
    return IntentRouter()


# ---------------------------------------------------------------------------
# Noise / empty
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "...", "ok", "gracias", "eh", "mm", "ok gracias", "ok thanks", "jaja"])
def test_noise_and_empty_are_ignored(router, text):
    decision = router.classify(text)
    assert decision.route is Route.IGNORE
    assert decision.tier is ReasoningTier.LOW
    assert decision.confidence > 0


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "transcribe esta conversación",
        "transcribe la conversación",
        "transcribe esto",
        "toma notas de la reunión",
        "analiza esta conversación",
        "graba y transcribe",
        "transcribe this conversation",
        "take notes of the meeting",
        "record and transcribe",
        "inicia la transcripción",
        "transcribe",
    ],
)
def test_transcription_start(router, text):
    decision = router.classify(text)
    assert decision.route is Route.TRANSCRIPTION
    assert decision.tier is ReasoningTier.LOW


@pytest.mark.parametrize(
    "text",
    [
        "deja de transcribir",
        "para de transcribir",
        "stop transcribing",
        "termina la transcripción",
        "detén la transcripción",
        "stop transcription",
    ],
)
def test_transcription_stop_is_control(router, text):
    decision = router.classify(text)
    assert decision.route is Route.CONTROL
    assert decision.tier is ReasoningTier.LOW
    assert decision.reason == "transcription_stop"


# ---------------------------------------------------------------------------
# Control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "para",
        "detente",
        "deten",
        "cancela",
        "cancela eso",
        "stop",
        "cancel",
        "status",
        "estado",
        "cómo va",
        "cómo va la tarea",
        "para por favor",
        "stop please",
    ],
)
def test_dry_control_commands(router, text):
    decision = router.classify(text)
    assert decision.route is Route.CONTROL
    assert decision.tier is ReasoningTier.LOW


def test_status_question_with_content_is_answer(router):
    decision = router.classify("cómo va el proyecto")
    assert decision.route is Route.ANSWER
    assert decision.tier is ReasoningTier.LOW


def test_mode_command_is_control(router):
    decision = router.classify("modo pasivo")
    assert decision.route is Route.CONTROL
    assert decision.reason == "mode"


# ---------------------------------------------------------------------------
# Subagent tasks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "hazme cambios en este repo",
        "hazme cambios en el repo",
        "cambia esto en el repo",
        "crea una rama",
        "abre una pull request",
        "abre un PR",
        "haz un commit",
        "hazme un commit",
        "hazme una rama",
        "ábreme una pull request",
        "implementa el login",
        "añade una funcionalidad",
        "arregla el bug del carrito",
        "arréglame el error de login",
        "refactoriza el módulo",
        "despliega en producción",
        "configura dokploy",
        "configura cloudflare",
        "automatiza el despliegue",
        "lanza un subagente",
        "delega en opencode",
        "pásalo a opencode",
        "pásaselo a opencode",
        "borra la rama vieja",
        "make changes in this repo",
        "change this in the repo",
        "create a branch",
        "open a pull request",
        "open a PR",
        "make a commit",
        "implement login",
        "add a feature",
        "fix the bug",
        "refactor the module",
        "deploy to production",
        "automate this",
        "delegate to opencode",
        "delete the old branch",
    ],
)
def test_subagent_tasks(router, text):
    decision = router.classify(text)
    assert decision.route is Route.SUBAGENT, text
    assert decision.tier in (ReasoningTier.HIGH, ReasoningTier.MAX)
    assert decision.reason == "subagent"


@pytest.mark.parametrize(
    "text",
    [
        "implementa un botón",
        "crea una rama",
        "haz un commit",
        "fix the bug",
        "add a feature",
        "arregla el error",
    ],
)
def test_simple_subagent_tasks_are_high(router, text):
    decision = router.classify(text)
    assert decision.route is Route.SUBAGENT
    assert decision.tier is ReasoningTier.HIGH


@pytest.mark.parametrize(
    "text",
    [
        "refactoriza el módulo de pagos",
        "cambia la arquitectura de la app",
        "haz una migración de base de datos",
        "cambia varios archivos del repo",
        "revisa toda la app",
        "investiga por qué falla el login",
        "diseña el nuevo flujo",
        "planifica la implementación",
        "implementa algo muy complejo",
        "refactor the architecture",
        "migrate multiple files",
        "investigate the whole app",
        "design the new architecture",
    ],
)
def test_complex_subagent_tasks_are_max(router, text):
    decision = router.classify(text)
    assert decision.route is Route.SUBAGENT
    assert decision.tier is ReasoningTier.MAX


# ---------------------------------------------------------------------------
# Instant commands and priority over subagent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "abre github.com",
        "abre la web",
        "abre la página de github",
        "abre whatsapp",
        "ve a youtube",
        "open github.com",
        "go to github.com",
        "haz una captura",
        "haz un pantallazo",
        "take a screenshot",
        "haz clic en el botón",
        "haz click en guardar",
        "click on save",
        "pulsa enter",
        "escribe hola mundo",
        "type hello",
        "scroll abajo",
        "haz scroll",
        "sube",
        "baja",
        "busca en google gatitos",
        "busca gatitos en google",
        "googlea gatitos",
        "search google for cats",
        "muéstrame el escritorio",
        "dónde está el botón",
        "show me the screen",
    ],
)
def test_instant_commands(router, text):
    decision = router.classify(text)
    assert decision.route is Route.INSTANT, text
    assert decision.tier is ReasoningTier.LOW
    assert decision.reason == "instant"
    assert decision.is_instant is True


@pytest.mark.parametrize(
    "text",
    [
        "abre una pull request",
        "abre un PR",
        "open a pull request",
        "crea una rama",
        "haz un commit",
        "hazme cambios en este repo",
    ],
)
def test_subagent_beats_instant_open(router, text):
    decision = router.classify(text)
    assert decision.route is Route.SUBAGENT, text
    assert decision.is_background is True


# ---------------------------------------------------------------------------
# Answers and questions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "qué ves",
        "qué pone",
        "qué hora es",
        "pregunta rápida: qué es esto",
        "cómo va el proyecto",
        "what do you see",
        "what time is it",
        "¿qué es esto?",
        "hola",
    ],
)
def test_quick_answers_are_low(router, text):
    decision = router.classify(text)
    assert decision.route is Route.ANSWER, text
    assert decision.tier is ReasoningTier.LOW


@pytest.mark.parametrize(
    "text",
    [
        "explícame cómo funciona el sistema",
        "analiza esto",
        "compara las dos opciones",
        "resume este texto",
        "explain how this works",
        "compare both options",
        "why does this fail",
    ],
)
def test_analytical_answers_are_high(router, text):
    decision = router.classify(text)
    assert decision.route is Route.ANSWER, text
    assert decision.tier is ReasoningTier.HIGH


# ---------------------------------------------------------------------------
# Ambient mode
# ---------------------------------------------------------------------------


LONG_CHATTER = "me encanta mucho esta canción antigua que siempre ponen en la radio por la tarde cuando trabajo"


def test_passive_ignores_unaddressed_long_chatter():
    router = IntentRouter(mode=InteractionMode.PASSIVE)
    decision = router.classify(LONG_CHATTER)
    assert decision.route is Route.IGNORE
    assert decision.reason == "ambient"
    assert decision.tier is ReasoningTier.LOW


def test_passive_keeps_commands_and_short_questions():
    router = IntentRouter(mode=InteractionMode.PASSIVE)
    assert router.classify("abre github.com").route is Route.INSTANT
    assert router.classify("hazme cambios en este repo").route is Route.SUBAGENT
    short = router.classify("qué hora es")
    assert short.route is Route.ANSWER
    assert short.tier is ReasoningTier.LOW


def test_passive_addressed_chatter_is_answered():
    router = IntentRouter(mode=InteractionMode.PASSIVE)
    decision = router.classify("echo, " + LONG_CHATTER)
    assert decision.route is Route.ANSWER
    assert decision.reason != "ambient"
    addressed_command = router.classify("oye echo, abre github.com")
    assert addressed_command.route is Route.INSTANT


def test_active_and_call_answer_long_chatter_but_ignore_noise():
    for mode in (InteractionMode.ACTIVE, InteractionMode.CALL):
        router = IntentRouter(mode=mode)
        assert router.classify(LONG_CHATTER).route is Route.ANSWER
        assert router.classify("ok").route is Route.IGNORE
        assert router.classify("mm").route is Route.IGNORE


def test_custom_assistant_name_is_recognised():
    router = IntentRouter(mode=InteractionMode.PASSIVE, assistant_names=("freefall",))
    decision = router.classify("hey freefall, " + LONG_CHATTER)
    assert decision.route is Route.ANSWER


# ---------------------------------------------------------------------------
# Transcribe mode
# ---------------------------------------------------------------------------


def test_transcribe_mode_turns_normal_text_into_transcription():
    router = IntentRouter(mode=InteractionMode.TRANSCRIBE)
    decision = router.classify("esto es una reunión muy importante sobre el proyecto")
    assert decision.route is Route.TRANSCRIPTION
    assert decision.tier is ReasoningTier.LOW
    assert decision.reason == "transcribe_mode"


def test_transcribe_mode_stop_commands_are_control():
    router = IntentRouter(mode=InteractionMode.TRANSCRIBE)
    assert router.classify("deja de transcribir").route is Route.CONTROL
    assert router.classify("stop transcribing").route is Route.CONTROL
    assert router.classify("para").route is Route.CONTROL
    mode_cmd = router.classify("modo activo")
    assert mode_cmd.route is Route.CONTROL
    assert mode_cmd.reason == "mode"


# ---------------------------------------------------------------------------
# Mode commands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("modo pasivo", InteractionMode.PASSIVE),
        ("modo ambiente", InteractionMode.PASSIVE),
        ("modo pasivo/ambiente", InteractionMode.PASSIVE),
        ("passive mode", InteractionMode.PASSIVE),
        ("ambient mode", InteractionMode.PASSIVE),
        ("ponte en modo pasivo", InteractionMode.PASSIVE),
        ("modo activo", InteractionMode.ACTIVE),
        ("active mode", InteractionMode.ACTIVE),
        ("vuelve a modo activo", InteractionMode.ACTIVE),
        ("modo llamada", InteractionMode.CALL),
        ("call mode", InteractionMode.CALL),
        ("modo transcripción", InteractionMode.TRANSCRIBE),
        ("modo transcripcion", InteractionMode.TRANSCRIBE),
        ("transcription mode", InteractionMode.TRANSCRIBE),
    ],
)
def test_mode_command_detection(router, text, expected):
    assert router.mode_command(text) is expected
    assert router.mode is InteractionMode.ACTIVE


def test_mode_command_returns_none_for_other_text(router):
    assert router.mode_command("abre github.com") is None
    assert router.mode_command("") is None
    assert router.mode_command("modo desconocido") is None


def test_mode_property_and_set_mode():
    router = IntentRouter()
    assert router.mode is InteractionMode.ACTIVE
    assert router.set_mode(InteractionMode.PASSIVE) is InteractionMode.PASSIVE
    assert router.mode is InteractionMode.PASSIVE
    assert router.set_mode("call") is InteractionMode.CALL
    assert router.mode is InteractionMode.CALL
    assert router.set_mode("TRANSCRIBE") is InteractionMode.TRANSCRIBE
    with pytest.raises(ValueError):
        router.set_mode("nope")
    with pytest.raises(ValueError):
        IntentRouter(mode="nope")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Repo resolution and confirmation
# ---------------------------------------------------------------------------


def test_repo_from_context_is_attached_to_background_tasks(router):
    decision = router.classify("hazme cambios en este repo", context={"repo": "echo"})
    assert decision.route is Route.SUBAGENT
    assert decision.repo == "echo"
    assert decision.needs_confirmation is False

    decision = router.classify("implementa el login", context={"repo_name": "atlas"})
    assert decision.route is Route.SUBAGENT
    assert decision.repo == "atlas"
    assert decision.needs_confirmation is False


def test_repo_context_path_uses_basename(router):
    decision = router.classify("implementa login", context={"repo": r"C:\Users\atton\Desktop\Code\echo"})
    assert decision.route is Route.SUBAGENT
    assert decision.repo == "echo"


def test_this_repo_without_context_needs_confirmation(router):
    decision = router.classify("hazme cambios en este repo")
    assert decision.route is Route.SUBAGENT
    assert decision.repo is None
    assert decision.needs_confirmation is True


def test_named_repo_in_text_is_extracted(router):
    decision = router.classify("hazme cambios en el repo atlas")
    assert decision.route is Route.SUBAGENT
    assert decision.repo == "atlas"
    assert decision.needs_confirmation is False

    decision = router.classify("implementa login en el repositorio de echo")
    assert decision.repo == "echo"


def test_named_repo_from_context_is_detected(router):
    decision = router.classify("haz cambios en echo", context={"repos": ["atlas", "echo"]})
    assert decision.route is Route.SUBAGENT
    assert decision.repo == "echo"


@pytest.mark.parametrize(
    "text",
    [
        "despliega en producción",
        "haz push de los cambios",
        "haz merge de la rama",
        "fusiona develop con main",
        "borra la rama vieja",
        "delete the old branch",
        "deploy to production",
        "push changes",
        "merge the branch",
        "despliega con dokploy",
    ],
)
def test_destructive_tasks_need_confirmation(router, text):
    decision = router.classify(text)
    assert decision.route is Route.SUBAGENT, text
    assert decision.needs_confirmation is True


@pytest.mark.parametrize(
    "text",
    [
        "haz un commit",
        "crea una rama",
        "implementa el login",
        "arregla el bug",
        "abre github.com",
        "qué hora es",
    ],
)
def test_non_destructive_tasks_do_not_need_confirmation(router, text):
    decision = router.classify(text)
    assert decision.needs_confirmation is False


# ---------------------------------------------------------------------------
# Decision metadata
# ---------------------------------------------------------------------------


def test_decision_metadata(router):
    text = "Hazme cambios en este repo"
    decision = router.classify(text, context={"repo": "echo"})
    assert isinstance(decision, RouteDecision)
    assert decision.text == text
    assert 0.0 < decision.confidence <= 1.0
    assert decision.reason
    assert decision.is_background is True
    assert decision.is_instant is False

    empty = router.classify("")
    assert empty.text == ""
    assert empty.route is Route.IGNORE

"""Deterministic intent router for Echo's always-on voice loop.

All rules are local and deterministic (Spanish + English) so routing works
without network access and is easy to unit-test.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .model_policy import choose_tier
from .types import InteractionMode, ReasoningTier, Route, RouteDecision

__all__ = ["IntentRouter"]


# ---------------------------------------------------------------------------
# Text normalisation helpers
# ---------------------------------------------------------------------------


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped.casefold()).strip()


def _bare(folded: str) -> str:
    cleaned = folded.replace("'", "").replace("\u2019", "")
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


# ---------------------------------------------------------------------------
# Noise / mode / wake word
# ---------------------------------------------------------------------------

_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "okey",
        "vale",
        "gracias",
        "thanks",
        "thank",
        "you",
        "thx",
        "muchas",
        "eh",
        "ehh",
        "ehm",
        "mm",
        "mmm",
        "mhm",
        "um",
        "uh",
        "uhm",
        "hmm",
        "hm",
        "aja",
        "aj",
        "ya",
        "bueno",
        "pues",
        "nada",
        "de",
        "jaja",
        "jajaja",
        "jeje",
        "jejeje",
    }
)

_MODE_TRANSCRIBE = re.compile(
    r"\b(modo (transcripcion|transcribir|reunion)|modo de transcripcion|transcription mode|transcribe mode)\b"
)
_MODE_CALL = re.compile(r"\b(modo (llamada|conversacion)|modo de llamada|call mode)\b")
_MODE_PASSIVE = re.compile(
    r"\b(modo (pasivo|ambiente|ambiental|de ambiente|escucha pasiva)|passive mode|ambient mode)\b"
)
_MODE_ACTIVE = re.compile(r"\b(modo (activo|normal)|active mode|normal mode)\b")
_MODE_PATTERNS: tuple[tuple[re.Pattern[str], InteractionMode], ...] = (
    (_MODE_TRANSCRIBE, InteractionMode.TRANSCRIBE),
    (_MODE_CALL, InteractionMode.CALL),
    (_MODE_PASSIVE, InteractionMode.PASSIVE),
    (_MODE_ACTIVE, InteractionMode.ACTIVE),
)


def _build_wake_regex(names: tuple[str, ...]) -> re.Pattern[str] | None:
    folded_names = sorted({_fold(name) for name in names if name and name.strip()}, key=len, reverse=True)
    if not folded_names:
        return None
    alternation = "|".join(re.escape(name) for name in folded_names)
    return re.compile(rf"^(?:(?:oye|hey|ey|escucha|hola)\s+)?(?:{alternation})\b[\s,;:!¡.\-]*")


def _is_noise(bare: str) -> bool:
    if not bare:
        return True
    tokens = bare.split()
    return bool(tokens) and all(token in _NOISE_WORDS for token in tokens)


# ---------------------------------------------------------------------------
# Control / transcription patterns
# ---------------------------------------------------------------------------

_TRANSCRIPTION_STOP = re.compile(
    r"\b("
    r"deja de transcribir|dejar de transcribir|para de transcribir|parar de transcribir|"
    r"deja la transcripcion|para la transcripcion|termina la transcripcion|terminar la transcripcion|"
    r"termina de transcribir|deten la transcripcion|detente transcripcion|"
    r"stop transcribing|stop transcription|stop the transcription|"
    r"end transcription|end the transcription|finish transcription|finish the transcription"
    r")\b"
)

_TRANSCRIPTION_START = re.compile(
    r"\b("
    r"transcribe (esta |la |esta misma |mi |nuestra |una )?(conversacion|reunion|clase|entrevista|charla)|"
    r"transcribe (esto|eso|this|this conversation|the conversation|the meeting|this meeting|that)|"
    r"transcribir (esta |la )?(conversacion|reunion)|"
    r"toma (notas|apuntes) de (la |esta |una )?(reunion|conversacion|charla|clase)|"
    r"take notes (of|on|from) (the |this )?(meeting|conversation|call)|"
    r"analiza (esta|la) (conversacion|reunion)|"
    r"analizar (esta|la) (conversacion|reunion)|"
    r"graba y transcribe|grabar y transcribir|record and transcribe|"
    r"(inicia|iniciar|empieza a|empezar a|start|begin) (la |a )?(transcripcion|transcribir|transcribing|transcription)|"
    r"start (the )?transcription"
    r")\b"
)

_TRANSCRIPTION_BARE = frozenset({"transcribe", "transcribir", "transcribe ya", "inicia transcripcion"})

_CONTROL_EXACT: frozenset[str] = frozenset(
    {
        "para",
        "para ya",
        "parate",
        "detente",
        "deten",
        "detente ya",
        "cancela",
        "cancela ya",
        "cancel",
        "cancela eso",
        "cancela esto",
        "cancela la tarea",
        "aborta",
        "abort",
        "stop",
        "stop it",
        "stop now",
        "quieto",
        "silencio",
        "basta",
        "basta ya",
        "callate",
        "shut up",
        "pausa",
        "pause",
    }
)

_CONTROL_REGEX = re.compile(
    r"^(para|parate|detente|deten|cancela|cancel|aborta|abort|stop|pausa|pause)"
    r"( (eso|esto|la tarea|el trabajo|it|that|this|the task))?( (ya|ahora|por favor|please))?$"
)

_STATUS_REGEX = re.compile(
    r"^(status|estado)( .*)?$|"
    r"^como va( eso| esto| el proceso| la tarea| el trabajo| todo)?$|"
    r"^(hows it going|how is it going|how is it|progress)$"
)


def _is_dry_control(bare: str) -> bool:
    text = bare.strip()
    if not text:
        return False
    text = re.sub(r"\s+(por favor|please)$", "", text).strip()
    if text in _CONTROL_EXACT:
        return True
    if _CONTROL_REGEX.match(text):
        return True
    return bool(_STATUS_REGEX.match(text))


# ---------------------------------------------------------------------------
# Action patterns: subagent tasks vs instant commands
# ---------------------------------------------------------------------------

_SUBAGENT_STRONG: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(hazme|haz|hacer|realiza|hazle)\b.*\b(cambios|modificaciones)\b.*\b(repo|repositorio|repository)\b"),
    re.compile(r"\b(hazme|haz|hacer|realiza|realizar)\b.*\b(cambios|modificaciones)\b"),
    re.compile(
        r"\b(cambia|modifica|cambiar|modificar|edita|editar|toca|trabaja|actualiza)\b.*"
        r"\b(repo|repositorio|repository)\b"
    ),
    re.compile(r"\b(make|apply)\b.*\bchanges?\b.*\b(repo|repository)\b"),
    re.compile(r"\b(make|apply)\b.*\bchanges?\b"),
    re.compile(r"\b(change|modify|edit|update|work on)\b.*\b(this repo|the repo|repo|repository)\b"),
    re.compile(r"^(investiga|investigar|investigate|research)\b"),
    re.compile(r"^(disena|disenar|design|redisen\w*|redesign)\b"),
    re.compile(r"^(planifica|planificar|plan|planear)\b"),
    re.compile(r"^(migra|migrar|migrate)\b"),
    re.compile(r"\b(haz|hacer|realiza|realizar|prepara|preparar|make|do)\b.*\b(migracion|migration)\b"),
    re.compile(
        r"\b(cambia|cambiar|modifica|modificar|mejora|actualiza|redisen\w*)\b.*"
        r"\b(arquitectura|architecture|diseno|design)\b"
    ),
    re.compile(
        r"\b(revisa|revisar|audita|auditar|review|audit)\b.*"
        r"\b(codigo|repo|repositorio|app|aplicacion|proyecto|archivos|rama|branch|code|repository|project|files)\b"
    ),
    re.compile(r"\b(crea|crear|creame|haz|hazme|hacer|nueva|nuevo|new|create|make)\b.*\b(rama|branch)\b"),
    re.compile(r"\b(abre|abrir|abreme|crea|crear|creame|haz|hazme|hacer|open|create|make)\b.*\b(pull request|pr)\b"),
    re.compile(r"\bpull request\b"),
    re.compile(r"\b(haz|hazme|hacer|crea|crear|creame|make|create)\b.*\bcommit\b"),
    re.compile(r"^(commit|commitea)\b"),
    re.compile(r"\bimplement\w*\b"),
    re.compile(
        r"\b(anade|anademe|anadir|agrega|agregame|agregar|add)\b.*"
        r"\b(funcionalidad|feature|funcion|functionality|caracteristica)\b"
    ),
    re.compile(
        r"\b(arregla\w*|corrige\w*|soluciona\w*|fix)\b.*"
        r"\b(bug|error|fallo|problema|issue)\b"
    ),
    re.compile(r"\brefactor\w*\b"),
    re.compile(r"\b(despliega|desplegar|despliegue|deploy\w*|release)\b"),
    re.compile(r"\b(haz push|hazme push|git push|push|merge|fusiona\w*|fusionar|haz merge|hazme merge)\b"),
    re.compile(r"\b(automatiza\w*|automatizar|automate\w*|automation)\b"),
    re.compile(r"\b(lanza|lanza un|lanza una|run|spawn|start|ejecuta)\b.*\b(subagente|subagent|agente|agent)\b"),
    re.compile(
        r"\b(delega\w*|delegate|pasa\w*|pasar|hand off|manda\w*|envia\w*)\b.*"
        r"\b(opencode|subagente|subagent)\b"
    ),
    re.compile(r"\b(en|a|usa|use|con)\s+opencode\b"),
)

_SUBAGENT_WEAK: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(dokploy|cloudflare)\b"),
    re.compile(r"^(borra|borrar|elimina|eliminar|delete|remove|erase|wipe|destruye)\b"),
    re.compile(
        r"\b(revisa|revisar|audita|auditar|review|audit)\b.*"
        r"\b(codigo|repo|repositorio|code|repository|branch|rama)\b"
    ),
    re.compile(
        r"\b(repo|repositorio|repository)\b.*"
        r"\b(cambia|cambiar|modifica|modificar|implementa|arregla|refactoriza|trabaja)\b"
    ),
)

_INSTANT_OPEN = re.compile(
    r"^(abre|abrir|abreme|abrime|open|open up|ve a|ve al|ve a la|vete a|ir a|go to|"
    r"navigate to|navega a|navegar a|entra en|entra a|entra al|visita|visit)\b"
)
_INSTANT_SCREENSHOT = re.compile(
    r"^(haz|hazme|toma|take|saca)\b.*\b(captura|pantallazo|screenshot|screen shot|foto)\b|"
    r"^(captura|pantallazo|screenshot)\b|"
    r"\b(haz una captura|haz un pantallazo|take a screenshot|take a screen shot)\b"
)
_INSTANT_CLICK = re.compile(
    r"^(haz clic|haz click|clic en|click en|click on|click|pulsa|presiona|doble clic|double click|haz doble clic)\b"
)
_INSTANT_TYPE = re.compile(r"^(escribe|escribir|escribeme|type|teclea|introduce)\b")
_INSTANT_SCROLL = re.compile(
    r"^(scroll|haz scroll|desplaza|desplazate|desliza|deslizate|sube|baja|ve arriba|ve abajo|"
    r"page up|page down|scroll up|scroll down)\b"
)
_INSTANT_GOOGLE = re.compile(
    r"^(googlea|google)\b|^(busca|buscame|buscar|search)\b.*\b(google|internet|web)\b"
)
_INSTANT_SHOW = re.compile(
    r"^(muestrame|ensename|dime donde|donde esta|donde estan|where is|where are|show me)\b"
)
_INSTANT_PATTERNS: tuple[re.Pattern[str], ...] = (
    _INSTANT_OPEN,
    _INSTANT_SCREENSHOT,
    _INSTANT_CLICK,
    _INSTANT_TYPE,
    _INSTANT_SCROLL,
    _INSTANT_GOOGLE,
    _INSTANT_SHOW,
)


def _classify_action(bare: str) -> tuple[Route, str, float] | None:
    for pattern in _SUBAGENT_STRONG:
        if pattern.search(bare):
            return Route.SUBAGENT, "subagent", 0.9
    for pattern in _INSTANT_PATTERNS:
        if pattern.search(bare):
            return Route.INSTANT, "instant", 0.9
    for pattern in _SUBAGENT_WEAK:
        if pattern.search(bare):
            return Route.SUBAGENT, "subagent", 0.85
    return None


# ---------------------------------------------------------------------------
# Question / repo / destructive patterns
# ---------------------------------------------------------------------------

_ANSWER_EXPLICIT = re.compile(
    r"\b(que ves|que pone|que dice|que hora es|que tal|que opinas|que piensas|que significa|que es esto|"
    r"pregunta rapida|quick question|what do you see|what does it say|what time is it|what is this|whats this|"
    r"how does it look|como se ve|como va el|como va la|como va todo|how is the|hows the)\b"
)

_QUESTION_START = re.compile(
    r"^(que|como|cuando|donde|quien|quienes|cual|cuales|cuanto|cuanta|cuantos|cuantas|por que|para que|"
    r"what|how|when|where|who|whom|whose|why|which|can|could|do|does|did|is|are|was|were|will|would|should|"
    r"have|has|tell me|dime|explicame|cuentame|resumeme|sabes|puedes|me puedes|me dices|hay|tienes|whats|hows)\b"
)

_DESTRUCTIVE_RE = re.compile(
    r"\b("
    r"despliega\w*|desplegar|despliegue|deploy\w*|dokploy|push|merge|fusiona\w*|fusionar|"
    r"borra\w*|elimina\w*|delete\w*|remove|erase|wipe|destroy|destruye|reset\w*|sobrescribe\w*|overwrite|drop|"
    r"publica en produccion|publish to production|release"
    r")\b"
)

_NAMED_REPO_RE = re.compile(
    r"\b(?:en\s+)?(?:el\s+|the\s+|mi\s+|my\s+)?(?:repo|repos|repositorio|repository)\s+"
    r"(?:de\s+|del\s+|llamado\s+|called\s+)?([a-z0-9][a-z0-9_.-]*)"
)

_REPO_WORD_RE = re.compile(r"\b(repo|repos|repositorio|repository)\b")

_REPO_STOPWORDS: frozenset[str] = frozenset(
    {
        "este",
        "esta",
        "esto",
        "ese",
        "esa",
        "el",
        "la",
        "los",
        "las",
        "un",
        "una",
        "mi",
        "mis",
        "tu",
        "tus",
        "su",
        "sus",
        "this",
        "that",
        "these",
        "those",
        "the",
        "my",
        "our",
        "your",
        "local",
        "actual",
        "nuevo",
        "nueva",
        "new",
        "de",
        "del",
        "en",
        "a",
        "al",
        "con",
        "para",
        "que",
        "se",
        "lo",
        "repo",
        "repositorio",
    }
)


def _repo_name(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if "/" in raw or "\\" in raw:
            raw = re.split(r"[\\/]+", raw.rstrip("\\/"))[-1]
        return raw or None
    if isinstance(value, dict):
        for key in ("name", "repo", "repo_name"):
            name = _repo_name(value.get(key))
            if name:
                return name
        return None
    name = getattr(value, "name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    return None


def _context_repo(context: dict[str, Any]) -> str | None:
    for key in ("repo", "repo_name"):
        name = _repo_name(context.get(key))
        if name:
            return name
    return None


def _context_repo_names(context: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for key in ("repos", "repo_names", "repo_aliases"):
        value = context.get(key)
        if isinstance(value, (list, tuple, set)):
            for item in value:
                name = _repo_name(item)
                if name and name not in names:
                    names.append(name)
    return names


def _contains_word(text: str, word: str) -> bool:
    if not word:
        return False
    return bool(re.search(rf"(?<![a-z0-9_]){re.escape(word)}(?![a-z0-9_])", text))


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class IntentRouter:
    """Deterministic ES/EN intent classifier for Echo."""

    def __init__(
        self,
        mode: InteractionMode = InteractionMode.ACTIVE,
        assistant_names: tuple[str, ...] = ("echo",),
    ) -> None:
        self._mode = self._coerce_mode(mode)
        names = tuple(str(name).strip() for name in (assistant_names or ()) if str(name).strip())
        self.assistant_names = names
        self._wake_re = _build_wake_regex(names)

    # -- mode ------------------------------------------------------------

    @staticmethod
    def _coerce_mode(mode: InteractionMode | str) -> InteractionMode:
        if isinstance(mode, InteractionMode):
            return mode
        if isinstance(mode, str):
            raw = mode.strip().lower()
            try:
                return InteractionMode(raw)
            except ValueError:
                try:
                    return InteractionMode[raw.upper()]
                except KeyError:
                    pass
        raise ValueError(f"unknown interaction mode: {mode!r}")

    @property
    def mode(self) -> InteractionMode:
        return self._mode

    def set_mode(self, mode: InteractionMode | str) -> InteractionMode:
        self._mode = self._coerce_mode(mode)
        return self._mode

    @staticmethod
    def _mode_command_folded(folded: str) -> InteractionMode | None:
        bare = _bare(folded)
        if not bare:
            return None
        for pattern, mode in _MODE_PATTERNS:
            if pattern.search(bare):
                return mode
        return None

    def mode_command(self, text: str) -> InteractionMode | None:
        """Return the mode requested by a spoken command, if any."""

        if not isinstance(text, str) or not text.strip():
            return None
        return self._mode_command_folded(_fold(text))

    # -- repo resolution -------------------------------------------------

    def _resolve_repo(
        self,
        route: Route,
        bare: str,
        folded: str,
        context: dict[str, Any] | None,
    ) -> tuple[str | None, bool]:
        ctx = context if isinstance(context, dict) else {}
        ctx_repo = _context_repo(ctx)
        known: list[str] = []
        if ctx_repo:
            known.append(ctx_repo)
        for name in _context_repo_names(ctx):
            if name not in known:
                known.append(name)

        named: str | None = None
        for candidate in sorted(known, key=len, reverse=True):
            if _contains_word(bare, _fold(candidate)):
                named = candidate
                break
        if named is None:
            match = _NAMED_REPO_RE.search(folded)
            if match:
                candidate = match.group(1).strip(".-_")
                if candidate and candidate not in _REPO_STOPWORDS:
                    named = candidate

        has_repo_word = bool(_REPO_WORD_RE.search(bare))
        needs_confirmation = False

        if route is Route.SUBAGENT:
            target = named or ctx_repo
            if has_repo_word and target is None:
                needs_confirmation = True
            if _DESTRUCTIVE_RE.search(bare):
                needs_confirmation = True
            return target, needs_confirmation

        if named:
            return named, False
        if has_repo_word and ctx_repo and route is Route.INSTANT:
            return ctx_repo, False
        return None, False

    # -- classification --------------------------------------------------

    def classify(self, text: str, *, context: dict[str, Any] | None = None) -> RouteDecision:
        """Classify one utterance into a RouteDecision."""

        original = text if isinstance(text, str) else ""
        folded = _fold(original)
        if not folded:
            return RouteDecision(Route.IGNORE, ReasoningTier.LOW, confidence=0.99, reason="empty", text=original)

        addressed = False
        body_folded = folded
        if self._wake_re is not None:
            match = self._wake_re.match(folded)
            if match:
                addressed = True
                body_folded = folded[match.end():].strip()

        body_folded = re.sub(r"\s+", " ", body_folded).strip()
        body_bare = _bare(body_folded)

        mode = self._mode_command_folded(body_folded)
        if mode is not None:
            return RouteDecision(
                Route.CONTROL, ReasoningTier.LOW, confidence=0.97, reason="mode", text=original
            )

        if not body_bare:
            if addressed:
                return RouteDecision(Route.ANSWER, ReasoningTier.LOW, confidence=0.6, reason="wake", text=original)
            return RouteDecision(Route.IGNORE, ReasoningTier.LOW, confidence=0.99, reason="empty", text=original)

        if _is_noise(body_bare):
            return RouteDecision(Route.IGNORE, ReasoningTier.LOW, confidence=0.95, reason="noise", text=original)

        if _TRANSCRIPTION_STOP.search(body_bare):
            return RouteDecision(
                Route.CONTROL, ReasoningTier.LOW, confidence=0.96, reason="transcription_stop", text=original
            )

        if self._mode is InteractionMode.TRANSCRIBE:
            if _is_dry_control(body_bare):
                return RouteDecision(Route.CONTROL, ReasoningTier.LOW, confidence=0.9, reason="control", text=original)
            return RouteDecision(
                Route.TRANSCRIPTION, ReasoningTier.LOW, confidence=0.9, reason="transcribe_mode", text=original
            )

        if _TRANSCRIPTION_START.search(body_bare) or body_bare in _TRANSCRIPTION_BARE:
            return RouteDecision(
                Route.TRANSCRIPTION, ReasoningTier.LOW, confidence=0.95, reason="transcription", text=original
            )

        if _is_dry_control(body_bare):
            return RouteDecision(Route.CONTROL, ReasoningTier.LOW, confidence=0.92, reason="control", text=original)

        action = _classify_action(body_bare)
        if action is not None:
            route, reason, confidence = action
        else:
            explicit = bool(_ANSWER_EXPLICIT.search(body_bare))
            is_question = (
                explicit
                or body_folded.rstrip().endswith("?")
                or body_folded.startswith("¿")
                or bool(_QUESTION_START.match(body_bare))
            )
            route = Route.ANSWER
            reason = "question" if is_question else "answer"
            confidence = 0.9 if explicit else (0.85 if is_question else 0.65)

        tier = choose_tier(route, original) if route in (Route.ANSWER, Route.SUBAGENT) else ReasoningTier.LOW
        repo, needs_confirmation = self._resolve_repo(route, body_bare, body_folded, context)

        if self._mode is InteractionMode.PASSIVE and not addressed:
            is_command = route in (Route.INSTANT, Route.SUBAGENT, Route.CONTROL, Route.TRANSCRIPTION)
            is_short_answer = route is Route.ANSWER and len(body_bare.split()) <= 12
            if not is_command and not is_short_answer:
                return RouteDecision(
                    Route.IGNORE,
                    ReasoningTier.LOW,
                    confidence=0.8,
                    reason="ambient",
                    text=original,
                )

        return RouteDecision(
            route=route,
            tier=tier,
            confidence=confidence,
            reason=reason,
            text=original,
            repo=repo,
            needs_confirmation=needs_confirmation,
        )

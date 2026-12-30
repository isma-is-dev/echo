"""Model policy for Echo's voice orchestrator.

Echo plans with a single logical model family: DeepSeek V4.1 Flash 1214.
This module normalises the aliases used by the different providers, rejects
paid or unknown models, and maps reasoning tiers to the ``low``/``high``/``max``
effort values understood by OpenCode.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from .types import ReasoningTier, Route

CANONICAL_MODEL = "deepseek-v4.1-flash-1214"
CANONICAL_PRIMARY_MODEL = CANONICAL_MODEL
FREE_MODEL = "deepseek-v4.1-flash-free"
CANONICAL_FREE_MODEL = FREE_MODEL

DEFAULT_FREE_MODELS: tuple[str, ...] = (
    "deepseek-v4.1-flash-free",
    "opencode/deepseek-v4.1-flash-free",
    "deepseek/deepseek-v4.1-flash-free",
)

# Aliases that resolve to the canonical primary logical model.
_PRIMARY_ALIASES: dict[str, str] = {
    "deepseek-v4.1-flash-1214": CANONICAL_MODEL,
    "deepseek-v4.1-flash": CANONICAL_MODEL,
}

# Free provider-qualified IDs stay distinct so the fallback chain can try each
# provider route in turn.
_FREE_ALIASES: dict[str, str] = {model: model for model in DEFAULT_FREE_MODELS}

_KNOWN_ALIASES: dict[str, str] = {**_PRIMARY_ALIASES, **_FREE_ALIASES}

_PAID_MARKERS: tuple[str, ...] = (
    "claude",
    "gpt",
    "o1",
    "o3",
    "o4",
    "anthropic",
    "openai",
    "opencode-go",
    "gemini",
    "google",
    "mistral",
    "llama",
    "grok",
    "xai",
    "cursor",
    "copilot",
    "azure",
    "bedrock",
    "vertex",
    "perplexity",
    "cohere",
    "deepseek-r1",
)

_PAID_PROVIDERS: frozenset[str] = frozenset(
    {
        "anthropic",
        "openai",
        "opencode-go",
        "google",
        "gemini",
        "mistral",
        "xai",
        "azure",
        "bedrock",
        "vertex",
        "cohere",
        "perplexity",
        "cursor",
    }
)


class ModelPolicyError(ValueError):
    """Raised when a model or reasoning tier violates Echo's model policy."""


@dataclass(frozen=True)
class ModelChoice:
    """A concrete model to call, with its tier and effort hint."""

    model: str
    tier: ReasoningTier
    reasoning_effort: str
    fallback: bool = False


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped.casefold()).strip()


def _looks_paid(raw: str) -> bool:
    if "/" in raw:
        provider = raw.partition("/")[0]
        if provider in _PAID_PROVIDERS:
            return True
    for marker in _PAID_MARKERS:
        if raw == marker or raw.startswith((f"{marker}-", f"{marker}/", f"{marker}:", f"{marker}.", f"{marker}_")):
            return True
    return False


def _coerce_tier(tier: ReasoningTier | str) -> ReasoningTier:
    if isinstance(tier, ReasoningTier):
        return tier
    if isinstance(tier, str):
        raw = tier.strip().lower()
        try:
            return ReasoningTier(raw)
        except ValueError:
            try:
                return ReasoningTier[raw.upper()]
            except KeyError:
                pass
    raise ModelPolicyError(f"unknown reasoning tier: {tier!r}")


def _coerce_route(route: Route | str) -> Route:
    if isinstance(route, Route):
        return route
    if isinstance(route, str):
        raw = route.strip().lower()
        try:
            return Route(raw)
        except ValueError:
            try:
                return Route[raw.upper()]
            except KeyError:
                pass
    raise ModelPolicyError(f"unknown route: {route!r}")


_REASONING_RE = re.compile(
    r"\b("
    r"analiz\w*|analisis|analy[sz]\w*|"
    r"explic\w*|explain\w*|"
    r"compar(a|ar|e|en|acion|aciones|ando|ado|ison|isons|ing|ed|ative)\b|"
    r"planific\w*|planificacion|plan(es|ear|ning|ned)?\b|"
    r"razon\w*|reason\w*|"
    r"evalu\w*|evaluat\w*|"
    r"justific\w*|argument\w*|"
    r"resum\w*|summar\w*|"
    r"traduc\w*|translat\w*|"
    r"calcul\w*|calculat\w*|"
    r"por que|why"
    r")\b"
)

_COMPLEXITY_RE = re.compile(
    r"\b("
    r"refactor\w*|"
    r"arquitectur\w*|architect\w*|"
    r"migra\w*|migrat\w*|"
    r"varios (archivos|ficheros|modulos|componentes|servicios)|"
    r"multiples (archivos|ficheros|modulos)|multiple files|multi file|multifile|"
    r"todos los (archivos|ficheros)|all files|"
    r"toda la (app|aplicacion)|whole app|entire app|full app|la app entera|"
    r"todo el (codebase|proyecto|repo)|whole codebase|entire codebase|"
    r"investiga\w*|investigat\w*|research\w*|"
    r"disen\w*|design\w*|redisen\w*|redesign\w*|"
    r"planific\w*|planificacion|plan\b|roadmap|"
    r"complej\w*|complex\w*|"
    r"audita\w*|audit\w*|"
    r"optimiza\w*|optimiz\w*|"
    r"end to end|de principio a fin"
    r")\b"
)


def choose_tier(route: Route | str, text: str = "") -> ReasoningTier:
    """Pick the reasoning tier for a route and utterance."""

    resolved = _coerce_route(route)
    if resolved is Route.INSTANT:
        return ReasoningTier.LOW
    folded = _fold(text if isinstance(text, str) else "")
    if resolved is Route.SUBAGENT:
        if _COMPLEXITY_RE.search(folded):
            return ReasoningTier.MAX
        return ReasoningTier.HIGH
    if resolved is Route.ANSWER:
        if _REASONING_RE.search(folded):
            return ReasoningTier.HIGH
        return ReasoningTier.LOW
    return ReasoningTier.LOW


class ModelPolicy:
    """Allowlist and fallback policy for Echo's planner model."""

    def __init__(
        self,
        primary: str = CANONICAL_MODEL,
        allow_free_fallback: bool = True,
        free_models: Iterable[str] | None = None,
    ) -> None:
        if not isinstance(primary, str) or not primary.strip():
            raise ModelPolicyError("primary model must be a non-empty string")
        self.primary = primary.strip()
        self.allow_free_fallback = bool(allow_free_fallback)
        candidates = DEFAULT_FREE_MODELS if free_models is None else tuple(free_models)
        self.free_models = self._normalise_free_models(candidates)

    @staticmethod
    def _normalise_free_models(candidates: Iterable[str]) -> tuple[str, ...]:
        result: list[str] = []
        for item in candidates:
            if not isinstance(item, str):
                continue
            raw = item.strip().lower()
            if not raw:
                continue
            resolved = _FREE_ALIASES.get(raw)
            if resolved is None:
                # Custom free IDs are tolerated only when they are not paid and
                # explicitly advertise themselves as free.
                if _looks_paid(raw) or raw in _PRIMARY_ALIASES or "free" not in raw:
                    continue
                resolved = raw
            if resolved not in result:
                result.append(resolved)
        return tuple(result)

    def check(self, model: str, *, fallback: bool = False) -> str:
        """Normalise and validate a model ID against the policy allowlist."""

        if not isinstance(model, str) or not model.strip():
            raise ModelPolicyError("model must be a non-empty string")
        raw = model.strip().lower()
        resolved = _KNOWN_ALIASES.get(raw)
        if resolved is None and raw in self.free_models:
            resolved = raw
        if resolved is None:
            if _looks_paid(raw):
                raise ModelPolicyError(f"paid or disallowed provider model: {model!r}")
            raise ModelPolicyError(f"model not allowed by policy: {model!r}")

        is_primary = resolved == CANONICAL_MODEL
        is_free = not is_primary and (resolved in _FREE_ALIASES.values() or resolved in self.free_models)
        if is_free:
            if resolved not in self.free_models:
                raise ModelPolicyError(f"model not allowed by policy: {model!r}")
            if fallback and not self.allow_free_fallback:
                raise ModelPolicyError("free fallback models are disabled")
            return resolved
        if fallback:
            raise ModelPolicyError(f"fallback requires a free model, got: {model!r}")
        return resolved

    def _primary_choice(self, tier: ReasoningTier, effort: str) -> ModelChoice | None:
        try:
            normalized = self.check(self.primary)
        except ModelPolicyError:
            return None
        if normalized == CANONICAL_MODEL:
            return ModelChoice(normalized, tier, effort, fallback=False)
        if normalized in self.free_models and self.allow_free_fallback:
            return ModelChoice(normalized, tier, effort, fallback=True)
        return None

    def fallback_chain(self, tier: ReasoningTier | str) -> tuple[ModelChoice, ...]:
        """Return the ordered primary + free fallbacks, never paid models."""

        resolved_tier = _coerce_tier(tier)
        effort = resolved_tier.value
        choices: list[ModelChoice] = []
        primary = self._primary_choice(resolved_tier, effort)
        if primary is not None:
            choices.append(primary)
        if self.allow_free_fallback:
            for model in self.free_models:
                if all(existing.model != model for existing in choices):
                    choices.append(ModelChoice(model, resolved_tier, effort, fallback=True))
        if not choices:
            raise ModelPolicyError(f"no allowed model available (primary={self.primary!r})")
        return tuple(choices)

    def model_for(self, tier: ReasoningTier | str) -> ModelChoice:
        """Return the preferred model choice for a tier."""

        return self.fallback_chain(tier)[0]

    def assert_provider_policy(self, model: str, tier: ReasoningTier | str) -> ModelChoice:
        """Validate a model/tier pair and return the concrete choice."""

        resolved_tier = _coerce_tier(tier)
        normalized = self.check(model)
        is_free = normalized in self.free_models and normalized != CANONICAL_MODEL
        if is_free and not self.allow_free_fallback:
            raise ModelPolicyError("free models are disabled by policy")
        return ModelChoice(normalized, resolved_tier, resolved_tier.value, fallback=is_free)

    def check_config_model(self, model: str) -> str:
        """Validate a configured model ID for integration code."""

        return self.assert_provider_policy(model, ReasoningTier.LOW).model

    def choose_tier(self, route: Route | str, text: str = "") -> ReasoningTier:
        return choose_tier(route, text)


__all__ = [
    "CANONICAL_FREE_MODEL",
    "CANONICAL_MODEL",
    "CANONICAL_PRIMARY_MODEL",
    "DEFAULT_FREE_MODELS",
    "FREE_MODEL",
    "ModelChoice",
    "ModelPolicy",
    "ModelPolicyError",
    "choose_tier",
]

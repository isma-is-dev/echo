from __future__ import annotations

import pytest

from freefall.orchestrator.model_policy import (
    CANONICAL_MODEL,
    DEFAULT_FREE_MODELS,
    ModelChoice,
    ModelPolicy,
    ModelPolicyError,
    choose_tier,
)
from freefall.orchestrator.types import ReasoningTier, Route


def test_canonical_model_and_primary_aliases():
    policy = ModelPolicy()
    assert CANONICAL_MODEL == "deepseek-v4.1-flash-1214"
    assert policy.check("deepseek-v4.1-flash-1214") == "deepseek-v4.1-flash-1214"
    assert policy.check("deepseek-v4.1-flash") == "deepseek-v4.1-flash-1214"
    assert policy.check("  DeepSeek-V4.1-Flash-1214  ") == "deepseek-v4.1-flash-1214"


@pytest.mark.parametrize(
    "alias",
    [
        "deepseek-v4.1-flash-free",
        "opencode/deepseek-v4.1-flash-free",
        "deepseek/deepseek-v4.1-flash-free",
    ],
)
def test_free_aliases_are_accepted(alias):
    policy = ModelPolicy()
    assert policy.check(alias) == alias
    assert policy.check(alias, fallback=True) == alias
    assert policy.check(alias.upper(), fallback=True) == alias


@pytest.mark.parametrize(
    "paid",
    [
        "claude-3-5-sonnet",
        "claude-opus-4",
        "gpt-4o",
        "gpt-5",
        "anthropic:claude-3",
        "openai:gpt-4o",
        "opencode-go/deepseek-v4.1-flash-1214",
        "opencode-go/deepseek-v4.1-flash-free",
        "gemini-2.5-pro",
        "google/gemini-pro",
        "mistral-large",
        "o1-mini",
    ],
)
def test_paid_models_are_rejected(paid):
    policy = ModelPolicy()
    with pytest.raises(ModelPolicyError, match="paid|disallowed"):
        policy.check(paid)
    with pytest.raises(ModelPolicyError):
        policy.check(paid, fallback=True)


@pytest.mark.parametrize("unknown", ["", "   ", "llama-3", "my-custom-model", "deepseek-v3", None])
def test_unknown_or_empty_models_are_rejected(unknown):
    policy = ModelPolicy()
    with pytest.raises(ModelPolicyError):
        policy.check(unknown)  # type: ignore[arg-type]


def test_fallback_only_accepts_free_allowlist():
    policy = ModelPolicy()
    with pytest.raises(ModelPolicyError, match="free"):
        policy.check("deepseek-v4.1-flash-1214", fallback=True)
    with pytest.raises(ModelPolicyError, match="free"):
        policy.check("deepseek-v4.1-flash", fallback=True)


def test_free_fallback_can_be_disabled():
    policy = ModelPolicy(allow_free_fallback=False)
    with pytest.raises(ModelPolicyError, match="disabled"):
        policy.check("deepseek-v4.1-flash-free", fallback=True)
    chain = policy.fallback_chain(ReasoningTier.HIGH)
    assert [choice.model for choice in chain] == [CANONICAL_MODEL]
    assert chain[0].fallback is False
    with pytest.raises(ModelPolicyError):
        policy.assert_provider_policy("deepseek-v4.1-flash-free", ReasoningTier.LOW)


def test_free_models_are_configurable_and_paid_ones_are_filtered():
    policy = ModelPolicy(free_models=("opencode/deepseek-v4.1-flash-free", "gpt-4o", "claude-3"))
    assert policy.free_models == ("opencode/deepseek-v4.1-flash-free",)
    assert policy.check("opencode/deepseek-v4.1-flash-free", fallback=True) == "opencode/deepseek-v4.1-flash-free"
    with pytest.raises(ModelPolicyError):
        policy.check("deepseek-v4.1-flash-free", fallback=True)
    chain = policy.fallback_chain(ReasoningTier.LOW)
    assert [choice.model for choice in chain] == [CANONICAL_MODEL, "opencode/deepseek-v4.1-flash-free"]

    empty = ModelPolicy(free_models=())
    assert empty.free_models == ()
    with pytest.raises(ModelPolicyError):
        empty.check("deepseek-v4.1-flash-free")

    custom = ModelPolicy(free_models=("my-free-model",))
    assert custom.check("my-free-model", fallback=True) == "my-free-model"


def test_default_free_models_constant():
    assert DEFAULT_FREE_MODELS == (
        "deepseek-v4.1-flash-free",
        "opencode/deepseek-v4.1-flash-free",
        "deepseek/deepseek-v4.1-flash-free",
    )


@pytest.mark.parametrize(
    ("tier", "effort"),
    [
        (ReasoningTier.LOW, "low"),
        (ReasoningTier.HIGH, "high"),
        (ReasoningTier.MAX, "max"),
        ("low", "low"),
        ("HIGH", "high"),
        (" max ", "max"),
    ],
)
def test_model_for_tier(tier, effort):
    policy = ModelPolicy()
    choice = policy.model_for(tier)
    assert isinstance(choice, ModelChoice)
    assert choice.model == CANONICAL_MODEL
    assert choice.tier is ReasoningTier(effort)
    assert choice.reasoning_effort == effort
    assert choice.fallback is False


def test_model_for_rejects_unknown_tier():
    policy = ModelPolicy()
    with pytest.raises(ModelPolicyError):
        policy.model_for("extreme")


def test_fallback_chain_starts_with_primary_then_free_only():
    policy = ModelPolicy()
    for tier in ReasoningTier:
        chain = policy.fallback_chain(tier)
        assert chain[0] == ModelChoice(CANONICAL_MODEL, tier, tier.value, fallback=False)
        assert len(chain) == 1 + len(DEFAULT_FREE_MODELS)
        assert [choice.model for choice in chain[1:]] == list(DEFAULT_FREE_MODELS)
        assert all(choice.fallback for choice in chain[1:])
        assert all(choice.tier is tier and choice.reasoning_effort == tier.value for choice in chain)
        assert all("free" in choice.model for choice in chain[1:])
        assert all("claude" not in choice.model and "gpt" not in choice.model for choice in chain)


def test_primary_paid_falls_back_to_free_but_never_includes_paid():
    policy = ModelPolicy(primary="claude-3-5-sonnet", allow_free_fallback=True)
    choice = policy.model_for(ReasoningTier.LOW)
    assert choice.model == "deepseek-v4.1-flash-free"
    assert choice.fallback is True
    chain = policy.fallback_chain(ReasoningTier.LOW)
    assert all("claude" not in item.model for item in chain)
    assert [item.model for item in chain] == list(DEFAULT_FREE_MODELS)

    no_fallback = ModelPolicy(primary="gpt-4o", allow_free_fallback=False)
    with pytest.raises(ModelPolicyError):
        no_fallback.model_for(ReasoningTier.LOW)


def test_assert_provider_policy_and_check_config_model():
    policy = ModelPolicy()
    choice = policy.assert_provider_policy("deepseek-v4.1-flash", ReasoningTier.MAX)
    assert choice == ModelChoice(CANONICAL_MODEL, ReasoningTier.MAX, "max", fallback=False)

    free_choice = policy.assert_provider_policy("opencode/deepseek-v4.1-flash-free", "low")
    assert free_choice.model == "opencode/deepseek-v4.1-flash-free"
    assert free_choice.fallback is True
    assert free_choice.reasoning_effort == "low"

    assert policy.check_config_model("deepseek-v4.1-flash") == CANONICAL_MODEL
    with pytest.raises(ModelPolicyError):
        policy.check_config_model("openai:gpt-4o")
    with pytest.raises(ModelPolicyError):
        policy.assert_provider_policy("deepseek-v4.1-flash", "bogus")


def test_model_choice_is_frozen():
    choice = ModelChoice(CANONICAL_MODEL, ReasoningTier.LOW, "low")
    with pytest.raises(Exception):
        choice.model = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "text",
    [
        "abre github.com",
        "haz una captura",
        "escribe hola",
        "abre la web por favor",
    ],
)
def test_choose_tier_instant_is_low(text):
    assert choose_tier(Route.INSTANT, text) is ReasoningTier.LOW
    assert ModelPolicy().choose_tier("instant", text) is ReasoningTier.LOW


@pytest.mark.parametrize(
    "text",
    [
        "qué hora es",
        "hola",
        "qué ves",
        "cómo va el proyecto",
        "what time is it",
    ],
)
def test_choose_tier_answer_low(text):
    assert choose_tier(Route.ANSWER, text) is ReasoningTier.LOW


@pytest.mark.parametrize(
    "text",
    [
        "analiza esto",
        "explícame cómo funciona",
        "compara las dos opciones",
        "planifica la semana",
        "por qué falla",
        "analyze this",
        "explain how it works",
        "compare both options",
        "plan the work",
    ],
)
def test_choose_tier_answer_analysis_is_high(text):
    assert choose_tier(Route.ANSWER, text) is ReasoningTier.HIGH


@pytest.mark.parametrize(
    "text",
    [
        "implementa un botón de login",
        "arregla el bug del carrito",
        "haz un commit",
        "fix the bug",
        "implement login",
        "add a feature",
    ],
)
def test_choose_tier_subagent_default_is_high(text):
    assert choose_tier(Route.SUBAGENT, text) is ReasoningTier.HIGH


@pytest.mark.parametrize(
    "text",
    [
        "refactoriza el módulo de pagos",
        "cambia la arquitectura de la app",
        "haz una migración a PostgreSQL",
        "cambia varios archivos",
        "revisa toda la app",
        "investiga por qué falla",
        "diseña el nuevo flujo",
        "planifica la implementación",
        "esto es muy complejo",
        "refactor the payment module",
        "migrate several files",
        "investigate the whole app",
        "design the architecture",
        "complex migration across multiple files",
    ],
)
def test_choose_tier_subagent_complexity_is_max(text):
    assert choose_tier(Route.SUBAGENT, text) is ReasoningTier.MAX


@pytest.mark.parametrize("route", [Route.TRANSCRIPTION, Route.CONTROL, Route.IGNORE])
def test_choose_tier_other_routes_are_low(route):
    assert choose_tier(route, "refactoriza toda la app compleja") is ReasoningTier.LOW


def test_choose_tier_accepts_strings_and_rejects_unknown():
    assert choose_tier("subagent", "implementa esto") is ReasoningTier.HIGH
    assert choose_tier("ANSWER", "qué hora es") is ReasoningTier.LOW
    with pytest.raises(ModelPolicyError):
        choose_tier("nope", "hola")

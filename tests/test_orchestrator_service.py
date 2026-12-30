"""Tests for the orchestrator facade: repo resolution, model policy and requests."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from freefall.orchestrator.model_policy import ModelPolicy, ModelPolicyError
from freefall.orchestrator.repo_registry import RepoConfig, RepoRegistry
from freefall.orchestrator.service import OrchestratorService
from freefall.orchestrator.types import ReasoningTier


def _service(tmp_path, **cfg_overrides):
    reg = RepoRegistry(tmp_path / "repos.json")
    reg.add(
        RepoConfig(
            name="Atlas",
            path=str(tmp_path / "Atlas"),
            aliases=("la web de Zemios", "atlas"),
            base_branch="develop",
            test_command="npm test",
            build_command="npm run build",
            preview_command="npm run dev",
        )
    )
    values = {
        "orchestrator_opencode_provider": "opencode",
        "orchestrator_opencode_model": "deepseek-v4.1-flash-free",
    }
    values.update(cfg_overrides)
    cfg = SimpleNamespace(**values)
    return OrchestratorService(cfg, policy=ModelPolicy(), registry=reg)


def test_opencode_model_ref_uses_tier_variant(tmp_path):
    svc = _service(tmp_path)
    assert svc.opencode_model_ref(ReasoningTier.LOW) == {
        "providerID": "opencode",
        "id": "deepseek-v4.1-flash-free",
        "variant": "low",
    }
    assert svc.opencode_model_ref("max")["variant"] == "max"


def test_opencode_model_ref_rejects_paid_provider(tmp_path):
    svc = _service(tmp_path, orchestrator_opencode_model="claude-haiku-5-5")
    with pytest.raises(ModelPolicyError):
        svc.opencode_model_ref(ReasoningTier.HIGH)


def test_resolve_repo_by_alias_and_build_request(tmp_path):
    svc = _service(tmp_path)
    repo = svc.resolve_repo("Hazme cambios en la web de Zemios: cambia el hero", {})
    assert repo is not None and repo.name == "Atlas"
    req = svc.build_request(
        instruction="Cambia el hero de la web de Zemios",
        repo=repo,
        context={"front_title": "Atlas - Chrome", "url": "http://localhost:4321"},
        tier=ReasoningTier.HIGH,
        images=[{"name": "pantalla.jpg", "bytes": b"jpeg"}],
    )
    assert req.repo_name == "Atlas" and req.repo_path == repo.path
    assert req.branch.startswith("echo/")
    assert req.model_ref == {"providerID": "opencode", "id": "deepseek-v4.1-flash-free", "variant": "high"}
    assert req.context["test_command"] == "npm test"
    assert req.context["front_title"] == "Atlas - Chrome"
    assert req.images and req.images[0]["name"] == "pantalla.jpg"


def test_resolve_repo_unknown_returns_none(tmp_path):
    svc = _service(tmp_path)
    assert svc.resolve_repo("Hazme cambios en este repo", {"front_title": "Bloc de notas"}) is None


def test_resolve_repo_analysis_falls_back_to_single_repo(tmp_path):
    svc = _service(tmp_path)
    repo = svc.resolve_repo("Analiza la conversación", {"kind": "conversation_analysis", "analysis_only": True})
    assert repo is not None and repo.name == "Atlas"

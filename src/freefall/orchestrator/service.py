"""High-level orchestrator facade: repo resolution, model policy and OpenCode jobs.

Live integration (LocalLiveBackend + LiveAgent) talks to this module so the
router, registry, model policy and bridge stay independently testable.
"""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path
from typing import Any

from .model_policy import ModelChoice, ModelPolicy
from .opencode_bridge import CodeTask, CodeTaskRequest, OpenCodeBridge, discover_service
from .repo_registry import RepoConfig, RepoRegistry
from .types import ReasoningTier


def _title_from_instruction(instruction: str, limit: int = 72) -> str:
    text = re.sub(r"\s+", " ", (instruction or "").strip())
    if not text:
        return "Tarea de código"
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class OrchestratorService:
    """Facade shared by the voice routes and tests."""

    def __init__(
        self,
        cfg=None,
        *,
        policy: ModelPolicy | None = None,
        registry: RepoRegistry | None = None,
        bridge: OpenCodeBridge | None = None,
    ):
        self.cfg = cfg
        self.policy = policy or ModelPolicy()
        repos_file = (getattr(cfg, "orchestrator_repos_file", "") if cfg is not None else "") or ""
        repos_file = repos_file.strip() or os.environ.get("ECHO_REPOS_FILE", "").strip()
        self.registry = registry or RepoRegistry(Path(repos_file) if repos_file else None)
        self._bridge = bridge
        root = (getattr(cfg, "orchestrator_worktree_root", "") if cfg is not None else "") or ""
        root = root.strip() or os.environ.get("ECHO_WORKTREE_ROOT", "").strip()
        self._worktree_root = root or None
        provider = (getattr(cfg, "orchestrator_opencode_provider", "") if cfg is not None else "") or ""
        self._opencode_provider = provider.strip() or os.environ.get("ECHO_OPENCODE_PROVIDER", "opencode").strip() or "opencode"
        model = (getattr(cfg, "orchestrator_opencode_model", "") if cfg is not None else "") or ""
        self._opencode_model = model.strip() or os.environ.get("ECHO_OPENCODE_MODEL", "deepseek-v4.1-flash-free").strip()
        self.last_model_resolution: Any = None

    # ------------------------------------------------------------------ repos
    def _repo_from_path(self, raw_path: str | None) -> RepoConfig | None:
        if not raw_path:
            return None
        root = self.registry.git_root(raw_path)
        if not root:
            return None
        try:
            resolved = str(Path(root).resolve())
        except OSError:
            resolved = str(root)
        for repo in self.registry.list():
            try:
                if str(Path(repo.path).resolve()).casefold() == resolved.casefold():
                    return repo
            except OSError:
                continue
        return RepoConfig(name=Path(resolved).name, path=resolved)

    def resolve_repo(self, instruction: str, context: dict[str, Any] | None = None, repo_hint: str | None = None) -> RepoConfig | None:
        ctx = context or {}
        if repo_hint:
            found = self.registry.get(repo_hint) or self.registry.resolve(repo_hint)
            if found is not None:
                return found
        # An explicitly named repo in the sentence beats the foreground cwd:
        # "hazme cambios en Atlas" while the terminal sits in another repo.
        found = self.registry.resolve(instruction)
        if found is not None:
            return found
        for key in ("repo_path", "cwd", "path"):
            found = self._repo_from_path(ctx.get(key) if isinstance(ctx.get(key), str) else None)
            if found is not None:
                return found
        found = self.registry.detect_from_context(ctx)
        if found is not None:
            return found
        if ctx.get("analysis_only") or ctx.get("kind") == "conversation_analysis":
            repos = self.registry.list()
            if len(repos) == 1:
                return repos[0]
        return None

    def branch_for(self, repo: RepoConfig, instruction: str) -> str:
        return self.registry.branch_for(repo, instruction)

    # ------------------------------------------------------------------ models
    def tier_choice(self, tier: ReasoningTier | str) -> ModelChoice:
        return self.policy.model_for(tier)

    def opencode_model_ref(self, tier: ReasoningTier | str) -> dict[str, str]:
        level = tier if isinstance(tier, ReasoningTier) else ReasoningTier(str(tier).lower())
        # The OpenCode session must also stay on the allowed DeepSeek Flash
        # family; a misconfigured paid model fails loudly instead of leaking.
        self.policy.check(self._opencode_model)
        return {
            "providerID": self._opencode_provider,
            "id": self._opencode_model,
            "variant": level.value,
        }

    async def resolve_opencode_model_ref(self, tier: ReasoningTier | str) -> dict[str, Any]:
        """Return a model ref compatible with the running OpenCode dev service.

        Static policy is checked first. When the bridge can query `/api/model`
        (OpenCode dev renames free models/variants often), the desired model
        and variant are resolved against the live catalog; the fallback is
        limited to free models (never opencode-go or paid providers). If the
        catalog is unavailable the static policy ref is used unchanged.
        """
        level = tier if isinstance(tier, ReasoningTier) else ReasoningTier(str(tier).lower())
        base = self.opencode_model_ref(level)
        bridge = self._bridge
        if bridge is None:
            try:
                bridge = self._make_bridge()
            except Exception:
                return base
        resolver = getattr(bridge, "resolve_model_ref", None)
        if resolver is None:
            return base
        fallback_ids: list[str] = []
        for model in getattr(self.policy, "free_models", ()) or ():
            candidate = str(model).split("/", 1)[-1].strip()
            if candidate and candidate not in fallback_ids:
                fallback_ids.append(candidate)
        try:
            resolution = await resolver(
                base,
                fallback_ids=tuple(fallback_ids),
                allow_any_free=True,
            )
        except Exception:
            return base
        self.last_model_resolution = resolution
        model_ref = getattr(resolution, "model_ref", None)
        if getattr(resolution, "available", False) and isinstance(model_ref, dict) and model_ref:
            merged = dict(base)
            merged.update(model_ref)
            return merged
        return base

    # ------------------------------------------------------------------ bridge
    def _make_bridge(self) -> OpenCodeBridge:
        if self._bridge is not None:
            return self._bridge
        endpoint = discover_service()
        if endpoint is None:
            raise RuntimeError(
                "OpenCode local service no disponible: falta ~/.local/state/opencode/service.json o no está arrancado."
            )
        self._bridge = OpenCodeBridge(endpoint, worktree_root=self._worktree_root)
        return self._bridge

    def build_request(
        self,
        *,
        instruction: str,
        repo: RepoConfig,
        context: dict[str, Any] | None = None,
        tier: ReasoningTier | str,
        images: list[dict[str, Any]] | None = None,
        title: str = "",
        model_ref: dict[str, Any] | None = None,
    ) -> CodeTaskRequest:
        level = tier if isinstance(tier, ReasoningTier) else ReasoningTier(str(tier).lower())
        ctx = dict(context or {})
        commands = {
            "test_command": getattr(repo, "test_command", ""),
            "build_command": getattr(repo, "build_command", ""),
            "preview_command": getattr(repo, "preview_command", ""),
            "deploy_command": getattr(repo, "deploy_command", ""),
            "preview_url": getattr(repo, "preview_url", ""),
        }
        for key, value in commands.items():
            if value and not ctx.get(key):
                ctx[key] = value
        branch = self.branch_for(repo, instruction)
        kwargs: dict[str, Any] = {
            "prompt": instruction,
            "repo_path": repo.path,
            "repo_name": repo.name,
            "title": title or _title_from_instruction(instruction),
            "base_branch": getattr(repo, "base_branch", "main") or "main",
            "branch": branch,
            "model_ref": dict(model_ref) if model_ref else self.opencode_model_ref(level),
            "context": ctx,
            "images": list(images or []),
            "tier": level.value,
        }
        agent = os.environ.get("ECHO_OPENCODE_AGENT", "").strip()
        if agent:
            kwargs["agent"] = agent
        if self._worktree_root:
            kwargs["worktree_root"] = self._worktree_root
        # Tolerate older CodeTaskRequest definitions without optional fields.
        fields = getattr(CodeTaskRequest, "__dataclass_fields__", {})
        kwargs = {k: v for k, v in kwargs.items() if k in fields}
        return CodeTaskRequest(**kwargs)

    async def start_task(self, request: CodeTaskRequest) -> CodeTask:
        return await self._make_bridge().start_task(request)

    async def wait_task(self, task: CodeTask, timeout: float | None = None, on_progress=None) -> CodeTask:
        bridge = self._make_bridge()
        if on_progress is not None:
            try:
                accepts = "on_progress" in inspect.signature(bridge.wait_task).parameters
            except (TypeError, ValueError):
                accepts = False
            if accepts:
                return await bridge.wait_task(task, timeout=timeout, on_progress=on_progress)
        return await bridge.wait_task(task, timeout=timeout)

    async def interrupt(self, session_id: str) -> bool:
        return await self._make_bridge().interrupt(session_id, resume=False)

    async def aclose(self) -> None:
        if self._bridge is not None:
            await self._bridge.aclose()

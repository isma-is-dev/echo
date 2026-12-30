from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from freefall.orchestrator.repo_registry import (
    RepoConfig,
    RepoRegistry,
    RepoRegistryError,
    default_repos_path,
)


def _make_repo(name: str = "echo", path: str = "", aliases: tuple[str, ...] = ()) -> RepoConfig:
    return RepoConfig(
        name=name,
        path=path,
        aliases=aliases,
        base_branch="develop",
        test_command="pytest -q",
        build_command="npm run build",
        preview_command="npm run preview",
        deploy_command="./deploy.ps1",
        preview_url="https://echo.example.com",
    )


# ---------------------------------------------------------------------------
# RepoConfig
# ---------------------------------------------------------------------------


def test_repo_config_defaults():
    repo = RepoConfig(name="echo", path="/tmp/echo")
    assert repo.aliases == ()
    assert repo.base_branch == "main"
    assert repo.test_command == ""
    assert repo.build_command == ""
    assert repo.preview_command == ""
    assert repo.deploy_command == ""
    assert repo.preview_url == ""


def test_repo_config_roundtrip():
    repo = _make_repo("echo", r"C:\code\echo", ("echo-voice", "voice"))
    data = repo.to_dict()
    assert data["name"] == "echo"
    assert data["aliases"] == ["echo-voice", "voice"]
    assert data["base_branch"] == "develop"
    assert data["test_command"] == "pytest -q"
    assert data["preview_url"] == "https://echo.example.com"

    restored = RepoConfig.from_dict(data)
    assert restored == repo
    assert isinstance(restored.aliases, tuple)


def test_repo_config_from_dict_tolerates_aliases_string_and_missing_fields():
    repo = RepoConfig.from_dict({"name": "echo", "path": "/tmp/echo", "aliases": "a, b ,, c"})
    assert repo.aliases == ("a", "b", "c")
    assert repo.base_branch == "main"


@pytest.mark.parametrize("payload", [{}, {"name": ""}, {"name": 3}, "echo"])
def test_repo_config_from_dict_rejects_invalid(payload):
    with pytest.raises(ValueError):
        RepoConfig.from_dict(payload)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Registry path / persistence
# ---------------------------------------------------------------------------


def test_default_path_uses_env(monkeypatch, tmp_path):
    target = tmp_path / "custom" / "repos.json"
    monkeypatch.setenv("ECHO_REPOS_FILE", str(target))
    assert default_repos_path() == target
    assert RepoRegistry().path == target


def test_default_path_without_env(monkeypatch):
    monkeypatch.delenv("ECHO_REPOS_FILE", raising=False)
    assert default_repos_path() == Path.home() / ".config" / "freefall" / "repos.json"


def test_missing_file_is_empty(tmp_path):
    registry = RepoRegistry(tmp_path / "missing.json")
    assert registry.list() == []
    assert registry.get("echo") is None
    assert registry.resolve("echo") is None


def test_add_list_get_remove_and_persist(tmp_path):
    path = tmp_path / "nested" / "repos.json"
    registry = RepoRegistry(path)
    echo = _make_repo("echo", str(tmp_path / "echo"), ("echo-voice", "voice"))
    atlas = _make_repo("atlas", str(tmp_path / "atlas"), ("web",))

    assert registry.add(echo) == echo
    assert registry.add(atlas) == atlas
    assert registry.list() == [echo, atlas]
    assert registry.get("echo") == echo
    assert registry.get("ECHO") == echo
    assert registry.get("echo-voice") == echo
    assert registry.get("voice") == echo
    assert registry.get("missing") is None

    reloaded = RepoRegistry(path)
    assert reloaded.list() == [echo, atlas]

    assert reloaded.remove("echo-voice") is True
    assert reloaded.list() == [atlas]
    assert reloaded.remove("echo") is False
    assert RepoRegistry(path).list() == [atlas]


def test_add_duplicate_requires_replace(tmp_path):
    registry = RepoRegistry(tmp_path / "repos.json")
    registry.add(_make_repo("echo", "/tmp/a"))
    with pytest.raises(RepoRegistryError):
        registry.add(_make_repo("ECHO", "/tmp/b"))
    updated = _make_repo("echo", "/tmp/b", ("voice",))
    assert registry.add(updated, replace=True) == updated
    assert registry.list() == [updated]


def test_add_accepts_dict(tmp_path):
    registry = RepoRegistry(tmp_path / "repos.json")
    repo = registry.add({"name": "atlas", "path": "/tmp/atlas", "aliases": ["web"]})
    assert isinstance(repo, RepoConfig)
    assert repo.aliases == ("web",)
    assert registry.get("atlas") == repo


def test_corrupt_file_is_tolerated(tmp_path):
    path = tmp_path / "repos.json"
    path.write_text("{not valid json", encoding="utf-8")
    registry = RepoRegistry(path)
    assert registry.list() == []
    assert registry.load() == []

    path.write_text('"just a string"', encoding="utf-8")
    assert RepoRegistry(path).list() == []

    path.write_text(json.dumps([{"name": "ok", "path": "/tmp/ok"}, {"bad": True}, 42]), encoding="utf-8")
    registry = RepoRegistry(path)
    assert [repo.name for repo in registry.list()] == ["ok"]


def test_bare_list_json_is_accepted(tmp_path):
    path = tmp_path / "repos.json"
    path.write_text(json.dumps([{"name": "echo", "path": "/tmp/echo"}]), encoding="utf-8")
    registry = RepoRegistry(path)
    assert [repo.name for repo in registry.list()] == ["echo"]


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path):
    folder = tmp_path / "config"
    registry = RepoRegistry(folder / "repos.json")
    registry.add(_make_repo("echo", "/tmp/echo"))
    files = sorted(p.name for p in folder.iterdir())
    assert files == ["repos.json"]
    payload = json.loads((folder / "repos.json").read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["repos"][0]["name"] == "echo"


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def test_resolve_exact_then_substring(tmp_path):
    registry = RepoRegistry(tmp_path / "repos.json")
    echo = _make_repo("echo", "/tmp/echo", ("echo-voice", "voice"))
    atlas = _make_repo("atlas", "/tmp/atlas", ("atlas-web",))
    registry.add(echo)
    registry.add(atlas)

    assert registry.resolve("echo") == echo
    assert registry.resolve("ECHO-VOICE") == echo
    assert registry.resolve("voice") == echo
    assert registry.resolve("trabaja en el repo Atlas") == atlas
    assert registry.resolve("mi proyecto echo-voice") == echo
    assert registry.resolve("repositorio desconocido") is None
    assert registry.resolve("") is None
    assert registry.resolve(None) is None


def test_resolve_prefers_longest_match(tmp_path):
    registry = RepoRegistry(tmp_path / "repos.json")
    short = _make_repo("echo", "/tmp/echo")
    long = _make_repo("echo-voice", "/tmp/echo-voice")
    registry.add(short)
    registry.add(long)
    assert registry.resolve("abre echo-voice") == long


# ---------------------------------------------------------------------------
# Context detection
# ---------------------------------------------------------------------------


def test_detect_from_context_paths(tmp_path):
    echo_dir = tmp_path / "echo"
    nested = echo_dir / "src" / "freefall"
    nested.mkdir(parents=True)
    atlas_dir = tmp_path / "atlas"
    atlas_dir.mkdir()

    registry = RepoRegistry(tmp_path / "repos.json")
    echo = _make_repo("echo", str(echo_dir), ("echo-voice",))
    atlas = _make_repo("atlas", str(atlas_dir), ("atlas-web",))
    registry.add(echo)
    registry.add(atlas)

    assert registry.detect_from_context({"cwd": str(nested)}) == echo
    assert registry.detect_from_context({"path": str(echo_dir / "src" / "file.py")}) == echo
    assert registry.detect_from_context({"window_title": "atlas-web - Visual Studio Code"}) == atlas
    assert registry.detect_from_context({"url": "https://github.com/Zemios/Atlas"}) == atlas
    assert registry.detect_from_context({"cwd": str(tmp_path / "unknown")}) is None
    assert registry.detect_from_context({}) is None
    assert registry.detect_from_context(None) is None


# ---------------------------------------------------------------------------
# Slug / branch / worktree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Añade botón de login!", "anade-boton-de-login"),
        ("  Fix   the   bug  ", "fix-the-bug"),
        ("echo/fix-123", "echo-fix-123"),
        ("", "task"),
        (None, "task"),
        ("!!!", "task"),
    ],
)
def test_slug(text, expected):
    assert RepoRegistry.slug(text) == expected


def test_slug_truncates_long_text():
    slug = RepoRegistry.slug("palabra " * 40)
    assert len(slug) <= 64
    assert not slug.endswith("-")


def test_branch_for(tmp_path):
    repo = _make_repo("echo", str(tmp_path))
    assert RepoRegistry.branch_for(repo, "Arregla el bug del carrito") == "echo/arregla-el-bug-del-carrito"
    assert RepoRegistry.branch_for(repo, "") == "echo/task"
    assert RepoRegistry.branch_for(repo, None) == "echo/task"


def test_worktree_path(tmp_path):
    repo = _make_repo("echo", str(tmp_path / "echo"))
    path = RepoRegistry.worktree_path(repo, "echo/fix-bug", root=tmp_path / "wt")
    assert path == tmp_path / "wt" / "echo" / "echo-fix-bug"

    path_from_string = RepoRegistry.worktree_path(str(tmp_path / "atlas"), "main", root=tmp_path / "wt")
    assert path_from_string == tmp_path / "wt" / "atlas" / "main"

    traversal = RepoRegistry.worktree_path(repo, "../../etc/passwd", root=tmp_path / "wt")
    assert traversal.parent.parent == tmp_path / "wt"
    assert ".." not in traversal.parts


# ---------------------------------------------------------------------------
# Git helpers (only tmp_path repositories are created)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_ensure_git_repo_and_git_root(tmp_path):
    repo_dir = tmp_path / "repo"
    root = RepoRegistry.ensure_git_repo(repo_dir)
    assert root == repo_dir.resolve()
    assert (repo_dir / ".git").exists()
    assert RepoRegistry.git_root(repo_dir) == root

    nested = repo_dir / "src" / "pkg"
    nested.mkdir(parents=True)
    assert RepoRegistry.git_root(nested) == root
    assert RepoRegistry.ensure_git_repo(repo_dir) == root

    plain = tmp_path / "plain"
    plain.mkdir()
    assert RepoRegistry.git_root(plain) is None
    assert RepoRegistry.git_root(tmp_path / "does-not-exist") is None


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_detect_from_context_uses_git_root(tmp_path):
    repo_dir = tmp_path / "echo"
    RepoRegistry.ensure_git_repo(repo_dir)
    nested = repo_dir / "src"
    nested.mkdir()

    registry = RepoRegistry(tmp_path / "repos.json")
    echo = _make_repo("echo", str(repo_dir))
    registry.add(echo)
    assert registry.detect_from_context({"cwd": str(nested)}) == echo

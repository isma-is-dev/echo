"""Repository registry and git helpers for Echo's voice orchestrator.

Repositories are stored in a small JSON file (atomic writes, tolerant of a
missing or corrupt file). No network access and no git operations happen unless
explicitly requested through ``git_root`` or ``ensure_git_repo``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "RepoConfig",
    "RepoRegistry",
    "RepoRegistryError",
    "default_repos_path",
    "default_worktrees_path",
]


class RepoRegistryError(ValueError):
    """Raised for invalid registry operations or failed git commands."""


def default_repos_path() -> Path:
    """Return the configured registry path (``ECHO_REPOS_FILE`` or default)."""

    env = os.environ.get("ECHO_REPOS_FILE", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".config" / "freefall" / "repos.json"


def default_worktrees_path() -> Path:
    env = os.environ.get("ECHO_WORKTREES_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".config" / "freefall" / "worktrees"


@dataclass
class RepoConfig:
    """Metadata for one repository known to Echo."""

    name: str
    path: str
    aliases: tuple[str, ...] = ()
    base_branch: str = "main"
    test_command: str = ""
    build_command: str = ""
    preview_command: str = ""
    deploy_command: str = ""
    preview_url: str = ""

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("repository name is required")
        self.path = str(self.path).strip()
        if isinstance(self.aliases, str):
            aliases = (part.strip() for part in self.aliases.split(","))
        elif self.aliases is None:
            aliases = iter(())
        else:
            aliases = (str(part).strip() for part in self.aliases)
        self.aliases = tuple(alias for alias in aliases if alias)
        self.base_branch = str(self.base_branch or "main").strip() or "main"
        self.test_command = str(self.test_command or "")
        self.build_command = str(self.build_command or "")
        self.preview_command = str(self.preview_command or "")
        self.deploy_command = str(self.deploy_command or "")
        self.preview_url = str(self.preview_url or "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "aliases": list(self.aliases),
            "base_branch": self.base_branch,
            "test_command": self.test_command,
            "build_command": self.build_command,
            "preview_command": self.preview_command,
            "deploy_command": self.deploy_command,
            "preview_url": self.preview_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RepoConfig:
        if not isinstance(data, dict):
            raise ValueError("repository entry must be an object")
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("repository entry needs a name")
        raw_aliases = data.get("aliases") or ()
        if isinstance(raw_aliases, str):
            aliases = tuple(part.strip() for part in raw_aliases.split(",") if part.strip())
        elif isinstance(raw_aliases, (list, tuple)):
            aliases = tuple(str(part).strip() for part in raw_aliases if str(part).strip())
        else:
            aliases = ()
        path = data.get("path", "")
        return cls(
            name=name.strip(),
            path=str(path or "").strip(),
            aliases=aliases,
            base_branch=str(data.get("base_branch") or "main"),
            test_command=str(data.get("test_command") or ""),
            build_command=str(data.get("build_command") or ""),
            preview_command=str(data.get("preview_command") or ""),
            deploy_command=str(data.get("deploy_command") or ""),
            preview_url=str(data.get("preview_url") or ""),
        )


class RepoRegistry:
    """JSON-backed repository registry with lookup and git path helpers."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            self.path = default_repos_path()
        else:
            self.path = Path(path).expanduser()
        self._repos: dict[str, RepoConfig] = {}
        self.load()

    # -- persistence -----------------------------------------------------

    def load(self) -> list[RepoConfig]:
        """Reload from disk; a missing or corrupt file yields an empty list."""

        self._repos = {}
        try:
            raw = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return []
        if not raw.strip():
            return []
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError, TypeError):
            return []
        if isinstance(data, dict):
            entries = data.get("repos", [])
        elif isinstance(data, list):
            entries = data
        else:
            entries = []
        if not isinstance(entries, list):
            return []
        for entry in entries:
            try:
                if isinstance(entry, dict):
                    repo = RepoConfig.from_dict(entry)
                elif isinstance(entry, str) and entry.strip():
                    repo = RepoConfig(name=entry.strip(), path="")
                else:
                    continue
            except (ValueError, TypeError):
                continue
            self._repos[repo.name.casefold()] = repo
        return list(self._repos.values())

    def save(self) -> None:
        """Persist atomically: write a temp file in the same folder, replace."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "repos": [repo.to_dict() for repo in self._repos.values()],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_name = handle.name
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
            tmp_name = None
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    # -- CRUD ------------------------------------------------------------

    def add(self, repo: RepoConfig | dict[str, Any], replace: bool = False) -> RepoConfig:
        config = repo if isinstance(repo, RepoConfig) else RepoConfig.from_dict(repo)
        key = config.name.casefold()
        if key in self._repos and not replace:
            raise RepoRegistryError(f"repository already exists: {config.name}")
        self._repos[key] = config
        self.save()
        return config

    def remove(self, name: str) -> bool:
        if not isinstance(name, str) or not name.strip():
            return False
        key = name.strip().casefold()
        if key in self._repos:
            del self._repos[key]
            self.save()
            return True
        for repo_key, repo in list(self._repos.items()):
            if any(alias.casefold() == key for alias in repo.aliases):
                del self._repos[repo_key]
                self.save()
                return True
        return False

    def list(self) -> list[RepoConfig]:
        return list(self._repos.values())

    def get(self, name: str) -> RepoConfig | None:
        if not isinstance(name, str) or not name.strip():
            return None
        key = name.strip().casefold()
        repo = self._repos.get(key)
        if repo is not None:
            return repo
        for candidate in self._repos.values():
            if any(alias.casefold() == key for alias in candidate.aliases):
                return candidate
        return None

    def resolve(self, text: str | None) -> RepoConfig | None:
        """Match a repo by exact name/alias, then by substring mention."""

        if not isinstance(text, str):
            return None
        stripped = text.strip()
        if not stripped:
            return None
        exact = self.get(stripped)
        if exact is not None:
            return exact
        folded = stripped.casefold()
        best: RepoConfig | None = None
        best_len = 0
        for repo in self._repos.values():
            for key in (repo.name, *repo.aliases):
                needle = key.casefold().strip()
                if needle and needle in folded and len(needle) > best_len:
                    best = repo
                    best_len = len(needle)
        return best

    # -- context detection ----------------------------------------------

    def detect_from_context(self, context: dict[str, Any] | None) -> RepoConfig | None:
        if not isinstance(context, dict):
            return None
        for key in ("cwd", "path", "repo_path", "directory", "folder"):
            value = context.get(key)
            if isinstance(value, (str, os.PathLike)):
                match = self._match_path(str(value))
                if match is not None:
                    return match
        # LiveAgent.s/state uses front_* names while other callers use
        # window_title/url/app; accept both so foreground-window detection works.
        for key in (
            "window_title",
            "title",
            "front_title",
            "url",
            "front_url",
            "repo",
            "repo_name",
            "app",
            "front_program",
            "target_app",
        ):
            value = context.get(key)
            if isinstance(value, str) and value.strip():
                match = self.resolve(value)
                if match is not None:
                    return match
                match = self._match_url(value)
                if match is not None:
                    return match
        return None

    def _match_url(self, value: str) -> RepoConfig | None:
        """Match a browser/localhost URL against a repo's configured preview URL/host."""
        raw = (value or "").strip()
        if "://" not in raw:
            return None
        try:
            parsed = urlsplit(raw)
        except ValueError:
            return None
        if not parsed.netloc:
            return None
        wanted = parsed.netloc.casefold()
        for repo in self._repos.values():
            preview = (repo.preview_url or "").strip()
            if not preview:
                continue
            try:
                target = urlsplit(preview if "://" in preview else "http://" + preview)
            except ValueError:
                continue
            if target.netloc and target.netloc.casefold() == wanted:
                return repo
        return None

    def _match_path(self, value: str) -> RepoConfig | None:
        if not value.strip():
            return None
        candidate_path = Path(value).expanduser()
        try:
            candidate = os.path.normcase(os.path.abspath(str(candidate_path)))
        except (OSError, ValueError):
            return None
        root = self.git_root(candidate_path)
        if root is not None:
            root_norm = os.path.normcase(os.path.abspath(str(root)))
            for repo in self._repos.values():
                if repo.path and os.path.normcase(os.path.abspath(os.path.expanduser(repo.path))) == root_norm:
                    return repo
        best: RepoConfig | None = None
        best_len = -1
        for repo in self._repos.values():
            if not repo.path:
                continue
            repo_norm = os.path.normcase(os.path.abspath(os.path.expanduser(repo.path)))
            if candidate == repo_norm or candidate.startswith(repo_norm + os.sep):
                if len(repo_norm) > best_len:
                    best = repo
                    best_len = len(repo_norm)
        return best

    # -- git / branch helpers -------------------------------------------

    @staticmethod
    def git_root(path: str | os.PathLike[str]) -> Path | None:
        """Return the git top-level folder containing ``path``, or None."""

        if path is None:
            return None
        candidate = Path(path).expanduser()
        try:
            if not candidate.exists():
                return None
            work = candidate if candidate.is_dir() else candidate.parent
        except OSError:
            return None
        try:
            proc = subprocess.run(
                ["git", "-C", str(work), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        output = proc.stdout.strip()
        if not output:
            return None
        try:
            return Path(output).resolve()
        except OSError:
            return Path(output)

    @staticmethod
    def ensure_git_repo(path: str | os.PathLike[str]) -> Path:
        """Ensure ``path`` is a git repository, initialising it if needed."""

        target = Path(path).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        root = RepoRegistry.git_root(target)
        if root is not None:
            return root
        proc: subprocess.CompletedProcess[str] | None = None
        try:
            proc = subprocess.run(
                ["git", "-C", str(target), "init", "-b", "main"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                proc = subprocess.run(
                    ["git", "-C", str(target), "init"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    check=False,
                )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RepoRegistryError(f"could not initialise git repository at {target}: {exc}") from exc
        if proc is None or proc.returncode != 0:
            detail = "" if proc is None else (proc.stderr or proc.stdout or "").strip()
            raise RepoRegistryError(f"git init failed at {target}: {detail}")
        root = RepoRegistry.git_root(target)
        if root is None:
            raise RepoRegistryError(f"git init succeeded but no repository was found at {target}")
        return root

    @staticmethod
    def slug(text: str | None) -> str:
        """Return a branch-safe ASCII slug (never empty)."""

        if not isinstance(text, str):
            return "task"
        decomposed = unicodedata.normalize("NFKD", text)
        folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()
        slug = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")
        slug = re.sub(r"-{2,}", "-", slug)
        if len(slug) > 64:
            slug = slug[:64].rstrip("-")
        return slug or "task"

    @staticmethod
    def branch_for(repo: RepoConfig | str | None, text: str | None) -> str:
        """Return the working branch name for a task (e.g. ``echo/<slug>``)."""

        del repo  # reserved for future per-repo branch prefixes
        return f"echo/{RepoRegistry.slug(text)}"

    @staticmethod
    def worktree_path(
        repo: RepoConfig | str | dict[str, Any],
        branch: str,
        root: str | os.PathLike[str] | None = None,
    ) -> Path:
        """Return the worktree directory for ``repo`` and ``branch``."""

        base = Path(root).expanduser() if root is not None else default_worktrees_path()
        if isinstance(repo, RepoConfig):
            repo_label = repo.name
        elif isinstance(repo, dict):
            repo_label = str(repo.get("name") or "repo")
        else:
            raw = str(repo)
            repo_label = re.split(r"[\\/]+", raw.rstrip("\\/"))[-1] if raw else "repo"
        repo_slug = RepoRegistry.slug(repo_label or "repo")
        branch_slug = RepoRegistry.slug(str(branch).replace("/", "-"))
        return base / repo_slug / branch_slug

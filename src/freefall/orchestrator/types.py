"""Shared types for Echo's voice orchestrator.

This module is intentionally dependency-free so every orchestrator component
(router, model policy, OpenCode bridge, transcript, live integration) can import
it without pulling in optional audio/network dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ReasoningTier(str, Enum):
    """Thinking budget requested from the single allowed planner model."""

    LOW = "low"
    HIGH = "high"
    MAX = "max"


class Route(str, Enum):
    """How a spoken utterance should be handled."""

    INSTANT = "instant"              # open/click/type/screenshot: act now, never a subagent
    ANSWER = "answer"                # quick answer / screen question
    SUBAGENT = "subagent"            # background code/repo/automation job (OpenCode)
    TRANSCRIPTION = "transcription"  # start/stop/check ambient transcription + analysis
    CONTROL = "control"              # stop, cancel, status, self-control
    IGNORE = "ignore"                # ambient chatter not addressed to Echo


class InteractionMode(str, Enum):
    """Current attention state of the always-on voice loop."""

    ACTIVE = "active"          # ordinary Echo mode: every valid utterance is addressed to Echo
    PASSIVE = "passive"        # ambient mode: ignore chatter unless addressed/command-like
    CALL = "call"              # conversation/call mode: spoken replies enabled
    TRANSCRIBE = "transcribe"   # explicit meeting/conversation transcription mode


@dataclass(frozen=True)
class RouteDecision:
    """Result of intent routing; consumed by the live loop and tests."""

    route: Route
    tier: ReasoningTier
    confidence: float = 0.0
    reason: str = ""
    text: str = ""
    repo: str | None = None
    needs_confirmation: bool = False

    @property
    def is_background(self) -> bool:
        return self.route is Route.SUBAGENT

    @property
    def is_instant(self) -> bool:
        return self.route is Route.INSTANT

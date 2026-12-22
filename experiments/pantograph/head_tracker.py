"""Causal head state machine with the V3 Gaussian temporal prior."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Any

from .config import MultiProfileConfig
from .head import HeadCandidate


class HeadState(str, Enum):
    SEARCHING = "SEARCHING"
    TRACKING = "TRACKING"
    PARTIAL_OCCLUSION = "PARTIAL_OCCLUSION"
    UNCERTAIN = "UNCERTAIN"
    LOST = "LOST"
    RECOVERY = "RECOVERY"


@dataclass(frozen=True)
class HeadUpdate:
    state: HeadState
    observation: HeadCandidate | None
    best_score: float | None
    second_score: float | None
    reason: str | None
    persistence: int
    repeated: bool = False

    @property
    def measurement_valid(self) -> bool:
        return (
            self.state == HeadState.TRACKING
            and self.observation is not None
            and self.observation.observed_left
            and self.observation.observed_right
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "observation": self.observation.to_dict() if self.observation else None,
            "best_score": self.best_score,
            "second_score": self.second_score,
            "reason": self.reason,
            "persistence": self.persistence,
            "repeated": self.repeated,
            "measurement_valid": self.measurement_valid,
        }


class TemporalHeadTracker:
    def __init__(self, config: MultiProfileConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.state = HeadState.SEARCHING
        self.last_valid: HeadCandidate | None = None
        self.last_valid_pts_ns: int | None = None
        self.pending: HeadCandidate | None = None
        self.pending_since_ns: int | None = None
        self.persistence = 0
        self.last_frame_key: tuple[str, str, int] | None = None
        self.last_update: HeadUpdate | None = None

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self.__dict__)

    def restore(self, snapshot: dict[str, Any]) -> None:
        self.__dict__ = deepcopy(snapshot)

    def _prior(self, candidate: HeadCandidate) -> float:
        if self.config.variant != "V3" or self.last_valid is None or self.state == HeadState.SEARCHING:
            return 1.0
        center_delta = (candidate.center[1] - self.last_valid.center[1]) / self.config.gaussian_center_sigma_px
        width_delta = (candidate.width_px - self.last_valid.width_px) / self.config.gaussian_width_sigma_px
        angle_delta = abs(candidate.angle_degrees - self.last_valid.angle_degrees) % 180.0
        angle_delta = min(angle_delta, 180.0 - angle_delta) / self.config.gaussian_angle_sigma_degrees
        return math.exp(-0.5 * (center_delta * center_delta + width_delta * width_delta + angle_delta * angle_delta))

    def _rank(self, candidates: list[HeadCandidate]) -> list[HeadCandidate]:
        ranked: list[HeadCandidate] = []
        for candidate in candidates:
            prior = self._prior(candidate)
            weight = self.config.gaussian_prior_weight if self.config.variant == "V3" and self.last_valid is not None else 0.0
            score = (1.0 - weight) * candidate.geometry_score + weight * prior
            ranked.append(replace(candidate, temporal_prior=prior, combined_score=score))
        return sorted(ranked, key=lambda item: item.score, reverse=True)

    @staticmethod
    def _same_head(first: HeadCandidate | None, second: HeadCandidate) -> bool:
        return first is not None and abs(first.center[1] - second.center[1]) <= 12.0 and abs(first.width_px - second.width_px) <= 30.0

    def update(
        self,
        candidates: list[HeadCandidate],
        *,
        source_id: str,
        frame_id: str | int,
        pts_ns: int,
    ) -> HeadUpdate:
        frame_key = (source_id, str(frame_id), int(pts_ns))
        if frame_key == self.last_frame_key and self.last_update is not None:
            return replace(self.last_update, repeated=True)

        ranked = self._rank(candidates)
        valid = [candidate for candidate in ranked if candidate.geometry_score >= self.config.min_head_score]
        best = valid[0] if valid else None
        second = valid[1] if len(valid) > 1 else None
        ambiguous = best is not None and second is not None and best.score - second.score < self.config.min_candidate_margin
        reason: str | None = None

        if best is None:
            elapsed_ms = (
                (pts_ns - self.last_valid_pts_ns) / 1_000_000.0
                if self.last_valid_pts_ns is not None and pts_ns >= self.last_valid_pts_ns
                else math.inf
            )
            self.pending = None
            self.pending_since_ns = None
            self.persistence = 0
            if self.last_valid is None:
                self.state = HeadState.SEARCHING
                reason = "no geometrically valid paired bars"
            elif elapsed_ms >= self.config.lost_timeout_ms:
                self.state = HeadState.LOST
                reason = "head observation timed out"
            else:
                self.state = HeadState.UNCERTAIN
                reason = "head not observed; prior retained only for the next search"
            observation = None
        elif ambiguous:
            self.state = HeadState.UNCERTAIN
            self.pending = None
            self.pending_since_ns = None
            self.persistence = 0
            observation = None
            reason = "best paired-bar candidates are ambiguous"
        elif not best.observed_left or not best.observed_right:
            self.state = HeadState.PARTIAL_OCCLUSION
            self.persistence = 0
            observation = best
            reason = "one or both physical endpoints are not observed"
        elif self.state in (HeadState.SEARCHING, HeadState.LOST, HeadState.RECOVERY):
            recovering = self.state in (HeadState.LOST, HeadState.RECOVERY)
            required_ms = self.config.recovery_confirmation_ms if recovering else self.config.acquire_confirmation_ms
            if not self._same_head(self.pending, best):
                self.pending = best
                self.pending_since_ns = pts_ns
                self.persistence = 1
            else:
                self.persistence += 1
            pending_since_ns = self.pending_since_ns if self.pending_since_ns is not None else pts_ns
            elapsed_ms = max(0.0, (pts_ns - pending_since_ns) / 1_000_000.0)
            if elapsed_ms >= required_ms:
                self.state = HeadState.TRACKING
                self.last_valid = best
                self.last_valid_pts_ns = pts_ns
                self.pending = None
                self.pending_since_ns = None
                observation = best
            else:
                self.state = HeadState.RECOVERY if recovering else HeadState.SEARCHING
                observation = None
                reason = "candidate persistence has not reached the confirmation interval"
        else:
            self.state = HeadState.TRACKING
            self.last_valid = best
            self.last_valid_pts_ns = pts_ns
            self.pending = None
            self.pending_since_ns = None
            self.persistence += 1
            observation = best

        update = HeadUpdate(
            state=self.state,
            observation=observation,
            best_score=best.score if best else None,
            second_score=second.score if second else None,
            reason=reason,
            persistence=self.persistence,
        )
        self.last_frame_key = frame_key
        self.last_update = update
        return update


__all__ = ["HeadState", "HeadUpdate", "TemporalHeadTracker"]

"""Small causal one-to-one tracker for independent profile identities."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .config import MultiProfileConfig
from .profiles import ProfileObservation


@dataclass
class ProfileTrack:
    id: int
    observation: ProfileObservation
    hits: int
    missed: int
    last_pts_ns: int
    observed: bool = True
    ambiguous: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "observed": self.observed,
            "confirmed": self.hits >= 1,
            "ambiguous": self.ambiguous,
            "hits": self.hits,
            "missed": self.missed,
            "observation": self.observation.to_dict(),
        }


class ProfileTracker:
    def __init__(self, config: MultiProfileConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.tracks: dict[int, ProfileTrack] = {}
        self.next_id = 1
        self.last_frame_key: tuple[str, str, int] | None = None

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self.__dict__)

    def restore(self, snapshot: dict[str, Any]) -> None:
        self.__dict__ = deepcopy(snapshot)

    def update(
        self,
        observations: list[ProfileObservation],
        *,
        source_id: str,
        frame_id: str | int,
        pts_ns: int,
    ) -> tuple[list[ProfileTrack], list[str]]:
        frame_key = (source_id, str(frame_id), int(pts_ns))
        if frame_key == self.last_frame_key:
            return list(self.tracks.values()), []

        rejections: list[str] = []
        pairs: list[tuple[float, int, int]] = []
        for track_id, track in self.tracks.items():
            for observation_index, observation in enumerate(observations):
                distance = abs(track.observation.x_at_head - observation.x_at_head)
                width_delta = abs(track.observation.width_px - observation.width_px)
                cost = distance + 0.5 * width_delta
                if cost <= self.config.profile_association_distance_px:
                    pairs.append((cost, track_id, observation_index))

        assigned_tracks: set[int] = set()
        assigned_observations: set[int] = set()
        for cost, track_id, observation_index in sorted(pairs):
            if track_id in assigned_tracks or observation_index in assigned_observations:
                continue
            alternatives = [
                other_cost
                for other_cost, other_track, other_observation in pairs
                if other_observation == observation_index and other_track != track_id
            ]
            ambiguous = bool(alternatives and abs(min(alternatives) - cost) <= self.config.profile_ambiguity_px)
            track = self.tracks[track_id]
            track.observation = observations[observation_index]
            track.hits += 1
            track.missed = 0
            track.last_pts_ns = pts_ns
            track.observed = True
            track.ambiguous = ambiguous
            if ambiguous:
                rejections.append(f"profile observation {observation_index} has ambiguous identity")
            assigned_tracks.add(track_id)
            assigned_observations.add(observation_index)

        for track_id, track in list(self.tracks.items()):
            if track_id in assigned_tracks:
                continue
            track.observed = False
            track.missed += 1
            elapsed_ms = max(0.0, (pts_ns - track.last_pts_ns) / 1_000_000.0)
            if elapsed_ms > self.config.profile_max_missed_ms:
                del self.tracks[track_id]

        for observation_index, observation in enumerate(observations):
            if observation_index in assigned_observations:
                continue
            track = ProfileTrack(
                id=self.next_id,
                observation=observation,
                hits=1,
                missed=0,
                last_pts_ns=pts_ns,
            )
            self.tracks[track.id] = track
            self.next_id += 1

        self.last_frame_key = frame_key
        return sorted(self.tracks.values(), key=lambda track: track.id), rejections


__all__ = ["ProfileTrack", "ProfileTracker"]

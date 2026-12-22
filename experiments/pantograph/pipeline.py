"""V0/V1 references and causal V2/V3 multiprofile pipeline entry points."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import time
from typing import Any, Literal

from .baseline import ProductionBaselineAdapter
from .config import MultiProfileConfig
from .contracts import ComparisonResult, FrameIdentity, PipelineConfig
from .diagnostics import MULTIPROFILE_VIEW_NAMES, build_diagnostic_views, json_safe
from .directional import DirectionalDetector
from .features import extract_shared_features
from .head import horizontal_candidates, paired_head_candidates
from .head_tracker import HeadUpdate, TemporalHeadTracker
from .measurement import ProfileMeasurement, intersect_profile
from .profile_tracker import ProfileTrack, ProfileTracker
from .profiles import ProfileEdge, ProfileObservation, detect_profiles


def compare_frame(
    frame: Any,
    *,
    frame_id: str | int,
    timestamp_ns: int = 0,
    config: PipelineConfig | None = None,
    baseline: ProductionBaselineAdapter | None = None,
) -> ComparisonResult:
    """Analyze exactly one frame without mutating production worker state."""

    resolved = config or PipelineConfig()
    identity = FrameIdentity(
        frame_id=str(frame_id),
        timestamp_ns=int(timestamp_ns),
        config_version=resolved.version,
    )
    directional = DirectionalDetector(resolved).detect(frame, identity)
    baseline_result = (baseline or ProductionBaselineAdapter()).detect(frame, identity)
    return ComparisonResult(identity, directional, baseline_result)


@dataclass(frozen=True)
class FrameMeta:
    source_id: str
    frame_id: str | int
    pts_ns: int
    time_source: str = "source_pts"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MultiProfileResult:
    variant: str
    epoch: int
    meta: FrameMeta
    config_version: str
    head: HeadUpdate
    tracks: list[ProfileTrack]
    measurements: dict[int, ProfileMeasurement]
    diagnostics: dict[str, Any]
    rejections: list[str]
    stage_latency_ms: dict[str, float]
    views: dict[str, Any]
    processing_mode: str = "sequential"

    def to_dict(self) -> dict[str, Any]:
        return json_safe(
            {
                "variant": self.variant,
                "epoch": self.epoch,
                "frame": self.meta.to_dict(),
                "config_version": self.config_version,
                "head": self.head.to_dict(),
                "profiles": [
                    {
                        **track.to_dict(),
                        "measurement": self.measurements[track.id].to_dict()
                        if track.id in self.measurements
                        else None,
                    }
                    for track in self.tracks
                ],
                "measurement_status": (
                    "calibrated"
                    if any(item.calibrated for item in self.measurements.values())
                    else "uncalibrated"
                ),
                "diagnostics": self.diagnostics,
                "rejections": self.rejections,
                "stage_latency_ms": self.stage_latency_ms,
                "view_names": list(self.views),
                "view_shapes": {name: list(value.shape) for name, value in self.views.items()},
                "processing_mode": self.processing_mode,
                "electrical_contact_confirmed": False,
            }
        )


class MultiProfilePipeline:
    """Stateful per-source V2/V3 pipeline. It never consumes future frames."""

    def __init__(self, config: MultiProfileConfig | None = None) -> None:
        self.config = config or MultiProfileConfig()
        self.head_tracker = TemporalHeadTracker(self.config)
        self.profile_tracker = ProfileTracker(self.config)
        self.epoch = 0
        self.last_meta: FrameMeta | None = None
        self.last_result: MultiProfileResult | None = None
        self.last_reset_reason = "initialization"
        self.reset("initialization")

    def reset(self, reason: str = "manual") -> None:
        self.epoch += 1
        self.head_tracker.reset()
        self.profile_tracker.reset()
        self.last_meta = None
        self.last_result = None
        self.last_reset_reason = str(reason)

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(
            {
                "config_version": self.config.version,
                "variant": self.config.variant,
                "epoch": self.epoch,
                "head_tracker": self.head_tracker.snapshot(),
                "profile_tracker": self.profile_tracker.snapshot(),
                "last_meta": self.last_meta,
                "last_result": self.last_result,
                "last_reset_reason": self.last_reset_reason,
            }
        )

    def restore(self, snapshot: dict[str, Any]) -> None:
        state = deepcopy(snapshot)
        if state.get("config_version") != self.config.version or state.get("variant") != self.config.variant:
            raise ValueError("snapshot config or variant does not match this pipeline")
        self.epoch = int(state["epoch"])
        self.head_tracker.restore(state["head_tracker"])
        self.profile_tracker.restore(state["profile_tracker"])
        self.last_meta = state["last_meta"]
        self.last_result = state["last_result"]
        self.last_reset_reason = state["last_reset_reason"]

    @staticmethod
    def _sequential(
        previous: FrameMeta,
        current: FrameMeta,
        *,
        sampled: bool = False,
    ) -> bool:
        if previous.source_id != current.source_id:
            return False
        try:
            frame_delta = int(current.frame_id) - int(previous.frame_id)
            frame_is_next = frame_delta > 0 if sampled else frame_delta == 1
        except (TypeError, ValueError):
            frame_is_next = str(current.frame_id) != str(previous.frame_id)
        return frame_is_next and current.pts_ns > previous.pts_ns

    def step(
        self,
        frame: Any,
        meta: FrameMeta,
        *,
        sampled: bool = False,
    ) -> MultiProfileResult:
        if self.last_meta == meta and self.last_result is not None:
            return self.last_result
        previous_meta = self.last_meta
        if previous_meta is not None and not self._sequential(
            previous_meta,
            meta,
            sampled=sampled,
        ):
            reason = "source_changed" if self.last_meta.source_id != meta.source_id else "non_sequential_source_jump"
            self.reset(reason)

        total_started = time.perf_counter()
        stage = time.perf_counter()
        features = extract_shared_features(frame, self.config)
        latencies = {"features": (time.perf_counter() - stage) * 1000.0}

        stage = time.perf_counter()
        horizontal = horizontal_candidates(features, self.config)
        head_candidates = paired_head_candidates(features, horizontal, self.config)
        latencies["head_candidates"] = (time.perf_counter() - stage) * 1000.0

        stage = time.perf_counter()
        head = self.head_tracker.update(
            head_candidates,
            source_id=meta.source_id,
            frame_id=meta.frame_id,
            pts_ns=meta.pts_ns,
        )
        latencies["head_tracking"] = (time.perf_counter() - stage) * 1000.0

        observations: list[ProfileObservation] = []
        edges: list[ProfileEdge] = []
        rejections: list[str] = []
        stage = time.perf_counter()
        if head.measurement_valid and head.observation is not None:
            observations, edges, profile_rejections = detect_profiles(features, head.observation, self.config)
            rejections.extend(profile_rejections)
            if not observations:
                rejections.append("no compatible two-edge profile observation")
        else:
            rejections.append(head.reason or "head measurement is not valid")
        latencies["profiles"] = (time.perf_counter() - stage) * 1000.0

        stage = time.perf_counter()
        tracks, association_rejections = self.profile_tracker.update(
            observations,
            source_id=meta.source_id,
            frame_id=meta.frame_id,
            pts_ns=meta.pts_ns,
        )
        rejections.extend(association_rejections)
        measurements: dict[int, ProfileMeasurement] = {}
        if head.measurement_valid and head.observation is not None:
            for track in tracks:
                if not track.observed or track.ambiguous:
                    continue
                measurement = intersect_profile(
                    (head.observation.a, head.observation.b),
                    track.observation.line,
                    physical_span_cm=self.config.physical_span_cm,
                    central_span_cm=self.config.central_span_cm,
                    mirrored=self.config.mirrored,
                    min_crossing_sine=self.config.min_crossing_sine,
                )
                measurements[track.id] = measurement
                if not measurement.valid:
                    rejections.append(f"profile {track.id}: {measurement.reason}")
        latencies["association_measurement"] = (time.perf_counter() - stage) * 1000.0

        selected = head.observation or self.head_tracker.last_valid
        views = build_diagnostic_views(
            features,
            horizontal,
            selected,
            edges,
            observations,
            measurements.values(),
        )
        latencies["total"] = (time.perf_counter() - total_started) * 1000.0
        result = MultiProfileResult(
            variant=self.config.variant,
            epoch=self.epoch,
            meta=meta,
            config_version=self.config.version,
            head=head,
            tracks=tracks,
            measurements=measurements,
            diagnostics={
                "coordinate_system": "source_frame_xy_top_left",
                "input_contract": "RGB_CHW_or_1CHW_uint8_or_float_0_1",
                "time_source": meta.time_source,
                "feature_backend": features.backend,
                "roi_xyxy": list(features.roi_xyxy),
                "horizontal_candidate_count": len(horizontal),
                "paired_head_candidate_count": len(head_candidates),
                "profile_edge_count": len(edges),
                "profile_observation_count": len(observations),
                "active_track_count": len(tracks),
                "best_geometry_candidates": [candidate.to_dict() for candidate in head_candidates[:2]],
                "selected_head_scores": {
                    "best": head.best_score,
                    "second": head.second_score,
                },
                "last_reset_reason": self.last_reset_reason,
                "implemented_prior": "gaussian" if self.config.variant == "V3" else "none",
            },
            rejections=rejections,
            stage_latency_ms=latencies,
            views=views,
            processing_mode="sampled" if sampled else "sequential",
        )
        if previous_meta is not None and sampled:
            try:
                result.diagnostics["source_frame_gap"] = int(meta.frame_id) - int(
                    previous_meta.frame_id
                )
            except (TypeError, ValueError):
                result.diagnostics["source_frame_gap"] = None
        self.last_meta = meta
        self.last_result = result
        return result

    def isolated(self, frame: Any, meta: FrameMeta) -> MultiProfileResult:
        """Analyze a seek target from clean state, then restore sequential state."""

        saved = self.snapshot()
        try:
            self.reset("isolated_seek")
            result = self.step(frame, meta)
            result = deepcopy(result)
            result.processing_mode = "isolated"
            return result
        finally:
            self.restore(saved)


@dataclass
class VariantOutput:
    variant: str
    state: str
    views: dict[str, Any]
    payload: dict[str, Any]
    processing_mode: str

    def to_dict(self) -> dict[str, Any]:
        return json_safe(self.payload)


class VariantRunner:
    """Notebook-facing V0/V1/V2/V3 selector with state isolated per variant."""

    def __init__(
        self,
        *,
        directional_config: PipelineConfig | None = None,
        multiprofile_config: MultiProfileConfig | None = None,
    ) -> None:
        self.directional_config = directional_config or PipelineConfig()
        base = multiprofile_config or MultiProfileConfig()
        self.pipelines = {
            "V2": MultiProfilePipeline(replace(base, variant="V2")),
            "V3": MultiProfilePipeline(replace(base, variant="V3")),
        }
        self.baseline = ProductionBaselineAdapter()

    def reset(self, variant: str | None = None, reason: str = "manual") -> None:
        targets = self.pipelines.values() if variant is None else (self.pipelines[variant],)
        for pipeline in targets:
            pipeline.reset(reason)

    def process(
        self,
        variant: Literal["V0", "V1", "V2", "V3"],
        frame: Any,
        meta: FrameMeta,
        *,
        isolated: bool = False,
        sampled: bool = False,
    ) -> VariantOutput:
        identity = FrameIdentity(str(meta.frame_id), int(meta.pts_ns), self.directional_config.version)
        if variant == "V0":
            result = self.baseline.detect(frame, identity)
            views = {name: frame if index == 0 else None for index, name in enumerate(MULTIPROFILE_VIEW_NAMES)}
            payload = {"variant": variant, "baseline": result.to_dict(), "frame": meta.to_dict()}
            return VariantOutput(variant, result.state, views, payload, "stateless")
        if variant == "V1":
            result = DirectionalDetector(self.directional_config).detect(frame, identity)
            payload = {"variant": variant, "directional": result.to_dict(), "frame": meta.to_dict()}
            return VariantOutput(variant, result.state, result.views, payload, "stateless")
        pipeline = self.pipelines[variant]
        result = (
            pipeline.isolated(frame, meta)
            if isolated
            else pipeline.step(frame, meta, sampled=sampled)
        )
        return VariantOutput(variant, result.head.state.value, result.views, result.to_dict(), result.processing_mode)


__all__ = [
    "FrameMeta",
    "MultiProfilePipeline",
    "MultiProfileResult",
    "VariantOutput",
    "VariantRunner",
    "compare_frame",
]

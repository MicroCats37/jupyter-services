import json

import numpy as np
import pytest

from experiments.pantograph import FrameMeta, MultiProfileConfig, MultiProfilePipeline
from experiments.pantograph.features import SharedFeatures
from experiments.pantograph.head import (
    GapScore,
    HeadCandidate,
    HorizontalCandidate,
    horizontal_candidates,
    paired_head_candidates,
    score_gap_columns,
)
from experiments.pantograph.head_tracker import HeadState, TemporalHeadTracker
from experiments.pantograph.measurement import classify_offset_cm, intersect_profile
from experiments.pantograph.profile_tracker import ProfileTracker
from experiments.pantograph.profiles import ProfileEdge, ProfileObservation, group_profile_edges


def horizontal(y, *, left=10, right=110, score=1.0, angle=0.0):
    return HorizontalCandidate(
        line=((float(left), float(y)), (float(right), float(y))),
        center_y=float(y),
        angle_degrees=float(angle),
        score=float(score),
        support_fraction=(right - left) / 120,
        length_px=float(right - left),
    )


def gap(score=0.8, coverage=1.0):
    visible = round(8 * coverage)
    values = tuple([score] * visible + [None] * (8 - visible))
    return GapScore(score, coverage, visible, values, (1.0,) * 8, (1.0,) * 8, (0.0,) * 8)


def head_candidate(y=50, *, width=100, score=0.8, coverage=1.0):
    upper = horizontal(y - 5, right=10 + width, score=score)
    lower = horizontal(y + 5, right=10 + width, score=score)
    return HeadCandidate(
        upper=upper,
        lower=lower,
        a=(10.0, float(y)),
        b=(10.0 + width, float(y)),
        center=(10.0 + width / 2.0, float(y)),
        width_px=float(width),
        angle_degrees=0.0,
        bar_gap_px=10.0,
        gap=gap(score, coverage),
        geometry_score=score,
        observed_left=True,
        observed_right=True,
    )


def edge(x, *, score=1.0):
    return ProfileEdge(
        line=((float(x), 5.0), (float(x), 50.0)),
        score=score,
        support_px=46,
        angle_degrees=0.0,
    )


def observation(left, right):
    left_edge, right_edge = edge(left), edge(right)
    axis = (left + right) / 2.0
    return ProfileObservation(
        line=((axis, 5.0), (axis, 50.0)),
        left_edge=left_edge,
        right_edge=right_edge,
        width_px=right - left,
        score=1.0,
    )


def test_longer_intruding_beam_is_not_a_complete_head_candidate():
    evidence = np.zeros((80, 120), dtype=np.float32)
    evidence[18, :] = 1.0  # Longer beam with no compatible lower bar.
    evidence[48, 20:101] = 1.0
    evidence[62, 20:101] = 1.0
    features = SharedFeatures(
        original=np.zeros((3, 80, 120), dtype=np.float32),
        gray=np.zeros((80, 120), dtype=np.float32),
        gradient_x=np.zeros((80, 120), dtype=np.float32),
        gradient_y=evidence,
        horizontal=evidence,
        vertical=np.zeros((80, 120), dtype=np.float32),
        roi_xyxy=(0, 0, 120, 80),
        backend="numpy",
    )
    config = MultiProfileConfig(
        variant="V2",
        candidate_step_px=1,
        min_head_length_px=40,
        min_bar_gap_px=10,
        max_bar_gap_px=20,
        min_gap_score=0.01,
        min_head_score=0.05,
        acquire_confirmation_ms=0,
    )

    bars = horizontal_candidates(features, config)
    pairs = paired_head_candidates(features, bars, config)
    update = TemporalHeadTracker(config).update(pairs, source_id="synthetic", frame_id=0, pts_ns=0)

    assert update.state == HeadState.TRACKING
    assert update.observation is not None
    assert update.observation.center[1] == pytest.approx(55, abs=3)
    assert update.observation.upper.center_y > 40


def test_two_hidden_gap_columns_retain_evaluable_coverage():
    evidence = np.zeros((80, 120), dtype=np.float32)
    evidence[30, 10:110] = 1.0
    evidence[50, 10:110] = 1.0
    evidence[32:49, 35:47] = 1.0
    evidence[32:49, 72:84] = 1.0

    result = score_gap_columns(evidence, horizontal(30), horizontal(50), columns=8)

    assert result.visible_columns == 6
    assert result.coverage == pytest.approx(0.75)
    assert result.score > 0.5


def test_blank_rectangle_is_rejected_by_gap_score():
    result = score_gap_columns(
        np.zeros((80, 120), dtype=np.float32),
        horizontal(30),
        horizontal(50),
        columns=8,
    )

    assert result.score == 0.0
    assert result.coverage == 1.0


def test_one_two_edge_profile_becomes_one_track():
    config = MultiProfileConfig()
    observations, rejections = group_profile_edges([edge(40), edge(48)], config)
    tracker = ProfileTracker(config)
    tracks, association_rejections = tracker.update(
        observations,
        source_id="synthetic",
        frame_id=1,
        pts_ns=1_000_000,
    )

    assert len(observations) == 1
    assert len(tracks) == 1
    assert tracks[0].observation.x_at_head == pytest.approx(44)
    assert not rejections
    assert not association_rejections


def test_two_profiles_keep_independent_identities():
    tracker = ProfileTracker(MultiProfileConfig(profile_association_distance_px=25))
    first, _ = tracker.update(
        [observation(20, 28), observation(80, 88)],
        source_id="synthetic",
        frame_id=1,
        pts_ns=1_000_000,
    )
    second, rejections = tracker.update(
        [observation(30, 38), observation(70, 78)],
        source_id="synthetic",
        frame_id=2,
        pts_ns=2_000_000,
    )

    assert [track.id for track in first] == [1, 2]
    assert [track.id for track in second] == [1, 2]
    assert [track.observation.x_at_head for track in second] == pytest.approx([34, 74])
    assert not rejections


def test_no_profile_means_no_intersection():
    tracker = ProfileTracker(MultiProfileConfig())
    tracks, _ = tracker.update([], source_id="synthetic", frame_id=1, pts_ns=1)
    measurements = [
        intersect_profile(((0.0, 0.0), (120.0, 0.0)), track.observation.line, physical_span_cm=120)
        for track in tracks
        if track.observed
    ]

    assert tracks == []
    assert measurements == []


def test_minus_48_and_plus_48_remain_independent():
    head = ((0.0, 50.0), (120.0, 50.0))
    left = intersect_profile(head, ((12.0, 0.0), (12.0, 60.0)), physical_span_cm=120)
    right = intersect_profile(head, ((108.0, 0.0), (108.0, 60.0)), physical_span_cm=120)

    assert [left.offset_cm, right.offset_cm] == pytest.approx([-48, 48])
    assert [left.zone, right.zone] == ["exceso_izquierdo", "exceso_derecho"]


@pytest.mark.parametrize(
    ("value", "zone"),
    [
        (-61, "cruce_fuera"),
        (-60, "exceso_izquierdo"),
        (-41, "exceso_izquierdo"),
        (-40, "dentro_de_zona"),
        (0, "dentro_de_zona"),
        (40, "dentro_de_zona"),
        (41, "exceso_derecho"),
        (60, "exceso_derecho"),
        (61, "cruce_fuera"),
    ],
)
def test_exact_classification_boundaries(value, zone):
    assert classify_offset_cm(value) == zone


@pytest.mark.parametrize(
    ("head", "profile"),
    [
        (((0.0, 0.0), (0.0, 0.0)), ((10.0, 0.0), (10.0, 20.0))),
        (((0.0, 0.0), (120.0, 0.0)), ((0.0, 10.0), (120.0, 10.0))),
    ],
)
def test_degenerate_or_parallel_geometry_is_invalid_and_json_safe(head, profile):
    result = intersect_profile(head, profile, physical_span_cm=120)

    assert not result.valid
    assert result.intersection is None
    json.dumps(result.to_dict(), allow_nan=False)


def test_repeated_same_frame_does_not_advance_persistence():
    config = MultiProfileConfig(variant="V3", acquire_confirmation_ms=100)
    tracker = TemporalHeadTracker(config)
    candidate = head_candidate()

    first = tracker.update([candidate], source_id="clip", frame_id=10, pts_ns=1_000_000)
    repeated = tracker.update([candidate], source_id="clip", frame_id=10, pts_ns=1_000_000)

    assert first.persistence == 1
    assert repeated.persistence == 1
    assert repeated.repeated
    assert repeated.state == HeadState.SEARCHING


def test_pipeline_source_jump_clears_profile_tracks_and_increments_epoch():
    config = MultiProfileConfig(
        variant="V2",
        min_head_length_px=20,
        min_bar_gap_px=4,
        max_bar_gap_px=20,
    )
    pipeline = MultiProfilePipeline(config)
    blank = np.zeros((3, 64, 96), dtype=np.uint8)
    pipeline.step(blank, FrameMeta("first", 0, 1, "synthetic"))
    pipeline.profile_tracker.update(
        [observation(20, 28)],
        source_id="first",
        frame_id=0,
        pts_ns=1,
    )
    previous_epoch = pipeline.epoch

    result = pipeline.step(blank, FrameMeta("second", 0, 1, "synthetic"))

    assert result.epoch == previous_epoch + 1
    assert result.tracks == []
    assert pipeline.profile_tracker.next_id == 1
    assert result.diagnostics["last_reset_reason"] == "source_changed"
    json.dumps(result.to_dict(), allow_nan=False)


def test_sampled_sequence_keeps_state_across_monotonic_frame_gaps():
    pipeline = MultiProfilePipeline(MultiProfileConfig(variant="V3"))
    blank = np.zeros((3, 64, 96), dtype=np.uint8)
    first = pipeline.step(blank, FrameMeta("clip", 0, 0, "synthetic"))

    sampled = pipeline.step(
        blank,
        FrameMeta("clip", 24, 100_000_000, "synthetic"),
        sampled=True,
    )

    assert sampled.epoch == first.epoch
    assert sampled.processing_mode == "sampled"
    assert sampled.diagnostics["source_frame_gap"] == 24


def test_v3_gaussian_prior_prefers_compatible_head_after_geometry_validation():
    config = MultiProfileConfig(
        variant="V3",
        acquire_confirmation_ms=0,
        gaussian_prior_weight=0.35,
        min_candidate_margin=0.0,
    )
    tracker = TemporalHeadTracker(config)
    initial = head_candidate(50, score=0.80)
    tracker.update([initial], source_id="clip", frame_id=0, pts_ns=0)
    near = head_candidate(52, score=0.72)
    far = head_candidate(140, score=0.82)

    update = tracker.update([far, near], source_id="clip", frame_id=1, pts_ns=5_000_000)

    assert update.state == HeadState.TRACKING
    assert update.observation is not None
    assert update.observation.center[1] == 52
    assert update.observation.temporal_prior > 0.99
    assert update.observation.geometry_score < far.geometry_score


def test_snapshot_restore_is_independent():
    config = MultiProfileConfig(variant="V2", acquire_confirmation_ms=0)
    tracker = TemporalHeadTracker(config)
    tracker.update([head_candidate()], source_id="clip", frame_id=0, pts_ns=0)
    snapshot = tracker.snapshot()
    tracker.reset()
    assert tracker.last_valid is None

    tracker.restore(snapshot)

    assert tracker.last_valid is not None
    assert tracker.state == HeadState.TRACKING

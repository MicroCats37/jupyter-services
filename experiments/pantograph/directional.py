"""Stateless directional line detector for pantograph experiments."""

from __future__ import annotations

import importlib
import math
import time
from typing import Any

from .contracts import DirectionalResult, FrameIdentity, PipelineConfig, empty_views
from .geometry import project

Point = tuple[float, float]
Line = tuple[Point, Point]


class DirectionalDetector:
    """Detect strip/profile evidence using batched line sampling on Torch."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def detect(self, frame: Any, identity: FrameIdentity) -> DirectionalResult:
        started = time.perf_counter()
        try:
            torch = importlib.import_module("torch")
            kornia = importlib.import_module("kornia")
        except ImportError as exc:
            return self._unavailable(frame, identity, started, exc)

        timings: dict[str, float] = {}
        try:
            stage = time.perf_counter()
            pixels = self._prepare(frame, torch)
            original = pixels[0]
            crop, roi = self._crop(pixels)
            gray = (
                kornia.color.rgb_to_grayscale(crop)
                if crop.shape[1] == 3
                else crop
            )
            blurred = kornia.filters.gaussian_blur2d(
                gray,
                (self.config.blur_kernel, self.config.blur_kernel),
                (self.config.blur_sigma, self.config.blur_sigma),
            )
            gradients = kornia.filters.spatial_gradient(
                blurred, mode="sobel", order=1, normalized=True
            )
            gradient_x = gradients[0, 0, 0].abs()
            gradient_y = gradients[0, 0, 1].abs()
            strip_evidence = gradient_y * (
                gradient_y >= gradient_x * self.config.orientation_ratio
            )
            profile_evidence = gradient_x * (
                gradient_x >= gradient_y * self.config.orientation_ratio
            )
            self._sync(torch, crop)
            timings["preprocess"] = self._elapsed(stage)

            views = {
                "original": original,
                "gray": gray[0],
                "gradient_x": gradient_x,
                "gradient_y": gradient_y,
                "strip_evidence": strip_evidence,
                "profile_evidence": profile_evidence,
            }

            stage = time.perf_counter()
            strip_candidate = self._best_strip(strip_evidence, torch)
            if strip_candidate is None:
                self._sync(torch, crop)
                timings["candidate_scoring"] = self._elapsed(stage)
                return self._indeterminate(
                    identity, views, roi, timings, started, "no strip candidate"
                )
            strip_y, strip_angle, strip_score, strip_candidate_confidence = strip_candidate
            profile_candidate = self._best_profile(
                profile_evidence, strip_y, torch
            )
            self._sync(torch, crop)
            timings["candidate_scoring"] = self._elapsed(stage)

            stage = time.perf_counter()
            strip_line = self._refine_strip(
                strip_evidence, strip_y, strip_angle, torch
            )
            if strip_line is None:
                timings["refine"] = self._elapsed(stage)
                return self._indeterminate(
                    identity, views, roi, timings, started, "strip support is insufficient"
                )
            local_strip, strip_support = strip_line
            strip_full = self._translate(local_strip, roi[0], roi[1])
            if self._support_is_clipped(local_strip, strip_evidence.shape):
                timings["refine"] = self._elapsed(stage)
                return self._indeterminate(
                    identity,
                    views,
                    roi,
                    timings,
                    started,
                    "strip support reaches an ROI margin; physical A/B are unknown",
                    strip=strip_full,
                )

            if profile_candidate is None:
                timings["refine"] = self._elapsed(stage)
                return self._indeterminate(
                    identity,
                    views,
                    roi,
                    timings,
                    started,
                    "no profile candidate",
                    strip=strip_full,
                )
            profile_x, profile_angle, profile_score, profile_candidate_confidence = profile_candidate
            profile_line = self._refine_profile(
                profile_evidence, profile_x, profile_angle, strip_y, torch
            )
            if profile_line is None:
                timings["refine"] = self._elapsed(stage)
                return self._indeterminate(
                    identity,
                    views,
                    roi,
                    timings,
                    started,
                    "profile support is insufficient",
                    strip=strip_full,
                )
            local_profile, profile_support = profile_line
            profile_full = self._translate(local_profile, roi[0], roi[1])
            local_p = self._intersection(local_strip, local_profile)
            self._sync(torch, crop)
            timings["refine"] = self._elapsed(stage)

            if local_p is None or not self._inside(local_p, strip_evidence.shape):
                return self._indeterminate(
                    identity,
                    views,
                    roi,
                    timings,
                    started,
                    "strip/profile crossing is missing or outside the ROI",
                    strip=strip_full,
                    profile=profile_full,
                )

            stage = time.perf_counter()
            p = (local_p[0] + roi[0], local_p[1] + roi[1])
            a, b = sorted(strip_full, key=lambda point: point[0])
            geometry = project(
                a,
                b,
                p,
                span_cm=self.config.span_cm,
                central_span_cm=self.config.central_span_cm,
            )
            crossing = self._crossing_angle(local_strip, local_profile)
            confidence = min(strip_candidate_confidence, profile_candidate_confidence)
            confidence *= min(1.0, strip_support / self.config.min_support_pixels)
            confidence *= min(1.0, profile_support / self.config.min_support_pixels)
            confidence *= min(1.0, crossing / 70.0)
            confidence = max(0.0, min(1.0, confidence))
            state = (
                "ok"
                if geometry.is_valid and confidence >= self.config.min_confidence
                else "indeterminate"
            )
            reason = None if state == "ok" else "geometry confidence is below threshold"
            timings["geometry"] = self._elapsed(stage)
            timings["total"] = self._elapsed(started)
            return DirectionalResult(
                identity=identity,
                state=state,
                confidence=confidence,
                reason=reason,
                views=views,
                geometry=geometry,
                lines={
                    "strip": self._serialize_line(strip_full),
                    "profile": self._serialize_line(profile_full),
                },
                diagnostics={
                    "strip_candidate_score": strip_score,
                    "profile_candidate_score": profile_score,
                    "strip_support_pixels": strip_support,
                    "profile_support_pixels": profile_support,
                    "crossing_angle_degrees": crossing,
                },
                stage_latency_ms=timings,
                roi_xyxy=roi,
            )
        except (TypeError, ValueError) as exc:
            return self._unavailable(frame, identity, started, exc)

    def _prepare(self, frame: Any, torch: Any) -> Any:
        tensor = frame if hasattr(frame, "dim") else torch.as_tensor(frame)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 4 or tensor.shape[0] != 1 or tensor.shape[1] not in (1, 3):
            raise ValueError("frame must have CHW or 1CHW shape with one or three channels")
        if tensor.dtype == torch.uint8:
            return tensor.float() / 255.0
        if not tensor.is_floating_point():
            raise TypeError("frame dtype must be uint8 or floating point")
        return tensor.float().clamp(0.0, 1.0)

    def _crop(self, pixels: Any) -> tuple[Any, tuple[int, int, int, int]]:
        height, width = int(pixels.shape[-2]), int(pixels.shape[-1])
        x, y, roi_width, roi_height = self.config.roi
        x0, y0 = int(x * width), int(y * height)
        x1 = min(width, max(x0 + 1, int(math.ceil((x + roi_width) * width))))
        y1 = min(height, max(y0 + 1, int(math.ceil((y + roi_height) * height))))
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError("configured ROI is too small")
        return pixels[..., y0:y1, x0:x1], (x0, y0, x1, y1)

    def _best_strip(self, evidence: Any, torch: Any) -> tuple[float, float, float, float] | None:
        height, _ = evidence.shape
        low, high = self.config.strip_y_fraction
        positions = torch.arange(
            max(1, int(height * low)),
            min(height - 1, int(height * high)) + 1,
            self.config.candidate_step_px,
            device=evidence.device,
            dtype=torch.float32,
        )
        return self._score_candidates(evidence, positions, self.config.strip_angle_degrees, "strip", torch)

    def _best_profile(
        self, evidence: Any, strip_y: float, torch: Any
    ) -> tuple[float, float, float, float] | None:
        _, width = evidence.shape
        low, high = self.config.profile_x_fraction
        positions = torch.arange(
            max(1, int(width * low)),
            min(width - 1, int(width * high)) + 1,
            self.config.candidate_step_px,
            device=evidence.device,
            dtype=torch.float32,
        )
        return self._score_candidates(
            evidence, positions, self.config.profile_angle_degrees, "profile", torch, strip_y
        )

    def _score_candidates(
        self,
        evidence: Any,
        positions: Any,
        angle_spec: tuple[float, float, float],
        kind: str,
        torch: Any,
        strip_y: float | None = None,
    ) -> tuple[float, float, float, float] | None:
        import torch.nn.functional as functional  # noqa: PLC0415

        height, width = evidence.shape
        angles = torch.arange(
            angle_spec[0],
            angle_spec[1] + angle_spec[2] * 0.5,
            angle_spec[2],
            device=evidence.device,
            dtype=torch.float32,
        )
        if positions.numel() == 0 or angles.numel() == 0:
            return None
        pairs = torch.cartesian_prod(positions, angles)
        scores: list[Any] = []
        source = evidence[None, None]
        samples = min(self.config.line_samples, max(height, width))
        for start in range(0, int(pairs.shape[0]), self.config.candidate_group_size):
            group = pairs[start : start + self.config.candidate_group_size]
            radians = torch.deg2rad(group[:, 1])[:, None]
            if kind == "strip":
                x = torch.linspace(0, width - 1, samples, device=evidence.device)[
                    None, :
                ].expand(group.shape[0], -1)
                y = group[:, 0:1] + torch.tan(radians) * (x - (width - 1) / 2.0)
            else:
                bottom = float(strip_y if strip_y is not None else height - 1)
                y = torch.linspace(0, bottom, samples, device=evidence.device)[
                    None, :
                ].expand(group.shape[0], -1)
                x = group[:, 0:1] + torch.tan(radians) * (y - bottom)
            valid = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
            grid = torch.stack(
                [2.0 * x / max(1, width - 1) - 1.0, 2.0 * y / max(1, height - 1) - 1.0],
                dim=-1,
            ).unsqueeze(1)
            sampled = functional.grid_sample(
                source.expand(group.shape[0], -1, -1, -1),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )[:, 0, 0]
            scores.append((sampled * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1))
        all_scores = torch.cat(scores)
        best_index = int(torch.argmax(all_scores).item())
        best_score = float(all_scores[best_index].item())
        if best_score <= float(torch.finfo(all_scores.dtype).eps):
            return None
        reference = float(torch.quantile(evidence.flatten(), 0.98).item())
        strength = min(1.0, best_score / max(reference, 1e-8))
        excluded = (pairs[:, 0] - pairs[best_index, 0]).abs() <= max(
            2.0, self.config.candidate_step_px * 2.0
        )
        alternatives = all_scores.masked_fill(excluded, 0.0)
        second = float(alternatives.max().item())
        separation = max(0.0, 1.0 - second / max(best_score, 1e-8))
        confidence = 0.8 * strength + 0.2 * separation
        return (
            float(pairs[best_index, 0].item()),
            float(pairs[best_index, 1].item()),
            best_score,
            confidence,
        )

    def _refine_strip(self, evidence: Any, y0: float, angle: float, torch: Any) -> tuple[Line, int] | None:
        height, width = evidence.shape
        rows = torch.arange(height, device=evidence.device)[:, None]
        columns = torch.arange(width, device=evidence.device)[None, :]
        expected = y0 + math.tan(math.radians(angle)) * (columns - (width - 1) / 2.0)
        mask = (rows - expected).abs() <= self.config.support_band_px
        return self._fit_supported(evidence, mask, torch)

    def _refine_profile(
        self, evidence: Any, x0: float, angle: float, strip_y: float, torch: Any
    ) -> tuple[Line, int] | None:
        height, width = evidence.shape
        rows = torch.arange(height, device=evidence.device)[:, None]
        columns = torch.arange(width, device=evidence.device)[None, :]
        expected = x0 + math.tan(math.radians(angle)) * (rows - strip_y)
        mask = (columns - expected).abs() <= self.config.support_band_px
        mask &= rows <= strip_y + self.config.support_band_px
        return self._fit_supported(evidence, mask, torch)

    def _fit_supported(self, evidence: Any, mask: Any, torch: Any) -> tuple[Line, int] | None:
        positive = evidence[evidence > torch.finfo(evidence.dtype).eps]
        if positive.numel() == 0:
            return None
        threshold = torch.quantile(positive, self.config.evidence_quantile)
        rows, columns = torch.nonzero(mask & (evidence >= threshold), as_tuple=True)
        if rows.numel() < self.config.min_support_pixels:
            return None
        points = torch.stack([columns.float(), rows.float()], dim=1)
        weights = evidence[rows, columns].float()
        fitted = self._weighted_line(points, weights, torch)
        if fitted is None:
            return None
        center, direction = fitted
        residual = torch.abs(
            (points[:, 0] - center[0]) * direction[1]
            - (points[:, 1] - center[1]) * direction[0]
        )
        cutoff = max(
            self.config.support_band_px,
            float(torch.quantile(residual, 0.8).item()),
        )
        keep = residual <= cutoff
        if int(keep.sum().item()) >= self.config.min_support_pixels:
            points, weights = points[keep], weights[keep]
            refined = self._weighted_line(points, weights, torch)
            if refined is not None:
                center, direction = refined
        projection = (points - center) @ direction
        low = torch.quantile(projection, 0.01)
        high = torch.quantile(projection, 0.99)
        start = center + direction * low
        end = center + direction * high
        line = (
            (float(start[0].item()), float(start[1].item())),
            (float(end[0].item()), float(end[1].item())),
        )
        if math.dist(*line) < self.config.min_line_length_px:
            return None
        return line, int(points.shape[0])

    @staticmethod
    def _weighted_line(points: Any, weights: Any, torch: Any) -> tuple[Any, Any] | None:
        total = weights.sum()
        if float(total.item()) <= 0.0:
            return None
        normalized = weights / total
        center = (points * normalized[:, None]).sum(dim=0)
        centered = points - center
        covariance = centered.T @ (centered * normalized[:, None])
        try:
            _, eigenvectors = torch.linalg.eigh(covariance)
        except RuntimeError:
            return None
        direction = eigenvectors[:, -1]
        return center, direction / direction.norm().clamp_min(1e-8)

    def _support_is_clipped(self, line: Line, shape: Any) -> bool:
        height, width = int(shape[0]), int(shape[1])
        margin = self.config.endpoint_margin_px
        return any(
            point[0] <= margin
            or point[0] >= width - 1 - margin
            or point[1] <= margin
            or point[1] >= height - 1 - margin
            for point in line
        )

    def _indeterminate(
        self,
        identity: FrameIdentity,
        views: dict[str, Any],
        roi: tuple[int, int, int, int],
        timings: dict[str, float],
        started: float,
        reason: str,
        *,
        strip: Line | None = None,
        profile: Line | None = None,
    ) -> DirectionalResult:
        timings["total"] = self._elapsed(started)
        return DirectionalResult(
            identity=identity,
            state="indeterminate",
            confidence=0.0,
            reason=reason,
            views=views,
            geometry=project(None, None, None, span_cm=self.config.span_cm, central_span_cm=self.config.central_span_cm),
            lines={
                "strip": self._serialize_line(strip),
                "profile": self._serialize_line(profile),
            },
            stage_latency_ms=timings,
            roi_xyxy=roi,
        )

    def _unavailable(
        self, frame: Any, identity: FrameIdentity, started: float, exc: Exception
    ) -> DirectionalResult:
        return DirectionalResult(
            identity=identity,
            state="unavailable",
            confidence=0.0,
            reason=f"directional backend unavailable: {type(exc).__name__}: {exc}",
            views=empty_views(frame),
            geometry=project(None, None, None, span_cm=self.config.span_cm, central_span_cm=self.config.central_span_cm),
            stage_latency_ms={"total": self._elapsed(started)},
        )

    @staticmethod
    def _translate(line: Line, x: float, y: float) -> Line:
        return ((line[0][0] + x, line[0][1] + y), (line[1][0] + x, line[1][1] + y))

    @staticmethod
    def _intersection(first: Line, second: Line) -> Point | None:
        (x1, y1), (x2, y2) = first
        (x3, y3), (x4, y4) = second
        denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denominator) < 1e-8:
            return None
        determinant_first = x1 * y2 - y1 * x2
        determinant_second = x3 * y4 - y3 * x4
        return (
            (determinant_first * (x3 - x4) - (x1 - x2) * determinant_second) / denominator,
            (determinant_first * (y3 - y4) - (y1 - y2) * determinant_second) / denominator,
        )

    @staticmethod
    def _crossing_angle(first: Line, second: Line) -> float:
        def angle(line: Line) -> float:
            return math.degrees(math.atan2(line[1][1] - line[0][1], line[1][0] - line[0][0])) % 180.0

        delta = abs(angle(first) - angle(second))
        return min(delta, 180.0 - delta)

    @staticmethod
    def _inside(point: Point, shape: Any) -> bool:
        return 0.0 <= point[0] < int(shape[1]) and 0.0 <= point[1] < int(shape[0])

    @staticmethod
    def _serialize_line(line: Line | None) -> list[list[float]] | None:
        return [[float(x), float(y)] for x, y in line] if line else None

    @staticmethod
    def _sync(torch: Any, tensor: Any) -> None:
        if tensor.is_cuda:
            torch.cuda.synchronize(tensor.device)

    @staticmethod
    def _elapsed(started: float) -> float:
        return (time.perf_counter() - started) * 1000.0


__all__ = ["DirectionalDetector"]

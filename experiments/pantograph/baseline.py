"""Read-only adapter for the production detector when it is importable."""

from __future__ import annotations

import importlib
import time
from typing import Any

from .contracts import BaselineResult, FrameIdentity


class ProductionBaselineAdapter:
    """Run the production detector without its worker, counters, filters or alarms."""

    module_name = "services.pantograph_worker.processing"

    def detect(self, frame: Any, identity: FrameIdentity) -> BaselineResult:
        started = time.perf_counter()
        try:
            module = importlib.import_module(self.module_name)
            detector_type = getattr(module, "KorniaContactStripDetector")
            detector = detector_type()
            tensor = self._as_tensor(frame)
            detection = detector.detect(tensor)
        except Exception as exc:  # Optional integration must fail closed.
            return BaselineResult(
                identity=identity,
                state="unavailable",
                confidence=0.0,
                reason=f"production baseline unavailable: {type(exc).__name__}: {exc}",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        lines = tuple(self._line_dict(line) for line in detection.lines)
        contact = detection.contact_point
        if not lines or contact is None:
            state = "indeterminate"
            reason = detection.notes or "baseline geometry unavailable for this frame"
        else:
            state = "ok"
            reason = detection.notes or None

        return BaselineResult(
            identity=identity,
            state=state,
            confidence=float(detection.confidence),
            reason=reason,
            detector=str(getattr(detector, "name", "kornia-contact-strip")),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            lines=lines,
            contact_candidate=(
                (float(contact[0]), float(contact[1])) if contact is not None else None
            ),
        )

    @staticmethod
    def _as_tensor(frame: Any) -> Any:
        if hasattr(frame, "dim"):
            return frame
        torch = importlib.import_module("torch")
        return torch.as_tensor(frame)

    @staticmethod
    def _line_dict(line: Any) -> dict[str, float]:
        if hasattr(line, "to_dict"):
            return {
                str(key): float(value)
                for key, value in line.to_dict().items()
                if isinstance(value, (int, float))
            }
        return {
            name: float(getattr(line, name))
            for name in ("x1", "y1", "x2", "y2")
        }


__all__ = ["ProductionBaselineAdapter"]

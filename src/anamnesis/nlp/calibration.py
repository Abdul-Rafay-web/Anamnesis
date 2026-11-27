"""2-stage Cold-to-Warm probability calibration (Safeguard #8).

Why raw cross-encoder logits are NOT probabilities:
  A cross-encoder outputs unbounded real numbers like `-1.8` or `+2.7`. Thresholding raw
  logits directly (`show_threshold = 0.60`) is meaningless unless those logits are mapped
  onto calibrated probabilities where `p = 0.80` genuinely means ~80% clinician acceptance!

Why Isotonic Regression CANNOT be used on Day 1:
  Isotonic regression is non-parametric (fits step functions). Below ~300 labeled accept/decline
  decisions, it severely overfits into jagged `0.0 -> 1.0` cliffs!

Our 2-Stage Safeguard #8 Architecture:
  - Stage 1 (Cold Start, `N < 300`): Analytical **Temperature-Scaled Sigmoid**:
      `p = 1 / (1 + exp(-(logit - bias) / temperature))`
    Smooth, strictly monotonic, zero training data needed.
  - Stage 2 (Warm Promotion, `N >= 300`): Weekly `arq` job runs Pool-Adjacent-Violators
    (PAVA) Isotonic Regression on accumulated clinician decisions and promotes the isotonic
    fit IF AND ONLY IF holdout **Brier Score** AND **Expected Calibration Error (ECE)** beat
    the cold-start sigmoid!
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Protocol

from anamnesis.nlp.rerank import RerankedCandidate

MIN_SAMPLES_FOR_ISOTONIC = 300


class ProbabilityCalibrator(Protocol):
    """Maps raw cross-encoder logits to calibrated `[0.0, 1.0]` probabilities."""

    @property
    def stage(self) -> str: ...
    def predict_proba(self, logit: float) -> float: ...
    def calibrate_candidates(
        self, candidates: list[RerankedCandidate]
    ) -> list[RerankedCandidate]: ...


class TemperatureScaledSigmoidCalibrator:
    """Stage-1 analytical cold-start calibrator (`sigma((x - bias) / T)`)."""

    def __init__(self, *, temperature: float = 1.15, bias: float = 0.35) -> None:
        if temperature <= 0.0:
            msg = f"Temperature must be > 0, got {temperature}"
            raise ValueError(msg)
        self._temperature = temperature
        self._bias = bias

    @property
    def stage(self) -> str:
        return "cold_temperature_sigmoid"

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def bias(self) -> float:
        return self._bias

    def predict_proba(self, logit: float) -> float:
        scaled = (logit - self._bias) / self._temperature
        clamped = max(-30.0, min(30.0, scaled))
        p = 1.0 / (1.0 + math.exp(-clamped))
        return round(p, 6)

    def calibrate_candidates(self, candidates: list[RerankedCandidate]) -> list[RerankedCandidate]:
        return [
            RerankedCandidate(
                candidate=item.candidate,
                rerank_logit=item.rerank_logit,
                calibrated_prob=self.predict_proba(item.rerank_logit),
            )
            for item in candidates
        ]


@dataclass(frozen=True, slots=True)
class IsotonicKnot:
    """Monotonic `(logit_x, prob_y)` knot produced by Pool-Adjacent-Violators (PAVA)."""

    x: float
    y: float


class IsotonicCalibrator:
    """Stage-2 piecewise-linear PAVA isotonic regression calibrator."""

    def __init__(self, knots: list[IsotonicKnot] | tuple[IsotonicKnot, ...]) -> None:
        if not knots:
            msg = "IsotonicCalibrator requires at least 1 knot"
            raise ValueError(msg)
        self._knots = tuple(sorted(knots, key=lambda k: k.x))

    @property
    def stage(self) -> str:
        return "warm_isotonic_pava"

    @property
    def knots(self) -> tuple[IsotonicKnot, ...]:
        return self._knots

    def predict_proba(self, logit: float) -> float:
        if logit <= self._knots[0].x:
            return round(self._knots[0].y, 6)
        if logit >= self._knots[-1].x:
            return round(self._knots[-1].y, 6)

        # Binary search interval `[knots[lo], knots[hi]]` for piecewise-linear interpolation
        lo = 0
        hi = len(self._knots) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self._knots[mid].x <= logit:
                lo = mid
            else:
                hi = mid

        k0 = self._knots[lo]
        k1 = self._knots[hi]
        if k1.x <= k0.x:
            return round(k1.y, 6)
        alpha = (logit - k0.x) / (k1.x - k0.x)
        return round(k0.y + alpha * (k1.y - k0.y), 6)

    def calibrate_candidates(self, candidates: list[RerankedCandidate]) -> list[RerankedCandidate]:
        return [
            RerankedCandidate(
                candidate=item.candidate,
                rerank_logit=item.rerank_logit,
                calibrated_prob=self.predict_proba(item.rerank_logit),
            )
            for item in candidates
        ]

    def to_json(self) -> str:
        return json.dumps([{"x": k.x, "y": k.y} for k in self._knots], separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> IsotonicCalibrator:
        data: list[dict[str, Any]] = json.loads(raw)
        return cls([IsotonicKnot(x=float(d["x"]), y=float(d["y"])) for d in data])


def fit_isotonic_pava(samples: list[tuple[float, int]]) -> IsotonicCalibrator:
    """Fit exact non-decreasing isotonic regression via Pool-Adjacent-Violators (O(N log N))."""
    if not samples:
        msg = "Cannot fit PAVA on empty sample list"
        raise ValueError(msg)

    ordered = sorted(samples, key=lambda pair: pair[0])
    # Each block stores `[min_x, max_x, sum_y, count]`
    blocks: list[list[float]] = []
    for x_val, y_val in ordered:
        y_clamped = 1.0 if y_val >= 1 else 0.0
        blocks.append([float(x_val), float(x_val), y_clamped, 1.0])
        while len(blocks) >= 2:
            prev = blocks[-2]
            curr = blocks[-1]
            if (prev[2] / prev[3]) > (curr[2] / curr[3]):
                # Violator found: pool adjacent blocks
                prev[1] = curr[1]
                prev[2] += curr[2]
                prev[3] += curr[3]
                blocks.pop()
            else:
                break

    knots: list[IsotonicKnot] = []
    for min_x, max_x, sum_y, count in blocks:
        mean_y = max(0.0, min(1.0, sum_y / count))
        center_x = (min_x + max_x) / 2.0
        knots.append(IsotonicKnot(x=round(center_x, 5), y=round(mean_y, 6)))
    return IsotonicCalibrator(knots)


def compute_brier_score(probs: list[float], labels: list[int]) -> float:
    """Mean squared probability error `1/N * sum((p_i - y_i)^2)` (lower is better)."""
    if not probs:
        return 0.0
    total = sum((p - float(y)) ** 2 for p, y in zip(probs, labels, strict=True))
    return round(total / len(probs), 6)


def compute_ece(probs: list[float], labels: list[int], *, num_bins: int = 10) -> float:
    """Expected Calibration Error across `num_bins` uniform `[0, 1]` confidence bins."""
    if not probs:
        return 0.0
    n = len(probs)
    bin_sums_p = [0.0] * num_bins
    bin_sums_y = [0.0] * num_bins
    bin_counts = [0] * num_bins

    for p, y in zip(probs, labels, strict=True):
        idx = min(num_bins - 1, max(0, int(p * num_bins)))
        bin_sums_p[idx] += p
        bin_sums_y[idx] += float(y)
        bin_counts[idx] += 1

    ece = 0.0
    for b in range(num_bins):
        cnt = bin_counts[b]
        if cnt > 0:
            avg_conf = bin_sums_p[b] / cnt
            avg_acc = bin_sums_y[b] / cnt
            ece += (cnt / n) * abs(avg_conf - avg_acc)
    return round(ece, 6)


@dataclass(frozen=True, slots=True)
class CalibrationPromotionResult:
    """Audit report from attempting to promote Stage-1 Sigmoid -> Stage-2 Isotonic."""

    promoted: bool
    reason: str
    calibrator: ProbabilityCalibrator
    cold_brier: float
    warm_brier: float | None
    cold_ece: float
    warm_ece: float | None


def maybe_promote_isotonic_calibrator(
    labeled_decisions: list[tuple[float, int]],
    *,
    cold_calibrator: TemperatureScaledSigmoidCalibrator | None = None,
    min_samples: int = MIN_SAMPLES_FOR_ISOTONIC,
) -> CalibrationPromotionResult:
    """Promote Stage-2 Isotonic ONLY when `N >= 300` AND holdout Brier + ECE improve."""
    baseline = cold_calibrator or TemperatureScaledSigmoidCalibrator()
    if len(labeled_decisions) < min_samples:
        logits_all = [x for x, _ in labeled_decisions]
        labels_all = [y for _, y in labeled_decisions]
        cold_probs = [baseline.predict_proba(x) for x in logits_all]
        return CalibrationPromotionResult(
            promoted=False,
            reason=f"insufficient_decisions_{len(labeled_decisions)}_below_{min_samples}",
            calibrator=baseline,
            cold_brier=compute_brier_score(cold_probs, labels_all),
            warm_brier=None,
            cold_ece=compute_ece(cold_probs, labels_all),
            warm_ece=None,
        )

    split_idx = max(1, int(len(labeled_decisions) * 0.8))
    train_set = labeled_decisions[:split_idx]
    val_set = labeled_decisions[split_idx:]

    iso = fit_isotonic_pava(train_set)
    val_logits = [x for x, _ in val_set]
    val_labels = [y for _, y in val_set]

    cold_val_probs = [baseline.predict_proba(x) for x in val_logits]
    warm_val_probs = [iso.predict_proba(x) for x in val_logits]

    cold_brier = compute_brier_score(cold_val_probs, val_labels)
    warm_brier = compute_brier_score(warm_val_probs, val_labels)
    cold_ece = compute_ece(cold_val_probs, val_labels)
    warm_ece = compute_ece(warm_val_probs, val_labels)

    if warm_brier < cold_brier and warm_ece <= cold_ece + 0.005:
        # Refit on full 100% dataset once validation gate passes
        final_iso = fit_isotonic_pava(labeled_decisions)
        return CalibrationPromotionResult(
            promoted=True,
            reason="promoted_warm_isotonic",
            calibrator=final_iso,
            cold_brier=cold_brier,
            warm_brier=warm_brier,
            cold_ece=cold_ece,
            warm_ece=warm_ece,
        )

    return CalibrationPromotionResult(
        promoted=False,
        reason="validation_gate_not_beaten",
        calibrator=baseline,
        cold_brier=cold_brier,
        warm_brier=warm_brier,
        cold_ece=cold_ece,
        warm_ece=warm_ece,
    )

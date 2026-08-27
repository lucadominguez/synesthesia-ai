"""Deterministic experimental mapping from neural summaries to typography."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from synesthesia_contracts.models import Motion, StyleVector

POLICY_VERSION = "tribe-summary-typography-0.1.0"


@dataclass(frozen=True)
class ReadingSignal:
    value: float
    uncertainty: float

    def __post_init__(self) -> None:
        for name, value in (("value", self.value), ("uncertainty", self.uncertainty)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")


@dataclass(frozen=True)
class ReadingSignals:
    attention_risk: ReadingSignal
    processing_load: ReadingSignal
    surprisal: ReadingSignal
    semantic_salience: ReadingSignal

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, ReadingSignal)
            for value in (
                self.attention_risk,
                self.processing_load,
                self.surprisal,
                self.semantic_salience,
            )
        ):
            raise TypeError("reading signals must contain ReadingSignal values")


@dataclass(frozen=True)
class TypographyResult:
    style: StyleVector
    confidence: float
    style_sha256: str
    policy_version: str = POLICY_VERSION


_PLAIN = StyleVector(
    font_family="ui-sans-serif",
    oklch=(0.25, 0.0, 0.0),
    font_weight=400,
    font_width=100,
    font_slant=0.0,
    scale=1.0,
    letter_spacing_em=0.0,
    word_spacing_em=0.0,
    baseline_em=0.0,
    motion=Motion(),
)


def neural_typography(
    summary: np.ndarray,
    signals: ReadingSignals,
    *,
    model_mode: Literal["real", "fixture"],
    motion_enabled: bool,
) -> TypographyResult:
    if model_mode != "real":
        raise ValueError("typography requires real neural inference")
    if not isinstance(signals, ReadingSignals):
        raise TypeError("signals must be ReadingSignals")
    if type(motion_enabled) is not bool:
        raise TypeError("motion_enabled must be a boolean")
    values = np.asarray(summary, dtype=np.float64)
    if values.shape != (7,):
        raise ValueError("cortical summary must contain seven values")
    if not np.isfinite(values).all():
        raise ValueError("cortical summary must be finite")

    mean, spread, q10, q25, median, q75, q90 = values
    mean_unit = _signed_unit(mean)
    spread_unit = 1.0 - math.exp(-abs(float(spread)))
    q10_unit = _signed_unit(q10)
    q25_unit = _signed_unit(q25)
    median_unit = _signed_unit(median)
    q75_unit = _signed_unit(q75)
    q90_unit = _signed_unit(q90)
    uncertainty = sum(
        signal.uncertainty
        for signal in (
            signals.attention_risk,
            signals.processing_load,
            signals.surprisal,
            signals.semantic_salience,
        )
    ) / 4.0
    confidence = _clamp(1.0 - uncertainty, 0.0, 1.0)

    selected_family = (
        "ui-serif"
        if q90_unit < 1 / 3
        else "ui-monospace"
        if q90_unit > 2 / 3
        else "ui-sans-serif"
    )
    target_lightness = 0.22 + 0.20 * median_unit
    target_chroma = 0.02 + 0.12 * spread_unit
    target_hue = min(q90_unit * 360.0, 359.999999)
    target_weight = 300.0 + 500.0 * mean_unit
    target_width = 85.0 + 30.0 * q10_unit
    target_slant = -12.0 * (1.0 - q25_unit)
    target_scale = 0.90 + 0.22 * signals.surprisal.value
    target_letter_spacing = -0.015 + 0.10 * signals.processing_load.value
    target_word_spacing = 0.14 * signals.processing_load.value
    target_baseline = -0.04 + 0.08 * q75_unit

    style = StyleVector(
        font_family=selected_family if confidence >= 0.5 else _PLAIN.font_family,
        oklch=(
            _mix(_PLAIN.oklch[0], target_lightness, confidence),
            _mix(_PLAIN.oklch[1], target_chroma, confidence),
            _mix(_PLAIN.oklch[2], target_hue, confidence),
        ),
        font_weight=round(_mix(_PLAIN.font_weight, target_weight, confidence)),
        font_width=round(_mix(_PLAIN.font_width, target_width, confidence)),
        font_slant=_mix(_PLAIN.font_slant, target_slant, confidence),
        scale=_mix(_PLAIN.scale, target_scale, confidence),
        letter_spacing_em=_mix(
            _PLAIN.letter_spacing_em, target_letter_spacing, confidence
        ),
        word_spacing_em=_mix(
            _PLAIN.word_spacing_em, target_word_spacing, confidence
        ),
        baseline_em=_mix(_PLAIN.baseline_em, target_baseline, confidence),
        motion=_motion(
            enabled=motion_enabled,
            confidence=confidence,
            attention=signals.attention_risk.value,
            spread=spread_unit,
        ),
    )
    payload = json.dumps(
        style.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return TypographyResult(
        style=style,
        confidence=confidence,
        style_sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
    )


def _motion(*, enabled: bool, confidence: float, attention: float, spread: float) -> Motion:
    if not enabled or confidence == 0.0:
        return Motion()
    amplitude = min(0.12, 0.12 * confidence * spread)
    if amplitude == 0.0:
        return Motion()
    period = round(1200 + 4800 * (1.0 - attention))
    return Motion(kind="pulse", amplitude=amplitude, period_ms=period)


def _signed_unit(value: float) -> float:
    return 0.5 + 0.5 * math.tanh(float(value))


def _mix(plain: float | int, target: float, confidence: float) -> float:
    return float(plain) + (float(target) - float(plain)) * confidence


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


__all__ = [
    "POLICY_VERSION",
    "ReadingSignal",
    "ReadingSignals",
    "TypographyResult",
    "neural_typography",
]

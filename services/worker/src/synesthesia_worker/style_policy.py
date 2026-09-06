"""Deterministic experimental mapping from neural summaries to typography."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import rfc8785
from synesthesia_contracts.models import Motion, StyleVector

POLICY_VERSION = "tribe-spatial-typography-0.2.0"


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

    # Fixed gain, not fitted per passage. 0.005 response units is the
    # display sensitivity of this experimental projection policy.
    f = np.tanh(values / 0.005)
    spread_unit = float(np.linalg.norm(f) / np.sqrt(7))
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

    selected_family = "Roboto Flex Variable"
    target_lightness = 0.56 + 0.04 * float(f[2])
    target_chroma = 0.25
    # Chroma attenuates uncertainty; hue identity never rotates toward red.
    target_hue = math.degrees(math.atan2(float(f[1]), float(f[0]))) % 360.0
    target_weight = 560.0 + 320.0 * float(f[3])
    target_width = 100.0 + 25.0 * float(f[4])
    target_slant = -10.0 * max(0.0, float(f[5]))
    target_scale = 1.0 + 0.18 * float(f[6]) + 0.05 * (2*signals.surprisal.value-1)
    target_letter_spacing = 0.015 + 0.06 * signals.processing_load.value
    target_word_spacing = 0.14 * signals.processing_load.value
    target_baseline = 0.07 * float(f[2])

    style = StyleVector(
        font_family=selected_family if confidence > 0.0 else _PLAIN.font_family,
        oklch=(
            min(0.47, _mix(_PLAIN.oklch[0], target_lightness, confidence)),
            min(0.16, _mix(_PLAIN.oklch[1], target_chroma, confidence)),
            target_hue if confidence > 0.0 else 0.0,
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
    payload = rfc8785.dumps(style.model_dump(mode="json"))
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

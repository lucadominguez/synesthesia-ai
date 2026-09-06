"""Deterministic neural typography policy tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from synesthesia_contracts.models import Motion, StyleVector
from synesthesia_worker.style_policy import (
    POLICY_VERSION,
    ReadingSignal,
    ReadingSignals,
    neural_typography,
)


def signals(*, uncertainty: float = 0.0) -> ReadingSignals:
    return ReadingSignals(
        attention_risk=ReadingSignal(value=0.8, uncertainty=uncertainty),
        processing_load=ReadingSignal(value=0.6, uncertainty=uncertainty),
        surprisal=ReadingSignal(value=0.75, uncertainty=uncertainty),
        semantic_salience=ReadingSignal(value=0.7, uncertainty=uncertainty),
    )


def test_policy_is_deterministic_bounded_and_text_property_only() -> None:
    summary = np.array([0.4, 1.2, -1.0, -0.2, 0.3, 0.9, 1.8], dtype=np.float64)

    first = neural_typography(
        summary, signals(), model_mode="real", motion_enabled=False
    )
    second = neural_typography(
        summary.copy(), signals(), model_mode="real", motion_enabled=False
    )

    assert POLICY_VERSION == "tribe-spatial-typography-0.2.0"
    assert first.style == second.style
    assert first.style_sha256 == second.style_sha256
    assert first.confidence == 1.0
    assert first.style.motion == Motion()
    assert first.style.model_dump().keys() == {
        "font_family",
        "oklch",
        "font_weight",
        "font_width",
        "font_slant",
        "scale",
        "letter_spacing_em",
        "word_spacing_em",
        "baseline_em",
        "motion",
    }
    assert "text" not in first.style.model_dump()
    assert "content" not in json.dumps(first.style.model_dump(mode="json"))


def test_maximum_uncertainty_attenuates_every_transform_to_plain_text() -> None:
    summary = np.array([20.0, 30.0, -10.0, -5.0, 2.0, 9.0, 18.0])

    result = neural_typography(
        summary, signals(uncertainty=1.0), model_mode="real", motion_enabled=True
    )

    assert result.confidence == 0.0
    assert result.style == StyleVector(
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


def test_motion_is_bounded_and_reduced_motion_wins() -> None:
    summary = np.arange(7, dtype=np.float64)

    animated = neural_typography(
        summary, signals(), model_mode="real", motion_enabled=True
    )
    reduced = neural_typography(
        summary, signals(), model_mode="real", motion_enabled=False
    )

    assert animated.style.motion.kind == "pulse"
    assert 0 < animated.style.motion.amplitude <= 0.12
    assert 1200 <= animated.style.motion.period_ms <= 6000
    assert reduced.style.motion == Motion()


def test_real_scale_spatial_features_have_visible_weight_and_width() -> None:
    # Recorded spatial projections from the real text-only smoke, not unit-scale mocks.
    first = np.array([-0.0113, 0.0029, 0.0099, -0.0071, 0.0011, 0.0002, 0.004])
    second = np.array([0.0107, 0.0015, -0.0059, 0.0013, 0.0026, 0.0008, -0.0054])
    a = neural_typography(first, signals(uncertainty=0.52), model_mode="real", motion_enabled=False).style
    b = neural_typography(second, signals(uncertainty=0.52), model_mode="real", motion_enabled=False).style
    assert abs(a.font_weight-b.font_weight) >= 80
    assert abs(a.font_width-b.font_width) >= 3
    assert abs(a.scale-b.scale) >= 0.08


def test_fully_confident_policy_keeps_palette_in_dark_readable_bounds() -> None:
    result = neural_typography(np.ones(7), signals(uncertainty=0.0), model_mode="real", motion_enabled=False)
    assert result.style.oklch[0] <= 0.47
    assert result.style.oklch[1] <= 0.16
    assert result.style.font_slant >= -10.0


def test_fixture_or_nonfinite_payload_cannot_emit_typography() -> None:
    summary = np.arange(7, dtype=np.float64)

    with pytest.raises(ValueError, match="real"):
        neural_typography(
            summary, signals(), model_mode="fixture", motion_enabled=False
        )
    with pytest.raises(ValueError, match="finite"):
        neural_typography(
            np.array([0, 1, 2, 3, 4, 5, np.nan]),
            signals(),
            model_mode="real",
            motion_enabled=False,
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ReadingSignal(value=1.1, uncertainty=0.0)

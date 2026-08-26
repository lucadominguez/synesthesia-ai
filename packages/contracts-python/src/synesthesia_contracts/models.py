"""Canonical neural style contract models.

This module is the single source of truth for the neural style pipeline
contracts. The exported JSON Schema and the generated TypeScript types are
derived from these Pydantic v2 models -- never hand-maintained.

Range conventions (used by Passage and StyleSpan): offsets are half-open
Unicode code-point offsets into the source text, NOT UTF-16 (JS ``string``)
indexes. Passing UTF-16 lengths here will fail validation; the browser layer
(Task 3) is responsible for converting between these code-point offsets and
what the platform exposes.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Non-empty free-form string.
NonEmptyStr = Annotated[str, Field(min_length=1)]

# ``sha256:<64 lowercase hex>`` -- strict canonical form for every hash field.
Sha256Hash = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]

# Motion kinds.
MotionKind = Literal["none", "pulse", "drift", "tremor"]

# Provenance model modes.
ModelMode = Literal["fixture", "real"]


class Motion(BaseModel):
    """Kinetic style motion, with consistency rules tying kind to its params."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: MotionKind = "none"
    amplitude: Annotated[float, Field(ge=0, le=1)] = 0.0
    period_ms: Annotated[int, Field(ge=0, le=20000)] = 0

    @model_validator(mode="after")
    def _validate_motion_consistency(self) -> "Motion":
        if self.kind == "none":
            if self.amplitude != 0 or self.period_ms != 0:
                raise ValueError(
                    "kind='none' requires amplitude=0 and period_ms=0"
                )
        elif self.period_ms == 0:
            raise ValueError("non-'none' motion requires period_ms > 0")
        return self


class StyleVector(BaseModel):
    """A fully-specified neural style vector."""

    model_config = ConfigDict(extra="forbid", strict=True)

    font_family: NonEmptyStr
    # Oklch color: exactly three floats -- L in [0,1], chroma in [0,0.4], hue in [0,360).
    oklch: tuple[
        Annotated[float, Field(ge=0, le=1, title="OkLchLightness")],
        Annotated[float, Field(ge=0, le=0.4, title="OkLchChroma")],
        Annotated[float, Field(ge=0, lt=360, title="OkLchHue")],
    ]
    font_weight: Annotated[int, Field(ge=100, le=900)]
    font_width: Annotated[int, Field(ge=75, le=125)]
    font_slant: Annotated[float, Field(ge=-12, le=0)]
    scale: Annotated[float, Field(ge=0.8, le=1.25)]
    letter_spacing_em: Annotated[float, Field(ge=-0.04, le=0.18)]
    word_spacing_em: Annotated[float, Field(ge=-0.02, le=0.2)]
    baseline_em: Annotated[float, Field(ge=-0.1, le=0.1)]
    motion: Motion = Field(default_factory=Motion)


class Passage(BaseModel):
    """A passage of source text annotated by its offset span.

    ``start``/``end`` are half-open Unicode code-point offsets into ``text``
    (i.e. ``end - start == len(text)`` under Python code-point semantics), not
    UTF-16 indexes or byte offsets. ``end > start`` always.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    document_id: NonEmptyStr
    passage_id: NonEmptyStr
    text: NonEmptyStr
    language: NonEmptyStr
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(gt=0)]

    @model_validator(mode="after")
    def _validate_passage_span(self) -> "Passage":
        if self.end <= self.start:
            raise ValueError("end must be strictly greater than start")
        if self.end - self.start != len(self.text):
            raise ValueError(
                "end - start must equal len(text) in Unicode code-point offsets"
            )
        return self


class StyleSpan(BaseModel):
    """A style applied to a range of a passage.

    Offsets are half-open Unicode code-point offsets.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(gt=0)]
    style: StyleVector
    confidence: Annotated[float, Field(ge=0, le=1)]
    provenance_id: NonEmptyStr

    @model_validator(mode="after")
    def _validate_stylespan_span(self) -> "StyleSpan":
        if self.end <= self.start:
            raise ValueError("end must be strictly greater than start")
        return self


class ProvenanceRecord(BaseModel):
    """Full provenance for a style vector: lineage, encoder, and hashes."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: NonEmptyStr
    source_text_sha256: Sha256Hash
    tribe_source_revision: NonEmptyStr
    tribe_checkpoint: NonEmptyStr
    text_encoder: NonEmptyStr
    dataset_manifests: list[NonEmptyStr] = Field(min_length=1)
    basis_version: NonEmptyStr
    policy_version: NonEmptyStr
    font_file_sha256: Sha256Hash
    neural_features_sha256: Sha256Hash
    style_vector_sha256: Sha256Hash
    real_inference: bool
    model_mode: ModelMode

    @model_validator(mode="after")
    def _validate_mode(self) -> "ProvenanceRecord":
        if self.real_inference != (self.model_mode == "real"):
            raise ValueError(
                "real_inference must be True iff model_mode == 'real'"
            )
        return self


__all__ = [
    "Motion",
    "StyleVector",
    "Passage",
    "StyleSpan",
    "ProvenanceRecord",
]
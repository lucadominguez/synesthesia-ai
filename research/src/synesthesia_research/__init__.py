"""Reproducible Synesthesia research pipelines with lazy public exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

_BASIS_EXPORTS = frozenset(
    {
        "BASIS_VERSION",
        "TRIBE_CHECKPOINT_REVISION",
        "TRIBE_SOURCE_REVISION",
        "CorpusIntegrityError",
        "NeuralStyleBasis",
        "PredictionBatch",
        "ReleaseEligibilityError",
        "ValidatedCorpus",
        "build_basis",
        "discover_prediction_batches",
        "validate_corpus_manifest",
        "write_basis_artifact",
    }
)

if TYPE_CHECKING:
    from .basis import (
        BASIS_VERSION as BASIS_VERSION,
        TRIBE_CHECKPOINT_REVISION as TRIBE_CHECKPOINT_REVISION,
        TRIBE_SOURCE_REVISION as TRIBE_SOURCE_REVISION,
        CorpusIntegrityError as CorpusIntegrityError,
        NeuralStyleBasis as NeuralStyleBasis,
        PredictionBatch as PredictionBatch,
        ReleaseEligibilityError as ReleaseEligibilityError,
        ValidatedCorpus as ValidatedCorpus,
        build_basis as build_basis,
        discover_prediction_batches as discover_prediction_batches,
        validate_corpus_manifest as validate_corpus_manifest,
        write_basis_artifact as write_basis_artifact,
    )


def __getattr__(name: str) -> object:
    if name in _BASIS_EXPORTS:
        from . import basis

        value = getattr(basis, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _BASIS_EXPORTS)


__all__ = sorted(_BASIS_EXPORTS)

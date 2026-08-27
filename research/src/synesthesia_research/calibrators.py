"""Deterministic population-level reading calibrators."""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")


class _Regressor(Protocol):
    def predict(self, values: np.ndarray) -> np.ndarray: ...


class _Classifier(Protocol):
    def predict_proba(self, values: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class BoundedPrediction:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class CalibratorBundle:
    kind: Literal["attention", "regression"]
    feature_columns: tuple[str, ...]
    estimator: object
    uncertainty_radius: float
    random_seed: int
    release_eligible: bool
    training_tier: str
    tribe_enhanced: bool

    def predict(self, frame: pd.DataFrame) -> BoundedPrediction:
        missing = set(self.feature_columns).difference(frame.columns)
        if missing:
            raise ValueError(f"prediction features missing: {sorted(missing)}")
        values = frame.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("prediction features must be finite")
        if self.kind == "attention":
            estimator = cast(_Classifier, self.estimator)
            mean = np.asarray(estimator.predict_proba(values), dtype=np.float64)[:, 1]
        else:
            estimator = cast(_Regressor, self.estimator)
            mean = np.asarray(estimator.predict(values), dtype=np.float64)
        mean = np.clip(mean, 0.0, 1.0)
        lower = np.clip(mean - self.uncertainty_radius, 0.0, 1.0)
        upper = np.clip(mean + self.uncertainty_radius, 0.0, 1.0)
        return BoundedPrediction(mean=mean, lower=lower, upper=upper)


def validate_release_training_frame(frame: pd.DataFrame) -> None:
    if "training_tier" in frame.columns and frame["training_tier"].eq(
        "real-target-text-baseline"
    ).all():
        required_baseline = {
            "tribe_enhanced",
            "provenance_kind",
            "target_manifest_sha256",
        }
        if not required_baseline.issubset(frame.columns):
            raise ValueError("real-target baseline lacks provenance columns")
        if not frame["tribe_enhanced"].map(lambda value: value is False).all():
            raise ValueError("text baseline cannot claim TRIBE enhancement")
        if not frame["provenance_kind"].eq("real:target").all():
            raise ValueError("text baseline requires real target provenance")
        if not frame["target_manifest_sha256"].astype(str).map(_SHA256.fullmatch).all():
            raise ValueError("text baseline contains invalid target manifest checksums")
        return
    required = {
        "is_real_inference",
        "provenance_kind",
        "prediction_artifact_sha256",
    }
    if not required.issubset(frame.columns):
        raise ValueError("release training lacks neural provenance columns")
    if not frame["is_real_inference"].map(lambda value: value is True).all():
        raise ValueError("release training requires real TRIBE inference")
    provenance = frame["provenance_kind"].astype(str)
    if provenance.str.contains("fixture", case=False, regex=False).any():
        raise ValueError("fixture provenance is not release eligible")
    if not provenance.eq("real:tribe").all():
        raise ValueError("release training requires real TRIBE provenance")
    if not frame["prediction_artifact_sha256"].astype(str).map(_SHA256.fullmatch).all():
        raise ValueError("release training contains invalid artifact checksums")


def train_regression_calibrator(
    frame: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
    target_column: str,
    random_seed: int,
    release: bool,
) -> CalibratorBundle:
    if type(random_seed) is not int:
        raise TypeError("random_seed must be an integer")
    _validate_common(frame, feature_columns, target_column, release=release)
    train = frame.loc[frame.split == "train"]
    validation = frame.loc[frame.split == "validation"]
    estimator = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=100,
        random_state=random_seed,
    )
    estimator.fit(
        train.loc[:, list(feature_columns)].to_numpy(dtype=np.float64),
        train[target_column].to_numpy(dtype=np.float64),
    )
    validation_prediction = np.clip(
        estimator.predict(
            validation.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
        ),
        0.0,
        1.0,
    )
    radius = _residual_radius(
        validation[target_column].to_numpy(dtype=np.float64), validation_prediction
    )
    return CalibratorBundle(
        kind="regression",
        feature_columns=feature_columns,
        estimator=estimator,
        uncertainty_radius=radius,
        random_seed=random_seed,
        release_eligible=release,
        training_tier=_training_tier(frame, release),
        tribe_enhanced=_tribe_enhanced(frame, release),
    )


def train_attention_calibrator(
    frame: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
    target_column: str,
    random_seed: int,
    release: bool,
) -> CalibratorBundle:
    if type(random_seed) is not int:
        raise TypeError("random_seed must be an integer")
    _validate_common(frame, feature_columns, target_column, release=release)
    labels = frame[target_column]
    if not labels.isin([0, 1]).all() or labels.nunique() != 2:
        raise ValueError("attention target must contain both binary classes")
    train = frame.loc[frame.split == "train"]
    validation = frame.loc[frame.split == "validation"]
    base = LogisticRegression(max_iter=1000, random_state=random_seed)
    estimator = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    estimator.fit(
        train.loc[:, list(feature_columns)].to_numpy(dtype=np.float64),
        train[target_column].to_numpy(dtype=np.int64),
    )
    validation_prediction = estimator.predict_proba(
        validation.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    )[:, 1]
    radius = _residual_radius(
        validation[target_column].to_numpy(dtype=np.float64), validation_prediction
    )
    return CalibratorBundle(
        kind="attention",
        feature_columns=feature_columns,
        estimator=estimator,
        uncertainty_radius=radius,
        random_seed=random_seed,
        release_eligible=release,
        training_tier=_training_tier(frame, release),
        tribe_enhanced=_tribe_enhanced(frame, release),
    )


def save_calibrator(bundle: CalibratorBundle, path: str | Path) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target, compress=3)


def load_calibrator(path: str | Path) -> CalibratorBundle:
    """Load only a trusted, locally generated calibrator artifact."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Setting the shape on a NumPy array has been deprecated.*",
            category=DeprecationWarning,
            module=r"joblib\.numpy_pickle",
        )
        value = joblib.load(Path(path).expanduser().resolve())
    if not isinstance(value, CalibratorBundle):
        raise ValueError("artifact is not a CalibratorBundle")
    return value


def evaluate_calibrator(
    bundle: CalibratorBundle,
    frame: pd.DataFrame,
    *,
    target_column: str,
) -> dict[str, object]:
    test = frame.loc[frame["split"] == "test"]
    if test.empty:
        raise ValueError("evaluation requires held-out test rows")
    target = test[target_column].to_numpy(dtype=np.float64)
    prediction = bundle.predict(test).mean
    if bundle.kind == "attention":
        if len(np.unique(target)) != 2:
            raise ValueError("attention evaluation requires both classes")
        metrics = {
            "auroc": float(roc_auc_score(target, prediction)),
            "average_precision": float(average_precision_score(target, prediction)),
            "brier": float(brier_score_loss(target, prediction)),
            "calibration_error": _calibration_error(target, prediction),
        }
    else:
        metrics = {
            "mae": float(mean_absolute_error(target, prediction)),
            "r2": float(r2_score(target, prediction)),
        }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("evaluation produced nonfinite metrics")
    return {
        "split": "test",
        "rows": len(test),
        "subjects": int(test["subject_id"].nunique()),
        "metrics": metrics,
        "uncertainty_radius": bundle.uncertainty_radius,
    }


def _validate_common(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    target_column: str,
    *,
    release: bool,
) -> None:
    required = {"subject_id", "split", target_column, *feature_columns}
    if not required.issubset(frame.columns):
        raise ValueError(f"training columns missing: {sorted(required.difference(frame.columns))}")
    if set(frame["split"]) != {"train", "validation", "test"}:
        raise ValueError("training requires train, validation, and test rows")
    subject_split_counts = frame.groupby("subject_id")["split"].nunique()
    if (subject_split_counts > 1).any():
        raise ValueError("subject leakage across data splits")
    values = frame.loc[:, [*feature_columns, target_column]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("training features and targets must be finite")
    targets = frame[target_column].to_numpy(dtype=np.float64)
    if ((targets < 0) | (targets > 1)).any():
        raise ValueError("training targets must be bounded within [0, 1]")
    if release:
        validate_release_training_frame(frame)


def _residual_radius(target: np.ndarray, prediction: np.ndarray) -> float:
    residual = np.abs(target - prediction)
    if not len(residual):
        raise ValueError("validation split is empty")
    radius = float(np.quantile(residual, 0.9))
    if not math.isfinite(radius):
        raise ValueError("uncertainty radius is nonfinite")
    return min(max(radius, 0.0), 1.0)


def _calibration_error(target: np.ndarray, prediction: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 11)
    bins = np.minimum(np.digitize(prediction, edges[1:-1]), 9)
    total = 0.0
    for index in range(10):
        selected = bins == index
        if selected.any():
            total += float(selected.mean()) * abs(
                float(prediction[selected].mean()) - float(target[selected].mean())
            )
    return total


def _training_tier(frame: pd.DataFrame, release: bool) -> str:
    if not release:
        return "unit:synthetic"
    values = frame["training_tier"].astype(str).unique()
    if len(values) != 1:
        raise ValueError("release training tier must be uniform")
    return str(values[0])


def _tribe_enhanced(frame: pd.DataFrame, release: bool) -> bool:
    if not release:
        return False
    if "tribe_enhanced" in frame.columns:
        values = frame["tribe_enhanced"].unique()
        if len(values) != 1:
            raise ValueError("TRIBE enhancement flag must be uniform")
        return bool(values[0])
    return True


__all__ = [
    "BoundedPrediction",
    "CalibratorBundle",
    "evaluate_calibrator",
    "load_calibrator",
    "save_calibrator",
    "train_attention_calibrator",
    "train_regression_calibrator",
    "validate_release_training_frame",
]

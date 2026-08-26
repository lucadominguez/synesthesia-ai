"""Immutable content-addressed storage for TRIBE prediction artifacts."""

from __future__ import annotations

import copy
import errno
import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

import numpy as np

from .tribe.base import TribePrediction, prediction_array_npy_bytes

ARTIFACT_FORMAT_VERSION = "prediction-artifact-v1"
CACHE_KEY_VERSION = "prediction-artifact-key-v1"
_SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


class ArtifactIntegrityError(ValueError):
    """Raised when a stored artifact fails provenance or checksum validation."""


class ArtifactCollisionError(ValueError):
    """Raised when one cache key resolves to different prediction bytes."""


@dataclass(frozen=True)
class ArtifactCacheKey:
    document_sha256: str
    passage_sha256: str
    tribe_source_revision: str
    checkpoint_revision: str
    alignment_version: str
    key_version: str = CACHE_KEY_VERSION

    def __post_init__(self) -> None:
        for field_name in ("document_sha256", "passage_sha256"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
                raise ValueError(
                    f"{field_name} must use sha256:<64 lowercase hex>"
                )
        for field_name in (
            "tribe_source_revision",
            "checkpoint_revision",
            "alignment_version",
            "key_version",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")
            if not value.strip():
                raise ValueError(f"{field_name} must be non-empty")

    def to_dict(self) -> dict[str, str]:
        return {
            "document_sha256": self.document_sha256,
            "passage_sha256": self.passage_sha256,
            "tribe_source_revision": self.tribe_source_revision,
            "checkpoint_revision": self.checkpoint_revision,
            "alignment_version": self.alignment_version,
            "key_version": self.key_version,
        }

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def cache_key_sha256(self) -> str:
        return f"sha256:{self.digest}"


@dataclass(frozen=True)
class StoredPredictionArtifact:
    path: Path
    key: ArtifactCacheKey
    predictions: np.ndarray
    segments: list[dict[str, object]]
    events: list[dict[str, object]] | None
    manifest: dict[str, object]


class PredictionArtifactStore:
    """Filesystem store that publishes complete directories by atomic rename."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: ArtifactCacheKey) -> Path:
        if not isinstance(key, ArtifactCacheKey):
            raise TypeError("key must be ArtifactCacheKey")
        return self.root / key.digest[:2] / key.digest

    def exists(self, key: ArtifactCacheKey) -> bool:
        path = self.path_for(key)
        manifest = path / "manifest.json"
        return (
            path.is_dir()
            and manifest.is_file()
            and not manifest.is_symlink()
        )

    def write(self, key: ArtifactCacheKey, prediction: TribePrediction) -> Path:
        if not isinstance(key, ArtifactCacheKey):
            raise TypeError("key must be ArtifactCacheKey")
        if not isinstance(prediction, TribePrediction):
            raise TypeError("prediction must be TribePrediction")
        if key.tribe_source_revision != prediction.source_revision:
            raise ValueError("cache key source revision does not match prediction")
        if key.checkpoint_revision != prediction.checkpoint_revision:
            raise ValueError("cache key checkpoint revision does not match prediction")

        destination = self.path_for(key)
        if destination.exists():
            return self._resolve_existing(destination, key, prediction)

        bucket = destination.parent
        bucket.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{key.digest}.tmp-", dir=bucket)
        )
        try:
            predictions_payload = prediction_array_npy_bytes(prediction.predictions)
            if _sha256(predictions_payload) != prediction.prediction_sha256:
                raise ValueError("prediction hash does not match canonical array bytes")
            segments_payload = _json_bytes(prediction.segments)
            payloads: dict[str, bytes] = {
                "predictions.npy": predictions_payload,
                "segments.json": segments_payload,
            }
            events = getattr(prediction, "events", None)
            if events is not None:
                if not isinstance(events, list) or not all(
                    isinstance(event, dict) for event in events
                ):
                    raise TypeError("prediction events must be a list of dictionaries")
                payloads["events.json"] = _json_bytes(events)

            for filename, payload in payloads.items():
                self._write_file(temporary / filename, payload)

            manifest = self._manifest(key, prediction, payloads)
            self._write_file(temporary / "manifest.json", _json_bytes(manifest))
            self._fsync_directory(temporary)
            try:
                self._rename_directory(temporary, destination)
            except FileExistsError:
                shutil.rmtree(temporary, ignore_errors=True)
                return self._resolve_existing(destination, key, prediction)
            except OSError as exc:
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                shutil.rmtree(temporary, ignore_errors=True)
                if not destination.is_dir():
                    raise
                return self._resolve_existing(destination, key, prediction)
            self._fsync_directory(bucket)
            return destination
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def read(self, key: ArtifactCacheKey) -> StoredPredictionArtifact:
        path = self.path_for(key)
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise FileNotFoundError(f"artifact manifest not found: {manifest_path}")
        manifest = self._read_manifest(manifest_path)
        self._validate_manifest_identity(manifest, key)
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise ArtifactIntegrityError("manifest files must be an object")
        expected_names = {"predictions.npy", "segments.json"}
        if "events.json" in files:
            expected_names.add("events.json")
        if set(files) != expected_names:
            raise ArtifactIntegrityError("manifest contains unexpected artifact files")

        payloads: dict[str, bytes] = {}
        for filename in sorted(expected_names):
            metadata = files.get(filename)
            if not isinstance(metadata, dict):
                raise ArtifactIntegrityError(f"missing metadata for {filename}")
            payloads[filename] = self._verified_file(path, filename, metadata)

        segments_value = _parse_json(payloads["segments.json"], "segments.json")
        if not isinstance(segments_value, list) or not all(
            isinstance(segment, dict) for segment in segments_value
        ):
            raise ArtifactIntegrityError("segments.json must contain a list of objects")
        segments = cast(list[dict[str, object]], segments_value)
        events: list[dict[str, object]] | None = None
        if "events.json" in payloads:
            events_value = _parse_json(payloads["events.json"], "events.json")
            if not isinstance(events_value, list) or not all(
                isinstance(event, dict) for event in events_value
            ):
                raise ArtifactIntegrityError("events.json must contain a list of objects")
            events = cast(list[dict[str, object]], events_value)

        try:
            loaded = np.load(io.BytesIO(payloads["predictions.npy"]), allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            raise ArtifactIntegrityError(
                "predictions.npy must be a pickle-free NumPy array"
            ) from exc
        try:
            validated = TribePrediction(
                predictions=loaded,
                segments=segments,
                source_revision=key.tribe_source_revision,
                checkpoint_revision=key.checkpoint_revision,
                is_real_inference=bool(manifest.get("is_real_inference")),
            )
        except (TypeError, ValueError) as exc:
            raise ArtifactIntegrityError("stored prediction contract is invalid") from exc

        if manifest.get("prediction_sha256") != validated.prediction_sha256:
            raise ArtifactIntegrityError("prediction checksum mismatch")
        if manifest.get("shape") != list(validated.predictions.shape):
            raise ArtifactIntegrityError("prediction shape mismatch")
        if manifest.get("dtype") != str(validated.predictions.dtype):
            raise ArtifactIntegrityError("prediction dtype mismatch")
        expected_mode = "real" if validated.is_real_inference else "fixture"
        if manifest.get("model_mode") != expected_mode:
            raise ArtifactIntegrityError("model mode mismatch")

        return StoredPredictionArtifact(
            path=path,
            key=key,
            predictions=validated.predictions,
            segments=copy.deepcopy(validated.segments),
            events=copy.deepcopy(events),
            manifest=copy.deepcopy(manifest),
        )

    def _resolve_existing(
        self,
        destination: Path,
        key: ArtifactCacheKey,
        prediction: TribePrediction,
    ) -> Path:
        stored = self.read(key)
        incoming_segments = _json_safe(prediction.segments)
        incoming_events = _json_safe(getattr(prediction, "events", None))
        incoming_device = _device_manifest(prediction)
        if (
            stored.manifest.get("prediction_sha256")
            != prediction.prediction_sha256
            or stored.segments != incoming_segments
            or stored.events != incoming_events
            or stored.manifest.get("device") != incoming_device
        ):
            raise ArtifactCollisionError(
                "cache key already exists with a different artifact payload"
            )
        return destination

    def _manifest(
        self,
        key: ArtifactCacheKey,
        prediction: TribePrediction,
        payloads: dict[str, bytes],
    ) -> dict[str, object]:
        manifest: dict[str, object] = {
            "format_version": ARTIFACT_FORMAT_VERSION,
            "cache_key": key.to_dict(),
            "cache_key_sha256": key.cache_key_sha256,
            "model_mode": "real" if prediction.is_real_inference else "fixture",
            "is_real_inference": prediction.is_real_inference,
            "tribe_source_revision": prediction.source_revision,
            "checkpoint_revision": prediction.checkpoint_revision,
            "prediction_sha256": prediction.prediction_sha256,
            "shape": list(prediction.predictions.shape),
            "dtype": str(prediction.predictions.dtype),
            "files": {
                filename: {
                    "sha256": _sha256(payload),
                    "bytes": len(payload),
                }
                for filename, payload in payloads.items()
            },
        }
        device = _device_manifest(prediction)
        if device is not None:
            manifest["device"] = device
        return manifest

    def _read_manifest(self, path: Path) -> dict[str, object]:
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError("manifest is not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ArtifactIntegrityError("manifest root must be an object")
        return parsed

    def _validate_manifest_identity(
        self, manifest: dict[str, object], key: ArtifactCacheKey
    ) -> None:
        if manifest.get("format_version") != ARTIFACT_FORMAT_VERSION:
            raise ArtifactIntegrityError("artifact format version mismatch")
        if manifest.get("cache_key") != key.to_dict():
            raise ArtifactIntegrityError("cache key mismatch")
        if manifest.get("cache_key_sha256") != key.cache_key_sha256:
            raise ArtifactIntegrityError("cache key checksum mismatch")
        if manifest.get("tribe_source_revision") != key.tribe_source_revision:
            raise ArtifactIntegrityError("source revision mismatch")
        if manifest.get("checkpoint_revision") != key.checkpoint_revision:
            raise ArtifactIntegrityError("checkpoint revision mismatch")
        if type(manifest.get("is_real_inference")) is not bool:
            raise ArtifactIntegrityError("is_real_inference must be boolean")

    def _verified_file(
        self, root: Path, filename: str, metadata: dict[str, object]
    ) -> bytes:
        pure = PurePosixPath(filename)
        if pure.name != filename or pure.is_absolute():
            raise ArtifactIntegrityError("artifact filename is unsafe")
        path = root / filename
        if not path.is_file() or path.is_symlink():
            raise ArtifactIntegrityError(f"artifact file missing: {filename}")
        payload = path.read_bytes()
        expected_hash = metadata.get("sha256")
        expected_bytes = metadata.get("bytes")
        if not isinstance(expected_hash, str) or not _SHA256_PATTERN.fullmatch(
            expected_hash
        ):
            raise ArtifactIntegrityError(f"invalid checksum metadata: {filename}")
        if type(expected_bytes) is not int or expected_bytes < 0:
            raise ArtifactIntegrityError(f"invalid size metadata: {filename}")
        if len(payload) != expected_bytes:
            raise ArtifactIntegrityError(f"size mismatch: {filename}")
        if _sha256(payload) != expected_hash:
            raise ArtifactIntegrityError(f"checksum mismatch: {filename}")
        return payload

    def _write_file(self, path: Path, payload: bytes) -> None:
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

    def _rename_directory(self, source: Path, destination: Path) -> None:
        os.rename(source, destination)

    def _fsync_directory(self, path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(_json_safe(value), indent=2, sort_keys=True, ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def _json_safe(value: object) -> object:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("artifact JSON cannot contain non-finite floats")
        return value
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        converted: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("artifact JSON object keys must be strings")
            converted[key] = _json_safe(item)
        return converted
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [_json_safe(item) for item in value]
    raise TypeError(f"artifact value is not JSON serializable: {type(value).__name__}")


def _device_manifest(prediction: TribePrediction) -> dict[str, object] | None:
    device = getattr(prediction, "device", None)
    if device is None:
        return None
    requested = getattr(device, "requested_device", None)
    available = getattr(device, "cuda_available", None)
    name = getattr(device, "device_name", None)
    total_vram = getattr(device, "total_vram_bytes", None)
    if (
        not isinstance(requested, str)
        or type(available) is not bool
        or not isinstance(name, str)
        or type(total_vram) is not int
    ):
        raise TypeError("prediction device evidence is malformed")
    return {
        "requested": requested,
        "cuda_available": available,
        "name": name,
        "total_vram_bytes": total_vram,
    }


def _parse_json(payload: bytes, filename: str) -> object:
    try:
        return json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ArtifactIntegrityError(f"{filename} is not valid JSON") from exc


def _sha256(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


__all__ = [
    "ARTIFACT_FORMAT_VERSION",
    "CACHE_KEY_VERSION",
    "ArtifactCacheKey",
    "ArtifactCollisionError",
    "ArtifactIntegrityError",
    "PredictionArtifactStore",
    "StoredPredictionArtifact",
]

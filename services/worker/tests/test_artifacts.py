"""Immutable, content-addressed prediction artifact store tests."""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from synesthesia_worker.artifacts import (
    ARTIFACT_FORMAT_VERSION,
    CACHE_KEY_VERSION,
    ArtifactCacheKey,
    ArtifactCollisionError,
    ArtifactIntegrityError,
    PredictionArtifactStore,
)
from synesthesia_worker.tribe.base import TRIBE_CORTICAL_VERTEX_COUNT, TribePrediction
from synesthesia_worker.tribe.real import CudaDeviceEvidence, RealTribePrediction


SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


def cache_key(**overrides: str) -> ArtifactCacheKey:
    values = {
        "document_sha256": SHA_A,
        "passage_sha256": SHA_B,
        "tribe_source_revision": "fixture:source:v1",
        "checkpoint_revision": "fixture:checkpoint:v1",
        "alignment_version": "alignment-v1",
        "key_version": CACHE_KEY_VERSION,
    }
    values.update(overrides)
    return ArtifactCacheKey(**values)


def prediction(
    *, value: float = 0.25, real: bool = False, rows: int = 2
) -> TribePrediction:
    values = np.full(
        (rows, TRIBE_CORTICAL_VERTEX_COUNT), value, dtype=np.float32
    )
    segments = [
        {
            "start": float(index),
            "stop": float(index + 1),
            "word": f"word-{index}",
        }
        for index in range(rows)
    ]
    return TribePrediction(
        predictions=values,
        segments=segments,
        source_revision=(
            "af58661791a351a448a489042a28f6c37e1c14b7"
            if real
            else "fixture:source:v1"
        ),
        checkpoint_revision=(
            "hf:f894e783020944dcd96e5568550afe2aa9743f9f"
            if real
            else "fixture:checkpoint:v1"
        ),
        is_real_inference=real,
    )


def test_cache_key_is_deterministic_and_versioned() -> None:
    first = cache_key()
    second = cache_key()

    assert first.digest == second.digest
    assert len(first.digest) == 64
    assert first.cache_key_sha256 == "sha256:" + first.digest
    assert cache_key(alignment_version="alignment-v2").digest != first.digest
    assert cache_key(tribe_source_revision="fixture:source:v2").digest != first.digest
    assert cache_key(checkpoint_revision="fixture:checkpoint:v2").digest != first.digest
    assert cache_key(key_version="prediction-artifact-key-v2").digest != first.digest


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_sha256", "abc"),
        ("document_sha256", "sha256:" + "A" * 64),
        ("passage_sha256", "sha256:" + "g" * 64),
        ("tribe_source_revision", ""),
        ("checkpoint_revision", "   "),
        ("alignment_version", ""),
        ("key_version", ""),
    ],
)
def test_cache_key_rejects_invalid_fields(field: str, value: str) -> None:
    with pytest.raises((TypeError, ValueError)):
        cache_key(**{field: value})


def test_fixture_artifact_round_trip_is_explicitly_non_real(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()

    artifact_path = store.write(key, prediction())
    stored = store.read(key)

    assert artifact_path == store.path_for(key)
    assert stored.path == artifact_path
    assert stored.manifest["format_version"] == ARTIFACT_FORMAT_VERSION
    assert stored.manifest["model_mode"] == "fixture"
    assert stored.manifest["is_real_inference"] is False
    assert "fixture" in cast(str, stored.manifest["tribe_source_revision"])
    assert stored.predictions.shape == (2, TRIBE_CORTICAL_VERTEX_COUNT)
    assert stored.predictions.dtype == np.float32
    assert stored.predictions.flags.writeable is False
    assert stored.segments[0]["word"] == "word-0"
    assert stored.events is None


def test_real_artifact_round_trip_is_explicitly_real(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key(
        tribe_source_revision="af58661791a351a448a489042a28f6c37e1c14b7",
        checkpoint_revision="hf:f894e783020944dcd96e5568550afe2aa9743f9f",
    )

    store.write(key, prediction(real=True))
    stored = store.read(key)

    assert stored.manifest["model_mode"] == "real"
    assert stored.manifest["is_real_inference"] is True
    assert "fixture" not in cast(str, stored.manifest["tribe_source_revision"])


def test_real_event_records_are_serialized_without_losing_values(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key(
        tribe_source_revision="af58661791a351a448a489042a28f6c37e1c14b7",
        checkpoint_revision="hf:f894e783020944dcd96e5568550afe2aa9743f9f",
    )
    base = prediction(real=True)
    real = RealTribePrediction(
        predictions=base.predictions,
        segments=base.segments,
        source_revision=base.source_revision,
        checkpoint_revision=base.checkpoint_revision,
        is_real_inference=True,
        events=[{"start": np.float32(0.125), "filepath": Path("source.txt")}],
        device=CudaDeviceEvidence(
            requested_device="cuda",
            cuda_available=True,
            device_name="Fake A100",
            total_vram_bytes=40_000_000_000,
        ),
    )

    store.write(key, real)
    stored = store.read(key)

    assert stored.events == [{"start": pytest.approx(0.125), "filepath": "source.txt"}]
    assert stored.manifest["device"] == {
        "requested": "cuda",
        "cuda_available": True,
        "name": "Fake A100",
        "total_vram_bytes": 40_000_000_000,
    }


def test_write_orders_array_first_manifest_last_then_renames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    write_order: list[str] = []
    original_write = store._write_file
    original_rename = store._rename_directory

    def recording_write(path: Path, payload: bytes) -> None:
        write_order.append(path.name)
        original_write(path, payload)

    def asserting_rename(source: Path, destination: Path) -> None:
        assert write_order[0] == "predictions.npy"
        assert write_order[-1] == "manifest.json"
        assert (source / "manifest.json").is_file()
        assert not destination.exists()
        original_rename(source, destination)

    monkeypatch.setattr(store, "_write_file", recording_write)
    monkeypatch.setattr(store, "_rename_directory", asserting_rename)

    store.write(key, prediction())

    assert write_order == ["predictions.npy", "segments.json", "manifest.json"]
    assert store.path_for(key).is_dir()


def test_failed_manifest_write_leaves_no_visible_artifact_or_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    original_write = store._write_file

    def fail_manifest(path: Path, payload: bytes) -> None:
        if path.name == "manifest.json":
            raise OSError("simulated manifest failure")
        original_write(path, payload)

    monkeypatch.setattr(store, "_write_file", fail_manifest)

    with pytest.raises(OSError, match="simulated manifest failure"):
        store.write(key, prediction())

    assert not store.path_for(key).exists()
    bucket = store.path_for(key).parent
    assert list(bucket.glob(f".{key.digest}.tmp-*")) == []


def test_identical_write_is_idempotent(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    first = store.write(key, prediction())
    manifest_before = (first / "manifest.json").read_bytes()

    second = store.write(key, prediction())

    assert second == first
    assert (second / "manifest.json").read_bytes() == manifest_before


def test_concurrent_identical_writers_publish_once_without_temp_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    barrier = threading.Barrier(2)
    original_rename = store._rename_directory

    def racing_rename(source: Path, destination: Path) -> None:
        barrier.wait(timeout=5)
        original_rename(source, destination)

    monkeypatch.setattr(store, "_rename_directory", racing_rename)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(lambda _: store.write(key, prediction()), range(2)))

    assert paths == [store.path_for(key), store.path_for(key)]
    assert store.read(key).predictions.shape == (2, TRIBE_CORTICAL_VERTEX_COUNT)
    assert list(store.path_for(key).parent.glob(f".{key.digest}.tmp-*")) == []


def test_same_key_with_different_prediction_is_collision(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    store.write(key, prediction(value=0.25))

    with pytest.raises(ArtifactCollisionError, match="different artifact payload"):
        store.write(key, prediction(value=0.75))


def test_same_key_and_array_with_different_segments_is_collision(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    original = prediction()
    store.write(key, original)
    changed_segments = [dict(segment) for segment in original.segments]
    changed_segments[0]["word"] = "changed"
    changed = TribePrediction(
        predictions=original.predictions,
        segments=changed_segments,
        source_revision=original.source_revision,
        checkpoint_revision=original.checkpoint_revision,
        is_real_inference=False,
    )

    with pytest.raises(ArtifactCollisionError, match="different artifact payload"):
        store.write(key, changed)


def test_prediction_checksum_mismatch_is_rejected(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    artifact = store.write(key, prediction())
    payload = bytearray((artifact / "predictions.npy").read_bytes())
    payload[-1] ^= 0x01
    (artifact / "predictions.npy").write_bytes(payload)

    with pytest.raises(ArtifactIntegrityError, match="checksum mismatch"):
        store.read(key)


def test_manifest_checksum_tampering_is_rejected(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    artifact = store.write(key, prediction())
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["segments.json"]["sha256"] = "sha256:" + "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="checksum mismatch"):
        store.read(key)


def test_manifest_key_mismatch_is_rejected(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    artifact = store.write(key, prediction())
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cache_key"]["alignment_version"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="cache key mismatch"):
        store.read(key)


def test_object_array_is_rejected_even_with_matching_file_checksum(
    tmp_path: Path,
) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    artifact = store.write(key, prediction())
    object_values = np.empty((2, TRIBE_CORTICAL_VERTEX_COUNT), dtype=object)
    object_values.fill("unsafe")
    np.save(artifact / "predictions.npy", object_values, allow_pickle=True)
    payload = (artifact / "predictions.npy").read_bytes()
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["predictions.npy"]["sha256"] = (
        "sha256:" + hashlib.sha256(payload).hexdigest()
    )
    manifest["files"]["predictions.npy"]["bytes"] = len(payload)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="pickle-free NumPy array"):
        store.read(key)


def test_missing_manifest_means_artifact_is_not_visible(tmp_path: Path) -> None:
    store = PredictionArtifactStore(tmp_path)
    key = cache_key()
    artifact = store.path_for(key)
    artifact.mkdir(parents=True)
    (artifact / "predictions.npy").write_bytes(b"partial")

    assert store.exists(key) is False
    with pytest.raises(FileNotFoundError, match="manifest"):
        store.read(key)


def test_path_is_content_addressed_and_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "store"
    store = PredictionArtifactStore(root)
    key = cache_key()
    monkeypatch.chdir(tmp_path)

    path = store.write(key, prediction())

    assert path == root.resolve() / key.digest[:2] / key.digest
    assert store.read(key).path == path

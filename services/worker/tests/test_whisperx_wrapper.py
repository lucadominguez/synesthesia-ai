"""Pinned offline WhisperX wrapper tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def wrapper() -> Path:
    return Path(__file__).parents[3] / "ops/gpu/uvx-pinned-whisperx"


def fake_whisperx(tmp_path: Path) -> tuple[Path, Path, Path]:
    output = tmp_path / "args.txt"
    environment_output = tmp_path / "environment.txt"
    executable = tmp_path / "whisperx"
    executable.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$@\" >\"$WRAPPER_ARGS_OUT\"\n"
        "printf '%s\\n' \"${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-}\" >\"$WRAPPER_ENV_OUT\"\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable, output, environment_output


def run_wrapper(tmp_path: Path, *arguments: str) -> tuple[list[str], str]:
    executable, output, environment_output = fake_whisperx(tmp_path)
    environment = dict(os.environ)
    environment["SYNESTHESIA_WHISPERX_BIN"] = str(executable)
    environment["WRAPPER_ARGS_OUT"] = str(output)
    environment["WRAPPER_ENV_OUT"] = str(environment_output)
    completed = subprocess.run(
        [str(wrapper()), "whisperx", *arguments],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return (
        output.read_text(encoding="utf-8").splitlines(),
        environment_output.read_text(encoding="utf-8").strip(),
    )


def test_cpu_float16_is_rewritten_to_int8(tmp_path: Path) -> None:
    arguments, force_legacy_load = run_wrapper(
        tmp_path,
        "audio.mp3",
        "--device",
        "cpu",
        "--compute_type",
        "float16",
        "--batch_size",
        "16",
    )

    assert arguments == [
        "audio.mp3",
        "--device",
        "cpu",
        "--compute_type",
        "int8",
        "--batch_size",
        "16",
    ]
    assert force_legacy_load == "1"


def test_cuda_float16_is_unchanged(tmp_path: Path) -> None:
    arguments, force_legacy_load = run_wrapper(
        tmp_path,
        "audio.mp3",
        "--device",
        "cuda",
        "--compute_type",
        "float16",
    )

    assert arguments[-1] == "float16"
    assert force_legacy_load == "1"

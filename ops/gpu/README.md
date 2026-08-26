# Pinned TRIBE v2 GPU Worker

This lane packages the real TRIBE v2 text inference path. Fixture output is never accepted as real output.

## Pinned stack

- TRIBE source: `af58661791a351a448a489042a28f6c37e1c14b7`
- Hugging Face checkpoint: `f894e783020944dcd96e5568550afe2aa9743f9f`
- Model ID: `facebook/tribev2`
- PyTorch: `2.6.0+cu124`
- NumPy: `2.2.6`
- WhisperX: `3.3.4`
- Base image: `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`

The upstream text path converts text to speech, invokes WhisperX for word timings, and then predicts fsaverage5 cortical activity. Upstream invokes `uvx whisperx` without a version. The image replaces only that executable boundary with `ops/gpu/uvx-pinned-whisperx`, which runs the preinstalled WhisperX 3.3.4 console script. `UV_OFFLINE=1` prevents runtime tool resolution. Upstream source is not patched.

Authoritative sources:

- `https://github.com/facebookresearch/tribev2/tree/af58661791a351a448a489042a28f6c37e1c14b7`
- `https://huggingface.co/facebook/tribev2/tree/f894e783020944dcd96e5568550afe2aa9743f9f`
- `https://raw.githubusercontent.com/facebookresearch/tribev2/af58661791a351a448a489042a28f6c37e1c14b7/pyproject.toml`
- `https://pypi.org/project/whisperx/3.3.4/`

TRIBE v2 is licensed CC BY-NC 4.0. This worker is for non-commercial research unless separate permission is obtained.

## Build on a CPU host

The image build installs code and dependencies but does not download model weights or execute inference.

```bash
docker build \
  -f services/worker/Dockerfile.cuda \
  -t synesthesia-worker:tribe-af58661 \
  .
```

## Prove missing-GPU refusal

```bash
docker run --rm synesthesia-worker:tribe-af58661 smoke --text "test"
```

Required result on a non-GPU host:

```text
CUDA GPU with at least 40 GB VRAM required
```

The command must exit nonzero before model loading or checkpoint download.

## Mandatory real smoke test

Requirements:

1. NVIDIA CUDA device with at least 40,000,000,000 bytes of VRAM.
2. Docker NVIDIA runtime (`docker run --gpus all`).
3. `HF_TOKEN` authorized for `meta-llama/Llama-3.2-3B`.
4. A UTF-8 text file.

```bash
export HF_TOKEN=...
ops/gpu/run-smoke.sh research/corpus/frankenstein.txt artifacts/smoke
```

The script verifies:

- `predictions.npy` is finite and shaped `(n_segments, 20484)`;
- `events.json` preserves the upstream word events;
- `segments.json` records each TR time bin;
- `run.json` declares `is_real_inference: true` and `model_mode: real`;
- source, checkpoint, prediction, device, and VRAM provenance are present;
- `checksums.json` matches every emitted artifact.

## Hard gate

A successful image build and a correct missing-GPU refusal do not prove neural inference. Claims of real neural styling remain blocked until the mandatory real smoke test produces all verified artifacts on a 40 GB CUDA host.

"""GPU preflight: run every model once on the GPU before the paid full run (called by scripts/gpu_check.sh).

    python -m src.gpu_check main     # env main: CUDA, Whisper large-v3 float16, pyannote, HF access
    python -m src.gpu_check dfn      # env dfn : DeepFilterNet3 on CUDA
    python -m src.gpu_check re       # env re  : Resemble-Enhance on CUDA

ALLOW_CPU=1 runs the same checks on CPU (only for testing this script on a machine without a GPU).
Each check prints PASS or FAIL; the exit code is the number of failures.
"""
from __future__ import annotations

import os
import sys
import time
import traceback

import numpy as np

SR = 16000
ALLOW_CPU = os.environ.get("ALLOW_CPU") == "1"
results: list[tuple[str, bool, str]] = []


def check(name: str):
    def wrap(fn):
        t0 = time.time()
        try:
            info = fn() or ""
            results.append((name, True, f"{info} ({time.time() - t0:.1f} s)"))
        except Exception as e:  # report every failure, keep going
            traceback.print_exc()
            results.append((name, False, f"{type(e).__name__}: {e}"))
        return fn
    return wrap


def test_audio(sec: float) -> np.ndarray:
    """Speech-like test signal (harmonic tone with a syllable-rate envelope plus light noise)."""
    t = np.arange(int(sec * SR)) / SR
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.5 * t)
    voiced = sum(np.sin(2 * np.pi * k * np.cumsum(f0) / SR) / k for k in range(1, 8))
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t)) * (np.sin(2 * np.pi * 0.2 * t) > -0.3)
    rng = np.random.default_rng(0)
    return (0.05 * env * voiced + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def torch_cuda() -> str:
    import torch
    if not torch.cuda.is_available():
        if ALLOW_CPU:
            return "no GPU (ALLOW_CPU=1)"
        raise RuntimeError(f"torch {torch.__version__} (built for CUDA {torch.version.cuda}) sees no GPU")
    a = torch.randn(2048, 2048, device="cuda")
    (a @ a).sum().item()  # forces a real kernel launch
    return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}"


def device() -> str:
    import torch
    torch.set_flush_denormal(True)  # same CPU guard as the pipeline (near-silent audio is otherwise very slow)
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_main():
    check("torch sees the GPU")(torch_cuda)

    @check("Whisper large-v3 on GPU (float16)")
    def _():
        import torch  # noqa: F401  loads cuBLAS/cuDNN for ctranslate2 (same as src/asr.py)
        import ctranslate2
        from faster_whisper import WhisperModel
        n = ctranslate2.get_cuda_device_count()
        if n == 0 and not ALLOW_CPU:
            raise RuntimeError("ctranslate2 sees no GPU")
        dev, ct = ("cuda", "float16") if n else ("cpu", "int8")
        model = WhisperModel("large-v3" if n else "tiny", device=dev, compute_type=ct)
        segs, _ = model.transcribe(test_audio(10), language="en", beam_size=5, temperature=0.0,
                                   condition_on_previous_text=False, vad_filter=False)
        list(segs)  # decoding runs here; cuDNN/cuBLAS loading errors surface at this point
        return f"{dev}/{ct}"

    @check("pyannote community-1 on GPU")
    def _():
        import torch
        from pyannote.audio import Pipeline
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=os.environ.get("HF_TOKEN"))
        pipe.to(torch.device(device()))
        x = test_audio(30)
        pipe({"waveform": torch.from_numpy(x).unsqueeze(0), "sample_rate": SR, "uri": "check"})
        return device()

    @check("loudness normalisation (pyloudnorm)")
    def _():
        from src.common import loudness, loudness_normalize
        y, _, _ = loudness_normalize(test_audio(5), SR, -26.0, peak_limit=None)
        assert abs(loudness(y) + 26) < 0.1
        return f"{loudness(y):.2f} LUFS"

    @check("Hugging Face access: Svarah (gated dataset)")
    def _():
        from huggingface_hub import hf_hub_download
        hf_hub_download("ai4bharat/Svarah", "README.md", repo_type="dataset", token=os.environ.get("HF_TOKEN"))
        return "ok"

    @check("Hugging Face access: pyannote community-1 (gated model)")
    def _():
        from huggingface_hub import hf_hub_download
        hf_hub_download("pyannote/speaker-diarization-community-1", "config.yaml", token=os.environ.get("HF_TOKEN"))
        return "ok"


def run_dfn():
    check("torch sees the GPU")(torch_cuda)

    @check("DeepFilterNet3 on GPU")
    def _():
        import torch
        from df.enhance import enhance, init_df
        from src.common import resample
        model, st, _ = init_df(log_level="ERROR")
        dev = next(model.parameters()).device
        if dev.type != "cuda" and not ALLOW_CPU:
            raise RuntimeError(f"model weights are on {dev}, not cuda")
        x48 = torch.from_numpy(resample(test_audio(10), SR, st.sr())).unsqueeze(0)
        with torch.no_grad():
            y = enhance(model, st, x48)
        assert y.shape[-1] == x48.shape[-1] and torch.isfinite(y).all()
        return f"model on {dev}"


def run_re():
    check("torch sees the GPU")(torch_cuda)

    @check("Resemble-Enhance denoiser on GPU")
    def _():
        import torch
        from resemble_enhance.enhancer.inference import denoise
        from src.enhance_re import re_weights  # same weight download as the pipeline (no git)
        with torch.no_grad():
            y, new_sr = denoise(torch.from_numpy(test_audio(10)), SR, device(), run_dir=re_weights())
        assert torch.isfinite(y).all() and len(y) > 0
        return f"{device()}, output {new_sr} Hz"


def main():
    env = sys.argv[1] if len(sys.argv) > 1 else ""
    {"main": run_main, "dfn": run_dfn, "re": run_re}[env]()
    for name, ok, info in results:
        print(f"  {'PASS' if ok else 'FAIL'}  [{env}] {name}: {info}", flush=True)
    sys.exit(sum(not ok for _, ok, _ in results))


if __name__ == "__main__":
    main()

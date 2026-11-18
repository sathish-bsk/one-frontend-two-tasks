# One Front-End, Two Tasks

How speech enhancement affects Whisper ASR and pyannote speaker diarization on noisy
Indian-accented English.

> Work in progress. Results tables will be filled from `results/*.csv` once the full grid has run.

## What is measured

| | |
|---|---|
| ASR data | Svarah (AI4Bharat) test set, ~2.5 h subset stratified by native language x gender |
| Diarization data | AMI test set, 16 meetings: Mix-Headset (noise added) and far-field Array1-01 (real room noise, `sdm`) |
| Noise | MUSAN `noise` at clean, 20, 10, 5, 0 dB SNR (AMI: clean, 10, 5 dB, plus the far-field `sdm` recording) |
| Level | Every recording and mixture normalised to -26 LUFS (ITU-R BS.1770) before enhancement, and every file again in memory before Whisper / pyannote. Audio is stored as 32-bit float WAV so brief peaks above full scale are kept, not clipped |
| Front-ends | C0 raw · C1 DeepFilterNet3 · C2 Resemble-Enhance (denoise) · C3 50/50 raw+DFN3 blend · C4 DFN3 with 12 dB attenuation limit (optional) |
| ASR | faster-whisper 1.2.1: large-v3, large-v3-turbo, small; fixed decoding |
| Diarization | pyannote.audio 4.0.7, `speaker-diarization-community-1`, speaker count not given |
| Metrics | corpus WER/CER, DER split into missed / false alarm / confusion, 95% bootstrap CIs, paired tests vs raw, real-time factor |

## Layout

```
configs/grid.yaml     full grid (SNRs, conditions, models, seed, paths)
configs/smoke.yaml    tiny CPU run used to test the pipeline (never reported)
docker/, requirements/  three environments: main, dfn, re
src/                  pipeline steps, one script each
tests/                unit tests for mixing, alignment and scoring
data/                 subset lists and mix logs (audio is never committed)
results/              hypotheses, RTTMs, CSVs, figures, LaTeX tables
```

## Environments

DeepFilterNet3, Resemble-Enhance and pyannote/faster-whisper need incompatible torch versions, so
each runs in its own environment and steps exchange audio files on disk.

| Env | Python | torch | Used by |
|---|---|---|---|
| main | 3.11 | 2.8.0 | prepare, mix, blend, ASR, diarization, scoring, plots |
| dfn | 3.11 | 2.8.0 (DeepFilterNet breaks on >= 2.9) | `enhance_dfn.py` |
| re | 3.11 | 2.1.1 | `enhance_re.py` |

Docker (CPU, any x86_64 machine): `make images`
Linux GPU machine: `bash scripts/setup_vast.sh`, then add `MODE=native` to every `make` call.
Before anything else run `make MODE=native gpu-check` (~3 min): it checks the GPU, driver (CUDA >= 12.8),
disk (>= 50 GB), tools, Hugging Face access and runs every model once on the GPU, and records the
software versions in `results/env/`. In native mode, GPU steps stop with an error instead of falling
back to CPU (`REQUIRE_GPU=0` to override). Run the whole grid in that one environment.

Both gated Hugging Face resources need their terms accepted while logged in, and a read token in
`HF_TOKEN` (the Makefile reads `~/.cache/huggingface/token` if the variable is unset):
[ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah),
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).

## Running

```bash
make test                         # unit tests
make smoke                        # whole pipeline on toy data, CPU, ~minutes

# full grid (GPU machine, MODE=native)
make prepare-svarah prepare-ami
make mix CORPUS=svarah && make mix CORPUS=ami
make enhance-dfn CORPUS=svarah    # and CORPUS=ami
make enhance-re  CORPUS=svarah
make blend CORPUS=svarah && make blend CORPUS=ami
make asr MODEL=large-v3           # also large-v3-turbo, small (can run in parallel)
make diarize
make score-wer score-der plots
```

Reproduce Table 1 and Figure 1 from the committed hypotheses: `make table1`.

Every step skips outputs that already exist, so an interrupted run can simply be restarted.
Add `LIMIT=20` to any step to try it on 20 files first.

MUSAN noise: `bash scripts/fetch_musan.sh` streams the [OpenSLR 17](https://www.openslr.org/17/) archive
and keeps only `musan/noise` in `data/raw/musan/noise`.

## Hardware and run time

To be filled in after the full run (`results/tables/rtf.csv`).

## Data licences

Svarah, MUSAN and AMI are CC BY 4.0. No audio is redistributed in this repository; scripts download it.
Code: MIT.

## Citation

To be added once the preprint is live.

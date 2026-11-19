# One Front-End, Two Tasks

Code, configurations and per-item results for the preprint

> **One Front-End, Two Tasks: How Speech Enhancement Affects ASR on Noisy Indian-Accented English and Speaker
> Diarization in Meetings.** Sathish Kumar Balasubramani, 2026. Preprint, Zenodo.
> https://doi.org/10.5281/zenodo.24363180

The study asks whether one speech-enhancement front-end helps both automatic speech recognition (ASR) and speaker
diarization. It does not: no enhancer improved either task, most made both worse, and diarization was hurt more
(mainly through missed speech in pyannote's segmentation stage). Blending at least 50% raw audio back into the
enhanced audio removes almost all of the damage but does not beat raw audio.

## What is in this repository

| Path | Contents |
|---|---|
| `src/` | one script per pipeline step (prepare, mix, enhance, blend, ASR, diarization, scoring, quality metrics) |
| `scripts/` | GPU-run wrappers, `coverage.py` (checks that every result cell exists), `significance.py` (table markers) |
| `configs/` | experiment grid, seeds and paths (`grid.yaml` is the main one) |
| `data/` | subset lists, segment lists and noise-mixing logs (no audio) |
| `results/` | ASR hypotheses, RTTMs, per-utterance / per-meeting scores, summary CSVs, quality metrics, run logs |
| `paper/` | LaTeX source; tables, figure and in-text numbers are generated from `results/` by `paper/make_*.py` |
| `speaker_id_eval/` | side study on speaker-profile scoring (not part of the paper; see its `RESULTS.md`) |
| `tests/` | unit tests for mixing, blending and scoring |
| `requirements/`, `docker/` | pinned environments |

## Experimental grid

| | |
|---|---|
| ASR data | Svarah test subset: 1,701 utterances (2.50 h), 19 first languages, balanced by language and gender |
| Diarization data | AMI test set, 16 meetings: headset mix (clean, and with noise added) and far-field Array1-01 (`sdm`, real room noise) |
| Noise | MUSAN `noise`; Svarah at 20/10/5/0 dB SNR, AMI at 10/5/0/-5 dB; same seeded segment at every SNR |
| Level | every signal normalised to -26 LUFS before enhancement and before every back-end; 32-bit float WAV |
| Front-ends | raw; DeepFilterNet3 (DFN3); DFN3 with 12 dB attenuation limit; Resemble-Enhance denoiser (ASR only); Demucs DNS64; spectral gating with noisereduce (diarization only); blends `w*raw + (1-w)*DFN3` (w = 0.1, 0.25, 0.5, 0.75) and `0.5*raw + 0.5*SG` |
| ASR | Whisper large-v3, large-v3-turbo, small (faster-whisper 1.2.1, beam 5, temperature 0); Parakeet-TDT 0.6B v2 (NeMo, greedy) |
| Diarization | pyannote `speaker-diarization-community-1` (pyannote.audio 4.0.7); Streaming Sortformer v2; number of speakers not given |
| Metrics | WER (Whisper normaliser); DER with collar 0, split into missed speech, false alarm, confusion; SI-SDR, SAR, STOI, PESQ, DNSMOS |
| Statistics | paired bootstrap over speakers (Svarah) or meetings (AMI), Holm-corrected within five test families (`scripts/significance.py`) |

## Reproducing the paper's tables and figure (no GPU, minutes)

All numbers in the paper come from the CSVs in `results/`:

```bash
python -m venv .venv-paper && .venv-paper/bin/pip install numpy matplotlib
.venv-paper/bin/python scripts/significance.py     # significance markers -> results/significance*.csv
.venv-paper/bin/python paper/make_tables.py        # paper/tables/*.tex and paper/numbers.tex
.venv-paper/bin/python paper/make_figure.py        # paper/figures/fig1_wer_vs_snr.pdf
python3 scripts/coverage.py                        # confirms every result cell of the grid exists
```

Then build `paper/main.tex` with pdflatex + bibtex (Interspeech 2026 class included).

## Re-running the experiments (GPU)

The runs used one NVIDIA RTX 4080 (later additions: RTX 4080 SUPER). DeepFilterNet3, Resemble-Enhance and
pyannote/faster-whisper need incompatible torch versions, so each runs in its own environment:

| Env | Python | torch | Used by |
|---|---|---|---|
| main | 3.11 | 2.8.0 | prepare, mix, blend, ASR, diarization, scoring |
| dfn | 3.11 | 2.8.0 (DeepFilterNet breaks on >= 2.9) | `enhance_dfn.py` |
| re | 3.11 | 2.1.1 | `enhance_re.py` |
| nemo, quality | 3.11 | see `requirements/` | Parakeet, Sortformer; quality metrics |

```bash
bash scripts/setup_vast.sh                # creates the environments on a Linux GPU machine
make MODE=native gpu-check                # ~3 min: GPU, drivers, disk, models, Hugging Face access
make MODE=native full                     # core grid: Whisper + pyannote, raw / DFN3 / DFN3-12dB / RE / blend
bash scripts/run_parakeet.sh              # Parakeet
bash scripts/run_demucs.sh                # Demucs
bash scripts/run_lowsnr.sh                # 0 / -5 dB AMI and spectral gating
bash scripts/run_split.sh                 # enhanced audio for one pyannote stage only
bash scripts/sweep_blend.sh               # blend-weight sweep
bash scripts/run_parakeet_rest.sh         # Parakeet on the remaining front-ends
bash scripts/run_sortformer_sweep.sh      # Sortformer blend sweep
bash scripts/run_gaps.sh                  # every remaining cell (SG blend, AMI WER sweep, ...)
```

Every step skips outputs that already exist, so an interrupted run can be restarted with the same command.
`make smoke` runs the whole pipeline on toy data on a CPU. Software versions of each run are in `results/env/`.

Gated resources (accept the terms on Hugging Face and provide a read token in `HF_TOKEN`):
[ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah),
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
MUSAN: `bash scripts/fetch_musan.sh` ([OpenSLR 17](https://www.openslr.org/17/)). AMI: downloaded by `src/prepare_ami.py`.

## Licences

Code: MIT (`LICENSE`). No audio is redistributed; the scripts download it. Svarah, MUSAN and AMI are released
under CC BY 4.0; the reference transcripts and system outputs included in `data/` and `results/` derive from them.

## Citation

```bibtex
@misc{balasubramani2026onefrontend,
  author    = {Sathish Kumar Balasubramani},
  title     = {One Front-End, Two Tasks: How Speech Enhancement Affects ASR on Noisy Indian-Accented English
               and Speaker Diarization in Meetings},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24363180},
  note      = {Preprint}
}
```

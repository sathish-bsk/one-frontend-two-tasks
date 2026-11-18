# One command per pipeline step.
#   Mac (Docker, CPU):      make smoke            (whole pipeline on toy data)
#   GPU machine (venvs):    make MODE=native mix CORPUS=svarah
# Config: GRID=configs/grid.yaml (default) or GRID=configs/smoke.yaml

GRID   ?= configs/grid.yaml
MODE   ?= docker
CORPUS ?= svarah
MODEL  ?= large-v3
LIMIT  ?=
HF_TOKEN ?= $(shell cat $(HOME)/.cache/huggingface/token 2>/dev/null)
export GRID HF_TOKEN

LIM := $(if $(LIMIT),--limit $(LIMIT),)

ifeq ($(MODE),docker)
  DOCKER = docker run --rm -v "$(CURDIR)":/work -e HF_TOKEN -e GRID
  MAIN = $(DOCKER) memoir-main python -m
  DFN  = $(DOCKER) memoir-dfn python -m
  RE   = $(DOCKER) memoir-re python -m
else
  # GPU machine. faster-whisper (ctranslate2) needs the cuBLAS/cuDNN libraries that pip installed inside
  # the venv (faster-whisper README); put them on the library path. GPU steps stop instead of falling
  # back to CPU unless REQUIRE_GPU=0.
  REQUIRE_GPU ?= 1
  export REQUIRE_GPU
  NV_LIBS := $(shell ls -d $(CURDIR)/.venv-main/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
  MAIN = LD_LIBRARY_PATH="$(NV_LIBS)$${LD_LIBRARY_PATH:-}" .venv-main/bin/python -m
  DFN  = .venv-dfn/bin/python -m
  RE   = .venv-re/bin/python -m
endif

.PHONY: images test gpu-check full prepare-svarah prepare-ami mix enhance-dfn enhance-dfn-lim enhance-re blend asr diarize score-wer score-der plots table1 quality smoke

images:
	for e in main dfn re; do docker build -f docker/$$e.Dockerfile -t memoir-$$e . || exit 1; done

test:
	$(MAIN) pytest -q tests

# First thing on a new GPU machine (~3 min): GPU, drivers, disk, all three envs on CUDA, every model
# once on the GPU, Hugging Face access, MUSAN download. Destroy the instance if it fails.
gpu-check:
	MAIN='$(MAIN)' DFN='$(DFN)' RE='$(RE)' bash scripts/gpu_check.sh

prepare-svarah:  ; $(MAIN) src.prepare_svarah $(LIM)
prepare-ami:     ; $(MAIN) src.prepare_ami $(LIM)
mix:             ; $(MAIN) src.mix --corpus $(CORPUS) $(LIM)
enhance-dfn:     ; $(DFN)  src.enhance_dfn --corpus $(CORPUS) $(LIM)
enhance-dfn-lim: ; $(DFN)  src.enhance_dfn --corpus $(CORPUS) --atten-lim 12 $(LIM)
enhance-re:      ; $(RE)   src.enhance_re --corpus $(CORPUS) $(LIM)
blend:           ; $(MAIN) src.blend --corpus $(CORPUS) $(LIM)
asr:             ; $(MAIN) src.asr --model $(MODEL) $(LIM)
diarize:         ; $(MAIN) src.diarize $(LIM)
score-wer:       ; $(MAIN) src.score_wer
score-der:       ; $(MAIN) src.score_der
plots:           ; $(MAIN) src.plots

# Signal-quality metrics (PESQ, STOI, SI-SDR, noise/artefact split, DNSMOS) on CPU, after `full`.
# Needs .venv-quality (scripts/setup_vast.sh) and models/dnsmos/sig_bak_ovr.onnx (downloaded on first run).
DNSMOS_URL = https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
QUALITY = OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-quality/bin/python -m
quality:
	test -f models/dnsmos/sig_bak_ovr.onnx || (mkdir -p models/dnsmos && curl -sSL -o models/dnsmos/sig_bak_ovr.onnx $(DNSMOS_URL))
	$(QUALITY) src.quality --corpus svarah
	$(QUALITY) src.quality --corpus ami

# Table 1 + Figure 1 from the hypotheses already in results/hyp (the README's reproduce command)
table1: score-wer plots

# The whole grid in order on the GPU machine (run inside tmux):  make MODE=native full
# Every step skips finished files, so after an interruption the same command continues where it stopped.
full:
	$(MAIN) src.prepare_svarah
	$(MAIN) src.prepare_ami
	bash scripts/fetch_musan.sh
	$(MAIN) src.mix --corpus svarah
	$(MAIN) src.mix --corpus ami
	DFN='$(DFN)' bash scripts/dfn_parallel.sh svarah
	DFN='$(DFN)' bash scripts/dfn_parallel.sh ami
	DFN='$(DFN)' bash scripts/dfn_parallel.sh svarah --atten-lim 12
	DFN='$(DFN)' bash scripts/dfn_parallel.sh ami --atten-lim 12
	$(RE)   src.enhance_re --corpus svarah
	$(MAIN) src.blend --corpus svarah
	$(MAIN) src.blend --corpus ami
	$(MAIN) src.asr --model large-v3
	$(MAIN) src.asr --model large-v3-turbo
	$(MAIN) src.asr --model small
	$(MAIN) src.diarize
	$(MAIN) src.score_wer
	$(MAIN) src.score_der
	$(MAIN) src.plots

# Whole pipeline on toy data (Mac, Docker CPU). Uses configs/smoke.yaml; writes to *_smoke folders.
smoke:
	$(MAKE) GRID=configs/smoke.yaml MODE=$(MODE) _smoke
_smoke:
	$(MAIN) src.make_smoke_data
	$(MAIN) src.prepare_svarah
	$(MAIN) src.prepare_ami
	$(MAIN) src.mix --corpus svarah
	$(MAIN) src.mix --corpus ami
	$(DFN)  src.enhance_dfn --corpus svarah
	$(DFN)  src.enhance_dfn --corpus ami
	$(RE)   src.enhance_re --corpus svarah
	$(MAIN) src.blend --corpus svarah
	$(MAIN) src.blend --corpus ami
	$(MAIN) src.asr --model small
	$(MAIN) src.diarize
	$(MAIN) src.score_wer
	$(MAIN) src.score_der
	$(MAIN) src.plots

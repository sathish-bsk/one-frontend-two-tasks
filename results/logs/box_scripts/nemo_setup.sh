#!/bin/bash
# NeMo env for Sortformer (second diarization system). CPU/network only.
cd /root/memoir
export PATH=/root/.local/bin:$PATH
echo NEMO=INSTALLING > /root/nemo_status
{ uv venv --allow-existing -p 3.11 .venv-nemo &&
  uv pip install -p .venv-nemo torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 &&
  uv pip install -p .venv-nemo Cython packaging &&
  uv pip install -p .venv-nemo "nemo_toolkit[asr]" soundfile soxr pyyaml pandas &&
  .venv-nemo/bin/python -c "import nemo, torch; from nemo.collections.asr.models import SortformerEncLabelModel; print('nemo', nemo.__version__, torch.__version__, torch.cuda.is_available())"
} >> /root/nemo_setup.log 2>&1 && echo NEMO=READY > /root/nemo_status || echo NEMO=FAILED > /root/nemo_status
uv cache clean >/dev/null 2>&1

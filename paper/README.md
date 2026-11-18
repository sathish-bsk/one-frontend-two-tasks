# Paper workspace

| File | Who | What |
|---|---|---|
| `main.tex` | template | Document; red `[YOU WRITE: ...]` placeholders mark your text |
| `sections/*.tex` | **you** | One file per section; comments list the facts and number macros to use |
| `captions.tex` | **you** | All table/figure captions in one place |
| `numbers.tex`, `tables/*.tex` | generated | `python3 paper/make_tables.py` (from `results/*.csv`; never edit by hand) |
| `refs.bib` | generated | `python3 paper/make_bib.py`; entries marked `% VERIFY` must be checked before citing |
| `figures/` | generated | copied from `results/figures/` |

Build: needs `Interspeech.cls` (+ the kit's other files) from the official Interspeech 2026 paper kit
(Overleaf → "Interspeech Paper Kit" 2026 → Menu → Download → Source). Copy the kit's `.cls`/`.sty`/`.bst`
files into this folder (not its template text).

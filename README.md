# BioBERT NER project

Fine-tunes BERT and BioBERT to recognize disease names on NCBI-Disease, and compares the scores with the BioBERT paper (Lee et al., 2020).

## Setup (once, in Terminal)

```bash
cd ~/School/biobert-ner
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
cd ~/School/biobert-ner
source .venv/bin/activate
caffeinate -i jupyter lab BioBERT_NCBI_baseline.ipynb
```

`caffeinate -i` stops the Mac from going to sleep during training.

1. In JupyterLab, choose Run > Run All Cells. The first settings cell should print `Device: Apple GPU`.
2. The first run is a quick test (`QUICK_TEST = True`). Its scores are not for the report.
3. If it finishes without errors, set `QUICK_TEST = False` and run all cells again.

The first run downloads the two pretrained models from Hugging Face. BioBERT's weights are converted once to a modern format and kept in `models/`. Scores and predictions are saved in `results/` (`results_quick/` for the quick test).

## Improvement: BioBERT + CRF

Run the baseline first, then:

```bash
caffeinate -i jupyter lab BioBERT_CRF_improvement.ipynb
```

With `SEEDS = [42]` it trains only BioBERT+CRF and reads the other scores from `results/`. For the final report, set `SEEDS = [42, 43, 44]`.

## Final experiment

`BioBERT_Final.ipynb` trains all models with seeds 42, 43 and 44 and saves everything in `final/`.

## Demo site

```bash
cd ~/School/biobert-ner
source .venv/bin/activate
python site/app.py
```

Wait for `Ready`, then open http://localhost:8000. It works without internet.

## Files

- `BioBERT_NCBI_baseline.ipynb`: the experiment.
- `BioBERT_CRF_improvement.ipynb`: our improvement, compared with the baseline
- `data/`: NCBI-Disease train, development and test sets, from https://github.com/spyysalo/ncbi-disease
- `models/`: converted BioBERT weights, created on the first run
- `requirements.txt`: Python packages

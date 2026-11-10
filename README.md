# Tri-ChAM

![Tri-ChAM overview](assets/fig01_overview.png)

Tri-ChAM predicts cyclic-peptide chameleonicity from molecular structure. This repository provides the model, datasets, training and prediction commands, and generation-guidance helpers.

## Installation

Use Python 3.10 or later. Install [PyTorch](https://pytorch.org/get-started/locally/) for your CPU or CUDA environment, then run from the repository root:

```bash
python -m pip install -r env/requirements.txt
```

## Train and test

Train a model:

```bash
python train.py --data data/dynamic.csv --output model.pt
```

Evaluate the saved model on the test split:

```bash
python test.py --data data/dynamic.csv --checkpoint model.pt --output predictions.csv
```

Training creates `model.pt`; testing saves predictions to `predictions.csv`. To use the Static dataset, replace `data/dynamic.csv` with `data/static.csv` in both commands.

Add `--device cpu` to run on a CPU. ESM2 weights are downloaded on first use, or you can provide a local model with `--esm esm2.pt`.

## Predict new molecules

Prepare a CSV containing `smiles` and `sequence_json`, where `sequence_json` is a JSON list of monomer names. Follow the format in `data/dynamic.csv` and omit the `split` column when predicting all rows.

```bash
python test.py --data candidates.csv --checkpoint model.pt --output predictions.csv
```

The output contains predicted probabilities and labels. Reusable prediction code is in `src/inference.py`, and generation-guidance helpers are in `src/guided.py`.

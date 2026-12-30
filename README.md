# CS-AWARE-NEXT - MSc Thesis

## Overview

This repository contains the code and LaTeX sources of the MSc thesis *Multi-Label Classification in the CS-Aware-Next Project: Evaluating ML Algorithms for Cybersecurity Filtering and Classification* by Irfan Cela (Computer Science Engineering, Politecnico di Milano, A.Y. 2023-24). Supervised by Prof. Cinzia Cappiello, co-supervised by Camilla Sancricca. The work supports the CS-AWARE-NEXT project, funded by the European Union, which aims to bring AI-based cybersecurity situational awareness from social media into security workflows. The system filters cybersecurity-relevant tweets and classifies them into a hierarchy of categories.

## Pipeline

Notebooks in `notebooks/`, in execution order:

1. `Train-Test split`: one frozen grouped split shared by every later stage (copies of a tweet stay on the same side).
2. `Embeddings`: embeds the corpus once with static GloVe vectors and context-aware encoders (DistilRoBERTa, SBERT and the cybersecurity-specific ATT&CK-BERT).
3. `filter`: binary cybersecurity-relevance classifier; Logistic Regression, Naive Bayes, Random Forest and XGBoost are compared.
4. `categorisation`: hierarchical multi-label classification per category level, comparing the BR, CC, CLR, HOMER, LP, MBR, PSt and RAkEL methods of the `MLC` package (which also implements CDN).
5. `SystemLabelAssignment`: evaluates the two assembled systems on the test set, without training.

The two systems:

- **Two-Step**: the filter drops irrelevant posts, then the `general` categoriser assigns the top-level labels.
- **One-Step**: a single `one step` categoriser assigns the top-level labels directly, with no filter.

Both use the same sub-level categorisers under each predicted parent category. Details: [notebooks/AGENTS.md](notebooks/AGENTS.md); decisions: [notebooks/rebuild.md](notebooks/rebuild.md).

## Repository layout

- `MLC/` - multi-label classifier package (not installed by `uv sync`); see [MLC/AGENTS.md](MLC/AGENTS.md).
- `notebooks/` - pipeline notebooks and their modules; see [notebooks/AGENTS.md](notebooks/AGENTS.md).
- `scripts/` - notebook runner (`run_notebooks.py`), Kaggle bundle generator (`kaggle_bundle.py`), Kaggle requirements export (`export_kaggle_requirements.py`) and thesis figures (`thesis_figures.py`); see [scripts/AGENTS.md](scripts/AGENTS.md).
- `thesis/` - LaTeX thesis sources; see [thesis/AGENTS.md](thesis/AGENTS.md).
- `device.py` - XGBoost device selection (`COMPUTE_DEVICE`).
- `experiments.toml` - declarative manifest of notebooks, environment, inputs and Kaggle targets.
- `data/` - dataset archives; extracted data is local-only (see below).

Project-wide conventions and navigation: [AGENTS.md](AGENTS.md).

## Getting started

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                                   # create .venv from uv.lock (CPU torch pin)
uv run python scripts/run_notebooks.py --prepare          # extract the data archives
uv run python scripts/run_notebooks.py --list             # show the notebook manifest
uv run python scripts/run_notebooks.py --target local     # run local notebooks headlessly
uv run python scripts/run_notebooks.py --target local --only 'Train-Test split' --out runs/splits   # split used by later stages
```

Run commands from the repository root. Results are written to `runs/<UTC timestamp>/` (gitignored). Run statuses and options: [AGENTS.md](AGENTS.md#notebook-runner).

## GPU runs on Kaggle

GPU experiments run on Kaggle, not with `uv sync`. `scripts/kaggle_bundle.py` builds the bundles from `experiments.toml`, and the bootstrap installs `requirements-kaggle.txt`. Operating steps (build, push, status, fetch, quota) are in [scripts/AGENTS.md](scripts/AGENTS.md); run history is in [notebooks/kaggle-runs.md](notebooks/kaggle-runs.md).

## Data and local-only files

Two dataset archives are tracked:

- `data/tweets-dataset-for-cyberattack-detection.zip` (`tweets_final.csv`): the pipeline input, extracted by `--prepare`.
- `data/tweets-dataset.zip` (`filter_train.csv`, `filter_test.csv`, `categories_train.csv`, `categories_test.csv`): splits from before the current pipeline, not used.

These are gitignored and not part of a clone: the extracted data, `models/`, `mappings/`, `embedders/` (GloVe files), `img/`, `docs/`, `runs/`, `.env` and `.conda/`. Notebooks take their paths from environment variables, set by the runner from `experiments.toml` or read from an untracked `.env`. Never commit `.env`.

The Cotov (NistPosts) dataset is not in the repository. Kaggle runs read it from the attached dataset `irfancela/anastasias-twitter-dataset`; see [notebooks/AGENTS.md](notebooks/AGENTS.md) for behaviour when it is unavailable.

## License

Released into the public domain under [The Unlicense](LICENSE).

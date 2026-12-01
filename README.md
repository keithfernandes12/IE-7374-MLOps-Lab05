# Lab 05 – Docker: Reproducible Model Training Image

[![CI](https://github.com/keithfernandes12/IE-7374-MLOps-Lab05/actions/workflows/ci.yml/badge.svg)](https://github.com/keithfernandes12/IE-7374-MLOps-Lab05/actions/workflows/ci.yml)

Based on the course [Docker Lab 1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs/Lab1).
I first completed the original lab as written: build an image that trains a Random Forest on Iris, save the image to a tar file, and run it ([`baseline/`](baseline/)). Then I turned it into a **reproducible training image**: same image + same settings = byte-identical model, with the model, metrics and run metadata written to a mounted folder instead of being lost inside the container.

## What I changed from the original lab

| Area | Original lab | This version |
|---|---|---|
| Base image | `python:3.10` (full Debian, Python 3.10 reached end of life in Oct 2026) | `python:3.12.16-slim-trixie` pinned by **tag and digest** |
| Dependencies | Unpinned `scikit-learn`, `joblib` (resolved to sklearn 1.7.2 today, something else next month) | Every package pinned, `pip check` at build time |
| Build | One stage; `COPY src/` before `pip install`, so any code change reinstalls everything | Multi-stage: deps installed into a venv in a builder stage, requirements copied first for layer caching |
| Image size | 2.07 GB on disk, **551 MB** saved tar | 550 MB on disk, **128 MB** saved tar (4.3× smaller) |
| User | root | Non-root `trainer` (UID 10001) |
| Where the model goes | `/app/iris_model.pkl` *inside* the container, gone after `docker rm` | `/app/artifacts/` mounted from the host: `model.joblib`, `metrics.json`, `metadata.json` |
| Dataset | Iris (150 rows) | Breast Cancer Wisconsin (569 rows, 30 features) by default; Iris and Wine selectable |
| Evaluation | Test split created but never scored | Stratified split, 5-fold CV, test accuracy / macro F1 / ROC AUC / confusion matrix |
| Configuration | Hardcoded | CLI flags or env vars (`--n-estimators 200` or `-e N_ESTIMATORS=200`), validated |
| Quality gate | None | Model saved only if test accuracy ≥ `--min-accuracy` (default 0.90); otherwise exit code 3 (bad settings exit with 2) |
| Traceability | None | `metadata.json` records params, library versions, data SHA-256, model SHA-256, git SHA and image version; OCI labels on the image |
| Tests | None | 21 pytest tests |
| CI | None | GitHub Actions: unit tests, original lab build/save/run, image build, reproducibility and quality-gate checks |

## Files

```
.github/workflows/
└── ci.yml              CI: pytest, original lab, image build + reproducibility + gate checks

baseline/               the original lab, unchanged
├── dockerfile
├── ReadMe.md
└── src/
    ├── main.py
    └── requirements.txt

src/
└── train.py            load data → CV → fit → evaluate → quality gate → write artifacts

tests/
└── test_train.py       config, artifacts, reproducibility, gate, exit codes, multiclass datasets

Dockerfile              multi-stage, pinned base, non-root, ENTRYPOINT python train.py
.dockerignore           build context is just requirements.txt + src/
requirements.txt        runtime deps, all pinned
requirements-dev.txt    adds pytest
pytest.ini              puts src/ on the import path
```

## How to run

Needs only Docker. Commands are the same in PowerShell, macOS and Linux.

```bash
git clone https://github.com/keithfernandes12/IE-7374-MLOps-Lab05.git
cd IE-7374-MLOps-Lab05

docker build -t lab5-trainer:v1 --build-arg IMAGE_VERSION=v1 .
docker run --rm -v "${PWD}/artifacts:/app/artifacts" lab5-trainer:v1
```

Output:

```
Dataset breast_cancer: 455 train / 114 test rows, 30 features
  cv accuracy 0.9626 ± 0.0179
  test accuracy 0.9561  f1_macro 0.9526  roc_auc 0.9937
Quality gate passed (>= 0.9). Saved /app/artifacts/model.joblib sha256=741aceffe03e
```

`artifacts/` on your machine now holds the model and its records. Load it like any scikit-learn model: `joblib.load("artifacts/model.joblib")`.

> **Linux hosts:** the container runs as UID 10001, which can't write to a folder you own. Create the folder yourself first, then run the container as your own user (this is what CI does):
>
> ```bash
> mkdir -p artifacts
> docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/artifacts:/app/artifacts" lab5-trainer:v1
> ```
>
> The `mkdir` matters: if the folder doesn't exist, Docker creates it owned by root, and then even `--user` can't write to it. Docker Desktop on Windows/macOS needs neither step.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Trained, passed the quality gate, model saved |
| `2` | Bad settings, e.g. an unknown dataset, `--min-accuracy` outside 0–1, or more CV folds than rows in the smallest class. Nothing is trained |
| `3` | Trained but failed the quality gate. `metrics.json` and `metadata.json` are written, `model.joblib` is not |

### Changing settings

| Flag | Env var | Default | Notes |
|---|---|---|---|
| `--dataset` | `DATASET` | `breast_cancer` | `breast_cancer`, `iris`, `wine` (built into scikit-learn, no download) |
| `--n-estimators` | `N_ESTIMATORS` | `100` | ≥ 1 |
| `--max-depth` | `MAX_DEPTH` | `none` | ≥ 1 or `none` |
| `--test-size` | `TEST_SIZE` | `0.2` | 0.05–0.5 |
| `--cv-folds` | `CV_FOLDS` | `5` | 1 skips CV; at most the row count of the smallest class |
| `--seed` | `SEED` | `42` | |
| `--min-accuracy` | `MIN_ACCURACY` | `0.90` | quality gate, 0–1 |
| `--output-dir` | `OUTPUT_DIR` | `/app/artifacts` | `artifacts/` when run without Docker |

A flag wins over an env var. Examples:

```bash
docker run --rm -v "${PWD}/artifacts:/app/artifacts" -e DATASET=wine -e N_ESTIMATORS=300 lab5-trainer:v1
docker run --rm -v "${PWD}/artifacts:/app/artifacts" lab5-trainer:v1 --dataset iris --max-depth 3
```

### Running the tests without Docker

Python 3.12:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                          # 21 passed
```

## What gets saved

**`metrics.json`** has no timestamps on purpose, so two runs with the same settings produce an identical file:

```json
{
  "dataset": "breast_cancer",
  "test": {
    "accuracy": 0.9561, "f1_macro": 0.9526, "roc_auc": 0.9937,
    "confusion_matrix": {"labels": ["malignant", "benign"], "matrix": [[39, 3], [2, 70]]}
  },
  "cross_validation": {"folds": 5, "accuracy_mean": 0.9626, "accuracy_std": 0.0179},
  "quality_gate": {"min_accuracy": 0.9, "passed": true}
}
```

**`metadata.json`** answers "where did this model come from?":

```json
{
  "trained_at": "2026-12-01T04:09:01+00:00",
  "image": {"version": "v1", "git_sha": "local"},
  "params": {"dataset": "breast_cancer", "n_estimators": 100, "max_depth": null,
             "test_size": 0.2, "cv_folds": 5, "seed": 42},
  "data": {"n_samples": 569, "n_features": 30, "n_train": 455, "n_test": 114,
           "classes": ["malignant", "benign"],
           "sha256": "25e2eb7b7a8745b1bde5ba18bc4969983d2e2f403291ecd5bde4a29ef30c3859"},
  "model": {"file": "model.joblib",
            "sha256": "741aceffe03e3367aa90c69f9c3e25021a5537b0db24b42f49b577dbd5b80ba2",
            "size_bytes": 324361},
  "environment": {"python": "3.12.16", "scikit_learn": "1.9.1", "numpy": "2.5.5", "joblib": "1.6.0"}
}
```

## Design choices

- **Reproducible by construction, then checked.** Three things have to be fixed for the same model to come out every time: the base image (pinned by digest), the library versions (pinned in `requirements.txt`), and the randomness (`random_state` everywhere, and `n_jobs=1` so results don't depend on the machine's core count). A test and a CI step both train twice and compare the model files byte for byte.
- **Artifacts live outside the container.** A container should be disposable. In the original lab, `docker diff` shows `A /app/iris_model.pkl`: the model only exists in that one stopped container's writable layer, and `docker run --rm` would throw it away.
- **Timestamps only in `metadata.json`.** Keeping run-specific data out of `metrics.json` and the model means reproducibility can be checked with a plain `cmp`.
- **Quality gate as an exit code.** A scheduler (Airflow, a CI job, Kubernetes) only needs the exit code to know whether to promote the model. A failed run still writes `metrics.json` saying why, and removes any older `model.joblib` in the folder so it can't be mistaken for this run's output. The gate uses **3**, not 2, because `argparse` already exits with 2 for bad arguments; with separate codes a scheduler can tell "the model is too weak" from "the job is misconfigured".
- **The gate compares the exact accuracy.** Scores are rounded to 4 decimals only when written to `metrics.json`. Comparing the rounded value would let a model at 0.89996 pass a 0.90 gate.
- **Settings by env var or flag.** Env vars suit orchestration (`docker run -e`, compose, Kubernetes); flags suit a person at a terminal. `ENTRYPOINT ["python", "train.py"]` lets flags go straight after the image name.
- **Multi-stage build.** The builder stage has pip and its cache; the runtime stage only gets the finished virtual environment and `train.py`. Of the 128 MB saved image, the venv (NumPy, SciPy, scikit-learn) is most of it.
- **Fixed non-root UID.** If the container is ever compromised it isn't root, and a fixed UID (10001) makes it predictable which host user needs write access to a mounted folder.

## Verifying it works

All of these were run locally on Windows (Docker Desktop 4.97.0, Docker Engine 29.9.2) and run in CI on Ubuntu on every push:

| Check | Command | Result |
|---|---|---|
| Unit tests | `pytest` | 21 passed in 2.7 s |
| Same image, two runs | train into `artifacts-run1/` and `artifacts-run2/`, then `sha256sum` | Both `741aceff…80ba2`; `metrics.json` identical |
| Different machine, fresh build | CI builds the image from scratch on Ubuntu and trains | Same `741aceff…80ba2` as on Windows |
| Env override | `-e DATASET=wine -e N_ESTIMATORS=300` | Wine, test accuracy 1.000 |
| Flag override | `--dataset iris --max-depth 3` | Iris, test accuracy 0.967 |
| Quality gate | `--min-accuracy 0.99` | `Quality gate FAILED: accuracy 0.9561 < 0.99`, exit code 3, no `model.joblib` |
| Bad input | `--dataset mnist` | `invalid choice: 'mnist'`, exit code 2 |
| Bad input | `--min-accuracy 1.5` | `must be between 0 and 1`, exit code 2 |
| Bad input | `--dataset iris --cv-folds 41` | `more than the smallest class in the training data (40 rows)`, exit code 2 |
| Non-root | `docker image inspect --format '{{.Config.User}}'` | `trainer` (`uid=10001`) |
| Size | `docker save lab5-trainer:v1 > lab5_image.tar` | 128 MB (original: 551 MB) |

## Original lab

The [`baseline/`](baseline/) folder is the course lab exactly as published. I ran its three commands:

```bash
cd baseline
docker build -t lab1:v1 .          # ~60 s, pulls the full python:3.10 image (~550 MB compressed)
docker save lab1:v1 > my_image.tar # 551 MB
docker run lab1:v1                 # The model training was successful
```

It works, and running it showed the issues this version fixes:

- `docker diff` on the finished container shows `A /app/iris_model.pkl`: the model is only in that container's filesystem. Getting it out needs `docker cp`, and `docker run --rm` would delete it.
- `requirements.txt` is unpinned; today it installs scikit-learn 1.7.2 (the last release that supports Python 3.10), so the image built next month may not match.
- `train_test_split` creates `X_test` and `y_test`, but the model is never scored on them.
- The container runs as `root`.
- `COPY src/ .` comes before `pip install`, so editing `main.py` invalidates the install layer.

CI also builds, saves and runs the original lab on every push (the `baseline` job).

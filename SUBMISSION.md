# IE 7374 MLOps: Docker Lab 1 submission

**Repo:** https://github.com/keithfernandes12/IE-7374-MLOps-Lab05

**Commits:**
- [`8a0ae65`](https://github.com/keithfernandes12/IE-7374-MLOps-Lab05/commit/8a0ae65): the original lab as published, in `baseline/`
- [`4afc7e8`](https://github.com/keithfernandes12/IE-7374-MLOps-Lab05/commit/4afc7e8): rebuilt as a reproducible training image, with tests and CI
- [`fe2763e`](https://github.com/keithfernandes12/IE-7374-MLOps-Lab05/commit/fe2763e): fixes from a self-audit (exit codes, gate rounding, input validation, Linux instructions)

## What I did

1. **Ran the original lab** (`baseline/`): `docker build -t lab1:v1 .`, `docker save lab1:v1 > my_image.tar` (551 MB) and `docker run lab1:v1`, which prints "The model training was successful". Running it showed that the model is saved only inside the container (`docker diff` shows `A /app/iris_model.pkl`, and `docker run --rm` deletes it), the test split is never scored, dependencies are unpinned, the container runs as root, and the base image is Python 3.10, which is now end-of-life.
2. **Rebuilt it as a reproducible training image:**
   - Base image pinned by tag and digest (`python:3.12.16-slim-trixie@sha256:…`), every package pinned, `pip check` at build time
   - Multi-stage build with requirements copied first for layer caching; the saved image is 128 MB instead of 551 MB
   - Runs as a non-root user (UID 10001), with OCI labels for the git SHA and image version
   - Writes `model.joblib`, `metrics.json` and `metadata.json` to a mounted `/app/artifacts` folder
   - Breast Cancer dataset by default (Iris and Wine selectable), stratified split, 5-fold CV, test accuracy, macro F1, ROC AUC and a confusion matrix
   - Settings by CLI flag or environment variable, with input validation
   - A quality gate: below the minimum test accuracy, the run exits with code 3 and saves no model (bad settings exit with 2, so the two failures can be told apart)
   - 21 pytest tests and a GitHub Actions workflow
3. **Audited my own work** and fixed what I found: the gate originally shared exit code 2 with `argparse` errors, compared the rounded accuracy, and accepted `--min-accuracy` values outside 0–1; too many CV folds only produced a warning; the Linux instructions missed a `mkdir` step; and the non-root user had no home directory.

## Results

Breast Cancer, 100 trees, seed 42: CV accuracy 0.963 ± 0.018, test accuracy **0.956**, macro F1 0.953, ROC AUC 0.994. The gate passes at 0.90 and correctly fails at 0.99 (exit code 3, no model saved).

**Reproducibility:** two runs of the same image produce a byte-identical model (`sha256 741aceff…80ba2`) and identical `metrics.json`, locally on Windows and in CI on Ubuntu.

## Lesson learned

A model is only reproducible if the base image, the library versions and the randomness are all fixed. A tag like `python:3.10` or an unpinned `scikit-learn` can change under you; today the original lab installs scikit-learn 1.7.2, but a month from now it may install something else. Keeping timestamps out of the model and `metrics.json` also means reproducibility can be checked with a plain byte comparison.

The [README](README.md) has setup steps, a side-by-side comparison with the original, and the full verification table.

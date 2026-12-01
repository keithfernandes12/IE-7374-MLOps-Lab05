"""Train a Random Forest inside a container and write versioned artifacts.

The original lab saved ``iris_model.pkl`` inside the container, where it is lost
as soon as the container is removed. This script writes everything to an output
directory that is meant to be a mounted volume:

    artifacts/
    ├── model.joblib    the fitted classifier (only written if it passes the quality gate)
    ├── metrics.json    test and cross-validation scores, gate result (no timestamps)
    └── metadata.json   parameters, library versions, data and model fingerprints, image info

Every option can be set on the command line or with an environment variable,
so both of these work:

    docker run --rm -v ./artifacts:/app/artifacts lab5-trainer --n-estimators 200
    docker run --rm -v ./artifacts:/app/artifacts -e N_ESTIMATORS=200 lab5-trainer

Exit codes:
    0 = trained and passed the quality gate
    2 = bad configuration (argparse uses 2 for invalid arguments, so the checks in run() do too)
    3 = trained but failed the quality gate, no model saved
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

DATASETS = {
    "breast_cancer": load_breast_cancer,
    "iris": load_iris,
    "wine": load_wine,
}

EXIT_OK = 0
EXIT_BAD_CONFIG = 2
EXIT_GATE_FAILED = 3


def _env(name: str, default: str) -> str:
    """Read an environment variable, treating an empty value as unset."""
    value = os.environ.get(name, "").strip()
    return value if value else default


def _max_depth(value: str) -> int | None:
    """Parse --max-depth: a positive integer, or 'none' for fully grown trees."""
    if value.lower() in {"none", ""}:
        return None
    depth = int(value)
    if depth < 1:
        raise argparse.ArgumentTypeError("max depth must be >= 1 or 'none'")
    return depth


def _test_size(value: str) -> float:
    size = float(value)
    if not 0.05 <= size <= 0.5:
        raise argparse.ArgumentTypeError("test size must be between 0.05 and 0.5")
    return size


def _fraction(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options. Defaults come from environment variables, so a CLI flag wins over an env var."""
    parser = argparse.ArgumentParser(description="Train a Random Forest and save versioned artifacts.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=_env("DATASET", "breast_cancer"))
    parser.add_argument("--n-estimators", type=_positive_int, default=_env("N_ESTIMATORS", "100"))
    parser.add_argument("--max-depth", type=_max_depth, default=_env("MAX_DEPTH", "none"))
    parser.add_argument("--test-size", type=_test_size, default=_env("TEST_SIZE", "0.2"))
    parser.add_argument("--cv-folds", type=_positive_int, default=_env("CV_FOLDS", "5"))
    parser.add_argument("--seed", type=int, default=_env("SEED", "42"))
    parser.add_argument("--min-accuracy", type=_fraction, default=_env("MIN_ACCURACY", "0.90"),
                        help="quality gate: the model is only saved if test accuracy reaches this")
    parser.add_argument("--output-dir", type=Path, default=_env("OUTPUT_DIR", "artifacts"))
    args = parser.parse_args(argv)
    # argparse applies `type` to string defaults too, but an invalid env var choice slips past `choices`
    if args.dataset not in DATASETS:
        parser.error(f"DATASET must be one of {sorted(DATASETS)}, got {args.dataset!r}")
    return args


def load_data(name: str):
    """Return X, y and the class names for one of the built-in scikit-learn datasets (no download needed)."""
    bunch = DATASETS[name]()
    return bunch.data, bunch.target, [str(c) for c in bunch.target_names]


def split(X, y, test_size: float, seed: int):
    """Stratified train/test split, so the class balance is the same in both parts.

    Kept as its own function so the tests can rebuild exactly the same held-out rows.
    """
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def fingerprint(*arrays: np.ndarray) -> str:
    """SHA-256 of the raw array bytes, so a run records exactly which data it was trained on."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model(n_estimators: int, max_depth: int | None, seed: int) -> RandomForestClassifier:
    # n_jobs=1 keeps training single-threaded, so the result does not depend on the machine's core count
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=1)


def evaluate(model, X_test, y_test, class_names: list[str]) -> dict:
    """Scores on the held-out test set. The original lab created a test split but never used it.

    Values are unrounded here, so the quality gate compares the exact accuracy;
    they are rounded only when written to metrics.json.
    """
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    if len(class_names) == 2:
        roc_auc = roc_auc_score(y_test, probabilities[:, 1])
    else:
        roc_auc = roc_auc_score(y_test, probabilities, multi_class="ovr")
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro")),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {
            "labels": class_names,
            "matrix": confusion_matrix(y_test, predictions).tolist(),
        },
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _atomic_dump(model, path: Path) -> None:
    """Write to a temp file and rename, so a crash never leaves a half-written model behind."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(model, tmp)
    os.replace(tmp, path)


def run(args: argparse.Namespace) -> int:
    X, y, class_names = load_data(args.dataset)
    X_train, X_test, y_train, y_test = split(X, y, args.test_size, args.seed)

    # Every CV fold needs at least one row of each class. scikit-learn only warns about this
    # and then produces meaningless fold scores, so treat it as a configuration error.
    smallest_class = int(np.bincount(y_train).min())
    if args.cv_folds > smallest_class:
        print(f"Bad configuration: --cv-folds {args.cv_folds} is more than the smallest class in the "
              f"training data ({smallest_class} rows). Use at most {smallest_class}.", file=sys.stderr)
        return EXIT_BAD_CONFIG

    model = build_model(args.n_estimators, args.max_depth, args.seed)
    folds = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    cv_scores = cross_val_score(model, X_train, y_train, cv=folds, scoring="accuracy") if args.cv_folds > 1 else None

    model.fit(X_train, y_train)
    test_metrics = evaluate(model, X_test, y_test, class_names)
    passed = test_metrics["accuracy"] >= args.min_accuracy

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    if passed:
        _atomic_dump(model, model_path)
    elif model_path.exists():
        # don't leave a model from an earlier run next to metrics that say this run failed
        model_path.unlink()

    metrics = {
        "dataset": args.dataset,
        "test": {
            "accuracy": round(test_metrics["accuracy"], 4),
            "f1_macro": round(test_metrics["f1_macro"], 4),
            "roc_auc": round(test_metrics["roc_auc"], 4),
            "confusion_matrix": test_metrics["confusion_matrix"],
        },
        "cross_validation": None if cv_scores is None else {
            "folds": args.cv_folds,
            "accuracy_mean": round(float(cv_scores.mean()), 4),
            "accuracy_std": round(float(cv_scores.std()), 4),
        },
        "quality_gate": {"min_accuracy": args.min_accuracy, "passed": passed},
    }
    _write_json(output_dir / "metrics.json", metrics)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image": {
            "version": os.environ.get("IMAGE_VERSION", "local"),
            "git_sha": os.environ.get("GIT_SHA", "unknown"),
        },
        "params": {
            "dataset": args.dataset,
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "test_size": args.test_size,
            "cv_folds": args.cv_folds,
            "seed": args.seed,
        },
        "data": {
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "classes": class_names,
            "sha256": fingerprint(X, y),
        },
        "model": {
            "file": model_path.name if passed else None,
            "sha256": sha256_file(model_path) if passed else None,
            "size_bytes": model_path.stat().st_size if passed else None,
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    _write_json(output_dir / "metadata.json", metadata)

    cv_text = "" if cv_scores is None else f"  cv accuracy {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n"
    print(
        f"Dataset {args.dataset}: {X_train.shape[0]} train / {X_test.shape[0]} test rows, {X.shape[1]} features\n"
        f"{cv_text}"
        f"  test accuracy {test_metrics['accuracy']:.4f}  f1_macro {test_metrics['f1_macro']:.4f}"
        f"  roc_auc {test_metrics['roc_auc']:.4f}"
    )
    if passed:
        print(f"Quality gate passed (>= {args.min_accuracy}). Saved {model_path} "
              f"sha256={metadata['model']['sha256'][:12]}")
        return EXIT_OK
    print(f"Quality gate FAILED: accuracy {test_metrics['accuracy']:.4f} < {args.min_accuracy}. "
          "Model not saved.", file=sys.stderr)
    return EXIT_GATE_FAILED


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

import json

import joblib
import pytest

import train

# Small forests keep the suite fast; the behaviour under test doesn't depend on size.
FAST = ["--n-estimators", "20", "--cv-folds", "3"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Make sure settings from the shell (or the Docker image) don't leak into the tests."""
    for name in ["DATASET", "N_ESTIMATORS", "MAX_DEPTH", "TEST_SIZE", "CV_FOLDS", "SEED",
                 "MIN_ACCURACY", "OUTPUT_DIR", "GIT_SHA", "IMAGE_VERSION"]:
        monkeypatch.delenv(name, raising=False)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- configuration ----------

def test_defaults():
    args = train.parse_args([])
    assert args.dataset == "breast_cancer"
    assert args.n_estimators == 100
    assert args.max_depth is None
    assert args.seed == 42
    assert args.min_accuracy == 0.90


def test_env_vars_set_defaults(monkeypatch):
    monkeypatch.setenv("N_ESTIMATORS", "250")
    monkeypatch.setenv("MAX_DEPTH", "6")
    monkeypatch.setenv("DATASET", "wine")
    args = train.parse_args([])
    assert (args.n_estimators, args.max_depth, args.dataset) == (250, 6, "wine")


def test_cli_flag_beats_env_var(monkeypatch):
    monkeypatch.setenv("N_ESTIMATORS", "250")
    assert train.parse_args(["--n-estimators", "10"]).n_estimators == 10


@pytest.mark.parametrize("argv", [
    ["--dataset", "mnist"],
    ["--n-estimators", "0"],
    ["--max-depth", "0"],
    ["--test-size", "0.9"],
    ["--min-accuracy", "1.5"],
    ["--min-accuracy", "-0.1"],
])
def test_invalid_cli_values_are_rejected(argv):
    with pytest.raises(SystemExit):
        train.parse_args(argv)


def test_invalid_dataset_env_var_is_rejected(monkeypatch):
    # argparse doesn't check `choices` against defaults, so parse_args checks it itself
    monkeypatch.setenv("DATASET", "mnist")
    with pytest.raises(SystemExit):
        train.parse_args([])


# ---------- training run ----------

def test_run_writes_all_artifacts(tmp_path):
    code = train.main(FAST + ["--output-dir", str(tmp_path)])
    assert code == train.EXIT_OK
    assert {p.name for p in tmp_path.iterdir()} == {"model.joblib", "metrics.json", "metadata.json"}

    metrics = read_json(tmp_path / "metrics.json")
    assert metrics["quality_gate"]["passed"] is True
    assert metrics["test"]["accuracy"] >= 0.90
    assert metrics["cross_validation"]["folds"] == 3

    metadata = read_json(tmp_path / "metadata.json")
    assert metadata["params"]["n_estimators"] == 20
    assert metadata["data"]["n_test"] + metadata["data"]["n_train"] == metadata["data"]["n_samples"]
    assert metadata["model"]["sha256"] == train.sha256_file(tmp_path / "model.joblib")


def held_out_accuracy(model_dir, dataset="breast_cancer", test_size=0.2, seed=42):
    """Load the saved model and score it on the same held-out rows train.py used."""
    model = joblib.load(model_dir / "model.joblib")
    X, y, _ = train.load_data(dataset)
    _, X_test, _, y_test = train.split(X, y, test_size, seed)
    return model.score(X_test, y_test)


def test_saved_model_matches_reported_test_accuracy(tmp_path):
    train.main(FAST + ["--output-dir", str(tmp_path)])
    reported = read_json(tmp_path / "metrics.json")["test"]["accuracy"]
    assert round(held_out_accuracy(tmp_path), 4) == reported


def test_same_seed_gives_byte_identical_model(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    train.main(FAST + ["--output-dir", str(first)])
    train.main(FAST + ["--output-dir", str(second)])
    assert train.sha256_file(first / "model.joblib") == train.sha256_file(second / "model.joblib")
    # metrics.json has no timestamps, so it must match exactly too
    assert (first / "metrics.json").read_bytes() == (second / "metrics.json").read_bytes()


def test_different_seed_gives_different_model(tmp_path):
    train.main(FAST + ["--seed", "1", "--output-dir", str(tmp_path / "a")])
    train.main(FAST + ["--seed", "2", "--output-dir", str(tmp_path / "b")])
    assert train.sha256_file(tmp_path / "a" / "model.joblib") != train.sha256_file(tmp_path / "b" / "model.joblib")


def test_quality_gate_failure_saves_no_model(tmp_path):
    # Train once so an old model is present, then fail the gate: the stale model must be removed.
    train.main(FAST + ["--output-dir", str(tmp_path)])
    code = train.main(FAST + ["--min-accuracy", "1.0", "--output-dir", str(tmp_path)])
    assert code == train.EXIT_GATE_FAILED
    assert not (tmp_path / "model.joblib").exists()
    assert read_json(tmp_path / "metrics.json")["quality_gate"]["passed"] is False
    assert read_json(tmp_path / "metadata.json")["model"]["sha256"] is None


def test_gate_failure_and_bad_config_have_different_exit_codes():
    # A scheduler must be able to tell "model too weak" from "job misconfigured"
    assert train.EXIT_GATE_FAILED not in (train.EXIT_OK, train.EXIT_BAD_CONFIG)
    with pytest.raises(SystemExit) as error:
        train.parse_args(["--dataset", "mnist"])
    assert error.value.code == train.EXIT_BAD_CONFIG


def test_gate_uses_unrounded_accuracy(tmp_path):
    # Just above the true accuracy must fail, even where rounding to 4 decimals would hide the gap
    train.main(FAST + ["--output-dir", str(tmp_path / "first")])
    exact = held_out_accuracy(tmp_path / "first")
    # str() of a float round-trips exactly, so "at" really is the exact accuracy
    at, just_above = str(exact), str(exact + 1e-9)
    assert round(exact + 1e-9, 4) == round(exact, 4)  # the old rounded comparison would have passed this
    assert train.main(FAST + ["--min-accuracy", at, "--output-dir", str(tmp_path / "at")]) == train.EXIT_OK
    assert train.main(FAST + ["--min-accuracy", just_above, "--output-dir", str(tmp_path / "above")]) == train.EXIT_GATE_FAILED


def test_too_many_cv_folds_is_a_config_error(tmp_path):
    # Iris has 40 training rows per class, so 41 folds can't each contain every class
    code = train.main(["--dataset", "iris", "--cv-folds", "41", "--output-dir", str(tmp_path)])
    assert code == train.EXIT_BAD_CONFIG
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("dataset", ["iris", "wine"])
def test_multiclass_datasets(tmp_path, dataset):
    assert train.main(FAST + ["--dataset", dataset, "--output-dir", str(tmp_path)]) == train.EXIT_OK
    labels = read_json(tmp_path / "metrics.json")["test"]["confusion_matrix"]["labels"]
    assert len(labels) == 3


def test_fingerprint_changes_with_data():
    X, y, _ = train.load_data("iris")
    assert train.fingerprint(X, y) == train.fingerprint(X.copy(), y.copy())
    X2 = X.copy()
    X2[0, 0] += 0.1
    assert train.fingerprint(X, y) != train.fingerprint(X2, y)

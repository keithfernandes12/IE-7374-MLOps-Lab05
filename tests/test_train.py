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


def test_saved_model_loads_and_predicts(tmp_path):
    train.main(FAST + ["--output-dir", str(tmp_path)])
    model = joblib.load(tmp_path / "model.joblib")
    X, y, _ = train.load_data("breast_cancer")
    assert (model.predict(X[:50]) == y[:50]).mean() > 0.9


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
    code = train.main(FAST + ["--min-accuracy", "1.01", "--output-dir", str(tmp_path)])
    assert code == train.EXIT_GATE_FAILED
    assert not (tmp_path / "model.joblib").exists()
    assert read_json(tmp_path / "metrics.json")["quality_gate"]["passed"] is False
    assert read_json(tmp_path / "metadata.json")["model"]["sha256"] is None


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

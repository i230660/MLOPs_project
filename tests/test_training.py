import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.data.features import build_dataset, training_arrays
from src.ml import training
from tests.test_features import make_bars

GRIDS = {"logistic_regression": [{"C": 0.1}, {"C": 1.0}],
         "random_forest": [{"n_estimators": 20, "max_depth": d, "min_samples_leaf": 5} for d in (2, 3)]}


@pytest.fixture(scope="module")
def rows():
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))
    volumes = rng.integers(1_000, 5_000, 300).tolist()
    return build_dataset(make_bars(closes.tolist(), volumes))


@pytest.fixture(scope="module")
def report(rows):
    return training.run(rows, GRIDS, folds=3)


def data_for(rows):
    x, y, dates = training_arrays(rows)
    target = {r["date"]: r["target_date"] for r in rows}
    return {"x": x, "y": y, "dates": dates, "target_dates": [target[d] for d in dates]}


def test_split_is_chronological_60_20_20(rows, report):
    n = len(training_arrays(rows)[1])
    split = report["split"]
    assert [split[p]["rows"] for p in ("train", "validation", "test")] == \
           [int(n * .6), int(n * .8) - int(n * .6), n - int(n * .8)]
    assert split["train"]["end"] < split["validation"]["start"]
    assert split["validation"]["end"] < split["test"]["start"]


def test_shuffled_input_gives_same_result(rows, report):
    shuffled = [rows[i] for i in np.random.default_rng(1).permutation(len(rows))]
    assert training.run(shuffled, GRIDS, folds=3) == report


def test_test_block_cannot_influence_selection(rows, report):
    start = report["split"]["test"]["start"]
    tampered = [dict(r) for r in rows]
    for r in tampered:
        if r["date"] >= start:
            r.update(ret_1d=9.0, rsi_14=0.0, target=None if r["target"] is None else 1 - r["target"])
    other = training.run(tampered, GRIDS, folds=3)
    for name, result in report["models"].items():
        assert other["models"][name]["trials"] == result["trials"]
        assert other["models"][name]["params"] == result["params"]
        assert other["models"][name]["test"] != result["test"]
    assert other["selected"] == report["selected"]


@pytest.mark.parametrize("name", list(GRIDS))
def test_predictions_ignore_future_rows_and_own_labels(rows, name):
    data = data_for(rows)
    start, stop = 150, 180
    _, probs = training.fit_predict(name, GRIDS[name][0], data, start, stop)
    future = {**data, "x": data["x"].copy(), "y": data["y"].copy()}
    future["x"][stop:] *= 100      # rows after the block
    future["y"][start:] ^= 1       # labels of the predicted block and beyond
    _, again = training.fit_predict(name, GRIDS[name][0], future, start, stop)
    np.testing.assert_array_equal(probs, again)


def test_immature_labels_are_excluded(rows):
    data = data_for(rows)
    start = 150
    assert training.matured(data, start) == list(range(start))
    late = {**data, "target_dates": list(data["target_dates"])}
    late["target_dates"][start - 1] = "2999-01-01"  # label resolves after the cutoff
    assert training.matured(late, start) == list(range(start - 1))


def test_scaler_is_fit_on_training_rows_only(rows):
    data = data_for(rows)
    lr, _ = training.fit_predict("logistic_regression", {"C": 1.0}, data, 150, 180)
    np.testing.assert_allclose(lr[0].mean_, data["x"][:150].mean(axis=0))
    assert isinstance(training.make_model("random_forest", {}), RandomForestClassifier)


def test_threshold_ties_are_down():
    m = training.score(np.array([1, 1, 0, 0]), np.array([0.5, 0.51, 0.49, 0.2]))
    assert (m["accuracy"], m["precision"], m["recall"]) == (0.75, 1.0, 0.5)


def test_report_records_metrics_and_params(report):
    for result in report["models"].values():
        for stage in ("validation", "test"):
            assert set(result[stage]) == {"brier", "roc_auc", "accuracy", "precision", "recall", "f1", "rows"}
        assert result["params"] in [t["params"] for t in result["trials"]]
        assert result["params"].items() <= result["estimator_params"].items()
    assert report["selected"] in report["models"]

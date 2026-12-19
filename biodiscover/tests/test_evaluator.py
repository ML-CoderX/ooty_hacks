"""Guard the split check, empirical operating point and reporting supports."""

import pandas as pd
import pytest

from src.benchmark import assert_disjoint
from src.evaluation_metrics import aggregate, rank_novelty, sample, score_classes, score_noise, selective


@pytest.mark.parametrize("shared", ["id", "event_id"])
def test_test_split_overlaps_fail_before_scoring(shared):
    train = {"id": "train-record", "event_id": "train-event", "split": "val"}
    test = {"id": "test-record", "event_id": "test-event", "split": "test"}
    test[shared] = train[shared]
    with pytest.raises(ValueError, match="overlaps train/validation"):
        assert_disjoint(pd.DataFrame([train, test]))


def test_novelty_operating_point_respects_empirical_fpr_and_precision():
    labels = [False] * 20 + [True, True]
    metrics, _ = rank_novelty(labels, [0.2] * 19 + [0.9, 0.95, 0.8])
    assert metrics["recall_at_5pct_fpr"].value == 1
    assert metrics["observed_fpr"].value == pytest.approx(0.05)
    assert metrics["precision_at_5pct_fpr"].value == pytest.approx(2 / 3)
    assert metrics["precision_at_5pct_fpr"].n == 3


def test_missing_predictions_count_as_misses_and_draw_supports_are_preserved():
    metrics = score_classes([("bird", {"bird": 0.9, "frog": 0.1}), ("frog", {})])
    assert metrics["top_1"].value == metrics["balanced_accuracy"].value == 0.5
    assert metrics["per_class_f1"]["frog"].value == 0
    summary = aggregate([{"metric": sample(0.5, 2)}, {"metric": sample(1.0, 3)},
                         {"metric": sample(None, 0)}], seed=42, timestamp="example")["metric"]
    assert summary["value"] == summary["mean"] == 0.75
    assert summary["std"] == pytest.approx(0.3535533906)
    assert (summary["n"], summary["n_samples"], summary["split"], summary["seed"], summary["timestamp"]) == (
        2, 5, "test", 42, "example")


def test_missing_noise_predictions_and_model_abstentions_are_explicit():
    noise = score_noise([])
    assert noise["confusion_matrix"].value is None
    assert noise["biological"]["f1"].value is None
    curve = selective([(0.9, True), (0.6, False), (0.6, True)], population=5)
    assert curve["coverage"] == [0.2, 0.6]
    assert curve["accuracy"] == [1.0, 2 / 3]


def test_clustering_scores_count_hidden_events_missed_by_the_gate():
    import numpy as np

    from src.cluster import _metrics

    scores = _metrics(np.array([[0.0, 1.0], [1.0, 1.0]]), np.array([0, 1]), ["bird", "frog"], 42,
                      missed_truth=("bird", "frog"))
    assert scores["heldout_events"] == 4
    assert scores["heldout_assigned"] == 2
    assert scores["purity"] == 0.5

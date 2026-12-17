"""Known-answer checks for evaluate.py. No dataset text is printed or asserted on."""
import numpy as np
import pandas as pd
import pytest

import evaluate as ev


@pytest.fixture(scope="module")
def df():
    return ev.load()


def test_counts_and_empty_row(df):
    assert len(df) == 2999  # one empty message dropped
    assert (df.label == 0).sum() == 2500 and (df.label == 1).sum() == 499
    assert df["exact"].duplicated().sum() == 127


def test_clean_text_matches_notebook_rules():
    # Single letters are removed, but adjacent ones overlap in the regex: notebook behaviour kept
    assert ev.clean_text("Hello, World! a b Test") == "hello world b test"
    assert ev.clean_text(None) == ""


def test_group_split_keeps_near_duplicates_together(df):
    train, test = ev.group_split(df)
    assert not set(train.group) & set(test.group)
    assert len(test) == 600 and test.label.sum() == 100


def test_vocabulary_comes_from_training_text_only():
    model = ev.pipeline().fit(pd.Series(["cheap pills now", "meeting at noon"]), [1, 0])
    assert "zebra" not in model.named_steps["vectorise"].vocabulary_
    assert np.isfinite(ev.log_odds(model, pd.Series(["zebra meeting"]))).all()


def test_cost_curve_arithmetic():
    rows = ev.cost_curve(np.array([0, 1]), np.array([5.0, -5.0]))
    at_zero = next(r for r in rows if r["threshold"] == 0.0)
    # one false positive (cost 10) and one false negative (cost 1) over 2 emails
    assert at_zero["cost_per_1000"] == pytest.approx(5500.0)


def test_historical_confusion_matrix_replays():
    h = ev.historical_replay()
    assert h["confusion_matrix"] == [[505, 0], [6, 89]]
    assert h["exact_duplicates_test_in_train"] == 39

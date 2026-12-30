"""Run with:  python -m pytest test_external_r2.py   (or just: python test_external_r2.py)"""
import numpy as np
from sklearn.metrics import r2_score
import mlr_utils


def test_argument_order_known_answer():
    meas = np.array([0.0, 1.0, 2.0, 3.0])
    pred = np.array([1.4, 1.5, 1.6, 1.7])                  # shrunken predictions
    r2 = mlr_utils.external_r2(meas, pred, meas)
    assert np.isclose(r2, 1 - np.sum((pred - meas) ** 2) / np.sum((meas - meas.mean()) ** 2))
    # swapped order must give a different number (this is the 2026-12 bug)
    assert not np.isclose(r2, mlr_utils.external_r2(pred, meas, meas))


def test_pooled_equals_sklearn_when_train_is_all_data():
    rng = np.random.default_rng(0)
    meas = rng.normal(size=40)
    pred = meas + rng.normal(scale=0.5, size=40)
    assert np.isclose(mlr_utils.external_r2(meas, pred, meas), r2_score(meas, pred))


def test_predicting_the_training_mean_gives_zero():
    meas = np.array([1.0, 2.0, 3.0, 4.0])
    train = np.array([0.0, 1.0, 2.0])
    pred = np.full(4, train.mean())
    assert np.isclose(mlr_utils.external_r2(meas, pred, train), 0.0)


if __name__ == "__main__":
    test_argument_order_known_answer(); test_pooled_equals_sklearn_when_train_is_all_data(); test_predicting_the_training_mean_gives_zero()
    print("ok")

"""Unit tests: the retrain gate compares the new release with production on old and new engines."""
from mlops.gate import evaluate


def scores(fd001=(12.17, 11.94), new=(45.48, 11.63), kind="FD002"):
    return {"FD001_baseline_rmse": fd001[0], "FD001_test_rmse": fd001[1],
            f"{kind}_baseline_rmse": new[0], f"{kind}_test_rmse": new[1], "cv_rmse": 13.0}


def test_better_on_new_engines_and_no_loss_on_old_passes():
    ok, lines = evaluate(scores())
    assert ok and all(line.startswith("PASS") for line in lines)


def test_losing_more_than_the_tolerance_on_fd001_fails():
    ok, lines = evaluate(scores(fd001=(12.0, 12.8)))
    assert not ok and lines[0].startswith("FAIL  FD001")


def test_no_real_gain_on_the_new_data_fails():
    ok, lines = evaluate(scores(new=(20.0, 19.7)))
    assert not ok and lines[1].startswith("FAIL  FD002")


def test_thresholds_are_configurable():
    assert evaluate(scores(fd001=(12.0, 12.8)), max_regression=1.0)[0]
    assert not evaluate(scores(new=(20.0, 15.0)), min_gain=6.0)[0]


def test_a_first_release_without_retrain_scores_does_not_pass():
    ok, _ = evaluate({"FD001_test_rmse": 12.17, "cv_rmse": 13.0})
    assert not ok

from quant_model_platform.evaluation.gates import passes_promotion_gates


def _folds(*ics):
    return [{"mean_ic": ic} for ic in ics]


def test_single_pool_gate_passes_without_universe_count():
    gate = passes_promotion_gates(_folds(0.05, 0.04, 0.06), baseline_mean_ic=0.01, permutation_p=0.01)
    assert gate["passed"] is True
    assert gate["reason"] == "passed"
    assert gate["scope"] == "single_pool"
    assert gate["fold_count"] == 3


def test_single_pool_gate_reports_permutation_failure():
    gate = passes_promotion_gates(_folds(0.05, 0.04, 0.06), baseline_mean_ic=0.01, permutation_p=0.2)
    assert gate["passed"] is False
    assert gate["reason"] == "permutation_failed"
    assert gate["scope"] == "single_pool"


def test_single_pool_gate_requires_three_folds():
    gate = passes_promotion_gates(_folds(0.05, 0.04), baseline_mean_ic=0.01, permutation_p=0.01)
    assert gate["passed"] is False
    assert gate["reason"] == "insufficient_walk_forward_folds"


def test_single_pool_gate_rejects_ic_below_baseline():
    gate = passes_promotion_gates(_folds(0.05, 0.02, 0.03), baseline_mean_ic=0.04, permutation_p=0.01)
    assert gate["passed"] is False
    assert gate["reason"] == "ic_below_baseline"

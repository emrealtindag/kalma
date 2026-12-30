"""regression tests for quantitative studies in studies/."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studies.study_eskf_nees_consistency import run_nees_study
from studies.study_slam_robust_kernels import run_robust_slam_study
from studies.study_svd_conditioning import run_svd_study


def test_svd_jacobi_beats_normal_equations_at_high_cond() -> None:
    res = run_svd_study()
    assert res["err_jacobi"][-1] < 1e-6
    assert res["err_normal"][-1] > 1e-2
    assert res["err_jacobi"][-1] < 1e-6 * res["err_normal"][-1]


def test_robust_slam_cauchy_rejects_outlier_loops() -> None:
    res = run_robust_slam_study()
    assert res["l2"]["rmse"] > 0.5
    assert res["cauchy"]["rmse"] < 0.2 * res["l2"]["rmse"]


def test_eskf_nees_consistency_within_bounds() -> None:
    res = run_nees_study(n_trials=8, n_steps=350, seed=7)
    assert 1.0 <= res["mean_pos_nees"] <= 6.5
    assert res["mean_ba_err"] < 0.15
    assert res["mean_bg_err"] < 0.04

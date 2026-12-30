# quantitative studies

reproducible numerical studies live in `studies/` and are regression-tested by `tests/test_studies.py`.

## 1. one-sided jacobi svd vs normal equations

script: `studies/study_svd_conditioning.py`

forming $A^T A$ squares the condition number ($\kappa(A^T A) = \kappa(A)^2$), wiping out precision in the smallest singular value once $\kappa(A) \gtrsim 10^8$ in float64. `kalma.linalg.svd_jacobi` orthogonalizes columns directly:

| cond(A) | jacobi rel err | numpy rel err | sqrt(eig(A^T A)) rel err |
| ---: | ---: | ---: | ---: |
| 1e+01 | 4.16e-16 | 5.55e-16 | 3.47e-15 |
| 1e+03 | 5.64e-15 | 2.60e-14 | 1.74e-11 |
| 1e+05 | 2.03e-13 | 3.01e-12 | 5.57e-08 |
| 1e+07 | 7.17e-11 | 4.51e-11 | 1.97e-03 |
| 1e+08 | 1.41e-09 | 4.19e-10 | 6.47e-02 |

## 2. robust m-estimator kernels in 3d pose graph slam

script: `studies/study_slam_robust_kernels.py`

with 1 valid loop-closure edge and 2 corrupted outlier loops (`+3.0 m` / `0.8 rad` gross error), per-element irls suppresses false closures:

- initial drifted rmse: `0.4063 m`
- `L2Loss` rmse: `1.1189 m` (18 iters)
- `HuberLoss(delta=0.2)` rmse: `0.6797 m` (60 iters)
- `CauchyLoss(scale=0.15)` rmse: **`0.0005 m`** (5 iters)

## 3. 15-state eskf monte-carlo nees consistency

script: `studies/study_eskf_nees_consistency.py`

12-trial monte-carlo evaluation of the normalized estimation error squared ($\tilde{x}^T P^{-1} \tilde{x}$, ideal expectation $\approx 3.0$ for 3-dof sub-blocks):

- mean 3d position nees: **`2.734`**
- mean 3d attitude nees: `0.970` (slightly conservative attitude covariance)
- mean final accel bias error: `0.1157 m/s^2`
- mean final gyro bias error: `0.02596 rad/s`

## 4. python vs c++20 micro-benchmark

script: `studies/benchmark_cpp20_vs_python.py`

measures latency per op across `so3_exp_log`, `se3_exp_log`, `lee_se3_compute`, and `eskf_predict_update` (109x to 1772x speedup on `double`).

## run all studies

```bash
python studies/benchmark_cpp20_vs_python.py
python studies/study_eskf_nees_consistency.py
python studies/study_svd_conditioning.py
python studies/study_slam_robust_kernels.py
```

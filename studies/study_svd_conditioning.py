"""conditioning study: one-sided jacobi svd vs normal equations a^t a."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.linalg import svd_jacobi


def run_svd_study(seed: int = 13) -> dict[str, Any]:
    """compare relative error of sigma_min across increasing condition numbers."""
    rng = np.random.default_rng(seed)
    conds = [1e1, 1e3, 1e5, 1e7, 1e8]
    u0, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    v0, _ = np.linalg.qr(rng.standard_normal((6, 6)))

    err_jacobi: list[float] = []
    err_normal: list[float] = []
    err_numpy: list[float] = []

    for kappa in conds:
        s_true = np.geomspace(1.0, 1.0 / kappa, 6)
        a = u0 @ np.diag(s_true) @ v0.T
        s_min = float(s_true[-1])

        _, s_j, _ = svd_jacobi(a)
        s_np = np.linalg.svd(a, compute_uv=False)
        eigs = np.maximum(np.linalg.eigvalsh(a.T @ a), 0.0)
        s_ata = float(np.sqrt(eigs[0]))

        err_jacobi.append(abs(float(s_j[-1]) - s_min) / s_min)
        err_numpy.append(abs(float(s_np[-1]) - s_min) / s_min)
        err_normal.append(abs(s_ata - s_min) / s_min)

    return {
        "conds": conds,
        "err_jacobi": err_jacobi,
        "err_numpy": err_numpy,
        "err_normal": err_normal,
    }


if __name__ == "__main__":
    res = run_svd_study()
    print("| cond(A) | jacobi rel err | numpy rel err | sqrt(eig(A^T A)) rel err |")
    print("| ---: | ---: | ---: | ---: |")
    for k, ej, en, ea in zip(res["conds"], res["err_jacobi"], res["err_numpy"], res["err_normal"]):
        print(f"| {k:.0e} | {ej:.2e} | {en:.2e} | {ea:.2e} |")

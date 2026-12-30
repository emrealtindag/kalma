"""reference linear algebra decompositions (separate from numpy production path)."""

from kalma.linalg.reference import (
    cholesky_ref,
    eckart_young_approx,
    expm_pade,
    lu_partial_pivot,
    pca_svd,
    qr_householder,
    svd_jacobi,
)

__all__ = [
    "cholesky_ref",
    "eckart_young_approx",
    "expm_pade",
    "lu_partial_pivot",
    "pca_svd",
    "qr_householder",
    "svd_jacobi",
]

"""explicit robotics and aerospace frame conventions (enu, ned, flu, frd, rdf)."""

from __future__ import annotations

from typing import Any, overload

import numpy as np

from kalma.core.types import ArrayF64, as_vector
from kalma.lie.se3 import SE3
from kalma.lie.so3 import SO3

# rotation R_dst_src maps coordinates expressed in src frame to dst frame: v_dst = R_dst_src @ v_src
R_NED_ENU = SO3.from_matrix(
    np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
)
R_ENU_NED = R_NED_ENU.inverse()

R_FRD_FLU = SO3.from_matrix(
    np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
)
R_FLU_FRD = R_FRD_FLU.inverse()

R_FLU_RDF = SO3.from_matrix(
    np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
)
R_RDF_FLU = R_FLU_RDF.inverse()

R_FRD_RDF = R_FRD_FLU @ R_FLU_RDF
R_RDF_FRD = R_FRD_RDF.inverse()


@overload
def _apply_basis_change(x: SE3, rot: SO3) -> SE3: ...


@overload
def _apply_basis_change(x: Any, rot: SO3) -> ArrayF64: ...


def _apply_basis_change(x: SE3 | Any, rot: SO3) -> SE3 | ArrayF64:
    if isinstance(x, SE3):
        return SE3(rot @ x.rotation @ rot.inverse(), rot.act(x.translation))
    return rot.act(as_vector(x, dim=3, name="v"))


def enu_to_ned(x: SE3 | Any) -> SE3 | ArrayF64:
    """convert a 3-vector or se(3) pose basis from enu to ned."""
    return _apply_basis_change(x, R_NED_ENU)


def ned_to_enu(x: SE3 | Any) -> SE3 | ArrayF64:
    """convert a 3-vector or se(3) pose basis from ned to enu."""
    return _apply_basis_change(x, R_ENU_NED)


def flu_to_frd(x: SE3 | Any) -> SE3 | ArrayF64:
    """convert a 3-vector or se(3) pose basis from flu to frd."""
    return _apply_basis_change(x, R_FRD_FLU)


def frd_to_flu(x: SE3 | Any) -> SE3 | ArrayF64:
    """convert a 3-vector or se(3) pose basis from frd to flu."""
    return _apply_basis_change(x, R_FLU_FRD)


def rdf_to_flu(x: SE3 | Any) -> SE3 | ArrayF64:
    """convert a 3-vector or se(3) pose basis from camera rdf to body flu."""
    return _apply_basis_change(x, R_FLU_RDF)


def flu_to_rdf(x: SE3 | Any) -> SE3 | ArrayF64:
    """convert a 3-vector or se(3) pose basis from body flu to camera rdf."""
    return _apply_basis_change(x, R_RDF_FLU)


def rdf_to_frd(x: SE3 | Any) -> SE3 | ArrayF64:
    """convert a 3-vector or se(3) pose basis from camera rdf to body frd."""
    return _apply_basis_change(x, R_FRD_RDF)


def frd_to_rdf(x: SE3 | Any) -> SE3 | ArrayF64:
    """convert a 3-vector or se(3) pose basis from body frd to camera rdf."""
    return _apply_basis_change(x, R_RDF_FRD)

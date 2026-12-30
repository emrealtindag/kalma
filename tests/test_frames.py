"""unit tests for kalma.frames."""

import numpy as np
import pytest

from kalma.core import FrameError, is_rotation_matrix
from kalma.frames import (
    R_ENU_NED,
    R_FLU_FRD,
    R_FLU_RDF,
    R_FRD_RDF,
    FrameTree,
    enu_to_ned,
    flu_to_frd,
    flu_to_rdf,
    frd_to_flu,
    frd_to_rdf,
    ned_to_enu,
    rdf_to_flu,
    rdf_to_frd,
)
from kalma.lie import SE3, SO3


def test_constant_frame_rotations_are_proper() -> None:
    for rot in (R_ENU_NED, R_FLU_FRD, R_FLU_RDF, R_FRD_RDF):
        assert is_rotation_matrix(rot.as_matrix(), atol=1e-15)


def test_axis_mappings() -> None:
    # enu -> ned: north (0,1,0) -> (1,0,0), east (1,0,0) -> (0,1,0), up (0,0,1) -> (0,0,-1)
    assert np.allclose(enu_to_ned([0.0, 1.0, 0.0]), [1.0, 0.0, 0.0])
    assert np.allclose(enu_to_ned([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    assert np.allclose(enu_to_ned([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0])

    # flu -> frd: left (0,1,0) -> (0,-1,0), up (0,0,1) -> (0,0,-1)
    assert np.allclose(flu_to_frd([1.0, 1.0, 1.0]), [1.0, -1.0, -1.0])

    # rdf -> flu: camera forward (0,0,1) -> body forward (1,0,0), right -> -left, down -> -up
    assert np.allclose(rdf_to_flu([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
    assert np.allclose(rdf_to_flu([1.0, 0.0, 0.0]), [0.0, -1.0, 0.0])
    assert np.allclose(rdf_to_flu([0.0, 1.0, 0.0]), [0.0, 0.0, -1.0])

    # rdf -> frd: camera forward -> x, right -> y, down -> z
    assert np.allclose(rdf_to_frd([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
    assert np.allclose(rdf_to_frd([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    assert np.allclose(rdf_to_frd([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])


def test_vector_and_pose_roundtrips() -> None:
    v = np.array([1.2, -3.4, 5.6])
    pose = SE3.from_rt(SO3.from_euler_zyx(0.2, -0.3, 0.8), [1.0, 2.0, -0.5])
    pairs = [
        (enu_to_ned, ned_to_enu),
        (flu_to_frd, frd_to_flu),
        (rdf_to_flu, flu_to_rdf),
        (rdf_to_frd, frd_to_rdf),
    ]
    for fwd, inv in pairs:
        assert np.allclose(inv(fwd(v)), v, atol=1e-14)
        assert np.allclose(inv(fwd(pose)).as_matrix(), pose.as_matrix(), atol=1e-14)


def test_frame_tree_chains_and_errors() -> None:
    tree = FrameTree()
    t_w_b = SE3.from_rt(SO3.from_euler_zyx(0.0, 0.0, 0.5 * np.pi), [1.0, 2.0, 3.0])
    t_b_c = SE3.from_rt(SO3.from_euler_zyx(-0.5 * np.pi, 0.0, -0.5 * np.pi), [0.2, 0.0, -0.1])
    t_c_l = SE3.from_rt(SO3.identity(), [0.0, 0.0, 0.5])

    tree.set_transform("world", "body", t_w_b)
    tree.set_transform("body", "cam", t_b_c)
    tree.set_transform("cam", "lens", t_c_l)

    t_w_l = tree.transform("world", "lens")
    assert np.allclose(t_w_l.as_matrix(), (t_w_b @ t_b_c @ t_c_l).as_matrix(), atol=1e-13)
    t_l_w = tree.transform("lens", "world")
    assert np.allclose((t_w_l @ t_l_w).as_matrix(), np.eye(4), atol=1e-13)

    pt_l = np.array([0.5, -0.2, 1.0])
    pt_w = tree.transform_point(pt_l, "world", "lens")
    assert np.allclose(pt_w, t_w_l @ pt_l, atol=1e-13)

    tree.set_transform("island_a", "island_b", SE3.identity())
    with pytest.raises(FrameError):
        tree.transform("world", "island_a")
    with pytest.raises(FrameError):
        tree.transform("world", "missing")
    with pytest.raises(FrameError):
        tree.set_transform("world", "world", SE3.identity())

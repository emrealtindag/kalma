"""python ctypes bridge to the header-only c++20 kalma multi-vehicle fcu library."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

from kalma.control.geometric import LeeGeometricSE3
from kalma.core.exceptions import KalmaError
from kalma.core.types import ArrayF64
from kalma.embedded.esc import dshot_encode
from kalma.embedded.mixer import QuadXMixer
from kalma.estimation.eskf import ESKF, ESKFState
from kalma.estimation.imu import IMUNoiseModel
from kalma.flight.fixed_wing import FixedWing6DoF, FixedWingParams, FixedWingState
from kalma.lie.quaternion import UnitQuaternion
from kalma.lie.so3 import SO3


def _repo_cpp_paths() -> tuple[Path, Path]:
    here = Path(__file__).resolve()
    for parent in here.parents:
        inc = parent / "cpp" / "include"
        src = parent / "cpp" / "src" / "kalma_fcu_cabi.cpp"
        if inc.is_dir() and src.is_file():
            return inc, src
    raise KalmaError("could not locate cpp/include and cpp/src/kalma_fcu_cabi.cpp")


def compile_cpp_fcu_library(*, force_rebuild: bool = False) -> Path:
    """compile cpp/src/kalma_fcu_cabi.cpp with g++ -std=c++20 -O3 into a cached shared library."""
    gpp = shutil.which("g++")
    if gpp is None:
        raise KalmaError("g++ compiler not found on path; cannot build c++20 fcu shared library")

    inc_dir, src_file = _repo_cpp_paths()
    digest = hashlib.sha256()
    digest.update(src_file.read_bytes())
    for hpp in sorted((inc_dir / "kalma").glob("*.hpp")):
        digest.update(hpp.read_bytes())
    tag = digest.hexdigest()[:12]

    if sys.platform == "win32":
        ext = ".dll"
        extra_flags: list[str] = ["-static-libgcc", "-static-libstdc++"]
    elif sys.platform == "darwin":
        ext = ".dylib"
        extra_flags = ["-fPIC"]
    else:
        ext = ".so"
        extra_flags = ["-fPIC"]

    cache_dir = Path(tempfile.gettempdir()) / "kalma_cpp_fcu_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_lib = cache_dir / f"kalma_fcu_{tag}{ext}"
    if out_lib.is_file() and not force_rebuild:
        return out_lib

    tmp_out = cache_dir / f"kalma_fcu_{tag}_{os.getpid()}{ext}"
    cmd = [
        gpp,
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        *extra_flags,
        f"-I{inc_dir}",
        str(src_file),
        "-o",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise KalmaError(f"c++20 fcu compilation failed:\n{res.stderr}")
    tmp_out.replace(out_lib)
    return out_lib


def _bind_library(lib_path: Path) -> ctypes.CDLL:
    if sys.platform == "win32":
        gpp = shutil.which("g++")
        if gpp is not None and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(Path(gpp).resolve().parent))
    lib = ctypes.CDLL(str(lib_path))
    dbl_p = ctypes.POINTER(ctypes.c_double)
    u16_p = ctypes.POINTER(ctypes.c_uint16)

    lib.kalma_quad_fcu_create.argtypes = [
        ctypes.c_int, dbl_p, dbl_p, ctypes.c_double, dbl_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.kalma_quad_fcu_create.restype = ctypes.c_void_p

    lib.kalma_quad_fcu_destroy.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.kalma_quad_fcu_destroy.restype = None

    lib.kalma_quad_fcu_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int, dbl_p, dbl_p, ctypes.c_double,
        ctypes.c_int, dbl_p, ctypes.c_double, dbl_p, dbl_p, dbl_p, ctypes.c_double,
        dbl_p, u16_p, dbl_p,
    ]
    lib.kalma_quad_fcu_step.restype = None

    lib.kalma_fw_session_create.argtypes = [dbl_p, dbl_p, ctypes.c_double]
    lib.kalma_fw_session_create.restype = ctypes.c_void_p

    lib.kalma_fw_session_destroy.argtypes = [ctypes.c_void_p]
    lib.kalma_fw_session_destroy.restype = None

    lib.kalma_fw_session_step.argtypes = [
        ctypes.c_void_p, dbl_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        dbl_p, dbl_p, ctypes.c_int, dbl_p, ctypes.c_double, dbl_p, dbl_p, dbl_p,
    ]
    lib.kalma_fw_session_step.restype = None

    lib.kalma_rover_create.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.kalma_rover_create.restype = ctypes.c_void_p

    lib.kalma_rover_destroy.argtypes = [ctypes.c_void_p]
    lib.kalma_rover_destroy.restype = None

    lib.kalma_rover_stanley_steer.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, dbl_p, dbl_p,
    ]
    lib.kalma_rover_stanley_steer.restype = ctypes.c_double

    lib.kalma_rover_step_plant.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, dbl_p,
    ]
    lib.kalma_rover_step_plant.restype = None

    lib.kalma_dshot_encode.argtypes = [ctypes.c_uint16, ctypes.c_int]
    lib.kalma_dshot_encode.restype = ctypes.c_uint16
    return lib


_CACHED_LIB: ctypes.CDLL | None = None


def load_cpp_fcu(*, allow_fallback: bool = True) -> ctypes.CDLL | None:
    """compile (if needed) and load the c++20 fcu shared library, or return None on fallback."""
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    try:
        path = compile_cpp_fcu_library()
        _CACHED_LIB = _bind_library(path)
        return _CACHED_LIB
    except KalmaError:
        if allow_fallback:
            return None
        raise


def _as_dbl_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class CppQuadFCU:
    """hardware-in-the-loop quadrotor fcu running c++20 eskf + lee se(3) + mixer + dshot16."""

    def __init__(
        self,
        init_p: Any,
        *,
        init_q_wxyz: Any = (1.0, 0.0, 0.0, 0.0),
        mass: float = 1.2,
        inertia_diag: Any = (0.01, 0.01, 0.02),
        arm_length: float = 0.25,
        k_yaw: float = 0.02,
        max_thrust: float = 30.0,
        use_float_stm32: bool = False,
        require_cpp: bool = False,
    ) -> None:
        self.use_float_stm32 = bool(use_float_stm32)
        self._lib = load_cpp_fcu(allow_fallback=not require_cpp)
        self._handle: ctypes.c_void_p | None = None
        p0 = np.asarray(init_p, dtype=np.float64).reshape(3).copy()
        q0 = np.asarray(init_q_wxyz, dtype=np.float64).reshape(4).copy()
        q0 /= max(float(np.linalg.norm(q0)), 1e-12)
        j_diag = np.asarray(inertia_diag, dtype=np.float64).reshape(3).copy()

        if self._lib is not None:
            self.backend = "cpp20_float_stm32" if self.use_float_stm32 else "cpp20_double"
            h = self._lib.kalma_quad_fcu_create(
                int(self.use_float_stm32),
                _as_dbl_ptr(p0),
                _as_dbl_ptr(q0),
                float(mass),
                _as_dbl_ptr(j_diag),
                float(arm_length),
                float(k_yaw),
                float(max_thrust),
            )
            self._handle = ctypes.c_void_p(h)
        else:
            self.backend = "python_fallback"
            self._py_eskf = ESKF(
                ESKFState(
                    p=p0,
                    v=np.zeros(3),
                    q=UnitQuaternion(q0),
                    ba=np.zeros(3),
                    bg=np.zeros(3),
                    cov=0.04 * np.eye(15),
                ),
                IMUNoiseModel.default_mems(),
            )
            self._py_ctrl = LeeGeometricSE3(
                mass=mass,
                inertia=np.diag(j_diag),
                kp=[8.5, 8.5, 11.0],
                kv=[5.0, 5.0, 6.2],
                k_r=[3.0, 3.0, 1.2],
                k_w=[0.38, 0.38, 0.22],
                max_thrust=max_thrust,
            )
            self._py_mixer = QuadXMixer(arm_length=arm_length, k_yaw=k_yaw, f_min=0.0, f_max=0.25 * max_thrust)

        self._out_motors = np.zeros(4, dtype=np.float64)
        self._out_dshot = np.zeros(4, dtype=np.uint16)
        self._out_est = np.zeros(17, dtype=np.float64)

    def close(self) -> None:
        if self._lib is not None and self._handle is not None and self._handle.value:
            self._lib.kalma_quad_fcu_destroy(self._handle, int(self.use_float_stm32))
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def step(
        self,
        accel_meas: Any,
        gyro_meas: Any,
        dt: float,
        *,
        pos_meas: Any | None = None,
        pos_std: float = 0.04,
        ref_p: Any,
        ref_v: Any = (0.0, 0.0, 0.0),
        ref_a: Any = (0.0, 0.0, 0.0),
        ref_yaw: float = 0.0,
    ) -> tuple[ArrayF64, np.ndarray, dict[str, Any]]:
        acc = np.ascontiguousarray(accel_meas, dtype=np.float64).reshape(3)
        gyr = np.ascontiguousarray(gyro_meas, dtype=np.float64).reshape(3)
        rp = np.ascontiguousarray(ref_p, dtype=np.float64).reshape(3)
        rv = np.ascontiguousarray(ref_v, dtype=np.float64).reshape(3)
        ra = np.ascontiguousarray(ref_a, dtype=np.float64).reshape(3)
        has_pos = pos_meas is not None
        pm = np.zeros(3, dtype=np.float64) if pos_meas is None else np.ascontiguousarray(pos_meas, dtype=np.float64).reshape(3)

        if self._lib is not None and self._handle is not None:
            self._lib.kalma_quad_fcu_step(
                self._handle,
                int(self.use_float_stm32),
                _as_dbl_ptr(acc),
                _as_dbl_ptr(gyr),
                float(dt),
                int(has_pos),
                _as_dbl_ptr(pm),
                float(pos_std),
                _as_dbl_ptr(rp),
                _as_dbl_ptr(rv),
                _as_dbl_ptr(ra),
                float(ref_yaw),
                _as_dbl_ptr(self._out_motors),
                self._out_dshot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                _as_dbl_ptr(self._out_est),
            )
            e = self._out_est
            est = {
                "p": e[0:3].copy(),
                "v": e[3:6].copy(),
                "q_wxyz": e[6:10].copy(),
                "ba": e[10:13].copy(),
                "bg": e[13:16].copy(),
                "cov_trace": float(e[16]),
            }
            return self._out_motors.copy(), self._out_dshot.copy(), est

        self._py_eskf.predict(acc, gyr, dt)
        if has_pos:
            self._py_eskf.update_position(pm, (pos_std * pos_std) * np.eye(3))
        st = self._py_eskf.state
        thrust, moment = self._py_ctrl.compute(st.p, st.v, st.q.to_so3(), gyr - st.bg, rp, v_d=rv, a_d=ra, yaw_d=ref_yaw)
        motors = self._py_mixer.allocate(thrust, moment)
        span = max(self._py_mixer.f_max - self._py_mixer.f_min, 1e-6)
        dshot = np.array(
            [dshot_encode(int(48 + np.clip((m - self._py_mixer.f_min) / span, 0.0, 1.0) * (2047 - 48))) for m in motors],
            dtype=np.uint16,
        )
        return motors, dshot, {
            "p": st.p.copy(),
            "v": st.v.copy(),
            "q_wxyz": st.q.wxyz,
            "ba": st.ba.copy(),
            "bg": st.bg.copy(),
            "cov_trace": float(np.trace(st.cov)),
        }


class CppFixedWingSession:
    """closed-loop 6-dof fixed-wing aircraft + 15-state eskf + tecs/orbit autopilot in c++20."""

    def __init__(self, init_p: Any, init_v: Any, init_yaw: float, *, require_cpp: bool = False) -> None:
        self._lib = load_cpp_fcu(allow_fallback=not require_cpp)
        self._handle: ctypes.c_void_p | None = None
        p0 = np.ascontiguousarray(init_p, dtype=np.float64).reshape(3)
        v0 = np.ascontiguousarray(init_v, dtype=np.float64).reshape(3)
        if self._lib is not None:
            self.backend = "cpp20_double"
            self._handle = ctypes.c_void_p(self._lib.kalma_fw_session_create(_as_dbl_ptr(p0), _as_dbl_ptr(v0), float(init_yaw)))
        else:
            self.backend = "python_fallback"
            self._py_plant = FixedWing6DoF(FixedWingParams())
            self._py_state = FixedWingState(p0, v0, SO3.from_euler_zyx(0.0, 0.0, init_yaw), np.zeros(3))
            self._py_eskf = ESKF(
                ESKFState(p0, v0, UnitQuaternion.from_euler_zyx(0.0, 0.0, init_yaw), np.zeros(3), np.zeros(3), 0.08 * np.eye(15)),
                IMUNoiseModel.default_mems(),
            )
            self._e_int = 0.0
            self._b_int = 0.0

        self._out_true = np.zeros(18, dtype=np.float64)
        self._out_est = np.zeros(3, dtype=np.float64)
        self._out_ctrl = np.zeros(4, dtype=np.float64)

    def close(self) -> None:
        if self._lib is not None and self._handle is not None and self._handle.value:
            self._lib.kalma_fw_session_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def step_loiter(
        self,
        orbit_center: Any,
        orbit_radius: float,
        target_alt: float,
        target_va: float,
        dt: float,
        *,
        orbit_dir: float = 1.0,
        wind_world: Any = (0.0, 0.0, 0.0),
        imu_noise_ag: Any = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        gps_noise: Any | None = None,
    ) -> tuple[FixedWingState, ArrayF64, ArrayF64]:
        c_xy = np.ascontiguousarray(orbit_center, dtype=np.float64).reshape(2)
        wind = np.ascontiguousarray(wind_world, dtype=np.float64).reshape(3)
        imu_n = np.ascontiguousarray(imu_noise_ag, dtype=np.float64).reshape(6)
        has_gps = gps_noise is not None
        gn = np.zeros(3, dtype=np.float64) if gps_noise is None else np.ascontiguousarray(gps_noise, dtype=np.float64).reshape(3)

        if self._lib is not None and self._handle is not None:
            self._lib.kalma_fw_session_step(
                self._handle,
                _as_dbl_ptr(c_xy),
                float(orbit_radius),
                float(target_alt),
                float(target_va),
                float(orbit_dir),
                _as_dbl_ptr(wind),
                _as_dbl_ptr(imu_n),
                int(has_gps),
                _as_dbl_ptr(gn),
                float(dt),
                _as_dbl_ptr(self._out_true),
                _as_dbl_ptr(self._out_est),
                _as_dbl_ptr(self._out_ctrl),
            )
            t = self._out_true
            rot = SO3.from_matrix(t[6:15].reshape(3, 3), check=False)
            fw_state = FixedWingState(t[0:3].copy(), t[3:6].copy(), rot, t[15:18].copy())
            return fw_state, self._out_est.copy(), self._out_ctrl.copy()

        # pure-python fallback mirrors c++20 tecs + vector-field orbit guidance
        st = self._py_eskf.state
        r_est = st.q.to_so3()
        roll, pitch, yaw = r_est.to_euler_zyx()
        va = max(float(np.linalg.norm(st.v)), 3.0)
        g = 9.80665
        e_err = (g * target_alt + 0.5 * target_va**2) - (g * st.p[2] + 0.5 * va**2)
        b_err = (g * target_alt - 0.5 * target_va**2) - (g * st.p[2] - 0.5 * va**2)
        self._e_int = float(np.clip(self._e_int + e_err * dt, -40.0, 40.0))
        self._b_int = float(np.clip(self._b_int + b_err * dt, -40.0, 40.0))
        thr = float(np.clip(0.38 + 0.018 * e_err + 0.004 * self._e_int, 0.0, 1.0))
        pitch_des = -float(np.clip(0.014 * b_err + 0.003 * self._b_int, -0.32, 0.32))

        dx, dy = st.p[0] - c_xy[0], st.p[1] - c_xy[1]
        d_rad = max(float(np.hypot(dx, dy)), 0.5)
        psi_d = float(np.arctan2(dy, dx) + orbit_dir * (0.5 * np.pi + np.arctan(2.2 * (d_rad - orbit_radius) / orbit_radius)))
        course = float(np.arctan2(st.v[1], st.v[0])) if np.hypot(st.v[0], st.v[1]) > 1.0 else yaw
        hdg_err = float((psi_d - course + np.pi) % (2.0 * np.pi) - np.pi)
        ff_bank = -orbit_dir * float(np.arctan2(va * va, g * max(orbit_radius, 5.0)))
        roll_des = float(np.clip(ff_bank - 1.35 * hdg_err, -0.62, 0.62))
        ail = float(np.clip(1.45 * (roll_des - roll) - 0.22 * self._py_state.omega[0], -0.45, 0.45))
        elev = float(np.clip(-0.08 + 1.55 * (pitch_des - pitch) + 0.28 * self._py_state.omega[1], -0.45, 0.45))
        rud = float(np.clip(-0.25 * (self._py_state.omega[2] + (g / va) * np.tan(roll)), -0.35, 0.35))

        f_w, _ = self._py_plant._forces_moments(self._py_state.v, self._py_state.rot, self._py_state.omega, thr, ail, elev, rud, wind)
        a_w = f_w / self._py_plant.params.mass
        spec = self._py_state.rot.inverse().act(a_w - np.array([0.0, 0.0, -g]))
        self._py_state = self._py_plant.step(self._py_state, thr, ail, elev, rud, dt, wind=wind)
        self._py_eskf.predict(spec + imu_n[:3], self._py_state.omega + imu_n[3:], dt)
        if has_gps:
            self._py_eskf.update_position(self._py_state.p + gn, 0.09 * np.eye(3))
        return self._py_state, self._py_eskf.state.p.copy(), np.array([thr, ail, elev, rud])

# kalma

spatial geometry, state estimation, slam, planning, control, and flight dynamics in python and header-only c++20.

current status: `v1.4.0` | [documentation](./docs/index.md) | [roadmap](./ROADMAP.md) | [studies](./docs/studies.md)

![operation aegis multi-domain mission](./assets/operation_aegis_mission.gif)

![gazebo harmonic sitl](./assets/gazebo_harmonic_sitl.gif)

![3d fpv hud simulator](./assets/fpv_hud_sim.gif)

<table>
  <tr>
    <td><img src="./assets/autonomous_flight.gif" alt="sensor-in-the-loop autonomous flight" /></td>
    <td><img src="./assets/lee_178_recovery.gif" alt="lee se3 178 deg recovery" /></td>
  </tr>
</table>

## conventions

- quaternions use hamilton convention `[w, x, y, z]`.
- coordinate frame conversions (`enu`, `ned`, `flu`, `frd`, `rdf`) are explicit; no implicit axis flipping.
- production linear algebra relies on `numpy.linalg` (`svd`, `qr`, `cholesky`); from-scratch reference implementations live in `kalma.linalg`.
- c++20 headers in `cpp/include/kalma` are strictly no-malloc, template-parameterized over `float` (stm32) and `double`, with per-type parity tolerances.
- core runtime depends only on `numpy`; plotting (`matplotlib`) is optional.

## install

```bash
pip install -e .
pip install -e ".[dev]"
pip install -e ".[viz]"
```

## quickstart

```python
import numpy as np
from kalma.control import LeeGeometricSE3
from kalma.flight import Quadrotor6DoF, QuadrotorParams, QuadrotorState, simulate_quadrotor
from kalma.lie import SO3
from kalma.planning import MinimumSnap

params = QuadrotorParams()
traj = MinimumSnap(np.array([[0, 0, 1], [2, 1, 2], [4, 0, 1.5]]), [2.5, 2.5])
log = simulate_quadrotor(
    Quadrotor6DoF(params),
    LeeGeometricSE3(mass=params.mass, inertia=params.inertia, max_thrust=params.max_thrust),
    lambda t: {"p_d": traj.position(t), "v_d": traj.velocity(t), "a_d": traj.acceleration(t)},
    QuadrotorState([0, 0, 1], [0, 0, 0], SO3.identity(), [0, 0, 0]),
    duration=traj.total_time + 1.0,
)
```

## benchmark: python vs no-malloc c++20 (`-o3`)

| operation | python (us) | c++20 double (us) | c++20 float (us) | speedup (double) |
| :--- | ---: | ---: | ---: | ---: |
| `so3_exp_log` | 27.82 | 0.081 | 0.073 | 344x |
| `se3_exp_log` | 60.58 | 0.093 | 0.107 | 648x |
| `lee_se3_compute` | 91.94 | 0.052 | 0.065 | 1772x |
| `eskf_predict_update` | 301.36 | 2.769 | 2.312 | 109x |

see [embedded and c++20 docs](./docs/embedded_and_cpp20.md) and [studies/benchmark_cpp20_vs_python.py](./studies/benchmark_cpp20_vs_python.py).

## visual overview

![eskf consistency](./assets/eskf_consistency.png)

![planning comparison](./assets/planning_comparison.png)

## modules

- `kalma.core`: validation, angle wrapping, skew/vee, rotation/spd checks and projections, finite-difference jacobian.
- `kalma.lie`: `SO2`, `SE2`, `SO3`, `SE3`, `UnitQuaternion` with `hat`/`vee`, `exp`/`log`, adjoint, left/right jacobians and inverses, `boxplus`/`boxminus`, `slerp`, covariance transport.
- `kalma.frames`: explicit `enu`, `ned`, `flu`, `frd`, `rdf` conversions and `FrameTree`.
- `kalma.optim`: `gauss_newton`, `levenberg_marquardt`, `levenberg_marquardt_manifold` with `L2Loss`, `HuberLoss`, `CauchyLoss` (per-element irls).
- `kalma.estimation`: `IMUNoiseModel`, `KF`, `EKF`, `UKF`, 15-state `ESKF` (joseph-form update + reset jacobian), `RightIEKF`.
- `kalma.slam`: forster manifold `IMUPreintegrator`, `PoseGraph2D`, `PoseGraph3D`, `BundleAdjustment`, `InertialFactorGraph`.
- `kalma.control`: `PID` (anti-windup), `TransferFunction` (poles/zeros/bode), `lqr`/`dlqr`/`solve_care`/`solve_dare`, `LQGController`, `LinearMPC`, `cbf_filter`, `LeeGeometricSE3`.
- `kalma.planning`: `dijkstra`, `astar`, `jps`, `rrt`/`rrt_star`/`informed_rrt_star`, `MinimumSnap`, `BSplineTrajectory`, `PurePursuit`, `StanleyController`.
- `kalma.decision`: `StateMachine` and composable behavior trees.
- `kalma.flight`: `Quadrotor6DoF`, `FixedWing6DoF` (rk4 on `SO(3)`), `simulate_quadrotor`, `simulate_autonomous_quadrotor`.
- `kalma.viz`: optional matplotlib 3d helpers (`plot_frame`, `plot_trajectory`, `plot_covariance_ellipsoid`, `plot_flight_log`).
- `kalma.spatial`: `KDTree`, `Octree`, `AABB`, `VoxelGrid`, `OccupancyGrid2D`, `RingBuffer`, `WeightedGraph`.
- `kalma.vision`: `convolve2d`, `gaussian_blur`, `sobel_gradients`, `harris_corners`, `canny_edges`, `fast_corners`, `brief_descriptors`, `match_hamming`, `lucas_kanade`, `horn_schunck`, `ransac`.
- `kalma.vision3d`: `PinholeCamera`, `estimate_homography_dlt`, `calibrate_camera_zhang`, `eight_point_fundamental`/`essential`, `triangulate_dlt`, `recover_pose`, `solve_pnp_se3`, `estimate_normals`, `icp_point_to_point`, `icp_point_to_plane`.
- `kalma.robotics`: `DHLink`, `SerialManipulator` (fk, geometric jacobian, damped ls ik), `rnea`, `mass_matrix`, `coriolis_torques`, `gravity_torques`, `forward_dynamics`.
- `kalma.linalg`: reference decompositions (one-sided jacobi `svd_jacobi`, `qr_householder`, `lu_partial_pivot`, `cholesky_ref`, `expm_pade`, `eckart_young_approx`, `pca_svd`).
- `kalma.calculus`: `central_diff`, `jacobian`, `hessian`, `simpson`, `gauss_legendre`, `rk4_step`/`rk4_solve`, adaptive `rk45_solve`.
- `kalma.prob`: `MultivariateGaussian`, `unscented_transform`.
- `kalma.embedded`: `QuadXMixer`, `HexXMixer`, pwm/dshot protocol, mavlink v2 framing + x.25 crc-16, px4 ulog binary writer/parser, vibration fft.
- `kalma.sim`: gazebo harmonic (sdformat 1.9) single-vehicle and 4-vehicle multi-domain theater exporters, c++20 `ctypes` hardware-in-the-loop fcu bridge (`CppQuadFCU`, `CppFixedWingSession`), live `gz sim` sitl bridge (`run_gazebo_sitl`, `launch_gazebo_world`), px4 `.ulg` / qgroundcontrol mavlink v2 `.tlog` / `.ply` / `.obj` exporters, pure-python 3d chase + onboard pinhole fpv hud renderer, offline interactive html5 3d flight replay.
- `cpp/include/kalma`: header-only no-malloc c++20 core (`mat.hpp`, `quaternion.hpp`, `so3.hpp`, `se3.hpp`, `rk4.hpp`, `pid.hpp`, `mixer.hpp`, `lee_se3.hpp`, `eskf.hpp`, `fixed_wing.hpp`, `rover.hpp`) plus c-abi shared fcu (`cpp/src/kalma_fcu_cabi.cpp`).

## flagship multi-domain stress suite (operation aegis)

`examples/operation_aegis_multidomain.py` coordinates 4 autonomous systems simultaneously in c++20 (`-O3` shared fcu, `double` + stm32 `float` shadow) and python: a 6-dof fixed-wing recon aircraft (tecs/orbit autopilot, dryden gusts, cauchy bundle adjustment, mavlink v2 crc datalink), an ackermann ground rover (2d lidar occupancy grid, jps/a*, b-spline, ukf uwb fusion, stanley + mpc + cbf), an agile strike quadrotor (178 deg inverted drop recovery, octree informed-rrt*, minimum-snap, gps-denied pnp + right-iekf + 15-dof inertial factor graph, 86 hz vibration fft motor fault adaptation, lqg/mpc landing onto the moving rover), and a 6-dof mobile manipulator (point-to-plane icp + rnea computed-torque dynamics).

```bash
python examples/operation_aegis_multidomain.py --out-dir ./aegis_export --save-gif ./aegis_export/aegis.gif
python examples/operation_aegis_multidomain.py --out-dir ./aegis_export --open-gazebo
```

## test and regenerate assets

```bash
pytest -v
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Icpp/include cpp/tests/test_kalma_cpp.cpp -o test_kalma_cpp
python scripts/generate_assets.py
```

## license

mit license. see [LICENSE](./LICENSE).

# roadmap

## v0.0 - scaffold and core (done)

- package layout (`src/kalma`), `pyproject.toml`, mit license, pytest harness.
- `core`: exception hierarchy, finite float64 array/vector/matrix validation, angle wrapping, skew/vee operators, symmetry/orthogonality/rotation/spd checks, projection to `so(n)` and spd, central finite-difference jacobian.

## v0.1 - lie groups, frames, and manifold optimization (done)

- `lie`: `SO2`, `SE2`, `SO3`, `SE3`, `UnitQuaternion` (`[w, x, y, z]`), small-angle and pi-neighborhood guards, adjoint, left/right jacobians and inverses, `boxplus`/`boxminus`, `slerp`, covariance transport.
- `frames`: `enu`, `ned`, `flu`, `frd`, `rdf` conversions and lightweight `FrameTree`.
- `optim`: gauss-newton, levenberg-marquardt, manifold nonlinear least squares with per-element irls huber/cauchy kernels.

## v0.2 - estimation and slam core (done)

- `estimation`: `IMUNoiseModel`, `KF`, `EKF`, `UKF`, 15-state `ESKF` (joseph-form covariance update and reset jacobian), `RightIEKF`.
- `slam`: forster manifold imu pre-integration (delta r/v/p, covariance, bias jacobians), 2d/3d pose graph optimization.

## v0.3 - planning, control, decision, flight, and viz (done)

- `control`: `PID` with anti-windup, state-space/lqr/dare/care, linear mpc, cbf filter, lee `SE(3)` geometric controller (verified on 178 deg near-inverted recovery).
- `planning`: dijkstra, a*, jps, rrt/rrt*/informed rrt*, minimum-snap qp, b-spline, pure pursuit, stanley.
- `decision`: fsm and behavior trees.
- `flight`: 6-dof quadrotor and fixed-wing dynamics (rk4 on `SO(3)`), closed-loop simulator.
- `viz`: optional matplotlib 3d helpers.

## v0.4 - spatial structures, vision, and robotics (done)

- `spatial`: `KDTree`, `VoxelGrid`, `OccupancyGrid2D`, `RingBuffer`, `WeightedGraph`.
- `vision` and `vision3d`: filters, sobel, harris, canny, lucas-kanade optical flow, ransac, pinhole + distortion, 8-point essential/fundamental, triangulation, recover pose, pnp, icp (point-to-point and point-to-plane).
- `robotics`: dh parameters, fk/ik, geometric jacobian, rnea inverse dynamics.

## v0.5 - reference math (done)

- `linalg`: one-sided jacobi svd, householder qr, lu partial pivoting, cholesky, scaling-and-squaring `[6/6]` pade `expm`, eckart-young, pca.
- `calculus`: central diff, jacobian, hessian, simpson, gauss-legendre, rk4, adaptive rk45.
- `prob`: multivariate gaussian and unscented transform.

## v0.6 - embedded and c++20 core (done)

- `embedded`: quad-x motor mixer, pwm/dshot protocol, mavlink v2 framing + x.25 crc-16, vibration fft.
- `cpp/`: header-only, no-malloc c++20 core supporting both `float` (stm32) and `double`, compiled with `-Wall -Wextra -Werror` and parity-tested against python.

## v1.0 - initial release (done)

- runnable end-to-end examples in `examples/`.
- github actions ci workflow covering python 3.10-3.12 (ubuntu/windows) and c++20 tests.
- full docs and release verification.

## v1.1 - full stack completion (done)

- packaging: `py.typed` (pep 561), classifiers, keywords, repository url metadata.
- `spatial`: `Octree` and `AABB` with box and sphere range queries.
- `control`: `TransferFunction` (poles/zeros/stability/bode) and `LQGController`.
- `robotics`: lagrangian `mass_matrix`, `coriolis_torques`, `gravity_torques`, and `forward_dynamics`.
- `vision`: `fast_corners`, `brief_descriptors`, `match_hamming`, and dense `horn_schunck` optical flow.
- `vision3d`: `estimate_homography_dlt` and `calibrate_camera_zhang`.
- `slam`: analytical `BundleAdjustment` and 15-dof `InertialFactorGraph`.
- `embedded`: `HexXMixer` and binary px4 ulog writer/parser (`write_ulog`, `parse_ulog`).
- `flight`: sensor-in-the-loop `simulate_autonomous_quadrotor` (imu + eskf + lee se3 + mixer).
- `cpp/`: added `invert3x3`, `quaternion.hpp`, `rk4.hpp`, `mixer.hpp`, and no-malloc 15-state `eskf.hpp` with python parity tests.
- ci: installs `.[dev,viz]` and executes all 4 example scripts.

## v1.2 - visual assets, documentation, and quantitative studies (done)

- `assets/`: 3 animated gifs (`autonomous_flight.gif`, `lee_178_recovery.gif`, `pose_graph_slam.gif`) and 3 plots (`eskf_consistency.png`, `planning_comparison.png`, `cpp20_vs_python_benchmark.png`) generated via `scripts/generate_assets.py`.
- `studies/`: reproducible benchmarks and studies (`benchmark_cpp20_vs_python.py`, `study_eskf_nees_consistency.py`, `study_svd_conditioning.py`, `study_slam_robust_kernels.py`) with regression tests in `tests/test_studies.py`.
- `docs/` and `mkdocs.yml`: technical notes, derivations, equations, and references across every module.

## v1.3 - gazebo harmonic sitl, 3d fpv hud, and autopilot bridges (done)

- `kalma.sim.urdf_sdf`: `quadrotor_to_urdf`, `manipulator_to_urdf` (exact standard-dh factorization), `quadrotor_to_sdf`, and offline `build_gazebo_world_sdf` (`gz sdf -k` validated).
- `kalma.sim.gazebo_bridge`: live closed-loop gazebo harmonic (`gz sim 8.15`) sitl bridge over `gz.transport13` with verified motor yaw signs, body-to-world velocity transforms, imu-driven eskf updates, and dual chase/fpv camera capture (`assets/gazebo_harmonic_sitl.gif`).
- `kalma.sim.telemetry_io`: px4 `.ulg` (ned/frd), qgroundcontrol mavlink v2 `.tlog` (official `crc_extra` roundtrip), `.ply` point cloud, and `.obj` gate/frustum/trajectory exporters.
- `kalma.sim.renderer`: pure-python 3d perspective chase + onboard `PinholeCamera` fpv hud renderer (`fast_corners`, horizon pitch ladder, speed/alt tapes, motor bars; `assets/fpv_hud_sim.gif`) and zero-cdn offline interactive html5 3d flight replay.

## v1.4 - multi-domain c++20 fcu bridge and operation aegis flagship theater (done)

- `cpp/include/kalma/fixed_wing.hpp` and `rover.hpp`: no-malloc c++20 6-dof fixed-wing aerodynamics + tecs/vector-field orbit autopilot, ackermann bicycle dynamics + stanley steering, and dshot16 crc encoder/decoder.
- `cpp/src/kalma_fcu_cabi.cpp` and `kalma.sim.cpp_fcu`: auto-compiled `-O3` c++20 c-abi shared fcu driven from python via `ctypes` in both `double` and 32-bit `float` (stm32) precision.
- `kalma.sim.theater_sdf`: 4-vehicle multi-domain gazebo harmonic (`sdf 1.9`) theater exporter (`recon_fixed_wing`, `strike_quadrotor`, `ground_rover`, `extraction_manipulator`) and cross-platform/wsl2 `launch_gazebo_world`.
- `examples/operation_aegis_multidomain.py`: full 4-domain cooperative mission stress test + 4-viewport tactical command center render (`assets/operation_aegis_mission.gif`).

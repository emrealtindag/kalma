# kalma documentation

spatial geometry, state estimation, slam, planning, control, and flight dynamics in python and header-only c++20.

---

## architecture

```mermaid
flowchart TD
    c["core / lie / frames / optim<br/>so(2), se(2), so(3), se(3), quaternions, irls"] --> e["estimation / slam<br/>kf, ekf, ukf, 15-state eskf, imu pre-integration, ba"]
    e --> p["planning / decision<br/>a*, jps, informed rrt*, min-snap, b-spline, bt"]
    p --> ctrl["control<br/>pid, lqr/lqg, mpc, cbf, lee se(3)"]
    ctrl --> f["flight / embedded / cpp20<br/>6-dof quadrotor & fixed-wing, ulog, no-malloc c++20"]
```

## conventions

| topic | convention |
| :--- | :--- |
| quaternions | hamilton `[w, x, y, z]` |
| twist ordering | translation-first: `se(2) -> [rho_x, rho_y, theta]`, `se(3) -> [rho(3), phi(3)]` |
| coordinate frames | explicit conversions (`enu`, `ned`, `flu`, `frd`, `rdf`) via `kalma.frames` |
| production linalg | `numpy.linalg` (`svd`, `qr`, `cholesky`); reference algorithms live in `kalma.linalg` |
| c++20 parity tolerances | per-type and per-test (`double` single-step vs `float` stm32 and long rollouts) |
| runtime dependencies | `numpy>=1.24` only (`matplotlib>=3.7` optional via `kalma[viz]`) |

## sections

- [lie groups and frames](./lie_and_frames.md)
- [estimation and slam](./estimation_and_slam.md)
- [planning, control, and flight](./planning_control_flight.md)
- [vision, 3d vision, and robotics](./vision_and_robotics.md)
- [simulation, visualization, and ecosystem bridges](./simulation_and_bridges.md)
- [embedded and c++20 core](./embedded_and_cpp20.md)
- [quantitative studies](./studies.md)

## live preview

![gazebo harmonic sitl](../assets/gazebo_harmonic_sitl.gif)

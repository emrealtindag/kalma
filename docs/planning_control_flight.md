# planning, control, and flight

modules: `kalma.planning`, `kalma.control`, `kalma.decision`, `kalma.flight`, `kalma.viz`.

## control

- `PID`: conditional-integration anti-windup (suspends integration only when saturated in the same direction as the error) and optional first-order derivative low-pass filter.
- `TransferFunction`: poles, zeros, stability check, dc gain, and unwrapped bode magnitude/phase.
- `lqr` / `dlqr`: pure-numpy `solve_care` (hamiltonian matrix sign iteration with determinant scaling) and `solve_dare` (riccati fixed-point iteration).
- `LQGController`: combines `dlqr` with an internal discrete `KF`.
- `LinearMPC`: condensed finite-horizon qp with box input constraints solved via fista accelerated projected gradient.
- `cbf_filter`: closed-form minimum-norm projection enforcing $\mathcal{L}_f h + \mathcal{L}_g h\,u + \alpha h \ge 0$.
- `LeeGeometricSE3`: singularity-free geometric tracking controller on `SO(3)/SE(3)`.

### near-inverted recovery note (178 deg vs 180 deg)

at an exact $\theta = 180^\circ$ orientation error, the geometric attitude error $e_R = \frac{1}{2}(R_d^T R - R^T R_d)^\vee$ vanishes (an unstable antipodal equilibrium excluded by the lee 2010 stability domain $\Psi < 2$). in noiseless simulation, the quadrotor is therefore tested at **178 deg**, where it flips smoothly upright and settles to hover:

![lee se3 178 degree recovery](../assets/lee_178_recovery.gif)

## motion planning and trajectory generation

- grid search (8-connected, no diagonal corner cutting): `dijkstra`, `astar`, `jps`.
- sampling-based: `rrt`, `rrt_star`, `informed_rrt_star` (ellipsoidal sampling after first solution).
- continuous trajectories: 7th-order kkt `MinimumSnap` ($C^4$ interior continuity) and clamped uniform `BSplineTrajectory` (de boor + exact derivative splines).
- path tracking: `PurePursuit` and `StanleyController`.

![planning comparison](../assets/planning_comparison.png)

## 6-dof dynamics and sensor-in-the-loop autonomy

- `Quadrotor6DoF` and `FixedWing6DoF` integrate nonlinear rigid-body newton-euler equations using **rk4 with exponential-map updates on `SO(3)`**.
- `FixedWing6DoF` evaluates moments in standard frd aerodynamic convention and transforms them cleanly into flu body frame (`[+L, -M, -N]`).
- `simulate_autonomous_quadrotor` runs a full closed loop where the controller sees only `ESKF` state estimates and measured noisy gyroscope rates (no ground-truth leakage), allocated through `QuadXMixer`.

![sensor-in-the-loop autonomous flight](../assets/autonomous_flight.gif)

references:
- t. lee, m. leok, n. h. mcclamroch, *geometric tracking control of a quadrotor uav on se(3)*, ieee cdc (2010).
- d. mellinger, v. kumar, *minimum snap trajectory generation and control for quadrotors*, ieee icra (2011).
- r. beard, t. mclain, *small unmanned aircraft: theory and practice* (2012).

# estimation and slam

modules: `kalma.estimation`, `kalma.slam`.

## filters

- `KF`, `EKF`: discrete-time filters using **joseph-form covariance updates**:
  $$P_{k|k} = (I - KH) P_{k|k-1} (I - KH)^T + K R K^T$$
  followed by explicit symmetrization to preserve positive definiteness.
- `UKF`: van der merwe scaled sigma points with angular innovation hooks.
- `RightIEKF`: right-invariant ekf on `SE(3)` propagating error covariance in world-frame right-invariant coordinates.

## 15-state error-state kalman filter (eskf)

error state ordering: $[\delta p, \delta v, \delta\theta, \delta b_a, \delta b_g] \in \mathbb{R}^{15}$.

after state injection $q \leftarrow q \otimes \operatorname{Exp}(\delta\theta)$, the attitude tangent covariance is reset via the exact reset jacobian:

$$G = \operatorname{blkdiag}\!\left(I_3, I_3, I_3 - \tfrac{1}{2}[\delta\theta]_\times, I_3, I_3\right), \quad P \leftarrow G P G^T$$

![eskf consistency and bias convergence](../assets/eskf_consistency.png)

## forster manifold imu pre-integration

`IMUPreintegrator` accumulates high-rate body imu samples into keyframe-relative $(\Delta R, \Delta v, \Delta p)$, a $9\times 9$ covariance matrix ordered $[\delta\theta, \delta v, \delta p]$, and all 5 first-order bias jacobians (`dr_dbg`, `dv_dbg`, `dv_dba`, `dp_dbg`, `dp_dba`), verified against central finite differences to `< 1e-5`.

## pose graph, bundle adjustment, and inertial factor graph

- `PoseGraph2D` and `PoseGraph3D`: manifold levenberg-marquardt with exact analytical tangent-space jacobians on `SE(3)` (`J_r^{-1}(e)` and `-J_r^{-1}(e) Ad(T_j^{-1} T_i)`).
- `BundleAdjustment`: joint `SE(3)` camera and $\mathbb{R}^3$ landmark optimization with analytical pinhole reprojection jacobians.
- `InertialFactorGraph`: 15-dof keyframes combining `IMUPreintegrator`, position, and pose factors.

![3d pose graph loop closure](../assets/pose_graph_slam.gif)

references:
- joan solà, *quaternion kinematics for the error-state kalman filter* (2017).
- c. forster et al., *on-manifold preintegration for real-time visual-inertial odometry*, ieee tro (2017).
- a. barrau, s. bonnabel, *the invariant extended kalman filter as a stable observer*, ieee tac (2017).

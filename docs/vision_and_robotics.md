# vision, 3d vision, and robotics

modules: `kalma.spatial`, `kalma.vision`, `kalma.vision3d`, `kalma.robotics`.

## spatial indexing (`kalma.spatial`)

- `KDTree`: median-split balanced tree with exact k-nn and radius queries.
- `Octree` and `AABB`: 3d cubic octree with box and sphere range queries.
- `VoxelGrid`: hash-backed 3d occupancy and centroid downsampling.
- `OccupancyGrid2D`: log-odds 2d map with bresenham ray casting.
- `RingBuffer` and `WeightedGraph`.

## 2d vision (`kalma.vision`)

- vectorized `convolve2d` (true flipped convolution), `gaussian_blur`, `sobel_gradients`.
- corner detectors: `harris_corners` and `fast_corners` (16-pixel bresenham circle).
- binary features: `brief_descriptors` and `match_hamming` (popcount lut + lowe ratio test).
- `canny_edges` with non-maximum suppression and hysteresis tracking.
- optical flow: sparse `lucas_kanade` and dense `horn_schunck`.
- generic `ransac` robust estimator.

## 3d vision (`kalma.vision3d`)

- `PinholeCamera`: opencv rdf optical frame with brown-conrady radial/tangential distortion and iterative undistortion.
- `estimate_homography_dlt` and `calibrate_camera_zhang` (jointly normalized iac solve via cholesky + `project_to_so` extrinsics).
- `eight_point_fundamental`, `essential_from_fundamental`, `eight_point_essential`, `triangulate_dlt`, `recover_pose` (4-hypothesis cheirality check).
- `solve_pnp_se3`: on-manifold lm reprojection minimization.
- `estimate_normals`, `icp_point_to_point` (kabsch svd), and `icp_point_to_plane` (linearized `se(3)` least squares).

## robotics (`kalma.robotics`)

- `DHLink` and `SerialManipulator`: standard dh forward kinematics, base-frame translation-first geometric jacobian, and damped least-squares `SE(3)` inverse kinematics.
- `rnea`: recursive newton-euler inverse dynamics (wrenches shifted explicitly to joint origin $O_{i-1}$).
- `lagrangian`: `mass_matrix` (symmetric positive definite via unit-acceleration rnea columns), `coriolis_torques`, `gravity_torques`, and `forward_dynamics`.

references:
- z. zhang, *a flexible new technique for camera calibration*, ieee tpami (2000).
- r. hartley, a. zisserman, *multiple view geometry in computer vision* (2004).
- r. featherstone, *rigid body dynamics algorithms* (2008).

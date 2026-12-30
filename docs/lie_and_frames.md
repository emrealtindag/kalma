# lie groups and coordinate frames

modules: `kalma.lie`, `kalma.frames`, `kalma.optim`.

## conventions

- tangent vectors for `SE2` and `SE3` are **translation-first**: $\xi = [\rho, \phi]$.
- quaternions follow hamilton convention $q = [w, x, y, z]$ with unit norm.
- composition acts on the left; right perturbation is $\mathcal{X} \boxplus \delta = \mathcal{X} \exp(\delta)$.

## so(3) exponential and logarithm

for $\phi \in \mathbb{R}^3$, $\theta = \|\phi\|$, and $K = [\phi]_\times$:

$$\exp(\phi^\wedge) = I + \frac{\sin\theta}{\theta} K + \frac{1 - \cos\theta}{\theta^2} K^2$$

for $\theta < 10^{-3}$, taylor expansions eliminate catastrophic cancellation in $1 - \cos\theta$ and $\theta - \sin\theta$.

for the logarithm map, $\theta = \operatorname{atan2}(\|\operatorname{vee}(R - R^T)\|, \operatorname{tr}(R) - 1)$ preserves full float64 precision near $\theta = 0$ (unlike $\arccos$). when $\pi - \theta < 10^{-4}$, `SO3.log()` falls back to shepperd quaternion extraction (`UnitQuaternion.from_so3`), avoiding the $\sin\theta \to 0$ singularity at $\theta = \pi$.

## se(3) left/right jacobians

$$\exp(\xi^\wedge) = \begin{bmatrix} \exp(\phi^\wedge) & J_l(\phi)\rho \\ 0 & 1 \end{bmatrix}, \quad \operatorname{Ad}(T) = \begin{bmatrix} R & [t]_\times R \\ 0 & R \end{bmatrix}$$

`SE3.left_jacobian` implements barfoot's closed-form $Q(\rho, \phi)$ coupling block with small-angle taylor expansion for $\theta < 10^{-2}$ (where $1/\theta^5$ would otherwise lose precision in float64).

## explicit frame conventions

| function | mapping | rotation |
| :--- | :--- | :--- |
| `enu_to_ned` / `ned_to_enu` | east-north-up $\leftrightarrow$ north-east-down | self-inverse proper rotation (`det = +1`) |
| `flu_to_frd` / `frd_to_flu` | ros body $\leftrightarrow$ px4 body | $\operatorname{diag}(1, -1, -1)$ |
| `rdf_to_flu` / `flu_to_rdf` | opencv optical $\leftrightarrow$ ros body | proper basis change (`det = +1`) |
| `rdf_to_frd` / `frd_to_rdf` | opencv optical $\leftrightarrow$ px4 body | proper basis change (`det = +1`) |

`FrameTree` performs bfs traversal over named `SE3` edges and raises `FrameError` on unknown or disconnected frames.

## manifold optimization

`kalma.optim` provides `gauss_newton`, `levenberg_marquardt`, and `levenberg_marquardt_manifold` with **per-element irls** robust kernels (`L2Loss`, `HuberLoss`, `CauchyLoss`) so individual outliers do not downweight inlier residuals.

references:
- joan solà, j. deray, d. atchuthan, *a micro lie theory for state estimation in robotics* (2018).
- timothy d. barfoot, *state estimation for robotics* (2017).

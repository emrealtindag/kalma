"""condensed box-constrained linear mpc solved via accelerated projected gradient."""

from __future__ import annotations

from typing import Any

import numpy as np

from kalma.control.lqr import solve_dare
from kalma.core.numerics import symmetrize
from kalma.core.types import ArrayF64, as_matrix, as_vector


class LinearMPC:
    """finite-horizon discrete-time linear mpc with input box constraints."""

    def __init__(
        self,
        a_mat: Any,
        b_mat: Any,
        q_mat: Any,
        r_mat: Any,
        horizon: int,
        *,
        p_mat: Any | None = None,
        u_min: Any | None = None,
        u_max: Any | None = None,
        max_iter: int = 400,
        tol: float = 1e-7,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.a = as_matrix(a_mat, square=True, name="A")
        self.n = self.a.shape[0]
        self.b = as_matrix(b_mat, rows=self.n, name="B")
        self.m = self.b.shape[1]
        self.q = symmetrize(as_matrix(q_mat, rows=self.n, cols=self.n, name="Q"))
        self.r = symmetrize(as_matrix(r_mat, rows=self.m, cols=self.m, name="R"))
        self.horizon = int(horizon)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        if p_mat is None:
            self.p, _ = solve_dare(self.a, self.b, self.q, self.r)
        else:
            self.p = symmetrize(as_matrix(p_mat, rows=self.n, cols=self.n, name="P"))

        self.u_min = (
            np.full(self.m, -np.inf, dtype=np.float64)
            if u_min is None
            else as_vector(u_min, dim=self.m, name="u_min")
        )
        self.u_max = (
            np.full(self.m, np.inf, dtype=np.float64)
            if u_max is None
            else as_vector(u_max, dim=self.m, name="u_max")
        )
        self._u_min_stack = np.tile(self.u_min, self.horizon)
        self._u_max_stack = np.tile(self.u_max, self.horizon)

        self._s_x, self._s_u = self._build_prediction_matrices()
        self._q_bar = self._build_q_bar()
        self._r_bar = np.kron(np.eye(self.horizon, dtype=np.float64), self.r)
        self._hess = symmetrize(self._s_u.T @ self._q_bar @ self._s_u + self._r_bar)
        max_eig = float(np.max(np.linalg.eigvalsh(self._hess)))
        self._step_size = 1.0 / max(max_eig, 1e-12)
        self._has_bounds = bool(np.any(np.isfinite(self.u_min)) or np.any(np.isfinite(self.u_max)))

    def _build_prediction_matrices(self) -> tuple[ArrayF64, ArrayF64]:
        n, m, h = self.n, self.m, self.horizon
        s_x = np.zeros((h * n, n), dtype=np.float64)
        s_u = np.zeros((h * n, h * m), dtype=np.float64)
        a_pow = np.eye(n, dtype=np.float64)
        for i in range(h):
            a_pow = self.a @ a_pow
            s_x[i * n : (i + 1) * n, :] = a_pow
            for j in range(i + 1):
                power = np.linalg.matrix_power(self.a, i - j)
                s_u[i * n : (i + 1) * n, j * m : (j + 1) * m] = power @ self.b
        return s_x, s_u

    def _build_q_bar(self) -> ArrayF64:
        n, h = self.n, self.horizon
        q_bar = np.zeros((h * n, h * n), dtype=np.float64)
        for i in range(h - 1):
            q_bar[i * n : (i + 1) * n, i * n : (i + 1) * n] = self.q
        q_bar[(h - 1) * n :, (h - 1) * n :] = self.p
        return q_bar

    def solve(self, x0: Any, x_ref: Any | None = None) -> tuple[ArrayF64, ArrayF64]:
        """compute optimal first control input u0 and full sequence (horizon, m)."""
        x = as_vector(x0, dim=self.n, name="x0")
        if x_ref is None:
            x_ref_stack = np.zeros(self.horizon * self.n, dtype=np.float64)
        else:
            ref = as_vector(x_ref, dim=self.n, name="x_ref")
            x_ref_stack = np.tile(ref, self.horizon)

        err_free = self._s_x @ x - x_ref_stack
        g = self._s_u.T @ self._q_bar @ err_free

        if not self._has_bounds:
            u_stack = np.linalg.solve(self._hess, -g)
        else:
            # fista accelerated projected gradient on box constraints
            u = np.clip(np.zeros(self.horizon * self.m, dtype=np.float64), self._u_min_stack, self._u_max_stack)
            y = u.copy()
            t = 1.0
            for _ in range(self.max_iter):
                grad = self._hess @ y + g
                u_next = np.clip(y - self._step_size * grad, self._u_min_stack, self._u_max_stack)
                diff = float(np.linalg.norm(u_next - u))
                if diff < self.tol * (1.0 + float(np.linalg.norm(u))):
                    u = u_next
                    break
                t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t * t)))
                y = u_next + ((t - 1.0) / t_next) * (u_next - u)
                u = u_next
                t = t_next
            u_stack = u

        u_seq = u_stack.reshape(self.horizon, self.m)
        return u_seq[0].copy(), u_seq

"""Stage 5 — Bounded potential shaping (PBRS) and deterministic sparse verified event projection."""
from __future__ import annotations

from typing import Dict
import numpy as np


class BoundedPotentialAndEventHead:
    """Projects z4 -> bounded potential Phi(s) in [-phi_max, +phi_max] + sparse verified events.

    Ng-Harada-Russell PBRS invariance:
        F_t = gamma * Phi(s_{t+1}) - Phi(s_t)
    with Phi(s_terminal) == 0 enforced explicitly via `(1 - done)` and frozen parameters
    during R2D2 Q-learning.
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        phi_max: float = 0.50,
        gamma: float = 0.96,
        lambda_s: float = 0.25,
        lambda_p: float = 0.40,
        disagreement_tau: float = 8.0,
        reward_clip: float = 2.0,
        seed: int = 2026,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.phi_max = float(phi_max)
        self.gamma = float(gamma)
        self.lambda_s = float(lambda_s)
        self.lambda_p = float(lambda_p)
        self.disagreement_tau = float(disagreement_tau)
        self.reward_clip = float(reward_clip)
        rng = np.random.default_rng(seed)
        self.w_phi = rng.normal(0.0, 0.05, size=(self.hidden_dim,))
        self.b_phi = 0.0
        self.frozen = False

    def freeze(self) -> None:
        self.frozen = True

    def potential(self, z4: np.ndarray, done: bool = False) -> np.ndarray:
        """Returns bounded potential [B]; exactly 0.0 when done=True."""
        if done:
            return np.zeros((z4.shape[0],), dtype=np.float64)
        raw = np.asarray(z4, dtype=np.float64) @ self.w_phi + self.b_phi
        return self.phi_max * np.tanh(raw)

    def fit_potential_ridge(self, z4_train: np.ndarray, targets_train: np.ndarray, l2: float = 1.0) -> None:
        """Closed-form L2-regularized fit of (w_phi, b_phi) on train split ONLY (Stage A)."""
        if self.frozen:
            raise RuntimeError("Cannot refit potential head after freeze().")
        X = np.asarray(z4_train, dtype=np.float64)
        y = np.clip(np.asarray(targets_train, dtype=np.float64) / max(self.phi_max, 1e-6), -0.95, 0.95)
        y_atanh = np.arctanh(y)
        n, d = X.shape
        Xb = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
        reg = l2 * np.eye(d + 1, dtype=np.float64)
        reg[-1, -1] = 0.0  # do not shrink intercept
        sol = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y_atanh)
        self.w_phi = sol[:-1]
        self.b_phi = float(sol[-1])

    def sparse_event_reward(
        self,
        *,
        risk_delta: float,
        commit_valid: float,
        starved: bool,
        disagreement_scalar: float,
        burst_recovered: bool = False,
        unvetoed_alias_flag: bool = False,
    ) -> float:
        """Deterministic rule-gated sparse event projection (zero learned bonus cheating)."""
        if commit_valid < 0.5 or starved or unvetoed_alias_flag:
            return -1.0
        if risk_delta > 0.01 and disagreement_scalar < self.disagreement_tau:
            return 1.0
        if burst_recovered and not starved:
            return 0.5
        return 0.0

    def combine(
        self,
        *,
        r_dense: float,
        phi_curr: float,
        phi_next: float,
        done: bool,
        r_event: float,
    ) -> Dict[str, float]:
        phi_n = 0.0 if done else float(phi_next)
        f_pot = self.gamma * phi_n - float(phi_curr)
        total_raw = float(r_dense) + self.lambda_s * float(r_event) + self.lambda_p * f_pot
        total_clipped = float(np.clip(total_raw, -self.reward_clip, self.reward_clip))
        return {
            "r_dense": float(r_dense),
            "r_event": float(r_event),
            "f_potential": float(f_pot),
            "phi_curr": float(phi_curr),
            "phi_next": phi_n,
            "r_total_raw": total_raw,
            "r_total": total_clipped,
        }

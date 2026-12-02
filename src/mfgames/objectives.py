"""
Goal Kinematics, Evasive Target Dynamics, and Capacity Saturation Management.

This module defines the `Goal` class, which manages discrete targets ("major
players") in both 2D structured-grid and 3D unstructured-mesh Mean Field Game
simulations. Goals may operate as stationary waypoints, prescribed time-varying
trajectories, or reactive evading targets that flee crowd density fields.

Key Capabilities
----------------
- Dimensional Generality (`ndim` in {2, 3}): Trajectory tensors have shape
  `(Nt + 1, num_goals, ndim)` so 2D and 3D simulations share identical logic.
- Goal Modes:
    * `stationary`: Fixed coordinates across `[0, T]`.
    * `prescribed`: User-supplied trajectory array or callable `pos_fn(t)` returning
      a coordinate vector of length `ndim`.
    * `evader`: Reactively moves away from crowd density via a regularized
      inverse-distance escape force capped at speed `v_max`.
- Centralized Saturation Tracking: Tracks cumulative crowd mass absorbed near
  capacity-limited goals (`capacity < inf`), setting `is_saturated[k, g]` and
  recording `saturation_steps[g]` as the single source of truth.
"""

from __future__ import annotations

from typing import Any, Callable
import numpy as np


class Goal:
    """
    Manages trajectories, evasive motion, and capacity saturation for G goals in 2D or 3D.

    Attributes
    ----------
    goals : list of dict
        Normalized specification dictionary for each goal.
    num_goals : int
        Total number of goals `G`.
    ndim : int
        Spatial dimensionality (`2` or `3`).
    Nt : int
        Number of discrete time intervals (`t_k = k * Dt` for `k = 0, ..., Nt`).
    Dt : float
        Time step size in seconds.
    T : float
        Total time horizon in seconds.
    Lx, Ly, Lz : float
        Domain extents along X, Y, and (for 3D) Z in meters.
    goals_are_exits_default : bool
        Default flag determining whether goals with finite capacity act as exits.
    Y_trajectories : ndarray of shape (Nt + 1, G, ndim)
        Goal position history across all time steps.
    has_capacity_limits : bool
        True if at least one goal specifies a finite `capacity`.
    cumulative_mass : ndarray of shape (Nt + 1, G)
        Cumulative mass absorbed by each goal over time.
    is_saturated : ndarray of shape (Nt + 1, G), dtype bool
        Boolean saturation indicator at each time step and goal index.
    saturation_steps : ndarray of shape (G,), dtype int
        First time index `k` at which goal `g` reached capacity, or `Nt + 1` if never.
    """

    def __init__(
        self,
        goal_configs: list[dict[str, Any]],
        Nt: int = 100,
        Dt: float = 0.03,
        T: float | None = None,
        Lx: float = 768.0,
        Ly: float = 768.0,
        Lz: float = 50.0,
        ndim: int | None = None,
        goals_are_exits_default: bool = False,
        default_v_max: float = 15.0,
        eps: float = 1e-3,
    ) -> None:
        """
        Initialize goal configurations, trajectory arrays, and saturation trackers.

        Parameters
        ----------
        goal_configs : list of dict
            Goal configuration dictionaries. Each entry may provide:
            - `type` or `mode`: `'stationary'`, `'prescribed'`, or `'evader'`
              (default `'stationary'`).
            - `position`: Initial coordinate sequence `[x, y]` or `[x, y, z]`.
            - `v_max`: Maximum speed for `'evader'` goals (default `default_v_max`).
            - `capacity`: Finite mass capacity ceiling (default `float('inf')`).
            - `is_exit`: Explicit boolean override for absorbing exit behavior.
            - `trajectory`: Optional array of shape `(Nt + 1, ndim)` or callable
              `f(t) -> array_like` for `'prescribed'` goals.
            - `sensitivity` / `kappa`: Repulsion weight for `'evader'` goals (default `1.0`).
        Nt : int
            Number of discrete time steps.
        Dt : float
            Time step increment in seconds.
        T : float, optional
            Total horizon duration; defaults to `Nt * Dt`.
        Lx, Ly, Lz : float
            Spatial domain dimensions along X, Y, and Z.
        ndim : int, optional
            Spatial dimension (`2` or `3`). Inferred from the first goal position
            if omitted, defaulting to `2`.
        goals_are_exits_default : bool
            Default exit flag for capacity-limited goals when `is_exit` is omitted.
        default_v_max : float
            Default speed cap for reactive evading goals.
        eps : float
            Small regularization constant added to squared distances to prevent
            division-by-zero singularities.
        """
        if not goal_configs:
            raise ValueError("goal_configs must contain at least one goal specification.")

        self.Nt = int(Nt)
        self.Dt = float(Dt)
        self.T = float(T) if T is not None else self.Nt * self.Dt
        self.Lx = float(Lx)
        self.Ly = float(Ly)
        self.Lz = float(Lz)
        self.goals_are_exits_default = bool(goals_are_exits_default)
        self.default_v_max = float(default_v_max)
        self.eps = float(eps)

        # Infer dimensionality (2D vs. 3D) from configured goal coordinates
        if ndim is not None:
            self.ndim = int(ndim)
        else:
            first_pos = goal_configs[0].get("position", [0.0, 0.0])
            self.ndim = len(first_pos)

        if self.ndim not in (2, 3):
            raise ValueError(f"Unsupported spatial dimension ndim={self.ndim}; expected 2 or 3.")

        self.num_goals = len(goal_configs)
        self.goals: list[dict[str, Any]] = []
        self.Y_trajectories = np.zeros((self.Nt + 1, self.num_goals, self.ndim), dtype=np.float64)

        has_finite_cap = False
        for g_idx, raw in enumerate(goal_configs):
            if isinstance(raw, dict):
                g_type = str(raw.get("type", raw.get("mode", "stationary"))).lower()
                pos = np.asarray(raw.get("position", [0.0] * self.ndim), dtype=np.float64)
                if pos.shape != (self.ndim,):
                    raise ValueError(
                        f"Goal {g_idx} position {pos} does not match ndim={self.ndim}."
                    )
                cap_raw = raw.get("capacity", float("inf"))
                capacity = float("inf") if cap_raw is None else float(cap_raw)
                if np.isfinite(capacity):
                    has_finite_cap = True

                if "is_exit" in raw and raw["is_exit"] is not None:
                    is_exit = bool(raw["is_exit"])
                else:
                    is_exit = bool(self.goals_are_exits_default and np.isfinite(capacity))

                cfg = {
                    "type": g_type,
                    "position": pos.copy(),
                    "v_max": float(raw.get("v_max", self.default_v_max)),
                    "capacity": capacity,
                    "is_exit": is_exit,
                    "sensitivity": float(raw.get("sensitivity", raw.get("kappa", 1.0))),
                    "trajectory": raw.get("trajectory", None),
                }
            else:
                # Sequence input [x, y] or [x, y, z] treated as stationary target
                pos = np.asarray(raw, dtype=np.float64)
                if pos.shape != (self.ndim,):
                    raise ValueError(
                        f"Goal {g_idx} position {pos} does not match ndim={self.ndim}."
                    )
                cfg = {
                    "type": "stationary",
                    "position": pos.copy(),
                    "v_max": self.default_v_max,
                    "capacity": float("inf"),
                    "is_exit": False,
                    "sensitivity": 1.0,
                    "trajectory": None,
                }

            self.goals.append(cfg)
            self._populate_initial_trajectory(g_idx, cfg)

        self.has_capacity_limits = has_finite_cap
        self.cumulative_mass = np.zeros((self.Nt + 1, self.num_goals), dtype=np.float64)
        self.is_saturated = np.zeros((self.Nt + 1, self.num_goals), dtype=bool)
        self.saturation_steps = np.full(self.num_goals, self.Nt + 1, dtype=int)

    def _domain_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return lower and upper coordinate vectors `(mins, maxs)` of shape `(ndim,)`."""
        if self.ndim == 2:
            mins = np.array([0.0, 0.0], dtype=np.float64)
            maxs = np.array([self.Lx, self.Ly], dtype=np.float64)
        else:
            mins = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            maxs = np.array([self.Lx, self.Ly, self.Lz], dtype=np.float64)
        return mins, maxs

    def _clamp_to_domain(self, pos: np.ndarray, margin: float = 1e-3) -> np.ndarray:
        """Clamp a coordinate vector `(ndim,)` within domain boundaries."""
        mins, maxs = self._domain_bounds()
        return np.clip(pos, mins + margin, maxs - margin)

    def _populate_initial_trajectory(self, g_idx: int, cfg: dict[str, Any]) -> None:
        """Populate `Y_trajectories[:, g_idx, :]` for stationary or prescribed goals."""
        g_type = cfg["type"]
        base_pos = self._clamp_to_domain(cfg["position"])

        if g_type == "prescribed" and cfg["trajectory"] is not None:
            traj_spec = cfg["trajectory"]
            if callable(traj_spec):
                for k in range(self.Nt + 1):
                    pt = np.asarray(traj_spec(k * self.Dt), dtype=np.float64)
                    self.Y_trajectories[k, g_idx, :] = self._clamp_to_domain(pt)
            else:
                arr = np.asarray(traj_spec, dtype=np.float64)
                if arr.shape != (self.Nt + 1, self.ndim):
                    raise ValueError(
                        f"Prescribed trajectory for goal {g_idx} must have shape "
                        f"{(self.Nt + 1, self.ndim)}, got {arr.shape}."
                    )
                for k in range(self.Nt + 1):
                    self.Y_trajectories[k, g_idx, :] = self._clamp_to_domain(arr[k])
        else:
            # Stationary or evader initial rollout (evader refined dynamically in update_positions)
            self.Y_trajectories[:, g_idx, :] = base_pos

    def reset_saturation(self) -> None:
        """Reset cumulative mass and saturation flags prior to a fresh trajectory rollout."""
        self.cumulative_mass.fill(0.0)
        self.is_saturated.fill(False)
        self.saturation_steps.fill(self.Nt + 1)

    def _compute_evader_escape_velocity_2d(
        self,
        pos: np.ndarray,
        m_frame: np.ndarray,
        X: np.ndarray,
        Y: np.ndarray,
        Dx: float,
        Dy: float,
        v_max: float,
        sensitivity: float,
    ) -> np.ndarray:
        """
        Compute 2D evasive velocity away from crowd density using a regularized force integral.
        """
        dX = pos[0] - X
        dY = pos[1] - Y
        dist_sq = dX ** 2 + dY ** 2 + self.eps
        weight = sensitivity * m_frame / dist_sq * (Dx * Dy)
        fx = float(np.sum(dX * weight))
        fy = float(np.sum(dY * weight))
        force = np.array([fx, fy], dtype=np.float64)
        norm = float(np.linalg.norm(force))
        if norm > 1e-12:
            return v_max * (force / norm)
        return np.zeros(2, dtype=np.float64)

    def _compute_evader_escape_velocity_3d(
        self,
        pos: np.ndarray,
        coords_3d: np.ndarray,
        m_values: np.ndarray,
        cell_volumes: np.ndarray,
        v_max: float,
        sensitivity: float,
    ) -> np.ndarray:
        """
        Compute 3D evasive velocity away from 3D crowd density over unstructured/grid points.

        Parameters
        ----------
        pos : ndarray of shape (3,)
            Current 3D position of the evading goal.
        coords_3d : ndarray of shape (M, 3)
            Spatial coordinates of density sample points or cell centroids.
        m_values : ndarray of shape (M,)
            Crowd density values at each sample point.
        cell_volumes : ndarray of shape (M,)
            Spatial volume weights associated with each sample point.
        v_max : float
            Maximum speed of the evading goal.
        sensitivity : float
            Repulsion weight scaling the escape force.

        Returns
        -------
        vel : ndarray of shape (3,)
            Bounded 3D velocity vector.
        """
        diff = pos[None, :] - coords_3d  # shape (M, 3)
        dist_sq = np.sum(diff ** 2, axis=1) + self.eps
        weights = (sensitivity * m_values * cell_volumes / dist_sq)[:, None]
        force = np.sum(diff * weights, axis=0)
        norm = float(np.linalg.norm(force))
        if norm > 1e-12:
            return v_max * (force / norm)
        return np.zeros(3, dtype=np.float64)

    def update_positions(
        self,
        M_trajectory: np.ndarray,
        omask: np.ndarray | None = None,
        Dx: float = 1.0,
        Dy: float = 1.0,
        Dz: float = 1.0,
        X: np.ndarray | None = None,
        Y: np.ndarray | None = None,
        Z: np.ndarray | None = None,
        coords_3d: np.ndarray | None = None,
        cell_volumes: np.ndarray | None = None,
        capture_radius: float | None = None,
    ) -> np.ndarray:
        """
        Roll forward goal positions and evaluate capacity saturation across all time steps.

        Acts as the single source of truth for `cumulative_mass`, `is_saturated`,
        and `saturation_steps`. Once a goal reaches its finite `capacity`, it is
        marked saturated for all remaining steps `t >= t_sat` and its position freezes.

        Parameters
        ----------
        M_trajectory : ndarray of shape (Nt + 1, ...)
            Crowd density trajectory. For 2D, shape `(Nt + 1, Nx, Ny)`; for 3D
            structured grids, `(Nt + 1, Nx, Ny, Nz)`; for 3D unstructured cells/nodes,
            `(Nt + 1, N_samples)`.
        omask : ndarray, optional
            2D obstacle mask `(Nx, Ny)` (1 = walkable, 0 = obstacle) used for 2D
            obstacle-aware step rejection.
        Dx, Dy, Dz : float
            Grid spacing along X, Y, and Z.
        X, Y, Z : ndarray, optional
            Coordinate grids for structured mesh evaluation.
        coords_3d : ndarray of shape (N_samples, 3), optional
            Sample coordinates for unstructured 3D meshes.
        cell_volumes : ndarray of shape (N_samples,), optional
            Sample volume weights for unstructured 3D meshes.
        capture_radius : float, optional
            Radius used to integrate exiting/captured mass around each goal.
            Defaults to `1.5 * max(Dx, Dy)` in 2D or `2.0 * min(Dx, Dy, Dz)` in 3D.

        Returns
        -------
        Y_temp : ndarray of shape (Nt + 1, G, ndim)
            Updated candidate goal trajectories prior to Picard under-relaxation.
        """
        self.reset_saturation()
        Y_temp = self.Y_trajectories.copy()

        if capture_radius is None:
            if self.ndim == 2:
                capture_radius = 1.5 * max(float(Dx), float(Dy))
            else:
                capture_radius = 2.0 * max(min(float(Dx), float(Dy), float(Dz)), 1e-6)

        # Build 2D coordinate grids if not explicitly supplied
        if self.ndim == 2 and (X is None or Y is None):
            Nx, Ny = M_trajectory.shape[1], M_trajectory.shape[2]
            xs = np.linspace(0.5 * Dx, self.Lx - 0.5 * Dx, Nx)
            ys = np.linspace(0.5 * Dy, self.Ly - 0.5 * Dy, Ny)
            X, Y = np.meshgrid(xs, ys, indexing="ij")

        for g_idx, cfg in enumerate(self.goals):
            g_type = cfg["type"]
            capacity = cfg["capacity"]
            v_max = cfg["v_max"]
            sensitivity = cfg["sensitivity"]

            if g_type == "prescribed" and cfg["trajectory"] is not None:
                cur_pos = Y_temp[0, g_idx].copy()
            else:
                cur_pos = self._clamp_to_domain(cfg["position"])
                Y_temp[0, g_idx] = cur_pos.copy()

            saturated_flag = False
            sat_step = self.Nt + 1
            running_mass = 0.0

            for k in range(self.Nt):
                m_k = M_trajectory[k]

                # Integrate crowd mass within capture_radius of current goal position
                if self.ndim == 2:
                    dist_sq = (X - cur_pos[0]) ** 2 + (Y - cur_pos[1]) ** 2
                    absorbed_rate = float(np.sum(m_k[dist_sq <= capture_radius ** 2])) * (Dx * Dy)
                else:
                    if coords_3d is not None and cell_volumes is not None:
                        d_sq = np.sum((coords_3d - cur_pos[None, :]) ** 2, axis=1)
                        absorbed_rate = float(np.sum(m_k[d_sq <= capture_radius ** 2] * cell_volumes[d_sq <= capture_radius ** 2]))
                    elif X is not None and Y is not None and Z is not None:
                        d_sq = (X - cur_pos[0]) ** 2 + (Y - cur_pos[1]) ** 2 + (Z - cur_pos[2]) ** 2
                        absorbed_rate = float(np.sum(m_k[d_sq <= capture_radius ** 2])) * (Dx * Dy * Dz)
                    else:
                        absorbed_rate = 0.0

                running_mass += absorbed_rate * self.Dt
                self.cumulative_mass[k + 1, g_idx] = running_mass

                if not saturated_flag and np.isfinite(capacity) and running_mass >= capacity:
                    saturated_flag = True
                    sat_step = k + 1
                    self.saturation_steps[g_idx] = sat_step

                self.is_saturated[k + 1, g_idx] = saturated_flag

                # Freeze position once saturated
                if saturated_flag:
                    Y_temp[k + 1, g_idx] = cur_pos.copy()
                    continue

                if g_type == "evader":
                    if self.ndim == 2:
                        vel = self._compute_evader_escape_velocity_2d(
                            cur_pos, m_k, X, Y, Dx, Dy, v_max, sensitivity
                        )
                    else:
                        vel = self._compute_evader_escape_velocity_3d(
                            cur_pos, coords_3d, m_k, cell_volumes, v_max, sensitivity
                        )
                    candidate = self._clamp_to_domain(cur_pos + vel * self.Dt)

                    # In 2D, reject step into obstacle cells if omask is provided
                    if self.ndim == 2 and omask is not None:
                        ci = min(max(int(candidate[0] / Dx), 0), omask.shape[0] - 1)
                        cj = min(max(int(candidate[1] / Dy), 0), omask.shape[1] - 1)
                        if omask[ci, cj] == 0:
                            candidate = cur_pos.copy()

                    cur_pos = candidate
                    Y_temp[k + 1, g_idx] = cur_pos.copy()
                elif g_type == "prescribed" and cfg["trajectory"] is not None:
                    cur_pos = Y_temp[k + 1, g_idx].copy()
                else:
                    Y_temp[k + 1, g_idx] = cur_pos.copy()

            # Propagate saturation state to end of horizon
            if saturated_flag and sat_step < self.Nt + 1:
                self.is_saturated[sat_step:, g_idx] = True
                Y_temp[sat_step:, g_idx] = Y_temp[sat_step, g_idx].copy()

        self.Y_trajectories = Y_temp.copy()
        return Y_temp
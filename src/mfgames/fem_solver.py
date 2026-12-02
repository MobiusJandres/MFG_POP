"""
3D Unstructured Finite-Element / Finite-Volume Mean Field Game Solver (FEniCSx).

Couples backward-in-time viscous Hamilton-Jacobi-Bellman (HJB) equations in
continuous piecewise-linear Lagrange elements (P1) with forward-in-time mass-
conserving Kolmogorov-Fokker-Planck (KFP) transport in piecewise-constant
Discontinuous Galerkin elements (DG0) over 3D tetrahedral meshes.

Features
--------
- Multi-Population Coupling: Supports `N >= 1` crowds with self-congestion and
  an `N x N` strategic interaction matrix `W_inter`.
- Dynamic 3D Goals & Saturation: Integrates `Goal` from `mfgames.objectives`
  for stationary, prescribed, and evading 3D targets, including capacity limits
  and post-saturation trajectory freezing.
- Cached Variational Forms: Pre-compiles HJB `NonlinearProblem` and KFP
  `LinearProblem` objects once at initialization and updates coefficient arrays
  in place across time steps and Picard iterations.
- Progress Telemetry Hooks: Supports optional `progress_callback` functions for
  driving `tqdm` progress bars or structured logging without cluttering MPI ranks.
- VTX / ADIOS2 Trajectory Export: Writes time-series density and value function
  trajectories to `.bp` directories for ParaView inspection.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
from mpi4py import MPI
from dolfinx import fem, io, mesh
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
import ufl

from .objectives import Goal


class MFGFEMSolver:
    """
    3D FEniCSx Mean Field Game Solver for single- and multi-population swarms.

    Parameters
    ----------
    domain : dolfinx.mesh.Mesh
        3D tetrahedral computational mesh (`gdim == 3`, `tdim == 3`).
    populations : list of dict
        Population specification dictionaries. Each entry may include:
        - `name` (`str`): Population identifier.
        - `m0` (`fem.Function`): Initial density in DG0 space `W`.
        - `goal_configs` (`list[dict]`): Goal definitions for `Goal(ndim=3)`.
        - `goals` (`list[tuple[float, float, float]]`): Shorthand stationary 3D
          goal coordinates (used if `goal_configs` is not given).
        - `running_cost_weight` (`float`, default `0.0`): Weight `w_R` for
          time-varying running distance cost `f(x, t)` (`t < T`).
        - `terminal_cost_weight` (`float`, default `0.1`): Weight `w_T` for
          terminal distance cost `g(x) = u(T, x)`.
        - `saturated_goal_penalty` (`float`, default `0.0`): Repulsive Gaussian
          barrier weight around saturated goals.
        - `self_congestion` (`float`, default `0.5`): Congestion penalty weight
          for own crowd density `m_p`.
    T : float
        Simulation horizon length in seconds.
    Nt : int
        Number of discrete time intervals (`dt = T / Nt`).
    nu : float
        Agent diffusion / viscosity coefficient.
    thetaUM : float
        Picard under-relaxation factor in `(0, 1]` applied to density and goal
        trajectory updates.
    interaction_matrix : ndarray of shape `(N, N)`, optional
        Cross-population strategic interaction weights `W_inter`. Positive values
        add cost/repulsion from population `q`; negative values reward proximity.
    shared_capacity_goals : bool
        If True, cumulative mass across all populations is pooled when testing
        goal capacity limits.
    hjb_petsc_options : dict, optional
        PETSc SNES/KSP options for the nonlinear backward HJB solver.
    fp_petsc_options : dict, optional
        PETSc KSP options for the linear forward DG0 Fokker-Planck solver.
    """

    def __init__(
        self,
        domain,
        populations: list[dict[str, Any]],
        T: float = 10.0,
        Nt: int = 100,
        nu: float = 0.5,
        thetaUM: float = 0.3,
        interaction_matrix: np.ndarray | None = None,
        shared_capacity_goals: bool = False,
        hjb_petsc_options: dict[str, Any] | None = None,
        fp_petsc_options: dict[str, Any] | None = None,
    ) -> None:
        self.domain = domain
        self.comm = domain.comm
        self.T = float(T)
        self.Nt = int(Nt)
        self.dt = self.T / self.Nt
        self.nu = float(nu)
        self.thetaUM = float(thetaUM)
        self.shared_capacity_goals = bool(shared_capacity_goals)
        self.num_pops = len(populations)

        self.V = fem.functionspace(domain, ("Lagrange", 1))
        self.W = fem.functionspace(domain, ("DG", 0))

        self.interaction_matrix = (
            np.asarray(interaction_matrix, dtype=np.float64)
            if interaction_matrix is not None
            else np.zeros((self.num_pops, self.num_pops), dtype=np.float64)
        )

        self.hjb_petsc_options = hjb_petsc_options or {
            "snes_type": "newtonls",
            "snes_rtol": 1e-8,
            "snes_max_it": 30,
            "ksp_type": "preonly",
            "pc_type": "lu",
        }
        self.fp_petsc_options = fp_petsc_options or {
            "ksp_type": "preonly",
            "pc_type": "lu",
        }

        # Precompute 3D bounding box, DG0 cell centroids, and cell volumes for Goal updates
        coords = self.domain.geometry.x
        mins = self.comm.allreduce(np.min(coords, axis=0), op=MPI.MIN)
        maxs = self.comm.allreduce(np.max(coords, axis=0), op=MPI.MAX)
        self.Lx = float(maxs[0] - mins[0])
        self.Ly = float(maxs[1] - mins[1])
        self.Lz = float(maxs[2] - mins[2])

        tdim = self.domain.topology.dim
        num_cells = self.domain.topology.index_map(tdim).size_local
        cell_indices = np.arange(num_cells, dtype=np.int32)
        self._cell_centroids = mesh.compute_midpoints(self.domain, tdim, cell_indices)

        vol_one = fem.Function(self.W)
        vol_one.x.array[:] = 1.0
        vol_one.x.scatter_forward()
        self._cell_volumes = np.asarray(vol_one.x.array.real[:num_cells], dtype=np.float64)
        mean_vol = max(float(np.mean(self._cell_volumes)), 1e-9) if num_cells > 0 else 1.0
        self._approx_h = float(mean_vol ** (1.0 / 3.0))

        # Reusable UFL spatial cost functions interpolated each time step / iteration
        self._running_cost_func = fem.Function(self.V, name="running_cost_3d")
        self._terminal_cost_func = fem.Function(self.V, name="terminal_cost_3d")
        self._v_coords = self.V.tabulate_dof_coordinates()[:, :3]

        self.pop_states: list[dict[str, Any]] = []
        for p_idx, pop_cfg in enumerate(populations):
            u_traj = [fem.Function(self.V) for _ in range(self.Nt + 1)]
            m_traj = [fem.Function(self.W) for _ in range(self.Nt + 1)]

            m0_func = pop_cfg["m0"]
            local_mass = fem.assemble_scalar(fem.form(m0_func * ufl.dx))
            initial_mass = float(self.comm.allreduce(local_mass, op=MPI.SUM))

            for density in m_traj:
                density.x.array[:] = m0_func.x.array[:]
                density.x.scatter_forward()

            # Normalize goal_configs vs. shorthand `goals` list
            goal_configs = pop_cfg.get("goal_configs", None)
            if goal_configs is None and pop_cfg.get("goals"):
                goal_configs = [
                    {"type": "stationary", "position": list(pt)}
                    for pt in pop_cfg["goals"]
                ]

            goal_mgr = None
            if goal_configs:
                goal_mgr = Goal(
                    goal_configs=goal_configs,
                    Nt=self.Nt,
                    Dt=self.dt,
                    T=self.T,
                    Lx=self.Lx,
                    Ly=self.Ly,
                    Lz=self.Lz,
                    ndim=3,
                    goals_are_exits_default=bool(pop_cfg.get("goals_are_exits", False)),
                )

            w_R = float(pop_cfg.get("running_cost_weight", 0.0))
            w_T = float(pop_cfg.get("goal_cost_weight", pop_cfg.get("terminal_cost_weight", 0.1)))
            sat_pen = float(pop_cfg.get("saturated_goal_penalty", 0.0))

            state = {
                "name": pop_cfg.get("name", f"pop_{p_idx}"),
                "m0": m0_func,
                "initial_mass": initial_mass,
                "self_congestion": float(pop_cfg.get("self_congestion", 0.5)),
                "running_cost_weight": w_R,
                "terminal_cost_weight": w_T,
                "saturated_goal_penalty": sat_pen,
                "goal": goal_mgr,
                "u_traj": u_traj,
                "m_traj": m_traj,
            }
            self.pop_states.append(state)

            # Initialize terminal value u(T, x) = g(x)
            initial_goal_pos = goal_mgr.Y_trajectories[self.Nt] if goal_mgr is not None else None
            gT_vals = self._evaluate_spatial_goal_cost(
                state, initial_goal_pos, k=self.Nt, weight=w_T, power=2
            )
            u_traj[self.Nt].x.array[:] = gT_vals
            u_traj[self.Nt].x.scatter_forward()

        if self.num_pops > 0:
            self._setup_cached_solvers()

    def _evaluate_spatial_goal_cost(
        self,
        state: dict[str, Any],
        goal_positions: np.ndarray | None,
        k: int,
        weight: float,
        power: int = 2,
    ) -> np.ndarray:
        """
        Evaluate 3D goal distance cost and saturated-goal repulsion on V DOFs.

        Parameters
        ----------
        state : dict
            Population state dictionary containing `goal` and `saturated_goal_penalty`.
        goal_positions : ndarray of shape (G, 3) or None
            Goal coordinates at time step `k`.
        k : int
            Time step index used to check `goal.is_saturated[k, g]`.
        weight : float
            Cost weight (`w_R` for running cost or `w_T` for terminal cost).
        power : int
            Distance exponent (`1` for Euclidean distance, `2` for squared distance).

        Returns
        -------
        cost_vals : ndarray of shape (n_local_dofs,)
            Evaluated spatial cost values for `self.V`.
        """
        n_dofs = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs
        if weight == 0.0 or goal_positions is None or len(goal_positions) == 0:
            return np.zeros(n_dofs, dtype=np.float64)

        pts = self._v_coords[:n_dofs]
        goal_mgr: Goal | None = state["goal"]
        sat_pen: float = state["saturated_goal_penalty"]

        active_dists: list[np.ndarray] = []
        repulsion = np.zeros(n_dofs, dtype=np.float64)

        for g_idx, g_pos in enumerate(goal_positions):
            is_saturated = False
            if goal_mgr is not None and goal_mgr.has_capacity_limits:
                is_saturated = bool(goal_mgr.is_saturated[k, g_idx])

            d_sq = np.sum((pts - g_pos[None, :]) ** 2, axis=1)
            if not is_saturated:
                dist_term = d_sq if power == 2 else np.sqrt(d_sq)
                active_dists.append(dist_term)
            elif sat_pen > 0.0:
                sigma_sq = (10.0 * self._approx_h) ** 2
                repulsion += sat_pen * np.exp(-d_sq / (2.0 * sigma_sq))

        min_dist = np.minimum.reduce(active_dists) if active_dists else np.zeros(n_dofs, dtype=np.float64)
        return weight * min_dist + repulsion

    def _setup_cached_solvers(self) -> None:
        """
        Pre-compile UFL forms and instantiate reusable PETSc HJB and KFP solvers.
        """
        # 1. Backward HJB NonlinearProblem on P1 space V
        self._hjb_u_curr = fem.Function(self.V)
        self._hjb_u_next = fem.Function(self.V)
        self._hjb_total_cong = fem.Function(self.W)
        v_hjb = ufl.TestFunction(self.V)

        hjb_residual = (
            (self._hjb_u_curr - self._hjb_u_next) / self.dt * v_hjb
            + self.nu * ufl.inner(ufl.grad(self._hjb_u_curr), ufl.grad(v_hjb))
            + 0.5 * ufl.inner(ufl.grad(self._hjb_u_curr), ufl.grad(self._hjb_u_curr)) * v_hjb
            - self._hjb_total_cong * v_hjb
            - self._running_cost_func * v_hjb
        ) * ufl.dx

        self._hjb_problem = NonlinearProblem(
            hjb_residual,
            self._hjb_u_curr,
            petsc_options_prefix="mfg3d_hjb_",
            petsc_options=self.hjb_petsc_options,
        )

        # 2. Forward KFP upwind finite-volume LinearProblem on DG0 space W
        self._fp_m_prev = fem.Function(self.W)
        self._fp_u_curr = fem.Function(self.V)
        m_trial = ufl.TrialFunction(self.W)
        v_fp = ufl.TestFunction(self.W)

        v_drift = -ufl.grad(self._fp_u_curr)
        normal = ufl.FacetNormal(self.domain)
        cell_size = 2.0 * ufl.avg(ufl.CellDiameter(self.domain))
        normal_drift = ufl.dot(ufl.avg(v_drift), normal("+"))
        upwind_density = ufl.conditional(
            ufl.gt(normal_drift, 0.0), m_trial("+"), m_trial("-")
        )

        a_fp = (1.0 / self.dt) * m_trial * v_fp * ufl.dx
        a_fp += normal_drift * upwind_density * ufl.jump(v_fp) * ufl.dS
        a_fp += (self.nu / cell_size) * ufl.jump(m_trial) * ufl.jump(v_fp) * ufl.dS
        L_fp = (1.0 / self.dt) * self._fp_m_prev * v_fp * ufl.dx

        self._fp_problem = LinearProblem(
            a_fp,
            L_fp,
            petsc_options_prefix="mfg3d_fp_",
            petsc_options=self.fp_petsc_options,
        )

    def _require_finite(self, func: fem.Function, label: str) -> None:
        """Assert that all local and MPI-global degrees of freedom are finite."""
        local_ok = bool(np.isfinite(func.x.array).all())
        if not self.comm.allreduce(local_ok, op=MPI.LAND):
            raise FloatingPointError(f"{label} produced non-finite values.")

    def _update_3d_goals(self) -> list[np.ndarray | None]:
        """
        Update 3D goal trajectories and capacity saturation states from current densities.

        Returns
        -------
        y_temps : list of (ndarray or None)
            Candidate goal trajectory arrays of shape `(Nt + 1, G, 3)` per population.
        """
        num_cells = len(self._cell_volumes)
        pooled_m = None
        if self.shared_capacity_goals and self.num_pops > 1:
            pooled_m = np.zeros((self.Nt + 1, num_cells), dtype=np.float64)
            for st in self.pop_states:
                for k in range(self.Nt + 1):
                    pooled_m[k] += st["m_traj"][k].x.array.real[:num_cells]

        y_temps: list[np.ndarray | None] = []
        for p_idx, st in enumerate(self.pop_states):
            goal_mgr: Goal | None = st["goal"]
            if goal_mgr is None:
                y_temps.append(None)
                continue

            if pooled_m is not None:
                m_hist = pooled_m
            else:
                m_hist = np.asarray(
                    [st["m_traj"][k].x.array.real[:num_cells] for k in range(self.Nt + 1)],
                    dtype=np.float64,
                )

            y_temp = goal_mgr.update_positions(
                M_trajectory=m_hist,
                Dx=self._approx_h,
                Dy=self._approx_h,
                Dz=self._approx_h,
                coords_3d=self._cell_centroids,
                cell_volumes=self._cell_volumes,
            )
            y_temps.append(y_temp)

        return y_temps

    def solve_backward_HJB_step(
        self,
        p_idx: int,
        step_callback: Callable[[str, int, int], None] | None = None,
    ) -> None:
        """
        Solve the backward 3D HJB equation from `t = T` down to `t = 0` for population `p_idx`.

        Parameters
        ----------
        p_idx : int
            Index of the target population.
        step_callback : callable, optional
            Optional callback invoked after each time step with signature
            `(phase_name, step_completed, total_steps)`.
        """
        state = self.pop_states[p_idx]
        u_traj = state["u_traj"]
        goal_mgr: Goal | None = state["goal"]
        goal_traj = goal_mgr.Y_trajectories if goal_mgr is not None else None

        # Terminal condition u(T, x) = g(x)
        term_pos = goal_traj[self.Nt] if goal_traj is not None else None
        gT_vals = self._evaluate_spatial_goal_cost(
            state, term_pos, k=self.Nt, weight=state["terminal_cost_weight"], power=2
        )
        u_traj[self.Nt].x.array[:] = gT_vals
        u_traj[self.Nt].x.scatter_forward()

        for step_idx, n in enumerate(range(self.Nt - 1, -1, -1), start=1):
            # Running cost field f(x, t_n)
            run_pos = goal_traj[n] if goal_traj is not None else None
            r_vals = self._evaluate_spatial_goal_cost(
                state, run_pos, k=n, weight=state["running_cost_weight"], power=2
            )
            self._running_cost_func.x.array[:] = r_vals
            self._running_cost_func.x.scatter_forward()

            # Self-congestion plus cross-population interaction terms
            self._hjb_total_cong.x.array[:] = (
                state["self_congestion"] * state["m_traj"][n + 1].x.array[:]
            )
            for q_idx in range(self.num_pops):
                w_pq = self.interaction_matrix[p_idx, q_idx]
                if q_idx != p_idx and w_pq != 0.0:
                    self._hjb_total_cong.x.array[:] += (
                        w_pq * self.pop_states[q_idx]["m_traj"][n + 1].x.array[:]
                    )
            self._hjb_total_cong.x.scatter_forward()

            self._hjb_u_next.x.array[:] = u_traj[n + 1].x.array[:]
            self._hjb_u_curr.x.array[:] = u_traj[n + 1].x.array[:]
            self._hjb_problem.solve()
            self._require_finite(self._hjb_u_curr, f"3D HJB ({state['name']}, step {n})")

            u_traj[n].x.array[:] = self._hjb_u_curr.x.array[:]
            u_traj[n].x.scatter_forward()

            if step_callback is not None:
                step_callback("HJB", step_idx, self.Nt)

    def solve_forward_FP_step(
        self,
        p_idx: int,
        step_callback: Callable[[str, int, int], None] | None = None,
    ) -> list[fem.Function]:
        """
        Solve the forward 3D DG0 Fokker-Planck equation from `t = 0` to `t = T` for `p_idx`.

        Parameters
        ----------
        p_idx : int
            Index of the target population.
        step_callback : callable, optional
            Optional callback invoked after each time step with signature
            `(phase_name, step_completed, total_steps)`.

        Returns
        -------
        m_new_traj : list of dolfinx.fem.Function
            Updated density trajectory across `Nt + 1` time slices.
        """
        state = self.pop_states[p_idx]
        u_traj = state["u_traj"]
        m_new_traj = [fem.Function(self.W) for _ in range(self.Nt + 1)]
        m_new_traj[0].x.array[:] = state["m0"].x.array[:]
        m_new_traj[0].x.scatter_forward()

        for n in range(self.Nt):
            self._fp_m_prev.x.array[:] = m_new_traj[n].x.array[:]
            self._fp_u_curr.x.array[:] = u_traj[n + 1].x.array[:]
            m_next = self._fp_problem.solve()
            self._require_finite(m_next, f"3D KFP ({state['name']}, step {n + 1})")

            m_new_traj[n + 1].x.array[:] = m_next.x.array[:]
            m_new_traj[n + 1].x.scatter_forward()

            if step_callback is not None:
                step_callback("KFP", n + 1, self.Nt)

        # Verify mass conservation across all steps
        for n, density in enumerate(m_new_traj):
            mass_local = fem.assemble_scalar(fem.form(density * ufl.dx))
            mass = float(self.comm.allreduce(mass_local, op=MPI.SUM))
            if not np.isclose(mass, state["initial_mass"], rtol=1e-6, atol=1e-9):
                raise RuntimeError(
                    f"3D Fokker-Planck mass drift for '{state['name']}' at step {n}: "
                    f"expected {state['initial_mass']:.6f}, got {mass:.6f}"
                )

        return m_new_traj

    def run_picard_system(
        self,
        max_iters: int = 30,
        tolerance: float = 1e-4,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """
        Run outer Picard fixed-point relaxation across densities, value functions, and 3D goals.

        Enforces post-saturation position clamping so any goal that reaches capacity
        remains frozen at its saturation coordinates across subsequent Picard updates.

        Parameters
        ----------
        max_iters : int
            Maximum number of outer Picard fixed-point iterations.
        tolerance : float
            Relative space-time L2 density change threshold for convergence.
        progress_callback : callable, optional
            Optional telemetry hook invoked during execution with a dictionary payload
            describing either inner step progress (`event="step"`) or outer iteration
            completion (`event="iteration"`).

        Returns
        -------
        converged : bool
            True if the space-time L2 relative residual fell below `tolerance`
            within `max_iters`.
        """
        if self.num_pops == 0:
            return True

        if self.comm.rank == 0 and progress_callback is None:
            print(
                f"Starting 3D FEniCSx MFG Picard System "
                f"({self.num_pops} population(s), max_iters={max_iters}, tol={tolerance:.1e})...",
                flush=True,
            )

        converged = False
        max_rel_diff = float("inf")

        for it in range(1, max_iters + 1):
            t0 = time.time()
            y_temps = self._update_3d_goals()
            rel_diffs: list[float] = []

            for p_idx, state in enumerate(self.pop_states):
                def _inner_step_hook(phase: str, step_done: int, total_steps: int) -> None:
                    if progress_callback is not None and self.comm.rank == 0:
                        progress_callback({
                            "event": "step",
                            "iteration": it,
                            "max_iters": max_iters,
                            "pop_idx": p_idx,
                            "pop_name": state["name"],
                            "phase": phase,
                            "step": step_done,
                            "total_steps": total_steps,
                        })

                self.solve_backward_HJB_step(p_idx, step_callback=_inner_step_hook)
                m_new_traj = self.solve_forward_FP_step(p_idx, step_callback=_inner_step_hook)

                diff_sq_local = 0.0
                dens_sq_local = 0.0
                for n in range(1, self.Nt + 1):
                    diff_sq_local += fem.assemble_scalar(
                        fem.form((m_new_traj[n] - state["m_traj"][n]) ** 2 * ufl.dx)
                    )
                    dens_sq_local += fem.assemble_scalar(
                        fem.form(m_new_traj[n] ** 2 * ufl.dx)
                    )
                diff_sq = float(self.comm.allreduce(diff_sq_local, op=MPI.SUM))
                dens_sq = float(self.comm.allreduce(dens_sq_local, op=MPI.SUM))
                rel_diff = float(np.sqrt(diff_sq / max(dens_sq, np.finfo(float).tiny)))
                rel_diffs.append(rel_diff)

                for n in range(1, self.Nt + 1):
                    state["m_traj"][n].x.array[:] = (
                        (1.0 - self.thetaUM) * state["m_traj"][n].x.array[:]
                        + self.thetaUM * m_new_traj[n].x.array[:]
                    )
                    state["m_traj"][n].x.scatter_forward()

                # Relax goal trajectories and clamp positions at or after saturation step
                goal_mgr: Goal | None = state["goal"]
                y_temp = y_temps[p_idx]
                if goal_mgr is not None and y_temp is not None:
                    y_relaxed = (
                        self.thetaUM * y_temp
                        + (1.0 - self.thetaUM) * goal_mgr.Y_trajectories
                    )
                    for g_idx in range(goal_mgr.num_goals):
                        sat_k = int(goal_mgr.saturation_steps[g_idx])
                        if sat_k <= self.Nt:
                            y_relaxed[sat_k:, g_idx, :] = y_temp[sat_k, g_idx, :]
                    goal_mgr.Y_trajectories = y_relaxed

            max_rel_diff = max(rel_diffs)
            elapsed = time.time() - t0
            converged = max_rel_diff < tolerance

            if self.comm.rank == 0:
                if progress_callback is not None:
                    progress_callback({
                        "event": "iteration",
                        "iteration": it,
                        "max_iters": max_iters,
                        "rel_diff": max_rel_diff,
                        "tolerance": tolerance,
                        "elapsed": elapsed,
                        "converged": converged,
                    })
                else:
                    print(
                        f"Iteration {it:02d}/{max_iters:02d} | "
                        f"Max Relative L2 Diff: {max_rel_diff:.6e} | "
                        f"Elapsed: {elapsed:.2f}s",
                        flush=True,
                    )

            if converged:
                if self.comm.rank == 0 and progress_callback is None:
                    print(f"[Success] 3D MFG system converged in {it} iterations.", flush=True)
                break

        if not converged and self.comm.rank == 0 and progress_callback is None:
            print(
                f"[Warning] 3D MFG system reached max_iters={max_iters} "
                f"with relative L2 residual {max_rel_diff:.6e} > {tolerance:.1e}.",
                flush=True,
            )

        return converged

    def export_vtx(self, output_dir: str | Path) -> None:
        """
        Export time-series density (`DG0`) and value function (`P1`) trajectories
        to ADIOS2 VTX (`.bp`) directories for ParaView visualization.
        """
        out_path = Path(output_dir)
        if self.comm.rank == 0:
            out_path.mkdir(parents=True, exist_ok=True)
        self.comm.barrier()

        for state in self.pop_states:
            prefix = f"{state['name']}_" if self.num_pops > 1 else "mfg_"

            m_out = fem.Function(self.W, name="density")
            with io.VTXWriter(
                self.comm, str(out_path / f"{prefix}swarm_density.bp"), m_out, engine="BP4"
            ) as vtx_m:
                for n in range(self.Nt + 1):
                    m_out.x.array[:] = state["m_traj"][n].x.array[:]
                    m_out.x.scatter_forward()
                    vtx_m.write(n * self.dt)

            u_out = fem.Function(self.V, name="value_function")
            with io.VTXWriter(
                self.comm, str(out_path / f"{prefix}value_function.bp"), u_out, engine="BP4"
            ) as vtx_u:
                for n in range(self.Nt + 1):
                    u_out.x.array[:] = state["u_traj"][n].x.array[:]
                    u_out.x.scatter_forward()
                    vtx_u.write(n * self.dt)
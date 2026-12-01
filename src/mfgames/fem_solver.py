"""
3D Unstructured Finite-Element / Finite-Volume Mean Field Game Solver (FEniCSx).

Implements coupled backward Hamilton-Jacobi-Bellman (P1 Lagrange) and forward
Kolmogorov-Fokker-Planck (DG0 Upwind Finite Volume) solvers over 3D tetrahedral
domains with MPI parallelism and VTX/ADIOS2 trajectory export.
"""

import time
from pathlib import Path
import numpy as np
from mpi4py import MPI
from dolfinx import fem, io
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
import ufl


class MFGFEMSolver:
    """
    3D FEniCSx Mean Field Game Solver for 1-Population and N-Population Swarms.

    Couples:
    - Backward viscous HJB equation in P1 continuous Lagrange space V.
    - Forward mass-conserving KFP transport in DG0 discontinuous Galerkin space W.
    """

    def __init__(
        self,
        domain,
        populations: list[dict],
        T: float = 10.0,
        Nt: int = 100,
        nu: float = 0.5,
        thetaUM: float = 0.3,
        interaction_matrix: np.ndarray | None = None,
        hjb_petsc_options: dict | None = None,
        fp_petsc_options: dict | None = None,
    ):
        """
        Parameters
        ----------
        domain : dolfinx.mesh.Mesh
            3D tetrahedral computational mesh.
        populations : list of dict
            List of population specs, each containing:
            - 'name': str
            - 'm0': fem.Function in DG0 space W (or callable/blobs)
            - 'goals': list of (gx, gy, gz) coordinates
            - 'goal_cost_weight': float (default 0.1)
            - 'self_congestion': float (default 0.5)
        T : float
            Simulation time horizon in seconds.
        Nt : int
            Number of discrete time steps.
        nu : float
            Agent diffusion / viscosity coefficient.
        thetaUM : float
            Picard under-relaxation parameter (0 < thetaUM <= 1).
        interaction_matrix : ndarray of shape (N, N), optional
            Cross-population strategic interaction weights W_inter.
            Positive entries penalize overlap (repulsion); negative entries attract.
        hjb_petsc_options : dict, optional
            PETSc SNES/KSP options for nonlinear HJB solves.
        fp_petsc_options : dict, optional
            PETSc KSP options for linear DG0 Fokker-Planck solves.
        """
        self.domain = domain
        self.comm = domain.comm
        self.T = T
        self.Nt = Nt
        self.dt = T / Nt
        self.nu = nu
        self.thetaUM = thetaUM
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

        # Allocate space-time trajectories and terminal conditions for each population
        x_coord = ufl.SpatialCoordinate(self.domain)
        self.pop_states = []

        for p_idx, pop_cfg in enumerate(populations):
            u_traj = [fem.Function(self.V) for _ in range(self.Nt + 1)]
            m_traj = [fem.Function(self.W) for _ in range(self.Nt + 1)]

            m0_func = pop_cfg["m0"]
            local_mass = fem.assemble_scalar(fem.form(m0_func * ufl.dx))
            initial_mass = self.comm.allreduce(local_mass, op=MPI.SUM)

            for density in m_traj:
                density.x.array[:] = m0_func.x.array[:]
                density.x.scatter_forward()

            # Build quadratic terminal cost to active 3D goals
            goals = pop_cfg.get("goals", [])
            w_T = pop_cfg.get("goal_cost_weight", 0.1)
            if goals:
                dist_terms = [
                    sum((x_coord[d] - g[d]) ** 2 for d in range(3))
                    for g in goals
                ]
                min_dist_expr = dist_terms[0]
                for dt_expr in dist_terms[1:]:
                    min_dist_expr = ufl.min_value(min_dist_expr, dt_expr)
                uT_expr = fem.Expression(w_T * min_dist_expr, self.V.element.interpolation_points)
            else:
                uT_expr = fem.Expression(ufl.as_ufl(0.0), self.V.element.interpolation_points)

            u_traj[self.Nt].interpolate(uT_expr)

            self.pop_states.append({
                "name": pop_cfg.get("name", f"pop_{p_idx}"),
                "m0": m0_func,
                "initial_mass": initial_mass,
                "self_congestion": pop_cfg.get("self_congestion", 0.5),
                "u_traj": u_traj,
                "m_traj": m_traj,
                "uT_expr": uT_expr,
            })

        # Build reusable UFL/PETSc solvers once (avoids recompilation per timestep)
        self._setup_cached_solvers()

    def _setup_cached_solvers(self):
        """Pre-compile variational forms and PETSc solver contexts."""
        # 1. Cached HJB NonlinearProblem
        self._hjb_u_curr = fem.Function(self.V)
        self._hjb_u_next = fem.Function(self.V)
        self._hjb_total_cong = fem.Function(self.W)
        v_hjb = ufl.TestFunction(self.V)

        hjb_residual = (
            (self._hjb_u_curr - self._hjb_u_next) / self.dt * v_hjb
            + self.nu * ufl.inner(ufl.grad(self._hjb_u_curr), ufl.grad(v_hjb))
            + 0.5 * ufl.inner(ufl.grad(self._hjb_u_curr), ufl.grad(self._hjb_u_curr)) * v_hjb
            - self._hjb_total_cong * v_hjb
        ) * ufl.dx

        self._hjb_problem = NonlinearProblem(
            hjb_residual,
            self._hjb_u_curr,
            petsc_options_prefix="mfg_hjb_",
            petsc_options=self.hjb_petsc_options,
        )

        # 2. Cached DG0 Upwind Fokker-Planck LinearProblem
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
            petsc_options_prefix="mfg_fp_",
            petsc_options=self.fp_petsc_options,
        )

    def _require_finite(self, func: fem.Function, label: str):
        local_ok = bool(np.isfinite(func.x.array).all())
        if not self.comm.allreduce(local_ok, op=MPI.LAND):
            raise FloatingPointError(f"{label} produced non-finite values.")

    def solve_backward_HJB_step(self, p_idx: int):
        """Solve backward HJB trajectory from t = T down to t = 0 for population p."""
        state = self.pop_states[p_idx]
        u_traj = state["u_traj"]
        u_traj[self.Nt].interpolate(state["uT_expr"])
        u_traj[self.Nt].x.scatter_forward()

        for n in range(self.Nt - 1, -1, -1):
            # Aggregate self congestion + inter-population interaction potentials
            self._hjb_total_cong.x.array[:] = (
                state["self_congestion"] * state["m_traj"][n + 1].x.array[:]
            )
            for q_idx in range(self.num_pops):
                if q_idx != p_idx and self.interaction_matrix[p_idx, q_idx] != 0.0:
                    self._hjb_total_cong.x.array[:] += (
                        self.interaction_matrix[p_idx, q_idx]
                        * self.pop_states[q_idx]["m_traj"][n + 1].x.array[:]
                    )
            self._hjb_total_cong.x.scatter_forward()

            self._hjb_u_next.x.array[:] = u_traj[n + 1].x.array[:]
            self._hjb_u_curr.x.array[:] = u_traj[n + 1].x.array[:]
            self._hjb_problem.solve()
            self._require_finite(self._hjb_u_curr, f"HJB (pop {p_idx}, step {n})")

            u_traj[n].x.array[:] = self._hjb_u_curr.x.array[:]
            u_traj[n].x.scatter_forward()

    def solve_forward_FP_step(self, p_idx: int) -> list[fem.Function]:
        """Solve forward KFP trajectory from t = 0 up to t = T for population p."""
        state = self.pop_states[p_idx]
        u_traj = state["u_traj"]
        m_new_traj = [fem.Function(self.W) for _ in range(self.Nt + 1)]
        m_new_traj[0].x.array[:] = state["m0"].x.array[:]
        m_new_traj[0].x.scatter_forward()

        for n in range(self.Nt):
            self._fp_m_prev.x.array[:] = m_new_traj[n].x.array[:]
            self._fp_u_curr.x.array[:] = u_traj[n + 1].x.array[:]
            m_next = self._fp_problem.solve()
            self._require_finite(m_next, f"Fokker-Planck (pop {p_idx}, step {n + 1})")

            m_new_traj[n + 1].x.array[:] = m_next.x.array[:]
            m_new_traj[n + 1].x.scatter_forward()

        return m_new_traj

    def run_picard_system(self, max_iters: int = 30, tolerance: float = 1e-4) -> bool:
        """Execute outer Picard fixed-point relaxation loop across all 3D populations."""
        if self.comm.rank == 0:
            print(f"Starting 3D FEniCSx MFG Picard System ({self.num_pops} population(s))...", flush=True)

        converged = False
        for it in range(1, max_iters + 1):
            t0 = time.time()
            rel_diffs = []

            for p_idx, state in enumerate(self.pop_states):
                self.solve_backward_HJB_step(p_idx)
                m_new_traj = self.solve_forward_FP_step(p_idx)

                # Space-time L2 relative trajectory residual
                diff_sq_local = 0.0
                dens_sq_local = 0.0
                for n in range(1, self.Nt + 1):
                    diff_sq_local += fem.assemble_scalar(
                        fem.form((m_new_traj[n] - state["m_traj"][n]) ** 2 * ufl.dx)
                    )
                    dens_sq_local += fem.assemble_scalar(
                        fem.form(m_new_traj[n] ** 2 * ufl.dx)
                    )
                diff_sq = self.comm.allreduce(diff_sq_local, op=MPI.SUM)
                dens_sq = self.comm.allreduce(dens_sq_local, op=MPI.SUM)
                rel_diff = np.sqrt(diff_sq / max(dens_sq, np.finfo(float).tiny))
                rel_diffs.append(rel_diff)

                # Picard under-relaxation update
                for n in range(1, self.Nt + 1):
                    state["m_traj"][n].x.array[:] = (
                        (1.0 - self.thetaUM) * state["m_traj"][n].x.array[:]
                        + self.thetaUM * m_new_traj[n].x.array[:]
                    )
                    state["m_traj"][n].x.scatter_forward()

            max_rel_diff = max(rel_diffs)
            if self.comm.rank == 0:
                print(
                    f"Iteration {it:02d}/{max_iters:02d} | "
                    f"Max Relative L2 Diff: {max_rel_diff:.6e} | "
                    f"Time: {time.time() - t0:.2f}s",
                    flush=True,
                )

            if max_rel_diff < tolerance:
                if self.comm.rank == 0:
                    print(f"[Success] 3D MFG system converged at iteration {it}!", flush=True)
                converged = True
                break

        return converged

    def export_vtx(self, output_dir: str | Path) -> None:
        """Export time-series density and value trajectories to ADIOS2 VTX (.bp) directories."""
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
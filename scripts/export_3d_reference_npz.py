"""
Export a 3D Mean Field Game Reference Trajectory `.npz` Snapshot.

Generates a compressed NumPy `.npz` archive containing `m_cell_traj`,
`u_cell_traj`, `neg_grad_traj`, and `dt` for direct numerical comparison in
`tests/test_3d_numerical_consistency.py` via the `MFG_REF_3D_NPZ`
environment variable.

Usage
-----
    pixi run python scripts/export_3d_reference_npz.py \
        --output results/reference_3d_baseline.npz

Then run the consistency test against that snapshot:
    MFG_REF_3D_NPZ=results/reference_3d_baseline.npz \
        pixi run pytest tests/test_3d_numerical_consistency.py -v
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from mfgames.fem_solver import MFGFEMSolver
from mfgames.geometry_3d import CSGDomain3D


def _cell_scalars_from_function(
    func: fem.Function,
    num_cells: int,
    V_space: fem.FunctionSpace,
    W_space: fem.FunctionSpace,
) -> np.ndarray:
    """
    Extract or interpolate a `dolfinx.fem.Function` onto per-cell `DG0` values.

    Parameters
    ----------
    func : dolfinx.fem.Function
        Scalar finite-element function to convert to per-cell values.
    num_cells : int
        Number of local tetrahedral cells (`size_local`) on the current rank.
    V_space : dolfinx.fem.FunctionSpace
        Continuous piecewise-linear `Lagrange` (`P1`) function space.
    W_space : dolfinx.fem.FunctionSpace
        Discontinuous piecewise-constant `DG0` function space.

    Returns
    -------
    values : ndarray of shape `(num_cells,)`
        Float64 array of cell-centered scalar values.
    """
    if func.function_space == W_space:
        return np.asarray(func.x.array.real[:num_cells], dtype=np.float64).copy()

    proj = fem.Function(W_space)
    if func.function_space == V_space:
        proj.interpolate(func)
    else:
        expr = fem.Expression(func, W_space.element.interpolation_points)
        proj.interpolate(expr)
    proj.x.scatter_forward()
    return np.asarray(proj.x.array.real[:num_cells], dtype=np.float64).copy()


def _cell_neg_grad_from_function(
    u_func: fem.Function,
    domain: Any,
    num_cells: int,
) -> np.ndarray:
    """
    Evaluate `-grad(u)` per tetrahedral cell using a 3-component `DG0` space.

    Parameters
    ----------
    u_func : dolfinx.fem.Function
        Value function `u` defined on the 3D tetrahedral mesh.
    domain : dolfinx.mesh.Mesh
        3D tetrahedral mesh (`tdim == 3`).
    num_cells : int
        Number of local tetrahedral cells (`size_local`).

    Returns
    -------
    neg_grad : ndarray of shape `(num_cells, 3)`
        Per-cell negative spatial gradient vectors `-grad(u)`.
    """
    if num_cells == 0:
        return np.zeros((0, 3), dtype=np.float64)

    W_vec = fem.functionspace(domain, ("DG", 0, (3,)))
    grad_func = fem.Function(W_vec)
    grad_expr = fem.Expression(-ufl.grad(u_func), W_vec.element.interpolation_points)
    grad_func.interpolate(grad_expr)
    grad_func.x.scatter_forward()

    raw = np.asarray(grad_func.x.array.real[: num_cells * 3], dtype=np.float64)
    return raw.reshape((num_cells, 3)).copy()


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for exporting the reference `.npz` snapshot.

    Returns
    -------
    args : argparse.Namespace
        Parsed CLI options.
    """
    parser = argparse.ArgumentParser(
        description="Export a 3D MFG reference trajectory archive (.npz)."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/reference_3d_baseline.npz",
        help="Destination path for the reference .npz file.",
    )
    parser.add_argument(
        "--T",
        type=float,
        default=2.0,
        help="Terminal time horizon T in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--Nt",
        type=int,
        default=20,
        help="Number of time intervals Nt (default: 20).",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=15,
        help="Maximum Picard fixed-point iterations (default: 15).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Relative space-time L2 convergence tolerance (default: 1e-4).",
    )
    return parser.parse_args()


def main() -> None:
    """
    Run the baseline 3D problem and save trajectory arrays to a `.npz` archive.
    """
    args = parse_args()
    comm = MPI.COMM_WORLD

    bounds = (60.0, 60.0, 30.0)
    obstacles = [(20.0, 20.0, 0.0, 30.0, 32.0, 22.0)]
    goal_pos = [48.0, 48.0, 15.0]
    nt = int(args.Nt)
    dt = float(args.T) / nt

    csg = CSGDomain3D(
        bounds=bounds,
        obstacles=obstacles,
        mesh_size_min=6.0,
        mesh_size_max=14.0,
        comm=comm,
    )
    domain = csg.build_mesh()

    W_space = fem.functionspace(domain, ("DG", 0))
    m0 = csg.build_gaussian_density(
        W_space, [(10.0, 10.0, 12.0, 4.5)], normalize_mass=True
    )

    populations = [
        {
            "name": "test_swarm",
            "m0": m0,
            "goal_configs": [{"type": "stationary", "position": goal_pos}],
            "running_cost_weight": 0.02,
            "terminal_cost_weight": 0.20,
            "saturated_goal_penalty": 0.0,
            "self_congestion": 0.25,
        }
    ]

    solver = MFGFEMSolver(
        domain=domain,
        populations=populations,
        T=float(args.T),
        Nt=nt,
        nu=0.4,
        thetaUM=0.3,
    )
    solver.run_picard_system(max_iters=int(args.max_iters), tolerance=float(args.tol))

    if comm.rank == 0:
        num_cells = domain.topology.index_map(domain.topology.dim).size_local
        pop_state = solver.pop_states[0]

        m_cell_traj = np.asarray(
            [
                _cell_scalars_from_function(f_m, num_cells, solver.V, solver.W)
                for f_m in pop_state["m_traj"]
            ],
            dtype=np.float64,
        )
        u_cell_traj = np.asarray(
            [
                _cell_scalars_from_function(f_u, num_cells, solver.V, solver.W)
                for f_u in pop_state["u_traj"]
            ],
            dtype=np.float64,
        )
        neg_grad_traj = np.asarray(
            [
                _cell_neg_grad_from_function(f_u, domain, num_cells)
                for f_u in pop_state["u_traj"]
            ],
            dtype=np.float64,
        )

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            m_cell_traj=m_cell_traj,
            u_cell_traj=u_cell_traj,
            neg_grad_traj=neg_grad_traj,
            dt=np.array(dt, dtype=np.float64),
        )
        print(f"Saved reference trajectory snapshot to '{out_path}' (shape={m_cell_traj.shape}).")

    comm.barrier()
    del solver
    del domain
    del csg
    gc.collect()
    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    main()

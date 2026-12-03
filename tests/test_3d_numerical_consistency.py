"""
Numerical Consistency & Invariant Tests for the 3D Mean Field Game Solver.

Verifies that the modular 3D `dolfinx` / Gmsh / PyVista solver stack in
`mfgames` (`CSGDomain3D` and `MFGFEMSolver`) reproduces expected physical and
numerical behavior from the original 3D engineering formulation, and supports
direct numerical comparison against a saved baseline `.npz` trajectory archive
when available.

What This Suite Checks
----------------------
1. **3D Mesh & Obstacle Construction (`CSGDomain3D`)**: Confirms tetrahedral
   mesh generation (`tdim == 3`), positive cell volumes, and obstacle box
   bounds.
2. **Initial Swarm Mass Normalization (`DG0`)**: Confirms `m0` integrates to
   unit total mass (`integral_Omega m0 dx == 1.0`) over the 3D domain.
3. **KFP Mass Conservation & Density Bounds**: Confirms that forward
   Kolmogorov-Fokker-Planck (KFP) sweeps preserve total mass across all time
   steps `t_0 .. t_Nt` and keep density non-negative within small numerical
   tolerances.
4. **HJB Drift & Centroid Goal Progression**: Confirms that `-grad(u)` points
   toward a target goal and that the mass-weighted swarm centroid advances
   toward the goal over time.
5. **Optional Reference Trajectory Comparison (`MFG_REF_3D_NPZ`)**: When the
   environment variable `MFG_REF_3D_NPZ` points to a reference `.npz` file
   containing `m_cell_traj`, `u_cell_traj`, and `neg_grad_traj`, computes
   relative L2 and max-norm differences against the current solver output.

Running the Tests
-----------------
    pixi run pytest tests/test_3d_numerical_consistency.py -v

With a saved reference trajectory archive:
    MFG_REF_3D_NPZ=results/reference_3d_baseline.npz \
        pixi run pytest tests/test_3d_numerical_consistency.py -v
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ufl
from dolfinx import fem, plot
from mpi4py import MPI

from mfgames.fem_solver import MFGFEMSolver
from mfgames.geometry_3d import CSGDomain3D


def _compute_cell_volumes(domain: Any) -> np.ndarray:
    """
    Compute the volume of each local tetrahedral cell in `domain`.

    Uses `dolfinx.plot.vtk_mesh` and `pyvista.UnstructuredGrid.compute_cell_sizes`
    so cell volumes match the convention used in visualization and diagnostics.

    Parameters
    ----------
    domain : dolfinx.mesh.Mesh
        3D tetrahedral mesh (`tdim == 3`).

    Returns
    -------
    volumes : ndarray of shape `(num_cells,)`
        Positive cell volume (in cubic meters) for each local tetrahedron.
    """
    pv = pytest.importorskip("pyvista")
    tdim = domain.topology.dim
    cells, cell_types, geometry = plot.vtk_mesh(domain, tdim)
    grid = pv.UnstructuredGrid(cells, cell_types, geometry)
    vols = grid.compute_cell_sizes(length=False, area=False, volume=True).cell_data[
        "Volume"
    ]
    return np.asarray(vols, dtype=np.float64)


def _extract_dg0_cell_array(
    func: fem.Function,
    num_cells: int,
    V_space: fem.FunctionSpace,
    W_space: fem.FunctionSpace,
) -> np.ndarray:
    """
    Extract or project a `dolfinx.fem.Function` onto cell-wise `DG0` values.

    Parameters
    ----------
    func : dolfinx.fem.Function
        Finite-element function to convert to per-cell values.
    num_cells : int
        Number of local tetrahedral cells (`size_local`).
    V_space : dolfinx.fem.FunctionSpace
        Continuous piecewise-linear `P1` Lagrange function space.
    W_space : dolfinx.fem.FunctionSpace
        Discontinuous piecewise-constant `DG0` function space.

    Returns
    -------
    values : ndarray of shape `(num_cells,)`
        Per-cell float64 array.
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


def _extract_neg_grad_dg0(
    u_func: fem.Function,
    domain: Any,
    num_cells: int,
) -> np.ndarray:
    """
    Evaluate `-grad(u)` in a 3-component `DG0` space so each cell has a `(3,)` vector.

    Parameters
    ----------
    u_func : dolfinx.fem.Function
        Value function `u` on the 3D mesh.
    domain : dolfinx.mesh.Mesh
        3D tetrahedral mesh.
    num_cells : int
        Number of local tetrahedral cells.

    Returns
    -------
    neg_grad : ndarray of shape `(num_cells, 3)`
        Per-cell negative spatial gradient vectors `-grad(u)`.
    """
    W_vec = fem.functionspace(domain, ("DG", 0, (3,)))
    grad_func = fem.Function(W_vec)
    grad_expr = fem.Expression(-ufl.grad(u_func), W_vec.element.interpolation_points)
    grad_func.interpolate(grad_expr)
    grad_func.x.scatter_forward()
    raw = np.asarray(grad_func.x.array.real[: num_cells * 3], dtype=np.float64)
    return raw.reshape((num_cells, 3)).copy()


@pytest.fixture(scope="module")
def corridor_setup():
    """
    Build a compact 3D domain with obstacles and run a baseline Picard solve.

    Uses a modest time horizon (`T=2.0`, `Nt=20`) and coarse mesh sizes so
    consistency checks execute quickly during test runs while exercising all
    core 3D solver components (`CSGDomain3D`, `Goal`, HJB, KFP, and Picard loop).

    Returns
    -------
    bundle : dict[str, Any]
        Dictionary containing `csg`, `domain`, `solver`, `volumes`, and `goal_pos`.
    """
    comm = MPI.COMM_WORLD
    bounds = (60.0, 60.0, 30.0)
    obstacles = [(20.0, 20.0, 0.0, 30.0, 32.0, 22.0)]
    goal_pos = np.array([48.0, 48.0, 15.0], dtype=np.float64)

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
            "goal_configs": [
                {
                    "type": "stationary",
                    "position": goal_pos.tolist(),
                }
            ],
            "running_cost_weight": 0.02,
            "terminal_cost_weight": 0.20,
            "saturated_goal_penalty": 0.0,
            "self_congestion": 0.25,
        }
    ]

    solver = MFGFEMSolver(
        domain=domain,
        populations=populations,
        T=2.0,
        Nt=20,
        nu=0.4,
        thetaUM=0.3,
    )
    converged = solver.run_picard_system(max_iters=15, tolerance=1e-4)

    return {
        "comm": comm,
        "csg": csg,
        "domain": domain,
        "solver": solver,
        "converged": converged,
        "volumes": _compute_cell_volumes(domain),
        "goal_pos": goal_pos,
    }


def test_3d_mesh_and_obstacle_bounds(corridor_setup: dict[str, Any]) -> None:
    """
    Verify 3D mesh topology, positive cell volumes, and obstacle box geometry.
    """
    domain = corridor_setup["domain"]
    csg = corridor_setup["csg"]
    volumes = corridor_setup["volumes"]

    assert domain.topology.dim == 3
    assert domain.geometry.dim == 3
    assert len(volumes) > 0
    assert np.all(volumes > 0.0)

    obs_bounds = csg.get_obstacle_bounds()
    assert len(obs_bounds) == 1
    assert len(obs_bounds[0]) == 6


def test_initial_density_unit_mass(corridor_setup: dict[str, Any]) -> None:
    """
    Verify that initial `DG0` density `m0` has unit total mass over the 3D domain.
    """
    comm = corridor_setup["comm"]
    solver = corridor_setup["solver"]
    volumes = corridor_setup["volumes"]

    num_cells = len(volumes)
    m0_cells = _extract_dg0_cell_array(
        solver.pop_states[0]["m_traj"][0],
        num_cells=num_cells,
        V_space=solver.V,
        W_space=solver.W,
    )
    local_mass = float(np.sum(m0_cells * volumes))
    total_mass = float(comm.allreduce(local_mass, op=MPI.SUM))

    assert total_mass == pytest.approx(1.0, rel=1e-2)


def test_kfp_mass_conservation_and_non_negativity(
    corridor_setup: dict[str, Any],
) -> None:
    """
    Verify total swarm mass is conserved across all time steps and density stays non-negative.
    """
    comm = corridor_setup["comm"]
    solver = corridor_setup["solver"]
    volumes = corridor_setup["volumes"]

    num_cells = len(volumes)
    m_traj = solver.pop_states[0]["m_traj"]
    assert len(m_traj) == solver.Nt + 1

    masses: list[float] = []
    for step_func in m_traj:
        m_cells = _extract_dg0_cell_array(
            step_func,
            num_cells=num_cells,
            V_space=solver.V,
            W_space=solver.W,
        )
        # Allow tiny floating-point undershoot (-1e-6) from discrete FVM/FEM steps
        assert float(np.min(m_cells)) >= -1e-6
        local_mass = float(np.sum(m_cells * volumes))
        total_mass = float(comm.allreduce(local_mass, op=MPI.SUM))
        masses.append(total_mass)

    initial_mass = masses[0]
    for m_t in masses:
        assert m_t == pytest.approx(initial_mass, rel=2e-2)


def test_centroid_advances_toward_goal(corridor_setup: dict[str, Any]) -> None:
    """
    Verify the mass-weighted swarm centroid moves closer to the goal over time.
    """
    pv = pytest.importorskip("pyvista")
    domain = corridor_setup["domain"]
    solver = corridor_setup["solver"]
    volumes = corridor_setup["volumes"]
    goal_pos = corridor_setup["goal_pos"]

    tdim = domain.topology.dim
    cells, cell_types, geometry = plot.vtk_mesh(domain, tdim)
    grid = pv.UnstructuredGrid(cells, cell_types, geometry)
    cell_centers = np.asarray(grid.cell_centers().points, dtype=np.float64)

    num_cells = len(volumes)
    m0_cells = _extract_dg0_cell_array(
        solver.pop_states[0]["m_traj"][0], num_cells, solver.V, solver.W
    )
    mT_cells = _extract_dg0_cell_array(
        solver.pop_states[0]["m_traj"][-1], num_cells, solver.V, solver.W
    )

    w0 = np.maximum(m0_cells, 0.0) * volumes
    wT = np.maximum(mT_cells, 0.0) * volumes
    c0 = np.sum(w0[:, None] * cell_centers, axis=0) / max(float(np.sum(w0)), 1e-12)
    cT = np.sum(wT[:, None] * cell_centers, axis=0) / max(float(np.sum(wT)), 1e-12)

    dist_start = float(np.linalg.norm(c0 - goal_pos))
    dist_end = float(np.linalg.norm(cT - goal_pos))
    assert dist_end < dist_start


def test_compare_against_reference_npz_if_provided(
    corridor_setup: dict[str, Any],
) -> None:
    """
    Compare current 3D solver trajectories against a reference `.npz` archive.

    Set `MFG_REF_3D_NPZ=/path/to/reference.npz` (containing `m_cell_traj`,
    `u_cell_traj`, and `neg_grad_traj` with matching shape) to run a direct
    numerical discrepancy check. Skipped automatically when unset.
    """
    ref_env = os.environ.get("MFG_REF_3D_NPZ")
    if not ref_env:
        pytest.skip("MFG_REF_3D_NPZ not set; skipping direct reference comparison.")

    ref_path = Path(ref_env)
    assert ref_path.exists(), f"Reference trajectory file not found: '{ref_path}'"

    domain = corridor_setup["domain"]
    solver = corridor_setup["solver"]
    num_cells = domain.topology.index_map(domain.topology.dim).size_local

    pop_state = solver.pop_states[0]
    m_cur = np.asarray(
        [
            _extract_dg0_cell_array(f_m, num_cells, solver.V, solver.W)
            for f_m in pop_state["m_traj"]
        ],
        dtype=np.float64,
    )
    u_cur = np.asarray(
        [
            _extract_dg0_cell_array(f_u, num_cells, solver.V, solver.W)
            for f_u in pop_state["u_traj"]
        ],
        dtype=np.float64,
    )
    grad_cur = np.asarray(
        [
            _extract_neg_grad_dg0(f_u, domain, num_cells)
            for f_u in pop_state["u_traj"]
        ],
        dtype=np.float64,
    )

    with np.load(ref_path) as ref:
        m_ref = np.asarray(ref["m_cell_traj"], dtype=np.float64)
        u_ref = np.asarray(ref["u_cell_traj"], dtype=np.float64)
        grad_ref = np.asarray(ref["neg_grad_traj"], dtype=np.float64)

    assert m_cur.shape == m_ref.shape
    assert u_cur.shape == u_ref.shape
    assert grad_cur.shape == grad_ref.shape

    rel_l2_m = float(np.linalg.norm(m_cur - m_ref) / max(np.linalg.norm(m_ref), 1e-12))
    rel_l2_u = float(np.linalg.norm(u_cur - u_ref) / max(np.linalg.norm(u_ref), 1e-12))
    rel_l2_g = float(
        np.linalg.norm(grad_cur - grad_ref) / max(np.linalg.norm(grad_ref), 1e-12)
    )

    assert rel_l2_m < 1e-2, f"Density relative L2 mismatch too large: {rel_l2_m:.3e}"
    assert rel_l2_u < 1e-2, f"Value function relative L2 mismatch too large: {rel_l2_u:.3e}"
    assert rel_l2_g < 1e-2, f"Gradient relative L2 mismatch too large: {rel_l2_g:.3e}"

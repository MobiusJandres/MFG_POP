"""
Multi-Population 3D Urban Skybridge Transit Simulation.

Demonstrates the 3D `dolfinx` / Gmsh / PyVista Mean Field Game (MFG) solver
stack in `mfgames` using a neutral urban mobility scenario:
1. Two coupled populations (`commuter_pods` and `service_vehicles`) governed by
   self-congestion and a cross-population interaction matrix `W_inter`.
2. Capacity-limited 3D destination hubs with saturation tracking, saturated-hub
   repulsion costs, and post-saturation position freezing (`Goal` with `ndim=3`).
3. A dynamic 3D moving target (`evader` kinematics in `Goal`) that shifts away
   from nearby density while navigating a multi-building canyon.
4. ADIOS2 VTX (`.bp`) trajectory export, PyVista 3D slice rendering, and
   optional `.npz` + `.mp4` post-processing via `mfgames.video_3d`.

Usage
-----
    pixi run python examples/run_3d_skybridge_transit.py
    pixi run python examples/run_3d_skybridge_transit.py --make-video --video-stride 2
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from dolfinx import fem
from mpi4py import MPI

from mfgames.fem_solver import MFGFEMSolver
from mfgames.geometry_3d import CSGDomain3D
from mfgames.plotting_3d import MFGPlotter3D
from mfgames.video_3d import (
    _compute_gradient_vectors_on_cells,
    _extract_cell_values,
    render_3d_video_from_vtx,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional console progress bar
    tqdm = None


def configure_logging(rank: int, quiet: bool = False) -> logging.Logger:
    """
    Configure rank-aware console logging so only MPI rank 0 emits messages.

    Parameters
    ----------
    rank : int
        MPI rank of the calling process (`MPI.COMM_WORLD.rank`).
    quiet : bool, default=False
        If True, suppresses INFO messages and logs only warnings and errors.

    Returns
    -------
    logger : logging.Logger
        Configured logger instance for the scenario runner.
    """
    logger = logging.getLogger("mfgames.skybridge_3d")
    logger.handlers.clear()
    logger.propagate = False

    if rank != 0:
        logger.setLevel(logging.CRITICAL)
        return logger

    level = logging.WARNING if quiet else logging.INFO
    logger.setLevel(level)

    handler = logging.StreamHandler()
    handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def parse_args() -> argparse.Namespace:
    """
    Parse command-line options for the 3D urban skybridge transit scenario.

    Returns
    -------
    args : argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Run multi-population 3D urban skybridge transit MFG simulation."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mfg_3d_skybridge_transit.yml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--slice-z",
        type=float,
        default=18.0,
        help="Elevation z (meters) for horizontal PyVista slice rendering.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        default=False,
        help="Skip off-screen PyVista PNG slice rendering.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress INFO log messages and progress bars.",
    )
    parser.add_argument(
        "--make-video",
        action="store_true",
        default=None,
        help="Save trajectory_data.npz and render an animation via mfgames.video_3d.",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=15,
        help="Video playback frame rate in frames per second.",
    )
    parser.add_argument(
        "--video-stride",
        type=int,
        default=2,
        help="Frame stride when rendering video (1 = every step, 2 = every 2nd step).",
    )
    return parser.parse_args()


def build_progress_tracker(
    max_iters: int,
    num_pops: int,
    nt: int,
    tolerance: float,
    logger: logging.Logger,
    enabled: bool = True,
) -> tuple[Any, Any, Any]:
    """
    Build outer Picard and inner PDE step `tqdm` progress bars with a logging fallback.

    Parameters
    ----------
    max_iters : int
        Maximum number of outer Picard iterations.
    num_pops : int
        Number of coupled populations (`2` in this scenario).
    nt : int
        Number of discrete time intervals (`Nt`).
    tolerance : float
        Relative space-time L2 convergence threshold.
    logger : logging.Logger
        Fallback logger when `tqdm` is unavailable or `enabled=False`.
    enabled : bool, default=True
        Whether interactive progress bars are displayed.

    Returns
    -------
    outer_bar : tqdm or None
        Outer iteration progress bar.
    inner_bar : tqdm or None
        Inner HJB/KFP step progress bar.
    callback : callable
        Progress callback passed to `MFGFEMSolver.run_picard_system`.
    """
    steps_per_iter = 2 * max(num_pops, 1) * nt
    use_tqdm = bool(enabled and tqdm is not None)

    outer_bar = (
        tqdm(
            total=max_iters,
            desc="Picard Loop",
            unit="iter",
            position=0,
            leave=True,
            dynamic_ncols=True,
        )
        if use_tqdm
        else None
    )
    inner_bar = (
        tqdm(
            total=steps_per_iter,
            desc="HJB / KFP Steps",
            unit="step",
            position=1,
            leave=False,
            dynamic_ncols=True,
        )
        if use_tqdm
        else None
    )
    state = {"current_iter": 0}

    def _on_progress(event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "step":
            it = int(event["iteration"])
            if inner_bar is not None:
                if state["current_iter"] != it:
                    state["current_iter"] = it
                    inner_bar.reset(total=steps_per_iter)
                inner_bar.set_description(
                    f"Iter {it:02d}/{max_iters:02d} [{event['pop_name']}:{event['phase']}]"
                )
                inner_bar.update(1)
        elif kind == "iteration":
            it = int(event["iteration"])
            rel_diff = float(event["rel_diff"])
            elapsed = float(event["elapsed"])
            converged = bool(event["converged"])
            if outer_bar is not None:
                outer_bar.update(1)
                outer_bar.set_postfix(
                    rel_L2=f"{rel_diff:.2e}",
                    tol=f"{tolerance:.1e}",
                    dt=f"{elapsed:.1f}s",
                )
                if converged:
                    outer_bar.set_description("Picard Loop (Converged)")
            else:
                logger.info(
                    "Iter %02d/%02d | Rel L2: %.6e | Elapsed: %.2fs",
                    it,
                    max_iters,
                    rel_diff,
                    elapsed,
                )

    return outer_bar, inner_bar, _on_progress


def _save_population_trajectory_npz(
    npz_path: Path,
    solver: MFGFEMSolver,
    domain: Any,
    dt: float,
    pop_idx: int = 0,
) -> Path:
    """
    Save cell-wise density, value function, `-grad(u)`, and goal telemetry to `.npz`.

    Parameters
    ----------
    npz_path : Path
        Output `.npz` file path.
    solver : MFGFEMSolver
        Solved 3D MFG solver instance.
    domain : dolfinx.mesh.Mesh
        3D tetrahedral mesh.
    dt : float
        Time step duration in seconds.
    pop_idx : int, default=0
        Index of the population to serialize into `.npz`.

    Returns
    -------
    npz_path : Path
        Saved `.npz` archive path.
    """
    pop_state = solver.pop_states[pop_idx]
    num_cells = domain.topology.index_map(domain.topology.dim).size_local

    m_cell_traj = np.asarray(
        [
            _extract_cell_values(f_m, num_cells, domain, solver.V, solver.W)
            for f_m in pop_state["m_traj"]
        ],
        dtype=np.float64,
    )
    u_cell_traj = np.asarray(
        [
            _extract_cell_values(f_u, num_cells, domain, solver.V, solver.W)
            for f_u in pop_state["u_traj"]
        ],
        dtype=np.float64,
    )
    neg_grad_traj = np.asarray(
        [
            _compute_gradient_vectors_on_cells(f_u, domain, solver.V)
            for f_u in pop_state["u_traj"]
        ],
        dtype=np.float64,
    )

    payload: dict[str, Any] = {
        "m_cell_traj": m_cell_traj,
        "u_cell_traj": u_cell_traj,
        "neg_grad_traj": neg_grad_traj,
        "dt": np.array(float(dt), dtype=np.float64),
    }

    goal_mgr = pop_state.get("goal")
    if goal_mgr is not None and goal_mgr.Y_trajectories is not None:
        payload["goal_trajectories"] = np.asarray(
            goal_mgr.Y_trajectories, dtype=np.float64
        )
        payload["goal_saturated"] = np.asarray(goal_mgr.is_saturated, dtype=bool)

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **payload)
    return npz_path


def main() -> None:
    """
    Run the two-population 3D urban skybridge transit simulation.
    """
    args = parse_args()
    comm = MPI.COMM_WORLD
    logger = configure_logging(rank=comm.rank, quiet=args.quiet)
    wall_start = time.time()

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: '{config_path}'")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["results_dir"]) / cfg["exp_name"] / cfg["run_name"]
    if comm.rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()

    # 1. Build 3D tetrahedral mesh with six urban building obstacles
    t_mesh = time.time()
    bounds = tuple(float(v) for v in cfg["bounds"])
    obstacles = [tuple(float(v) for v in obs) for obs in cfg.get("obstacles", [])]
    csg = CSGDomain3D(
        bounds=bounds,
        obstacles=obstacles,
        mesh_size_min=float(cfg.get("mesh_size_min", 3.5)),
        mesh_size_max=float(cfg.get("mesh_size_max", 11.0)),
        comm=comm,
    )
    domain = csg.build_mesh(save_msh_path=out_dir / "skybridge_transit.msh")
    total_cells = comm.allreduce(
        domain.topology.index_map(domain.topology.dim).size_local, op=MPI.SUM
    )
    logger.info(
        "Built 3D transit mesh in %.2fs (%d tetrahedra across %d rank(s)).",
        time.time() - t_mesh,
        total_cells,
        comm.size,
    )

    # 2. Initialize normalized DG0 initial densities for both populations
    W_space = fem.functionspace(domain, ("DG", 0))
    pop0_blobs = [tuple(float(v) for v in b[:4]) for b in cfg["pop0_start_blobs"]]
    pop1_blobs = [tuple(float(v) for v in b[:4]) for b in cfg["pop1_start_blobs"]]

    m0_pop0 = csg.build_gaussian_density(W_space, pop0_blobs, normalize_mass=True)
    m0_pop1 = csg.build_gaussian_density(W_space, pop1_blobs, normalize_mass=True)

    pop0_goals = cfg.get("pop0_goal_configs", [])
    pop1_goals = cfg.get("pop1_goal_configs", [])

    populations = [
        {
            "name": "commuter_pods",
            "m0": m0_pop0,
            "goal_configs": pop0_goals,
            "running_cost_weight": float(cfg.get("pop0_running_cost_weight", 0.05)),
            "terminal_cost_weight": float(cfg.get("pop0_terminal_cost_weight", 0.25)),
            "saturated_goal_penalty": float(cfg.get("pop0_saturated_goal_penalty", 2.0)),
            "self_congestion": float(cfg.get("pop0_self_congestion", 0.65)),
        },
        {
            "name": "service_vehicles",
            "m0": m0_pop1,
            "goal_configs": pop1_goals,
            "running_cost_weight": float(cfg.get("pop1_running_cost_weight", 0.08)),
            "terminal_cost_weight": float(cfg.get("pop1_terminal_cost_weight", 0.20)),
            "saturated_goal_penalty": float(cfg.get("pop1_saturated_goal_penalty", 0.0)),
            "self_congestion": float(cfg.get("pop1_self_congestion", 0.35)),
        },
    ]

    interaction_matrix = np.asarray(
        cfg.get("interaction_matrix", [[0.0, 1.2], [0.6, 0.0]]),
        dtype=np.float64,
    )
    max_iters = int(cfg.get("max_iters", 35))
    tolerance = float(cfg.get("tolerance", 1e-4))
    nt = int(cfg["Nt"])
    dt = float(cfg["T"]) / nt

    # 3. Compile cached HJB/KFP solvers and run coupled Picard loop
    solver = MFGFEMSolver(
        domain=domain,
        populations=populations,
        T=float(cfg["T"]),
        Nt=nt,
        nu=float(cfg.get("nu", 0.65)),
        thetaUM=float(cfg.get("relaxation_theta", 0.25)),
        interaction_matrix=interaction_matrix,
        shared_capacity_goals=bool(cfg.get("shared_capacity_goals", False)),
    )

    outer_bar, inner_bar, progress_cb = build_progress_tracker(
        max_iters=max_iters,
        num_pops=len(populations),
        nt=nt,
        tolerance=tolerance,
        logger=logger,
        enabled=(not args.quiet),
    )
    try:
        converged = solver.run_picard_system(
            max_iters=max_iters,
            tolerance=tolerance,
            progress_callback=progress_cb,
        )
    finally:
        if inner_bar is not None:
            inner_bar.close()
        if outer_bar is not None:
            outer_bar.close()

    logger.info("Picard solver finished (converged=%s).", converged)

    # Log hub capacity saturation summary for population 0
    goal_mgr_0 = solver.pop_states[0].get("goal")
    if goal_mgr_0 is not None and goal_mgr_0.has_capacity_limits:
        for g_idx in range(goal_mgr_0.num_goals):
            sat_step = int(goal_mgr_0.saturation_steps[g_idx])
            sat_str = (
                f"step {sat_step} (t={sat_step * dt:.2f}s)"
                if sat_step <= nt
                else "not saturated"
            )
            logger.info("Pop 0 Hub %d capacity status: %s", g_idx, sat_str)

    # 4. Export VTX (.bp) files and render final PyVista slice for population 0
    solver.export_vtx(out_dir)

    start_xyz_0 = (pop0_blobs[0][0], pop0_blobs[0][1], pop0_blobs[0][2])
    goal_xyz_0 = (
        tuple(float(v) for v in pop0_goals[0]["position"])
        if pop0_goals
        else None
    )

    plotter: MFGPlotter3D | None = None
    if comm.size == 1 and not args.no_plot:
        plotter = MFGPlotter3D(csg, solver, pop_idx=0)
        centroids = plotter.compute_centroids()
        logger.info(
            "Pop 0 centroid: (%.2f, %.2f, %.2f) -> (%.2f, %.2f, %.2f)",
            centroids[0, 0],
            centroids[0, 1],
            centroids[0, 2],
            centroids[-1, 0],
            centroids[-1, 1],
            centroids[-1, 2],
        )
        slice_path = out_dir / f"pop0_slice_z{int(round(args.slice_z))}.png"
        plotter.render_slice_png(
            output_file=slice_path,
            frame=-1,
            slice_z=args.slice_z,
            field="density",
            start_pos=start_xyz_0,
            goal_pos=goal_xyz_0,
        )
        logger.info("Saved slice visualization to '%s'.", slice_path)

    # 5. Optional trajectory archive (.npz) and video rendering
    make_video = (
        args.make_video
        if args.make_video is not None
        else bool(cfg.get("make_video", False))
    )
    if comm.size == 1 and make_video:
        npz_path = out_dir / "trajectory_data.npz"
        _save_population_trajectory_npz(
            npz_path=npz_path,
            solver=solver,
            domain=domain,
            dt=dt,
            pop_idx=0,
        )
        video_path = out_dir / "skybridge_transit_pop0.mp4"
        render_3d_video_from_vtx(
            csg_domain=csg,
            domain=domain,
            density_bp_path=out_dir / "commuter_pods_swarm_density.bp",
            value_bp_path=out_dir / "commuter_pods_value_function.bp",
            output_file=video_path,
            dt=dt,
            slice_z=args.slice_z,
            field="density",
            fps=args.video_fps,
            stride=args.video_stride,
            start_pos=start_xyz_0,
            goal_pos=goal_xyz_0,
            show_centroids=True,
            trajectory_npz_path=npz_path,
        )
        logger.info("Saved 3D animation to '%s'.", video_path)

    logger.info("Scenario completed in %.2fs total.", time.time() - wall_start)

    del plotter
    del solver
    del domain
    del csg
    gc.collect()
    sys.stdout.flush()
    sys.stderr.flush()

    if os.environ.get("MFG_FORCE_OS_EXIT", "0") == "1":
        os._exit(0)


if __name__ == "__main__":
    main()

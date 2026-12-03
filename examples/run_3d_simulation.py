"""
3D Urban Skyscraper Swarm Mean Field Game Runner.

This entry-point script executes an end-to-end 3D Mean Field Game (MFG) simulation
over an unstructured tetrahedral mesh with solid urban skyscraper obstacles.

Pipeline Stages
---------------
1. **Configuration Loading**: Parses YAML simulation settings (domain geometry,
   obstacle boxes, physical diffusion/congestion weights, Picard solver tolerances,
   and 3D dynamic/capacity-limited goal definitions).
2. **3D Mesh Construction**: Builds a volumetric tetrahedral mesh via Gmsh's
   OpenCASCADE kernel (`CSGDomain3D`) and partitions it across MPI ranks in
   FEniCSx (`dolfinx`).
3. **Initial Density Synthesis**: Constructs a normalized 3D Gaussian swarm
   density distribution in the piecewise-constant `DG0` function space.
4. **Coupled HJB-KFP Picard Solve**: Runs `MFGFEMSolver.run_picard_system` with
   live `tqdm` progress bars tracking outer Picard iterations, inner backward
   Hamilton-Jacobi-Bellman (HJB) sweeps, and forward Kolmogorov-Fokker-Planck
   (KFP) sweeps, alongside real-time space-time $L^2$ residual telemetry.
5. **Scientific Output & Visualization**: Exports time-series trajectories to
   ADIOS2 VTX (`.bp`) archives for ParaView and renders a PyVista 3D slice PNG
   with velocity vector glyphs, obstacle wireframes, goal markers, and center-
   of-mass trajectories.

Usage
-----
Run with default configuration:
    pixi run python examples/run_3d_simulation.py

Run with a custom configuration file or disable off-screen PyVista rendering:
    pixi run python examples/run_3d_simulation.py --config configs/mfg_3d_skyscrapers.yml --no-plot
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any
import os, sys, warnings

import numpy as np
import yaml
from dolfinx import fem
from mpi4py import MPI

from mfgames.fem_solver import MFGFEMSolver
from mfgames.geometry_3d import CSGDomain3D
from mfgames.plotting_3d import MFGPlotter3D

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional console progress bar
    tqdm = None


def configure_logging(rank: int, quiet: bool = False) -> logging.Logger:
    """
    Configure rank-aware console logging for serial and MPI executions.

    Only MPI rank 0 emits INFO/WARNING messages so multi-rank runs do not
    interleave duplicate log lines.

    Parameters
    ----------
    rank : int
        MPI rank of the calling process (`MPI.COMM_WORLD.rank`).
    quiet : bool, default=False
        If True, suppresses INFO messages and logs only warnings and errors.

    Returns
    -------
    logger : logging.Logger
        Configured logger instance for the 3D simulation runner.
    """
    logger = logging.getLogger("mfgames.run_3d")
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
    Parse command-line arguments for the 3D FEniCSx simulation runner.

    Returns
    -------
    args : argparse.Namespace
        Parsed CLI arguments containing `config`, `slice_z`, `no_plot`, and `quiet`.
    """
    parser = argparse.ArgumentParser(
        description="Run 3D FEniCSx Mean Field Game simulation with live progress tracking."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mfg_3d_skyscrapers.yml",
        help="Path to YAML configuration file (default: configs/mfg_3d_skyscrapers.yml).",
    )
    parser.add_argument(
        "--slice-z",
        type=float,
        default=15.0,
        help="Elevation z (meters) for the rendered PyVista horizontal slice (default: 15.0).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        default=False,
        help="Skip off-screen PyVista PNG rendering (VTX .bp files are still exported).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress INFO log messages and progress bars.",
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
    Create nested `tqdm` progress bars (or logging fallback) for the Picard solve.

    Constructs:
    - An outer progress bar over Picard fixed-point iterations (`1 .. max_iters`),
      updating its postfix with the current relative space-time $L^2$ residual and
      target convergence tolerance.
    - An inner progress bar over backward HJB and forward KFP time steps
      (`2 * num_pops * Nt` total PDE solves per outer iteration).

    Parameters
    ----------
    max_iters : int
        Maximum number of outer Picard iterations.
    num_pops : int
        Number of coupled populations in the simulation.
    nt : int
        Number of discrete time intervals (`Nt`).
    tolerance : float
        Target relative $L^2$ convergence tolerance displayed in the status bar.
    logger : logging.Logger
        Logger used when `tqdm` is unavailable or `enabled=False`.
    enabled : bool, default=True
        Whether interactive progress bars should be displayed.

    Returns
    -------
    outer_bar : tqdm or None
        Outer Picard iteration progress bar handle.
    inner_bar : tqdm or None
        Inner PDE time-stepping progress bar handle.
    callback : callable
        Callback function matching `MFGFEMSolver.run_picard_system(progress_callback=...)`.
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
                    "Iteration %02d/%02d | Rel L2 Diff: %.6e (tol=%.1e) | Time: %.2fs",
                    it,
                    max_iters,
                    rel_diff,
                    tolerance,
                    elapsed,
                )

    return outer_bar, inner_bar, _on_progress


def main() -> None:
    """
    Execute the complete 3D FEniCSx Mean Field Game workflow.

    Reads the YAML configuration, builds the 3D tetrahedral mesh, initializes
    the `DG0` crowd density, executes the coupled HJB-KFP Picard solver with
    live progress reporting, exports VTX trajectories, and renders diagnostic
    visualizations.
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

    logger.info("Loaded configuration from '%s'", config_path)
    logger.info("Output directory: '%s'", out_dir)

    # -------------------------------------------------------------------------
    # Stage 1: Build 3D Tetrahedral Mesh with Urban Skyscraper Obstacles
    # -------------------------------------------------------------------------
    t_mesh = time.time()
    bounds = tuple(float(v) for v in cfg["bounds"])
    obstacles = [tuple(float(v) for v in obs) for obs in cfg.get("obstacles", [])]
    logger.info(
        "Building 3D CSG domain %s m with %d obstacle(s) (h in [%.1f, %.1f] m)...",
        bounds,
        len(obstacles),
        cfg.get("mesh_size_min", 3.0),
        cfg.get("mesh_size_max", 10.0),
    )

    csg = CSGDomain3D(
        bounds=bounds,
        obstacles=obstacles,
        mesh_size_min=cfg.get("mesh_size_min", 3.0),
        mesh_size_max=cfg.get("mesh_size_max", 10.0),
        comm=comm,
    )
    domain = csg.build_mesh(save_msh_path=out_dir / "skyscraper_domain.msh")

    tdim = domain.topology.dim
    local_cells = domain.topology.index_map(tdim).size_local
    total_cells = comm.allreduce(local_cells, op=MPI.SUM)
    local_verts = domain.topology.index_map(0).size_local
    total_verts = comm.allreduce(local_verts, op=MPI.SUM)
    logger.info(
        "3D mesh ready in %.2fs (%d tetrahedra, %d vertices across %d MPI rank(s)).",
        time.time() - t_mesh,
        total_cells,
        total_verts,
        comm.size,
    )

    # -------------------------------------------------------------------------
    # Stage 2: Initialize DG0 Density Field & Population Configurations
    # -------------------------------------------------------------------------
    W_space = fem.functionspace(domain, ("DG", 0))
    start_blob = tuple(float(v) for v in cfg["start_blob"])
    m0 = csg.build_gaussian_density(W_space, [start_blob], normalize_mass=True)
    logger.info(
        "Initialized unit-mass 3D Gaussian swarm at (%.1f, %.1f, %.1f) with sigma=%.1f m.",
        start_blob[0],
        start_blob[1],
        start_blob[2],
        start_blob[3],
    )

    goal_configs = cfg.get("goal_configs", [])
    populations = [
        {
            "name": "aerial_swarm",
            "m0": m0,
            "goal_configs": goal_configs,
            "running_cost_weight": cfg.get("running_cost_weight", 0.0),
            "terminal_cost_weight": cfg.get("terminal_cost_weight", 0.1),
            "saturated_goal_penalty": cfg.get("saturated_goal_penalty", 0.0),
            "self_congestion": cfg.get("self_congestion", 0.5),
        }
    ]

    # -------------------------------------------------------------------------
    # Stage 3: Compile Cached FEM/FVM Forms & Run Picard Coupling Loop
    # -------------------------------------------------------------------------
    t_compile = time.time()
    max_iters = int(cfg.get("max_iters", 30))
    tolerance = float(cfg.get("tolerance", 1e-4))
    nt = int(cfg["Nt"])

    logger.info(
        "Compiling UFL/PETSc forms (T=%.1fs, Nt=%d, dt=%.3fs, nu=%.3f, theta=%.2f)...",
        float(cfg["T"]),
        nt,
        float(cfg["T"]) / nt,
        float(cfg.get("nu", 0.5)),
        float(cfg.get("relaxation_theta", 0.3)),
    )
    solver = MFGFEMSolver(
        domain=domain,
        populations=populations,
        T=cfg["T"],
        Nt=nt,
        nu=cfg.get("nu", 0.5),
        thetaUM=cfg.get("relaxation_theta", 0.3),
    )
    logger.info("PETSc HJB/KFP solvers compiled in %.2fs.", time.time() - t_compile)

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

    if converged:
        logger.info("Picard fixed-point system converged within tolerance %.1e.", tolerance)
    else:
        logger.warning(
            "Picard loop reached max_iters=%d before hitting tolerance %.1e.",
            max_iters,
            tolerance,
        )

    # -------------------------------------------------------------------------
    # Stage 4: Export VTX (.bp) Trajectories & Render 3D Diagnostics
    # -------------------------------------------------------------------------
    t_export = time.time()
    logger.info("Exporting time-series VTX (.bp) trajectories for ParaView...")
    solver.export_vtx(out_dir)
    logger.info("Exported VTX archives in %.2fs.", time.time() - t_export)

    if comm.size == 1 and not args.no_plot:
        t_plot = time.time()
        plotter = MFGPlotter3D(csg, solver)
        centroids = plotter.compute_centroids()
        start_xyz = (start_blob[0], start_blob[1], start_blob[2])
        goal_xyz = (
            tuple(float(v) for v in goal_configs[0]["position"])
            if goal_configs
            else None
        )

        logger.info(
            "Swarm centroid trajectory: (%.2f, %.2f, %.2f) -> (%.2f, %.2f, %.2f)",
            centroids[0, 0],
            centroids[0, 1],
            centroids[0, 2],
            centroids[-1, 0],
            centroids[-1, 1],
            centroids[-1, 2],
        )

        slice_path = out_dir / f"final_slice_z{int(round(args.slice_z))}.png"
        plotter.render_slice_png(
            output_file=slice_path,
            frame=-1,
            slice_z=args.slice_z,
            field="density",
            start_pos=start_xyz,
            goal_pos=goal_xyz,
        )
        logger.info("Saved 3D PyVista slice image to '%s' (%.2fs).", slice_path, time.time() - t_plot)
    elif comm.size > 1:
        logger.info("MPI run detected (%d ranks): skipped serial PyVista rendering.", comm.size)

    logger.info("3D simulation completed in %.2fs total.", time.time() - wall_start)
    
    del plotter
    del solver
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(0)
    # os._exit(0)


if __name__ == "__main__":
    main()
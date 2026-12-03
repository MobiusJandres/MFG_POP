"""
Thin CLI Wrapper for Generating 3D MFG Videos from Saved VTX Trajectories.

Delegates all rendering logic to `mfgames.video_3d.render_3d_video_from_vtx` so
downstream projects can import `mfgames.video_3d` directly while users can also
invoke video post-processing from the command line.

Usage
-----
    pixi run python examples/render_3d_video.py \
        --config configs/mfg_3d_skyscrapers.yml \
        --output results/3d_skyscraper_swarm/dynamic_3d_evader_capacity/swarm_evolution.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from mpi4py import MPI

from mfgames.geometry_3d import CSGDomain3D
from mfgames.video_3d import render_3d_video_from_vtx


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for rendering a 3D video from `.bp` files.

    Returns
    -------
    args : argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Render an off-screen 3D animation from saved VTX (.bp) MFG trajectories."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mfg_3d_skyscrapers.yml",
        help="Path to YAML simulation configuration file.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Directory containing exported mfg_swarm_density.bp and mfg_value_function.bp "
        "(defaults to <results_dir>/<exp_name>/<run_name> from config).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output video path (.mp4 or .gif; defaults to <run_dir>/swarm_evolution.mp4).",
    )
    parser.add_argument(
        "--slice-z",
        type=float,
        default=15.0,
        help="Elevation z (meters) for the 3D horizontal cross-section slice.",
    )
    parser.add_argument(
        "--field",
        type=str,
        default="density",
        choices=["density", "value_function"],
        help="Scalar field to color on the slice.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Frames per second in the output video.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Frame step stride (e.g., 2 renders every 2nd time step).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=5,
        help="Output video quality (0-10).",
    )
    return parser.parse_args()


def main() -> None:
    """
    Load configuration and `.bp` trajectory archives, then render the video.
    """
    args = parse_args()
    comm = MPI.COMM_WORLD

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_dir = (
        Path(args.run_dir)
        if args.run_dir is not None
        else Path(cfg["results_dir"]) / cfg["exp_name"] / cfg["run_name"]
    )
    out_video = (
        Path(args.output)
        if args.output is not None
        else run_dir / "swarm_evolution.mp4"
    )

    bounds = tuple(float(v) for v in cfg["bounds"])
    obstacles = [tuple(float(v) for v in obs) for obs in cfg.get("obstacles", [])]
    csg = CSGDomain3D(
        bounds=bounds,
        obstacles=obstacles,
        mesh_size_min=cfg.get("mesh_size_min", 3.0),
        mesh_size_max=cfg.get("mesh_size_max", 10.0),
        comm=comm,
    )

    msh_path = run_dir / "skyscraper_domain.msh"
    if msh_path.exists():
        domain = csg.load_msh(msh_path)
    else:
        domain = csg.build_mesh()

    nt = int(cfg["Nt"])
    dt = float(cfg["T"]) / nt

    start_blob = cfg.get("start_blob")
    start_xyz = (
        (float(start_blob[0]), float(start_blob[1]), float(start_blob[2]))
        if start_blob is not None
        else None
    )
    goal_configs = cfg.get("goal_configs", [])
    goal_xyz = (
        tuple(float(v) for v in goal_configs[0]["position"])
        if goal_configs
        else None
    )

    render_3d_video_from_vtx(
        csg_domain=csg,
        domain=domain,
        density_bp_path=run_dir / "mfg_swarm_density.bp",
        value_bp_path=run_dir / "mfg_value_function.bp",
        output_file=out_video,
        dt=dt,
        slice_z=args.slice_z,
        field=args.field,
        fps=args.fps,
        stride=args.stride,
        quality=args.quality,
        start_pos=start_xyz,
        goal_pos=goal_xyz,
        show_centroids=True,
    )


if __name__ == "__main__":
    main()
"""
Standalone CLI Wrapper for Off-Screen 3D Mean Field Game Video Rendering.

Re-renders 3D animations from existing simulation outputs on disk (exported
ADIOS2 VTX `.bp` directories and a companion `trajectory_data.npz` archive)
without re-running the HJB-KFP Picard solver.

Usage
-----
    pixi run python examples/render_3d_video.py \
        --config configs/mfg_3d_skybridge_transit.yml \
        --run-dir results/3d_skyscraper_swarm/skybridge_transit_multi_pop \
        --pop-idx 0 \
        --layout side_by_side \
        --orbit-azimuth 1.5
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
from pathlib import Path

import yaml
from mpi4py import MPI

from mfgames.geometry_3d import CSGDomain3D
from mfgames.video_3d import render_3d_video_from_vtx


def configure_logging(rank: int) -> logging.Logger:
    """
    Configure rank-aware logging so only MPI rank 0 emits console messages.

    Parameters
    ----------
    rank : int
        MPI rank of the calling process (`MPI.COMM_WORLD.rank`).

    Returns
    -------
    logger : logging.Logger
        Configured logger instance for the video CLI wrapper.
    """
    logger = logging.getLogger("mfgames.render_3d_video")
    logger.handlers.clear()
    logger.propagate = False

    if rank != 0:
        logger.setLevel(logging.CRITICAL)
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logger.addHandler(handler)
    return logger


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for standalone 3D video rendering.

    Returns
    -------
    args : argparse.Namespace
        Parsed CLI options controlling configuration, run directory,
        population index, layout, camera orbit, stride, frame rate, and
        fallback behavior.
    """
    parser = argparse.ArgumentParser(
        description="Render a 3D MFG animation from saved .bp and trajectory_data.npz outputs."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file used to define domain geometry.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Directory containing exported .bp archives and trajectory_data.npz.",
    )
    parser.add_argument(
        "--pop-idx",
        type=int,
        default=0,
        help="Population index to animate from multi-population .npz data (default: 0).",
    )
    parser.add_argument(
        "--pop-name",
        type=str,
        default=None,
        help=(
            "Optional population name prefix for .bp directories "
            "(defaults to 'mfg' for single-population runs or pop_idx=0)."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Destination video path (.mp4 or .gif). Defaults to "
            "<run-dir>/pop<pop_idx>_evolution.mp4."
        ),
    )
    parser.add_argument(
        "--npz-path",
        type=str,
        default=None,
        help="Optional explicit path to trajectory_data.npz (default: <run-dir>/trajectory_data.npz).",
    )
    parser.add_argument(
        "--slice-z",
        type=float,
        default=15.0,
        help="Elevation z (meters) of the horizontal cross-section slice (default: 15.0).",
    )
    parser.add_argument(
        "--field",
        type=str,
        default="density",
        choices=["density", "value_function"],
        help="Scalar field for single-panel mode (default: density).",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="single",
        choices=["single", "side_by_side"],
        help="Panel layout mode (default: single).",
    )
    parser.add_argument(
        "--orbit-azimuth",
        type=float,
        default=0.0,
        help="Camera azimuth rotation increment in degrees per rendered frame (default: 0.0).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Playback frames per second (default: 15).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Frame stride when sampling trajectory steps (default: 1).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=5,
        help="Movie encoding quality setting (default: 5).",
    )
    parser.add_argument(
        "--no-gif-fallback",
        action="store_true",
        default=False,
        help="Disable automatic .gif fallback if .mp4 encoding fails.",
    )
    parser.add_argument(
        "--no-centroids",
        action="store_true",
        default=False,
        help="Disable center-of-mass trajectory line and marker.",
    )
    return parser.parse_args()


def _resolve_bp_paths(
    run_dir: Path,
    pop_name: str | None,
) -> tuple[Path, Path]:
    """
    Locate matching density and value-function `.bp` directories inside `run_dir`.

    Parameters
    ----------
    run_dir : Path
        Simulation output directory containing `.bp` folders.
    pop_name : str, optional
        Optional population prefix used during multi-population VTX export.

    Returns
    -------
    density_bp : Path
        Path to the density `.bp` archive.
    value_bp : Path
        Path to the value-function `.bp` archive.
    """
    if pop_name:
        dens_candidate = run_dir / f"{pop_name}_swarm_density.bp"
        val_candidate = run_dir / f"{pop_name}_value_function.bp"
        if dens_candidate.exists() and val_candidate.exists():
            return dens_candidate, val_candidate

    default_dens = run_dir / "mfg_swarm_density.bp"
    default_val = run_dir / "mfg_value_function.bp"
    if default_dens.exists() and default_val.exists():
        return default_dens, default_val

    dens_matches = sorted(run_dir.glob("*_swarm_density.bp"))
    val_matches = sorted(run_dir.glob("*_value_function.bp"))
    if dens_matches and val_matches:
        return dens_matches[0], val_matches[0]

    return default_dens, default_val


def main() -> None:
    """
    Load configuration and saved trajectories, then render a 3D video.
    """
    args = parse_args()
    comm = MPI.COMM_WORLD
    logger = configure_logging(rank=comm.rank)

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: '{config_path}'")

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: '{run_dir}'")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bounds = tuple(float(v) for v in cfg["bounds"])
    obstacles = [tuple(float(v) for v in obs) for obs in cfg.get("obstacles", [])]
    csg = CSGDomain3D(
        bounds=bounds,
        obstacles=obstacles,
        mesh_size_min=float(cfg.get("mesh_size_min", 3.5)),
        mesh_size_max=float(cfg.get("mesh_size_max", 10.0)),
        comm=comm,
    )
    domain = csg.build_mesh()

    density_bp, value_bp = _resolve_bp_paths(run_dir=run_dir, pop_name=args.pop_name)
    npz_path = (
        Path(args.npz_path) if args.npz_path is not None else run_dir / "trajectory_data.npz"
    )
    out_file = (
        Path(args.output)
        if args.output is not None
        else run_dir / f"pop{args.pop_idx}_evolution.mp4"
    )

    nt = max(int(cfg.get("Nt", 1)), 1)
    dt = float(cfg.get("T", 1.0)) / nt

    start_pos: tuple[float, float, float] | None = None
    if "start_blob" in cfg and len(cfg["start_blob"]) >= 3:
        start_pos = (
            float(cfg["start_blob"][0]),
            float(cfg["start_blob"][1]),
            float(cfg["start_blob"][2]),
        )
    elif "pop0_start_blobs" in cfg and cfg["pop0_start_blobs"]:
        b0 = cfg["pop0_start_blobs"][0]
        start_pos = (float(b0[0]), float(b0[1]), float(b0[2]))

    if comm.rank == 0:
        logger.info("Rendering 3D video from '%s' -> '%s'", run_dir, out_file)
        rendered_path = render_3d_video_from_vtx(
            csg_domain=csg,
            domain=domain,
            density_bp_path=density_bp,
            value_bp_path=value_bp,
            output_file=out_file,
            pop_idx=args.pop_idx,
            dt=dt,
            slice_z=args.slice_z,
            field=args.field,
            layout=args.layout,
            orbit_azimuth_per_frame=args.orbit_azimuth,
            fps=args.fps,
            stride=args.stride,
            quality=args.quality,
            gif_fallback=not args.no_gif_fallback,
            start_pos=start_pos,
            show_centroids=not args.no_centroids,
            trajectory_npz_path=npz_path,
        )
        logger.info("Rendered 3D video to '%s'.", rendered_path)

    comm.barrier()
    del domain
    del csg
    gc.collect()
    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    main()
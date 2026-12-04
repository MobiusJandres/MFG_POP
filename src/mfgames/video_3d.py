"""
3D Mean Field Game Trajectory Video Renderer (PyVista / ADIOS2 VTX).

Provides reusable, off-screen video-generation utilities for 3D `dolfinx`
Mean Field Game (MFG) trajectories using `pyvista.Plotter.open_movie` and
`pyvista.Plotter.write_frame`.

Because `dolfinx.io` provides `VTXWriter` for ADIOS2/ParaView export rather
than a `VTXReader` class for reading time-series `.bp` archives back into
finite-element functions, post-processing from disk loads pre-extracted cell
trajectory arrays from a companion `trajectory_data.npz` archive while
`MFGFEMSolver.export_vtx` continues writing `.bp` files for ParaView.

Public Functions
----------------
render_3d_video_from_trajectories
    Render an off-screen 3D slice animation (`.mp4` or `.gif`) from
    cell-centered density, value-function, and `-grad(u)` velocity arrays,
    supporting single-panel or side-by-side layouts, camera orbit rotation,
    and automatic `.gif` fallback when `.mp4` encoding is unavailable.
render_3d_video_from_vtx
    Load saved trajectory arrays for a chosen population (`pop_idx`) from a
    companion `.npz` archive alongside exported `.bp` directories and render
    an off-screen animation.
render_3d_video_from_solver
    Extract trajectories directly from an `MFGFEMSolver` instance for a
    chosen population (`pop_idx`) and render an off-screen animation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
import ufl
from dolfinx import fem, plot

logger = logging.getLogger(__name__)


def _domain_to_pyvista_grid(domain: Any) -> pv.UnstructuredGrid:
    """
    Convert a 3D `dolfinx.mesh.Mesh` into a `pyvista.UnstructuredGrid`.

    Uses `dolfinx.plot.vtk_mesh` to extract topological cell connectivity, VTK
    cell types, and vertex coordinates for the mesh's topological dimension
    (`tdim`), constructing an unstructured PyVista grid suitable for slicing,
    cell-volume calculation, and glyph generation.

    Parameters
    ----------
    domain : dolfinx.mesh.Mesh
        3D tetrahedral mesh (`tdim == 3`, `gdim == 3`).

    Returns
    -------
    grid : pyvista.UnstructuredGrid
        PyVista unstructured grid representing the tetrahedral mesh cells.
    """
    tdim = domain.topology.dim
    cells, cell_types, geometry = plot.vtk_mesh(domain, tdim)
    return pv.UnstructuredGrid(cells, cell_types, geometry)


def _extract_cell_values(
    func: fem.Function,
    num_cells: int,
    domain: Any,
    V_space: fem.FunctionSpace,
    W_space: fem.FunctionSpace,
) -> np.ndarray:
    """
    Extract or interpolate a `dolfinx.fem.Function` onto cell-wise (`DG0`) values.

    If `func` is already defined on the discontinuous piecewise-constant space
    `W_space` (`DG0`), its local cell degrees of freedom are copied directly.
    Otherwise, `func` is interpolated into `W_space` so each tetrahedral cell
    receives a single scalar value suitable for PyVista `cell_data`.

    Parameters
    ----------
    func : dolfinx.fem.Function
        Finite-element function to convert to per-cell scalar values.
    num_cells : int
        Number of local tetrahedral cells (`size_local`) on the current rank.
    domain : dolfinx.mesh.Mesh
        3D tetrahedral mesh on which `func` is defined (kept for API clarity).
    V_space : dolfinx.fem.FunctionSpace
        Continuous piecewise-linear `Lagrange` (`P1`) function space.
    W_space : dolfinx.fem.FunctionSpace
        Discontinuous piecewise-constant `DG0` function space.

    Returns
    -------
    cell_vals : ndarray of shape `(num_cells,)`
        Contiguous float64 array of per-cell scalar values.
    """
    _ = domain
    if func.function_space == W_space:
        return np.asarray(func.x.array.real[:num_cells], dtype=np.float64).copy()

    projected = fem.Function(W_space)
    if func.function_space == V_space:
        projected.interpolate(func)
    else:
        expr = fem.Expression(func, W_space.element.interpolation_points)
        projected.interpolate(expr)
    projected.x.scatter_forward()
    return np.asarray(projected.x.array.real[:num_cells], dtype=np.float64).copy()


def _compute_gradient_vectors_on_cells(
    u_func: fem.Function,
    domain: Any,
    V_space: fem.FunctionSpace,
) -> np.ndarray:
    """
    Evaluate the negative value-function gradient `-grad(u)` per tetrahedral cell.

    In Mean Field Game control formulations, optimal drift directions follow
    the negative spatial gradient of the value function `u(t, x)`. Interpolating
    `fem.Expression(-ufl.grad(u_func), W_vec.element.interpolation_points)`
    into a 3-component discontinuous piecewise-constant space `("DG", 0, (3,))`
    assigns a single `(3,)` vector `(dx, dy, dz)` to each cell so `cell_data`
    rows match `num_cells`.

    Parameters
    ----------
    u_func : dolfinx.fem.Function
        Value function `u` defined on `V_space`.
    domain : dolfinx.mesh.Mesh
        3D tetrahedral mesh (`tdim == 3`, `gdim == 3`).
    V_space : dolfinx.fem.FunctionSpace
        Scalar Lagrange function space of `u_func` (kept for signature
        compatibility).

    Returns
    -------
    neg_grad : ndarray of shape `(num_cells, 3)`
        Cell-wise negative gradient vectors `-grad(u)`.
    """
    _ = V_space
    tdim = domain.topology.dim
    num_cells = domain.topology.index_map(tdim).size_local
    if num_cells == 0:
        return np.zeros((0, 3), dtype=np.float64)

    W_vec = fem.functionspace(domain, ("DG", 0, (3,)))
    grad_func = fem.Function(W_vec)
    grad_expr = fem.Expression(-ufl.grad(u_func), W_vec.element.interpolation_points)
    grad_func.interpolate(grad_expr)
    grad_func.x.scatter_forward()

    raw = np.asarray(grad_func.x.array.real[: num_cells * 3], dtype=np.float64)
    return raw.reshape((num_cells, 3)).copy()


def _load_population_npz_arrays(
    data: Any,
    pop_idx: int,
    fallback_dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray | None, np.ndarray | None]:
    """
    Extract trajectory arrays for `pop_idx` from a loaded `.npz` archive.

    Supports both multi-population archives written with `pop_{idx}_` prefixes
    (`pop_{idx}_m_cell_traj`, `pop_{idx}_u_cell_traj`, `pop_{idx}_neg_grad_traj`,
    and optional `pop_{idx}_goal_trajectories` / `pop_{idx}_goal_saturated`) and
    single-population archives using top-level keys (`m_cell_traj`,
    `u_cell_traj`, `neg_grad_traj`, and optional `goal_trajectories` /
    `goal_saturated`).

    Parameters
    ----------
    data : NpzFile
        Open NumPy `.npz` archive object returned by `np.load(...)`.
    pop_idx : int
        Zero-based population index to load.
    fallback_dt : float
        Fallback time step in seconds if `dt` is absent from the archive.

    Returns
    -------
    m_cell_traj : ndarray of shape `(n_frames, num_cells)`
        Cell-wise density trajectory for population `pop_idx`.
    u_cell_traj : ndarray of shape `(n_frames, num_cells)`
        Cell-wise value-function trajectory for population `pop_idx`.
    neg_grad_traj : ndarray of shape `(n_frames, num_cells, 3)`
        Cell-wise `-grad(u)` velocity trajectory for population `pop_idx`.
    npz_dt : float
        Simulation time step in seconds.
    goal_trajs : ndarray or None
        Optional goal coordinates across frames for population `pop_idx`.
    goal_sat : ndarray or None
        Optional boolean goal saturation flags across frames for population
        `pop_idx`.

    Raises
    ------
    KeyError
        If neither the `pop_{pop_idx}_*` keys nor the legacy top-level keys
        exist in the `.npz` archive.
    """
    prefix = f"pop_{pop_idx}_"
    m_key = f"{prefix}m_cell_traj"
    u_key = f"{prefix}u_cell_traj"
    g_key = f"{prefix}neg_grad_traj"

    if m_key in data and u_key in data and g_key in data:
        m_cell_traj = np.asarray(data[m_key], dtype=np.float64)
        u_cell_traj = np.asarray(data[u_key], dtype=np.float64)
        neg_grad_traj = np.asarray(data[g_key], dtype=np.float64)
        gt_key = f"{prefix}goal_trajectories"
        gs_key = f"{prefix}goal_saturated"
        goal_trajs = (
            np.asarray(data[gt_key], dtype=np.float64) if gt_key in data else None
        )
        goal_sat = np.asarray(data[gs_key], dtype=bool) if gs_key in data else None
    elif "m_cell_traj" in data and "u_cell_traj" in data and "neg_grad_traj" in data:
        if pop_idx != 0:
            logger.warning(
                "Archive contains single-population keys only; using top-level "
                "arrays for requested pop_idx=%d.",
                pop_idx,
            )
        m_cell_traj = np.asarray(data["m_cell_traj"], dtype=np.float64)
        u_cell_traj = np.asarray(data["u_cell_traj"], dtype=np.float64)
        neg_grad_traj = np.asarray(data["neg_grad_traj"], dtype=np.float64)
        goal_trajs = (
            np.asarray(data["goal_trajectories"], dtype=np.float64)
            if "goal_trajectories" in data
            else None
        )
        goal_sat = (
            np.asarray(data["goal_saturated"], dtype=bool)
            if "goal_saturated" in data
            else None
        )
    else:
        raise KeyError(
            f"Could not find trajectory keys for pop_idx={pop_idx} "
            f"(expected '{m_key}', '{u_key}', '{g_key}' or top-level "
            f"'m_cell_traj', 'u_cell_traj', 'neg_grad_traj')."
        )

    npz_dt = float(data["dt"]) if "dt" in data else fallback_dt
    return m_cell_traj, u_cell_traj, neg_grad_traj, npz_dt, goal_trajs, goal_sat


def _populate_scene_panel(
    plotter: pv.Plotter,
    grid: pv.UnstructuredGrid,
    m_row: np.ndarray,
    u_row: np.ndarray,
    grad_row: np.ndarray,
    slice_z: float,
    field: str,
    clim: list[float],
    sim_time: float,
    frame_idx: int,
    n_total: int,
    goal_pos: tuple[float, float, float] | None,
    goal_trajectories: np.ndarray | None,
    goal_saturated: np.ndarray | None,
    centroids: np.ndarray | None,
    show_centroids: bool,
    panel_tag: str = "p0",
) -> None:
    """
    Populate or update a single 3D subplot panel for one time step.

    Attaches cell-wise `density`, `value_function`, and `velocity` (`-grad(u)`)
    arrays to `grid`, slices a horizontal plane at `slice_z`, updates directional
    velocity glyphs, goal/saturation spheres, and centroid markers, and writes
    the time/step HUD label for the active subplot.

    Parameters
    ----------
    plotter : pv.Plotter
        Active off-screen PyVista plotter with the target subplot already selected.
    grid : pv.UnstructuredGrid
        PyVista unstructured grid copy for the current frame.
    m_row : ndarray of shape `(num_cells,)`
        Cell-wise crowd density values for `frame_idx`.
    u_row : ndarray of shape `(num_cells,)`
        Cell-wise value-function values for `frame_idx`.
    grad_row : ndarray of shape `(num_cells, 3)`
        Cell-wise negative gradient vectors `-grad(u)` for `frame_idx`.
    slice_z : float
        Elevation `z` (meters) of the horizontal cross-section slice.
    field : {"density", "value_function"}
        Scalar field used to color the cross-section slice in this panel.
    clim : list of float
        Two-element `[vmin, vmax]` color scale limits locked across frames.
    sim_time : float
        Physical simulation time `t` in seconds (`frame_idx * dt`).
    frame_idx : int
        Zero-based frame index in the full trajectory.
    n_total : int
        Total number of frames in the full trajectory.
    goal_pos : tuple of float, optional
        Static `(x, y, z)` goal marker used when `goal_trajectories` is None.
    goal_trajectories : ndarray of shape `(n_frames, num_goals, 3)`, optional
        Time-varying 3D goal coordinates across frames.
    goal_saturated : ndarray of shape `(n_frames, num_goals)`, optional
        Boolean capacity-saturation flags per frame and goal.
    centroids : ndarray of shape `(n_total, 3)`, optional
        Precomputed mass-weighted center-of-mass trajectory.
    show_centroids : bool
        If True, displays the current-frame centroid sphere marker.
    panel_tag : str, default="p0"
        Unique actor name prefix for this panel so multi-subplot rendering
        avoids actor name collisions across subplots.
    """
    grid.cell_data["density"] = m_row
    grid.cell_data["value_function"] = u_row
    grid.cell_data["velocity"] = grad_row

    slice_mesh = grid.slice(normal="z", origin=(0.0, 0.0, slice_z))
    plotter.add_mesh(
        slice_mesh,
        scalars=field,
        clim=clim,
        cmap="viridis",
        opacity=0.92,
        scalar_bar_args={"title": field.replace("_", " ").title()},
        name=f"{panel_tag}_slice",
    )

    glyph_name = f"{panel_tag}_velocity"
    if "velocity" in slice_mesh.cell_data and slice_mesh.n_cells > 0:
        glyphs = slice_mesh.glyph(orient="velocity", scale=False, factor=2.0)
        plotter.add_mesh(glyphs, color="white", name=glyph_name)
    else:
        plotter.remove_actor(glyph_name)

    if goal_trajectories is not None and frame_idx < len(goal_trajectories):
        for g_idx in range(goal_trajectories.shape[1]):
            g_pt = tuple(float(v) for v in goal_trajectories[frame_idx, g_idx])
            is_sat = (
                bool(goal_saturated[frame_idx, g_idx])
                if goal_saturated is not None
                else False
            )
            g_color = "#ff2222" if is_sat else "#00f2fe"
            plotter.add_mesh(
                pv.Sphere(radius=2.2, center=g_pt),
                color=g_color,
                name=f"{panel_tag}_goal_{g_idx}",
            )
    elif goal_pos is not None:
        plotter.add_mesh(
            pv.Sphere(radius=2.2, center=goal_pos),
            color="#00f2fe",
            name=f"{panel_tag}_goal_0",
        )

    if show_centroids and centroids is not None:
        plotter.add_mesh(
            pv.Sphere(radius=1.6, center=tuple(centroids[frame_idx])),
            color="orange",
            name=f"{panel_tag}_centroid_pt",
        )

    plotter.add_text(
        f"[{field}] t = {sim_time:.2f} s  (step {frame_idx}/{max(n_total - 1, 0)})",
        position="upper_left",
        font_size=10,
        color="black",
        name=f"{panel_tag}_hud",
    )


def _render_movie_to_target(
    target_path: Path,
    csg_domain: Any,
    base_grid: pv.UnstructuredGrid,
    m_cell_traj: np.ndarray,
    u_cell_traj: np.ndarray,
    neg_grad_traj: np.ndarray,
    frame_indices: list[int],
    n_total: int,
    dt: float,
    slice_z: float,
    field: str,
    layout: str,
    orbit_azimuth_per_frame: float,
    fps: int,
    quality: int,
    clim_m: list[float],
    clim_u: list[float],
    clim_primary: list[float],
    start_pos: tuple[float, float, float] | None,
    goal_pos: tuple[float, float, float] | None,
    goal_trajectories: np.ndarray | None,
    goal_saturated: np.ndarray | None,
    centroids: np.ndarray | None,
    show_centroids: bool,
) -> Path:
    """
    Encode all selected trajectory frames to `target_path` using PyVista.

    Parameters
    ----------
    target_path : Path
        Output file path (`.mp4` or `.gif`).
    csg_domain : CSGDomain3D
        Domain geometry object exposing `Lx`, `Ly`, `Lz`, and
        `get_obstacle_bounds()`.
    base_grid : pyvista.UnstructuredGrid
        Base PyVista mesh grid cloned per frame.
    m_cell_traj : ndarray of shape `(n_frames, num_cells)`
        Cell-wise crowd density values across all frames.
    u_cell_traj : ndarray of shape `(n_frames, num_cells)`
        Cell-wise value-function values across all frames.
    neg_grad_traj : ndarray of shape `(n_frames, num_cells, 3)`
        Cell-wise negative gradient vectors `-grad(u)` across all frames.
    frame_indices : list of int
        Ordered indices of frames to render.
    n_total : int
        Total number of frames in the full trajectory.
    dt : float
        Time step interval in seconds.
    slice_z : float
        Horizontal slice elevation `z` in meters.
    field : {"density", "value_function"}
        Primary scalar field when `layout == "single"`.
    layout : {"single", "side_by_side"}
        Subplot layout configuration.
    orbit_azimuth_per_frame : float
        Degrees to rotate camera azimuth per rendered frame.
    fps : int
        Output playback frame rate in frames per second.
    quality : int
        Movie quality setting passed to `open_movie`.
    clim_m : list of float
        Locked `[vmin, vmax]` color scale limits for density.
    clim_u : list of float
        Locked `[vmin, vmax]` color scale limits for value function.
    clim_primary : list of float
        Locked `[vmin, vmax]` color scale limits for the primary field.
    start_pos : tuple of float, optional
        Optional `(x, y, z)` start marker coordinates.
    goal_pos : tuple of float, optional
        Optional static `(x, y, z)` goal marker coordinates.
    goal_trajectories : ndarray of shape `(n_frames, num_goals, 3)`, optional
        Optional time-varying goal coordinates.
    goal_saturated : ndarray of shape `(n_frames, num_goals)`, optional
        Optional goal saturation flags.
    centroids : ndarray of shape `(n_total, 3)`, optional
        Optional precomputed swarm center-of-mass trajectory.
    show_centroids : bool
        Whether to show centroid trajectory lines and markers.

    Returns
    -------
    target_path : Path
        Written output movie path.
    """
    is_dual = layout == "side_by_side"
    win_size = (1800, 750) if is_dual else (1100, 750)
    plotter = pv.Plotter(
        shape=(1, 2) if is_dual else (1, 1),
        window_size=win_size,
        off_screen=True,
    )

    movie_opened = False
    try:
        open_kwargs: dict[str, Any] = {"framerate": fps}
        if target_path.suffix.lower() != ".gif":
            open_kwargs["quality"] = quality
        plotter.open_movie(str(target_path), **open_kwargs)
        movie_opened = True

        num_panels = 2 if is_dual else 1
        for p_idx in range(num_panels):
            plotter.subplot(0, p_idx)
            plotter.add_mesh(
                pv.Box(
                    bounds=(0.0, csg_domain.Lx, 0.0, csg_domain.Ly, 0.0, csg_domain.Lz)
                ),
                style="wireframe",
                color="black",
                line_width=2.0,
            )
            for bounds in csg_domain.get_obstacle_bounds():
                plotter.add_mesh(pv.Box(bounds=bounds), color="dimgray", opacity=0.45)
                plotter.add_mesh(
                    pv.Box(bounds=bounds),
                    style="wireframe",
                    color="white",
                    line_width=1.5,
                )

            if start_pos is not None:
                plotter.add_mesh(
                    pv.Sphere(radius=2.0, center=start_pos),
                    color="limegreen",
                    name=f"p{p_idx}_start",
                )

            if show_centroids and centroids is not None and len(centroids) > 1:
                plotter.add_lines(
                    centroids,
                    color="orange",
                    width=3.0,
                    connected=True,
                    name=f"p{p_idx}_centroid_path",
                )

            plotter.add_axes()
            plotter.show_grid(xtitle="x (m)", ytitle="y (m)", ztitle="z (m)")
            plotter.camera_position = "iso"

        for step_num, f_idx in enumerate(frame_indices):
            sim_time = f_idx * dt
            if is_dual:
                plotter.subplot(0, 0)
                _populate_scene_panel(
                    plotter=plotter,
                    grid=base_grid.copy(),
                    m_row=m_cell_traj[f_idx],
                    u_row=u_cell_traj[f_idx],
                    grad_row=neg_grad_traj[f_idx],
                    slice_z=slice_z,
                    field="density",
                    clim=clim_m,
                    sim_time=sim_time,
                    frame_idx=f_idx,
                    n_total=n_total,
                    goal_pos=goal_pos,
                    goal_trajectories=goal_trajectories,
                    goal_saturated=goal_saturated,
                    centroids=centroids,
                    show_centroids=show_centroids,
                    panel_tag="left",
                )
                if step_num > 0 and orbit_azimuth_per_frame != 0.0:
                    plotter.camera.azimuth += orbit_azimuth_per_frame

                plotter.subplot(0, 1)
                _populate_scene_panel(
                    plotter=plotter,
                    grid=base_grid.copy(),
                    m_row=m_cell_traj[f_idx],
                    u_row=u_cell_traj[f_idx],
                    grad_row=neg_grad_traj[f_idx],
                    slice_z=slice_z,
                    field="value_function",
                    clim=clim_u,
                    sim_time=sim_time,
                    frame_idx=f_idx,
                    n_total=n_total,
                    goal_pos=goal_pos,
                    goal_trajectories=goal_trajectories,
                    goal_saturated=goal_saturated,
                    centroids=centroids,
                    show_centroids=show_centroids,
                    panel_tag="right",
                )
                if step_num > 0 and orbit_azimuth_per_frame != 0.0:
                    plotter.camera.azimuth += orbit_azimuth_per_frame
            else:
                plotter.subplot(0, 0)
                _populate_scene_panel(
                    plotter=plotter,
                    grid=base_grid.copy(),
                    m_row=m_cell_traj[f_idx],
                    u_row=u_cell_traj[f_idx],
                    grad_row=neg_grad_traj[f_idx],
                    slice_z=slice_z,
                    field=field,
                    clim=clim_primary,
                    sim_time=sim_time,
                    frame_idx=f_idx,
                    n_total=n_total,
                    goal_pos=goal_pos,
                    goal_trajectories=goal_trajectories,
                    goal_saturated=goal_saturated,
                    centroids=centroids,
                    show_centroids=show_centroids,
                    panel_tag="single",
                )
                if step_num > 0 and orbit_azimuth_per_frame != 0.0:
                    plotter.camera.azimuth += orbit_azimuth_per_frame

            plotter.write_frame()
    finally:
        if movie_opened:
            try:
                plotter.close()
            except Exception:
                pass

    return target_path


def render_3d_video_from_trajectories(
    csg_domain: Any,
    domain: Any,
    m_cell_traj: np.ndarray,
    u_cell_traj: np.ndarray,
    neg_grad_traj: np.ndarray,
    output_file: str | Path,
    dt: float = 0.1,
    slice_z: float = 15.0,
    field: str = "density",
    layout: str = "single",
    orbit_azimuth_per_frame: float = 0.0,
    fps: int = 15,
    stride: int = 1,
    quality: int = 5,
    gif_fallback: bool = True,
    start_pos: tuple[float, float, float] | None = None,
    goal_pos: tuple[float, float, float] | None = None,
    goal_trajectories: np.ndarray | None = None,
    goal_saturated: np.ndarray | None = None,
    show_centroids: bool = True,
) -> Path:
    """
    Render an off-screen 3D animation from pre-extracted trajectory arrays.

    Constructs a headless `pyvista.Plotter(off_screen=True)` scene showing the
    outer domain bounding box, 3D obstacle volumes and wireframes, a horizontal
    cross-section slice at `slice_z`, velocity glyphs for `-grad(u)`, optional
    start/goal/saturation markers, and the swarm center-of-mass trajectory.
    Supports single-view (`layout="single"`) or dual side-by-side panels
    (`layout="side_by_side"` showing `density` on the left and
    `value_function` on the right), locked color scale limits (`clim`),
    per-frame camera azimuth rotation (`orbit_azimuth_per_frame`), and automatic
    `.gif` fallback when `.mp4` encoding (`imageio-ffmpeg` / FFmpeg) is
    unavailable and `gif_fallback=True`.

    Parameters
    ----------
    csg_domain : CSGDomain3D
        Domain geometry object exposing `Lx`, `Ly`, `Lz`, and
        `get_obstacle_bounds()`.
    domain : dolfinx.mesh.Mesh
        3D `dolfinx` tetrahedral mesh corresponding to the trajectory arrays.
    m_cell_traj : ndarray of shape `(n_frames, num_cells)`
        Cell-wise crowd density values for each time index `0 .. n_frames - 1`.
    u_cell_traj : ndarray of shape `(n_frames, num_cells)`
        Cell-wise value-function values for each time index `0 .. n_frames - 1`.
    neg_grad_traj : ndarray of shape `(n_frames, num_cells, 3)`
        Cell-wise negative value-function gradients `-grad(u)` for each frame.
    output_file : str or Path
        Destination video path (for example `.mp4` or `.gif`). Parent
        directories are created automatically if missing.
    dt : float, default=0.1
        Simulation time step duration in seconds between trajectory indices.
    slice_z : float, default=15.0
        Elevation `z` (meters) of the horizontal cross-section slice plane.
    field : {"density", "value_function"}, default="density"
        Scalar field mapped onto the slice when `layout="single"`.
    layout : {"single", "side_by_side"}, default="single"
        Subplot layout mode (`"single"` for one 3D view; `"side_by_side"` for
        `density` on the left panel and `value_function` on the right).
    orbit_azimuth_per_frame : float, default=0.0
        Degrees to increment camera azimuth per rendered frame (`0.0` keeps a
        fixed isometric camera angle).
    fps : int, default=15
        Playback frame rate in frames per second.
    stride : int, default=1
        Step increment when sampling frames (`1` renders every frame; `2`
        renders every second frame). The final frame is always included.
    quality : int, default=5
        Video encoding quality passed to `plotter.open_movie` (typically 0–10).
    gif_fallback : bool, default=True
        If True and `output_file` ends in `.mp4`, automatically fall back to a
        `.gif` file when `.mp4` movie initialization or frame writing fails
        due to missing `imageio-ffmpeg` or FFmpeg binaries.
    start_pos : tuple of float, optional
        Optional `(x, y, z)` coordinates for the initial swarm marker.
    goal_pos : tuple of float, optional
        Optional static `(x, y, z)` goal marker used when
        `goal_trajectories` is not provided.
    goal_trajectories : ndarray of shape `(n_frames, num_goals, 3)`, optional
        Time-varying 3D goal coordinates across frames.
    goal_saturated : ndarray of shape `(n_frames, num_goals)`, optional
        Boolean capacity-saturation flags per frame and goal (`True` colors the
        goal marker red `#ff2222`; otherwise cyan `#00f2fe`).
    show_centroids : bool, default=True
        If True, computes mass-weighted swarm centroids across time and draws
        the connecting trajectory line plus a current-frame centroid sphere.

    Returns
    -------
    out_path : Path
        Resolved path to the rendered output file (`.mp4` or `.gif`).

    Raises
    ------
    ValueError
        If `field` is not `'density'` or `'value_function'`, if `layout` is
        not `'single'` or `'side_by_side'`, or if `stride < 1`.
    """
    if field not in ("density", "value_function"):
        raise ValueError(
            f"Unsupported field '{field}'. Expected 'density' or 'value_function'."
        )
    if layout not in ("single", "side_by_side"):
        raise ValueError(
            f"Unsupported layout '{layout}'. Expected 'single' or 'side_by_side'."
        )
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")

    pv.OFF_SCREEN = True
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m_cell_traj = np.asarray(m_cell_traj, dtype=np.float64)
    u_cell_traj = np.asarray(u_cell_traj, dtype=np.float64)
    neg_grad_traj = np.asarray(neg_grad_traj, dtype=np.float64)

    n_total = m_cell_traj.shape[0]
    frame_indices = list(range(0, n_total, stride))
    if frame_indices and frame_indices[-1] != n_total - 1:
        frame_indices.append(n_total - 1)

    def _compute_clim(arr: np.ndarray) -> list[float]:
        sub = arr[frame_indices]
        vmin = float(np.min(sub))
        vmax = float(np.max(sub))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        return [vmin, vmax]

    clim_m = _compute_clim(m_cell_traj)
    clim_u = _compute_clim(u_cell_traj)
    clim_primary = clim_m if field == "density" else clim_u

    base_grid = _domain_to_pyvista_grid(domain)

    # Precompute mass-weighted center-of-mass trajectory across all frames
    centroids: np.ndarray | None = None
    if show_centroids and n_total > 0:
        cell_centers = base_grid.cell_centers().points
        cell_vols = base_grid.compute_cell_sizes(
            length=False, area=False, volume=True
        ).cell_data["Volume"]
        weights = m_cell_traj * cell_vols[None, :]
        masses = np.sum(weights, axis=1)
        centroids = np.zeros((n_total, 3), dtype=np.float64)
        fallback_center = np.mean(cell_centers, axis=0)
        for idx in range(n_total):
            if masses[idx] > 1e-12:
                centroids[idx] = (
                    np.sum(weights[idx, :, None] * cell_centers, axis=0) / masses[idx]
                )
            else:
                centroids[idx] = fallback_center

    shared_kwargs: dict[str, Any] = {
        "csg_domain": csg_domain,
        "base_grid": base_grid,
        "m_cell_traj": m_cell_traj,
        "u_cell_traj": u_cell_traj,
        "neg_grad_traj": neg_grad_traj,
        "frame_indices": frame_indices,
        "n_total": n_total,
        "dt": dt,
        "slice_z": slice_z,
        "field": field,
        "layout": layout,
        "orbit_azimuth_per_frame": orbit_azimuth_per_frame,
        "fps": fps,
        "quality": quality,
        "clim_m": clim_m,
        "clim_u": clim_u,
        "clim_primary": clim_primary,
        "start_pos": start_pos,
        "goal_pos": goal_pos,
        "goal_trajectories": goal_trajectories,
        "goal_saturated": goal_saturated,
        "centroids": centroids,
        "show_centroids": show_centroids,
    }

    try:
        return _render_movie_to_target(target_path=out_path, **shared_kwargs)
    except (ImportError, OSError, RuntimeError) as exc:
        if gif_fallback and out_path.suffix.lower() == ".mp4":
            gif_path = out_path.with_suffix(".gif")
            logger.warning(
                "MP4 encoding failed (%s); falling back to GIF at '%s'.",
                exc,
                gif_path,
            )
            return _render_movie_to_target(target_path=gif_path, **shared_kwargs)
        raise


def render_3d_video_from_vtx(
    csg_domain: Any,
    domain: Any,
    density_bp_path: str | Path,
    value_bp_path: str | Path,
    output_file: str | Path,
    pop_idx: int = 0,
    dt: float = 0.1,
    slice_z: float = 15.0,
    field: str = "density",
    layout: str = "single",
    orbit_azimuth_per_frame: float = 0.0,
    fps: int = 15,
    stride: int = 1,
    quality: int = 5,
    gif_fallback: bool = True,
    start_pos: tuple[float, float, float] | None = None,
    goal_pos: tuple[float, float, float] | None = None,
    show_centroids: bool = True,
    trajectory_npz_path: str | Path | None = None,
) -> Path:
    """
    Render a 3D video from saved simulation outputs on disk.

    Verifies that the exported VTX (`.bp`) density and value-function archives
    exist, then loads pre-extracted trajectory arrays for `pop_idx` from
    `trajectory_npz_path` (or `<density_bp_path.parent>/trajectory_data.npz`)
    and delegates rendering to `render_3d_video_from_trajectories`.

    Supports multi-population `.npz` archives containing `pop_{idx}_m_cell_traj`,
    `pop_{idx}_u_cell_traj`, and `pop_{idx}_neg_grad_traj` (plus optional
    `pop_{idx}_goal_trajectories` and `pop_{idx}_goal_saturated`), while
    remaining backward-compatible with single-population top-level keys.
    Because `dolfinx.io` provides `VTXWriter` for ADIOS2/ParaView output rather
    than a `VTXReader` for reading `.bp` time series back into Python, a
    `trajectory_data.npz` archive must be present when rendering from disk
    without an active `MFGFEMSolver` instance.

    Parameters
    ----------
    csg_domain : CSGDomain3D
        3D domain geometry object containing the mesh and obstacle definitions.
    domain : dolfinx.mesh.Mesh
        3D `dolfinx` tetrahedral mesh matching the simulation run.
    density_bp_path : str or Path
        Path to the exported `*_swarm_density.bp` directory.
    value_bp_path : str or Path
        Path to the exported `*_value_function.bp` directory.
    output_file : str or Path
        Destination path for the rendered animation (`.mp4` or `.gif`).
    pop_idx : int, default=0
        Zero-based population index to load from a multi-population `.npz`
        archive.
    dt : float, default=0.1
        Fallback time step in seconds if `dt` is not stored inside the `.npz`
        archive.
    slice_z : float, default=15.0
        Elevation `z` (meters) of the horizontal cross-section slice.
    field : {"density", "value_function"}, default="density"
        Scalar field colored on the slice when `layout="single"`.
    layout : {"single", "side_by_side"}, default="single"
        Subplot layout passed to `render_3d_video_from_trajectories`.
    orbit_azimuth_per_frame : float, default=0.0
        Camera azimuth rotation increment in degrees per rendered frame.
    fps : int, default=15
        Frames per second for the output video.
    stride : int, default=1
        Frame stride for subsampling time steps (`1` renders all frames).
    quality : int, default=5
        Video encoding quality setting (0–10).
    gif_fallback : bool, default=True
        Whether to fall back to `.gif` if `.mp4` encoding fails.
    start_pos : tuple of float, optional
        Optional `(x, y, z)` coordinates for the starting swarm marker.
    goal_pos : tuple of float, optional
        Optional `(x, y, z)` coordinates for a static goal marker.
    show_centroids : bool, default=True
        If True, draws the swarm center-of-mass trajectory and marker.
    trajectory_npz_path : str or Path, optional
        Explicit path to a `trajectory_data.npz` file. Defaults to
        `Path(density_bp_path).parent / "trajectory_data.npz"`.

    Returns
    -------
    out_path : Path
        Path to the generated video file.

    Raises
    ------
    FileNotFoundError
        If `density_bp_path` or `value_bp_path` does not exist.
    KeyError
        If the `.npz` archive lacks trajectory arrays for `pop_idx`.
    NotImplementedError
        If no `trajectory_data.npz` file is available to supply the trajectory
        arrays (since `dolfinx.io` lacks a `VTXReader`).
    """
    dens_path = Path(density_bp_path)
    val_path = Path(value_bp_path)
    if not dens_path.exists():
        raise FileNotFoundError(f"Density VTX directory not found: '{dens_path}'")
    if not val_path.exists():
        raise FileNotFoundError(f"Value-function VTX directory not found: '{val_path}'")

    npz_candidate = (
        Path(trajectory_npz_path)
        if trajectory_npz_path is not None
        else dens_path.parent / "trajectory_data.npz"
    )
    if npz_candidate.exists():
        with np.load(npz_candidate) as data:
            (
                m_cell_traj,
                u_cell_traj,
                neg_grad_traj,
                npz_dt,
                goal_trajs,
                goal_sat,
            ) = _load_population_npz_arrays(data=data, pop_idx=pop_idx, fallback_dt=dt)

        return render_3d_video_from_trajectories(
            csg_domain=csg_domain,
            domain=domain,
            m_cell_traj=m_cell_traj,
            u_cell_traj=u_cell_traj,
            neg_grad_traj=neg_grad_traj,
            output_file=output_file,
            dt=npz_dt,
            slice_z=slice_z,
            field=field,
            layout=layout,
            orbit_azimuth_per_frame=orbit_azimuth_per_frame,
            fps=fps,
            stride=stride,
            quality=quality,
            gif_fallback=gif_fallback,
            start_pos=start_pos,
            goal_pos=goal_pos,
            goal_trajectories=goal_trajs,
            goal_saturated=goal_sat,
            show_centroids=show_centroids,
        )

    raise NotImplementedError(
        "dolfinx.io does not provide VTXReader for reading .bp files back into Python. "
        "Save a trajectory_data.npz archive alongside your .bp outputs (or call "
        "render_3d_video_from_solver directly) to render videos from saved trajectories."
    )


def render_3d_video_from_solver(
    csg_domain: Any,
    solver: Any,
    output_file: str | Path,
    pop_idx: int = 0,
    slice_z: float = 15.0,
    field: str = "density",
    layout: str = "single",
    orbit_azimuth_per_frame: float = 0.0,
    fps: int = 15,
    stride: int = 1,
    quality: int = 5,
    gif_fallback: bool = True,
    start_pos: tuple[float, float, float] | None = None,
    goal_pos: tuple[float, float, float] | None = None,
    show_centroids: bool = True,
) -> Path:
    """
    Extract cell-wise trajectories from an `MFGFEMSolver` and render a video.

    Converts each time step's density `m_traj` and value function `u_traj`
    for population `pop_idx` into per-cell arrays, computes `-grad(u)` per
    cell, and forwards any dynamic goal trajectories and saturation flags to
    `render_3d_video_from_trajectories`.

    Parameters
    ----------
    csg_domain : CSGDomain3D
        3D domain geometry object exposing domain bounds and obstacle boxes.
    solver : MFGFEMSolver
        Solver instance containing `domain`, `V`, `W`, `dt`, and `pop_states`.
    output_file : str or Path
        Destination path for the rendered animation (`.mp4` or `.gif`).
    pop_idx : int, default=0
        Index of the population in `solver.pop_states` to animate.
    slice_z : float, default=15.0
        Elevation `z` (meters) of the horizontal slice plane.
    field : {"density", "value_function"}, default="density"
        Scalar field colored on the slice when `layout="single"`.
    layout : {"single", "side_by_side"}, default="single"
        Subplot layout passed to `render_3d_video_from_trajectories`.
    orbit_azimuth_per_frame : float, default=0.0
        Camera azimuth rotation increment in degrees per rendered frame.
    fps : int, default=15
        Playback frame rate in frames per second.
    stride : int, default=1
        Frame stride for subsampling time steps (`1` renders every frame).
    quality : int, default=5
        Video encoding quality setting (0–10).
    gif_fallback : bool, default=True
        Whether to fall back to `.gif` if `.mp4` encoding fails.
    start_pos : tuple of float, optional
        Optional `(x, y, z)` coordinates for the initial swarm marker.
    goal_pos : tuple of float, optional
        Optional fallback `(x, y, z)` goal marker when no dynamic goal
        trajectory is present on the population state.
    show_centroids : bool, default=True
        If True, plots the swarm center-of-mass trajectory and marker.

    Returns
    -------
    out_path : Path
        Path to the rendered video file.
    """
    state = solver.pop_states[pop_idx]
    num_cells = solver.domain.topology.index_map(solver.domain.topology.dim).size_local

    m_frames = [
        _extract_cell_values(m_f, num_cells, solver.domain, solver.V, solver.W)
        for m_f in state["m_traj"]
    ]
    u_frames = [
        _extract_cell_values(u_f, num_cells, solver.domain, solver.V, solver.W)
        for u_f in state["u_traj"]
    ]
    grad_frames = [
        _compute_gradient_vectors_on_cells(u_f, solver.domain, solver.V)
        for u_f in state["u_traj"]
    ]

    goal_mgr = state.get("goal")
    goal_trajs = goal_mgr.Y_trajectories if goal_mgr is not None else None
    goal_sat = goal_mgr.is_saturated if goal_mgr is not None else None

    return render_3d_video_from_trajectories(
        csg_domain=csg_domain,
        domain=solver.domain,
        m_cell_traj=np.asarray(m_frames, dtype=np.float64),
        u_cell_traj=np.asarray(u_frames, dtype=np.float64),
        neg_grad_traj=np.asarray(grad_frames, dtype=np.float64),
        output_file=output_file,
        dt=solver.dt,
        slice_z=slice_z,
        field=field,
        layout=layout,
        orbit_azimuth_per_frame=orbit_azimuth_per_frame,
        fps=fps,
        stride=stride,
        quality=quality,
        gif_fallback=gif_fallback,
        start_pos=start_pos,
        goal_pos=goal_pos,
        goal_trajectories=goal_trajs,
        goal_saturated=goal_sat,
        show_centroids=show_centroids,
    )
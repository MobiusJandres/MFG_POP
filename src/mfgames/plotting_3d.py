"""
3D PyVista Visualization and Trajectory Diagnostics for FEniCSx MFG Simulations.

Renders cross-sectional slices, optimal drift velocity glyphs (`-grad(u)`),
obstacle wireframes, dynamic/saturated goal markers (cyan when active, red when
saturated), and center-of-mass trajectory diagnostics.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pyvista as pv
from dolfinx import fem, plot
import ufl


class MFGPlotter3D:
    """
    3D slice, velocity glyph, goal saturation, and centroid diagnostics plotter.

    Parameters
    ----------
    csg_domain : CSGDomain3D
        Domain wrapper providing dimensions and obstacle bounding boxes.
    fem_solver : MFGFEMSolver
        Solved 3D FEniCSx solver instance.
    pop_idx : int
        Index of the population to visualize (default `0`).
    """

    def __init__(self, csg_domain, fem_solver, pop_idx: int = 0) -> None:
        if fem_solver.comm.size != 1:
            raise RuntimeError(
                "MFGPlotter3D requires a serial (single-rank) run; "
                "use fem_solver.export_vtx() for MPI ParaView visualization."
            )

        self.csg = csg_domain
        self.solver = fem_solver
        self.domain = fem_solver.domain
        self.state = fem_solver.pop_states[pop_idx]
        self.dt = fem_solver.dt

        tdim = self.domain.topology.dim
        topology, cell_types, points = plot.vtk_mesh(self.domain, tdim)
        self.grid = pv.UnstructuredGrid(topology, cell_types, points)

        velocity_space = fem.functionspace(self.domain, ("DG", 0, (3,)))
        self.density_frames = [f.x.array.real.copy() for f in self.state["m_traj"]]
        self.value_frames = [f.x.array.real.copy() for f in self.state["u_traj"]]
        self.velocity_frames: list[np.ndarray] = []

        vel_func = fem.Function(velocity_space)
        for u_func in self.state["u_traj"]:
            vel_expr = fem.Expression(-ufl.grad(u_func), velocity_space.element.interpolation_points)
            vel_func.interpolate(vel_expr)
            self.velocity_frames.append(vel_func.x.array.real.reshape((-1, 3)).copy())

    def compute_centroids(self) -> np.ndarray:
        """
        Compute the 3D density centroid trajectory across all time steps.

        Returns
        -------
        centroids : ndarray of shape (Nt + 1, 3)
            Center-of-mass coordinates `(x, y, z)` at each time step `k`.
        """
        x_coord = ufl.SpatialCoordinate(self.domain)
        centroids = []
        for density in self.state["m_traj"]:
            mass = float(fem.assemble_scalar(fem.form(density * ufl.dx)))
            if not np.isfinite(mass) or mass <= 0.0:
                raise ValueError(f"Invalid total mass during centroid calculation: {mass}")
            moments = [
                float(fem.assemble_scalar(fem.form(x_coord[i] * density * ufl.dx))) / mass
                for i in range(3)
            ]
            centroids.append(moments)
        return np.asarray(centroids, dtype=np.float64)

    def render_slice_png(
        self,
        output_file: str | Path,
        frame: int = -1,
        slice_z: float = 15.0,
        field: str = "density",
        start_pos: tuple[float, float, float] | None = None,
        goal_pos: tuple[float, float, float] | None = None,
        show_centroids: bool = True,
    ) -> None:
        """
        Render an off-screen 3D slice PNG with velocity glyphs, obstacles, and goals.

        Parameters
        ----------
        output_file : str or Path
            Destination path for the rendered PNG image.
        frame : int
            Time step index to render (negative indices count from the final step).
        slice_z : float
            Elevation `z` in meters of the horizontal cutting plane.
        field : {'density', 'value_function'}
            Scalar field mapped onto the slice mesh.
        start_pos : tuple of (float, float, float), optional
            Optional marker coordinates for the initial position.
        goal_pos : tuple of (float, float, float), optional
            Fallback goal coordinates if no dynamic `Goal` manager is attached.
        show_centroids : bool
            If True, plots the density centroid trajectory path and current marker.
        """
        n_frames = len(self.density_frames)
        if frame < 0:
            frame = n_frames + frame
        if not (0 <= frame < n_frames):
            raise IndexError(f"Frame index {frame} out of bounds for {n_frames} frames.")

        self.grid.cell_data["density"] = self.density_frames[frame]
        self.grid.cell_data["velocity"] = self.velocity_frames[frame]
        self.grid.point_data["value_function"] = self.value_frames[frame]

        slice_mesh = self.grid.slice(
            normal="z", origin=(0.5 * self.csg.Lx, 0.5 * self.csg.Ly, float(slice_z))
        )
        slice_mesh = slice_mesh.cell_data_to_point_data(pass_cell_data=True)

        plotter = pv.Plotter(window_size=(1100, 750), off_screen=True)
        try:
            plotter.add_mesh(
                slice_mesh,
                scalars=field,
                cmap="viridis",
                opacity=0.92,
                scalar_bar_args={"title": field.replace("_", " ").title()},
            )
            plotter.add_mesh(
                slice_mesh.glyph(orient="velocity", scale=False, factor=2.0),
                color="white",
            )
            plotter.add_mesh(
                pv.Box(bounds=(0.0, self.csg.Lx, 0.0, self.csg.Ly, 0.0, self.csg.Lz)),
                style="wireframe",
                color="black",
                line_width=2.0,
            )
            for bounds in self.csg.get_obstacle_bounds():
                plotter.add_mesh(pv.Box(bounds=bounds), color="dimgray", opacity=0.45)
                plotter.add_mesh(
                    pv.Box(bounds=bounds), style="wireframe", color="white", line_width=1.5
                )

            if start_pos is not None:
                plotter.add_mesh(pv.Sphere(radius=2.0, center=start_pos), color="limegreen")

            goal_mgr = self.state.get("goal")
            if goal_mgr is not None and goal_mgr.Y_trajectories is not None:
                for g_idx in range(goal_mgr.num_goals):
                    g_pt = goal_mgr.Y_trajectories[frame, g_idx]
                    is_sat = bool(goal_mgr.is_saturated[frame, g_idx])
                    color = "#ff2222" if is_sat else "#00f2fe"
                    plotter.add_mesh(pv.Sphere(radius=2.2, center=tuple(g_pt)), color=color)
            elif goal_pos is not None:
                plotter.add_mesh(pv.Sphere(radius=2.2, center=goal_pos), color="#00f2fe")

            if show_centroids:
                centroids = self.compute_centroids()
                if len(centroids) > 1:
                    plotter.add_lines(centroids, color="orange", width=3.0, connected=True)
                plotter.add_mesh(
                    pv.Sphere(radius=1.6, center=tuple(centroids[frame])), color="orange"
                )

            plotter.add_axes()
            plotter.show_grid(xtitle="x (m)", ytitle="y (m)", ztitle="z (m)")
            plotter.camera_position = "iso"

            out_path = Path(output_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            plotter.screenshot(str(out_path))
        finally:
            plotter.close()
            pv.close_all()
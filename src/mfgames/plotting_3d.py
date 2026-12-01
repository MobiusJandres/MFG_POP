"""
3D PyVista Visualization and Trajectory Diagnostics for FEniCSx MFG Simulations.

Supports both headless PNG snapshot rendering (for batch runs) and interactive
ipywidgets slice/time exploration in Jupyter notebooks.
"""

from pathlib import Path
import numpy as np
import pyvista as pv
from mpi4py import MPI
from dolfinx import fem, plot
import ufl


class MFGPlotter3D:
    """3D slice, velocity vector glyph, and centroid diagnostics plotter."""

    def __init__(self, csg_domain, fem_solver, pop_idx: int = 0):
        if fem_solver.comm.size != 1:
            raise RuntimeError("MFGPlotter3D requires a serial run; use export_vtx() for MPI ParaView output.")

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
        self.velocity_frames = []

        vel_func = fem.Function(velocity_space)
        for u_func in self.state["u_traj"]:
            vel_expr = fem.Expression(-ufl.grad(u_func), velocity_space.element.interpolation_points)
            vel_func.interpolate(vel_expr)
            self.velocity_frames.append(vel_func.x.array.real.reshape((-1, 3)).copy())

    def compute_centroids(self) -> np.ndarray:
        """Compute the 3D center-of-mass trajectory of the swarm density across all timesteps."""
        x_coord = ufl.SpatialCoordinate(self.domain)
        centroids = []
        for density in self.state["m_traj"]:
            mass = fem.assemble_scalar(fem.form(density * ufl.dx))
            moments = [
                fem.assemble_scalar(fem.form(x_coord[i] * density * ufl.dx)) / mass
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
        start_pos: tuple | None = None,
        goal_pos: tuple | None = None,
    ) -> None:
        """Render a static off-screen 3D slice PNG with velocity glyphs and building wireframes."""
        if frame < 0:
            frame = len(self.density_frames) + frame

        self.grid.cell_data["density"] = self.density_frames[frame]
        self.grid.cell_data["velocity"] = self.velocity_frames[frame]
        self.grid.point_data["value_function"] = self.value_frames[frame]

        slice_mesh = self.grid.slice(normal="z", origin=(self.csg.Lx / 2, self.csg.Ly / 2, slice_z))
        slice_mesh = slice_mesh.cell_data_to_point_data(pass_cell_data=True)

        plotter = pv.Plotter(window_size=(1100, 750), off_screen=True)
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
            pv.Box(bounds=(0, self.csg.Lx, 0, self.csg.Ly, 0, self.csg.Lz)),
            style="wireframe", color="black", line_width=2,
        )
        for bounds in self.csg.get_obstacle_bounds():
            plotter.add_mesh(pv.Box(bounds=bounds), color="dimgray", opacity=0.45)
            plotter.add_mesh(pv.Box(bounds=bounds), style="wireframe", color="white", line_width=1.5)

        if start_pos is not None:
            plotter.add_mesh(pv.Sphere(radius=2.0, center=start_pos), color="limegreen")
        if goal_pos is not None:
            plotter.add_mesh(pv.Sphere(radius=2.0, center=goal_pos), color="red")

        plotter.add_axes()
        plotter.show_grid(xtitle="x (m)", ytitle="y (m)", ztitle="z (m)")
        plotter.camera_position = "iso"

        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(output_file))
        plotter.close()
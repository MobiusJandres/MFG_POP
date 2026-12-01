"""
3D Constructive Solid Geometry (CSG) and Unstructured Mesh Utilities for FEniCSx.

Provides procedural 3D domain construction via Gmsh's OpenCASCADE kernel and direct
loading of pre-meshed .msh files into FEniCSx (dolfinx) distributed meshes.
"""

from pathlib import Path
import numpy as np
import gmsh
from mpi4py import MPI
from dolfinx import fem
from dolfinx.io import gmsh as gmshio
import ufl


class CSGDomain3D:
    """
    3D volumetric domain generator and FEniCSx mesh wrapper.

    Constructs a bounded 3D air volume with subtracted solid box obstacles
    (e.g., urban skyscrapers or indoor pillars) or loads an existing Gmsh .msh file.
    """

    def __init__(
        self,
        bounds: tuple[float, float, float] = (100.0, 100.0, 50.0),
        obstacles: list[tuple[float, float, float, float, float, float]] | None = None,
        mesh_size_min: float = 3.0,
        mesh_size_max: float = 10.0,
        msh_filepath: str | Path | None = None,
        comm: MPI.Comm = MPI.COMM_WORLD,
    ):
        """
        Parameters
        ----------
        bounds : tuple of (Lx, Ly, Lz)
            Dimensions of the outer bounding box in meters.
        obstacles : list of tuples, optional
            List of obstacle boxes specified as (x0, y0, z0, dx, dy, dz).
        mesh_size_min : float
            Minimum tetrahedral element size near obstacles.
        mesh_size_max : float
            Maximum tetrahedral element size in open space.
        msh_filepath : str or Path, optional
            If provided and exists, loads the pre-generated Gmsh .msh file directly.
        comm : MPI.Comm
            MPI communicator for distributed FEniCSx mesh partitioning.
        """
        self.Lx, self.Ly, self.Lz = bounds
        self.obstacles = obstacles if obstacles is not None else []
        self.mesh_size_min = mesh_size_min
        self.mesh_size_max = mesh_size_max
        self.msh_filepath = Path(msh_filepath) if msh_filepath is not None else None
        self.comm = comm

        self.domain = None
        self.cell_tags = None
        self.facet_tags = None

    def build_mesh(self, save_msh_path: str | Path | None = None):
        """
        Build or load the 3D tetrahedral mesh and convert it to a dolfinx.mesh.Mesh.
        """
        if self.msh_filepath is not None and self.msh_filepath.exists():
            mesh_data = gmshio.read_from_msh(
                str(self.msh_filepath), comm=self.comm, rank=0, gdim=3
            )
            self.domain = mesh_data.mesh
            self.cell_tags = mesh_data.cell_tags
            self.facet_tags = mesh_data.facet_tags
            return self.domain

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("mfg_3d_domain")
            occ = gmsh.model.occ

            air_box = occ.addBox(0.0, 0.0, 0.0, self.Lx, self.Ly, self.Lz)
            if self.obstacles:
                obs_tags = [
                    (3, occ.addBox(x0, y0, z0, dx, dy, dz))
                    for (x0, y0, z0, dx, dy, dz) in self.obstacles
                ]
                occ.cut([(3, air_box)], obs_tags)

            occ.synchronize()

            gmsh.option.setNumber("Mesh.MeshSizeMin", self.mesh_size_min)
            gmsh.option.setNumber("Mesh.MeshSizeMax", self.mesh_size_max)

            vol_entities = gmsh.model.getEntities(dim=3)
            gmsh.model.addPhysicalGroup(3, [e[1] for e in vol_entities], tag=1, name="air_domain")
            surf_entities = gmsh.model.getEntities(dim=2)
            gmsh.model.addPhysicalGroup(2, [s[1] for s in surf_entities], tag=2, name="boundaries")

            gmsh.model.mesh.generate(3)

            if save_msh_path is not None and self.comm.rank == 0:
                Path(save_msh_path).parent.mkdir(parents=True, exist_ok=True)
                gmsh.write(str(save_msh_path))

            mesh_data = gmshio.model_to_mesh(
                gmsh.model, comm=self.comm, rank=0, gdim=3
            )
            self.domain = mesh_data.mesh
            self.cell_tags = mesh_data.cell_tags
            self.facet_tags = mesh_data.facet_tags
        finally:
            gmsh.finalize()

        return self.domain

    def get_obstacle_bounds(self) -> list[tuple[float, float, float, float, float, float]]:
        """Return obstacle bounding boxes in PyVista format (xmin, xmax, ymin, ymax, zmin, zmax)."""
        return [
            (x0, x0 + dx, y0, y0 + dy, z0, z0 + dz)
            for (x0, y0, z0, dx, dy, dz) in self.obstacles
        ]

    def build_gaussian_density(
        self,
        W: fem.FunctionSpace,
        blobs: list[tuple[float, float, float, float]],
        normalize_mass: bool = True,
    ) -> fem.Function:
        """
        Construct an initial DG0 density field from 3D Gaussian blobs (x0, y0, z0, sigma).
        """
        if self.domain is None:
            raise RuntimeError("Call build_mesh() before building initial density.")

        x_coord = ufl.SpatialCoordinate(self.domain)
        m0_expr = sum(
            ufl.exp(-((x_coord[0] - cx) ** 2 + (x_coord[1] - cy) ** 2 + (x_coord[2] - cz) ** 2) / (2.0 * sigma ** 2))
            for (cx, cy, cz, sigma) in blobs
        )
        m0_interp = fem.Expression(m0_expr, W.element.interpolation_points)
        m0_func = fem.Function(W, name="initial_density")
        m0_func.interpolate(m0_interp)

        if normalize_mass:
            local_mass = fem.assemble_scalar(fem.form(m0_func * ufl.dx))
            total_mass = self.domain.comm.allreduce(local_mass, op=MPI.SUM)
            if not np.isfinite(total_mass) or total_mass <= 0.0:
                raise ValueError(f"Invalid initial 3D mass: {total_mass}")
            m0_func.x.array[:] /= total_mass
            m0_func.x.scatter_forward()

        return m0_func
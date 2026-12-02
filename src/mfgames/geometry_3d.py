"""
3D Constructive Solid Geometry (CSG) and Unstructured Mesh Utilities for FEniCSx.

Builds 3D air-domain tetrahedral meshes with subtracted solid obstacles (such as
buildings or structural blocks) via Gmsh OpenCASCADE, or loads existing `.msh`
files into `dolfinx` distributed meshes, and constructs normalized 3D Gaussian
initial density fields.
"""

from __future__ import annotations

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

    Parameters
    ----------
    bounds : tuple of (float, float, float)
        Outer air-box dimensions `(Lx, Ly, Lz)` in meters starting at `(0, 0, 0)`.
    obstacles : list of tuple of (float, float, float, float, float, float), optional
        Solid box obstacles defined as `(x0, y0, z0, dx, dy, dz)` subtracted from
        the outer air volume.
    mesh_size_min : float
        Minimum tetrahedral element size near obstacle/boundary surfaces.
    mesh_size_max : float
        Maximum tetrahedral element size in open air.
    msh_filepath : str or Path, optional
        Path to a pre-generated Gmsh `.msh` file to load instead of meshing.
    comm : MPI.Comm
        MPI communicator used by `dolfinx` (defaults to `MPI.COMM_WORLD`).
    """

    def __init__(
        self,
        bounds: tuple[float, float, float] = (100.0, 100.0, 50.0),
        obstacles: list[tuple[float, float, float, float, float, float]] | None = None,
        mesh_size_min: float = 3.0,
        mesh_size_max: float = 10.0,
        msh_filepath: str | Path | None = None,
        comm: MPI.Comm = MPI.COMM_WORLD,
    ) -> None:
        self.Lx, self.Ly, self.Lz = (float(bounds[0]), float(bounds[1]), float(bounds[2]))
        self.obstacles = list(obstacles) if obstacles is not None else []
        self.mesh_size_min = float(mesh_size_min)
        self.mesh_size_max = float(mesh_size_max)
        self.msh_filepath = Path(msh_filepath) if msh_filepath is not None else None
        self.comm = comm

        self.domain = None
        self.cell_tags = None
        self.facet_tags = None

    def build_mesh(self, save_msh_path: str | Path | None = None):
        """
        Generate or load the 3D tetrahedral mesh and return the `dolfinx.mesh.Mesh`.

        Parameters
        ----------
        save_msh_path : str or Path, optional
            If supplied and generated procedurally, writes the `.msh` file on rank 0.

        Returns
        -------
        domain : dolfinx.mesh.Mesh
            Distributed 3D tetrahedral mesh.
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
                    (3, occ.addBox(float(x0), float(y0), float(z0), float(dx), float(dy), float(dz)))
                    for (x0, y0, z0, dx, dy, dz) in self.obstacles
                ]
                occ.cut([(3, air_box)], obs_tags)

            occ.synchronize()

            gmsh.option.setNumber("Mesh.MeshSizeMin", self.mesh_size_min)
            gmsh.option.setNumber("Mesh.MeshSizeMax", self.mesh_size_max)

            vol_entities = gmsh.model.getEntities(dim=3)
            gmsh.model.addPhysicalGroup(3, [e[1] for e in vol_entities], tag=1, name="navigable_air")
            surf_entities = gmsh.model.getEntities(dim=2)
            gmsh.model.addPhysicalGroup(2, [s[1] for s in surf_entities], tag=2, name="domain_boundaries")

            gmsh.model.mesh.generate(3)

            if save_msh_path is not None and self.comm.rank == 0:
                out_msh = Path(save_msh_path)
                out_msh.parent.mkdir(parents=True, exist_ok=True)
                gmsh.write(str(out_msh))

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
        """
        Convert `(x0, y0, z0, dx, dy, dz)` obstacles into `(xmin, xmax, ymin, ymax, zmin, zmax)`
        bounding tuples for PyVista rendering.
        """
        return [
            (
                float(x0), float(x0 + dx),
                float(y0), float(y0 + dy),
                float(z0), float(z0 + dz),
            )
            for (x0, y0, z0, dx, dy, dz) in self.obstacles
        ]

    def build_gaussian_density(
        self,
        W: fem.FunctionSpace,
        blobs: list[tuple[float, float, float, float]],
        normalize_mass: bool = True,
    ) -> fem.Function:
        """
        Construct an initial `DG0` density function from 3D Gaussian blobs `(cx, cy, cz, sigma)`.

        Parameters
        ----------
        W : dolfinx.fem.FunctionSpace
            Discontinuous Galerkin (`DG0`) function space over `self.domain`.
        blobs : list of tuple of (float, float, float, float)
            Gaussian center and standard deviation tuples `(cx, cy, cz, sigma)`.
        normalize_mass : bool
            If True, normalizes global integral mass over the domain to `1.0`.

        Returns
        -------
        m0_func : dolfinx.fem.Function
            Interpolated initial density field.
        """
        if self.domain is None:
            raise RuntimeError("Call build_mesh() before building initial density.")
        if not blobs:
            raise ValueError("blobs must contain at least one (cx, cy, cz, sigma) tuple.")

        x_coord = ufl.SpatialCoordinate(self.domain)
        m0_expr = sum(
            ufl.exp(
                -((x_coord[0] - float(cx)) ** 2
                  + (x_coord[1] - float(cy)) ** 2
                  + (x_coord[2] - float(cz)) ** 2)
                / (2.0 * float(sigma) ** 2)
            )
            for (cx, cy, cz, sigma) in blobs
        )
        m0_interp = fem.Expression(m0_expr, W.element.interpolation_points)
        m0_func = fem.Function(W, name="initial_density")
        m0_func.interpolate(m0_interp)

        if normalize_mass:
            local_mass = fem.assemble_scalar(fem.form(m0_func * ufl.dx))
            total_mass = float(self.domain.comm.allreduce(local_mass, op=MPI.SUM))
            if not np.isfinite(total_mass) or total_mass <= 0.0:
                raise ValueError(f"Initial 3D Gaussian density has invalid mass: {total_mass}")
            m0_func.x.array[:] /= total_mass
            m0_func.x.scatter_forward()

        return m0_func
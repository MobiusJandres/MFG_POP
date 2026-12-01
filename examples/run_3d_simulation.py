# examples/run_3d_simulation.py
"""3D Urban Skyscraper Swarm MFG Runner."""

from pathlib import Path
import yaml
from mfgames.geometry_3d import CSGDomain3D
from mfgames.fem_solver import MFGFEMSolver
from mfgames.plotting_3d import MFGPlotter3D


def main():
    with open("configs/mfg_3d_skyscrapers.yml", "r") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["results_dir"]) / cfg["exp_name"] / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    csg = CSGDomain3D(
        bounds=tuple(cfg["bounds"]),
        obstacles=[tuple(o) for o in cfg["obstacles"]],
        mesh_size_min=cfg["mesh_size_min"],
        mesh_size_max=cfg["mesh_size_max"],
    )
    domain = csg.build_mesh(save_msh_path=out_dir / "skyscraper_domain.msh")

    # Instantiate solver first to access DG0 space W, then build initial density
    temp_W = MFGFEMSolver(domain, []).W
    m0 = csg.build_gaussian_density(temp_W, [tuple(cfg["start_blob"])])

    populations = [{
        "name": "aerial_swarm",
        "m0": m0,
        "goals": [tuple(cfg["goal_position"])],
        "goal_cost_weight": cfg["goal_cost_weight"],
        "self_congestion": cfg["self_congestion"],
    }]

    solver = MFGFEMSolver(
        domain=domain,
        populations=populations,
        T=cfg["T"],
        Nt=cfg["Nt"],
        nu=cfg["nu"],
        thetaUM=cfg["relaxation_theta"],
    )
    solver.run_picard_system(max_iters=cfg["max_iters"], tolerance=cfg["tolerance"])
    solver.export_vtx(out_dir)

    if domain.comm.size == 1:
        plotter = MFGPlotter3D(csg, solver)
        centroids = plotter.compute_centroids()
        print(f"Centroid moved: {centroids[0]} -> {centroids[-1]}")
        plotter.render_slice_png(
            out_dir / "final_slice_z15.png",
            frame=-1,
            slice_z=15.0,
            start_pos=tuple(cfg["start_blob"][:3]),
            goal_pos=tuple(cfg["goal_position"]),
        )


if __name__ == "__main__":
    main()
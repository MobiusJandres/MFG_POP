# mfgames

A Python library for solving **Mean Field Games (MFG)** with applications to multi-agent coordination, crowd dynamics, and multi-population interactions. Supports neutral public-facing scenarios such as traffic flow optimization, transit coordination, moving-target tracking, urban skybridge flow, and competitive or cooperative population systems. Built with Numba-accelerated finite difference solvers for 2D grids alongside an unstructured 3D finite-element solver stack (`dolfinx`, Gmsh, and PyVista).

## Overview

**mfgames** implements numerical solvers for coupled Hamilton-Jacobi-Bellman (HJB) and Kolmogorov-Fokker-Planck (KFP) partial differential equation systems using Picard iteration. The library models large agent populations as continuous density fields evolving under optimal control strategies with congestion effects, multi-population coupling, capacity-limited destinations, and dynamic reactive targets.

### What Problems Does It Solve?

- **Crowd & Transit Flow**: Model movement through static or moving openings and building canyons with congestion penalties and capacity-limited hubs
- **Multi-Population Interactions**: Couple multiple agent populations with distinct objectives, self-congestion, and cross-population interaction matrices
- **Spatial & 3D Geometry Scenarios**: Handle MovingAI benchmark maps in 2D and volumetric tetrahedral meshes with building obstacles in 3D

## Features

- **Representative Workflows**:
  - Crowd and transit flow with static or moving exits/hubs
  - Dynamic-target scenarios using reactive (crowd-repelled) or prescribed goal trajectories
  - Multi-population games with coupled dynamics and 3D urban skybridge transit

- **Flexible Goal & Hub Types**:
  - Stationary goals and capacity-limited hubs with saturation tracking and optional post-saturation freezing
  - Prescribed trajectories (user-defined parametric paths)
  - Reactive moving targets (`evader` kinematics driven by local crowd density repulsion)

- **Numerics**:
  - 2D finite difference scheme with Numba JIT compilation for sparse matrix assembly
  - 3D `dolfinx` finite-element / finite-volume Picard solver over Gmsh tetrahedral meshes
  - Implicit time-stepping schemes with upwind discretization and Picard under-relaxation

- **YAML-Driven Configuration**: Declarative experiment setup with support for mathematical expressions in goal trajectories and multi-population settings

- **Comprehensive Visualization & Video Export**:
  - 2D density and value-function heatmaps, snapshot dashboards, and GIF/MP4 animations
  - 3D off-screen PyVista slice rendering with `-grad(u)` velocity glyphs, obstacle wireframes, centroid paths, and capacity-saturation markers
  - Reusable 3D trajectory video rendering (`video_3d.py`) supporting single or side-by-side layouts, camera azimuth orbit, multi-population `.npz` archives, and automatic `.gif` fallback when MP4 encoding is unavailable

## Mathematical Background

Mean Field Games model large populations of rational agents making optimal decisions in a congested environment. The system is described by:

**Hamilton-Jacobi-Bellman (HJB) Equation** (optimal control):
```
∂u/∂t + ν Δu - H(x, m, ∇u) = -g(x)
```

**Kolmogorov-Fokker-Planck (KFP) Equation** (density evolution):
```
∂m/∂t - ν Δm - div(m ∇_p H(x, m, ∇u)) = 0
```

Where:
- `u(x,t)`: Value function (cost-to-go toward goals)
- `m(x,t)`: Population density distribution
- `H(x,m,p)`: Hamiltonian encoding control cost and congestion effects
- `g(x)`: Running cost (distance to goals, obstacle and congestion penalties)
- `ν`: Diffusion coefficient (stochastic dispersion)

The **congestive Hamiltonian** used in the 2D finite difference solver:
```
H(x, m, p) = -8|p|²/(1+m)^(3/4) + 1/3200
```

This models agents moving toward lower-cost regions while slowing down in higher-density areas.

### Numerical Scheme

- **2D Spatial & Temporal Discretization**: 5-point finite difference stencil on Cartesian grids; implicit backward Euler for HJB and implicit forward Euler for KFP
- **3D Discretization**: Unstructured tetrahedral meshes via Gmsh (`CSGDomain3D`) solved with `MFGFEMSolver` in `dolfinx`
- **Coupling**: Picard iteration alternates solving HJB (backward in time) and KFP (forward in time) with under-relaxation until convergence
- **Boundary Conditions**:
  - Dirichlet conditions at designated exits (`u = 0` in 2D exit modes)
  - Neumann (zero-flux / reflective) behavior at domain boundaries and solid obstacles

## Application Domains

This library provides a general mathematical framework applicable to diverse coordination problems while keeping interfaces and examples domain-neutral:

### Civilian & Research Applications
- **Urban Planning**: Transit corridor design, pedestrian and commuter flow optimization
- **Transportation**: Traffic management, shuttle/pod coordination, multi-level skybridge routing
- **Ecology**: Wildlife migration modeling, resource-avoidance and movement dynamics
- **Robotics**: Multi-robot coordination, group path planning, dynamic target tracking
- **Economics**: Market dynamics, congestion pricing, resource allocation games
- **Crowd Management**: Venue flow planning, hub capacity analysis, public safety

### Mathematical Framework
The underlying Mean Field Games theory is domain-agnostic. The same numerical solvers apply across scenarios by adjusting initial conditions, population couplings, goal configurations, and cost functions. Mission- or team-specific scenario semantics belong in downstream application layers rather than in this public engine.

## Installation

Working with **`uv`** is the default approach across platforms, while **`pixi`** is recommended on macOS when managing compiled MPI / PETSc / FEniCSx (`dolfinx`) / Gmsh / PyVista dependencies cleanly.

### Requirements

- Python ≥ 3.13, < 3.15
- Core 2D dependencies: `numpy`, `scipy`, `numba`, `matplotlib`, `pyyaml`, `pillow`, `imageio`
- Optional 3D dependencies (`fem3d` extra): `gmsh`, `fenics-dolfinx`, `ufl`, `mpi4py`, `petsc4py`, `pyvista`, `ipywidgets`
- Optional dev tools (`dev` group): `pytest`, `pytest-cov`, `mypy`, `ruff`

### Using `uv` (Default)

```bash
# Clone the repository
git clone https://github.com/c-JAndres/MFG_POP.git
cd MFG_POP

# Create virtual environment and install core dependencies with uv
uv sync

# Optional: Install 3D FEM/FVM and PyVista visualization dependencies
uv sync --extra fem3d

# Optional: Install development and testing tools (pytest, mypy, ruff)
uv sync --group dev

# Activate the virtual environment (or prefix commands with `uv run`)
source .venv/bin/activate
```

### Using `pixi` (Recommended on macOS)

On macOS (`osx-arm64`), `pixi` is the recommended way to provision the full scientific stack—including MPI (`openmpi`), PETSc, `dolfinx`, Gmsh, and PyVista—in a reproducible environment without manual system library setup:

```bash
# Install pixi if not already installed (https://pixi.sh)
# Then install the default environment from the repository
pixi install

# Run scripts, tests, or CLI tools inside the pixi environment
pixi run python examples/run_3d_skybridge_transit.py
pixi run pytest tests/test_3d_numerical_consistency.py -v
```

### Using `pip`

```bash
pip install -e .

# Optional: Install 3D solver and PyVista visualization support
pip install -e ".[fem3d]"

# Optional: Install development tools
pip install -e ".[dev]"
```

## Quick Start

### Basic 2D Flow & Evacuation

```python
from mfgames import MAP2PDE, MFGSolver, MFGPlotter

# Define spatial domain
mesh = MAP2PDE(Lx=50.0, Ly=50.0, Nx=75, Ny=75)
mesh.build_spatial_mesh()

# Configure solver
solver = MFGSolver(
    pde_mesh_data=mesh,
    T=100.0,            # Simulation time (seconds)
    Nt=600,             # Time steps
    thetaUM=0.1,        # Relaxation parameter
    goals_are_exits=True,
    obstacle_penalty=500.0
)

# Run Picard iteration
solver.run_picard_system(max_iters=25)

# Visualize results
plotter = MFGPlotter(mesh, solver)
plotter.plot_snapshots(output_file="results.png")
plotter.create_movie(frame_dir="frames", output_file="simulation.gif", fps=15)
```

### Running Example Scripts

The repository includes ready-to-run examples for 2D and 3D workflows:

```bash
# 1. 2D flow / exit dynamics (50m × 50m domain)
uv run python examples/run_mfg_traffic.py

# 2. 2D dynamic coordination on MovingAI maps
uv run python examples/run_map_simulation.py

# 3. 2D generalized multi-population example
uv run python examples/run_2pop.py

# 4. 3D simulation with optional video rendering
uv run python examples/run_3d_simulation.py --make-video

# 5. 3D multi-population urban skybridge transit scenario
uv run python examples/run_3d_skybridge_transit.py --config configs/mfg_3d_skybridge_transit.yml
```

## Examples

### 1. Flow & Exit Dynamics (`examples/run_mfg_traffic.py`)

Models density evolution through openings with congestion effects.

**Key Features**:
- Static or moving opening trajectories (configurable via YAML)
- Tunable obstacle potential
- Optional mass absorption at exits (`goals_are_exits=True`)

**Configuration** (`configs/mfg_traffic.yml`):
```yaml
room_width: 50.0
room_height: 50.0
Nx: 75
Ny: 75
T: 100.0
Nt: 600
max_iters: 25
obstacle_penalty: 500.0
goals_are_exits: true
```

**Outputs**: Density evolution animation, value function snapshots, dashboard plots.

### 2. Dynamic Multi-Agent Coordination (`examples/run_map_simulation.py`)

Models populations interacting with dynamic goals that respond to agent density distributions. Goals adjust trajectories based on repulsive potential fields, enabling scenarios such as adaptive route selection, wildlife movement with avoidance behavior, and congestion-responsive routing.

**Key Features**:
- Moving goals react to local density distribution
- Heterogeneous goal types (stationary, prescribed paths, reactive)
- MovingAI map import for realistic obstacle layouts
- Tunable obstacle potential depending on scenario

**Configuration** (`configs/map_simulation.yml`):
```yaml
map_file: "MAP2PDE/Maps/AcrosstheCape.map"
scen_file: "MAP2PDE/Scenarios/AcrosstheCape_1g.map.scen"
room_width: 768.0
room_height: 768.0
Nx: 100
Ny: 100
T: 5.0
Nt: 150
goals_are_exits: false
obstacle_penalty: -50000.0

goals:
  - type: "evader"
    position: [100.0, 700.0]
    v_max: 25.0
  - type: "evader"
    position: [700.0, 700.0]
    v_max: 25.0
```

**Outputs**: Reactive goal trajectory overlays, crowd density heatmaps, animated dynamics.

#### Reactive Goal Dynamics: Repulsive Force Model

The dynamic goal mode uses a computationally efficient **repulsive force model** for goals that respond to density distributions. This approach enables reactive behavior without solving nested game-theoretic optimal control problems.

**Reactive Goal Implementation** (`mfgames/objectives.py`):

1. **Repulsive Force Calculation**:
   ```python
   # Compute inverse-square repulsion from density field
   F_x = Σ_grid [(x_goal - x_i) / (dist² + ε)] * m(x_i)
   F_y = Σ_grid [(y_goal - y_i) / (dist² + ε)] * m(x_i)
   ```
   where `m(x_i)` is the density at grid point `i`, and `ε = 1e-3` prevents singularities.

2. **Velocity Normalization**:
   ```python
   # Normalize direction and scale by maximum velocity
   v = (F / ||F||) * v_max
   y_new = y_old + v * Δt
   ```

3. **Integration with MFG Solver**:
   - Each Picard iteration: HJB → KFP → **Goal Update** → repeat
   - Population solves full HJB-KFP system with dynamic goal `y(t)`
   - Goals respond myopically to current density distribution
   - Under-relaxation applied to trajectories: `y^(k) = θ·y_new + (1-θ)·y^(k-1)`

**Physical Interpretation**:

The reactive goal moves **directly away from the weighted center of mass** of nearby density. Closer mass contributes more strongly (inverse-square law), creating a movement away from dense clusters similar to electrostatic repulsion.

**Comparison to Full Game-Theoretic Framework**:

A full **Major-Minor Mean Field Game** formulation (not currently implemented) would include:

- **Goal cost functional**: Minimize cumulative exposure to crowd dynamics + control effort penalty
- **Pontryagin's Maximum Principle**: Derive optimal velocity via costate (adjoint) equations
- **Backward-forward coupling**: Costate integrated backward from terminal cost, trajectory forward from initial position
- **Nash Equilibrium**: Both population and reactive goals optimally respond to each other

**Current Heuristic Benefits**:
- **Fast**: One force summation per moving goal per timestep
- **Intuitive**: Clear physical interpretation (repulsive force)
- **Stable**: No nested optimization or adjoint solvers required
- **Tunable**: Single parameter `v_max` controls reactive-goal speed

**Full Optimal Control Trade-offs**:
- **Optimal**: Game-theoretically provable best response
- **Foresight**: Plans over full time horizon with terminal objectives
- **Complex**: Requires costate solver, terminal cost specification, control penalty tuning
- **Expensive**: Backward adjoint integration at each Picard iteration

**Practical Use Cases**:

The repulsive force model is well-suited for:
- Interactive multi-agent coordination scenarios
- Real-time simulation and decision support systems
- Dynamic routing with congestion-responsive destinations
- Wildlife ecology (modeling species movement and avoidance)
- Crowd flow planning with mobile service points
- Traffic routing with adaptive signals

For applications requiring provable optimality or formal game-theoretic guarantees, implementing the full Major-Minor framework (costate equations, terminal costs, Pontryagin's Principle) is the recommended extension.

**Configuration**:
```yaml
goals:
  - type: "evader"
    position: [x, y]      # Initial goal position
    v_max: 25.0           # Maximum reactive-goal velocity (m/s)
```

### 3. Generalized Multi-Population Example (`examples/run_2pop.py`)

Couples two distinct populations with separate goals and interaction costs.

**Key Features**:
- Independent initial Gaussian blobs for each population
- Separate goal configurations
- Coupled dynamics via interaction Hamiltonian
- Synchronized visualization of both populations

**Configuration** (`configs/mfg_2pop.yml`):
```yaml
pop1_blobs: [[400.0, 575.0, 40.0, 5.0]]  # [x, y, sigma, amplitude]
pop2_blobs: [[400.0, 175.0, 40.0, 5.0]]
pop1_goals: []
pop2_goals: [[400.0, 700.0]]
T: 5.0
Nt: 150
max_iters: 15
```

**Outputs**: Printed solver diagnostics for multiple populations and a compact generalized solve example.

### 4. Multi-Population 3D Urban Skybridge Transit (`examples/run_3d_skybridge_transit.py`)

Demonstrates the 3D `dolfinx` / Gmsh / PyVista solver stack on a multi-level building geometry with two coupled populations (`commuter_pods` and `service_vehicles`), cross-population interaction weights, capacity-limited 3D hubs with saturation tracking and post-saturation position freezing, a dynamic crowd-repelled target node, VTX (`.bp`) export, `trajectory_data.npz` serialization, and optional video rendering.

## Package Structure

```
src/mfgames/
├── __init__.py          # Package exports and overview
├── config.py            # Solver configuration options
├── problem.py           # MFGSolver, MFG2PopSolver, MFGShadowLeaderSolver, Population
├── solvers.py           # solveFP_2D, solveHJB_withM (low-level 2D PDE solvers)
├── numerics.py          # Numba-compiled matrix assembly and FD operators
├── geometry.py          # MAP2PDE, MFGTrafficGeometry (2D spatial grids, obstacles)
├── geometry_3d.py       # CSGDomain3D (3D Gmsh tetrahedral meshes and obstacles)
├── fem_solver.py        # MFGFEMSolver (3D coupled HJB-KFP solver)
├── objectives.py        # Goal (stationary, prescribed, and reactive goal management)
├── plotting.py          # MFGPlotter, plot_snapshot, plot_progression (2D)
├── plotting_3d.py       # MFGPlotter3D (3D slice and trajectory rendering)
└── video_3d.py          # Off-screen 3D trajectory video rendering utilities
```

### Module Overview

- **`problem.py`**: Object-oriented 2D solvers wrapping the Picard iteration workflow
  - `MFGSolver`: Single-population flow and dynamic coordination
  - `MFG2PopSolver`: Two-population coupled system
  - `MFGShadowLeaderSolver`: Best-response solver with frozen leader trajectories
  - `Population`: Per-population configuration and state container

- **`solvers.py`**: Low-level 2D PDE solution routines called by `MFGSolver`
  - `solveFP_2D()`: Forward Fokker-Planck density evolution
  - `solveHJB_withM()`: Backward Hamilton-Jacobi value function with Newton iteration

- **`numerics.py`**: Numba-accelerated 2D finite difference operators
  - `compute_FP_matrix_entries()`: Sparse COO assembly for KFP transport
  - `compute_HJB_matrix_entries()`: Sparse COO assembly for HJB system
  - `getFnU_2D()`: Nonlinear residual for Newton solver

- **`geometry.py` & `geometry_3d.py`**: Spatial domain setup
  - `MAP2PDE`: Import MovingAI maps, set custom initial densities, define goals
  - `MFGTrafficGeometry`: Rectangular domains for flow scenarios
  - `create_moving_door_mask()`: Time-varying exit boundary conditions
  - `CSGDomain3D`: 3D constructive solid geometry and tetrahedral mesh builder

- **`fem_solver.py`**: 3D Mean Field Game solver (`MFGFEMSolver`)
  - Coupled backward HJB and forward KFP solves across multiple 3D populations
  - Supports cross-population interaction matrices, shared or per-population hub capacity limits, and VTX (`.bp`) trajectory export

- **`objectives.py`**: Dynamic goal and hub management
  - `Goal`: Heterogeneous goal handler (stationary, prescribed, reactive moving targets, capacity saturation, and freezing)

- **`plotting.py`, `plotting_3d.py`, & `video_3d.py`**: Visualization and animation toolkit
  - `MFGPlotter`: 2D heatmaps, snapshots, GIF/MP4 animations
  - `MFGPlotter3D`: 3D slice rendering with `-grad(u)` glyphs, obstacles, and centroids
  - `video_3d.py`: Off-screen 3D video generation (`render_3d_video_from_trajectories`, `render_3d_video_from_vtx`, `render_3d_video_from_solver`) with side-by-side layout, camera orbit, multi-population `.npz` support, and `.gif` fallback

## Configuration

All example scripts use YAML configuration files for declarative experiment setup.

### Common Configuration Parameters

```yaml
# Experiment metadata
exp_name: "my_experiment"
run_name: "test_run"
results_dir: "results"

# Spatial domain
room_width: 50.0
room_height: 50.0
Nx: 75                    # Grid points in x
Ny: 75                    # Grid points in y

# Time discretization
T: 100.0                  # Simulation duration (seconds)
Nt: 600                   # Number of timesteps

# Solver parameters
max_iters: 25             # Picard iterations
relaxation_theta: 0.1     # Under-relaxation (0 < θ < 1)

# Physical parameters
obstacle_penalty: 500.0   # Obstacle repulsion strength
goals_are_exits: true     # Whether goals absorb mass
```

### Dynamic Goal Trajectories

Goals can follow parametric paths using mathematical expressions:

```yaml
goals:
  - type: "prescribed"
    position: [100.0, 100.0]
    path_x: "100.0 + 50.0 * sin(2 * pi * t / T)"
    path_y: "100.0 + 50.0 * cos(2 * pi * t / T)"
```

Expressions support:
- `t`: Current time
- `T`: Total simulation time
- `room_width`, `room_height`: Domain dimensions
- Standard math functions: `sin`, `cos`, `exp`, `sqrt`, `pi`

## API Overview

### Key Classes

#### `MFGSolver`

Main solver for single-population 2D systems.

```python
solver = MFGSolver(
    pde_mesh_data,           # Geometry object (MAP2PDE or MFGTrafficGeometry)
    T=100.0,                 # Simulation time
    Nt=600,                  # Time steps
    thetaUM=0.1,             # Relaxation parameter
    door_mask_3d=None,       # 3D array for time-varying exits
    goal_configs=None,       # List of goal dictionaries
    goals_are_exits=False,   # Whether to absorb mass at goals
    obstacle_penalty=-500.0, # Obstacle potential strength
    running_cost_weight=0.01 # Distance cost scaling
)

solver.run_picard_system(max_iters=25)  # Execute solver
```

**Attributes**:
- `solver.M`: Density array `(Nt+1, Nx, Ny)`
- `solver.U`: Value function array `(Nt+1, Nx, Ny)`
- `solver.goal`: Goal manager (if goals configured)

#### `MAP2PDE`

Geometry handler for MovingAI maps and custom initial conditions.

```python
mesh = MAP2PDE(
    map_filepath="path/to/map.map",
    scen_filepath="path/to/scenario.scen",
    Lx=768.0,
    Ly=768.0,
    Nx=100,
    Ny=100,
    custom_goals=[...]
)

mesh.parse_files(num_agents=50)
mesh.build_spatial_mesh()

# Customize initial density
mesh.set_custom_initial_blobs([(x, y, sigma, amplitude), ...])
```

#### `MFGPlotter`

2D visualization toolkit for generating plots and animations.

```python
plotter = MFGPlotter(pde_mesh_data=mesh, solver_instance=solver)

# Generate dashboard with multiple time snapshots
plotter.plot_snapshots(output_file="dashboard.png")

# Export density frames
plotter.save_density_frames(output_dir="frames/")

# Create animation
plotter.create_movie(frame_dir="frames/", output_file="anim.gif", fps=15)
plotter.save_mp4(filename="anim.mp4", fps=30)  # Requires imageio
```

### Key Functions

#### Low-Level 2D PDE Solvers

```python
from mfgames.solvers import solveFP_2D, solveHJB_withM

# Solve Fokker-Planck equation forward in time
M_new = solveFP_2D(M_prev, U_field, omask, door_mask, Nx, Ny, Dx, Dy, Dt)

# Solve Hamilton-Jacobi-Bellman backward in time with Newton iteration
U_new = solveHJB_withM(
    U_prev, M_field, omask, door_mask, running_cost,
    Nx, Ny, Dx, Dy, Dt, tol=1e-8, max_newton_iters=10
)
```

## Performance

### Numba JIT Compilation

All performance-critical 2D functions are decorated with `@jit(nopython=True, cache=True)`:

- **First run**: ~30 seconds compilation time (cached for subsequent runs)
- **Subsequent runs**: Near-C performance for sparse matrix assembly and FD operators
- **Sparse solvers**: `scipy.sparse.linalg.spsolve` for large linear systems

### Typical Performance

On a modern CPU (example: Intel i7-9700K):

| Scenario | Grid Size | Time Steps | Picard Iters | Runtime |
|----------|-----------|------------|--------------|---------|
| Traffic / Flow | 75×75 | 600 | 25 | ~2 min |
| Dynamic Coordination | 100×100 | 150 | 15 | ~3 min |
| 2-Population | 75×75 | 150 | 15 | ~4 min |

**Optimization Tips**:
- Increase `relaxation_theta` (0.1 → 0.3) for faster convergence at risk of instability
- Reduce grid resolution for prototyping (Nx=50 is ~4× faster than Nx=100)
- Use fewer Picard iterations for debugging (10 iters sufficient for qualitative behavior)

## Dependencies

### Core Dependencies

```
numpy >= 1.24.0        # Array operations and linear algebra
scipy >= 1.10.0        # Sparse matrix solvers
numba >= 0.57.0        # JIT compilation for performance
matplotlib >= 3.7.0    # Visualization
pyyaml >= 6.0          # Configuration file parsing
pillow >= 9.5.0        # Image processing
imageio >= 2.30.0      # Video export
```

### Optional Dependencies

```
gmsh >= 4.11.0         # 3D geometry and tetrahedral meshing (fem3d)
fenics-dolfinx >= 0.8.0# 3D finite-element PDE solver (fem3d)
ufl >= 2024.1.0        # Unified Form Language (fem3d)
mpi4py >= 3.1.4        # MPI bindings for parallel/3D runs (fem3d)
petsc4py >= 3.20.0     # PETSc linear/nonlinear solvers (fem3d)
pyvista >= 0.42.0      # 3D off-screen visualization and video (fem3d)
ipywidgets >= 8.0.0    # Interactive notebook widgets (fem3d)
pytest >= 7.0.0        # Testing framework (dev)
pytest-cov >= 4.0.0    # Coverage reporting (dev)
mypy >= 1.5.0          # Static type checking (dev)
ruff >= 0.1.0          # Linting and formatting (dev)
```

Install optional dependencies with `uv`:
```bash
uv sync --extra fem3d  # Add 3D FEM and PyVista support
uv sync --group dev    # Add development and testing tools
```

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

## Citation

If you use this library in academic work, please cite:

```bibtex
@software{mfgames2024,
  title = {mfgames: Mean Field Games Library for Crowd Dynamics},
  year = {2026},
  url = {https://github.com/c-JAndres/MFG_POP}
}
```

## Acknowledgments

- Mean Field Games formulation based on [Lasry-Lions 2007] and [Achdou-Capuzzo-Dolcetta 2010]
- MovingAI map format from [Nathan Sturtevant's pathfinding benchmarks](https://movingai.com/benchmarks/)
- Numerical schemes adapted from [Achdou et al. 2012] finite difference methods for MFG

## Contact

For questions, bug reports, or feature requests, please open an issue on the repository or contact the maintainers at `your.email@example.com`.

---

**Project Status**: Active development — API subject to change

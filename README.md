# ML-Based Model for Drag and SRP

A machine learning-based model for computing atmospheric drag and Solar Radiation Pressure (SRP) on satellites using advanced ray tracing techniques, with ANN surrogates for host and ESP32 propagation.

## 🚀 Features

- **Ray Tracing Engine**: High-performance ray tracing for satellite geometry analysis
- **ANN Surrogates**: Compact MLPs for drag and SRP force/torque coefficients
- **Orbit & Attitude Propagation**: Host RK45/RK4 campaigns under `simulations/`
- **ESP32 Export**: Convert trained weights to Arduino C via `scripts/esp32_export.py`
- **On-device Harness**: Fixed-step RK4 propagation and timing on ESP32 (`esp32code/`)
- **SRP / Drag Validation**: Tools for validating models against ray-traced references

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-capable GPU for accelerated computations
- (Optional) Arduino IDE / PlatformIO for building `esp32code/`

## 🔧 Installation

### 1. Clone the repository

```bash
git clone https://gitlab.com/align-nu/ml-base-model-for-drag-and-srp.git
cd ml-base-model-for-drag-and-srp
```

### 2. Create a virtual environment

**On Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 📦 Project Structure

```
ml-base-model-for-drag-and-srp/
├── core/                       # Ray tracing, drag/SRP models, ANN tools, propagation
│   ├── optimal_ray_tracing.py
│   ├── drag_models.py
│   ├── srp_models.py
│   ├── ann_tools.py
│   ├── orbit_propagation.py    # Orbit / attitude RK45 & RK4
│   ├── density_model.py
│   └── ...
├── models/                     # Satellite geometries and meshes
├── simulations/                # Host ANN vs GT / N-plate propagation campaigns
│   ├── sim_01_drag_force.py
│   ├── sim_02_drag_torque.py
│   ├── sim_03_srp_force.py
│   ├── sim_04_srp_torque.py
│   ├── sim_05_coupled.py
│   └── ...
├── scripts/                    # Utilities (export, fetch, calibration, benches)
│   └── esp32_export.py         # ANN dumps → Arduino C for esp32code/
├── esp32code/                  # ESP32 Arduino sketch (MLP + RK4 harness)
│   └── main/
│       ├── main.ino
│       └── src/                # mlp, propagate, drag/srp suites, weight files
├── validation/                 # Reference / validation helpers
├── results/                    # Datasets, optimization dumps, simulation outputs
├── create_training_data_stl.py
├── create_training_data_simple.py
├── optimal_ann_parallel_v2.py
├── comparing_model_ann.py
├── compare_esp32_host.py       # Host RK4 vs ESP32 finals
├── requirements.txt
└── README.md
```

## 🎯 Usage

### 1. Creating datasets

```
create_training_data_stl.py      # Training data from STL
  - Input: res_x, res_y, N_SAMPLES
  - Output: ./results/data/{MODEL_NAME}

create_training_data_simple.py   # Training data from PyVista PolyData
  - Input: geometry, res_x, res_y, N_SAMPLES
  - Output: ./results/data/{MODEL_NAME}
```

### 2. Training ANN

```
optimal_ann_parallel_v2.py
  - Input: DATA_PATH, PERTURBATION_STATE, EPOCHS
  - Output: ESP32 weight dumps (*.txt) and model.pkl under
            results/optimization/{MODEL_NAME}/{STATE}/config_*/
```

### 3. Host simulations (`simulations/`)

Run ANN vs ground-truth (ray-traced mesh / N-plate) propagation for drag and SRP:

| Script | Purpose |
|--------|---------|
| `sim_01_drag_force.py` | Drag force — orbit propagation |
| `sim_02_drag_torque.py` | Drag torque — attitude propagation |
| `sim_03_srp_force.py` | SRP force — orbit propagation |
| `sim_04_srp_torque.py` | SRP torque — attitude propagation |
| `sim_05_coupled.py` | Coupled force/torque cases |
| `plot_pareto.py` | Pareto / optimization plots |
| `test_dt_convergence.py` | Step-size convergence checks |

Example:

```bash
python simulations/sim_01_drag_force.py
```

Results are written under `results/simulations/{DATASET}/{sim_name}/`.

### 4. Simulation comparison (legacy helper)

```
comparing_model_ann.py
  - Input: mesh_path, config_path, model_name_path, n_orbits
  - Output: ./results/example_basic/{MODEL_NAME}/{PERTURBATION_STATE}/
```

### 5. Scripts (`scripts/`) and ESP32 export

`scripts/` holds supporting utilities (model fetch, calibration, benches, inertia, etc.). The critical bridge to on-device code is **`scripts/esp32_export.py`**.

After training, ANN weight dumps live under
`results/optimization/<data>/<state>/config_<config>/seed_*/`.
`esp32_export.py` converts those dumps into Arduino-compatible C sources under
`esp32code/main/src/`:

- `W_*.c` weight files per state and seed (`drag/` and `srp/`)
- regenerated `nets.c` / `nets.h` tables (`DRAG_F`, `DRAG_T`, `SRP_F`, `SRP_T`)
- creates `mlp.h` only if missing; **never** overwrites `mlp.c` or `main.ino`

```bash
python scripts/esp32_export.py --config 7 --data cubesat_6u_deploy_data_500_sample_50000
```

You must run this export (with the matching `--config` and `--data`) before building or flashing `esp32code/`, otherwise the firmware will not use the latest trained networks.

### 6. ESP32 firmware (`esp32code/`)

Arduino project that runs the compact MLP surrogates on-device with a fixed-step RK4 harness (orbit and attitude), NRLMSISE-00 density for drag cases, and Serial reporting of per-seed finals, statistics, and µs/step.

Layout:

```
esp32code/main/
├── main.ino              # Entry: runs statistic, drag, and SRP suites
└── src/
    ├── mlp.c / mlp.h     # Fixed MLP architecture (config 7: 3→8×4→3, tanh)
    ├── nets.c / nets.h   # Generated pointer tables (from esp32_export.py)
    ├── propagate.c/.h    # Fixed-step RK4
    ├── drag.c/.h         # Drag force/torque test suites
    ├── srp.c/.h          # SRP force/torque test suites
    ├── nrlmsise-00*      # Atmospheric density
    ├── statistic.*       # Aggregate / timing helpers
    ├── drag/W_drag_*.c   # Exported drag networks
    └── srp/W_srp_*.c     # Exported SRP networks
```

Workflow: train → `esp32_export.py` → open `esp32code/main` in Arduino / PlatformIO → flash ESP32 → compare Serial finals to host with `compare_esp32_host.py` (build with `ADVANCE_EPOCH=0` for a frozen-epoch match).

### Custom Ray Casting

```python
import pyvista as pv
import numpy as np
from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized

mesh = pv.read("models/Aqua+(B).stl")
mesh = mesh.triangulate().clean()

r_source = np.array([-1, 0, 0], dtype=float)
r_source /= np.linalg.norm(r_source)

results = compute_ray_tracing_fast_optimized(mesh, r_source, res_x=500, res_y=500)
print(f"Hit points: {len(results['hit_points'])}")
print(f"Pixel area: {results['pixel_area']}")
```

## 🔬 Example Workflow

1. **Load satellite geometry** (`models/` / `satellite_geometries`)
2. **Create training data** (`create_training_data_*.py`)
3. **Train ANN** (`optimal_ann_parallel_v2.py`)
4. **Run host simulations** (`simulations/sim_0X_*.py`)
5. **Export weights** (`scripts/esp32_export.py`)
6. **Flash and verify on ESP32** (`esp32code/`, optional `compare_esp32_host.py`)

## 🛠️ Development

### Running Tests

```bash
pip install pytest pytest-cov
pytest tests/
```

### Code Style

This project follows PEP 8 guidelines:

```bash
pip install black
black .
```

## 📊 Dependencies

Key dependencies include:

- `numpy` — Numerical computations
- `pyvista` — 3D visualization and ray tracing
- `scipy` — Scientific computing utilities
- `matplotlib` — Plotting and visualization
- `rich` — Terminal output formatting

See `requirements.txt` for the complete list.

## 📝 License

This project is licensed under the MIT License — see below for details:

```
MIT License

Copyright (c) 2025 Elias Obreque

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 👥 Authors

**Elias Obreque**  
📧 els.obrq@gmail.com

**Alice Hudson**  
📧 alicehudson09@gmail.com


## Citation

If you use this code in your research, please cite:

> Obreque, E., Hudson, A., Wicks, R. T., Khorchef, N., Scullion, E., Riaz, A., Binns, R., & Vernon, J. (2026). Compact neural network models for satellite drag and solar pressure propagation. *Astrodynamics*. https://doi.org/10.1007/s42064-026-0338-0

```bibtex
@article{obreque2026compact,
  title   = {Compact neural network models for satellite drag and solar pressure propagation},
  author  = {Obreque, El{\'\i}as and Hudson, Alice and Wicks, Robert T. and Khorchef, Nassima and Scullion, Eamon and Riaz, Amna and Binns, Richard and Vernon, Jethro},
  journal = {Astrodynamics},
  year    = {2026},
  month   = nov,
  doi     = {10.1007/s42064-026-0338-0},
  url     = {https://doi.org/10.1007/s42064-026-0338-0}
}
```

## 🙏 Acknowledgments

- PyVista team for the excellent 3D visualization library
- Contributors to the scientific Python ecosystem

## 📞 Contact & Support

For questions, issues, or contributions:

- 📧 Email: els.obrq@gmail.com
- 🐛 Issues: Open an issue in the project repository
- 💡 Feature Requests: Open an issue with the `enhancement` label

## 🚧 Project Status

**Active Development** — This project is actively maintained and welcomes contributions.

### Roadmap

- [ ] GPU acceleration support
- [ ] Additional satellite geometry examples
- [ ] Web-based visualization interface
- [ ] Docker containerization
- [ ] Comprehensive test coverage

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

Please ensure your code:

- Follows PEP 8 style guidelines
- Includes appropriate documentation
- Passes all existing tests
- Adds tests for new functionality

---

⭐ If you find this project useful, please consider giving it a star!

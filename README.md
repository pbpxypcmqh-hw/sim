# Ascend960 (`dav-920r1` / `dav_9201`) Simulation Setup Skill

Standalone skill for provisioning and operating an isolated
Ascend960 (`Ascend960DT_968B7` / `dav-920r1` / `dav_9201`) CA-model simulation
environment from scratch on Linux `x86_64`, without modifying any host CANN
installation.

## Repository Layout

```text
.
├── README.md                        # Overview & quick start
├── SKILL.md                         # Main agent skill & full runbook
└── scripts/
    ├── install_cann_960_sim.sh      # Isolated CANN 9.3.0 + dav_9201 + latest bisheng installer
    ├── camodel_npu_plugin.py        # Generic torch_npu shim over dav_9201 libruntime.so
    └── fix_dav9201_vsqrt.c          # Optional LD_PRELOAD workaround for dav_9201 VSQRT.f32 bug
```

## Quick Start for Agents

Point your coding agent at [SKILL.md](./SKILL.md) and specify which workload path you need:
- **Base only (Steps 0–3)**: Isolated `uv` venv + CANN 9.3.0 (`dav_9201/camodel` + `2026-11-24`+ `bisheng`) + frontend-agnostic smoke check.
- **Path A**: Direct CCE / C++ / AscendC (`libruntime.so`) or direct CANN `sim` replay.
- **Path B**: Generic PyTorch / Triton-Ascend (`npusim`/`cannsim` or `camodel_npu_plugin.py`).

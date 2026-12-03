---
name: ascend960-sim-setup
description: >-
  Self-contained skill to deploy and operate an isolated Ascend960
  (dav-920r1 / dav_9201) CA-model simulation environment from scratch on Linux
  x86_64 using public OBS and PyPI sources. Provides a frontend-agnostic base
  (uv venv, isolated CANN 9.3.0 with full dav_9201 camodel + fixed 2026-11-24+
  bisheng compiler, base smoke checks, optional LD_PRELOAD fix for the dav_9201
  VSQRT.f32 simulator bug, and logging, exception, and cycle reporting
  conventions), plus modular execution paths for (A) Direct CCE/C++/AscendC or
  direct CAMODEL sim replay, and (B) generic Triton-Ascend/PyTorch via
  npusim/cannsim or camodel_npu_plugin.py. Use this skill whenever setting up,
  migrating, verifying, or debugging an Ascend960 / dav-920r1 / dav_9201
  simulator environment on a new host.
---

# Ascend960 (`dav-920r1` / `dav_9201`) Simulation Environment Setup & Operations

> **Scope: Public-Source Standalone Deployment**
> Designed for **Linux `x86_64` hosts** with public OBS (`ascend-cann-open.obs.cn-north-4.myhuaweicloud.com`) and PyPI access — where pre-release Ascend960 `torch_npu` / `npusim` wheels are unavailable. It dynamically fetches the **latest daily CANN 9.3.0 build** from public OBS (only falling back to the newest package carrying `dav_9201/camodel` if the daily build omits it) and follows strict simulation logging, exception, and cycle-reporting discipline.

Complete **Steps 0–3 (Base Setup)** once, then follow **only** the workload path(s) you need (**Path A** or **Path B**).

| Path | Target Workload | Extra Dependencies Beyond Base |
| :--- | :--- | :--- |
| **Base (Steps 0–3)** | Isolated CANN 9.3.0 + `dav_9201` camodel + `bisheng` (`>= 2026-11-24`) | Linux `x86_64`, `uv`, `curl`, `perl`, `tar` |
| **Path A** | Direct CCE / C++ / AscendC (`libruntime.so`) or direct CANN `sim` replay | None |
| **Path B** | Generic PyTorch / Triton-Ascend (`npusim`/`cannsim` or `camodel_npu_plugin.py`) | PyTorch (`torch`), optional Triton-Ascend toolchain |

> **Mandatory Pre-Deployment Questions (Ask the User First — Do Not Guess)**
> Before downloading packages or installing anything, **ask the user** to clarify:
> 1. **Which stack / path is being used?**
>    - **Base only (Steps 0–3)**, **Path A** (Direct CCE / C++ / Direct CAMODEL `sim`), or **Path B** (**PyTorch / Triton-Ascend**)?
>    - Never pass `--with-triton-toolchain` unprompted.
> 2. **Reuse existing local toolchains or install fresh?**
>    - **If Path B**: Do you already have local `ascendnpu-ir` (`bishengir-compile`), `hivmc`, or `triton-ascend` installations on the host to reuse, or should the installer auto-download the latest public OBS builds (`--with-triton-toolchain`)?
>    - **For Base**: Reuse an existing host CANN 9.3.0 / Python venv (or conda env), or create a fresh isolated install?
> 3. **Install prefix, permissions & disk**: Confirm `INSTALL_PREFIX` (default `/opt/cann-9.3.0` requires root/sudo vs a user-writable dir), `WORKSPACE_ROOT`, and `WORKDIR` if `/tmp` has < 6 GiB free.
> 4. **Public OBS / mirror URLs**: Run `bash "$SKILL_DIR/scripts/install_cann_960_sim.sh" --discover-only` to show live-resolved daily URLs first; if OBS is unreachable, needs a proxy, or a specific build/local mirror is preferred, ask for the exact URL/path.
> 5. **Shared config edits**: If diagnostics require editing shared model configs (e.g. `exception_break_en`), ask before modifying.

---

## Step 0: Host Preflight & Configuration

Export these variables once and reuse them across all steps (override paths as needed):

```bash
export WORKSPACE_ROOT="${WORKSPACE_ROOT:-$HOME/ascend960-sim}"
export INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/cann-9.3.0}"
export VENV_DIR="${VENV_DIR:-$WORKSPACE_ROOT/.venv}"
export RUN_ROOT="${RUN_ROOT:-$WORKSPACE_ROOT/runs}"
export SKILL_DIR="${SKILL_DIR:-$(pwd)}"   # Directory containing this SKILL.md
```

Check host prerequisites:
1. **Arch & Disk**: `uname -m` must be `x86_64`. Require >= 15 GiB free (including ~4.5 GiB peak staging in `WORKDIR=/tmp/cann960_install`; override `WORKDIR` if `/tmp` is small).
2. **OBS Network Access**: verify outbound HTTPS access to `ascend-cann-open.obs.cn-north-4.myhuaweicloud.com` and preview live-resolved daily URLs:
   ```bash
   bash "$SKILL_DIR/scripts/install_cann_960_sim.sh" --discover-only
   ```
3. **RAM / Concurrency**: inspect `free -h`. `dav_9201` camodel instantiates 64 simulated cores + HBM/DDR models and uses ~6–7 GiB RAM per process (lowering `esl_top_thread_cnt` only lowers host thread count, not peak RAM). Ensure >= 7.5–8 GiB available RAM+Swap, run simulations strictly sequentially, and **never** overlap heavy builds with `dav_9201` camodel on <= 16 GiB hosts.
4. **System packages**: ensure `curl`, `perl`, `tar`, `python3` (>= 3.10), and `build-essential` (`gcc`, `g++`, `ldd`) are installed.
5. **`uv`**: install if missing (`curl -LsSf https://astral.sh/uv/install.sh | sh` and add `$HOME/.local/bin` to `PATH`).

---

## Step 1: Create `uv` Virtual Environment (First, With `--seed`)

Create the venv **before** installing CANN so `$VENV_DIR/bin/pip3` is guaranteed to exist for `cann-simulator --pylocal` even on a bare machine:

```bash
mkdir -p "$WORKSPACE_ROOT" "$RUN_ROOT"
PYTHON_BIN="$(command -v python3.11 || command -v python3)"
uv venv --seed --python "$PYTHON_BIN" --system-site-packages "$VENV_DIR"
uv pip install --python "$VENV_DIR/bin/python" pytest numpy
```

*(If using **Path B**, also ensure CPU PyTorch is available when not inherited from host site-packages:)*

```bash
"$VENV_DIR/bin/python" -c "import torch" 2>/dev/null || \
  uv pip install --python "$VENV_DIR/bin/python" \
    --index-url https://download.pytorch.org/whl/cpu torch
```

**Validate Step 1:**
```bash
"$VENV_DIR/bin/python" -c "import numpy, pytest; print('python:', __import__('sys').executable)"
"$VENV_DIR/bin/pip3" --version
```

---

## Step 2: Install Isolated CANN 9.3.0 + `dav_9201` CA Model + Fixed `bisheng`

### Package Sources (Dynamic Daily Discovery + Automatic Fallback)

Do **not** hardcode old dates when deploying on a new host. `scripts/install_cann_960_sim.sh` queries public OBS live in real time:

| Priority | Package Source | Public OBS / URL |
| :--- | :--- | :--- |
| **1 (Base, Primary)** | **Latest daily CANN 9.3.0 build** (`bisheng` + runtime + simulator; uses directly if `dav_9201/camodel` is included) | Auto-discovered newest `run/x86_64-linux/Ascend-cann-toolkit_9.3.0_linux-x86_64.run` under `CANN_BVERSION/CANN 9.3.0-*` |
| **2 (Base, Auto-fallback)** | **Newest fallback CANN 9.3.0 build** (only downloaded if the latest daily build still strips `dav_9201/camodel` or `Ascend960*.ini`) | Auto-discovered newest `Ascend-cann-toolkit_9.3.0_linux-x86_64.run` under `Triton_Innersource/npu-ir-dependence/CANN_9.3.0-*` |
| **3 (Path B optional)** | **Triton-Ascend toolchain** (`ascendnpu-ir`/`bishengir-compile`, `hivmc-a5`, `triton-ascend` wheel) — auto-installed with `--with-triton-toolchain` | Auto-discovered under `Triton_Innersource/CANN_NPU_IR/version/`, `Triton_Innersource/hivmc/latest/x86/`, and `triton-ascend-version/` |
| **Python / PyTorch (Path B)** | `uv` + CPU PyTorch wheel index (auto-installed in Step 1) | `https://astral.sh/uv/install.sh` / `https://download.pytorch.org/whl/cpu` |

Run [scripts/install_cann_960_sim.sh](./scripts/install_cann_960_sim.sh) (add `--with-triton-toolchain` only if you need **Path B** Triton-Ascend):

```bash
bash "$SKILL_DIR/scripts/install_cann_960_sim.sh" \
  --prefix "$INSTALL_PREFIX" \
  --venv "$VENV_DIR"
# Add `--with-triton-toolchain` to also auto-download ascendnpu-ir, hivmc-a5, and triton-ascend for Path B.
```

What this script does (without modifying any existing host CANN):
- Protects `/etc/Ascend/ascend_cann_install.info` via `trap` so any existing host CANN remains intact.
- **Queries public OBS live** to pick the **newest `CANN_BVERSION/CANN 9.3.0-*` daily build** and installs `cann-npu-runtime`, `cann-acl-extend`, `cann-bisheng-compiler`, and `cann-simulator`.
- **Automatic `dav_9201/camodel` check & fallback**: if that daily build already contains `dav_9201/camodel/libpem_davinci.so` and `Ascend960DT_968B7.ini`, installation finishes in 1 package. Only if the daily build strips them does it download the **newest available** fallback package to overlay `dav_9201/camodel` + `Ascend960*.ini` (while keeping the daily build's newer `bisheng`, runtime, and `libruntime_camodel.so`).
- Installs `cannsim`/`npusim` into `$VENV_DIR`, checks `ldd`, and runs automatic post-install checks for both the `bisheng` `VLDI #-64` compiler bug and the `dav_9201` `VSQRT.f32` simulator bug.
- Use `--discover-only` to inspect resolved URLs before downloading, or `--daily-url <URL>` / `--camodel-fallback-url <URL>` to pin a specific build/mirror.

**Validate Step 2:**
```bash
test -f "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel/libpem_davinci.so"
test -f "$INSTALL_PREFIX/cann/x86_64-linux/data/platform_config/Ascend960DT_968B7.ini"
"$INSTALL_PREFIX/cann/bin/bisheng" --version | head -n 2
```

---

## Step 3: Frontend-Agnostic Base Verification (No PyTorch / Triton Needed)

Verify `dav_9201` `libruntime.so` H2D/D2H roundtrip and record actual loaded `.so` SHA-256 via `/proc/self/maps` in an isolated run directory:

```bash
# Do not enable `set -u` before sourcing CANN's set_env.sh
source "$INSTALL_PREFIX/cann/set_env.sh"
source "$VENV_DIR/bin/activate"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/simulator/Ascend960DT_968B7/lib:${LD_LIBRARY_PATH:-}"
export CCEC="$ASCEND_HOME_PATH/bin/bisheng"

BASE_RUN="$(mktemp -d "$RUN_ROOT/base_smoke_XXXXXXXX")"
cd "$BASE_RUN"

python -u - <<'PY'
import ctypes, hashlib, os, sys
from pathlib import Path

rt = ctypes.CDLL("libruntime.so", mode=ctypes.RTLD_GLOBAL)
rt.rtSetDevice.argtypes = [ctypes.c_int32]
rt.rtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint16]
rt.rtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]

assert rt.rtSetDevice(0) == 0, "rtSetDevice(0) failed"
n = 16
src = (ctypes.c_float * n)(*[float(i + 1) for i in range(n)])
dst = (ctypes.c_float * n)()
dev = ctypes.c_void_p()
assert rt.rtMalloc(ctypes.byref(dev), ctypes.sizeof(src), 2, 0) == 0
assert rt.rtMemcpy(dev, ctypes.sizeof(src), src, ctypes.sizeof(src), 1) == 0
assert rt.rtMemcpy(dst, ctypes.sizeof(dst), dev, ctypes.sizeof(dst), 2) == 0
assert list(dst) == list(src), f"H2D/D2H mismatch: {list(dst)}"

seen = set()
for line in Path("/proc/self/maps").read_text().splitlines():
    parts = line.split()
    if len(parts) >= 6 and "camodel" in parts[5] and parts[5].endswith(".so") and parts[5] not in seen:
        seen.add(parts[5])
        sha = hashlib.sha256(Path(parts[5]).read_bytes()).hexdigest()[:16]
        print(f"LOADED: {parts[5]} sha256={sha}...")
print("BASE_CAMODEL_ROUNDTRIP: PASS")
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)  # Avoid dav_9201 background-thread teardown SIGSEGV
PY
```

**Expected:** `LOADED: .../dav_9201/camodel/libruntime_camodel.so ...` and `BASE_CAMODEL_ROUNDTRIP: PASS`.

---

## Workload Paths (Choose Only What You Need)

### Path A: Direct CCE / C++ / AscendC or Direct CAMODEL (`sim`) Replay

**A1. Compile & run CCE / C++ / ACL binaries against `dav_9201` `libruntime.so`:**
```bash
source "$INSTALL_PREFIX/cann/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/simulator/Ascend960DT_968B7/lib:${LD_LIBRARY_PATH:-}"
export CCEC="$ASCEND_HOME_PATH/bin/bisheng"

bisheng -xcce --cce-aicore-arch=dav-920r1-vec --cce-aicore-only -O2 -c kernel.cce -o kernel.o
"$ASCEND_HOME_PATH/bin/llvm-objdump" -d kernel.o | grep -E "(VLDI|VSTI).*#-64" || echo "OK: no VLDI/VSTI #-64 bug"
```

**A2. Direct CANN `sim` replay (when you already have matched `.bin`, `case/top.json`, queue/task/topology configs, and input data):**
Prepare an isolated run dir containing symlinks/copies of `sim`, `*.so`, `parameter*/`, `etc/`, `*.cfg`, `<model-config>.json`, `case/top.json`, and `case/payload/*` (**do not** wrap in `npusim record` and **do not** run inside `$INSTALL_PREFIX`):
```bash
source "$INSTALL_PREFIX/cann/set_env.sh" || exit 1
cd "$SIM_RUN" || exit 1
: "${MODEL_CONFIG:?Set MODEL_CONFIG to the actual model config JSON/TOML}"
test -x ./sim && test -f ./case/top.json && test -f "$MODEL_CONFIG" || exit 1
ulimit -n 65536 && ulimit -c 0
export NPU_USE_MODEL=1 ESL_HARDWARE_VERSION=0x1000 ESL_SOC_VERSION=Ascend960DT_968B7
export CAMODEL_CALL_TYPE=1 CAMODEL_CONFIG_PATH="$MODEL_CONFIG"
export LD_LIBRARY_PATH="./:${LD_LIBRARY_PATH:-}"
exec ./sim
```

---

### Path B: Generic PyTorch / Triton-Ascend (`npusim`/`cannsim` or `camodel_npu_plugin.py`)

**B1. Native `npusim`/`cannsim` (only when installed `torch_npu` and `npusim`/`cannsim` support `Ascend960`):**
```bash
source "$INSTALL_PREFIX/cann/set_env.sh"
source "$VENV_DIR/bin/activate"
export BISHENG_INSTALL_PATH="$ASCEND_HOME_PATH/bin" CANNSIM_NO_DELAY=1 TASK_QUEUE_ENABLE=0
SIM_MODULE="$(python -c 'import importlib.util as u; print("npusim.main" if u.find_spec("npusim") else "cannsim.main")')"
python -m "$SIM_MODULE" record --help | head -n 20

SIM_RUN="$(mktemp -d "$RUN_ROOT/triton_XXXXXXXX")"
export TRITON_CACHE_DIR="$SIM_RUN/triton-cache"
cd "$SIM_RUN" && ulimit -n 65536 && ulimit -c 0
status=0
python -u -m "$SIM_MODULE" record "python -u /abs/path/to/user_app.py" \
  -s Ascend960 -o "$SIM_RUN/profile" > "$SIM_RUN/run.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$SIM_RUN/exitcode"
```

**B2. Direct `dav_9201` `libruntime.so` + [scripts/camodel_npu_plugin.py](./scripts/camodel_npu_plugin.py) (default when public `torch_npu` lacks `Ascend960`):**
```bash
source "$INSTALL_PREFIX/cann/set_env.sh"
source "$VENV_DIR/bin/activate"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/simulator/Ascend960DT_968B7/lib:${LD_LIBRARY_PATH:-}"
export CCEC="$ASCEND_HOME_PATH/bin/bisheng"
export PYTHONPATH="$SKILL_DIR/scripts:${PYTHONPATH:-}"

SIM_RUN="$(mktemp -d "$RUN_ROOT/camodel_py_XXXXXXXX")"
export TRITON_CACHE_DIR="$SIM_RUN/triton-cache"
cd "$SIM_RUN"

# Pytest suite (add LD_PRELOAD="$WORKSPACE_ROOT/libfix_dav9201_vsqrt.so" if VSQRT.f32 bug is present):
python -m pytest -sv -p camodel_npu_plugin /abs/path/to/test_kernel.py -k "<case>"

# Standalone script (flush & os._exit(0) unless inspecting teardown with CAMODEL_ALLOW_TEARDOWN=1):
# python -u -c "import os, sys, camodel_npu_plugin, runpy; runpy.run_path('/abs/path/to/user_app.py', run_name='__main__'); sys.stdout.flush(); os._exit(0)"
```

---

## Common Operating Contract (All Paths)

1. **Per-run isolation & provenance**: Always run in a fresh `$RUN_ROOT/<run>` directory with isolated `TRITON_CACHE_DIR`. Verify the actual loaded model `.so` via `/proc/<pid>/maps` + SHA-256 (never trust env vars alone). Always read inner raw logs (`profile/npusim_*/npusim.log` or direct `sim` stdout) rather than truncated outer dashboards.
2. **4-axis verdict separation**: Always report separately: (a) compilation, (b) numerical accuracy vs CPU reference within original tolerance, (c) process exit status (natural exit vs teardown SIGSEGV; set `CAMODEL_ALLOW_TEARDOWN=1` to audit real teardown), and (d) host wall-clock vs device cycles.
3. **CA-model hardware log controls**: Redirect `./log_ca` and filter cores per run:
   ```bash
   mkdir -p "$SIM_RUN/ca_log"
   export CAMODEL_LOG_PATH="$SIM_RUN/ca_log" CORE_LOG_PATH="$SIM_RUN/ca_log" STARS_LOG_PATH="$SIM_RUN/ca_log" CORE_ENABLE_MASK=0x1
   ```
4. **FP exception abort diagnostics (`vec_err_div_by_zero_t0` / `vec_err_idata_inf_nan_t0`)**: Check raw logs for the actual loaded `Config file` path. Only in an isolated/authorized diagnostic run, back up byte-for-byte, temporarily set `[ARCH] exception_break_en = 0`, re-run the **same binary** (verify `.o`/`.npubin` SHA-256 unchanged) to distinguish masked-lane exceptions from real data bugs, and restore byte-for-byte in `finally`.
5. **Post-run cycle & estimated device time**: When CA-mode artifacts exist, read per-kernel `summary.json` (`kernel_info.kernel_total_clocks`), SQLite `KernelInfo` (`exec_time_ticks`, `frequency_ghz`), or decode `instr.bin` offline using the same package's `npusim.prof_demo` decoder, then compute:
   ```text
   estimated_time_ns = cycle / frequency_ghz
   estimated_time_us = cycle / frequency_ghz / 1000
   ```
   Cross-check `frequency_ghz` against model `aic_clk_frequency`/`aiv_clk_frequency`. Keep SDK instruction span (max−min across cores, never summed), task span, whole-chip cycle, raw `get_sys_cnt`, and host wall-clock strictly separate; report missing items explicitly instead of `0`.

---

## Known Pitfalls & 1-Second Diagnostics

1. **Pre-`2026-11-24` `ccec`/`bisheng` `VLDI`/`VSTI` `#-64` (`stride=2048 B`) overflow bug**:
   - On `dav-920r1-vec`, `VLDI`/`VSTI` immediate narrows to 7-bit signed `[-64, +63]` (32 B units, max `+2016 B`). Older `ccec`/`bisheng` folds `+2048 B` (`+64`) into `#-64` (`-2048 B`, e.g. `0x47020038`), causing `ub_addr_overflow` at `start_addr=0xfffff800`.
   - **Fix**: Use `2026-11-24`+ `bisheng` (default in `install_cann_960_sim.sh`) and `export CCEC="$ASCEND_HOME_PATH/bin/bisheng"`. Verify `llvm-objdump -d <kernel.o> | grep -E "(VLDI|VSTI).*#-64"` is empty.
2. **`dav_9201` CA-model `VSQRT.f32` (`sqrt_tier2polyalu`) sign-extension bug + optional `LD_PRELOAD` fix**:
   - In `CANN_9.3.0-1103`'s `dav_9201/camodel/libpem_davinci.so`, `_Z17sqrt_tier2polyaluRKjRK6OpInfoR13tagFPOpStatus` zero-extends (`mov 0x1c(%rsp), %eax` instead of `movslq`) the negative 32-bit quadratic polynomial term from its helper, injecting `+2^32` into the 64-bit sum. On odd true exponents (e.g. `[0.5, 1.0)`), multiplying by `0x2d413cd` (`sqrt(2)*2^25`) and shifting right by 30 produces an exact constant `-0x2fb0cc` ULP (`-0.1862915` on `[0.5, 1.0)`) error at all non-knot points, causing ~23–24.6% `rsqrt` error on affected rows (even exponents are unaffected because `(+2^32) >> 5` is masked off by `& 0x7fffff`).
   - **1-second check**:
     ```bash
     CANN_DIR="${INSTALL_PREFIX:-/opt/cann-9.3.0}/cann"
     LD_LIBRARY_PATH="$CANN_DIR/tools/simulator/dav_9201/camodel:$CANN_DIR/lib64" CANN_DIR="$CANN_DIR" \
     python3 -c 'import ctypes,os,struct,math; ctypes.CDLL("libc_sec.so",ctypes.RTLD_GLOBAL); fn=ctypes.CDLL(os.environ["CANN_DIR"]+"/tools/simulator/dav_9201/camodel/libpem_davinci.so")["_Z17sqrt_tier2polyaluRKjRK6OpInfoR13tagFPOpStatus"]; fn.argtypes=[ctypes.POINTER(ctypes.c_uint32),ctypes.c_void_p,ctypes.c_void_p]; fn.restype=ctypes.c_uint32; o,s=ctypes.create_string_buffer(256),ctypes.create_string_buffer(256); [print(f"v={v} got={struct.unpack(\"<f\",struct.pack(\"<I\",fn(ctypes.byref(ctypes.c_uint32(struct.unpack(\"<I\",struct.pack(\"<f\",v))[0])),o,s)))[0]:.6f} ref={math.sqrt(v):.6f}") for v in [0.6,0.9,1.05]]'
     ```
   - **Optional zero-invasive `LD_PRELOAD` workaround** (because `calc_1src<SQRT_TRY_OP>` calls `sqrt_tier2polyalu` via `R_X86_64_JUMP_SLOT` PLT, no system `.so` files need to be modified):
     ```bash
     gcc -O2 -shared -fPIC "$SKILL_DIR/scripts/fix_dav9201_vsqrt.c" \
       -o "$WORKSPACE_ROOT/libfix_dav9201_vsqrt.so" -lm -ldl -lpthread
     # Prepend to simulation command when running on affected dav_9201 camodel builds:
     LD_PRELOAD="$WORKSPACE_ROOT/libfix_dav9201_vsqrt.so" <sim_command>
     ```
3. **Stripped daily CANN 9.3.0 packages**: Public `CANN_BVERSION` daily builds currently strip `dav_9201/camodel` to a 16 MB stub (`libruntime_camodel.so` only) and omit `Ascend960*.ini`. `install_cann_960_sim.sh` automatically detects whether the latest daily build includes them and only overlays `dav_9201/camodel` + `Ascend960*.ini` from the newest fallback package when missing, while keeping the daily build's newer `libruntime_camodel.so` (avoids `aclmdlRITaskGetEnabledImpl` and `aclInit 500000`).
4. **Public `torch_npu` & `cannsim-0.8.0` limits**: Public `torch_npu` wheels reject `Ascend960DT_968B7`, and `cannsim-0.8.0` hardcodes only `Ascend950` in `soc_info.py`. Use `scripts/camodel_npu_plugin.py` over `dav_9201/libruntime.so` for Ascend960; `npusim --sim_mode pv -s Ascend950` remains available for fast Ascend950 functional checks.
5. **Teardown exit 139 & RAM**: `dav_9201`'s 32 threads can SIGSEGV at C++ teardown (`camodel_npu_plugin.py` uses `os._exit` unless `CAMODEL_ALLOW_TEARDOWN=1`). Cap builds (`MAX_JOBS=4`) and run camodel sequentially with >= 7.5–8 GiB free RAM+Swap.

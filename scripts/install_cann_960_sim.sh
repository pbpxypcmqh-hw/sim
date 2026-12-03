#!/usr/bin/env bash
# Standalone installer for isolated CANN 9.3.0 + Ascend960 (dav_9201) CA-model.
# Dynamically discovers the latest daily CANN 9.3.0 build on public OBS first;
# only falls back to the newest fallback CANN 9.3.0 build for dav_9201/camodel
# and Ascend960*.ini if the daily build strips them. Never modifies host CANN or
# /etc/Ascend metadata.
set -euo pipefail

OBS_BASE="${OBS_BASE:-https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$HOME/ascend960-sim}"
INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/cann-9.3.0}"
VENV_DIR="${VENV_DIR:-$WORKSPACE_ROOT/.venv}"
WORKDIR="${WORKDIR:-/tmp/cann960_install}"
KEEP_TMP="${KEEP_TMP:-0}"
DISCOVER_ONLY="${DISCOVER_ONLY:-0}"
WITH_TRITON_TOOLCHAIN="${WITH_TRITON_TOOLCHAIN:-0}"

DAILY_TOOLKIT_URL="${DAILY_TOOLKIT_URL:-}"
CAMODEL_FALLBACK_URL="${CAMODEL_FALLBACK_URL:-}"
NPUIR_URL="${NPUIR_URL:-}"
HIVMC_URL="${HIVMC_URL:-}"
TRITON_ASCEND_WHL_URL="${TRITON_ASCEND_WHL_URL:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) INSTALL_PREFIX="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --daily-url|--latest-compiler-url) DAILY_TOOLKIT_URL="$2"; shift 2 ;;
    --camodel-fallback-url|--sim-url) CAMODEL_FALLBACK_URL="$2"; shift 2 ;;
    --with-triton-toolchain) WITH_TRITON_TOOLCHAIN=1; shift ;;
    --discover-only) DISCOVER_ONLY=1; shift ;;
    --keep-tmp) KEEP_TMP=1; shift ;;
    -h|--help)
      cat <<EOF
Usage: $0 [options]
  --prefix DIR                  Isolated install prefix (default: /opt/cann-9.3.0)
  --venv DIR                    Python venv dir containing pip3 (default: \$WORKSPACE_ROOT/.venv)
  --daily-url URL               Explicit CANN 9.3.0 daily toolkit URL (default: auto-discover latest on OBS)
  --camodel-fallback-url URL    Explicit fallback toolkit URL if daily build strips dav_9201/camodel
                                (default: auto-discover newest under Triton_Innersource/npu-ir-dependence/)
  --with-triton-toolchain       Also auto-discover & install Path B packages (ascendnpu-ir, hivmc-a5, triton-ascend)
  --discover-only               Resolve and print live OBS URLs without downloading/installing
  --keep-tmp                    Keep temporary download/extract directory ($WORKDIR)
EOF
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

for tool in curl python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: Required tool '$tool' not found in PATH." >&2
    exit 1
  fi
done

discover_obs_urls() {
  local py_tag="cp311"
  if [[ -x "$VENV_DIR/bin/python" ]]; then
    py_tag="$("$VENV_DIR/bin/python" -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
  else
    py_tag="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
  fi
  python3 - "$OBS_BASE" "$DAILY_TOOLKIT_URL" "$CAMODEL_FALLBACK_URL" "$NPUIR_URL" "$HIVMC_URL" "$TRITON_ASCEND_WHL_URL" "$py_tag" <<'PY'
import re, sys, urllib.parse, urllib.request, xml.etree.ElementTree as ET

obs_base, daily_override, fallback_override, npuir_override, hivmc_override, ta_override, py_tag = [a.strip() for a in sys.argv[1:8]]
obs_base = obs_base.rstrip("/")

def list_entries(prefix: str, delimiter: str | None = "/") -> list[str]:
    out: list[str] = []
    marker = ""
    while True:
        qs = {"prefix": prefix}
        if delimiter is not None:
            qs["delimiter"] = delimiter
        if marker:
            qs["marker"] = marker
        url = f"{obs_base}/?{urllib.parse.urlencode(qs)}"
        with urllib.request.urlopen(url, timeout=20) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        ns = {"s3": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
        if delimiter is not None:
            tag = ".//s3:CommonPrefixes/s3:Prefix" if ns else ".//CommonPrefixes/Prefix"
        else:
            tag = ".//s3:Contents/s3:Key" if ns else ".//Contents/Key"
        trunc_tag = ".//s3:IsTruncated" if ns else ".//IsTruncated"
        next_tag = ".//s3:NextMarker" if ns else ".//NextMarker"
        found = [el.text for el in root.findall(tag, ns) if el.text]
        out.extend(found)
        trunc = root.findtext(trunc_tag, default="false", namespaces=ns).lower() == "true"
        if not trunc or not found:
            break
        marker = root.findtext(next_tag, default="", namespaces=ns) or found[-1]
    return out

def url_exists(url: str) -> bool:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False

def encode_key(key: str) -> str:
    return f"{obs_base}/{urllib.parse.quote(key, safe='/')}"

daily_url = daily_override
if not daily_url:
    prefixes = sorted(
        [p for p in list_entries("CANN_BVERSION/CANN 9.3.0-") if p.rstrip("/") != "CANN_BVERSION/CANN 9.3.0-"],
        reverse=True,
    )
    for p in prefixes[:20]:
        for suffix in (
            "run/x86_64-linux/Ascend-cann-toolkit_9.3.0_linux-x86_64.run",
            "Ascend-cann-toolkit_9.3.0_linux-x86_64.run",
        ):
            cand = encode_key(p + suffix)
            if url_exists(cand):
                daily_url = cand
                break
        if daily_url:
            break

fallback_url = fallback_override
if not fallback_url:
    prefixes = sorted(
        [p for p in list_entries("Triton_Innersource/npu-ir-dependence/CANN_9.3.0-")
         if p.rstrip("/") != "Triton_Innersource/npu-ir-dependence/CANN_9.3.0-"],
        reverse=True,
    )
    for p in prefixes:
        cand = encode_key(p + "Ascend-cann-toolkit_9.3.0_linux-x86_64.run")
        if url_exists(cand):
            fallback_url = cand
            break

npuir_url = npuir_override
if not npuir_url:
    vers = sorted(
        [p for p in list_entries("Triton_Innersource/CANN_NPU_IR/version/")
         if re.search(r"/\d{14}/$", p)],
        reverse=True,
    )
    for v in vers[:10]:
        keys = list_entries(v, delimiter=None)
        matches = [k for k in keys if k.endswith("_linux-x86_64.tar.gz")]
        if matches:
            npuir_url = encode_key(sorted(matches)[-1])
            break

hivmc_url = hivmc_override
if not hivmc_url:
    for key in ("Triton_Innersource/hivmc/latest/x86/hivmc-a5", "Triton_Innersource/hivmc/x86/hivmc-a5"):
        cand = encode_key(key)
        if url_exists(cand):
            hivmc_url = cand
            break

ta_url = ta_override
if not ta_url:
    keys = [
        k for k in list_entries("triton-ascend-version/", delimiter=None)
        if k.endswith(".whl") and "x86_64" in k and f"-{py_tag}-" in k
    ]
    if keys:
        ta_url = encode_key(sorted(keys)[-1])

print(f"DAILY_URL={daily_url}")
print(f"FALLBACK_URL={fallback_url}")
print(f"NPUIR_URL={npuir_url}")
print(f"HIVMC_URL={hivmc_url}")
print(f"TRITON_ASCEND_WHL_URL={ta_url}")
PY
}

RESOLVED="$(discover_obs_urls)"
DAILY_TOOLKIT_URL="$(printf '%s\n' "$RESOLVED" | sed -n 's/^DAILY_URL=//p')"
CAMODEL_FALLBACK_URL="$(printf '%s\n' "$RESOLVED" | sed -n 's/^FALLBACK_URL=//p')"
NPUIR_URL="$(printf '%s\n' "$RESOLVED" | sed -n 's/^NPUIR_URL=//p')"
HIVMC_URL="$(printf '%s\n' "$RESOLVED" | sed -n 's/^HIVMC_URL=//p')"
TRITON_ASCEND_WHL_URL="$(printf '%s\n' "$RESOLVED" | sed -n 's/^TRITON_ASCEND_WHL_URL=//p')"

echo "=== Resolved OBS Package URLs ==="
echo "  [Base]   Latest CANN 9.3.0 daily:      ${DAILY_TOOLKIT_URL:-<none>}"
echo "  [Base]   Latest camodel fallback:      ${CAMODEL_FALLBACK_URL:-<none>}"
echo "  [Path B] Latest ascendnpu-ir (x86_64): ${NPUIR_URL:-<none>}"
echo "  [Path B] Latest hivmc-a5 (x86_64):     ${HIVMC_URL:-<none>}"
echo "  [Path B] Latest triton-ascend wheel:   ${TRITON_ASCEND_WHL_URL:-<none>}"

if [[ "$DISCOVER_ONLY" == "1" ]]; then
  [[ -n "$DAILY_TOOLKIT_URL" || -n "$CAMODEL_FALLBACK_URL" ]] && exit 0 || exit 1
fi

if [[ "$(uname -m)" != "x86_64" ]]; then
  echo "ERROR: This installer targets Linux x86_64 (found $(uname -m))." >&2
  exit 1
fi

for tool in perl tar ldd; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: Required tool '$tool' not found in PATH." >&2
    exit 1
  fi
done

if [[ -z "$DAILY_TOOLKIT_URL" && -z "$CAMODEL_FALLBACK_URL" ]]; then
  echo "ERROR: Could not discover any CANN 9.3.0 toolkit on OBS ($OBS_BASE)." >&2
  echo "       Pass --daily-url <URL> (and optionally --camodel-fallback-url <URL>) explicitly." >&2
  exit 1
fi

# Locate a bin directory containing pip3 (required by cann-simulator --pylocal).
PIP3_DIR=""
CANDIDATES=("${VENV_DIR}/bin")
if command -v pip3 >/dev/null 2>&1; then
  CANDIDATES+=("$(dirname "$(command -v pip3)")")
fi
for d in /usr/local/python3.*/bin /usr/local/bin /usr/bin; do
  [[ -d "$d" ]] && CANDIDATES+=("$d")
done
for cand in "${CANDIDATES[@]}"; do
  if [[ -n "$cand" && -x "$cand/pip3" ]]; then
    PIP3_DIR="$cand"
    break
  fi
done
if [[ -z "$PIP3_DIR" ]]; then
  echo "ERROR: Could not locate pip3. Create the uv venv with --seed first (e.g. uv venv --seed \"$VENV_DIR\")." >&2
  exit 1
fi

INFO_FILE="/etc/Ascend/ascend_cann_install.info"
INFO_BAK=""
if [[ -f "$INFO_FILE" ]]; then
  INFO_BAK="$(mktemp /tmp/ascend_cann_install.info.XXXXXX)"
  cp -a "$INFO_FILE" "$INFO_BAK"
fi

cleanup() {
  if [[ -n "$INFO_BAK" && -f "$INFO_BAK" ]]; then
    cp -a "$INFO_BAK" "$INFO_FILE"
    rm -f "$INFO_BAK"
  fi
  if [[ "$KEEP_TMP" != "1" ]]; then
    rm -rf "$WORKDIR"
  fi
}
trap cleanup EXIT

mkdir -p "$WORKDIR" "$INSTALL_PREFIX"

download_and_extract() {
  local url="$1"
  local run_file="$2"
  local extract_dir="$3"
  echo "=== Downloading $url ==="
  curl -fL --progress-bar -o "$run_file" "$url"
  chmod +x "$run_file"
  rm -rf "$extract_dir"
  "$run_file" --noexec --extract="$extract_dir"
  if [[ "$KEEP_TMP" != "1" ]]; then
    rm -f "$run_file"
  fi
}

install_core_packages() {
  local extract_dir="$1"
  local target_prefix="$2"
  for pkg in \
    cann-npu-runtime_9.3.0_linux-x86_64.run \
    cann-acl-extend_9.3.0_linux-x86_64.run \
    cann-bisheng-compiler_9.3.0_linux-x86_64.run; do
    echo "=== Installing $pkg -> $target_prefix ==="
    "$extract_dir/run_package/$pkg" --full --install-path="$target_prefix" --quiet
  done
  echo "=== Installing cann-simulator -> $target_prefix ==="
  PATH="$PIP3_DIR:$PATH" "$extract_dir/run_package/cann-simulator_9.3.0_linux-x86_64.run" \
    --full --pylocal --install-path="$target_prefix" --quiet
}

PRIMARY_URL="${DAILY_TOOLKIT_URL:-$CAMODEL_FALLBACK_URL}"
PRIMARY_DIR="$WORKDIR/extract_primary"
download_and_extract "$PRIMARY_URL" "$WORKDIR/toolkit_primary.run" "$PRIMARY_DIR"
install_core_packages "$PRIMARY_DIR" "$INSTALL_PREFIX"
if [[ "$KEEP_TMP" != "1" ]]; then
  rm -rf "$PRIMARY_DIR"
fi

# Check whether the primary (latest daily) build already ships full dav_9201/camodel & Ascend960*.ini.
if [[ ! -f "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel/libpem_davinci.so" || \
      ! -f "$INSTALL_PREFIX/cann/x86_64-linux/data/platform_config/Ascend960DT_968B7.ini" ]]; then
  echo "=== Primary daily build omits full dav_9201/camodel or Ascend960*.ini; overlaying from newest fallback ==="
  if [[ -z "$CAMODEL_FALLBACK_URL" || "$CAMODEL_FALLBACK_URL" == "$PRIMARY_URL" ]]; then
    echo "ERROR: Primary build lacks dav_9201/camodel and no distinct --camodel-fallback-url is available." >&2
    exit 1
  fi
  FB_DIR="$WORKDIR/extract_fallback"
  STAGE_FB="$WORKDIR/stage_fallback"
  download_and_extract "$CAMODEL_FALLBACK_URL" "$WORKDIR/toolkit_fallback.run" "$FB_DIR"
  mkdir -p "$STAGE_FB"
  "$FB_DIR/run_package/cann-npu-runtime_9.3.0_linux-x86_64.run" --full --install-path="$STAGE_FB" --quiet
  PATH="$PIP3_DIR:$PATH" "$FB_DIR/run_package/cann-simulator_9.3.0_linux-x86_64.run" \
    --full --pylocal --install-path="$STAGE_FB" --quiet

  # Preserve newer libruntime_camodel.so from the daily build to match newer libacl_rt.so symbols
  LATEST_RT_CAMODEL=""
  if [[ -f "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel/libruntime_camodel.so" ]]; then
    LATEST_RT_CAMODEL="$WORKDIR/libruntime_camodel.latest.so"
    cp -a "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel/libruntime_camodel.so" "$LATEST_RT_CAMODEL"
  fi
  rm -rf "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel"
  cp -a "$STAGE_FB/cann/tools/simulator/dav_9201/camodel" "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel"
  if [[ -n "$LATEST_RT_CAMODEL" ]]; then
    cp -f "$LATEST_RT_CAMODEL" "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel/libruntime_camodel.so"
  fi
  cp -a "$STAGE_FB/cann/x86_64-linux/data/platform_config"/Ascend960*.ini \
    "$INSTALL_PREFIX/cann/x86_64-linux/data/platform_config/"
else
  echo "=== Primary daily build already includes full dav_9201/camodel & Ascend960*.ini (no fallback needed) ==="
fi

# Install npusim/cannsim wheel into venv if venv exists
if [[ -x "$VENV_DIR/bin/python" ]]; then
  WHL="$(ls "$INSTALL_PREFIX/cann/tools/simulator/bin"/cannsim-*.whl "$INSTALL_PREFIX/cann/tools/simulator/bin"/npusim-*.whl 2>/dev/null | head -n 1 || true)"
  if [[ -n "$WHL" ]]; then
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$VENV_DIR/bin/python" --no-deps --force-reinstall "$WHL"
    else
      "$VENV_DIR/bin/python" -m pip install --no-deps --force-reinstall "$WHL"
    fi
  fi
fi

# Optional Path B: auto-download & install Triton-Ascend toolchain (ascendnpu-ir, hivmc-a5, triton-ascend)
if [[ "$WITH_TRITON_TOOLCHAIN" == "1" ]]; then
  TRITON_TC="$INSTALL_PREFIX/triton-toolchain"
  mkdir -p "$TRITON_TC/bin"
  if [[ -n "$NPUIR_URL" ]]; then
    echo "=== Installing ascendnpu-ir -> $TRITON_TC ==="
    curl -fL --progress-bar -o "$WORKDIR/ascendnpu-ir.tar.gz" "$NPUIR_URL"
    tar -xzf "$WORKDIR/ascendnpu-ir.tar.gz" -C "$TRITON_TC"
    [[ "$KEEP_TMP" != "1" ]] && rm -f "$WORKDIR/ascendnpu-ir.tar.gz"
  fi
  if [[ -n "$HIVMC_URL" ]]; then
    echo "=== Installing hivmc-a5 -> $TRITON_TC/bin ==="
    curl -fL --progress-bar -o "$TRITON_TC/bin/hivmc-a5" "$HIVMC_URL"
    chmod +x "$TRITON_TC/bin/hivmc-a5"
  fi
  if [[ -n "$TRITON_ASCEND_WHL_URL" && -x "$VENV_DIR/bin/python" ]]; then
    echo "=== Installing triton-ascend wheel -> $VENV_DIR ==="
    WHL_OUT="$WORKDIR/$(basename "$TRITON_ASCEND_WHL_URL")"
    curl -fL --progress-bar -o "$WHL_OUT" "$TRITON_ASCEND_WHL_URL"
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$VENV_DIR/bin/python" --no-deps --force-reinstall "$WHL_OUT"
    else
      "$VENV_DIR/bin/python" -m pip install --no-deps --force-reinstall "$WHL_OUT"
    fi
    [[ "$KEEP_TMP" != "1" ]] && rm -f "$WHL_OUT"
  fi
fi

# Post-install validation
echo "=== Validating installation at $INSTALL_PREFIX/cann ==="
test -f "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel/libpem_davinci.so"
test -f "$INSTALL_PREFIX/cann/x86_64-linux/data/platform_config/Ascend960DT_968B7.ini"
test -x "$INSTALL_PREFIX/cann/bin/bisheng"
if LD_LIBRARY_PATH="$INSTALL_PREFIX/cann/tools/simulator/Ascend960DT_968B7/lib:$INSTALL_PREFIX/cann/lib64" \
     ldd "$INSTALL_PREFIX/cann/tools/simulator/Ascend960DT_968B7/lib/libruntime.so" | grep -q "not found"; then
  echo "ERROR: Unresolved shared library dependencies in dav_9201 libruntime.so!" >&2
  exit 1
fi

# Regression check 1: bisheng dav-920r1-vec stride=+2048 B (VLDI/VSTI #-64 bug)
if [[ -x "$INSTALL_PREFIX/cann/bin/llvm-objdump" ]]; then
  cat <<'LL_EOF' > "$WORKDIR/vldi_2048_check.ll"
target triple = "hiipu64-hisilicon-cce"
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare <256 x i1> @llvm.hivm.pset.b32(i32)
define internal ptc_simdvf void @chk(ptr addrspace(6) %src, ptr addrspace(6) %dst) #0 {
entry:
  %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %n, %loop ]
  %off = mul i64 %i, 2048
  %sp = getelementptr i8, ptr addrspace(6) %src, i64 %off
  %dp = getelementptr i8, ptr addrspace(6) %dst, i64 %off
  %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %dp, i32 0, i32 2, i32 0, <256 x i1> %p)
  %n = add i64 %i, 1
  %c = icmp slt i64 %n, 4
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
define dso_local ptc_kernel void @k(ptr addrspace(1) %a) #1 {
  call ptc_simdvf void @chk(ptr addrspace(6) inttoptr (i64 0 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6)))
  ret void
}
attributes #0 = { mustprogress noduplicate noinline nounwind simd_vf_outlined "target-cpu"="dav-920r1-vec" }
attributes #1 = { "target-cpu"="dav-920r1-vec" }
!hivm.annotations = !{!0}
!0 = !{ptr @k, !"kernel", i32 1}
LL_EOF
  if "$INSTALL_PREFIX/cann/bin/bisheng" --cce-aicore-arch=dav-920r1-vec --cce-aicore-only -O2 \
       -cce-bitcode-is-aicore -mllvm --cce-vf-auto-sync=fused --cce-simd-vf-fusion=false \
       -c "$WORKDIR/vldi_2048_check.ll" -o "$WORKDIR/vldi_2048_check.o" 2>/dev/null; then
    if "$INSTALL_PREFIX/cann/bin/llvm-objdump" -d "$WORKDIR/vldi_2048_check.o" | grep -qE "(VLDI|VSTI).*#-64"; then
      echo "WARNING: Installed bisheng has the dav-920r1-vec VLDI/VSTI #-64 (stride=2048 B) overflow bug!" >&2
    else
      echo "OK: bisheng dav-920r1-vec stride=+2048 B check passed (no VLDI/VSTI #-64 overflow)"
    fi
  fi
fi

# Regression check 2: dav_9201 camodel VSQRT.f32 (sqrt_tier2polyalu) accuracy status
LD_LIBRARY_PATH="$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel:$INSTALL_PREFIX/cann/lib64" \
  python3 - "$INSTALL_PREFIX/cann/tools/simulator/dav_9201/camodel/libpem_davinci.so" <<'PY' || true
import ctypes, math, struct, sys
ctypes.CDLL("libc_sec.so", mode=ctypes.RTLD_GLOBAL)
lib = ctypes.CDLL(sys.argv[1])
fn = lib["_Z17sqrt_tier2polyaluRKjRK6OpInfoR13tagFPOpStatus"]
fn.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p]
fn.restype = ctypes.c_uint32
opinfo, status = ctypes.create_string_buffer(256), ctypes.create_string_buffer(256)
v = 0.9
b = ctypes.c_uint32(struct.unpack("<I", struct.pack("<f", v))[0])
got = struct.unpack("<f", struct.pack("<I", fn(ctypes.byref(b), opinfo, status)))[0]
err = abs(got - math.sqrt(v))
if err > 1e-4:
    print(f"WARNING: dav_9201 camodel VSQRT.f32 sign-extension bug is present in this build (sqrt(0.9)={got:.6f}, err={err:.6f})")
    print("         Optional workaround: build scripts/fix_dav9201_vsqrt.c and run with LD_PRELOAD=libfix_dav9201_vsqrt.so")
else:
    print(f"OK: dav_9201 camodel VSQRT.f32 check passed (sqrt(0.9)={got:.6f}, err={err:.2e})")
PY

echo "SUCCESS: Ascend960 (dav_9201) CANN 9.3.0 environment ready at $INSTALL_PREFIX/cann"

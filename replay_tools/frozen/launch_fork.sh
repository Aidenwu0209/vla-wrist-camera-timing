#!/usr/bin/env bash
set -euo pipefail
export SMOL_ROOT="${SMOL_ROOT:-$HOME/Documents/SmolVLA-20260925}"
export SIM_SCOPE="${1:-pilot}"
suite="${2:-libero_spatial}"
tasks="${3:-[0]}"
export SIM_OUTPUT="${4:?supply a dedicated output directory}"
export HF_HOME="$SMOL_ROOT/hf_cache" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export LIBERO_CONFIG_PATH="$SMOL_ROOT/libero_config" TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
# Keep the occupied NVIDIA card available to its existing job.
export CUDA_VISIBLE_DEVICES="" EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=true
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
MUJOCO_EGL_DEVICE_ID=$("$SMOL_ROOT/.venv/bin/python" - <<'PY'
import ctypes
from mujoco.egl import egl_ext as egl
query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
    egl.eglGetProcAddress(b"eglQueryDeviceStringEXT"))
for index, device in enumerate(egl.eglQueryDevicesEXT()):
    extensions = query(ctypes.cast(device, ctypes.c_void_p), 0x3055) or b""
    if b"EGL_MESA_device_software" in extensions.split():
        print(index)
        break
else:
    raise RuntimeError("No Mesa software rendering device detected")
PY
)
export MUJOCO_EGL_DEVICE_ID
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
launcher_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$SMOL_ROOT"
exec nice -n 8 "$SMOL_ROOT/.venv/bin/python" "$launcher_dir/run_fork.py" \
  --policy.path="$SMOL_ROOT/models/smolvla_libero" --policy.device=cpu --policy.load_vlm_weights=false \
  --env.type=libero --env.task="$suite" --env.task_ids="$tasks" --env.control_mode=relative \
  --env.init_states=true --env.hard_reset=true --env.max_parallel_tasks=1 \
  --eval.batch_size=1 --eval.n_episodes=1 --eval.use_async_envs=false --seed=1000 \
  '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
  --output_dir="$SIM_OUTPUT"

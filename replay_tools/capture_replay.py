"""Read-only RGB and kinematic probes on the frozen run_fork.py rollout.

Used as run_fork.py alongside a copy of the original launch_fork.sh.
FROZEN_RUNNER points at the unmodified 2026-11-27 run directory.
Only the isolated SIM_OUTPUT directory receives new data.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

origin = Path(os.environ["FROZEN_RUNNER"])
source = (origin / "run_fork.py").read_bytes()
assert hashlib.sha256(source).hexdigest() == "53250c5bc6881f26c9699453df8971e28cb483ff5b08bfdd97f87c490a9dc563"
sys.path.insert(0, str(origin))
run_root = Path(os.environ["SIM_OUTPUT"])
images = run_root / "rgb"
images.mkdir(exist_ok=True, parents=True)
selected = {0, 79, 80, 119, 120, 140}
all_metadata = {}


def export_rgb(tensor, arm, t, key):
    array = tensor.detach().contiguous().cpu().numpy()
    assert array.shape == (1,3,360,360)
    pixels = np.rint(array[0] * 255).astype(np.uint8)
    assert np.array_equal(pixels.astype(array.dtype)/255, array[0])
    name = f"{arm}_t{t:03}_{key}.png"
    dest = images/name
    Image.fromarray(np.ascontiguousarray(pixels.transpose(1,2,0))).save(dest)
    raw = pixels.tobytes()
    all_metadata.setdefault(arm, {})[name] = {
        "rgb_sha256_chw_uint8": hashlib.sha256(raw).hexdigest(),
        "tensor_sha256_nchw_float": hashlib.sha256(array.tobytes()).hexdigest(),
        "png_sha256": hashlib.sha256(dest.read_bytes()).hexdigest()
    }


def write_trace(arm, seq, opening, actions):
    path = run_root / f"{arm}_motion.json"
    path.write_text(json.dumps({
        "arm":arm,"frequency_hz":20,"samples":seq,"opening_mm":opening,
        "executed_actions":actions.tolist()
    },separators=(",",":"),allow_nan=False)+"\n")
    (run_root/f"{arm}_rgb.json").write_text(json.dumps(all_metadata[arm],indent=2)+"\n")


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


code = source.decode()
# The local subclass sees live simulator images before the cache chooses a frame.
code = replace_once(code, "    link = study.Link(transform,", """
    class CapturingLink(study.Link):
        def __call__(self, observation):
            if self.step in selected:
                export_rgb(observation[study.W], arm, self.step, "live_wrist")
                export_rgb(observation[study.E], arm, self.step, "live_external")
            return super().__call__(observation)
    link = CapturingLink(transform,""")
# This hook is after the single-frame intervention and before camera normalization.
code = replace_once(code, "        out = processor(obs)", """
        if t in (0,80,120,140):
            export_rgb(obs[study.W], arm, t, "input_wrist")
            export_rgb(obs[study.E], arm, t, "input_external")
        out = processor(obs)""")
code = replace_once(code, "    def at(t):", "    write_trace(arm,seq,opening,actions)\n    def at(t):")
scope = dict(__name__="__main__", __file__=str(origin/"run_fork.py"),
             selected=selected, export_rgb=export_rgb, write_trace=write_trace)
exec(compile(code, str(origin/"run_fork.py"), "exec"), scope)


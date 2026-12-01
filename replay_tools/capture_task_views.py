"""Render the first common held-out start per task. No policy is loaded or run."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.utils.random_utils import set_seed

origin = Path(os.environ["FROZEN_RUNNER"])
dest = Path(os.environ["TASK_VIEWS_OUT"])
dest.mkdir(exist_ok=True, parents=True)
targets = [("libero_spatial",2), ("libero_object",1), ("libero_goal",2),
           ("libero_goal",3), ("libero_goal",7), ("libero_10",2)]
digest = lambda data: hashlib.sha256(data).hexdigest()
all_rows = []

for suite, task in targets:
    init = 10
    seed = 21000 + init
    ident = f"{suite}_t{task}_i{init}_periodic.json"
    files = list((origin / "results").glob("smol_*/episodes/" + ident))
    assert len(files) == 1, (suite, task, files)
    refpath = files[0]
    ref = json.loads(refpath.read_text())
    assert (ref["suite"],ref["task"],ref["init_id"],ref["env_seed"]) == (suite, task, init, seed)
    assert ref["queries"][0]["step"] == 0
    set_seed(1000)
    env = LiberoEnv(_get_suite(suite), task, suite, obs_type="pixels_agent_pos",
                    observation_width=360, observation_height=360, control_freq=20,
                    control_mode="relative", hard_reset=True, init_states=True)
    try:
        set_seed(seed)
        env.init_state_id = init
        obs, info = env.reset(seed=seed)
        init_hash = digest(np.ascontiguousarray(np.asarray(env._init_states[init])).tobytes())
        assert init_hash == ref["init_state_hash"]
        row = {"suite":suite, "task":task, "instruction":ref["instruction"], "init_id":init, "env_seed":seed,
               "receipt":refpath.relative_to(origin).as_posix(),"receipt_sha256":digest(refpath.read_bytes()),
               "init_state_hash":init_hash,"step":0}
        for view,cam,qhash in [("external","image","ext_hash"),("wrist","image2","wrist_hash")]:
            # Same two spatial flips as LeRobot's LiberoProcessorStep. Preserve the full native frame.
            rgb = np.ascontiguousarray(obs["pixels"][cam][::-1,::-1])
            assert rgb.shape == (360,360,3) and rgb.dtype == np.uint8
            chw = np.ascontiguousarray(rgb.transpose(2,0,1))
            tensor = torch.from_numpy(chw).float().div(255).unsqueeze(0)
            pixel_hash = digest(tensor.contiguous().numpy().tobytes())
            assert pixel_hash == ref["queries"][0][qhash], (suite,task,cam,pixel_hash,ref["queries"][0][qhash])
            wire = digest(chw.tobytes())
            if view == "wrist": assert wire == ref["initial_wire_hash"]
            path = dest / f"{suite}_{task}_{view}.png"
            Image.fromarray(rgb).save(path)
            row[view]={"file":path.name, "png_sha256":digest(path.read_bytes()),
                       "wire_sha256_chw_uint8":wire,"model_input_sha256_nchw_float32":pixel_hash}
        all_rows.append(row)
        print("Verified",suite,task,init,flush=True)
    finally:
        env.close()
(dest/"manifest.json").write_text(json.dumps({"selection":"Lowest common holdout state ID (10) for each of the six tasks",
    "render":"LIBERO, CPU/Mesa, reset with original settle steps and the same orientation as policy input",
    "source":"Regenerated reset images, checked against frozen per-query input digests. No policy inference.",
    "rows":all_rows},indent=2)+"\n")


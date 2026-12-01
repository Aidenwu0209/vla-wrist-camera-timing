"""Metadata-only closed-loop LIBERO wrist-frame acquisition study on CPU/Mesa."""
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts import lerobot_eval as evaluator


ROOT = Path(os.environ["SMOL_ROOT"])
OUT = Path(os.environ["SIM_OUTPUT"])
SCOPE = os.environ["SIM_SCOPE"]
H = 20
FRAME_SHAPE = (1, 3, 360, 360)
BYTES = 388800
WINDOWS = {"w13": (1, 3), "w15": (1, 5), "w35": (3, 5), "w46": (4, 6), "b4": (1, 3, 5, 7)}
W = "observation.images.image2"
E = "observation.images.image"
CAM = ("observation.images.camera1", "observation.images.camera2")
ARMS = tuple(WINDOWS) + ("full",)


def h(data):
    return hashlib.sha256(data).hexdigest()


def array(tensor):
    return tensor.detach().cpu().numpy()


def digest(tensor):
    return h(np.ascontiguousarray(array(tensor)).tobytes())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def transmit(source, step, xyz):
    assert tuple(source.shape) == FRAME_SHAPE
    ints = source.mul(255).round().to(torch.uint8).contiguous().cpu().numpy()
    wire = ints.tobytes()
    assert len(wire) == BYTES
    reconstructed = torch.from_numpy(np.frombuffer(wire, dtype=np.uint8).copy().reshape(FRAME_SHAPE)).float().div(255)
    assert torch.equal(reconstructed, source), "raw RGB conversion changed input"
    return {"pixels": reconstructed, "capture": step, "xyz": xyz.copy(), "source_hash": h(wire), "nbytes": len(wire)}


def request(arm, q, remaining, features):
    if arm == "full":
        return True
    return remaining > 0 and q in WINDOWS[arm]


class Link:
    def __init__(self, processor, policy, arm, step_limit, policy_seed):
        self.processor = processor
        self.policy = policy
        self.arm = arm
        self.step_limit = step_limit
        self.policy_seed = policy_seed
        self.step = 0
        self.image = None
        self.pending = None
        self.decisions = []
        self.queries = []
        self.history = deque(maxlen=6)
        self.ledger = []

    def __call__(self, obs):
        t = self.step
        data = dict(obs)
        # Sender-only image; controller features below are limited to observed proprioception and frame metadata.
        source = data.pop(W)
        state = array(data["observation.state"]).reshape(-1)
        assert len(state) == 8 and np.isfinite(state).all()
        xyz = state[:3].copy()
        width = float(abs(state[6] - state[7]))
        self.history.append((xyz.copy(), width))
        if t == 0:
            torch.manual_seed(self.policy_seed)
            self.initial_height = xyz[2]
            self.image = transmit(source, 0, xyz)
        if self.pending is not None:
            assert self.pending["capture"] + 1 == t and t % H == 0
            self.image = self.pending
            self.pending = None
            self.ledger[-1]["received_step"] = t

        if (t + 1) % H == 0:
            q = (t + 1) // H
            budget = None if self.arm == "full" else len(WINDOWS[self.arm])
            remaining = None if budget is None else budget - len(self.ledger)
            old_xyz, old_width = self.history[0]
            features = {"dz_recent": float(xyz[2] - old_xyz[2]),
                        "travel_since_frame": float(np.linalg.norm(xyz - self.image["xyz"])),
                        "grip_delta_recent": width - old_width, "grip_width": width,
                        "age_steps": t - self.image["capture"], "num_steps_to_limit": self.step_limit-t,
                        "horizon": H, "base_height_delta": float(xyz[2]-self.initial_height)}
            take = request(self.arm, q, remaining, dict(features))
            self.decisions.append({"step": t, "q": q, "visible_source_step": self.image["capture"],
                                   "visible_wrist_hash": self.image["source_hash"], "remaining_before": remaining,
                                   "request": take, "features": features})
            if take:
                assert remaining is None or remaining > 0
                # Source encoding and its hash become available only after the decision is final.
                self.pending = transmit(source, t, xyz)
                self.ledger.append({"capture_step": t, "request_step": t, "due_step": t+1,
                                    "received_step": None, "first_use_step": None,
                                    "bytes": self.pending["nbytes"], "source_hash": self.pending["source_hash"]})

        data[W] = self.image["pixels"]
        out = self.processor(data)
        if self.policy._check_get_actions_condition():
            assert t % H == 0
            if t == 0:
                self.initial_hash = h("|".join(digest(out[k]) for k in (*CAM, "observation.state")).encode())
                self.initial_wire = self.image["source_hash"]
            if self.ledger and self.ledger[-1]["received_step"] == t:
                self.ledger[-1]["first_use_step"] = t
            self.queries.append({"step": t, "wrist_source": self.image["capture"],
                                 "source_wire_sha256": self.image["source_hash"], "ext_hash": digest(out[CAM[0]]),
                                 "state_hash": digest(out["observation.state"]), "wrist_hash": digest(out[CAM[1]])})
        self.step += 1
        return out


def run(envs, policy, env_preprocessor, env_postprocessor, preprocessor, postprocessor, **unused):
    assert SCOPE == "confirm_windows"
    assert policy.config.n_obs_steps == 1 and policy.config.chunk_size == 50 and not policy._rtc_enabled()
    policy.config.n_action_steps = H
    (OUT / "episodes").mkdir(exist_ok=True)
    suite, tasks = next(iter(envs.items()))
    assert len(envs) == 1 and len(tasks) == 1
    for task, env in tasks.items():
        base = env.envs[0].unwrapped
        assert base.control_freq == 20 and base.hard_reset
        for init in (*range(1,10), *range(26,30)):
            assert init < len(base._init_states)
            ev, pol = 16000+init, 17000+init
            arms = ["w13", {('libero_goal', 0): 'w46'}[(suite,task)]]
            random.Random(f"wrist-confirm/{suite}/{task}/{init}").shuffle(arms)
            for arm in arms:
                name = f"{suite}_t{task}_i{init}_{arm}"
                target = OUT / "episodes" / (name+".json")
                if target.exists():
                    continue
                evaluator.set_seed(ev)
                base.init_state_id = init
                link = Link(preprocessor, policy, arm, int(base._max_episode_steps), pol)
                start = time.monotonic()
                result = evaluator.rollout(env, policy, env_preprocessor, env_postprocessor, link,
                                           postprocessor, seeds=[ev])
                actions = array(result["action"])[0]
                assert actions.shape == (link.step,7) and np.isfinite(actions).all()
                assert [q["step"] for q in link.queries] == list(range(0, link.step, H))
                for q in link.queries:
                    st = q["step"]
                    q["executed_prefix_hash"] = h(np.ascontiguousarray(actions[:st]).tobytes())
                    q["executed_chunk_hash"] = h(np.ascontiguousarray(actions[st:st+H]).tobytes())
                row = {"suite":suite, "task":task, "instruction":base.task_description, "init_id":init,
                       "env_seed":ev, "policy_seed":pol, "arm":arm, "steps":link.step,
                       "success":bool(result["success"].any()), "seconds":round(time.monotonic()-start,3),
                       "step_limit":int(base._max_episode_steps), "hz":20, "H_exec":H, "H_pred":50,
                       "device":str(next(policy.parameters()).device), "initial_hash":link.initial_hash,
                       "init_state_hash":h(np.ascontiguousarray(np.asarray(base._init_states[init])).tobytes()),
                       "prefix_hash":h(np.ascontiguousarray(actions[:H]).tobytes()),
                       "action_hash":h(np.ascontiguousarray(actions).tobytes()), "initial_wire_hash":link.initial_wire,
                       "bytes_per_packet":BYTES, "initial_free_bytes":BYTES, "paid_packets":len(link.ledger),
                       "consumed_paid_packets":sum(p["first_use_step"] is not None for p in link.ledger),
                       "paid_bytes":sum(p["bytes"] for p in link.ledger),"packets":link.ledger,
                       "decisions":link.decisions,"queries":link.queries}
                save(target,row)
                print("EPISODE",name,row["success"],link.step,row["paid_packets"],row["seconds"],flush=True)
    return {"overall":{"episodes_present":len(list((OUT/"episodes").glob("*.json")))}}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    orig_load = SmolVLAPolicy.from_pretrained.__func__

    @classmethod
    def strict(cls,*args,**kwargs):
        kwargs["strict"]=True
        model=orig_load(cls,*args,**kwargs)
        print("STRICT_LOAD",flush=True)
        return model

    SmolVLAPolicy.from_pretrained=strict
    evaluator.eval_policy_all=run
    local=Path(__file__).parent
    save(OUT/"manifest.json",{"argv":sys.argv,"host":os.uname().nodename,"scope":SCOPE,"cpu_affinity":sorted(os.sched_getaffinity(0)),"torch":torch.__version__,
                              "commit":subprocess.check_output(["git","-C",str(ROOT/"lerobot"),"rev-parse","HEAD"],text=True).strip(),
                              "sources":{n:h((local/n).read_bytes()) for n in ("run_budget.py","PROTOCOL.md","launch.sh","coordinator.sh")},
                              "renderer":os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"],"GPU_visible":os.environ["CUDA_VISIBLE_DEVICES"]})
    evaluator.main()


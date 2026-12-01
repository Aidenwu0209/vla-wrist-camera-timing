"""Perturb exactly one wrist query on an otherwise identical closed-loop drawer trajectory."""
import hashlib
import os
import pickle
import random
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from drawer_trace import Trace, study


OUT = Path(os.environ["SIM_OUTPUT"])
H = 20


def state_signature(trace):
    data = trace.sim.data
    values = {}
    for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat", "time"):
        value = np.asarray(getattr(data, name))
        values[name] = study.h(np.ascontiguousarray(value).tobytes())
    values["rng_torch"] = study.digest(torch.get_rng_state())
    values["rng_numpy"] = hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest()
    values["rng_python"] = hashlib.sha256(pickle.dumps(random.getstate())).hexdigest()
    return values


def rollout_one(env, base, policy, envpre, envpost, processor, post, init, arm, cohort):
    ev, ps = ((16000 + init, 17000 + init) if cohort == "anchor" else (23000 + init, 24000 + init))
    study.evaluator.set_seed(ev)
    base.init_state_id = init
    trace = Trace(base, "libero_goal", 0)
    native_step = base.step
    capture = {}
    previous = None
    actual_sources = []
    model_wrist = []
    def transform(obs):
        nonlocal previous
        t = link.step
        if t == 80:
            previous = obs[study.W].clone()
        if t in (119, 120):
            capture[str(t)] = state_signature(trace)
        source = link.image["capture"]
        if t == 120 and arm == "stale":
            assert previous is not None and source == 119
            obs = {**obs, study.W: previous}
            source = 79
        out = processor(obs)
        if t % H == 0:
            actual_sources.append(source)
            model_wrist.append(study.digest(out[study.CAM[1]]))
        return out

    def stepped(action):
        if not trace.samples:
            trace.initialize()
        observation = native_step(action)
        trace.record()
        return observation

    link = study.Link(transform, policy, "w46", int(base._max_episode_steps), ps)
    start = time.monotonic()
    with patch.object(base, "step", stepped):
        result = study.evaluator.rollout(env, policy, envpre, envpost, link, post, seeds=[ev])
    actions = np.ascontiguousarray(study.array(result["action"])[0])
    assert actions.shape == (link.step, 7) and np.isfinite(actions).all()
    assert len(trace.samples) == link.step + 1
    query_steps = [q["step"] for q in link.queries]
    assert query_steps == list(range(0, link.step, H))
    assert model_wrist == [q["wrist_hash"] for q in link.queries]
    for q, source in zip(link.queries, actual_sources):
        q["actual_source"] = source
        q["prefix_hash"] = study.h(actions[:q["step"]].tobytes())
    seq = trace.samples
    opening = [1000 * (seq[0]["drawer_joint_m"] - s["drawer_joint_m"]) for s in seq]
    def at(t):
        return {"touch": seq[t]["gripper_touch"], "opening_mm": opening[t],
                "eef": seq[t]["eef"]} if t < len(seq) else None
    return dict(suite="libero_goal", task=0, init_id=init, env_seed=ev, policy_seed=ps,
                arm=arm, cohort=cohort, instruction=base.task_description, steps=link.step,
                success=bool(result["success"].any()), action_hash=study.h(actions.tobytes()),
                init_state_hash=study.h(np.ascontiguousarray(np.asarray(base._init_states[init])).tobytes()),
                initial_wire_hash=link.initial_wire, prefix120=study.h(actions[:120].tobytes()),
                initial_hash=link.initial_hash, states=capture, observations={str(t):at(t) for t in (119,120,140)},
                first_chunk=actions[120:140].tolist(), max_open_mm=max(opening),
                post_chunk_open_mm=opening[min(140,link.step)], limit=int(base._max_episode_steps),
                paid_bytes=sum(p["bytes"] for p in link.ledger), packets=link.ledger, queries=link.queries,
                seconds=round(time.monotonic()-start,3))


def run(envs, policy, env_preprocessor, env_postprocessor, preprocessor, postprocessor, **unused):
    assert policy.config.chunk_size == 50 and policy.config.n_obs_steps == 1
    policy.config.n_action_steps = H
    env = envs["libero_goal"][0]
    base = env.envs[0].unwrapped
    assert base.control_freq == 20 and base.control_mode == "relative" and base.hard_reset
    directory = OUT / "episodes"
    directory.mkdir(exist_ok=True, parents=True)
    cohort = os.environ["COHORT"]
    for init in map(int, os.environ["INIT_IDS"].split(",")):
        arms = ["fresh","stale"]
        random.Random(f"drawer-query-{cohort}-{init}").shuffle(arms)
        for arm in arms:
            path = directory / f"libero_goal_t0_i{init}_{arm}.json"
            if path.exists():
                continue
            row = rollout_one(env,base,policy,env_preprocessor,env_postprocessor,preprocessor,postprocessor,init,arm,cohort)
            study.save(path,row)
            print("EPISODE",cohort,init,arm,row["steps"],flush=True)
    return {"overall":{"episodes_present":len(list(directory.glob("*.json")))}}


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    original = study.SmolVLAPolicy.from_pretrained.__func__
    @classmethod
    def strict(cls,*args,**kwargs):
        kwargs["strict"] = True
        return original(cls,*args,**kwargs)
    study.SmolVLAPolicy.from_pretrained = strict
    study.evaluator.eval_policy_all = run
    study.evaluator.main()

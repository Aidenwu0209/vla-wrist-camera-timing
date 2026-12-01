"""Validate the figure data against frozen SSH33 receipts, offline and without inference."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPLAY = DATA/"replay"
REF = REPLAY/"reference"
VIEWS = DATA/"task_views"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def camera_hashes(path):
    with Image.open(path) as im:
        assert im.size == (360,360) and im.mode == "RGB"
        chw = np.ascontiguousarray(np.asarray(im).transpose(2,0,1))
    return (sha(chw.tobytes()),sha((chw.astype(np.float32)/255).tobytes()),sha(path.read_bytes()))


def main():
    with (DATA/"drawer_query_pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        pairs = list(csv.DictReader(f))
    candidates = sorted(int(p["init"]) for p in pairs if p["cohort"]=="prospective" and p["touch119"]=="True")
    assert len(candidates) == 10 and candidates[0] == 10
    pair = next(r for r in pairs if r["cohort"]=="prospective" and int(r["init"])==candidates[0])
    verdict = {
        "selection":"Minimum initial-state ID in the prospective contact-at-capture stratum",
        "candidate_ids":candidates,"selected_id":candidates[0],"suite":"libero_goal","task":0,"control_hz":20,
        "replay_records":(REPLAY / "episodes").relative_to(ROOT).as_posix(),
        "reference_records":REF.relative_to(ROOT).as_posix(),
        "match":"Both complete replay receipts equal their original reference except wall-clock runtime.",
        "arms":{},
    }
    for arm,source in [("fresh",119),("stale",79)]:
        name = f"libero_goal_t0_i10_{arm}.json"
        ref, new = load(REF/name), load(REPLAY/"episodes"/name)
        assert set(ref) == set(new)
        assert all(ref[k] == new[k] for k in ref if k != "seconds")
        assert ref["arm"]==arm and ref["cohort"]=="prospective" and ref["init_id"]==10
        assert ref["env_seed"]==23010 and ref["policy_seed"]==24010
        data = load(REPLAY/(arm+"_motion.json"))
        samples = data["samples"]
        actions = np.ascontiguousarray(data["executed_actions"],dtype=np.float32)
        opening = np.asarray(data["opening_mm"])
        assert len(samples)==len(opening)==ref["steps"]+1 and len(actions)==ref["steps"]
        assert sha(actions.tobytes())==ref["action_hash"] and sha(actions[:120].tobytes())==ref["prefix120"]
        assert np.array_equal(opening,[1000*(samples[0]["drawer_joint_m"]-s["drawer_joint_m"]) for s in samples])
        assert np.array_equal(actions[120:140],np.asarray(ref["first_chunk"],dtype=np.float32))
        for t in (119,120,140):
            v=ref["observations"][str(t)]
            assert v["opening_mm"]==opening[t] and v["touch"]==samples[t]["gripper_touch"] and v["eef"]==samples[t]["eef"]
        assert ref["post_chunk_open_mm"]==opening[140]==float(pair[arm+"_open140_mm"])
        meta = load(REPLAY/(arm+"_rgb.json"))
        for fn,h in meta.items():
            assert camera_hashes(REPLAY/"rgb"/fn) == (
                h["rgb_sha256_chw_uint8"],h["tensor_sha256_nchw_float"],h["png_sha256"])
        qs = {x["step"]:x for x in ref["queries"]}
        for t in (0,80,120,140):
            assert meta[f"{arm}_t{t:03}_input_external.png"]["tensor_sha256_nchw_float"]==qs[t]["ext_hash"]
            assert meta[f"{arm}_t{t:03}_input_wrist.png"]["tensor_sha256_nchw_float"]==qs[t]["wrist_hash"]
        assert qs[120]["actual_source"]==source and qs[140]["actual_source"]==119
        assert meta[f"{arm}_t120_input_wrist.png"]["rgb_sha256_chw_uint8"]==meta[f"{arm}_t{source:03}_live_wrist.png"]["rgb_sha256_chw_uint8"]
        verdict["arms"][arm] = {
            "steps":ref["steps"],"success":ref["success"],"cohort":ref["cohort"],"opening_at_120_mm":opening[120],
            "opening_at_140_mm":opening[140],"capture_for_q120":source,"capture_for_q140":119,
            "frozen_receipt_sha256":sha((REF/name).read_bytes()),"replay_receipt_sha256":sha((REPLAY/"episodes"/name).read_bytes()),
            "all_actions_sha256":ref["action_hash"],"pre_intervention_actions_sha256":ref["prefix120"],
            "numeric_samples":len(samples),"lossless_rgb_files":len(meta),
        }
    assert verdict["arms"]["fresh"]["pre_intervention_actions_sha256"]==verdict["arms"]["stale"]["pre_intervention_actions_sha256"]
    delta = verdict["arms"]["fresh"]["opening_at_140_mm"] - verdict["arms"]["stale"]["opening_at_140_mm"]
    assert delta == float(pair["delta_open140_mm"])
    verdict["opening_difference_at_140_mm"] = delta
    (REPLAY/"provenance.json").write_text(json.dumps(verdict,indent=2)+"\n",encoding="utf-8")

    manifest=load(VIEWS/"manifest.json")
    assert len(manifest["rows"])==6
    for r in manifest["rows"]:
        p=VIEWS/"reference"/Path(r["receipt"]).name
        q=load(p)
        assert (r["suite"],r["task"],10,21010)==(q["suite"],q["task"],q["init_id"],q["env_seed"])
        assert sha(p.read_bytes())==r["receipt_sha256"] and q["init_state_hash"]==r["init_state_hash"]
        for v,key in [("wrist","wrist_hash"),("external","ext_hash")]:
            h=r[v]
            assert camera_hashes(VIEWS/h["file"])==(h["wire_sha256_chw_uint8"],q["queries"][0][key],h["png_sha256"])
            assert q["queries"][0][key]==h["model_input_sha256_nchw_float32"]
        assert q["initial_wire_hash"]==r["wrist"]["wire_sha256_chw_uint8"]
    print("Verified 2 full trajectories, 40 replay PNGs and 12 initial-view PNGs against 8 original receipts.")


if __name__ == "__main__":
    main()


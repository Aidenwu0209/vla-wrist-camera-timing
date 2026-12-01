"""Read-only MuJoCo trace alongside closed-loop replays of frozen window arms."""
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

source = Path(os.environ["WINDOW_SOURCE"])
sys.path.insert(0, str(source.parent))
spec = importlib.util.spec_from_file_location("window_experiment_module", source)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
OUT = Path(os.environ["SIM_OUTPUT"])
TASKS = {("libero_spatial",0): "akita_black_bowl_1", ("libero_object",0): "alphabet_soup_1",
         ("libero_goal",0): "wooden_cabinet_1", ("libero_goal",5): "plate_1"}


class Trace:
    def __init__(self, base, suite, task):
        self.base = base
        self.suite, self.task = suite, task
        self.samples = []
        self.meta = {}

    def initialize(self):
        domain = self.base._env.env
        sim, robot = domain.sim, domain.robots[0]
        m = sim.model
        obj = TASKS[self.suite,self.task]
        is_drawer = (self.suite,self.task) == ("libero_goal",0)
        body_name = "wooden_cabinet_1_cabinet_middle" if is_drawer else domain.get_object(obj).root_body
        bid = m.body_name2id(body_name)
        descendants = {bid}
        for i in range(bid+1,m.nbody):
            if int(m.body_parentid[i]) in descendants:
                descendants.add(i)
        def geom_ids(names):
            return {int(m.geom_name2id(n)) for n in names}
        self.target_geoms = {int(i) for i in range(m.ngeom) if int(m.geom_bodyid[i]) in descendants}
        grip = robot.gripper
        self.grip_geoms = geom_ids(grip.contact_geoms)
        self.left = geom_ids(grip.important_geoms["left_fingerpad"])
        self.right = geom_ids(grip.important_geoms["right_fingerpad"])
        assert self.grip_geoms and self.target_geoms and self.left and self.right
        self.sim,self.bid,self.eef = sim,bid,int(robot.eef_site_id)
        self.joint = m.joint_name2id("wooden_cabinet_1_middle_level") if is_drawer else None
        self.meta={"target":obj,"target_body":body_name,"target_geoms":len(self.target_geoms),
                   "gripper_geoms":sorted(self.grip_geoms),"left_pad":sorted(self.left),"right_pad":sorted(self.right)}
        self.record()

    def record(self):
        data = self.sim.data
        toucher = set()
        for i in range(data.ncon):
            c=data.contact[i]
            if c.dist > 0:
                continue
            a,b = int(c.geom1),int(c.geom2)
            if a in self.target_geoms:
                toucher.add(b)
            if b in self.target_geoms:
                toucher.add(a)
        q = float(data.qpos[self.sim.model.jnt_qposadr[self.joint]]) if self.joint is not None else None
        self.samples.append({"t":len(self.samples),"eef":data.site_xpos[self.eef].copy().tolist(),
                             "target_xyz":data.body_xpos[self.bid].copy().tolist(),
                             "gripper_touch":bool(toucher & self.grip_geoms),
                             "left_pad_touch":bool(toucher & self.left),"right_pad_touch":bool(toucher & self.right),
                             "drawer_joint_m":q})


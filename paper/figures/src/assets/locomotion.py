"""Orthographic MuJoCo renders from simulator joint coordinates."""
import gymnasium as gym
import mujoco as mj
import numpy as np
import torch
from PIL import ImageColor

from common import (ASSETS, COLOURS, checkpoint, cutout, manifest, parser, record,
                    save, sheet, source, versions)
from dt_corl_delay.train_cadr import _load_agent

ENVS = {"hopper": "Hopper-v5", "walker2d": "Walker2d-v5", "halfcheetah": "HalfCheetah-v5"}
RESET = 31000001
SS = 4


def clean(archive, task, steps):
    device = torch.device("cuda")
    pl = torch.load(checkpoint(archive, task, 103), map_location=device, weights_only=False)
    agent = _load_agent(pl, device)
    env = gym.make(ENVS[task])
    obs, _ = env.reset(seed=RESET)
    states = [env.unwrapped.data.qpos.copy()]
    for _ in range(steps):
        action = agent.act(obs, pl["state_mean"], pl["state_std"])
        obs, _, term, trunc, _ = env.step(action)
        states.append(env.unwrapped.data.qpos.copy())
        if term or trunc:
            break
    env.close()
    return np.array(states)


def bounds(task, states):
    """Exact side-view extents of the capsule geoms at each pose."""
    env = gym.make(ENVS[task])
    m, d = env.unwrapped.model, env.unwrapped.data
    ids = np.flatnonzero(m.geom_bodyid)
    assert np.all(m.geom_type[ids] == mj.mjtGeom.mjGEOM_CAPSULE)
    radius, length = m.geom_size[ids, :2].T
    boxes = []
    for q in states:
        d.qpos[:] = q
        mj.mj_forward(m, d)
        centre = d.geom_xpos[ids][:, [0, 2]]
        half = radius[:, None] + length[:, None]*np.abs(d.geom_xmat[ids][:, [2, 8]])
        boxes.append([*(centre-half).min(axis=0), *(centre+half).max(axis=0)])
    env.close()
    return np.array(boxes)


class Studio:
    def __init__(self, task, size, ppm, ground):
        env = gym.make(ENVS[task])
        m = self.m = env.unwrapped.model
        env.close()
        self.d = mj.MjData(m)
        self.size, self.ppm, self.ground = size, ppm, ground
        w, h = size
        vis = m.vis
        vis.global_.offwidth, vis.global_.offheight = w*SS, h*SS
        vis.global_.fovy = h / ppm  # orthographic vertical span in metres
        vis.global_.orthographic = 1
        vis.global_.ipd = 0
        vis.quality.offsamples = 0
        vis.quality.numslices = vis.quality.numstacks = 80
        vis.headlight.ambient[:] = .84
        vis.headlight.diffuse[:] = .19
        vis.headlight.specular[:] = 0
        m.light_active[:] = 0
        m.geom_matid[:] = -1
        m.geom_rgba[m.geom_bodyid == 0, 3] = 0
        self.cam = mj.MjvCamera()
        self.cam.azimuth, self.cam.elevation = 90, 0
        self.cam.orthographic, self.cam.distance = 1, 5
        self.cam.lookat[2] = (ground - h/2) / ppm
        self.r = mj.Renderer(m, h*SS, w*SS)
        self.r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        self.r.scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = False
        self.r.scene.flags[mj.mjtRndFlag.mjRND_FOG] = False

    def camera(self, x):
        return dict(projection="orthographic", azimuth=90, elevation=0, distance=5,
                    lookat=[float(x), 0, float(self.cam.lookat[2])], size=self.size,
                    ground_row=self.ground, metres_per_pixel=1/self.ppm, supersampling=SS)

    def pose(self, q, x):
        self.d.qpos[:] = q
        mj.mj_forward(self.m, self.d)
        self.cam.lookat[0] = x
        self.r.update_scene(self.d, self.cam)
        # All visible geoms are robot links. The segmentation pass encodes
        # segid+1 in RGB, with zero reserved for the background.
        scene = self.r.scene
        assert 0 < scene.ngeom < 255
        assert all(self.m.geom_bodyid[g.objid] for g in scene.geoms[:scene.ngeom])
        flags = (mj.mjtRndFlag.mjRND_SEGMENT, mj.mjtRndFlag.mjRND_IDCOLOR)
        scene.flags[[int(f) for f in flags]] = True
        self.mask = self.r.render()[:, :, 0] != 0
        scene.flags[[int(f) for f in flags]] = False

    def render(self, colour, path):
        base = np.array(ImageColor.getrgb(colour)) / 255
        for g in self.r.scene.geoms[:self.r.scene.ngeom]:
            body = self.m.geom_bodyid[g.objid]
            g.rgba[:3] = base * (1.05 if body % 2 else .95)
            g.shininess = g.specular = 0
        im = cutout(self.r.render(), self.mask, self.size)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path)

    def close(self):
        self.r.close()


def strip(args):
    states = clean(args.archive, "hopper", 234)
    dest = ASSETS / "hopper_strip"
    studio = Studio("hopper", (1100, 1050), 530, 970)
    centre = float((states[195, 0]+states[234, 0])/2 - .19)  # one hop
    camera = studio.camera(centre)
    frames, images = [], []
    meta = dict(task="hopper", training_seed=103, episode=0, environment_seed=RESET,
                camera=camera, versions=versions("mujoco"), **source(args.archive, "hopper", 103))
    for step in range(225, 235):  # touchdown and push-off, ten steps for ages 0 to 9
        q = states[step]
        studio.pose(q, centre)
        item = dict(step=step, torso_x=q[0], torso_z=q[1], torso_pitch=q[2])
        for label, key in (("neutral", "neutral"), ("ours", "upper_quantile")):
            path = dest / f"{label}_{step:04}.png"
            studio.render(COLOURS[key], path)
            item[label] = path.name
            images.append(record(path, step=step, colour=COLOURS[key], **meta))
        frames.append(item)
    studio.close()
    save(dest / "strip.json", dict(ground_row=studio.ground, metres_per_pixel=1/studio.ppm,
                                   frames=frames))
    manifest("hopper_strip", images, scenario="clean_delay_0", camera="world-fixed", **camera)
    for key in ("neutral", "ours"):
        sheet([dest / f[key] for f in frames], args.scratch / f"B_{key}.png", 8, (174, 204))


if __name__ == "__main__":
    strip(parser().parse_args())

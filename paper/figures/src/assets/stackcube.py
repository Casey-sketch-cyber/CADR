"""Render a pre-placement state from a successful zero-delay Panda rollout."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import mani_skill.envs
import numpy as np
import torch
from mani_skill.agents.controllers.utils.kinematics import Kinematics
from mani_skill.render.shaders import PREBUILT_SHADER_CONFIGS, set_shader_pack
from mani_skill.utils import sapien_utils
from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper
from PIL import Image

from common import (ASSETS, ROOT, checkpoint, cutout, load, manifest, parser,
                    record, sheet, source, versions)
from dt_corl_delay.channel import PolicyInput
from dt_corl_delay.maniskill_diffusion import OfficialDiffusionPolicyController, _load_official_train_module

CONFIG = ROOT / "results/revision/E4/plan/configs/stackcube_seed103_direct_clean.json"


def policy(args, c, env):
    ckpt = checkpoint(args.archive, "stackcube", 103, "dp")
    upstream = load(ckpt.parents[1] / "run_manifest.json")["upstream"]
    for k, sha in upstream["file_sha256"].items():
        if k.endswith(("train.py", "conditional_unet1d.py")):
            assert hashlib.sha256((args.source / k).read_bytes()).hexdigest() == sha
    train = _load_official_train_module(args.source)
    # The official loader uses the demonstration file only for the two dimensions.
    shapes = SimpleNamespace(single_action_space=env.action_space,
                             single_observation_space=SimpleNamespace(
                                 shape=(c["obs_horizon"], *env.observation_space.shape)))
    model = SimpleNamespace(obs_horizon=c["obs_horizon"], act_horizon=c["act_horizon"],
                            pred_horizon=c["pred_horizon"], diffusion_step_embed_dim=64,
                            unet_dims=[64, 128, 256], n_groups=8)
    device = torch.device(c["device"])
    agent = train.Agent(shapes, model).to(device)
    agent.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["ema_agent"])
    return OfficialDiffusionPolicyController(agent.eval(), device, model.obs_horizon, model.act_horizon)


def rollout(args, c, env):
    u = env.unwrapped
    ctrl = policy(args, c, env)
    for episode in range(c["eval_episodes"]):
        seed = c["eval_seed"] + 100_003*episode
        obs, _ = env.reset(seed=seed)
        ctrl.set_episode_seed(seed)
        ctrl.reset(obs)
        candidates = []
        for step in range(1, c["environment"]["max_episode_steps"]+1):
            a = ctrl.act(PolicyInput(obs, ()), step-1)
            obs, reward, term, trunc, info = env.step(a)
            ctrl.observe_transition(a, reward, term, trunc)
            diff = (u.cubeA.pose.p-u.cubeB.pose.p)[0].cpu().numpy()
            if info["is_cubeA_grasped"] and np.linalg.norm(diff[:2]) < .025 and diff[2] > .052:
                candidates.append((step, u.get_state().clone(), diff))
            if info["success"] and candidates:
                t, state, offset = candidates[-1]
                print("Episode, step, offset, success step", episode, t, offset, step)
                return dict(episode=episode, environment_seed=seed, step=t, success_step=step,
                            cube_offset=offset.tolist(), state=state)
            if trunc:
                break
        print("No successful placement", episode)
    raise RuntimeError("no grasp before a successful placement")


def main(args):
    c = load(CONFIG)
    # Use ManiSkill's own torch IK path on CPU tensors on Windows, where
    # SAPIEN ships without the Pinocchio solver. Physics stays on PhysX CPU.
    kwargs = dict(c["environment"])
    kwargs.pop("type")
    with patch.object(Kinematics, "_setup_cpu", Kinematics._setup_gpu):
        env = gym.make(kwargs.pop("env_id"), num_envs=1, render_backend="gpu",
                       reconfiguration_freq=1, **kwargs)
        env = CPUGymWrapper(env, ignore_terminations=True, record_metrics=True)
        env = gym.wrappers.RescaleAction(env, min_action=-1., max_action=1.)
        path = args.scratch / "placement.pt"
        if args.reuse:
            pose = torch.load(path, weights_only=False)
            env.reset(seed=pose["environment_seed"])
        else:
            pose = rollout(args, c, env)
            torch.save(pose, path)
        env.unwrapped.set_state(pose.pop("state"))
        render(args, env.unwrapped, pose)
        env.close()


def render(args, u, pose):
    scene = u.scene.sub_scenes[0]
    keep = [k for k, v in u.segmentation_id_map.items()
            if v.name.startswith(("panda_", "camera_")) or v.name in ("cubeA", "cubeB")]
    set_shader_pack(PREBUILT_SHADER_CONFIGS["default"])
    scene.set_ambient_light([.56]*3)
    for light in scene.render_system.lights:
        light.shadow = False
        light.color = [.72]*3
    for body in scene.render_system.render_bodies:
        if body.entity.per_scene_id not in keep:
            body.visibility = 0
        else:
            for shape in body.render_shapes:
                for part in getattr(shape, "parts", [shape]):
                    mat = part.material
                    mat.specular, mat.metallic, mat.roughness = 0., 0., 1.

    w, h, ppm, ground = 660, 1290, 760, 1240
    if args.detail:
        w, h, ppm, ground = 1320, 1180, 1520, 1090
    centre = [-.395, 0, (ground-h/2)/ppm]
    eye = [centre[0], -5, centre[2]]
    cam = scene.add_camera("portrait", w*4, h*4, .2, .02, 20.)
    cam.entity.set_pose(sapien_utils.look_at(eye, centre).sp)
    cam.set_orthographic_parameters(.02, 20., -w/(2*ppm), w/(2*ppm), -h/(2*ppm), h/(2*ppm))
    scene.update_render()
    cam.take_picture()
    ids = cam.get_picture("Segmentation")[:, :, 1].copy()
    mask = np.isin(ids, keep)
    for k, v in u.segmentation_id_map.items():
        if v.name in ("cubeA", "cubeB"):
            rows, cols = np.nonzero(ids == k)
            assert len(rows) > 1000, v.name
            print(v.name, cols.min()/4, cols.max()/4, rows.min()/4, rows.max()/4)
            if v.name == "cubeB":
                assert abs(rows.max()/4-ground) < 1.5
                assert abs((cols.min()+cols.max())/8-(w/2+ppm*(float(v.pose.p[0, 0])-centre[0]))) < 1.5
    del ids
    rgb = cam.get_picture("Color")[:, :, :3]
    rgb = (np.clip(rgb, 0, 1)*255).astype(np.uint8)
    im = cutout(rgb, mask, (w, h))
    white = Image.new("RGB", im.size, "white")
    white.paste(im, mask=im.getchannel("A"))
    if args.detail:
        im.save(args.scratch / "stackcube_detail.png")
        white.save(args.scratch / "stackcube_detail_white.png")
        return
    out = ASSETS / "portraits"
    out.mkdir(parents=True, exist_ok=True)
    camera = dict(projection="orthographic", eye=eye, lookat=centre, size=im.size,
                  ground_row=ground, metres_per_pixel=1/ppm, supersampling=4)
    meta = dict(task="stackcube", training_seed=103, colour="natural", camera=camera,
                versions=versions("mani_skill", "sapien", "diffusers", "pytorch_kinematics"),
                **pose, **source(args.archive, "stackcube", 103, "dp"))
    images = []
    for name, bg, tile in [("stackcube", "transparent", im), ("stackcube_white", "white", white)]:
        path = out / f"{name}.png"
        tile.save(path)
        images.append(record(path, background=bg, **meta))
    manifest("stackcube", images, scenario="clean_delay_0", sim_backend="physx_cpu",
             inverse_kinematics="ManiSkill PyTorch solver on CPU tensors")
    sheet([ROOT / i["file"] for i in images], args.scratch / "A_stackcube.png", 2, (560, 455), True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--detail", action="store_true", help="tight 2x export in scratch only")
    main(p.parse_args())

"""Replay the locked case. Continue falls in situ without accumulating rewards."""
import random
from unittest.mock import patch

import numpy as np

from common import METHODS, load, parser, save
from dt_corl_delay import evaluate_checkpoints
from dt_corl_delay.channel import DelayedObservationChannel
from dt_corl_delay.delay_belief import CensoredAckDelayEstimator, ContentConditionedAgePosterior
from dt_corl_delay.delay_process import build_delay_process
from dt_corl_delay.upper_quantile import upper_age_quantile
from replay import config, environment, run, schedule
from select_episode import write_table


def diagnostics(c, initial):
    # Independent, read-only calculation from the same policy inputs, before
    # any quantile reduction. In-Order itself has no delay estimator.
    estimator = CensoredAckDelayEstimator(
        c["max_delay"], c["ack_lag"], c["posterior_memory_steps"],
        c["posterior_decay_time"], c["posterior_prior_strength"], use_censoring=c["use_censoring"])
    ages = ContentConditionedAgePosterior(c["max_delay"], c["age_posterior"])
    ages.reset(initial)

    def posterior(t, inp):
        q = estimator.update(t, inp.acknowledgements)
        p, _, changed = ages.probabilities(inp.observation, t, inp.acknowledgements,
                                         estimator.effective_age_probabilities(t), q)
        return p, changed
    return posterior


def episode(controller_factory, c, method, env_seed):
    env = environment(c["dataset_id"], None)
    obs, _ = env.reset(seed=env_seed)
    channel = DelayedObservationChannel(build_delay_process(c["scenarios"][0]),
                                        random.Random(env_seed+1), c["ack_lag"])
    channel.reset(obs.copy())
    ctrl = controller_factory()
    ctrl.reset(obs.copy())
    posterior = diagnostics(c, obs)
    expected = schedule(c, env_seed)
    rows, poses = [], [env.unwrapped.data.qpos.copy()]
    total, end, fall = 0.0, None, None
    for t in range(1150):
        received = channel.advance(t)
        action = ctrl.act(received.policy_input, decision_step=t)
        obs, reward, term, trunc, _ = env.step(action)
        ctrl.observe_transition(action.copy(), float(reward), bool(term), bool(trunc))
        delay = channel.send(obs.copy(), generated_step=t+1).delay
        if t < 1000:
            assert delay == expected[t]
        qpos = env.unwrapped.data.qpos.copy()
        poses.append(qpos)
        if end is None:
            p, changed = posterior(t, received.policy_input)
            mean = float(p @ np.arange(len(p)))
            selected = int(ctrl._diagnostics["selected_age"][-1])
            assert changed == ctrl._diagnostics["observation_changed"][-1]
            if method == "full_hazard":
                assert abs(mean-ctrl._diagnostics["effective_age_mean"][-1]) < 1e-10
            else:
                assert selected == upper_age_quantile(p, c.get("age_quantile", 1.0))
            total += float(reward)
            rows.append(dict(method=method, step=t+1, true_age=t-received.selected_packet.generated_step,
                             observation_changed=int(changed), posterior_mean_age=mean,
                             map_age=int(p.argmax()), selected_age="" if method == "full_hazard" else selected,
                             torso_z=qpos[1], torso_pitch=qpos[2], reward=float(reward),
                             cumulative_return=total, terminated=int(term)))
            if term:
                end = t+1
            elif trunc:
                break
        elif t+1 >= end+150:
            break
    if end is not None:
        # For the vertical torso capsule the lowest surface is z minus the
        # radius and the vertical projection of the half cylinder.
        radius, half = env.unwrapped.model.geom("torso_geom").size[:2]
        after = np.array(poses[end+1:])
        contact = np.flatnonzero(after[:, 1] <= radius + half*np.abs(np.cos(after[:, 2])))
        fall = end+1+int(contact[0] if contact.size else after[:, 1].argmin())
    env.close()
    return rows, np.array(poses), fall


def trace(args):
    choice = load(args.scratch / "selection.json")
    seed, i = choice["training_seed"], choice["episode"]
    rows, falls = [], {}
    for m in METHODS:
        c = config(seed, m)
        c["eval_seed"] += 100_003*i
        c["eval_episodes"] = 1
        # Take the exact controller factory from the checkpoint evaluator.
        # Its default step observer cannot extend the final transition.
        def capture(controller_factory, **kwargs):
            logged, states, falls[m] = episode(controller_factory, c, m, kwargs["seed"])
            assert len(logged) == choice["lengths"][m]
            assert logged[-1]["cumulative_return"] == choice["returns"][m]
            rows.extend(logged)
            np.save(args.scratch / f"{m}.npy", states)
            return {"returns": [logged[-1]["cumulative_return"]]}

        with patch.object(evaluate_checkpoints, "evaluate_controller", capture):
            run(args, c)
        print(m, "length", choice["lengths"][m], "fall", falls[m], flush=True)
    save(args.scratch / "falls.json", falls)
    write_table("qualitative_hopper_ood_changepoint.csv", rows)


if __name__ == "__main__":
    trace(parser().parse_args())

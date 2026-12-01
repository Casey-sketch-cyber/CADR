"""Policy-free sweep of estimator forgetting speed (D-M3a).

Replicates the controller's hazard age posterior with a per-episode reset and
reports, on changed-observation steps, the MAP accuracy and the mean signed age
error (negative = too young) of the MAP and of the upper-quantile rule, for
several decay times and prior strengths.
"""
import json
import random
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from dt_corl_delay.channel import DelayedObservationChannel  # noqa: E402
from dt_corl_delay.delay_belief import (  # noqa: E402
    CensoredAckDelayEstimator,
    ContentConditionedAgePosterior,
)
from dt_corl_delay.delay_process import build_delay_process  # noqa: E402

CONFIG = json.load(open(sys.argv[2]))
EPISODES = int(sys.argv[3])
SCENES = sys.argv[4].split(",")
DECAYS = (8.0, 12.0, 24.0, 48.0)
PRIORS = (0.2, 2.0)
ALPHAS = (0.75, 0.9)
HORIZON = 1000
WINDOWS = {"ood_changepoint": (250, 310)}


def quantile(p, alpha):
    return int(np.searchsorted(np.cumsum(p), alpha - 1e-12, side="left"))


def run(scenario, decay, prior):
    lo, hi = WINDOWS.get(scenario["name"], (50, HORIZON))
    n = acc = 0
    bias = {"map": 0.0, **{a: 0.0 for a in ALPHAS}}
    for episode in range(EPISODES):
        channel = DelayedObservationChannel(
            build_delay_process(scenario), random.Random(1001 + 100_003 * episode), ack_lag=1
        )
        channel.reset(np.array([0.0]))
        estimator = CensoredAckDelayEstimator(
            max_delay=32, ack_lag=1, memory_steps=128, decay_time=decay, prior_strength=prior
        )
        estimator.reset()
        posterior = ContentConditionedAgePosterior(32, "hazard")
        posterior.reset(np.array([0.0]))
        previous = np.array([0.0])
        for t in range(HORIZON):
            step = channel.advance(t)
            acks = step.policy_input.acknowledgements
            generation = step.selected_packet.generated_step
            observation = np.array([float(generation)])
            q = estimator.update(t, acks)
            p, _, _ = posterior.probabilities(
                observation, t, acks, estimator.effective_age_probabilities(t), q
            )
            changed = not np.array_equal(observation, previous)
            previous = observation
            if t > 0 and changed and lo <= t < hi:
                true_age = t - generation
                map_age = int(np.argmax(p))
                n += 1
                acc += map_age == true_age
                bias["map"] += map_age - true_age
                for a in ALPHAS:
                    bias[a] += quantile(p, a) - true_age
            channel.send(np.array([float(t + 1)]), generated_step=t + 1)
    return n, acc / n, {k: v / n for k, v in bias.items()}


print(f"{'scene':20s} {'tau':>5s} {'prior':>5s} {'n':>6s} {'MAP acc':>7s} {'MAP bias':>8s} "
      + " ".join(f"{'q' + str(a) + ' bias':>10s}" for a in ALPHAS))
for scenario in CONFIG["scenarios"]:
    if scenario["name"] not in SCENES:
        continue
    for prior in PRIORS:
        for decay in DECAYS:
            n, acc, bias = run(scenario, decay, prior)
            print(f"{scenario['name'][:20]:20s} {decay:5.0f} {prior:5.1f} {n:6d} {acc:7.2f} "
                  f"{bias['map']:8.2f} " + " ".join(f"{bias[a]:10.2f}" for a in ALPHAS))

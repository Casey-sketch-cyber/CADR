"""Policy-free check of the E2 grid (round-1 discussion with Gemini).

For each scene and decay time (prior_strength fixed at the deployed 2.0), replays
the controller's hazard age posterior and reports, on changed-observation steps:
MAP accuracy, and for each upper quantile alpha the young-error rate
(selected < true), the mean signed error, the rate of overshooting by >= 2
steps, and how often the quantile equals the oldest feasible age (the
in_order_age choice).

Usage: python3 -I estimator_quantile_sweep.py <src> <config.json> <episodes> <scenes>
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
PRIOR = 2.0
ALPHAS = (0.6, 0.75, 0.9, 0.95)
HORIZON = 1000
WINDOWS = {"ood_changepoint": (250, 310)}


def quantile(p, alpha):
    return int(np.searchsorted(np.cumsum(p), alpha - 1e-12, side="left"))


def run(scenario, decay):
    lo, hi = WINDOWS.get(scenario["name"], (50, HORIZON))
    n = acc = 0
    stats = {a: np.zeros(4) for a in ALPHAS}  # young, signed error, overshoot>=2, equals oldest
    for episode in range(EPISODES):
        channel = DelayedObservationChannel(
            build_delay_process(scenario), random.Random(1001 + 100_003 * episode), ack_lag=1
        )
        channel.reset(np.array([0.0]))
        estimator = CensoredAckDelayEstimator(
            max_delay=32, ack_lag=1, memory_steps=128, decay_time=decay, prior_strength=PRIOR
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
                oldest = int(np.nonzero(p > 0)[0].max())
                n += 1
                acc += int(np.argmax(p)) == true_age
                for a in ALPHAS:
                    k = quantile(p, a)
                    stats[a] += (k < true_age, k - true_age, k - true_age >= 2, k == oldest)
            channel.send(np.array([float(t + 1)]), generated_step=t + 1)
    return n, acc / n, {a: v / n for a, v in stats.items()}


print("cells per alpha: young-rate / mean error / overshoot>=2 rate / equals-oldest rate")
print(f"{'scene':22s} {'tau':>4s} {'n':>6s} {'MAPacc':>6s} " + " ".join(f"{'a=' + str(a):>23s}" for a in ALPHAS))
for scenario in CONFIG["scenarios"]:
    if scenario["name"] not in SCENES:
        continue
    for decay in DECAYS:
        n, acc, stats = run(scenario, decay)
        cells = " ".join("{:4.2f}/{:+5.2f}/{:4.2f}/{:4.2f}".format(*stats[a]) for a in ALPHAS)
        print(f"{scenario['name'][:22]:22s} {decay:4.0f} {n:6d} {acc:6.2f} {cells}", flush=True)

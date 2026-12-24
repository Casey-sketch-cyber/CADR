"""Run the frozen paired experiment and audit the actual channel inputs."""
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from unittest.mock import patch

import gymnasium as gym

from common import FIG, METHODS, ROOT, SEEDS, checkpoint, load, parser, save
from dt_corl_delay import delayed_eval, evaluate_checkpoints
from dt_corl_delay.channel import DelayedObservationChannel
from dt_corl_delay.delay_process import build_delay_process

SCENARIO = "ood_changepoint"
PLAN = ROOT / "results/revision"
TABLES = FIG / "source_tables"


def config(seed, method):
    e3 = load(PLAN / f"E3/plan/configs/hopper_seed{seed}_upper_quantile_tau12_a90.json")
    c = e3 if method == METHODS[2] else load(PLAN / f"E5/plan/configs/hopper_seed{seed}_{method}.json")
    c["scenarios"] = [s for s in e3["scenarios"] if s["name"] == SCENARIO]
    c["eval_seed"] = e3["eval_seed"]
    assert c["eval_episodes"] == 20 and c["scenarios"][0]["change_step"] == 250
    return c


def run(args, c):
    # Each evaluator invocation writes private input snapshots in scratch only.
    tmp = Path(mkdtemp(dir=args.scratch))
    save(tmp / "config.json", c)
    paths = [checkpoint(args.archive, "hopper", c["seed"], k) for k in ("iql", "cadr")]
    return evaluate_checkpoints.run(tmp / "config.json", *paths, tmp / "eval")


def environment(dataset_id, environment_config):
    # The archived Minari metadata specifies this Gymnasium task with no kwargs.
    assert dataset_id == "mujoco/hopper/medium-v0" and environment_config is None
    return gym.make("Hopper-v5")


def schedule(c, seed):
    process = build_delay_process(c["scenarios"][0])
    process.reset()
    rng = random.Random(seed + 1)
    return [process.sample(t, rng) for t in range(1, 1001)]


def batch(args, seed):
    for method in METHODS:
        c = config(seed, method)
        actual = []
        start = monotonic()

        class AuditChannel(DelayedObservationChannel):
            def reset(self, *a, **kw):
                print(seed, method, len(actual), round(monotonic()-start, 1), flush=True)
                actual.append([])
                super().reset(*a, **kw)

            def send(self, *a, **kw):
                packet = super().send(*a, **kw)
                actual[-1].append(packet.delay)
                return packet

        with patch.object(delayed_eval, "_recover_environment", environment), \
                patch.object(delayed_eval, "DelayedObservationChannel", AuditChannel):
            result = run(args, c)["evaluations"][SCENARIO]["cadr"]
        assert len(actual) == len(result["returns"]) == 20
        for i, delays in enumerate(actual):
            env_seed = c["eval_seed"] + 100_003*i
            assert result["episode_seeds"][i] == env_seed
            assert len(delays) == result["episode_lengths"][i]
            assert delays == schedule(c, env_seed)[:len(delays)]
        save(args.scratch / f"{seed}_{method}.json", dict(result=result, delays=actual))


if __name__ == "__main__":
    p = parser()
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(batch, args, seed) for seed in SEEDS]
        for job in futures:
            job.result()

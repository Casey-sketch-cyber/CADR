"""Choose the fixed lower median, without inspecting any poses."""
import csv
import json
import statistics
import tarfile

from common import METHODS, SEEDS, load, parser, save
from replay import PLAN, SCENARIO, TABLES, config, schedule

ARCHIVES = ("colab_revision_20261124/P2a/p2a_complete_snapshot.tar.gz",
            "colab_revision_20261203/E3/E3_private_snapshot.tar.gz")


def archived(archive, seed, method):
    uq = method == METHODS[2]
    run = f"hopper_seed{seed}"
    folder = (f"E3-run/{run}_upper_quantile_tau12_a90" if uq else
              f"outputs/{run}/revision_v2_t6_{run}_{method}__{run}")
    with tarfile.open(archive / "research" / ARCHIVES[uq]) as fp:
        summary = json.load(fp.extractfile(folder + "/summary.json"))
        return summary["evaluations"][SCENARIO]["cadr"]


def write_table(name, rows):
    TABLES.mkdir(exist_ok=True, parents=True)
    with (TABLES / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rank30(episodes):
    post, _, ours = METHODS
    keys = sorted(episodes, key=lambda k: (episodes[k][ours]-episodes[k][post], *k))
    assert len(keys) == 60
    return keys[29]


def choose(args):
    rows, episodes = [], {}
    for seed in SEEDS:
        logs = {m: load(args.scratch / f"{seed}_{m}.json") for m in METHODS}
        ref = {m: archived(args.archive, seed, m) for m in METHODS}
        for i in range(20):
            totals = episodes[seed, i] = {}
            reset = logs[METHODS[0]]["result"]["episode_seeds"][i]
            common = schedule(config(seed, METHODS[2]), reset)
            for m in METHODS:
                run = logs[m]["result"]
                n = run["episode_lengths"][i]
                assert reset == run["episode_seeds"][i] == ref[m]["episode_seeds"][i]
                assert common[:n] == logs[m]["delays"][i]
                totals[m] = run["returns"][i]
                rows.append(dict(training_seed=seed, episode=i, method=m,
                                 local_return=totals[m], local_length=n,
                                 archived_return=ref[m]["returns"][i]))
    seed, i = rank30(episodes)
    delta = {}
    with (PLAN / "E3/absolute.csv").open(encoding="utf8") as f:
        published = {(r["method"], int(r["tau"])): float(r["mean"]) for r in csv.DictReader(f)
                     if r["scenario"] == SCENARIO}
    for m in METHODS:
        group = [r for r in rows if r["method"] == m]
        delta[m] = statistics.fmean(r["local_return"]-r["archived_return"] for r in group)
        mean = statistics.fmean(r["archived_return"] for r in group)
        assert abs(mean - published[m, 12 if m == METHODS[2] else 48]) < 1e-9
    chosen = dict(rank=30, training_seed=seed, episode=i, returns=episodes[seed, i],
                  lengths={r["method"]: r["local_length"] for r in rows
                           if (r["training_seed"], r["episode"]) == (seed, i)},
                  local_minus_archived_mean=delta)
    write_table("qualitative_replay_returns.csv", rows)
    save(args.scratch / "selection.json", chosen)
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    choose(parser().parse_args())

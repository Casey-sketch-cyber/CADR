from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revision"))
try:
    import verify_stackcube_equivalence as verifier
finally:
    sys.path.pop(0)


def complete_report():
    split = {
        "method": verifier.SPLIT_METHOD,
        "training_episodes": 9, "validation_episodes": 1,
        "training_transitions": 90, "validation_transitions": 10,
    }
    layout = {
        "trajectory_keys_sha256": "c" * 64, "episodes": 10, "transitions": 100,
        "state_dimensions": [3], "action_dimensions": [2],
    }
    report = {
        "schema_version": 1, "stage": verifier.STAGE, "status": verifier.EQUIVALENT, "errors": [],
        "relative_mse_limit": verifier.RELATIVE_MSE_LIMIT, "original_dataset_sha256": verifier.ORIGINAL_DATASET_SHA256,
        "runtime": {"gpu": "Tesla T4", "torch": "synthetic fixture", "cuda": "synthetic fixture"},
        "candidate_a": {"sha256": "a" * 64, "bytes": 1, "metadata_sha256": verifier.METADATA_SHA256},
        "candidate_b": {"sha256": "b" * 64, "bytes": 2},
        "replay_comparison": {
            "passed": True, "trajectory_keys_match": True, "trajectory_layouts_match": True,
            "observations_bitwise_equal": True, "observation_arrays_compared": 10,
            "observation_arrays_mismatched": 0, "first_observation_mismatch": None,
            "a": layout.copy(), "b": layout.copy(),
        },
        "seeds": [],
    }
    for seed, (checkpoint_size, checkpoint_sha, summary_size, summary_sha) in verifier.ARCHIVE_PINS.items():
        report["seeds"].append({
            "training_seed": seed,
            "checkpoint": {"sha256": checkpoint_sha, "bytes": checkpoint_size},
            "archived_summary": {"sha256": summary_sha, "bytes": summary_size},
            "episode_split": {"archived": split.copy(), "recomputed": split.copy(), "match": True},
            "validation_mse": verifier.metric_evidence(1000.0, 1001.0, decisive=True),
            "validation_multistep_mse": verifier.metric_evidence(1.0, 10.0, decisive=False),
            "multistep_rollout_horizon": 8,
            "multistep_sequences_evaluated": 3,
            "normalization": {"state_mean_sha256": "d" * 64, "state_std_sha256": "e" * 64},
            "passed": True,
        })
    return report


class ReportTests(unittest.TestCase):
    def test_exact_threshold_passes_even_for_large_diagnostic_multistep_deviation(self):
        report = complete_report()
        self.assertEqual(verifier.checked_result(report), verifier.EQUIVALENT)
        self.assertEqual(verifier.validate_passed_report(report), {"sha256": "a" * 64, "bytes": 1})

    def test_one_seed_over_threshold_fails_and_label_cannot_override(self):
        report = complete_report()
        row = report["seeds"][-1]
        row["validation_mse"] = verifier.metric_evidence(1000.0, 1001.01, decisive=True)
        row["passed"] = False
        with self.assertRaisesRegex(ValueError, "contradicts"):
            verifier.validate_passed_report(report)
        report["status"] = verifier.NOT_EQUIVALENT
        self.assertEqual(verifier.checked_result(report), verifier.NOT_EQUIVALENT)
        with self.assertRaisesRegex(ValueError, "has not passed"):
            verifier.validate_passed_report(report)

    def test_mismatching_episode_split_fails_even_with_identical_metrics(self):
        report = complete_report()
        row = report["seeds"][-1]
        row["episode_split"]["recomputed"].update(training_transitions=91, validation_transitions=9)
        row["episode_split"]["match"] = row["passed"] = False
        row["validation_mse"] = verifier.metric_evidence(1000.0, 1000.0, decisive=True)
        report["status"] = verifier.NOT_EQUIVALENT
        self.assertEqual(verifier.checked_result(report), verifier.NOT_EQUIVALENT)

    def test_report_rejects_missing_seed_or_substituted_archive(self):
        report = complete_report()
        short_report = deepcopy(report)
        short_report["seeds"].pop()
        with self.assertRaisesRegex(ValueError, "101 through 105"):
            verifier.validate_passed_report(short_report)
        report["seeds"][0]["archived_summary"]["sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "pinned checkpoint and archive"):
            verifier.validate_passed_report(report)

    def test_missing_or_incomplete_archived_summary_is_unverifiable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = root / "a.h5", root / "b.h5"
            a.write_bytes(b"fixture-A")
            b.write_bytes(b"fixture-B")
            a.with_suffix(".json").write_bytes(b"{}")
            archive = root / "formal_v1_dp_dynamics_stackcube_seed101" / "summary.json"
            archive.parent.mkdir()
            archive.write_text(json.dumps({
                "episode_split": complete_report()["seeds"][0]["episode_split"]["archived"],
                "dynamics_validation": {"validation_mse": 0.125},
            }), encoding="utf-8")
            archive_pin = (*verifier.ARCHIVE_PINS[101][:2], archive.stat().st_size, verifier.sha256(archive))
            with (
                patch.object(verifier, "METADATA_SHA256", sha256(b"{}").hexdigest()),
                patch.dict(verifier.ARCHIVE_PINS, {101: archive_pin}),
                patch.object(verifier, "compare_replays", return_value=complete_report()["replay_comparison"]),
                patch.object(verifier, "validation_runtime") as runtime,
            ):
                report = verifier.verify(root, a, b, root)
            self.assertEqual(report["status"], verifier.UNVERIFIABLE)
            self.assertEqual(verifier.checked_result(report), verifier.UNVERIFIABLE)
            self.assertEqual({error["scope"] for error in report["errors"]}, {
                f"archive_seed{seed}" for seed in verifier.ARCHIVE_PINS
            })
            self.assertEqual(report["errors"][0]["error"], "KeyError")
            runtime.assert_not_called()


class ReplayComparisonTests(unittest.TestCase):
    def setUp(self):
        try:
            import h5py
            import numpy
        except (ImportError, OSError) as exception:
            self.skipTest(f"optional HDF5 dependency unavailable: {exception}")
        self.h5py, self.numpy = h5py, numpy
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.a = Path(self.scratch.name) / "a.h5"
        self.b = Path(self.scratch.name) / "b.h5"

    def replay(self, path, *, key="traj_0", negative_zero=False, action=1, action_dim=2):
        with self.h5py.File(path, "w") as handle:
            episode = handle.create_group(key)
            episode["obs"] = self.numpy.array(
                [[-0.0 if negative_zero else 0.0, 1.0], [1.0, 2.0], [2.0, 3.0]],
                dtype=self.numpy.float32,
            )
            episode["actions"] = self.numpy.full((2, action_dim), action, dtype=self.numpy.float32)

    def test_container_and_action_payloads_may_differ_under_preregistered_gate(self):
        self.replay(self.a)
        self.replay(self.b, action=0.25)
        self.assertNotEqual(verifier.file_identity(self.a), verifier.file_identity(self.b))
        evidence = verifier.compare_replays(self.a, self.b)
        self.assertTrue(evidence["passed"])
        self.assertEqual(evidence["a"]["transitions"], 2)

    def test_signed_zero_is_a_decoded_observation_byte_mismatch(self):
        self.replay(self.a)
        self.replay(self.b, negative_zero=True)
        evidence = verifier.compare_replays(self.a, self.b)
        self.assertFalse(evidence["passed"])
        self.assertTrue(evidence["trajectory_layouts_match"])
        self.assertEqual(evidence["observation_arrays_mismatched"], 1)
        self.assertEqual(evidence["first_observation_mismatch"], "traj_0")

    def test_keys_and_action_shapes_are_compared_separately(self):
        self.replay(self.a)
        self.replay(self.b, action_dim=3)
        evidence = verifier.compare_replays(self.a, self.b)
        self.assertTrue(evidence["observations_bitwise_equal"])
        self.assertFalse(evidence["trajectory_layouts_match"])
        self.assertFalse(evidence["passed"])
        self.replay(self.b, key="traj_1")
        self.assertFalse(verifier.compare_replays(self.a, self.b)["trajectory_keys_match"])


if __name__ == "__main__":
    unittest.main()

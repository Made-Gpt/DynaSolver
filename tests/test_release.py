"""Offline release checks. Run with python -m unittest discover -s tests."""

from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "baselines" / "src")]

from dynasolver.checkpoint import DynamicStateNormalizer, load_trajectory_arrays
from dynasolver.eval import rollout_vp
from dynasolver.metrics import resolve_scoring, score_frame
from multibaseline.contract import resolve_hdf5_path
from multibaseline.new_baselines import LinearNOTransitionAdapter
from multibaseline.persistent_graph_dataset import resolve_selection_split
from multibaseline.rollout import rollout_target
from scripts import demo, download_checkpoints, verify_dataset
from dynasolver.data_provider.dynamic_cfd import load_trajectory_manifest
from dynasolver.data_provider.temporal_cfd import (
    SameWindowLengthBatchSampler,
    TemporalCFDWindowDataset,
)


class ArtifactTests(unittest.TestCase):
    def test_catalog_matches_launchers_and_registry(self):
        catalog = download_checkpoints.load_catalog()
        registry = yaml.safe_load(
            (ROOT / "baselines/configs/robocfd4d_base.yaml").read_text()
        )
        arms = {row["arm"]: row for row in catalog["checkpoints"]}
        self.assertEqual(len(arms), 23)
        self.assertEqual(set(arms), set(registry["baselines"]))
        self.assertEqual(
            {p.stem for p in (ROOT / "scripts/baselines").glob("*.sh")},
            set(arms) | {"persistence"},
        )
        for name, row in registry["baselines"].items():
            self.assertTrue((ROOT / row["script"]).is_file())
            self.assertTrue((ROOT / row["trainer"]).is_file())
            self.assertEqual(row["checkpoint"], arms[name]["checkpoint_file"])
        for entry in [catalog["dynasolver"], *arms.values()]:
            self.assertEqual(set(entry["aux_files"]), set(entry["aux_sha256"]))
            for digest in [entry["sha256"], *entry["aux_sha256"].values()]:
                self.assertRegex(digest, r"^[a-f0-9]{64}$")

    def test_downloader_verifies_by_default(self):
        data = b"weights"
        digest = hashlib.sha256(data).hexdigest()
        catalog = {
            "checkpoints": [],
            "modelscope_repo": "example/project",
            "dynasolver": {
                "checkpoint_file": "model.pt",
                "sha256": digest,
                "aux_files": ["config.yaml"],
                "aux_sha256": {"config.yaml": digest},
            },
        }
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(download_checkpoints, "load_catalog", return_value=catalog),
            patch.object(download_checkpoints, "download_patterns") as fetch,
            patch.object(
                sys,
                "argv",
                ["download_checkpoints.py", "--model", "dynasolver", "--out-dir", d],
            ),
            redirect_stdout(io.StringIO()),
        ):
            model = Path(d) / "model.pt"
            aux = Path(d) / "config.yaml"
            model.write_bytes(data)
            self.assertEqual(download_checkpoints.main(), 1)
            fetch.assert_called_once()
            aux.write_bytes(b"changed")
            self.assertEqual(download_checkpoints.main(), 1)
            aux.write_bytes(data)
            self.assertEqual(download_checkpoints.main(), 0)
            model.write_bytes(b"truncated")
            fetch.reset_mock()
            sys.argv.append("--verify-only")
            self.assertEqual(download_checkpoints.main(), 1)
            fetch.assert_not_called()

    def test_demo_rejects_bad_cache_offline(self):
        with tempfile.TemporaryDirectory() as d:
            asset = Path(d) / "sample"
            asset.write_bytes(b"original")
            demo._fetch(asset, "unused", hashlib.sha256(b"original").hexdigest(), True)
            with self.assertRaisesRegex(RuntimeError, "invalid cache"):
                demo._fetch(asset, "unused", "0" * 64, True)
            self.assertEqual(asset.read_bytes(), b"original")

    def test_bad_response_does_not_replace_cached_file(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("requests.get") as get,
            patch("time.sleep"),
        ):
            asset = Path(d) / "data.h5"
            asset.write_bytes(b"old")
            get.return_value.__enter__.return_value.iter_content.return_value = [b"bad"]
            with self.assertRaisesRegex(RuntimeError, "Integrity"):
                demo._fetch(asset, "unused", "0" * 64, False)
            self.assertEqual(asset.read_bytes(), b"old")
            self.assertEqual(list(Path(d).iterdir()), [asset])

    def test_config_paths_and_replay_schedule(self):
        from dynasolver.train import (
            load_config,
            parse_replay_prob_schedule,
            replay_prob_for_epoch,
        )

        with patch.dict("os.environ", {"DATA_DIR": "./test data"}):
            config = load_config(ROOT / "configs/robocfd4d_mini.yaml")
        self.assertEqual(
            Path(config["paths"]["manifest"]),
            Path("test data/RoboCFD-4D/processed/52_18_34/mini/temporal_manifest.json"),
        )
        schedule = parse_replay_prob_schedule(
            [
                {"until_epoch": 2, "prob": 0.0, "mode": "hold"},
                {"until_epoch": 3, "prob": 0.5, "mode": "hold"},
            ]
        )
        probs = [
            replay_prob_for_epoch(
                e, clip_replay=True, replay_prob=0.5, schedule=schedule
            )
            for e in range(1, 6)
        ]
        self.assertEqual(probs, [0.0, 0.0, 0.5, 0.5, 0.5])

    def test_verify_subset_checks_metadata_and_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / "sample.h5"
            data.write_bytes(b"original")
            entry = {
                "hdf5_path": data.name,
                "sha256": download_checkpoints.sha256_file(data),
            }
            checks = {}
            for name in ("manifest.json", "temporal_manifest.json", "normalizer.json"):
                path = root / name
                path.write_text(json.dumps({"trajectories": [entry]}))
                checks[name] = download_checkpoints.sha256_file(path)
            self.assertEqual(verify_dataset.verify_subset(root, checks), 1)
            data.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "sample.h5"):
                verify_dataset.verify_subset(root, checks)
            (root / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "metadata"):
                verify_dataset.verify_subset(root, checks)

    def test_baseline_dispatch_imports_no_optional_models(self):
        # An independent interpreter avoids false positives from the test runner's own imports.
        script = """
import sys
from baselines.scripts import evaluate_baselines as entry
assert len(entry.ARMS) == 24
assert not set(sys.modules).intersection({"dgl", "neuralop", "torch_geometric", "omegaconf", "diffusers"})
"""
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True)


class DataTests(unittest.TestCase):
    def test_manifest_relative_paths_and_mini_split(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = Path(d) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {"trajectories": [{"split": "train"}, {"split": "validation"}]}
                )
            )
            self.assertEqual(
                resolve_hdf5_path(manifest, "README.md"), manifest.parent / "README.md"
            )
            self.assertEqual(resolve_selection_split(manifest), "validation")
            with self.assertRaises(ValueError):
                resolve_selection_split(manifest, preferred="test")

    def test_require_digests_and_reject_duplicate_trajectories(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "manifest.json"
            h5 = path.parent / "traj.h5"
            h5.write_bytes(b"contents")
            item = dict(
                split="train",
                robot="a1",
                trajectory_id="a1-1",
                point_bank_id="same",
                hdf5_path=h5.name,
            )

            def load(*rows):
                path.write_text(json.dumps(dict(schema_version=1, trajectories=rows)))
                return load_trajectory_manifest(
                    path, require_all_splits=False, verify_hashes=True
                )

            with self.assertRaisesRegex(ValueError, "required"):
                load(item)
            for invalid in ["+" + "0" * 63, "1" * 63, "_" * 64]:
                with self.assertRaisesRegex(ValueError, "hexadecimal"):
                    load(dict(item, sha256=invalid))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load(dict(item, sha256="0" * 64))
            item["sha256"] = download_checkpoints.sha256_file(h5)
            self.assertEqual(load(item).records[0].hdf5_path, h5.resolve())
            with self.assertRaisesRegex(ValueError, "split leakage"):
                load(item, dict(item, trajectory_id="a1-2", split="test"))

    def test_partial_clips_cover_transitions_once_and_batch_by_length(self):
        with tempfile.TemporaryDirectory() as d:
            n, t = 6, 50
            path = Path(d) / "manifest.json"
            h5 = path.parent / "sample.h5"
            with h5py.File(h5, "w") as h:
                h["points_world_m"] = h["query_xyz_normalized"] = np.zeros((n, 3))
                h["state_raw"] = np.broadcast_to(np.arange(t)[:, None, None], (t, n, 4))
                h["times"] = np.arange(t)
                h["valid_mask"] = h["fluid_mask"] = np.ones((t, n))
                h["sdf"] = np.ones((t, n))
                h["nearest_normal"] = np.zeros((t, n, 3))
                h["wall_velocity"] = np.zeros((t - 1, n, 3))
                h["boundary_feat"] = np.zeros((t - 1, n, 8))
                h["static_fx"] = np.zeros((t, n, 11))
                h["loss_weight"] = np.ones(n)
                h["link_velocity"] = np.zeros((t - 1, 1, 6))
                h["link_transform"] = np.zeros((t, 1, 4, 4))
            item = dict(
                split="train",
                robot="a1",
                trajectory_id="a1-1",
                point_bank_id="same",
                hdf5_path=h5.name,
                speed_m_per_s=1,
            )
            path.write_text(json.dumps(dict(schema_version=1, trajectories=[item])))
            man = load_trajectory_manifest(path, require_all_splits=False)
            norm = DynamicStateNormalizer(
                u_ref_m_per_s=1,
                l_ref_m=1,
                p_farfield_kinematic=0,
                mean=[0] * 4,
                std=[1] * 4,
            )
            args = dict(fixed_window_frames=5, sample_stride=5, history_frames=4)
            full = TemporalCFDWindowDataset(man, "train", norm, **args)
            self.assertEqual(len(full), 9)
            ds = TemporalCFDWindowDataset(
                man, "train", norm, keep_partial_clip=True, **args
            )
            self.assertEqual(len(ds), 10)
            sampler = SameWindowLengthBatchSampler(ds, 4, shuffle=True, seed=17)
            positions = []
            for indices in sampler:
                self.assertEqual(len({ds.window_length_at(i) for i in indices}), 1)
                for i in indices:
                    clip = ds[i]
                    np.testing.assert_array_equal(
                        clip["state"][:, 0, 0] + 1, clip["target_states"][:, 0, 0]
                    )
                    positions.extend(clip["target_states"][:, 0, 0].tolist())
            self.assertEqual(sorted(positions), list(range(1, 50)))
            self.assertEqual(ds[9]["window_length"], 4)
            with self.assertRaisesRegex(ValueError, "sample_stride"):
                TemporalCFDWindowDataset(
                    man,
                    "train",
                    norm,
                    fixed_window_frames=5,
                    sample_stride=1,
                    keep_partial_clip=True,
                )
            for f in ds._handles.values():
                f.close()

    def test_surface_layouts_preserve_subset_order_and_speed(self):
        n = 8
        valid = np.ones((2, n), dtype=bool)
        fluid = valid.copy()
        fluid[:, 6] = False
        surface = np.zeros_like(valid)
        surface[:, [1, 7]] = True
        normalizer = DynamicStateNormalizer(
            u_ref_m_per_s=1,
            l_ref_m=1,
            p_farfield_kinematic=0,
            mean=[0] * 4,
            std=[1] * 4,
        )
        with tempfile.TemporaryDirectory() as d:
            for key, layout in [
                ("surface_mask", surface.reshape(2, 2, 2, 2)),
                ("surface_mask", surface),
                ("surface_mask_flat", surface),
            ]:
                path = Path(d) / "traj.h5"
                with h5py.File(path, "w") as h:
                    h["points_world_m"] = h["query_xyz_normalized"] = np.arange(
                        n * 3
                    ).reshape(n, 3)
                    h["state_raw"] = np.full((2, n, 4), 4.0)
                    h["static_fx"] = np.zeros((2, n, 11))
                    h["boundary_feat"] = np.zeros((1, n, 8))
                    h["times"] = [0.0, 1.0]
                    h["loss_weight"] = np.ones(n)
                    h["valid_mask"], h["fluid_mask"] = valid, fluid
                    h[key] = layout
                args = dict(
                    point_indices=np.array([7, 6, 1]), normalizer=normalizer, speed=2
                )
                tr = load_trajectory_arrays(path, **args)
                np.testing.assert_array_equal(
                    tr["surface_mask"][0], [True, False, True]
                )
                np.testing.assert_array_equal(tr["query_xyz"][:, 0], [21, 18, 3])
                np.testing.assert_array_equal(tr["state"][0, 0], [2, 2, 2, 1])
                np.testing.assert_array_equal(tr["state"][0, 1], [0] * 4)
                with_surface = load_trajectory_arrays(path, **args, fluid_only=False)
                np.testing.assert_array_equal(with_surface["state"][0, 1], [2, 2, 2, 1])

    def test_linearno_preserves_batch_axis(self):
        class SingleCloud(torch.nn.Module):
            def forward(self, data):
                assert data.x.ndim == 2
                return data.x[:, :4]

        model = LinearNOTransitionAdapter(SingleCloud(), input_dim=5)
        for size in [1, 2]:
            inputs = torch.randn(size, 3, 5)
            torch.testing.assert_close(model(inputs), inputs[..., :4])

    def test_unet_crop_restores_all_grid_points(self):
        from multibaseline import unet_adapter

        class Echo(torch.nn.Module):
            def forward(self, lattice):
                self.shape = tuple(lattice.shape)
                return lattice[..., :4]

        echo = Echo()
        with patch.object(unet_adapter, "build_official_unet3d", return_value=echo):
            model = unet_adapter.RoboCFDUnet3d(check_axis_order=False)
        features = torch.randn(1, 31824, 16)
        torch.testing.assert_close(model(None, features), features[..., :4])
        self.assertEqual(echo.shape, (1, 52, 24, 36, 16))


class RolloutTests(unittest.TestCase):
    def test_weighting_and_nondimensionalization(self):
        # Normalized zero means physical velocity (1,0,0) and pressure 2.
        target = torch.zeros(3, 4)
        pred = torch.tensor([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [999.0] * 4])
        args = (
            pred,
            target,
            torch.tensor([True, True, False]),
            torch.tensor([1.0, 2.0, 1.0]),
            torch.tensor([1.0, 0.0, 0.0, 2.0]),
            torch.tensor([1.0, 1.0, 1.0, 2.0]),
        )
        for baseline in [True, False]:
            common = resolve_scoring("common", baseline=baseline)
            self.assertTrue(common.fluid_only)
            vel, pressure, joint = score_frame(*args, common)
            self.assertAlmostEqual(vel, math.sqrt(2 / 3), places=6)
            self.assertAlmostEqual(pressure, math.sqrt(1 / 3), places=6)
            self.assertAlmostEqual(joint, math.sqrt(6 / 15), places=6)
            self.assertNotAlmostEqual((vel + pressure) / 2, joint)
        reported = resolve_scoring("reported", baseline=True)
        self.assertFalse(reported.fluid_only)
        vel, pressure, _ = score_frame(*args, reported)
        self.assertAlmostEqual(vel, math.sqrt(4 / 5), places=6)
        self.assertAlmostEqual(pressure, math.sqrt(1 / 5), places=6)
        self.assertFalse(resolve_scoring("reported", baseline=False).weight_inside_norm)

    def test_training_selection_merges_volume_and_surface(self):
        sample = dict(
            volume_mask=torch.tensor([True, False, False]),
            surface_mask=torch.tensor([False, True, False]),
            volume_target=torch.ones(3, 4),
            surface_target=torch.zeros(3, 4),
        )
        y, mask = rollout_target(sample, "selection")
        torch.testing.assert_close(y[:, 0], torch.tensor([1.0, 0.0, 0.0]))
        torch.testing.assert_close(mask, torch.tensor([True, True, False]))

    def test_short_rollout_does_not_export_future_ground_truth(self):
        trajectory = dict(
            frames=5,
            state=torch.arange(20).reshape(5, 1, 4).float(),
            static_fx=torch.zeros(5, 1, 11),
            boundary_feat=torch.zeros(4, 1, 8),
            query_xyz=torch.zeros(1, 3),
            base_weight=torch.ones(1),
            valid=torch.ones(5, 1, dtype=torch.bool),
            fluid=torch.ones(5, 1, dtype=torch.bool),
        )
        result = rollout_vp(
            None,
            trajectory,
            history_frames=3,
            device=torch.device("cpu"),
            max_steps=1,
            keyframe_timeline=[0, 2, 4],
            metric_space="nondim",
            norm_mean=torch.zeros(4),
            norm_std=torch.ones(4),
            persistence=True,
        )
        self.assertEqual(result["keyframe_timeline"], [0, 2])
        self.assertEqual(result["pred_state"].shape, (2, 1, 4))
        np.testing.assert_array_equal(result["pred_state"][0], result["pred_state"][1])
        np.testing.assert_array_equal(result["gt_state"][1], trajectory["state"][2])


if __name__ == "__main__":
    unittest.main()

"""Durable summaries, token budgets across resumes, and nonfatal training integration."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from llm_training.experiments.registry import Registry, summary, token_origin
from llm_training.pretraining.tracking import log_run


class RegistryTests(unittest.TestCase):
    def run_dir(self, root):
        path = root / "run"
        path.mkdir()
        metadata = dict(run_name="example", started_at="2026-01-01", status="completed",
                        backend="mlx", model_config=dict(vocab_size=100, d_model=8, n_layers=2,
                        context_length=128, n_heads=2), training_config=dict(batch_size=2),
                        parameter_count=1234, tokens_per_update=20_000_000,
                        tokenizer_sha256="test", data_config={"subset": "test"})
        (path / "metadata.json").write_text(json.dumps(metadata))
        with (path / "metrics.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "tokens_processed", "elapsed_seconds", "train_loss", "val_loss"])
            writer.writeheader()
            for values in ((0, 0, 0, None, 6), (5, 110_000_000, 10, 4, 4.5), (10, 210_000_000, 20, 3.5, 4)):
                writer.writerow(dict(zip(writer.fieldnames, values)))
        return path, metadata

    def test_summary_milestones_timing_and_idempotent_move(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, metadata = self.run_dir(root)
            db = Registry(root / "registry.sqlite3")
            run_id = db.sync_run(path)
            db.sync_run(path)
            self.assertEqual(db.connection.execute("SELECT count(*) FROM runs").fetchone()[0], 1)
            rows = db.connection.execute("SELECT * FROM milestones ORDER BY target_tokens").fetchall()
            self.assertEqual([(r["target_tokens"], r["actual_tokens"], r["offset_tokens"]) for r in rows],
                             [(100_000_000, 110_000_000, 10_000_000), (200_000_000, 210_000_000, 10_000_000)])
            row = db.connection.execute("SELECT * FROM runs").fetchone()
            self.assertEqual(row["wall_tokens_per_second"], 10_500_000)
            self.assertEqual(row["median_interval_tokens_per_second"], 10_500_000)
            moved = root / "archive"
            path.rename(moved)
            self.assertEqual(db.sync_run(moved), run_id)
            self.assertEqual(db.connection.execute("SELECT count(*) FROM runs").fetchone()[0], 1)
            db.close()

    def test_export_restore_and_removed_artifacts_keep_knowledge(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, _ = self.run_dir(root)
            registry = Registry(root / "registry.sqlite3")
            registry.sync_run(path)
            registry.export(root / "summary.json")
            registry.close()
            restored = Registry(root / "restored.sqlite3")
            restored.restore(root / "summary.json")
            path.rename(root / "removed")
            restored.refresh_presence()
            row = restored.connection.execute("SELECT * FROM runs").fetchone()
            self.assertEqual(row["artifacts_present"], 0)
            self.assertEqual(row["best_val_loss"], 4)
            self.assertEqual(restored.connection.execute("SELECT count(*) FROM milestones").fetchone()[0], 2)
            restored.close()

    def test_validation_key_and_snapshot_survive_cache_removal(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, metadata = self.run_dir(root)
            cache = root / "cache"
            cache.mkdir()
            (cache / "val.bin").write_bytes(b"validation token bytes")
            metadata["token_cache"] = {"directory": str(cache)}
            (path / "metadata.json").write_text(json.dumps(metadata))
            db_path = root / "registry.sqlite3"
            db = Registry(db_path)
            db.sync_run(path)
            key = db.connection.execute("SELECT validation_id FROM runs").fetchone()[0]
            (cache / "val.bin").unlink()
            db.sync_run(path)
            row = db.connection.execute("SELECT * FROM runs").fetchone()
            self.assertEqual(row["validation_id"], key)
            self.assertEqual(row["validation_identity_kind"], "token_bytes")
            db.export(db_path.with_suffix(".json"))
            db.close()
            db_path.unlink()
            restored = Registry(db_path)  # Automatic recovery from adjacent JSON.
            self.assertEqual(restored.connection.execute("SELECT validation_id FROM runs").fetchone()[0], key)
            restored.close()

    def test_inference_pilot_is_idempotent_and_survives_snapshot_restore(self):
        from llm_training.inference.recording import record_pilot
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, _ = self.run_dir(root)
            pilot = {
                "metadata": {"target": "fixture", "local_draft": {
                    "checkpoint_manifest": str(path / "checkpoint.json"), "weights": "fixture.safetensors",
                    "step": 10, "tokens_processed_total": 1000, "parameter_count": 1234}},
                "prompt_ids": [1, 2],
                "standalone": [{"model": "target", "tokens_per_second": 100},
                               {"model": "draft", "tokens_per_second": 1000}],
                "comparison": [{"draft_tokens": 2, "proposed": 4, "accepted": 2,
                                "decode_seconds": .1, "output_tokens": 4,
                                "decode_speedup": 1.2, "matches_target": True}],
            }
            db_path = root / "registry.sqlite3"
            record_pilot(pilot, db_path=db_path)
            record_pilot(pilot, db_path=db_path)
            snapshot = db_path.with_suffix(".json")
            restored = Registry(root / "restored.sqlite3")
            restored.restore(snapshot)
            rows = restored.connection.execute("SELECT * FROM inference_benchmarks").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["acceptance"], .5)
            self.assertEqual(rows[0]["draft_tok_s"], 1000)
            self.assertEqual(rows[0]["checkpoint_step"], 10)
            restored.close()

    def test_changed_batch_resume_uses_parent_counts(self):
        with TemporaryDirectory() as temporary:
            parent = Path(temporary)
            previous = dict(step=100, model_config=dict(context_length=10),
                            training_config=dict(batch_size=100))
            (parent / "checkpoint.json").write_text(json.dumps(previous))
            current = dict(start_step=100, model_config=dict(context_length=10),
                           training_config=dict(batch_size=200), resumed_from=str(parent))
            self.assertEqual(token_origin(current, {}), (100_000, "resume_lineage"))
            current["tokens_before_start"] = 123456
            self.assertEqual(token_origin(current, {}), (123456, "explicit"))

    def test_resume_milestones_do_not_invent_earlier_evaluations(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, metadata = self.run_dir(root)
            metadata.update(tokens_before_start=190_000_000, start_step=0)
            row, milestones = summary(path, metadata)
            self.assertEqual(row["total_tokens"], 400_000_000)
            self.assertEqual([m["target_tokens"] for m in milestones], [200_000_000, 300_000_000, 400_000_000])

    def test_training_callback_updates_database_and_snapshot(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "training"
            path.mkdir()
            db_path = root / "registry.sqlite3"
            metadata = dict(model_config=dict(vocab_size=8, context_length=8),
                            training_config=dict(batch_size=2), parameter_count=64)
            with patch.dict("os.environ", {"LLM_EXPERIMENT_DB": str(db_path)}):
                with log_run(path, metadata) as record:
                    record(0, None, 4, {"tokens_processed": 0, "elapsed_seconds": .1})
                    record(2, 3, 3.5, {"tokens_processed": 32, "elapsed_seconds": 1})
            db = Registry(db_path)
            row = db.connection.execute("SELECT * FROM runs").fetchone()
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["total_tokens"], 32)
            self.assertTrue(db_path.with_suffix(".json").exists())
            db.close()

    def test_registry_failure_does_not_abort_training(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "training"
            path.mkdir()
            with patch.dict("os.environ", {"LLM_EXPERIMENT_DB": str(root)}):
                with self.assertWarnsRegex(RuntimeWarning, "registry update failed"):
                    with log_run(path, {"model_config": {"vocab_size": 8}}) as record:
                        record(1, 3, 4)
            self.assertEqual(json.loads((path / "metadata.json").read_text())["status"], "completed")


if __name__ == "__main__":
    unittest.main()

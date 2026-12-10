"""Config intent is required for new runs and survives registry/schema updates."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from llm_training.experiments.config import training_description
from llm_training.experiments.registry import Registry, summary


class DescriptionTests(unittest.TestCase):
    def test_description_required_for_new_runs_legacy_resume_optional(self):
        for value in (None, '', '  ', 3, False, [], {}):
            with self.assertRaisesRegex(ValueError, 'description'):
                training_description({'description': value})
        self.assertIsNone(training_description({}, allow_legacy=True))
        self.assertEqual(training_description({'description': '  intent  '}), 'intent')
        with self.assertRaises(ValueError):
            training_description({'description': ''}, allow_legacy=True)

    def test_repository_training_configs_describe_intent(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / 'configs/pretraining').glob('*.toml'):
            with self.subTest(path=path.name):
                self.assertTrue(training_description(tomllib.loads(path.read_text())))

    def test_registry_migrates_existing_database_and_preserves_authored_description(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / 'run'
            run.mkdir()
            metadata = dict(run_name='test', started_at='2026-01-01',
                            model_config={'vocab_size': 8, 'context_length': 4},
                            training_config={'batch_size': 1},
                            description='Intent: verify persistence. Architecture: tiny GPT. Hyperparameters: short fixture.')
            (run / 'metadata.json').write_text(json.dumps(metadata))
            db_path = root / 'registry.sqlite3'
            db = Registry(db_path)
            db.sync_run(run)
            # Simulate the already-created database from before these columns existed.
            db.connection.execute('ALTER TABLE runs DROP COLUMN description')
            db.connection.execute('ALTER TABLE runs DROP COLUMN description_source')
            db.connection.commit()
            db.close()
            migrated = Registry(db_path)
            migrated.sync_run(run)
            row = migrated.connection.execute('SELECT description,description_source FROM runs').fetchone()
            self.assertEqual(row['description'], metadata['description'])
            self.assertEqual(row['description_source'], 'metadata')
            metadata.pop('description')
            (run / 'metadata.json').write_text(json.dumps(metadata))
            migrated.sync_run(run)
            self.assertIsNotNone(migrated.connection.execute('SELECT description FROM runs').fetchone()[0])
            migrated.export(root / 'snapshot.json')
            migrated.close()
            restored = Registry(root / 'restored.sqlite3')
            restored.restore(root / 'snapshot.json')
            self.assertIsNotNone(restored.connection.execute('SELECT description FROM runs').fetchone()[0])
            restored.close()

    def test_saved_config_description_backfills_without_changing_run(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'metadata.json').write_text(json.dumps({'model_config': {'vocab_size': 8}}))
            config = 'description = "Intent: saved fixture. Architecture: dense. Hyperparameters: test."\n'
            (root / 'config.toml').write_text(config)
            row, _ = summary(root)
            self.assertTrue(row['description'].startswith('Intent: saved'))
            self.assertEqual(row['description_source'], 'saved_config')
            self.assertEqual((root / 'config.toml').read_text(), config)


if __name__ == '__main__':
    unittest.main()

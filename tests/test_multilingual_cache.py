"""Offline checks for token-budget mixing, held-out streams and target token IDs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from llm_training.pretraining.multilingual_cache import source_texts, token_budgets
from llm_training.pretraining.token_cache import prepare_cache, open_cache, cache_identity
from llm_training.tokenization.bpe import train_byte_level_bpe
from llm_training.tokenization.pretrained import model_vocabulary_size


class MultilingualCacheTests(unittest.TestCase):
    def sources(self):
        return [dict(name="en", dataset_id="local", subset="en", weight=0.6,
                     train_split="train", val_split="train", holdout_documents=3),
                dict(name="ru", dataset_id="local", subset="ru", weight=0.4)]

    def data(self):
        return dict(train_split="train", val_split="test", train_documents=50,
                    val_documents=10, val_tokens=12, seed=42, shuffle_buffer_size=0,
                    tokenize_batch_size=2, sources=self.sources())

    def test_exact_rounding_and_invalid_weights(self):
        self.assertEqual(token_budgets(101, self.sources()), [61, 40])
        for weight in (0, -1, float("nan"), True):
            with self.assertRaises(ValueError):
                token_budgets(20, [{"weight": weight}])

    @patch("llm_training.tokenization.data.iter_dataset_texts")
    def test_english_train_holdout_disjoint(self, texts):
        texts.side_effect = lambda **kw: (f"document {i}" for i in range(kw["num_documents"]))
        source, data = self.sources()[0], self.data()
        train = list(source_texts(source, data, "train"))
        val = list(source_texts(source, data, "val"))
        self.assertEqual(val, ["document 0", "document 1", "document 2"])
        self.assertFalse(set(val) & set(train))
        self.assertEqual(len(train), data["train_documents"])
        with self.assertRaises(ValueError):
            list(source_texts({**source, "holdout_documents": 0}, data, "train"))

    @patch("llm_training.pretraining.multilingual_cache.resolve_sources", side_effect=lambda s: s)
    @patch("llm_training.tokenization.data.iter_dataset_texts")
    def test_mixed_cache_exact_quotas_eos_reuse_identity_and_cleanup(self, texts, resolved):
        closed = []
        live = []
        def stream(**kw):
            live.append(kw["subset"])
            self.assertEqual(len(live), 1)  # Only one remote reader may stay open.
            try:
                for i in range(kw["num_documents"]):
                    yield f"{kw['subset']} document {i}"
            finally:
                closed.append((kw["subset"], kw["split"]))
                live.pop()
        texts.side_effect = stream
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            tokenizer = train_byte_level_bpe(["en document ru document"], vocab_size=300, show_progress=False)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            data = self.data()
            cache = root / "cache"
            prepare_cache(cache, data, path, "<|endoftext|>", 101)
            train, val, manifest = open_cache(cache, cache_identity(data, path, "<|endoftext|>"))
            self.assertEqual((train.size, val.size), (101, 12))
            self.assertEqual([s["tokens"] for s in manifest["train"]["sources"]], [61, 40])
            self.assertEqual([s["tokens"] for s in manifest["val"]["sources"]], [7, 5])
            self.assertIn(tokenizer.token_to_id("<|endoftext|>"), train)
            self.assertEqual(len(closed), 4)
            self.assertFalse((cache / "languages").exists())  # Remove staging only after success.
            texts.reset_mock()
            resolved.reset_mock()
            prepare_cache(cache, data, path, "<|endoftext|>", 101)
            texts.assert_not_called()
            resolved.assert_not_called()
            with self.assertRaises(ValueError):
                prepare_cache(cache, data, path, "<|endoftext|>", 102)
            with self.assertRaises(ValueError):
                open_cache(cache, cache_identity({**data, "seed": 1}, path, "<|endoftext|>"))

    @patch("llm_training.pretraining.multilingual_cache.resolve_sources", side_effect=lambda s: s)
    @patch("llm_training.tokenization.data.iter_dataset_texts")
    def test_exhaustion_does_not_publish_and_rejects_changed_settings(self, texts, _):
        texts.side_effect = lambda **kw: iter(["short"])
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            tokenizer = train_byte_level_bpe(["short"], vocab_size=300, show_progress=False)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            data = self.data()
            data["sources"] = [self.sources()[1]]
            with self.assertRaisesRegex(ValueError, "exhausted"):
                prepare_cache(root / "cache", data, path, "<|endoftext|>", 100)
            self.assertFalse((root / "cache/manifest.json").exists())
            # A recognized build restarts only unfinished language preparation.
            with self.assertRaisesRegex(ValueError, "exhausted"):
                prepare_cache(root / "cache", data, path, "<|endoftext|>", 100)
            with self.assertRaisesRegex(ValueError, "settings differ"):
                prepare_cache(root / "cache", data, path, "<|endoftext|>", 101)

    @patch("llm_training.pretraining.multilingual_cache.resolve_sources", side_effect=lambda s: s)
    @patch("llm_training.tokenization.data.iter_dataset_texts")
    def test_completed_language_survives_interruption_and_resumes(self, texts, resolved):
        fail = [True]
        opened = []
        def stream(**kw):
            opened.append((kw["subset"], kw["split"], kw["num_documents"]))
            if kw["subset"] == "ru" and fail[0]:
                raise RuntimeError("simulated interruption")
            for i in range(kw["num_documents"]):
                yield f"{kw['subset']} document {i}"
        texts.side_effect = stream
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            tokenizer = train_byte_level_bpe(["en document ru document"], vocab_size=300, show_progress=False)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            data = self.data()
            cache = root / "cache"
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                prepare_cache(cache, data, path, "<|endoftext|>", 101)
            self.assertTrue((cache / "languages/train/en.json").exists())
            self.assertFalse((cache / "manifest.json").exists())
            before = (cache / "languages/train/en.tokens.bin").read_bytes()
            self.assertEqual(len(before), 61 * 4)
            fail[0] = False
            opened.clear()
            prepare_cache(cache, data, path, "<|endoftext|>", 101)
            self.assertNotIn(("en", "train", data["train_documents"] + 3), opened)
            self.assertEqual(resolved.call_count, 1)
            train, _, _ = open_cache(cache, cache_identity(data, path, "<|endoftext|>"))
            # Completed shards remain usable while interrupted shards restart.
            self.assertEqual(train.size, 101)
            self.assertFalse((cache / "languages").exists())

    def test_target_tokenizer_download_preserves_bytes_and_checks_provenance(self):
        from llm_training.tokenization.pretrained import ensure_tokenizer
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            downloaded = root / "sha123/tokenizer.json"
            downloaded.parent.mkdir()
            downloaded.write_text('{"model": "fixture", "keep": "exact bytes"}\n')
            settings = dict(path=str(root / "target/tokenizer.json"), repo_id="local/target")
            with patch("huggingface_hub.hf_hub_download", return_value=str(downloaded)) as download:
                path = ensure_tokenizer(settings)
                self.assertEqual(path.read_bytes(), downloaded.read_bytes())
                ensure_tokenizer(settings)
                self.assertEqual(download.call_count, 1)
                with self.assertRaises(ValueError):
                    ensure_tokenizer({**settings, "repo_id": "different/repo"})
                path.write_text("changed")
                with self.assertRaisesRegex(ValueError, "changed"):
                    ensure_tokenizer(settings)

    def test_padded_output_vocabulary(self):
        tokenizer = train_byte_level_bpe(["hello"], vocab_size=300, show_progress=False)
        size = tokenizer.get_vocab_size()
        self.assertEqual(model_vocabulary_size(tokenizer, {}), size)
        self.assertEqual(model_vocabulary_size(tokenizer, {"model_vocab_size": size + 8}), size + 8)
        with self.assertRaises(ValueError):
            model_vocabulary_size(tokenizer, {"model_vocab_size": size - 1})


if __name__ == "__main__":
    unittest.main()

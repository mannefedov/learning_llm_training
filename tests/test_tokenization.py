"""Small offline checks for tokenizer training and saving."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from datasets import IterableDataset
from tokenizers import Tokenizer

from llm_training.tokenization.bpe import train_byte_level_bpe
from llm_training.tokenization.data import iter_dataset_texts
from llm_training.tokenization.__main__ import train_from_config


def tiny_corpus():
    yield {"text": "Hello, world!"}
    yield {"text": " "}
    yield {"text": "Привет, мир!"}
    yield {"text": "This record is outside the three-document sample."}


class TokenizationTests(unittest.TestCase):
    def test_round_trip_unseen_characters_and_serialization(self):
        tokenizer = train_byte_level_bpe(
            iter(["hello world"] * 3), vocab_size=300, show_progress=False
        )
        restored = Tokenizer.from_str(tokenizer.to_str())
        for text in ("hello world", "Привет 🙂 中文", "  spaces\n\ttabs"):
            with self.subTest(text=text):
                self.assertEqual(restored.decode(restored.encode(text).ids), text)
        self.assertIsNotNone(restored.token_to_id("<|endoftext|>"))

    def test_empty_input_and_invalid_vocabulary(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            train_byte_level_bpe([], show_progress=False)
        with self.assertRaisesRegex(ValueError, "alphabet"):
            train_byte_level_bpe(["hello"], vocab_size=256)

    @patch("llm_training.tokenization.data.load_dataset")
    def test_stream_closes_on_completion_early_stop_and_invalid_text(self, load):
        for mode in ("complete", "early", "invalid"):
            with self.subTest(mode=mode):
                closed = []

                def records():
                    try:
                        yield {"text": 123 if mode == "invalid" else "hello"}
                        yield {"text": "world"}
                    finally:
                        closed.append(True)

                dataset = Mock()
                dataset.take.return_value = records()
                load.return_value = dataset
                texts = iter_dataset_texts(dataset_id="local", subset="example",
                                          num_documents=2, shuffle_buffer_size=0)
                if mode == "early":
                    self.assertEqual(next(texts), "hello")
                    texts.close()
                elif mode == "invalid":
                    with self.assertRaises(TypeError):
                        list(texts)
                else:
                    self.assertEqual(list(texts), ["hello", "world"])
                self.assertEqual(closed, [True])

    @patch("llm_training.tokenization.data.load_dataset")
    def test_low_memory_parquet_reader_options(self, load):
        load.return_value = IterableDataset.from_generator(tiny_corpus)
        list(iter_dataset_texts(dataset_id="local", subset="example", num_documents=3,
                                shuffle_buffer_size=0, parquet_batch_size=16,
                                parquet_low_memory=True))
        options = load.call_args.kwargs
        self.assertEqual(options["columns"], ["text"])
        self.assertEqual(options["batch_size"], 16)
        scan = options["fragment_scan_options"]
        self.assertFalse(scan.pre_buffer)
        self.assertTrue(scan.use_buffered_stream)
        self.assertEqual(scan.buffer_size, 65536)

    def test_low_memory_reader_on_real_local_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from datasets import load_dataset as real_load
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.parquet"
            pq.write_table(pa.table({"text": [f"doc {i}" for i in range(20)],
                                     "unused": ["x" * 10000] * 20}), path, row_group_size=10)
            def load_local(*args, **kwargs):
                kwargs.pop("name", None)
                kwargs.pop("revision", None)
                return real_load("parquet", data_files=str(path), **kwargs)
            with patch("llm_training.tokenization.data.load_dataset", side_effect=load_local):
                texts = list(iter_dataset_texts(dataset_id="local", subset="example", num_documents=3,
                                                shuffle_buffer_size=0, parquet_batch_size=2,
                                                parquet_low_memory=True))
            self.assertEqual(texts, ["doc 0", "doc 1", "doc 2"])

    @patch("llm_training.tokenization.data.load_dataset")
    def test_document_limit_and_blank_filtering(self, load):
        load.return_value = IterableDataset.from_generator(tiny_corpus)
        texts = list(iter_dataset_texts(
            dataset_id="local", subset="example", num_documents=3,
            shuffle_buffer_size=0, revision="fixed-revision",
        ))
        self.assertEqual(texts, ["Hello, world!", "Привет, мир!"])
        load.assert_called_once_with(
            "local", name="example", split="train", streaming=True,
            revision="fixed-revision",
        )

    @patch("llm_training.tokenization.data.load_dataset")
    def test_config_run_saves_reloadable_artifacts_in_fresh_directories(self, load):
        load.return_value = IterableDataset.from_generator(tiny_corpus)
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            config = Path(temporary) / "train.toml"
            config_text = (
                '[data]\ndataset_id = "local"\nsubset = "example"\n'
                'num_documents = 3\nshuffle_buffer_size = 0\n'
                '[tokenizer]\nvocab_size = 300\nshow_progress = false\n'
                f'[output]\ndirectory = "{output.as_posix()}"\n'
            )
            config.write_text(config_text, encoding="utf-8")
            artifact = train_from_config(config)
            restored = Tokenizer.from_file(str(artifact))
            text = "Unseen 🙂\n"
            self.assertEqual(restored.decode(restored.encode(text).ids), text)
            self.assertEqual((output / "config.toml").read_text(), config_text)
            original = artifact.read_bytes()
            second_artifact = train_from_config(config)
            self.assertEqual(second_artifact.parent.name, "run-02")
            self.assertEqual(artifact.read_bytes(), original)
            self.assertTrue(second_artifact.is_file())


if __name__ == "__main__":
    unittest.main()

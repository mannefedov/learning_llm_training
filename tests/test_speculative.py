"""Tiny offline models exercise acceptance, cache rewinds, and exact greedy output."""
import unittest
from unittest.mock import patch

try:
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from llm_training.inference.speculative import decode
    from llm_training.inference.dialog import validate_tokenizers
except ImportError:
    mx = None


class TableModel:
    """Prefix-dependent logits with a real, trimmable KVCache (no downloads)."""
    layers = [None]

    def __init__(self, error_mod=None):
        self.error_mod = error_mod

    def __call__(self, tokens, cache):
        offset = cache[0].offset
        values = tokens.astype(mx.float32)[:, None, :, None]
        keys, _ = cache[0].update_and_fetch(values, values)
        # Depends on the WHOLE prefix: stale rejected entries change predictions.
        prefix_sum = mx.cumsum(keys[0, 0, :, 0]).astype(mx.int32)[offset:]
        prediction = (prefix_sum + mx.arange(offset, offset + tokens.shape[1])) % 11
        if self.error_mod is not None:
            prediction = (prediction + ((mx.arange(offset, offset + tokens.shape[1])
                                        % self.error_mod) == 0)) % 11
        return (mx.arange(11)[None, None, :] == prediction[None, :, None]).astype(mx.float32) * 10


@unittest.skipIf(mx is None, "Requires inference-mlx and Metal access")
class SpeculativeTests(unittest.TestCase):
    def test_exact_outputs_and_partial_blocks(self):
        for prompt in ([2], [1, 3, 5, 2, 7]):
            expected = decode(TableModel(), prompt, max_new_tokens=29, prefill_chunk_size=2)
            for error in (None, 1, 2, 5):
                for k in (1, 2, 4, 8, 40):
                    actual = decode(TableModel(), prompt, draft_model=TableModel(error),
                                    draft_tokens=k, max_new_tokens=29, prefill_chunk_size=2)
                    self.assertEqual(expected.token_ids, actual.token_ids, (prompt, error, k))
                    self.assertEqual(sum(r.emitted for r in actual.rounds), 29)
                    self.assertTrue(all(r.accepted <= r.compared <= r.proposed for r in actual.rounds))
                    self.assertEqual(actual.target_calls, len(actual.rounds))
                    self.assertEqual(actual.draft_calls, sum(r.proposed for r in actual.rounds))
                    self.assertGreater(actual.first_token_seconds, 0)

    def test_proposal_denominator_includes_discarded_tail(self):
        result = decode(TableModel(), [2], draft_model=TableModel(1),
                        draft_tokens=4, max_new_tokens=5)
        self.assertEqual(result.acceptance, 0)
        self.assertEqual(sum(r.proposed for r in result.rounds), 4 + 4 + 3 + 2 + 1)
        self.assertIsNone(decode(TableModel(), [2], max_new_tokens=1).acceptance)
        identical = decode(TableModel(), [2], draft_model=TableModel(),
                           draft_tokens=4, max_new_tokens=11)
        self.assertEqual(identical.acceptance, 1)
        self.assertEqual(identical.target_calls, 3)

    def test_eos_at_accepted_and_correction_positions(self):
        expected = decode(TableModel(), [2], max_new_tokens=15)
        for stop in set(expected.token_ids):
            baseline = decode(TableModel(), [2], max_new_tokens=15, eos_token_ids={stop})
            for error in (None, 1, 2):
                result = decode(TableModel(), [2], draft_model=TableModel(error),
                                max_new_tokens=15, draft_tokens=4, eos_token_ids={stop})
                self.assertEqual(baseline.token_ids, result.token_ids)
                self.assertTrue(result.stopped_on_eos)

    def test_small_random_qwen_against_uncached_oracle(self):
        mx.random.seed(7)
        args = ModelArgs(model_type="qwen3", hidden_size=32, num_hidden_layers=2,
                         intermediate_size=64, num_attention_heads=2, rms_norm_eps=1e-6,
                         vocab_size=32, num_key_value_heads=1, max_position_embeddings=128,
                         head_dim=16, tie_word_embeddings=False, rope_theta=10000)
        target, draft = Model(args), Model(args)
        target.eval()
        draft.eval()
        prompt = [2, 3, 7, 9]
        history = prompt.copy()
        for _ in range(17):
            history.append(target(mx.array([history]))[0, -1].argmax().item())
        expected = history[len(prompt):]
        for k in (1, 4, 8):
            actual = decode(target, prompt, draft_model=draft, draft_tokens=k, max_new_tokens=17)
            self.assertEqual(actual.token_ids, expected)
        self.assertEqual(decode(target, prompt, max_new_tokens=17).token_ids, expected)

    def test_input_and_hybrid_cache_validation(self):
        for kwargs in ({"prompt": []}, {"prompt": [2], "draft_tokens": 0},
                       {"prompt": [2], "max_new_tokens": 0},
                       {"prompt": [2], "prefill_chunk_size": -1}):
            with self.assertRaises(ValueError):
                decode(TableModel(), **kwargs)
        with patch("llm_training.inference.speculative.can_trim_prompt_cache", return_value=False):
            with self.assertRaisesRegex(ValueError, "trimmable"):
                decode(TableModel(), [2], draft_model=TableModel())


@unittest.skipIf(mx is None, "Requires inference-mlx and Metal access")
class DialogTests(unittest.TestCase):
    def tokenizer(self):
        import json
        from types import SimpleNamespace
        tokenizer = SimpleNamespace(
            get_vocab=lambda: {str(i): i for i in range(11)},
            bos_token_id=None, eos_token_id=10, eos_token_ids={10},
            backend_tokenizer=SimpleNamespace(to_str=lambda: json.dumps({"model": {"type": "test"}})),
            apply_chat_template=lambda messages, **kwargs: [2, 3] * len(messages),
            decode=lambda tokens, **kwargs: " ".join(map(str, tokens)),
        )
        return tokenizer

    def pair(self):
        from llm_training.inference.dialog import ModelPair
        return ModelPair(TableModel(), TableModel(2), self.tokenizer(), {"target": "offline"}, 128)

    def test_tokenizer_compatibility(self):
        target, draft = self.tokenizer(), self.tokenizer()
        validate_tokenizers(target, draft)
        draft.get_vocab = lambda: {"different": 0}
        with self.assertRaisesRegex(ValueError, "vocabularies"):
            validate_tokenizers(target, draft)
        draft = self.tokenizer()
        draft.eos_token_id = 9
        with self.assertRaisesRegex(ValueError, "eos_token_id"):
            validate_tokenizers(target, draft)
        draft = self.tokenizer()
        draft.backend_tokenizer.to_str = lambda: '{"model": {"type": "other"}}'
        with self.assertRaisesRegex(ValueError, "model"):
            validate_tokenizers(target, draft)

    def test_dialog_save_export_and_context_guard(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from llm_training.inference.dialog import Dialog
        chat = Dialog(self.pair(), max_new_tokens=8)
        chat.ask("first")
        chat.ask("second")
        self.assertGreater(chat.records[1]["prompt_tokens"], chat.records[0]["prompt_tokens"])
        self.assertEqual(len(chat.messages), 5)
        with TemporaryDirectory() as directory:
            saved = chat.save(Path(directory) / "dialog.json")
            self.assertEqual(json.loads(saved.read_text())["turns"], chat.records)
            exported = chat.export_teacher_tokens(Path(directory) / "tokens.jsonl")
            rows = [json.loads(line) for line in exported.read_text().splitlines()]
            self.assertEqual(rows[1]["completion_ids"], chat.records[1]["token_ids"])
        chat.max_new_tokens = 128
        with self.assertRaisesRegex(ValueError, "context limit"):
            chat.ask("too long")
        self.assertEqual(len(chat.messages), 5)  # Failed requests do not alter history.

    def test_matched_benchmark_and_plotting(self):
        from llm_training.inference.dialog import Dialog, compare_prompt
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from llm_training.inference.plotting import plot_comparison, plot_dialog
        chat = Dialog(self.pair(), max_new_tokens=8)
        chat.ask("first")
        chat.ask("second")
        rows = compare_prompt(chat, chat.records[0]["prompt_ids"], draft_lengths=(2, 4), repeats=2)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["matches_target"] for r in rows))
        with patch.object(plt, "show"):
            self.assertEqual(len(plot_dialog(chat.records).axes), 3)
            self.assertEqual(len(plot_comparison(rows).axes), 2)
        plt.close("all")


    def test_standalone_model_speed_comparison(self):
        from llm_training.inference.dialog import compare_model_speeds
        from llm_training.inference.plotting import plot_model_speeds
        import matplotlib.pyplot as plt
        rows = compare_model_speeds(self.pair(), [2, 3], new_tokens=8, repeats=3)
        self.assertEqual([r["model"] for r in rows],
                         ["target", "draft", "draft", "target", "target", "draft"])
        for row in rows:
            self.assertEqual(row["output_tokens"], 8)
            self.assertEqual(row["target_calls"], 8)
            self.assertEqual(row["draft_calls"], 0)
            self.assertAlmostEqual(row["milliseconds_per_token"], 1000 / row["tokens_per_second"])
            self.assertIsNone(row["acceptance"])
        with patch.object(plt, "show"):
            self.assertEqual(len(plot_model_speeds(rows).axes), 2)
        plt.close("all")
        for kwargs in ({"repeats": 0}, {"new_tokens": 0}, {"new_tokens": 129}):
            with self.assertRaises(ValueError):
                compare_model_speeds(self.pair(), [2, 3], **kwargs)


if __name__ == "__main__":
    unittest.main()

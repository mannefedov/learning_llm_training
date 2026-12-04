"""Cached local GPT logits and speculative rewinds against the training forward."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from dataclasses import asdict

if importlib.util.find_spec('mlx_lm') is None:
    raise unittest.SkipTest('Install inference-mlx')

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import trim_prompt_cache
from tokenizers import Tokenizer, models
from llm_training.models.config import GPTConfig
from llm_training.models.gpt_mlx import GPT
from llm_training.inference.local_draft import CachedGPT, load_local_draft
from llm_training.inference.speculative import decode


class LocalDraftTests(unittest.TestCase):
    def model(self, position='rope', parametrization='standard'):
        return GPT(GPTConfig(vocab_size=32, d_model=32, n_layers=2, n_heads=2,
                             context_length=64, position_encoding=position,
                             parametrization=parametrization,
                             mup_base_width=16 if parametrization == 'mup' else None))

    def test_prefill_chunk_decode_and_rollback_match_full_forward(self):
        for position in ('rope', 'learned'):
            mx.random.seed(42)
            model = self.model(position)
            adapter = CachedGPT(model)
            tokens = mx.array([[2, 4, 8, 3, 5, 9, 6, 11, 12]])
            expected = model(tokens)[0]
            cache = adapter.make_cache()
            parts = [adapter(tokens[:, :3], cache), adapter(tokens[:, 3:7], cache),
                     adapter(tokens[:, 7:8], cache), adapter(tokens[:, 8:], cache)]
            np.testing.assert_allclose(np.array(mx.concatenate(parts, axis=1)), np.array(expected), atol=2e-6)
            trim_prompt_cache(cache, 3)
            np.testing.assert_allclose(np.array(adapter(tokens[:, 6:], cache)), np.array(expected[:, 6:]), atol=2e-6)
            self.assertEqual([c.offset for c in cache], [9, 9])

    def test_speculation_matches_uncached_target_oracle(self):
        mx.random.seed(16)
        target_model, draft_model = self.model(), self.model()
        prompt = [2, 4, 8]
        history = prompt.copy()
        for _ in range(19):
            history.append(target_model(mx.array([history]))[0][0, -1].argmax().item())
        expected = history[len(prompt):]
        target = CachedGPT(target_model)
        for draft in (CachedGPT(draft_model), CachedGPT(target_model)):
            for k in (1, 2, 4, 8):
                result = decode(target, prompt, draft_model=draft, draft_tokens=k, max_new_tokens=19)
                self.assertEqual(result.token_ids, expected)

    def test_mup_readout_and_unsupported_architectures(self):
        model = self.model(parametrization='mup')
        model.lm_head.weight = mx.random.normal(model.lm_head.weight.shape) * 0.02
        tokens = mx.array([[2, 4, 8]])
        np.testing.assert_allclose(np.array(CachedGPT(model)(tokens)), np.array(model(tokens)[0]), atol=1e-6)
        with self.assertRaisesRegex(ValueError, 'dense'):
            CachedGPT(GPT(GPTConfig(vocab_size=16, n_layers=1, n_heads=1, d_model=8, loop_repeats=2)))
        with self.assertRaisesRegex(ValueError, 'context_length'):
            CachedGPT(self.model())(mx.zeros((1, 65), dtype=mx.int32))

    def test_local_tokenizer_ignores_only_bytelevel_offset_metadata(self):
        from types import SimpleNamespace
        from llm_training.inference.dialog import validate_local_tokenizer
        vocab = {"a": 0}
        local = {"pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                    {"type": "ByteLevel", "trim_offsets": False, "add_prefix_space": False, "use_regex": False}]},
                 "decoder": {"type": "ByteLevel", "trim_offsets": False, "use_regex": False}}
        target = json.loads(json.dumps(local))
        target["pre_tokenizer"]["pretokenizers"][0]["trim_offsets"] = True
        target["decoder"]["use_regex"] = True
        raw = SimpleNamespace(get_vocab=lambda: vocab, to_str=lambda: json.dumps(local))
        wrapped = SimpleNamespace(get_vocab=lambda: vocab, backend_tokenizer=SimpleNamespace(
            to_str=lambda: json.dumps(target)))
        validate_local_tokenizer(wrapped, raw)
        target["pre_tokenizer"]["pretokenizers"][0]["add_prefix_space"] = True
        with self.assertRaisesRegex(ValueError, "pre_tokenizer"):
            validate_local_tokenizer(wrapped, raw)

    def test_local_checkpoint_load_preserves_weights_and_provenance(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = self.model()
            tokenizer = Tokenizer(models.WordLevel({'<eos>': 0, 'hello': 1}, unk_token='<eos>'))
            tokenizer.save(str(root / 'tokenizer.json'))
            model.save_weights(str(root / 'model.safetensors'))
            (root / 'checkpoint.json').write_text(json.dumps({
                'backend':'mlx', 'step':10, 'tokens_processed_total':40960,
                'model':'model.safetensors', 'model_config':asdict(model.config),
                'config':{'tokenizer':{'model_vocab_size':32}},
            }))
            adapter, loaded_tokenizer, metadata = load_local_draft(root)
            self.assertEqual(metadata['step'],10)
            self.assertEqual(metadata['tokens_processed_total'],40960)
            self.assertEqual(loaded_tokenizer.get_vocab_size(),2)
            tokens = mx.array([[0,1]])
            np.testing.assert_allclose(np.array(adapter(tokens)),np.array(model(tokens)[0]),atol=2e-6)


if __name__ == '__main__':
    unittest.main()

"""Shared-stack execution, summed gradients, and compiled model composition."""

from dataclasses import replace
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if importlib.util.find_spec("mlx") is None:
    raise unittest.SkipTest("MLX is not installed")

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from llm_training.models.config import GPTConfig
from llm_training.models.gpt_mlx import GPT
from llm_training.pretraining_mlx.train import TrainConfig, make_loss_and_grad, make_optimizer


class LoopedTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(31)

    def config(self, **kwargs):
        return GPTConfig(**(dict(vocab_size=24, context_length=8, d_model=16,
                                 n_layers=2, n_heads=2, position_encoding="rope",
                                 loop_repeats=3) | kwargs))

    def test_parameter_count_execution_order_and_invalid_counts(self):
        config = self.config()
        self.assertEqual(config.block_indices(), (0, 1, 0, 1, 0, 1))
        self.assertEqual(config.effective_depth, 6)
        count = lambda model: sum(p.size for _, p in tree_flatten(model.parameters()))
        looped = GPT(config)
        self.assertEqual(count(looped), count(GPT(replace(config, loop_repeats=1))))
        self.assertEqual(len(looped.blocks), 2)
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.config(loop_repeats=value)
            with self.assertRaises(ValueError):
                config.block_indices(value)
            with self.assertRaises(ValueError):
                looped.generate(mx.array([[1]]), 0, loop_repeats=value)
        with self.assertRaises(ValueError):
            self.config(parametrization="mup", mup_base_width=8)

    def test_outputs_and_gradients_equal_an_untied_unroll(self):
        model = GPT(self.config())
        unrolled = GPT(replace(model.config, n_layers=6, loop_repeats=1))
        shared = dict(tree_flatten(model.parameters()))
        copies = []
        for name, _ in tree_flatten(unrolled.parameters()):
            source = name
            if name.startswith("blocks."):
                _, index, remainder = name.split(".", 2)
                source = f"blocks.{int(index) % 2}.{remainder}"
            copies.append((name, mx.array(np.array(shared[source]))))
        unrolled.load_weights(copies)
        ids = mx.array([[1, 2, 3, 4, 5]])
        expected, independent_grads = nn.value_and_grad(unrolled, lambda x: unrolled(x, x)[1])(ids)
        actual, shared_grads = nn.value_and_grad(model, lambda x: model(x, x)[1])(ids)
        np.testing.assert_allclose(np.array(model(ids)[0]), np.array(unrolled(ids)[0]), atol=1e-6)
        self.assertAlmostEqual(actual.item(), expected.item(), places=6)
        independent_grads = dict(tree_flatten(independent_grads))
        for name, gradient in tree_flatten(shared_grads):
            if name.startswith("blocks."):
                _, index, remainder = name.split(".", 2)
                expected_gradient = sum(independent_grads[f"blocks.{i}.{remainder}"]
                                        for i in range(int(index), 6, 2))
            else:
                expected_gradient = independent_grads[name]
            np.testing.assert_allclose(np.array(gradient), np.array(expected_gradient),
                                       rtol=2e-4, atol=2e-6, err_msg=name)

    def test_compiled_mla_moe_and_per_visit_observers(self):
        config = self.config(attention_architecture="mla", mla_q_rank=8, mla_kv_rank=4,
                             mla_qk_head_dim=4, mla_rope_head_dim=4, mla_v_head_dim=4,
                             attention_types=["sliding_window", "full"], sliding_window=3,
                             num_experts=4, expert_hidden_dim=16)
        model = GPT(config)
        ids = mx.array([[1, 2, 3, 4, 5]])
        routing, activations = {}, {}
        _, ce = model(ids, ids, routing_observer=lambda n, v: routing.update({n: v}),
                       activation_observer=lambda n, v: activations.update({n: v}))
        objective = model(ids, ids, include_aux_loss=True)[1]
        self.assertEqual(len(routing), 6)
        self.assertIn("loops.2.blocks.1", routing)
        self.assertIn("loops.0.blocks.0.attention_output", activations)
        balance = mx.mean(mx.stack([v["balance_loss"] for v in routing.values()]))
        self.assertAlmostEqual((objective-ce).item(), .01 * balance.item(), places=5)
        function = make_loss_and_grad(model, True)
        optimizer = make_optimizer(TrainConfig(learning_rate=.003, weight_decay=0), config)
        before = ce.item()
        for _ in range(8):
            loss, gradients = function(ids, ids)
            optimizer.update(model, gradients)
            mx.eval(loss, model.parameters(), optimizer.state)
        self.assertLess(model(ids, ids)[1].item(), before)
        self.assertEqual(model.generate(ids, 2, temperature=0, loop_repeats=2).shape, (1, 7))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "looped.safetensors"
            model.save_weights(str(path))
            restored = GPT(config)
            restored.load_weights(str(path))
            np.testing.assert_array_equal(np.array(restored(ids)[0]), np.array(model(ids)[0]))

    def test_one_pass_and_override_preserve_default_behavior_and_causality(self):
        model = GPT(self.config())
        once = GPT(replace(model.config, loop_repeats=1))
        once.update(model.parameters())
        ids = mx.array([[1, 2, 3, 4]])
        np.testing.assert_array_equal(np.array(model(ids, loop_repeats=1)[0]), np.array(once(ids)[0]))
        changed = mx.array([[1, 2, 8, 9]])
        np.testing.assert_array_equal(np.array(model(ids)[0][:, :2]), np.array(model(changed)[0][:, :2]))
        self.assertEqual(model.config.loop_repeats, 3)

    @unittest.skipUnless(mx.metal.is_available() and
        "window_size" in (mx.fast.scaled_dot_product_attention.__doc__ or ""),
        "Requires patched windowed MLX build")
    def test_compiled_looped_flash_mla_moe(self):
        model = GPT(self.config(context_length=17, loop_repeats=2,
            attention_architecture="mla", attention_backend="mlx_fused_window",
            mla_q_rank=8, mla_kv_rank=4, mla_qk_head_dim=32, mla_rope_head_dim=32,
            mla_v_head_dim=64, attention_types=["sliding_window", "full"], sliding_window=5,
            num_experts=4, expert_hidden_dim=16))
        ids = mx.arange(17)[None] % model.config.vocab_size
        optimizer = make_optimizer(TrainConfig(), model.config)
        function = make_loss_and_grad(model, True)
        for _ in range(2):
            loss, gradients = function(ids, ids)
            optimizer.update(model, gradients)
            mx.eval(loss, model.parameters(), optimizer.state)
            self.assertTrue(mx.isfinite(loss).item())
            self.assertTrue(all(mx.isfinite(g).all().item() for _, g in tree_flatten(gradients)))


if __name__ == "__main__":
    unittest.main()

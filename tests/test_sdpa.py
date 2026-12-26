import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

import attention_benchmark
from blocks import MultiHeadAttention
from gpt import GPT
from train_gpt import evaluate_with_stats
from transformer import Transformer


def manual_mha_forward(self, query, key, value, mask=None, is_causal=False):
    """Independent manual MultiHeadAttention reference (never calls F.scaled_dot_product_attention)."""
    batch_size = query.size(0)
    q = self.q_linear(query).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
    k = self.k_linear(key).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
    v = self.v_linear(value).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
    if self.rotary:
        q = self.rope(q)
        k = self.rope(k)
    attn_output = attention_benchmark.manual_reference_attention(
        q,
        k,
        v,
        blocked_mask=mask,
        is_causal=is_causal,
        dropout_p=self.do_0.p if self.training else 0.0,
        training=self.training,
    )
    attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)
    return self.do_1(self.out_linear(attn_output))


class SDPACorrectnessTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _assert_mha_matches_manual(self, attention, query, key, value, mask=None, is_causal=False):
        q_sdpa = query.detach().clone().requires_grad_(True)
        k_sdpa = key.detach().clone().requires_grad_(True)
        v_sdpa = value.detach().clone().requires_grad_(True)
        attention.zero_grad(set_to_none=True)
        out_sdpa = attention(q_sdpa, k_sdpa, v_sdpa, mask=mask, is_causal=is_causal)
        grad_out = torch.randn_like(out_sdpa)
        out_sdpa.backward(grad_out)
        sdpa_param_grads = {name: p.grad.clone() for name, p in attention.named_parameters()}
        sdpa_input_grads = (q_sdpa.grad.clone(), k_sdpa.grad.clone(), v_sdpa.grad.clone())

        q_ref = query.detach().clone().requires_grad_(True)
        k_ref = key.detach().clone().requires_grad_(True)
        v_ref = value.detach().clone().requires_grad_(True)
        attention.zero_grad(set_to_none=True)
        out_ref = manual_mha_forward(attention, q_ref, k_ref, v_ref, mask=mask, is_causal=is_causal)
        out_ref.backward(grad_out)
        ref_param_grads = {name: p.grad.clone() for name, p in attention.named_parameters()}
        ref_input_grads = (q_ref.grad.clone(), k_ref.grad.clone(), v_ref.grad.clone())

        torch.testing.assert_close(out_sdpa, out_ref, rtol=1e-5, atol=1e-6)
        for sdpa_g, ref_g in zip(sdpa_input_grads, ref_input_grads):
            torch.testing.assert_close(sdpa_g, ref_g, rtol=1e-5, atol=1e-6)
        for name in sdpa_param_grads:
            torch.testing.assert_close(sdpa_param_grads[name], ref_param_grads[name], rtol=1e-5, atol=1e-6)

    def test_mha_outputs_and_gradients_match_manual_reference(self):
        for rotary in (False, True):
            attention = MultiHeadAttention(embed_dim=16, n_heads=4, rotary=rotary, dropout_rate=0.0).eval()
            x = torch.randn(2, 6, 16)
            causal_mask = torch.triu(torch.ones((6, 6), dtype=torch.bool), diagonal=1)

            with self.subTest(mode="unmasked", rotary=rotary):
                self._assert_mha_matches_manual(attention, x, x, x, mask=None, is_causal=False)
            with self.subTest(mode="implicit_causal", rotary=rotary):
                self._assert_mha_matches_manual(attention, x, x, x, mask=None, is_causal=True)
            with self.subTest(mode="explicit_causal", rotary=rotary):
                self._assert_mha_matches_manual(attention, x, x, x, mask=causal_mask, is_causal=False)

    def test_cross_attention_outputs_and_gradients_match_manual_reference(self):
        attention = MultiHeadAttention(embed_dim=16, n_heads=4, rotary=False, dropout_rate=0.0).eval()
        for q_len, k_len in ((3, 5), (5, 3)):
            with self.subTest(q_len=q_len, k_len=k_len):
                q = torch.randn(2, q_len, 16)
                kv = torch.randn(2, k_len, 16)
                self._assert_mha_matches_manual(attention, q, kv, kv)

    def test_gpt_implicit_and_explicit_causal_match_manual_reference_outputs_and_grads(self):
        for pos_mode in ("rotary", "sinusoidal"):
            with self.subTest(pos_mode=pos_mode):
                model = GPT(
                    tgt_vocab_size=24,
                    embed_dim=16,
                    num_layers=2,
                    n_heads=4,
                    pos_encoding_type=pos_mode,
                    dropout_rate=0.0,
                ).eval()
                tokens = torch.randint(0, 24, (2, 7))
                targets = torch.randint(0, 24, (2, 7))

                model.zero_grad(set_to_none=True)
                implicit_logits = model(tokens)
                F.cross_entropy(implicit_logits.view(-1, 24), targets.view(-1)).backward()
                implicit_grads = {n: p.grad.clone() for n, p in model.named_parameters()}

                model.zero_grad(set_to_none=True)
                explicit_logits = model(tokens, model.make_tgt_mask(tokens))
                F.cross_entropy(explicit_logits.view(-1, 24), targets.view(-1)).backward()
                explicit_grads = {n: p.grad.clone() for n, p in model.named_parameters()}

                model.zero_grad(set_to_none=True)
                with patch.object(MultiHeadAttention, "forward", manual_mha_forward):
                    ref_logits = model(tokens)
                    F.cross_entropy(ref_logits.view(-1, 24), targets.view(-1)).backward()
                ref_grads = {n: p.grad.clone() for n, p in model.named_parameters()}

                torch.testing.assert_close(implicit_logits, ref_logits, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(explicit_logits, ref_logits, rtol=1e-5, atol=1e-6)
                for name in ref_grads:
                    torch.testing.assert_close(implicit_grads[name], ref_grads[name], rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(explicit_grads[name], ref_grads[name], rtol=1e-5, atol=1e-5)

    def test_transformer_implicit_causal_matches_manual_reference_outputs_and_grads(self):
        model = Transformer(
            embed_dim=16,
            src_vocab_size=24,
            tgt_vocab_size=24,
            seq_len=10,
            num_layers=2,
            n_heads=4,
            dropout_rate=0.0,
        ).eval()
        src = torch.randint(0, 24, (2, 5))
        tgt = torch.randint(0, 24, (2, 7))
        labels = torch.randint(0, 24, (2, 7))

        model.zero_grad(set_to_none=True)
        implicit_logits = model(src, tgt)
        F.cross_entropy(implicit_logits.view(-1, 24), labels.view(-1)).backward()
        implicit_grads = {n: p.grad.clone() for n, p in model.named_parameters()}

        model.zero_grad(set_to_none=True)
        explicit_logits = model(src, tgt, tgt_mask=model.make_tgt_mask(tgt))
        F.cross_entropy(explicit_logits.view(-1, 24), labels.view(-1)).backward()
        explicit_grads = {n: p.grad.clone() for n, p in model.named_parameters()}

        model.zero_grad(set_to_none=True)
        with patch.object(MultiHeadAttention, "forward", manual_mha_forward):
            ref_logits = model(src, tgt)
            F.cross_entropy(ref_logits.view(-1, 24), labels.view(-1)).backward()
        ref_grads = {n: p.grad.clone() for n, p in model.named_parameters()}

        torch.testing.assert_close(implicit_logits, ref_logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(explicit_logits, ref_logits, rtol=1e-5, atol=1e-6)
        for name in ref_grads:
            torch.testing.assert_close(implicit_grads[name], ref_grads[name], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(explicit_grads[name], ref_grads[name], rtol=1e-5, atol=1e-5)

    def test_key_padding_mask_blocks_padded_keys_in_outputs_and_gradients(self):
        attention = MultiHeadAttention(embed_dim=16, n_heads=4, rotary=False, dropout_rate=0.0).eval()
        x = torch.randn(2, 6, 16)
        # Batch 0 has valid keys [0..3] (4..5 padded); batch 1 has valid keys [0..4] (5 padded).
        key_pad = torch.tensor(
            [
                [False, False, False, False, True, True],
                [False, False, False, False, False, True],
            ]
        ).view(2, 1, 1, 6)

        self._assert_mha_matches_manual(attention, x, x, x, mask=key_pad, is_causal=False)

        mutated = x.clone()
        mutated[0, 4:] = 100.0
        mutated[1, 5:] = -100.0
        out_orig = attention(x, x, x, mask=key_pad)
        out_mut = attention(x, mutated, mutated, mask=key_pad)
        torch.testing.assert_close(out_orig, out_mut, rtol=1e-5, atol=1e-6)

        # Gradients wrt padded key/value positions must be exactly zero.
        q_in = x.detach().clone().requires_grad_(True)
        k_in = x.detach().clone().requires_grad_(True)
        v_in = x.detach().clone().requires_grad_(True)
        attention(q_in, k_in, v_in, mask=key_pad).sum().backward()
        self.assertEqual(k_in.grad[0, 4:].abs().max().item(), 0.0)
        self.assertEqual(v_in.grad[0, 4:].abs().max().item(), 0.0)
        self.assertEqual(k_in.grad[1, 5:].abs().max().item(), 0.0)
        self.assertEqual(v_in.grad[1, 5:].abs().max().item(), 0.0)

    def test_combined_causal_and_key_padding_mask_matches_manual_reference(self):
        attention = MultiHeadAttention(embed_dim=16, n_heads=4, rotary=True, dropout_rate=0.0).eval()
        x = torch.randn(2, 6, 16)
        key_pad = torch.tensor(
            [
                [False, False, False, True, True, True],
                [False, False, False, False, True, True],
            ]
        ).view(2, 1, 1, 6)
        causal = torch.triu(torch.ones((6, 6), dtype=torch.bool), diagonal=1)
        explicit_combined = key_pad | causal

        # Both passing (mask=key_pad, is_causal=True) and explicit combined mask must match manual reference.
        self._assert_mha_matches_manual(attention, x, x, x, mask=key_pad, is_causal=True)
        self._assert_mha_matches_manual(attention, x, x, x, mask=explicit_combined, is_causal=False)

        out_composed = attention(x, x, x, mask=key_pad, is_causal=True)
        out_explicit = attention(x, x, x, mask=explicit_combined, is_causal=False)
        torch.testing.assert_close(out_composed, out_explicit, rtol=1e-5, atol=1e-6)

        # Changing padded/future positions must not change valid earlier query outputs.
        mutated = x.clone()
        mutated[0, 2:] = 50.0
        out_mut = attention(mutated, mutated, mutated, mask=key_pad, is_causal=True)
        torch.testing.assert_close(out_composed[0, :2], out_mut[0, :2], rtol=1e-5, atol=1e-6)

    def test_cross_attention_source_padding_mask(self):
        attention = MultiHeadAttention(embed_dim=16, n_heads=4, rotary=False, dropout_rate=0.0).eval()
        target = torch.randn(2, 3, 16)
        source = torch.randn(2, 5, 16)
        src_pad = torch.tensor(
            [
                [False, False, False, True, True],
                [False, False, False, False, True],
            ]
        ).view(2, 1, 1, 5)

        self._assert_mha_matches_manual(attention, target, source, source, mask=src_pad)
        mutated_source = source.clone()
        mutated_source[0, 3:] = 99.0
        mutated_source[1, 4:] = -99.0
        torch.testing.assert_close(
            attention(target, source, source, mask=src_pad),
            attention(target, mutated_source, mutated_source, mask=src_pad),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_train_and_eval_dropout_semantics(self):
        attn_drop = MultiHeadAttention(embed_dim=16, n_heads=4, rotary=True, dropout_rate=0.5)
        attn_zero = MultiHeadAttention(embed_dim=16, n_heads=4, rotary=True, dropout_rate=0.0)
        attn_zero.load_state_dict(attn_drop.state_dict())
        x = torch.randn(2, 8, 16)

        recorded_dropout_p: list[float] = []
        original_sdpa = F.scaled_dot_product_attention

        def spy_sdpa(*args, **kwargs):
            recorded_dropout_p.append(kwargs.get("dropout_p", 0.0))
            return original_sdpa(*args, **kwargs)

        with patch("blocks.F.scaled_dot_product_attention", side_effect=spy_sdpa):
            attn_drop.eval()
            attn_zero.eval()
            eval_out_1 = attn_drop(x, x, x, is_causal=True)
            eval_out_2 = attn_drop(x, x, x, is_causal=True)
            zero_out = attn_zero(x, x, x, is_causal=True)
            self.assertEqual(recorded_dropout_p, [0.0, 0.0, 0.0])
            torch.testing.assert_close(eval_out_1, eval_out_2)
            torch.testing.assert_close(eval_out_1, zero_out)

            recorded_dropout_p.clear()
            attn_drop.train()
            torch.manual_seed(1)
            train_out_1 = attn_drop(x, x, x, is_causal=True)
            torch.manual_seed(2)
            train_out_2 = attn_drop(x, x, x, is_causal=True)
            self.assertEqual(recorded_dropout_p, [0.5, 0.5])
            self.assertGreater((train_out_1 - train_out_2).abs().max().item(), 1e-3)

    def test_gpt_and_train_gpt_eval_use_implicit_sdpa_causality(self):
        model = GPT(tgt_vocab_size=32, embed_dim=16, num_layers=1, n_heads=4, dropout_rate=0.0).eval()
        calls: list[tuple[bool, bool]] = []
        original_sdpa = F.scaled_dot_product_attention

        def spy_sdpa(*args, **kwargs):
            calls.append((kwargs.get("attn_mask") is None, bool(kwargs.get("is_causal", False))))
            return original_sdpa(*args, **kwargs)

        tokens = torch.randint(0, 32, (2, 6))
        targets = torch.randint(0, 32, (2, 6))
        with patch("blocks.F.scaled_dot_product_attention", side_effect=spy_sdpa):
            with patch.object(model, "make_tgt_mask", side_effect=AssertionError("should not allocate dense mask")):
                with redirect_stderr(io.StringIO()):
                    stats = evaluate_with_stats(
                        model,
                        nn.CrossEntropyLoss(),
                        [(tokens, targets)],
                        vocab_size=32,
                        device=torch.device("cpu"),
                    )
        self.assertEqual(calls, [(True, True)])
        self.assertEqual(stats["scored_tokens"], 12)

    def test_transformer_forward_uses_implicit_sdpa_causality_in_decoder_self_attention(self):
        model = Transformer(
            embed_dim=16,
            src_vocab_size=24,
            tgt_vocab_size=24,
            seq_len=10,
            num_layers=1,
            n_heads=4,
            dropout_rate=0.0,
        ).eval()
        calls: list[tuple[bool, bool]] = []
        original_sdpa = F.scaled_dot_product_attention

        def spy_sdpa(*args, **kwargs):
            calls.append((kwargs.get("attn_mask") is None, bool(kwargs.get("is_causal", False))))
            return original_sdpa(*args, **kwargs)

        src = torch.randint(0, 24, (2, 5))
        tgt = torch.randint(0, 24, (2, 7))
        with patch("blocks.F.scaled_dot_product_attention", side_effect=spy_sdpa):
            with patch.object(model, "make_tgt_mask", side_effect=AssertionError("should not allocate dense mask")):
                model(src, tgt)
        # 1 encoder self-attention (unmasked), 1 decoder self-attention (implicit causal), 1 cross-attention (unmasked).
        self.assertEqual(calls, [(True, False), (True, True), (True, False)])


class SDPADispatchAndBenchmarkTests(unittest.TestCase):
    def test_inspect_sdpa_dispatch_reports_cpu_backend_and_ops(self):
        q = torch.randn(2, 4, 16, 32)
        k = torch.randn(2, 4, 16, 32)
        v = torch.randn(2, 4, 16, 32)
        implicit = attention_benchmark.inspect_sdpa_dispatch(q, k, v, is_causal=True, backward=True)
        self.assertEqual(implicit["device"], "cpu")
        self.assertNotEqual(implicit["selected_backend"], "unknown")
        self.assertIn("flash", implicit["cuda_eligible_backends"])
        self.assertIn("efficient", implicit["cuda_eligible_backends"])
        self.assertIn("cudnn", implicit["cuda_eligible_backends"])
        self.assertTrue(any("scaled_dot_product" in op for op in implicit["profiled_ops"]))

        causal_blocked = torch.triu(torch.ones((16, 16), dtype=torch.bool), diagonal=1)
        explicit = attention_benchmark.inspect_sdpa_dispatch(
            q, k, v, blocked_mask=causal_blocked, is_causal=False, backward=False
        )
        self.assertTrue(explicit["has_mask"])
        self.assertNotEqual(explicit["selected_backend"], "unknown")

    def test_benchmark_attention_runs_on_cpu_and_matches_manual(self):
        report = attention_benchmark.benchmark_attention(
            device=torch.device("cpu"),
            dtype=torch.float32,
            batch_size=2,
            n_heads=2,
            seq_len=16,
            head_dim=16,
            warmup=1,
            iterations=2,
            backward=True,
        )
        self.assertEqual(report["environment"]["device"], "cpu")
        for mode in ("manual_reference", "sdpa_implicit_causal", "sdpa_explicit_mask"):
            self.assertGreater(report["modes"][mode]["avg_ms"], 0.0)
            self.assertGreater(report["modes"][mode]["tokens_per_second"], 0.0)
        self.assertLess(report["modes"]["sdpa_implicit_causal"]["max_abs_diff_vs_manual"], 1e-5)
        self.assertLess(report["modes"]["sdpa_explicit_mask"]["max_abs_diff_vs_manual"], 1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required to verify GPU SDPA kernel dispatch")
    def test_cuda_fp16_implicit_causal_dispatches_efficient_backend(self):
        device = torch.device("cuda", 0)
        q = torch.randn(2, 6, 128, 64, device=device, dtype=torch.float16)
        k = torch.randn(2, 6, 128, 64, device=device, dtype=torch.float16)
        v = torch.randn(2, 6, 128, 64, device=device, dtype=torch.float16)
        dispatch = attention_benchmark.inspect_sdpa_dispatch(q, k, v, is_causal=True, backward=True)
        self.assertIn(dispatch["selected_backend"], {"flash", "efficient", "cudnn"})


if __name__ == "__main__":
    unittest.main()

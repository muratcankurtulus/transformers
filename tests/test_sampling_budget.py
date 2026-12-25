import io
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

import sampling
import train_gpt
from gpt import GPT
from tokenizer import Tokenizer
from train_gpt import Dataset, evaluate_with_stats


def write_bin(path: Path, tokens: list[int], tokenizer: Tokenizer | None = None) -> str:
    array = np.array(tokens, dtype="<u2")
    path.write_bytes(b"BPE1" + bytes([2]) + struct.pack("<Q", len(array)) + array.tobytes())
    if tokenizer is not None:
        tokenizer.save_metadata(str(path) + ".tokenizer.json")
    return str(path)


def write_pt(path: Path, tokens: list[int], tokenizer: Tokenizer) -> str:
    torch.save(torch.tensor(tokens, dtype=torch.int64), path)
    tokenizer.save_metadata(str(path) + ".tokenizer.json")
    return str(path)


class BitsetTrackerTests(unittest.TestCase):
    def test_indices_and_ranges_track_exact_unique_counts_and_round_trip(self):
        tracker = sampling.BitsetTracker(20)
        self.assertEqual(tracker.seen_count, 0)
        self.assertEqual(tracker.mark_indices([0, 7, 8, 7, 19]), 4)
        self.assertEqual(tracker.seen_count, 4)
        # Range [5, 13) covers 5,6,7,8,9,10,11,12 -> 7 and 8 were already seen, so 6 new items.
        self.assertEqual(tracker.mark_range(5, 8), 6)
        self.assertEqual(tracker.seen_count, 10)
        # Re-marking same range adds 0.
        self.assertEqual(tracker.mark_range(5, 8), 0)
        self.assertEqual(tracker.seen_count, 10)

        restored = sampling.BitsetTracker(20, bits=tracker.state_tensor())
        self.assertEqual(restored.seen_count, 10)
        self.assertEqual(restored.mark_indices([0, 5, 12, 19]), 0)
        self.assertEqual(restored.mark_indices([1, 18]), 2)
        self.assertEqual(restored.seen_count, 12)

    def test_rejects_invalid_sizes_and_out_of_bounds(self):
        with self.assertRaises(ValueError):
            sampling.BitsetTracker(-1)
        tracker = sampling.BitsetTracker(5)
        # Failing mark_indices must be atomic and leave bits/seen_count unchanged.
        with self.assertRaises(IndexError):
            tracker.mark_indices([0, 1, 5])
        self.assertEqual(tracker.seen_count, 0)
        self.assertEqual(tracker.mark_indices([0, 1]), 2)
        with self.assertRaises(IndexError):
            tracker.mark_range(3, 3)
        with self.assertRaises(ValueError):
            sampling.BitsetTracker(5, bits=torch.zeros(2, dtype=torch.uint8))
        with self.assertRaises(ValueError):
            sampling.BitsetTracker(5, bits=torch.zeros(1, dtype=torch.int64))


class WindowGeometryTests(unittest.TestCase):
    def test_packed_and_strided_window_counts_and_unique_targets(self):
        # N=10, S=4 packed: starts 0 and 4 -> 2 windows, 8 unique targets, 1 dropped tail token (index 9).
        self.assertEqual(sampling.count_strided_windows(10, 4, 4), 2)
        self.assertEqual(sampling.count_unique_targets(2, 4, 4), 8)
        self.assertEqual(sampling.count_dropped_tail_targets(10, 2, 4, 4), 1)

        # Boundary cases around seq_len=4.
        self.assertEqual(sampling.count_strided_windows(4, 4, 4), 0)
        self.assertEqual(sampling.count_strided_windows(5, 4, 4), 1)
        self.assertEqual(sampling.count_dropped_tail_targets(5, 1, 4, 4), 0)
        self.assertEqual(sampling.count_strided_windows(8, 4, 4), 1)
        self.assertEqual(sampling.count_dropped_tail_targets(8, 1, 4, 4), 3)
        self.assertEqual(sampling.count_strided_windows(9, 4, 4), 2)
        self.assertEqual(sampling.count_dropped_tail_targets(9, 2, 4, 4), 0)

        # Explicit stride=1 (overlapping): 6 windows, 24 targets/pass, 9 unique targets.
        self.assertEqual(sampling.count_strided_windows(10, 4, 1), 6)
        self.assertEqual(sampling.count_unique_targets(6, 4, 1), 9)
        self.assertEqual(sampling.count_dropped_tail_targets(10, 6, 4, 1), 0)

        # Gapped stride=5 on N=10, S=4: starts 0 and 5 -> targets {1..4} U {6..9} = 8 unique targets.
        self.assertEqual(sampling.count_strided_windows(10, 4, 5), 2)
        self.assertEqual(sampling.count_unique_targets(2, 4, 5), 8)


class PackedDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.tokenizer = Tokenizer(vocab_size=260)
        self.tokenizer_dir = self.dir / "tokenizer"
        self.tokenizer.save(self.tokenizer_dir)

    def test_packed_blocks_shift_correctly_at_boundaries_across_all_formats(self):
        # 10 tokens (bytes 'A'..'J' -> IDs 65..74), seq_len=4 -> 2 packed blocks, 1 dropped tail token.
        tokens = list(range(65, 75))
        bin_path = write_bin(self.dir / "data.bin", tokens, self.tokenizer)
        pt_path = write_pt(self.dir / "data.pt", tokens, self.tokenizer)
        txt_path = self.dir / "data.txt"
        txt_path.write_text("ABCDEFGHIJ", encoding="utf-8")

        for label, path in (("bin", bin_path), ("pt", pt_path), ("txt", str(txt_path))):
            with self.subTest(format=label):
                with redirect_stdout(io.StringIO()):
                    dataset = Dataset(path, 4, self.tokenizer, "default")
                if label == "bin":
                    self.assertIsInstance(dataset.data, np.memmap)
                self.assertEqual(len(dataset), 2)
                self.assertEqual(dataset.corpus_tokens, 10)
                self.assertEqual(dataset.corpus_target_tokens, 9)
                self.assertEqual(dataset.unique_target_tokens, 8)
                self.assertEqual(dataset.targets_per_pass, 8)
                self.assertEqual(dataset.dropped_tail_tokens, 1)
                self.assertTrue(dataset.is_non_overlapping_targets)

                src0, tgt0 = dataset[0]
                src1, tgt1 = dataset[1]
                self.assertEqual(src0.tolist(), tokens[0:4])
                self.assertEqual(tgt0.tolist(), tokens[1:5])
                self.assertEqual(src1.tolist(), tokens[4:8])
                self.assertEqual(tgt1.tolist(), tokens[5:9])
                # Boundary continuity: block 0's last target is block 1's first input,
                # while target sets are completely disjoint (every target appears once).
                self.assertEqual(tgt0[-1].item(), src1[0].item())
                all_targets = tgt0.tolist() + tgt1.tolist()
                self.assertEqual(all_targets, tokens[1:9])
                self.assertEqual(len(all_targets), len(set(all_targets)))

    def test_dataset_validates_bounds_and_corrupt_bin(self):
        bin_path = Path(write_bin(self.dir / "data.bin", list(range(10)), self.tokenizer))
        with redirect_stdout(io.StringIO()):
            dataset = Dataset(str(bin_path), 4, self.tokenizer, "default")
        self.assertEqual(dataset[-1][0].tolist(), [4, 5, 6, 7])
        with self.assertRaises(IndexError):
            _ = dataset[2]
        with self.assertRaises(IndexError):
            dataset.window_at(6)
        with self.assertRaises(ValueError):
            Dataset(str(bin_path), 0, self.tokenizer, "default")

        # Explicit stride=1 reports overlap vs unique targets accurately.
        with redirect_stdout(io.StringIO()):
            strided = Dataset(str(bin_path), 4, self.tokenizer, "default", stride=1)
        self.assertEqual(len(strided), 6)
        self.assertEqual(strided.targets_per_pass, 24)
        self.assertEqual(strided.unique_target_tokens, 9)
        self.assertFalse(strided.is_non_overlapping_targets)

        # Corrupt .bin length is rejected.
        bin_path.write_bytes(bin_path.read_bytes() + b"\x00\x00")
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "file size"):
            Dataset(str(bin_path), 4, self.tokenizer, "default")

        # Truncated <13-byte header raises ValueError cleanly.
        truncated = self.dir / "truncated.bin"
        truncated.write_bytes(b"BPE1\x02")
        self.tokenizer.save_metadata(str(truncated) + ".tokenizer.json")
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Truncated BPE1 header"):
            Dataset(str(truncated), 4, self.tokenizer, "default")


class TrainGptBudgetAndEvalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.tokenizer = Tokenizer(vocab_size=260)
        self.tokenizer_dir = self.dir / "tokenizer"
        self.tokenizer.save(self.tokenizer_dir)
        # Train: 35 tokens, seq_len=4 -> 8 packed blocks (32 unique packed targets, 2 dropped tail tokens, 34 corpus targets).
        self.train_path = write_bin(self.dir / "train.bin", [i % 250 for i in range(35)], self.tokenizer)
        # Eval: 19 tokens, seq_len=4 -> 4 packed blocks (16 unique eval targets, 2 dropped tail tokens).
        self.eval_path = write_bin(self.dir / "eval.bin", [(i + 50) % 250 for i in range(19)], self.tokenizer)

    def run_train(self, **overrides):
        real_loader = torch.utils.data.DataLoader

        def single_process_loader(*args, **kwargs):
            return real_loader(*args, **(kwargs | {"num_workers": 0}))

        kwargs = dict(
            tokenizer_path=str(self.tokenizer_dir),
            train_data_path=self.train_path,
            eval_data_path=self.eval_path,
            epochs=1,
            experiment_name=str(self.dir / "exp"),
            tokenizer_type="default",
            eval_interval=1000,
            use_pretokenized=True,
            weight_decay=0.0,
            early_stopping_patience=10,
            dropout_rate=0.0,
            embed_dim=16,
            tgt_vocab_size=260,
            seq_len=4,
            num_layers=1,
            expansion_factor=4,
            n_heads=2,
            batch_size=3,
            shuffle=True,
            pos_encoding_type="rotary",
            device="cpu",
            sampling_policy="packed",
            max_steps=None,
            max_tokens=None,
            seed=42,
        )
        kwargs.update(overrides)
        with patch("torch.utils.data.DataLoader", single_process_loader):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return train_gpt.main(**kwargs)

    def test_packed_epochs_distinguish_processed_and_unique_tokens(self):
        one_epoch = self.run_train(epochs=1, experiment_name=str(self.dir / "e1"))
        self.assertEqual(one_epoch["dataset_sequences"], 8)
        self.assertEqual(one_epoch["processed_tokens"], 32)
        self.assertEqual(one_epoch["unique_tokens_seen"], 32)
        self.assertEqual(one_epoch["corpus_tokens"], 35)
        self.assertEqual(one_epoch["corpus_target_tokens"], 34)
        self.assertEqual(one_epoch["eval_scored_tokens"], 16)
        self.assertEqual(one_epoch["eval_unique_target_tokens"], 16)
        self.assertEqual(one_epoch["eval_dropped_tail_tokens"], 2)

        two_epochs = self.run_train(epochs=2, experiment_name=str(self.dir / "e2"))
        self.assertEqual(two_epochs["processed_tokens"], 64)
        self.assertEqual(two_epochs["unique_tokens_seen"], 32)

    def test_packed_token_and_step_budgets_stop_accurately(self):
        # Budget of 20 tokens with seq_len=4, batch_size=3 -> step 1: 12 tokens, step 2: trimmed to 2 seqs = 8 tokens -> 20 exact.
        mid_epoch = self.run_train(epochs=None, max_tokens=20, experiment_name=str(self.dir / "t20"))
        self.assertEqual(mid_epoch["steps"], 2)
        self.assertEqual(mid_epoch["processed_tokens"], 20)
        self.assertEqual(mid_epoch["unique_tokens_seen"], 20)

        # Non-multiple max_tokens=22 with seq_len=4 never overshoots -> 20 processed tokens.
        non_multiple = self.run_train(epochs=None, max_tokens=22, experiment_name=str(self.dir / "t22"))
        self.assertEqual(non_multiple["processed_tokens"], 20)

        # max_tokens smaller than one sequence is rejected.
        with self.assertRaisesRegex(ValueError, "at least seq_len"):
            self.run_train(epochs=None, max_tokens=3)

        # Multi-epoch token budget: 44 tokens spans 1 full pass (32) + 3 blocks (12) -> 44 processed, 32 unique.
        multi_epoch = self.run_train(epochs=None, max_tokens=44, experiment_name=str(self.dir / "t44"))
        self.assertEqual(multi_epoch["processed_tokens"], 44)
        self.assertEqual(multi_epoch["unique_tokens_seen"], 32)

        # Step cap: 2 steps with batch_size=3, seq_len=4 -> 24 tokens processed.
        step_capped = self.run_train(epochs=None, max_steps=2, experiment_name=str(self.dir / "s2"))
        self.assertEqual(step_capped["steps"], 2)
        self.assertEqual(step_capped["processed_tokens"], 24)
        self.assertEqual(step_capped["unique_tokens_seen"], 24)

    def test_random_sampling_policy_tracks_processed_vs_unique_and_requires_budget(self):
        with self.assertRaisesRegex(ValueError, "max_steps or max_tokens"):
            self.run_train(sampling_policy="random", epochs=None, max_steps=None, max_tokens=None)

        with self.assertRaisesRegex(ValueError, "epochs cannot be combined"):
            self.run_train(sampling_policy="random", epochs=1, max_tokens=16)

        # When both max_steps and max_tokens are given, the tighter budget wins (max_steps=1 * batch_size=4 -> 16 tokens).
        tight = self.run_train(
            sampling_policy="random",
            epochs=None,
            max_steps=1,
            max_tokens=40,
            batch_size=4,
            seed=7,
            experiment_name=str(self.dir / "rand_tight"),
        )
        self.assertEqual(tight["steps"], 1)
        self.assertEqual(tight["processed_tokens"], 16)

        stats = self.run_train(
            sampling_policy="random",
            epochs=None,
            max_tokens=40,
            batch_size=4,
            seed=7,
            experiment_name=str(self.dir / "rand"),
        )
        # 40 tokens / seq_len=4 = 10 random windows -> 3 steps (4, 4, 2).
        self.assertEqual(stats["steps"], 3)
        self.assertEqual(stats["processed_tokens"], 40)
        # Compute exact unique targets from the deterministic RNG.
        gen = torch.Generator().manual_seed(7)
        starts = torch.randint(35 - 4, (10,), generator=gen).tolist()
        expected_unique = len({s + offset for s in starts for offset in range(4)})
        self.assertEqual(stats["unique_tokens_seen"], expected_unique)
        self.assertLessEqual(stats["unique_tokens_seen"], stats["processed_tokens"])
        self.assertLessEqual(stats["unique_tokens_seen"], stats["corpus_target_tokens"])

    def test_validation_scores_every_covered_target_exactly_once(self):
        # Constant-logit model where every target token has an exact, known NLL = -log_softmax(logits)[tgt].
        # Use batch_size=3 over 4 sequences (batches of 3 and 1) to verify token-weighted averaging across
        # unequal batch sizes, and verify packed evaluation scores tokens[1:17] once each.
        vocab_size = 16
        seq_len = 4
        eval_tokens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3]  # 19 tokens -> targets 1..16
        eval_bin = write_bin(self.dir / "exact_eval.bin", eval_tokens)
        with redirect_stdout(io.StringIO()):
            eval_dataset = Dataset(eval_bin, seq_len, None, "tiktoken")
        eval_loader = torch.utils.data.DataLoader(eval_dataset, batch_size=3, shuffle=False, num_workers=0)

        fixed_logits = torch.linspace(-1.0, 2.0, vocab_size)

        class ConstantLogitModel(GPT):
            def __init__(self):
                super().__init__(tgt_vocab_size=vocab_size, embed_dim=8, num_layers=1, n_heads=2, dropout_rate=0.0)

            def forward(self, tgt, tgt_mask=None):
                batch, length = tgt.shape
                return fixed_logits.view(1, 1, vocab_size).expand(batch, length, vocab_size)

        model = ConstantLogitModel()
        criterion = nn.CrossEntropyLoss()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            stats = evaluate_with_stats(model, criterion, eval_loader, vocab_size, torch.device("cpu"))

        expected_targets = torch.tensor(eval_tokens[1 : 1 + 4 * seq_len], dtype=torch.long)
        expected_loss = nn.functional.cross_entropy(
            fixed_logits.unsqueeze(0).expand(len(expected_targets), vocab_size),
            expected_targets,
        ).item()
        self.assertEqual(stats["scored_tokens"], 16)
        self.assertAlmostEqual(stats["loss"], expected_loss, places=6)


if __name__ == "__main__":
    unittest.main()

import argparse
import math
import os
import struct

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.optim as optim
from pydantic import BaseModel
from torch.optim.lr_scheduler import LambdaLR, OneCycleLR, ReduceLROnPlateau
from tqdm import tqdm

import sampling
from blocks import POS_ENCODING_TYPES
from devices import DEVICE_HELP, resolve_device
from gpt import GPT
from tokenizer import Tokenizer

SAMPLING_POLICIES = ("packed", "random")


class ModelConfig(BaseModel):
    embed_dim: int = 384
    tgt_vocab_size: int = 384
    seq_len: int = 256
    num_layers: int = 6
    expansion_factor: int = 4
    n_heads: int = 6
    dropout_rate: float = 0.2
    pos_encoding_type: str = "rotary"


class DatasetConfig(BaseModel):
    batch_size: int = 64
    shuffle: bool = True


def save_checkpoint(model, file_path: str, tokenizer, model_config: dict | None = None) -> None:
    """Save weights with the custom tokenizer identity required to interpret their IDs.

    ``model_config`` holds the GPT constructor arguments, so generation can rebuild the model.
    """
    state = model.state_dict()
    if isinstance(tokenizer, Tokenizer):
        state = {"model_state_dict": state, "tokenizer": tokenizer.metadata}
        if model_config is not None:
            state["model_config"] = model_config
    torch.save(state, file_path)


def load_checkpoint_state(file_path: str, tokenizer) -> dict:
    """Load weights only after verifying the custom tokenizer identity."""
    checkpoint = torch.load(file_path, map_location="cpu", weights_only=True)
    if isinstance(tokenizer, Tokenizer):
        metadata = checkpoint.get("tokenizer") if isinstance(checkpoint, dict) else None
        tokenizer.validate_metadata(metadata, file_path)
        return checkpoint["model_state_dict"]
    return checkpoint


def read_bin_header(file_path: str) -> dict:
    """Read header from a .bin tokenized file.

    Args:
        file_path: Path to the .bin file

    Returns:
        Dict with 'dtype', 'dtype_size', 'token_count', 'data_offset'
    """
    with open(file_path, "rb") as f:
        header = f.read(13)
        if len(header) != 13:
            raise ValueError(f"Truncated BPE1 header in {file_path}: expected 13 bytes, got {len(header)}")
        magic = header[:4]
        if magic != b"BPE1":
            raise ValueError(f"Invalid magic bytes in {file_path}: {magic}")

        dtype_size = header[4]
        if dtype_size not in (2, 4):
            raise ValueError(f"Unsupported token width in {file_path}: {dtype_size}")
        token_count = struct.unpack("<Q", header[5:])[0]

        dtype = np.dtype("<u2") if dtype_size == 2 else np.dtype("<u4")
        data_offset = 13  # 4 + 1 + 8 bytes header
        expected_size = data_offset + token_count * dtype_size
        actual_size = os.path.getsize(file_path)
        if actual_size != expected_size:
            raise ValueError(
                f"Token count ({token_count}) does not match file size ({actual_size} != {expected_size}) in {file_path}"
            )

        return {
            "dtype": dtype,
            "dtype_size": dtype_size,
            "token_count": token_count,
            "data_offset": data_offset,
        }


class Dataset(torch.utils.data.Dataset):
    """Memory-mapped next-token dataset using packed non-overlapping blocks by default.

    Supports:
    - .bin files (memory-mapped without copying the corpus into RAM)
    - .pt files (PyTorch tensors)
    - .txt files (tokenized on-the-fly, slow)

    By default ``stride == seq_len`` so adjacent windows share only the 1-token
    boundary needed for next-token shifting: block ``i`` uses inputs
    ``[i*S .. i*S + S - 1]`` and targets ``[i*S + 1 .. i*S + S]``. Every covered
    target token is therefore processed once per pass instead of ~``seq_len`` times.
    """

    def __init__(
        self,
        data_path: str,
        seq_len: int,
        tokenizer,
        tokenizer_type: str,
        stride: int | None = None,
    ):
        self._mmap = None  # Initialized before validation so __del__ stays safe on error.
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        self.seq_len = seq_len
        self.stride = seq_len if stride is None else stride
        if self.stride <= 0:
            raise ValueError(f"stride must be positive, got {self.stride}")
        self.tokenizer = tokenizer
        self.data_path = data_path

        if tokenizer_type == "default" and data_path.endswith((".bin", ".pt")):
            if tokenizer is None:
                raise ValueError("A tokenizer is required to validate pretokenized data; provide --tokenizer.")
            tokenizer.validate_saved_metadata(data_path + ".tokenizer.json")

        if data_path.endswith(".bin"):
            print(f"Loading memory-mapped data from {data_path}")
            header = read_bin_header(data_path)
            self.dtype = header["dtype"]
            self.token_count = header["token_count"]
            self.data_offset = header["data_offset"]

            self._mmap = np.memmap(
                data_path,
                dtype=self.dtype,
                mode="r",
                offset=self.data_offset,
                shape=(self.token_count,),
            )
            self.data = self._mmap
            print(f"Loaded {len(self.data):,} tokens via memory-map")

        elif data_path.endswith(".pt"):
            print(f"Loading pre-tokenized data from {data_path}")
            self.data = torch.load(data_path, weights_only=True)
            if isinstance(self.data, torch.Tensor):
                self.data = self.data.numpy()
            print(f"Loaded {len(self.data):,} tokens")

        elif data_path.endswith(".txt"):
            print(f"Tokenizing data from {data_path}...")
            with open(data_path, encoding="utf-8") as f:
                data = f.read()

            if tokenizer_type == "tiktoken":
                encoded_data = self.tokenizer.encode(data, allowed_special="all")
            else:
                encoded_data = self.tokenizer.encode(data)

            self.data = np.array(encoded_data, dtype=np.int64)
            print(f"Tokenized {len(self.data):,} tokens")

        else:
            raise ValueError(f"Unsupported data file format: {data_path}. Please use .txt, .pt, or .bin")

        self._num_sequences = sampling.count_strided_windows(len(self.data), self.seq_len, self.stride)
        print(
            f"Prepared {self._num_sequences:,} sequences "
            f"(seq_len={self.seq_len}, stride={self.stride}, "
            f"unique_targets={self.unique_target_tokens:,}, "
            f"targets_per_pass={self.targets_per_pass:,}, "
            f"dropped_tail_tokens={self.dropped_tail_tokens:,})"
        )

    @property
    def corpus_tokens(self) -> int:
        return len(self.data)

    @property
    def corpus_target_tokens(self) -> int:
        return max(0, len(self.data) - 1)

    @property
    def unique_target_tokens(self) -> int:
        return sampling.count_unique_targets(self._num_sequences, self.seq_len, self.stride)

    @property
    def targets_per_pass(self) -> int:
        return self._num_sequences * self.seq_len

    @property
    def dropped_tail_tokens(self) -> int:
        return sampling.count_dropped_tail_targets(len(self.data), self._num_sequences, self.seq_len, self.stride)

    @property
    def is_non_overlapping_targets(self) -> bool:
        return self.stride >= self.seq_len

    def window_at(self, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.seq_len - 1
        if not 0 <= start <= max_start:
            raise IndexError(
                f"Start position {start} out of range for seq_len={self.seq_len} and {len(self.data)} tokens"
            )
        chunk = np.asarray(self.data[start : start + self.seq_len + 1], dtype=np.int64)
        tokens = torch.from_numpy(chunk.copy())
        return tokens[:-1], tokens[1:]

    def __len__(self) -> int:
        return self._num_sequences

    def __getitem__(self, idx: int):
        if idx < 0:
            idx += self._num_sequences
        if not 0 <= idx < self._num_sequences:
            raise IndexError(f"Sequence index {idx} out of range for dataset of size {self._num_sequences}")
        return self.window_at(idx * self.stride)

    def __del__(self):
        # Clean up memory map
        if getattr(self, "_mmap", None) is not None:
            del self._mmap


class _IndexedPackedDataset(torch.utils.data.Dataset):
    """Wraps a packed Dataset to emit ``(block_idx, src, tgt)`` for exact coverage tracking."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        src, tgt = self.dataset[idx]
        return idx, src, tgt


class _RandomStartDataset(torch.utils.data.Dataset):
    """Draws deterministic random start positions for a fixed token/step budget."""

    def __init__(self, dataset: Dataset, num_samples: int, seed: int):
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        max_start_exclusive = dataset.corpus_tokens - dataset.seq_len
        if max_start_exclusive <= 0:
            raise ValueError(
                f"Need at least {dataset.seq_len + 1} tokens for seq_len={dataset.seq_len}, got {dataset.corpus_tokens}"
            )
        self.dataset = dataset
        generator = torch.Generator().manual_seed(seed)
        self.starts = torch.randint(max_start_exclusive, (num_samples,), generator=generator, dtype=torch.int64)

    def __len__(self) -> int:
        return int(self.starts.numel())

    def __getitem__(self, idx: int):
        start = int(self.starts[idx].item())
        src, tgt = self.dataset.window_at(start)
        return start, src, tgt


@torch.no_grad()
def evaluate_with_stats(model, criterion, eval_loader, vocab_size, device, max_batches: int | None = None) -> dict:
    """Evaluate token-weighted mean cross-entropy over ``eval_loader`` and report scored tokens."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    batches = 0
    with tqdm(eval_loader, unit="batch") as tepoch:
        for batch_idx, (src, tgt) in enumerate(tepoch):
            if max_batches is not None and batch_idx >= max_batches:
                break
            src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            mask = model.make_tgt_mask(tgt)
            output = model(src, mask)
            loss = criterion(output.view(-1, vocab_size), tgt.view(-1))
            num_tokens = tgt.numel()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
            batches += 1
            avg_loss = total_loss / total_tokens
            perplexity = math.exp(min(avg_loss, 50.0))
            tepoch.set_postfix(eval_loss=f"{avg_loss:.4f}", perplexity=f"{perplexity:.4f}")

    model.train()
    if total_tokens == 0:
        raise ValueError("Evaluation loader produced zero target tokens.")
    avg_loss = total_loss / total_tokens
    return {
        "loss": avg_loss,
        "perplexity": math.exp(min(avg_loss, 50.0)),
        "scored_tokens": total_tokens,
        "batches": batches,
    }


@torch.no_grad()
def evaluate(model, criterion, eval_loader, vocab_size, device):
    return evaluate_with_stats(model, criterion, eval_loader, vocab_size, device)["loss"]


def get_scheduler(optimizer, scheduler_type, warmup_steps, total_steps, min_lr=1e-6):
    """
    Creates a learning rate scheduler.

    Args:
        optimizer: The optimizer to use
        scheduler_type: Type of scheduler to use
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        min_lr: Minimum learning rate

    Returns:
        A learning rate scheduler
    """
    if scheduler_type == "cosine":
        # Cosine schedule with warmup
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                # Linear warmup
                return float(current_step) / float(max(1, warmup_steps))
            # Cosine decay after warmup
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(min_lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, lr_lambda)

    elif scheduler_type == "linear":
        # Linear schedule with warmup
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                # Linear warmup
                return float(current_step) / float(max(1, warmup_steps))
            # Linear decay after warmup
            return max(min_lr, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))

        return LambdaLR(optimizer, lr_lambda)

    elif scheduler_type == "one_cycle":
        return OneCycleLR(
            optimizer,
            max_lr=optimizer.param_groups[0]["lr"],
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy="cos",
            final_div_factor=1.0 / min_lr if min_lr > 0 else 25,
        )

    elif scheduler_type == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=min_lr)

    else:
        # Default: no scheduler, constant learning rate
        return None


def main(
    tokenizer_path,
    train_data_path,
    eval_data_path,
    epochs,
    experiment_name,
    tokenizer_type,
    eval_interval,
    use_pretokenized,
    weight_decay,
    early_stopping_patience,
    dropout_rate,
    embed_dim,
    tgt_vocab_size,
    seq_len,
    num_layers,
    expansion_factor,
    n_heads,
    batch_size,
    shuffle,
    pos_encoding_type="rotary",
    device="cuda",
    sampling_policy="packed",
    max_steps=None,
    max_tokens=None,
    seed=42,
):
    if sampling_policy not in SAMPLING_POLICIES:
        raise ValueError(f"Unsupported sampling_policy: {sampling_policy!r}. Choose from {SAMPLING_POLICIES}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if epochs is not None and epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if max_tokens is not None and max_tokens < seq_len:
        raise ValueError(f"max_tokens ({max_tokens}) must be at least seq_len ({seq_len})")
    if sampling_policy == "random":
        if epochs is not None:
            raise ValueError(
                "epochs cannot be combined with sampling_policy='random'; specify max_steps or max_tokens instead."
            )
        if max_steps is None and max_tokens is None:
            raise ValueError(
                "sampling_policy='random' requires max_steps or max_tokens to define a token-sampling budget."
            )
    if epochs is None and max_steps is None and max_tokens is None:
        raise ValueError("Specify at least one training budget: epochs, max_steps, or max_tokens.")

    # Load tokenizer
    if tokenizer_type == "tiktoken":
        tokenizer = tiktoken.get_encoding("cl100k_base")  # or another model like "p50k_base"
    elif tokenizer_type == "default":
        # Pretokenized data still requires its tokenizer to verify ID compatibility.
        tokenizer = Tokenizer.load(tokenizer_path)
        tokenizer.validate_vocab_size(tgt_vocab_size)
    else:
        raise ValueError(f"Unsupported tokenizer type: {tokenizer_type}")

    # Model configuration
    model_config = ModelConfig(
        embed_dim=embed_dim,
        tgt_vocab_size=tgt_vocab_size,
        seq_len=seq_len,
        num_layers=num_layers,
        expansion_factor=expansion_factor,
        n_heads=n_heads,
        dropout_rate=dropout_rate,
        pos_encoding_type=pos_encoding_type,
    )
    train_dataset = Dataset(train_data_path, model_config.seq_len, tokenizer, tokenizer_type)
    eval_dataset = Dataset(eval_data_path, model_config.seq_len, tokenizer, tokenizer_type)
    if len(train_dataset) == 0:
        raise ValueError(
            f"Training dataset needs at least {model_config.seq_len + 1} tokens, got {train_dataset.corpus_tokens}."
        )
    if len(eval_dataset) == 0:
        raise ValueError(
            f"Evaluation dataset needs at least {model_config.seq_len + 1} tokens, got {eval_dataset.corpus_tokens}."
        )
    # GPT names the context bound max_seq_len; seq_len also sizes the Dataset windows.
    gpt_params = {k: v for k, v in model_config.model_dump().items() if k != "seq_len"}
    gpt_params["max_seq_len"] = model_config.seq_len
    device = resolve_device(device)
    model = GPT(**gpt_params).to(device)
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")
    # Disable compilation as it's causing segmentation faults
    # try:
    #     model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
    #     print("Model successfully compiled with torch.compile")
    # except Exception as e:
    #     print(f"Failed to compile model: {e}")
    #     print("Falling back to eager mode")
    print("Using eager mode (torch.compile disabled)")

    criterion = nn.CrossEntropyLoss()
    # Add weight decay to prevent overfitting
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=weight_decay, betas=(0.9, 0.98), eps=1e-9)
    # Add learning rate scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5)

    # Load data and create DataLoader
    dataset_config = DatasetConfig(batch_size=batch_size, shuffle=shuffle)
    if sampling_policy == "packed":
        loader_generator = torch.Generator().manual_seed(seed) if dataset_config.shuffle else None
        train_loader = torch.utils.data.DataLoader(
            _IndexedPackedDataset(train_dataset),
            batch_size=dataset_config.batch_size,
            shuffle=dataset_config.shuffle,
            generator=loader_generator,
            num_workers=4,
            pin_memory=device.type == "cuda",
        )
        coverage_tracker = sampling.BitsetTracker(len(train_dataset))
    else:
        limits = []
        if max_tokens is not None:
            limits.append(max_tokens // model_config.seq_len)
        if max_steps is not None:
            limits.append(max_steps * dataset_config.batch_size)
        num_random_samples = min(limits)
        train_loader = torch.utils.data.DataLoader(
            _RandomStartDataset(train_dataset, num_random_samples, seed=seed),
            batch_size=dataset_config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=device.type == "cuda",
        )
        coverage_tracker = sampling.BitsetTracker(train_dataset.corpus_target_tokens)

    # Evaluation always runs over non-overlapping packed blocks so each covered target is scored once.
    eval_dataset_config = DatasetConfig(batch_size=batch_size, shuffle=False)
    eval_loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=eval_dataset_config.batch_size,
        shuffle=eval_dataset_config.shuffle,
        num_workers=4,
        pin_memory=device.type == "cuda",
    )

    print(
        f"Train policy: {sampling_policy} | corpus_tokens={train_dataset.corpus_tokens:,} | "
        f"corpus_target_tokens={train_dataset.corpus_target_tokens:,} | "
        f"packed_sequences={len(train_dataset):,} | "
        f"packed_unique_targets={train_dataset.unique_target_tokens:,} | "
        f"dropped_tail_tokens={train_dataset.dropped_tail_tokens:,}"
    )
    print(
        f"Eval policy: packed non-overlapping blocks (each of {eval_dataset.unique_target_tokens:,} "
        f"covered target tokens scored once; {eval_dataset.dropped_tail_tokens:,} trailing tokens excluded "
        f"out of {eval_dataset.corpus_tokens:,} corpus tokens)"
    )

    # Early stopping setup
    best_loss = float("inf")
    early_stopping_counter = 0
    best_model_path = f"{experiment_name}_best.pth"

    print(
        f"Training with dropout_rate={dropout_rate}, "
        f"weight_decay={weight_decay}, "
        f"early_stopping_patience={early_stopping_patience}"
    )

    global_step = 0
    processed_tokens = 0
    last_eval_step = -1
    last_eval_scored_tokens = eval_dataset.unique_target_tokens

    def unique_tokens_seen() -> int:
        if sampling_policy == "packed":
            return coverage_tracker.seen_count * model_config.seq_len
        return coverage_tracker.seen_count

    def run_eval_and_checkpoint(label: str) -> bool:
        nonlocal best_loss, early_stopping_counter, last_eval_step, last_eval_scored_tokens
        eval_stats = evaluate_with_stats(model, criterion, eval_loader, model_config.tgt_vocab_size, device)
        eval_loss = eval_stats["loss"]
        last_eval_step = global_step
        last_eval_scored_tokens = eval_stats["scored_tokens"]
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"{label} | Processed Tokens: {processed_tokens:,} | "
            f"Unique Corpus Targets Seen: {unique_tokens_seen():,}/{train_dataset.corpus_target_tokens:,} | "
            f"Eval Loss: {eval_loss:.4f} (scored_tokens={last_eval_scored_tokens:,}) | LR: {current_lr:.6f}"
        )
        scheduler.step(eval_loss)
        if eval_loss < best_loss:
            best_loss = eval_loss
            early_stopping_counter = 0
            save_checkpoint(model, best_model_path, tokenizer, gpt_params)
            print(f"New best model saved! Loss: {best_loss:.4f}")
            return False
        early_stopping_counter += 1
        print(f"No improvement for {early_stopping_counter} evaluations")
        if early_stopping_counter >= early_stopping_patience:
            print(f"Early stopping triggered after {early_stopping_patience} evaluations without improvement")
            print(f"Best eval loss: {best_loss:.4f}")
            return True
        return False

    def budget_exhausted() -> bool:
        if max_steps is not None and global_step >= max_steps:
            return True
        if max_tokens is not None and (max_tokens - processed_tokens) < model_config.seq_len:
            return True
        return False

    # Training loop
    stopped_early = False
    max_passes = 1 if sampling_policy == "random" else epochs
    epoch = 0
    while (max_passes is None or epoch < max_passes) and not budget_exhausted():
        train_loss = 0.0
        steps_in_epoch = 0
        with tqdm(train_loader, unit="batch") as tepoch:
            for positions, src, tgt in tepoch:
                if budget_exhausted():
                    break
                if max_tokens is not None:
                    remaining_sequences = (max_tokens - processed_tokens) // model_config.seq_len
                    if remaining_sequences <= 0:
                        break
                    if src.size(0) > remaining_sequences:
                        positions = positions[:remaining_sequences]
                        src = src[:remaining_sequences]
                        tgt = tgt[:remaining_sequences]

                src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
                mask = model.make_tgt_mask(tgt)
                optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
                output = model(src, mask)
                loss = criterion(output.view(-1, model_config.tgt_vocab_size), tgt.view(-1))
                loss.backward()
                optimizer.step()

                if sampling_policy == "packed":
                    coverage_tracker.mark_indices(positions.tolist())
                else:
                    for start in positions.tolist():
                        coverage_tracker.mark_range(int(start), model_config.seq_len)

                processed_tokens += tgt.numel()
                train_loss += loss.item()
                steps_in_epoch += 1
                global_step += 1

                current_lr = optimizer.param_groups[0]["lr"]
                tepoch.set_postfix(
                    loss=f"{loss.item():.4f}",
                    tokens=processed_tokens,
                    unique=unique_tokens_seen(),
                    lr=f"{current_lr:.6f}",
                )

                dynamic_interval = max(100, eval_interval - (epoch * 50))
                if global_step % dynamic_interval == 0:
                    if run_eval_and_checkpoint(f"Step {global_step}"):
                        stopped_early = True
                        break

                if budget_exhausted():
                    break

        if stopped_early:
            break

        if steps_in_epoch > 0:
            train_loss /= steps_in_epoch

        if last_eval_step != global_step:
            if run_eval_and_checkpoint(f"Epoch {epoch} | Train Loss: {train_loss:.4f}"):
                break

        if sampling_policy == "packed" and epoch % 5 == 0 and epoch != 0:
            save_checkpoint(model, f"{experiment_name}_e{epoch}.pth", tokenizer, gpt_params)
            print(f"Checkpoint saved at epoch {epoch}")

        epoch += 1

    if last_eval_step != global_step:
        run_eval_and_checkpoint(f"Final Step {global_step}")

    print(
        f"Training completed. Steps: {global_step:,} | "
        f"Processed tokens: {processed_tokens:,} | "
        f"Unique corpus targets seen: {unique_tokens_seen():,}/{train_dataset.corpus_target_tokens:,} | "
        f"Best eval loss: {best_loss:.4f}"
    )
    # Load best model for final use
    model.load_state_dict(load_checkpoint_state(best_model_path, tokenizer))
    return {
        "sampling_policy": sampling_policy,
        "steps": global_step,
        "processed_tokens": processed_tokens,
        "unique_tokens_seen": unique_tokens_seen(),
        "corpus_tokens": train_dataset.corpus_tokens,
        "corpus_target_tokens": train_dataset.corpus_target_tokens,
        "dataset_sequences": len(train_dataset),
        "dataset_unique_target_tokens": train_dataset.unique_target_tokens,
        "dataset_dropped_tail_tokens": train_dataset.dropped_tail_tokens,
        "eval_scored_tokens": last_eval_scored_tokens,
        "eval_unique_target_tokens": eval_dataset.unique_target_tokens,
        "eval_dropped_tail_tokens": eval_dataset.dropped_tail_tokens,
        "best_eval_loss": best_loss,
    }


if __name__ == "__main__":
    model_config = ModelConfig()
    dataset_config = DatasetConfig()

    parser = argparse.ArgumentParser(description="Train GPT model")
    parser.add_argument(
        "--tokenizer",
        default="./toy_data/tiny_sp",
        type=str,
        help="Path to the tokenizer (for sentencepiece) or name (for tiktoken). Only needed if data is in .txt format.",
    )
    parser.add_argument(
        "--tokenizer_type",
        type=str,
        default="default",
        choices=["default", "tiktoken"],
        help="Type of tokenizer to use (default: sentencepiece). Only needed if data is in .txt format.",
    )
    parser.add_argument(
        "--train_data",
        default="./toy_data/tiny_sp_train.txt",
        type=str,
        help="Path to the training data (.txt, .pt, or .bin)",
    )
    parser.add_argument(
        "--eval_data",
        default="./toy_data/tiny_sp_test.txt",
        type=str,
        help="Path to the evaluation data (.txt, .pt, or .bin)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of packed passes over the training corpus (default: 100 when --max_steps/--max_tokens are omitted)",
    )
    parser.add_argument(
        "--sampling_policy",
        choices=SAMPLING_POLICIES,
        default="packed",
        help="Training window sampling policy: non-overlapping packed blocks or random starts (default: packed)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Optional optimizer-step budget; stops cleanly once reached",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Optional processed target-token budget; stops cleanly without exceeding this budget",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling/shuffling (default: 42)")
    parser.add_argument(
        "--embed_dim",
        type=int,
        default=model_config.embed_dim,
        help=f"Embedding dimension (default: {model_config.embed_dim})",
    )
    parser.add_argument(
        "--tgt_vocab_size",
        type=int,
        default=model_config.tgt_vocab_size,
        help=f"Target vocabulary size (default: {model_config.tgt_vocab_size})",
    )
    parser.add_argument(
        "--seq_len", type=int, default=model_config.seq_len, help=f"Sequence length (default: {model_config.seq_len})"
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=model_config.num_layers,
        help=f"Number of layers (default: {model_config.num_layers})",
    )
    parser.add_argument(
        "--expansion_factor",
        type=int,
        default=model_config.expansion_factor,
        help=f"Expansion factor (default: {model_config.expansion_factor})",
    )
    parser.add_argument(
        "--n_heads",
        type=int,
        default=model_config.n_heads,
        help=f"Number of attention heads (default: {model_config.n_heads})",
    )
    parser.add_argument("--experiment_name", type=str, help="Name of the experiment")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=dataset_config.batch_size,
        help=f"Batch size for training (default: {dataset_config.batch_size})",
    )
    parser.add_argument(
        "--shuffle",
        type=bool,
        default=dataset_config.shuffle,
        help=f"Shuffle the dataset (default: {dataset_config.shuffle})",
    )
    parser.add_argument(
        "--eval_interval", type=int, default=500, help="Interval for evaluation during training (default: 500 steps)"
    )
    parser.add_argument(
        "--use_pretokenized",
        action="store_true",
        help="Flag to indicate input files are already tokenized; --tokenizer is still required for compatibility checks",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.01, help="Weight decay for AdamW optimizer (default: 0.01)"
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=5,
        help="Number of evaluations with no improvement before early stopping (default: 5)",
    )
    parser.add_argument(
        "--dropout_rate",
        type=float,
        default=model_config.dropout_rate,
        help=f"Dropout rate for the model (default: {model_config.dropout_rate})",
    )
    parser.add_argument(
        "--pos_encoding_type",
        choices=POS_ENCODING_TYPES,
        default=model_config.pos_encoding_type,
        help=f"Positional encoding (default: {model_config.pos_encoding_type})",
    )
    parser.add_argument("--device", default="cuda", help=DEVICE_HELP)

    args = parser.parse_args()
    epochs = args.epochs
    if epochs is None and args.max_steps is None and args.max_tokens is None and args.sampling_policy == "packed":
        epochs = 100

    main(
        args.tokenizer,
        args.train_data,
        args.eval_data,
        epochs,
        args.experiment_name,
        args.tokenizer_type,
        args.eval_interval,
        args.use_pretokenized,
        args.weight_decay,
        args.early_stopping_patience,
        args.dropout_rate,
        args.embed_dim,
        args.tgt_vocab_size,
        args.seq_len,
        args.num_layers,
        args.expansion_factor,
        args.n_heads,
        args.batch_size,
        args.shuffle,
        pos_encoding_type=args.pos_encoding_type,
        device=args.device,
        sampling_policy=args.sampling_policy,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

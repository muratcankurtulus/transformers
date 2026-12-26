# GPT and Transformer Models

This project implements GPT and Transformer models from scratch using PyTorch, including custom tokenization, model architecture, training, and generation.

## Features

- Configurable GPT model with customizable parameters
- Custom BPE tokenizer with streaming training and fast encoding
- Memory-mapped `.bin` format for efficient large-scale training
- Support for Rotary Position Embeddings (RoPE)
- Efficient dataset management with minimal RAM overhead
- Text generation capabilities

## Requirements

- Python 3.10+
- Dependencies:
  - torch
  - numpy
  - pydantic
  - joblib
  - regex
  - tqdm
  - tiktoken (optional)

Attention uses PyTorch's built-in `torch.nn.functional.scaled_dot_product_attention` (SDPA); no external `flash-attn` package is required.

## Quick Start (Recommended Pipeline)

For an RTX 2070 Super (8 GB) and a 1–2 day training budget, follow the complete
[FineWeb-Edu preparation, benchmark, training, resume, and inference workflow](TRAINING_2070_SUPER.md).
It uses `src/train_budget.py` for packed blocks and FP16 rather than overlapping training windows.

The recommended workflow for training on your own data:

### 1. Prepare your corpus

Create a text file with your training data (one document per line is ideal but not required).

### 2. Train a tokenizer (on a sample)

Train on a bounded sample to avoid memory issues:

```bash
python src/tokenization.py \
    --train ./data/train.txt \
    --vocab_size 8000 \
    --output_dir ./artifacts/tokenizer \
    --max_bytes 50000000  # ~50MB sample
```

Options:

- `--max_bytes`: Limit training data by bytes (recommended for large files)
- `--max_lines`: Limit training data by line count

The custom tokenizer keeps bytes at IDs 0–255, reserves IDs 256–259 for PAD/UNK/BOS/EOS,
and starts BPE merges at 260. The minimum vocabulary size is 260. Training prints the actual
vocabulary size; use that value for `--tgt_vocab_size` in training and generation, since a small
corpus may produce fewer merges than requested.

Tokenizers saved with the old overlapping byte/special IDs are incompatible. Retrain the tokenizer
in a new directory, regenerate **both training and evaluation token data from the original text**,
and train new checkpoints. The old IDs 0–3 are ambiguous, so no automatic migration is provided.
New tokenizer directories include `metadata.json`; unversioned tokenizers are rejected.

### 3. Pretokenize to .bin format (streaming)

Convert text to memory-mappable binary format:

```bash
python src/pretokenize.py file ./data/train.txt \
    --tokenizer ./artifacts/tokenizer \
    --format bin

python src/pretokenize.py file ./data/eval.txt \
    --tokenizer ./artifacts/tokenizer \
    --format bin
```

This creates `train.bin` and `eval.bin` files that can be memory-mapped during training.
Custom-tokenizer `.bin` and `.pt` outputs also have a `.tokenizer.json` identity file
(for example, `train.bin.tokenizer.json`); keep it beside the data. Training requires the
matching tokenizer even with `--use_pretokenized`, and rejects missing or mismatched identities.

To inspect a .bin file:

```bash
python src/pretokenize.py info ./data/train.bin
```

### 4. Train the model

```bash
python src/train_gpt.py \
    --tokenizer ./artifacts/tokenizer \
    --train_data ./data/train.bin \
    --eval_data ./data/eval.bin \
    --experiment_name my_gpt \
    --sampling_policy packed \
    --max_tokens 1000000 \
    --embed_dim 384 \
    --tgt_vocab_size 8000 \
    --seq_len 256 \
    --num_layers 6 \
    --n_heads 6
```

`train_gpt.py` packs training and validation tokens into contiguous non-overlapping blocks
(`stride == seq_len`, with only the 1-token boundary shift needed for next-token targets) so one
pass covers each packed target once rather than repeating interior tokens ~`seq_len` times. Use
`--max_tokens` or `--max_steps` to cap training by a defined budget, or `--sampling_policy random`
with `--max_tokens`/`--max_steps` for uniform random start positions. Logs report processed target
tokens separately from unique corpus target tokens seen, and validation scores every covered
non-overlapping target token once (excluding only the `< seq_len` trailing remainder).

### 5. Generate text

Custom-tokenizer checkpoints from `train_gpt.py` and `train_budget.py` contain weights, tokenizer
identity, and the model configuration, so `generate.py` rebuilds the architecture without flags.
Generation rejects bare state dictionaries and checkpoints from a different tokenizer. Use the same
tokenizer directory that produced the training data.

```bash
python src/generate.py \
    --prompt "Once upon a time" \
    --model_path ./my_gpt_best.pth \
    --tokenizer_path ./artifacts/tokenizer \
    --max_new_tokens 200
```

- `--max_new_tokens` bounds the continuation (`--length` is an alias). Architecture flags such as
  `--embed_dim` only override the saved configuration, and are required solely for checkpoints saved
  before configurations were recorded.
- Context limit: each step sees at most the last `--seq_len` tokens (default: the trained context), so
  long continuations slide the window rather than fail. A window longer than the trained context is
  rejected.
- Special tokens are never generated by default. `--stop_at_eos` allows `<EOS>` and stops when it is
  produced; it only helps models trained on data that contains `<EOS>`.

`GPT.generate` and `Transformer.generate` accept a single prompt or an equal-length batch and take
`max_new_tokens` and `eos_token_id`. Each sequence stops independently at EOS, and finished rows are
padded with EOS. Encoder–decoder generation encodes the source once, feeds the decoder the full target
history, and rejects sources longer than `seq_len` or requests whose decoder history (target start plus
`max_new_tokens`, minus the final token that is never fed back) would exceed `seq_len`. Empty prompts,
ragged batches, non-integer or out-of-vocabulary IDs, and invalid sampling settings raise
`ValueError`/`TypeError` before any computation.

### Positional encoding and devices

`train_gpt.py`, `train_budget.py`, and `generate.py` accept:

- `--pos_encoding_type rotary|sinusoidal` (default `rotary`). Rotary rotates self-attention queries and keys only;
  sinusoidal adds the absolute table to the embeddings and never rotates. Cross-attention is never rotated.
  `train_budget.py` saves the choice in the checkpoint config, so `generate.py` restores it automatically;
  older checkpoints without it load as rotary.
- `--device cpu|cuda|cuda:N` (default `cuda`). Bare `cuda` uses `LOCAL_RANK` when launched by `torchrun`, otherwise
  GPU 0. CUDA is only queried when a device is selected, never at import time.

## Common Crawl Pipeline

For training on web-scale data from Common Crawl:

```bash
# 1. Download WET files (pre-extracted text)
cd data_prep
head -n 10 wet.paths | sed 's#^#https://data.commoncrawl.org/#' > wet_urls.txt
wget -c -i wet_urls.txt -P ./wet

# 2. Extract and filter English text
python exp_cc.py  # Outputs my_corpus_en.txt

# 3. Shuffle and split
shuf my_corpus_en.txt > corpus.shuf.txt
python -c "
from pathlib import Path
lines = Path('corpus.shuf.txt').read_text().splitlines(True)
n = int(len(lines) * 0.99)
Path('train.txt').write_text(''.join(lines[:n]))
Path('eval.txt').write_text(''.join(lines[n:]))
"

# 4. Train tokenizer on sample, pretokenize, and train model
# (follow steps 2-5 from Quick Start above)
```

## File Formats

| Format  | Extension | Description                    | Use Case                           |
| ------- | --------- | ------------------------------ | ---------------------------------- |
| Text    | `.txt`    | Raw text, tokenized on-the-fly | Small datasets, testing            |
| PyTorch | `.pt`     | Torch tensor                   | Legacy, moderate datasets          |
| Binary  | `.bin`    | Memory-mapped uint16/uint32    | **Recommended** for large datasets |

The `.bin` format includes a header with magic bytes, dtype info, and token count, followed by raw token data. This allows memory-mapping for O(1) RAM overhead regardless of dataset size.

## Model Configuration

| Parameter          | Description                  | Default |
| ------------------ | ---------------------------- | ------- |
| `embed_dim`        | Embedding dimension          | `384`   |
| `tgt_vocab_size`   | Target vocabulary size       | `384`   |
| `seq_len`          | Sequence length              | `256`   |
| `num_layers`       | Number of transformer layers | `6`     |
| `expansion_factor` | Feedforward expansion factor | `4`     |
| `n_heads`          | Number of attention heads    | `6`     |

## Dataset Configuration

| Parameter    | Description         | Default |
| ------------ | ------------------- | ------- |
| `batch_size` | Batch size          | `64`    |
| `shuffle`    | Shuffle the dataset | `True`  |

## Benchmarking

To measure tokenization throughput:

```bash
python src/benchmark.py \
    --input ./data/sample.txt \
    --tokenizer ./artifacts/tokenizer \
    --iterations 3
```

This reports tokens/second and peak RAM usage.

To verify PyTorch SDPA backend dispatch and benchmark attention against a manual reference:

```bash
PYTHONPATH=src python src/attention_benchmark.py \
    --device cpu \
    --dtype fp32 \
    --batch_size 8 --n_heads 6 --seq_len 256 --head_dim 64
```

On an RTX 2070 Super (or other CUDA GPU), pass `--device cuda --dtype fp16` to verify CUDA fused-kernel dispatch (`EFFICIENT_ATTENTION` on Turing SM75, `FLASH_ATTENTION` / `CUDNN_ATTENTION` on SM80+), throughput, and peak allocated VRAM.

## Architecture Notes

### Attention and SDPA Fallback Behavior

- `MultiHeadAttention` calls PyTorch native `F.scaled_dot_product_attention` (no external `flash-attn` install).
- Mask semantics: the repository's public API uses boolean masks where `True` marks blocked positions; `MultiHeadAttention` inverts them to SDPA's `True = allowed` convention.
- Implicit causality: ordinary square GPT training, evaluation, and generation (`train_gpt.py`, `train_budget.py`, `GPT.generate`) and `Transformer.forward` leave `mask=None`, dispatching SDPA with `is_causal=True` and `attn_mask=None` without materializing an `O(seq_len^2)` mask. If a caller passes both a boolean `mask` (such as a key-padding mask) and `is_causal=True`, `MultiHeadAttention` combines both into one boolean mask before calling SDPA.
- Dropout: `dropout_p=self.do_0.p` during training and `0.0` during evaluation.

Supported SDPA backends and fallback rules:

| Target / Condition                                          | Expected SDPA Backend                      | Fallback Triggers                                                                         |
| ----------------------------------------------------------- | ------------------------------------------ | ----------------------------------------------------------------------------------------- |
| CUDA SM80+ (Ampere/Ada/Hopper), FP16/BF16, `attn_mask=None` | `FLASH_ATTENTION` / `CUDNN_ATTENTION`      | Explicit mask or FP32 typically falls back to `EFFICIENT_ATTENTION`, then `MATH`          |
| CUDA SM75 (RTX 2070 Super / Turing), FP16, `attn_mask=None` | `EFFICIENT_ATTENTION` (memory-efficient)   | FlashAttention is unsupported on SM75; falls back to `MATH` if mask/stride is unsupported |
| CPU (PyTorch 2.5+), FP32/BF16/FP16 (`dropout_p=0`)          | `cpu_flash` (`_flash_attention_for_cpu`)   | Unsupported dtype/shape or non-zero dropout falls back to `MATH`                          |
| Apple Silicon MPS (PyTorch 2.5+), FP16/FP32                 | `mps_math` (inference) / `math` (training) | PyTorch 2.5 MPS training SDPA uses math fallback (`O(S^2)` scores)                        |

Recorded Mac measurements (Python 3.12.8, PyTorch 2.5.1, `B=8, H=6, D=64`, forward + backward; CUDA / RTX 2070 Super numbers remain pending GPU execution under TFS-20):

- CPU FP32, `S=256`: manual `7.36 ms` (`278.2k tok/s`) vs SDPA implicit causal `5.40 ms` (`379.5k tok/s`, backend `cpu_flash`, max diff `7.15e-07`).
- CPU FP32, `S=512`: manual `29.71 ms` (`137.9k tok/s`) vs SDPA implicit causal `19.11 ms` (`214.3k tok/s`, backend `cpu_flash`, max diff `7.15e-07`).
- MPS FP16, `S=256`: manual `3.52 ms` (`582.5k tok/s`) vs SDPA implicit causal `4.52 ms` (`453.3k tok/s`, backend `math` in training / `mps_math` in inference, max diff `0.00e+00`).

### Tokenizer (BPE)

- Uses GPT-2 style pre-tokenization regex
- Word-frequency based training (Counter-weighted pairs)
- Ranked-merge encoding with LRU cache for fast inference
- Streaming training for bounded memory usage

### Dataset

- Memory-maps `.bin` files directly using `numpy.memmap` without copying the corpus into RAM
- Defaults to non-overlapping packed blocks (`stride == seq_len`, 1-token boundary overlap for next-token targets)
- Tracks processed target tokens separately from unique corpus target tokens seen
- Scores each covered validation target token once per evaluation pass

## License

Open-source under the MIT License.

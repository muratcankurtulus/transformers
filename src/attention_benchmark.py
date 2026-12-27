#!/usr/bin/env python3
"""Verify PyTorch SDPA backend dispatch and benchmark attention against a manual reference.

Measures selected backend, forward/backward latency, token throughput, peak memory,
and numerical agreement across manual reference attention, implicit causal SDPA, and
explicit boolean-masked SDPA. Supports cpu, mps, cuda, and cuda:N without querying
CUDA at import time.
"""

import argparse
import gc
import json
import math
import platform
import resource
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn.attention as nn_attention
import torch.nn.functional as F

from devices import DEVICE_HELP, resolve_device

DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

_BACKEND_CODE_NAMES = {member.value: name for name, member in nn_attention.SDPBackend.__members__.items()}


def resolve_benchmark_device(name: str) -> torch.device:
    """Resolve cpu, mps, cuda, or cuda:N lazily without touching CUDA at import time."""
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable on this machine; pass --device cpu or --device cuda.")
        return torch.device("mps")
    return resolve_device(name)


def manual_reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blocked_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Compute explicit scaled dot-product attention without calling F.scaled_dot_product_attention.

    Uses the repository's public boolean mask polarity (True = blocked) and performs score
    accumulation and softmax in FP32 so FP16/BF16 reference comparisons remain numerically stable.
    """
    if blocked_mask is not None and blocked_mask.dtype != torch.bool:
        raise TypeError("Attention mask must be boolean, with True marking blocked positions")
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale

    combined_blocked = blocked_mask
    if is_causal:
        causal_blocked = torch.triu(
            torch.ones((q.size(-2), k.size(-2)), dtype=torch.bool, device=q.device),
            diagonal=1,
        )
        combined_blocked = causal_blocked if combined_blocked is None else (combined_blocked | causal_blocked)

    if combined_blocked is not None:
        scores = scores.masked_fill(combined_blocked, float("-inf"))

    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=q.dtype)
    if dropout_p > 0.0:
        weights = F.dropout(weights, p=dropout_p, training=training)
    return torch.matmul(weights, v)


def _translate_mask_for_sdpa(
    q_len: int,
    k_len: int,
    device: torch.device,
    blocked_mask: torch.Tensor | None,
    is_causal: bool,
) -> tuple[torch.Tensor | None, bool]:
    """Translate public True=blocked masks into SDPA's True=allowed convention."""
    if blocked_mask is not None and blocked_mask.dtype != torch.bool:
        raise TypeError("Attention mask must be boolean, with True marking blocked positions")
    if blocked_mask is not None and is_causal:
        causal_blocked = torch.triu(torch.ones((q_len, k_len), dtype=torch.bool, device=device), diagonal=1)
        return ~(blocked_mask | causal_blocked), False
    return (None if blocked_mask is None else ~blocked_mask), is_causal


def _classify_sdpa_ops(op_names: list[str]) -> str:
    """Map profiled ATen SDPA op names to a concise backend identifier."""
    joined = " ".join(op_names)
    if "_scaled_dot_product_flash_attention_for_cpu" in joined:
        return "cpu_flash"
    if "_scaled_dot_product_flash_attention" in joined:
        return "flash"
    if "_scaled_dot_product_efficient_attention" in joined:
        return "efficient"
    if "_scaled_dot_product_cudnn_attention" in joined:
        return "cudnn"
    if "_scaled_dot_product_attention_math_for_mps" in joined:
        return "mps_math"
    if "_scaled_dot_product_attention_math" in joined:
        return "math"
    return "unknown"


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _process_max_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024 * 1024)
    return usage.ru_maxrss / 1024


def inspect_sdpa_dispatch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blocked_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    backward: bool = False,
) -> dict:
    """Inspect SDPA backend eligibility and the ATen kernel actually dispatched for Q/K/V."""
    allowed_mask, sdpa_is_causal = _translate_mask_for_sdpa(q.size(-2), k.size(-2), q.device, blocked_mask, is_causal)
    q_in = q.detach().requires_grad_(backward)
    k_in = k.detach().requires_grad_(backward)
    v_in = v.detach().requires_grad_(backward)
    params = nn_attention.SDPAParams(q_in, k_in, v_in, allowed_mask, dropout_p, sdpa_is_causal, False)

    cuda_eligibility: dict[str, bool] = {}
    fallback_reasons: dict[str, list[str]] = {}
    checks = [
        ("flash", "can_use_flash_attention"),
        ("efficient", "can_use_efficient_attention"),
        ("cudnn", "can_use_cudnn_attention"),
    ]
    for name, attr in checks:
        check_fn = getattr(nn_attention, attr, None) or getattr(torch.backends.cuda, attr, None)
        if check_fn is None:
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                cuda_eligibility[name] = bool(check_fn(params, debug=True))
            except (RuntimeError, NotImplementedError) as exc:
                cuda_eligibility[name] = False
                fallback_reasons[name] = [str(exc)]
                continue
        reasons = [str(item.message) for item in caught]
        if reasons:
            fallback_reasons[name] = reasons

    fused_choice: str | None = None
    if hasattr(torch, "_fused_sdp_choice"):
        try:
            code = int(torch._fused_sdp_choice(q_in, k_in, v_in, allowed_mask, dropout_p, sdpa_is_causal))
            fused_choice = _BACKEND_CODE_NAMES.get(code, f"UNKNOWN({code})")
        except (NotImplementedError, RuntimeError):
            fused_choice = None

    activities = [torch.profiler.ProfilerActivity.CPU]
    if q.device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(activities=activities) as prof:
        out = F.scaled_dot_product_attention(
            q_in,
            k_in,
            v_in,
            attn_mask=allowed_mask,
            dropout_p=dropout_p,
            is_causal=sdpa_is_causal,
        )
        if backward:
            out.float().sum().backward()
        _synchronize(q.device)

    profiled_ops = sorted(
        {event.key for event in prof.key_averages() if "attention" in event.key or "sdp" in event.key}
    )
    return {
        "device": str(q.device),
        "dtype": str(q.dtype),
        "q_shape": list(q.shape),
        "k_shape": list(k.shape),
        "has_mask": blocked_mask is not None,
        "is_causal": is_causal,
        "dropout_p": dropout_p,
        "backward": backward,
        "cuda_eligible_backends": cuda_eligibility,
        "fallback_reasons": fallback_reasons,
        "fused_sdp_choice": fused_choice,
        "profiled_ops": profiled_ops,
        "selected_backend": _classify_sdpa_ops(profiled_ops),
    }


def _collect_environment(device: torch.device) -> dict:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "platform": platform.platform(),
        "device": str(device),
    }
    if device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(device)
        info["compute_capability"] = ".".join(str(x) for x in torch.cuda.get_device_capability(device))
        info["total_vram_gb"] = round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2)
    return info


def _time_attention_mode(
    fn,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    warmup: int,
    iterations: int,
    backward: bool,
) -> dict:
    device = q.device
    tokens_per_step = q.size(0) * q.size(2)

    def run_once():
        if backward:
            q_in = q.detach().requires_grad_(True)
            k_in = k.detach().requires_grad_(True)
            v_in = v.detach().requires_grad_(True)
            out = fn(q_in, k_in, v_in)
            out.float().sum().backward()
            return out
        with torch.no_grad():
            return fn(q, k, v)

    for _ in range(warmup):
        run_once()
    _synchronize(device)

    gc.collect()
    peak_allocated_mb: float | None = None
    peak_reserved_mb: float | None = None
    mps_peak_allocated_mb: float | None = None

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for _ in range(iterations):
            run_once()
        end_event.record()
        torch.cuda.synchronize(device)
        elapsed_ms = start_event.elapsed_time(end_event)
        peak_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
    else:
        started = time.perf_counter()
        for _ in range(iterations):
            run_once()
        _synchronize(device)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            mps_peak_allocated_mb = torch.mps.current_allocated_memory() / (1024**2)

    avg_ms = elapsed_ms / iterations
    tokens_per_second = tokens_per_step / (avg_ms / 1000.0)
    result = {
        "avg_ms": round(avg_ms, 4),
        "tokens_per_second": round(tokens_per_second, 1),
        "process_max_rss_mb": round(_process_max_rss_mb(), 2),
    }
    if peak_allocated_mb is not None:
        result["peak_allocated_mb"] = round(peak_allocated_mb, 2)
    if peak_reserved_mb is not None:
        result["peak_reserved_mb"] = round(peak_reserved_mb, 2)
    if mps_peak_allocated_mb is not None:
        result["mps_post_step_allocated_mb"] = round(mps_peak_allocated_mb, 2)
    return result


def benchmark_attention(
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 8,
    n_heads: int = 6,
    seq_len: int = 256,
    head_dim: int = 64,
    warmup: int = 5,
    iterations: int = 20,
    backward: bool = True,
    seed: int = 0,
) -> dict:
    """Benchmark manual reference attention vs implicit and explicit-mask SDPA."""
    if min(batch_size, n_heads, seq_len, head_dim, iterations) <= 0 or warmup < 0:
        raise ValueError("Shapes and iterations must be positive, and warmup must be non-negative")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((batch_size, n_heads, seq_len, head_dim), generator=generator).to(device=device, dtype=dtype)
    k = torch.randn((batch_size, n_heads, seq_len, head_dim), generator=generator).to(device=device, dtype=dtype)
    v = torch.randn((batch_size, n_heads, seq_len, head_dim), generator=generator).to(device=device, dtype=dtype)

    causal_blocked = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
    causal_allowed = ~causal_blocked

    with torch.no_grad():
        ref_out = manual_reference_attention(q, k, v, is_causal=True)
        sdpa_implicit_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        sdpa_explicit_out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_allowed, is_causal=False)
        _synchronize(device)

    implicit_diff = (sdpa_implicit_out.float() - ref_out.float()).abs().max().item()
    explicit_diff = (sdpa_explicit_out.float() - ref_out.float()).abs().max().item()
    del ref_out, sdpa_implicit_out, sdpa_explicit_out

    manual_metrics = _time_attention_mode(
        lambda qi, ki, vi: manual_reference_attention(qi, ki, vi, is_causal=True),
        q,
        k,
        v,
        warmup=warmup,
        iterations=iterations,
        backward=backward,
    )
    sdpa_implicit_metrics = _time_attention_mode(
        lambda qi, ki, vi: F.scaled_dot_product_attention(qi, ki, vi, is_causal=True),
        q,
        k,
        v,
        warmup=warmup,
        iterations=iterations,
        backward=backward,
    )
    sdpa_explicit_metrics = _time_attention_mode(
        lambda qi, ki, vi: F.scaled_dot_product_attention(qi, ki, vi, attn_mask=causal_allowed, is_causal=False),
        q,
        k,
        v,
        warmup=warmup,
        iterations=iterations,
        backward=backward,
    )

    sdpa_implicit_metrics["max_abs_diff_vs_manual"] = implicit_diff
    sdpa_explicit_metrics["max_abs_diff_vs_manual"] = explicit_diff
    sdpa_implicit_metrics["dispatch"] = inspect_sdpa_dispatch(
        q, k, v, blocked_mask=None, is_causal=True, backward=backward
    )
    sdpa_explicit_metrics["dispatch"] = inspect_sdpa_dispatch(
        q, k, v, blocked_mask=causal_blocked, is_causal=False, backward=backward
    )

    score_matrix_mb = (batch_size * n_heads * seq_len * seq_len * torch.tensor([], dtype=dtype).element_size()) / (
        1024**2
    )
    return {
        "environment": _collect_environment(device),
        "config": {
            "batch_size": batch_size,
            "n_heads": n_heads,
            "seq_len": seq_len,
            "head_dim": head_dim,
            "dtype": str(dtype),
            "backward": backward,
            "warmup": warmup,
            "iterations": iterations,
            "single_score_matrix_mb": round(score_matrix_mb, 2),
        },
        "modes": {
            "manual_reference": manual_metrics,
            "sdpa_implicit_causal": sdpa_implicit_metrics,
            "sdpa_explicit_mask": sdpa_explicit_metrics,
        },
    }


def _format_report(report: dict) -> str:
    env = report["environment"]
    cfg = report["config"]
    modes = report["modes"]
    device_detail = (
        f" ({env['device_name']}, sm_{env['compute_capability'].replace('.', '')})" if "device_name" in env else ""
    )
    lines = [
        f"Environment: python={env['python']} torch={env['torch']} device={env['device']}{device_detail}",
        f"Shape: B={cfg['batch_size']}, H={cfg['n_heads']}, S={cfg['seq_len']}, D={cfg['head_dim']} | "
        f"dtype={cfg['dtype']} | backward={cfg['backward']} | "
        f"1 score matrix={cfg['single_score_matrix_mb']:.2f} MiB",
        "",
        f"{'Mode':<22} {'Backend':<12} {'Avg (ms)':>10} {'Tokens/s':>12} {'Peak Mem (MB)':>15} {'Max Diff':>12}",
        "-" * 87,
    ]
    for name in ("manual_reference", "sdpa_implicit_causal", "sdpa_explicit_mask"):
        entry = modes[name]
        backend = entry.get("dispatch", {}).get("selected_backend", "manual")
        if "peak_allocated_mb" in entry:
            mem_str = f"{entry['peak_allocated_mb']:.2f} (CUDA)"
        elif "mps_post_step_allocated_mb" in entry:
            mem_str = f"{entry['mps_post_step_allocated_mb']:.2f} (MPS*)"
        else:
            mem_str = f"{entry['process_max_rss_mb']:.1f} (RSS)"
        diff = entry.get("max_abs_diff_vs_manual")
        diff_str = f"{diff:.2e}" if diff is not None else "-"
        lines.append(
            f"{name:<22} {backend:<12} {entry['avg_ms']:>10.3f} "
            f"{entry['tokens_per_second']:>12,.1f} {mem_str:>15} {diff_str:>12}"
        )

    if any("mps_post_step_allocated_mb" in modes[m] for m in modes):
        lines.append(
            "Note: (MPS*) is post-step torch.mps.current_allocated_memory(); "
            "MPS lacks an intra-step peak allocator counter."
        )
    elif not any("peak_allocated_mb" in modes[m] for m in modes):
        lines.append("Note: (RSS) is cumulative process high-water RSS, not isolated per-mode attention memory.")

    for name in ("sdpa_implicit_causal", "sdpa_explicit_mask"):
        dispatch = modes[name]["dispatch"]
        lines.append("")
        lines.append(
            f"[{name}] selected={dispatch['selected_backend']} "
            f"fused_choice={dispatch['fused_sdp_choice']} "
            f"cuda_eligible={dispatch['cuda_eligible_backends']}"
        )
        lines.append(f"  profiled_ops: {dispatch['profiled_ops']}")
        if dispatch["fallback_reasons"]:
            for backend_name, reasons in dispatch["fallback_reasons"].items():
                lines.append(f"  fallback({backend_name}): {'; '.join(reasons)}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help=f"{DEVICE_HELP}, or mps")
    parser.add_argument("--dtype", choices=tuple(DTYPE_MAP), default="fp32")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=6)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--head_dim", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--forward_only", action="store_true", help="Benchmark forward pass only (skip backward)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="Optional path to write JSON benchmark report")
    args = parser.parse_args()

    device = resolve_benchmark_device(args.device)
    dtype = DTYPE_MAP[args.dtype]
    report = benchmark_attention(
        device=device,
        dtype=dtype,
        batch_size=args.batch_size,
        n_heads=args.n_heads,
        seq_len=args.seq_len,
        head_dim=args.head_dim,
        warmup=args.warmup,
        iterations=args.iterations,
        backward=not args.forward_only,
        seed=args.seed,
    )
    print(_format_report(report))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

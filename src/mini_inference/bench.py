"""Time generate() against generate_cached(). Needs a checkpoint from train.

python tasks.py bench
"""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import psutil
import torch

from .cache import KVCache
from .data import load_text
from .generate import generate, generate_cached
from .train import load_checkpoint


def timed(fn, device: str) -> float:
    """GPU work is queued, so wait for it to finish before each clock read."""
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def summary(xs: list[float]) -> dict:
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prompt-len", type=int, default=32)
    p.add_argument("--lengths", type=int, nargs="+", default=[32, 128, 256])
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--cpus", help="pin to logical CPUs first-last, for example 0-11")
    a = p.parse_args()
    if a.cpus:
        # On a hybrid CPU, Windows may move us to slow efficiency cores, which
        # doubled the time per token here, even on the GPU.
        first, last = map(int, a.cpus.split("-"))
        psutil.Process().cpu_affinity(list(range(first, last + 1)))
        torch.set_num_threads((last - first + 1) // 2)  # one per physical core

    model, tok = load_checkpoint(a.device)
    prompt = tok.encode(load_text()[: a.prompt_len])[None].repeat(a.batch, 1).to(a.device)
    fns = {"uncached": generate, "cached": generate_cached}

    rows = []
    for n in a.lengths:
        for fn in fns.values():  # warm-up at this length, not recorded
            fn(model, prompt, n)
        times = {name: [] for name in fns}
        for _ in range(a.trials):  # alternate, so slow drift affects both equally
            for name, fn in fns.items():
                times[name].append(timed(lambda fn=fn, n=n: fn(model, prompt, n), a.device))
        row = {"new_tokens": n}
        for name, ts in times.items():
            row[name] = summary([a.batch * n / t for t in ts])
        row["speedup"] = row["cached"]["median"] / row["uncached"]["median"]
        rows.append(row)
        c, u = row["cached"], row["uncached"]
        print(
            f"{n:>4} tokens | uncached {u['median']:7.1f} tok/s ({u['min']:.1f}-{u['max']:.1f})"
            f" | cached {c['median']:7.1f} tok/s ({c['min']:.1f}-{c['max']:.1f})"
            f" | {row['speedup']:.2f}x"
        )

    # Time to first token = prefill. The rest of the run, per token, is decode.
    P = model.cfg.max_len // 2
    long_prompt = tok.encode(load_text()[:P])[None].repeat(a.batch, 1).to(a.device)
    generate_cached(model, long_prompt, 65)
    first, per_token = [], []
    for _ in range(a.trials):
        t1 = timed(lambda: generate_cached(model, long_prompt, 1), a.device)
        t65 = timed(lambda: generate_cached(model, long_prompt, 65), a.device)
        first.append(1000 * t1)
        per_token.append(1000 * (t65 - t1) / 64)
    print(f"prompt {P}: first token {statistics.median(first):.2f} ms, "
          f"then {statistics.median(per_token):.2f} ms per token")

    cache_bytes = KVCache(model.cfg, batch=a.batch).nbytes
    print(f"cache size for batch {a.batch}: {cache_bytes / 2**20:.1f} MiB")
    gpu = torch.cuda.get_device_name() if a.device == "cuda" else None
    out = Path(__file__).resolve().parents[2] / "results" / f"bench_{a.device}_b{a.batch}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "device": gpu or platform.processor(), "torch": torch.__version__,
        "dtype": "float32", "batch": a.batch, "cpus": a.cpus, "trials": a.trials,
        "prompt_len": a.prompt_len,
        "tokens_per_second": rows,
        "long_prompt_len": P, "first_token_ms": summary(first), "per_token_ms": summary(per_token),
        "cache_bytes": cache_bytes,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

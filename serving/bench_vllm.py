"""Measure batching, prefix caching and speculative decoding in vLLM.

Run inside Linux, in an environment with `vllm[bench]` installed:
    python serving/bench_vllm.py batching prefix speculative

Each setting runs 3 times. Every run uses new prompts, so a repeat cannot look fast
by reusing prompts the server has already cached. Raw values go to results/vllm.json.
"""

import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "vllm.json"
MODEL = "Qwen/Qwen3-0.6B"
VLLM = str(Path(sys.executable).parent / "vllm")
URL = "http://127.0.0.1:8000"
BASE = ["--max-model-len", "2048", "--max-num-seqs", "16"]
TRIALS = 3
KEEP = ["request_throughput", "output_throughput", "median_ttft_ms", "median_tpot_ms"]
NGRAM = {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}


class Server:
    def __init__(self, *flags: str):
        self.flags = [*BASE, *flags]

    def __enter__(self):
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        cmd = [VLLM, "serve", MODEL, *self.flags]
        print("starting:", " ".join(cmd[1:]), flush=True)
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(180):
            if self.proc.poll() is not None:
                break
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                return self
            except OSError:
                time.sleep(2)
        self.proc.kill()
        raise RuntimeError("server did not start:\n" + Path(self.log.name).read_text()[-3000:])

    def __exit__(self, *_):
        self.proc.terminate()
        self.proc.wait(60)
        time.sleep(3)  # let the GPU memory go


def counter(name: str) -> float:
    text = urllib.request.urlopen(URL + "/metrics", timeout=5).read().decode()
    return sum(float(v) for v in re.findall(rf"^{re.escape(name)}{{.*}} (\S+)$", text, re.M))


def client(*args: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [VLLM, "bench", "serve", "--model", MODEL, "--disable-tqdm", "--save-result"]
        cmd += ["--result-dir", tmp, "--result-filename", "r.json", *args]
        p = subprocess.run(cmd, capture_output=True, text=True)
        path = Path(tmp) / "r.json"
        if p.returncode or not path.exists():
            raise RuntimeError(p.stdout[-1500:] + p.stderr[-1500:])
        r = json.loads(path.read_text())
    if r.get("failed"):
        raise RuntimeError(f"{r['failed']} requests failed")
    return {k: r[k] for k in KEEP}


def repeat(label: str, run) -> dict:
    runs = [run(trial) for trial in range(TRIALS)]
    out = {
        k: {"median": statistics.median(r[k] for r in runs), "runs": [r[k] for r in runs]}
        for k in runs[0]
    }
    print(f"{label:34}", {k: round(v["median"], 2) for k, v in out.items()}, flush=True)
    return out


def batching() -> dict:
    counts = {1: 8, 2: 16, 4: 32, 8: 64, 16: 96, 32: 128}

    def run(c, trial):
        return client(
            "--dataset-name", "random", "--random-input-len", "256", "--random-output-len", "128",
            "--ignore-eos", "--num-prompts", str(counts[c]), "--max-concurrency", str(c),
            "--seed", str(1000 * c + trial),
        )  # fmt: skip

    with Server():
        run(8, 99)  # warm-up
        return {c: repeat(f"concurrency {c}", lambda t, c=c: run(c, t)) for c in counts}


def prefix() -> dict:
    def run(trial):
        hits, asked = "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"
        before = counter(hits), counter(asked)
        r = client(
            "--dataset-name", "prefix_repetition", "--num-prompts", "100",
            "--prefix-repetition-prefix-len", "512", "--prefix-repetition-suffix-len", "128",
            "--prefix-repetition-num-prefixes", "5", "--prefix-repetition-output-len", "128",
            "--ignore-eos", "--max-concurrency", "8", "--seed", str(5000 + trial),
        )  # fmt: skip
        queries = counter(asked) - before[1]
        r["prefix_hit_rate"] = (counter(hits) - before[0]) / queries if queries else 0.0
        return r

    out = {}
    for name, flags in [("on", []), ("off", ["--no-enable-prefix-caching"])]:
        with Server(*flags):
            run(99)
            out[name] = repeat(f"prefix caching {name}", run)
    return out


ASK = {
    # The answer repeats the input almost word for word.
    "light edit": 'Here is a text. Replace every "the" with "THE" and output the full text:\n\n',
    # The 0.6B model answers this in capitals throughout, so its answer has the same words
    # as the input but none of the same tokens.
    "capitals": "Copy this text exactly, but write every name in capital letters:\n\n",
}


def prompts(kind: str, trial: int) -> str:
    """12 prompts as JSON lines. The passages and topics differ for every trial."""
    rng = random.Random(f"{kind}{trial}")
    if kind in ASK:
        text = (ROOT / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
        starts = [rng.randrange(len(text) - 700) for _ in range(12)]
        items = [ASK[kind] + text[s : s + 600] for s in starts]
    else:
        who = ["a lighthouse keeper", "a retired pilot", "a baker", "a lost robot", "twin sisters"]
        where = ["in Lisbon", "on a night train", "in the desert", "at sea", "in a library"]
        what = ["who finds a letter", "who cannot sleep", "who hears music", "who has one day left"]
        items = [
            f"Write a story about {rng.choice(who)} {rng.choice(where)} {rng.choice(what)}. "
            f"Set it in the year {rng.randrange(1900, 2100)}."
            for _ in range(12)
        ]
    # /no_think turns off Qwen3's hidden reasoning, so we time the task itself.
    return "".join(json.dumps({"prompt": p + " /no_think"}) + "\n" for p in items)


def speculative() -> dict:
    drafted = "vllm:spec_decode_num_draft_tokens_total"
    accepted = "vllm:spec_decode_num_accepted_tokens_total"

    def run(kind, trial):
        before = counter(drafted), counter(accepted)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8") as f:
            f.write(prompts(kind, trial))
            f.flush()
            r = client(
                "--dataset-name", "custom", "--dataset-path", f.name, "--num-prompts", "12",
                "--custom-output-len", "256", "--max-concurrency", "1", "--temperature", "0",
            )  # fmt: skip
        n = counter(drafted) - before[0]
        r["acceptance_rate"] = (counter(accepted) - before[1]) / n if n else 0.0
        return r

    out = {}
    for name, flags in [("off", []), ("ngram", ["--speculative-config", json.dumps(NGRAM)])]:
        with Server(*flags):
            run("open-ended", 99)
            for kind in (*ASK, "open-ended"):
                label = f"{kind}, speculation {name}"
                out[label] = repeat(label, lambda t, k=kind: run(k, t))
    return out


if __name__ == "__main__":
    os.environ |= {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
    tests = {"batching": batching, "prefix": prefix, "speculative": speculative}
    for name in sys.argv[1:] or tests:
        result = tests[name]()
        saved = json.loads(OUT.read_text()) if OUT.exists() else {}
        saved |= {"model": MODEL, "server_flags": BASE, "trials": TRIALS, name: result}
        OUT.write_text(json.dumps(saved, indent=2) + "\n")

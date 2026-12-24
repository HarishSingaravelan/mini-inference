"""Short training run. Needs TODO 1 (attention) only.

python tasks.py train
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .data import CharTokenizer, get_batch, load_text
from .model import Decoder

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "checkpoints" / "shakespeare.pt"


@torch.no_grad()
def evaluate(model, data, batch, length, device, n=20) -> float:
    total = 0.0
    for _ in range(n):
        x, y = get_batch(data, batch, length, device)
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    return total / n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    a = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_text()
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)
    split = int(0.9 * len(ids))
    train, val = ids[:split], ids[split:]
    cfg = ModelConfig(vocab_size=len(tok.chars))
    model = Decoder(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    n_params = sum(t.numel() for t in model.parameters())
    print(f"{device}, {n_params:,} parameters, vocab {cfg.vocab_size}")

    t0 = time.perf_counter()
    for step in range(1, a.steps + 1):
        # Without warm-up the loss stalls near 2.45: the model only learns which
        # letter follows which, and attention never starts to help.
        for group in opt.param_groups:
            group["lr"] = a.lr * min(1.0, step / a.warmup)
        x, y = get_batch(train, a.batch, cfg.max_len, device)
        with torch.autocast(device, dtype=torch.bfloat16):  # about half the memory traffic
            logits = model(x)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"step {step}: train loss {loss.item():.3f}, {time.perf_counter() - t0:.0f}s")
    seconds = time.perf_counter() - t0
    val_loss = evaluate(model, val, a.batch, cfg.max_len, device)
    print(f"validation loss {val_loss:.3f}")

    CKPT.parent.mkdir(exist_ok=True)
    state = {"cfg": asdict(cfg), "chars": tok.chars, "model": model.state_dict()}
    torch.save(state, CKPT)
    out = ROOT / "results" / "train.json"
    out.parent.mkdir(exist_ok=True)
    record = {**vars(a), "parameters": n_params, "seconds": seconds, "val_loss": val_loss}
    out.write_text(json.dumps(record, indent=2) + "\n")


def load_checkpoint(device) -> tuple[Decoder, CharTokenizer]:
    state = torch.load(CKPT, map_location=device, weights_only=True)
    model = Decoder(ModelConfig(**state["cfg"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), CharTokenizer(state["chars"])


if __name__ == "__main__":
    main()

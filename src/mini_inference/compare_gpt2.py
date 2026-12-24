"""Compare our GPT-2 with the Hugging Face one. Downloads 548 MB the first time.

python tasks.py gpt2
"""

import copy
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer, GPT2LMHeadModel

from .generate import generate, generate_cached
from .gpt2 import from_hf, layer_differences

NAME = "openai-community/gpt2"
PROMPTS = [
    "The",
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "In a distributed system, a node can fail at any time, so " * 20,
]


@torch.inference_mode()
def max_diff(a, b, batches) -> float:
    return max((a(x).float() - b(x).logits.float()).abs().max().item() for x in batches)


def main() -> None:
    tok = AutoTokenizer.from_pretrained(NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batches = [tok(p, return_tensors="pt").input_ids.to(device) for p in PROMPTS]
    result = {"device": device, "prompt_tokens": [b.shape[1] for b in batches]}
    print("prompt lengths:", result["prompt_tokens"])

    hf32 = GPT2LMHeadModel.from_pretrained(NAME, torch_dtype=torch.float32).to(device).eval()
    mine32 = from_hf(hf32).to(device)
    hf16, mine16 = copy.deepcopy(hf32).half(), copy.deepcopy(mine32).half()
    with torch.inference_mode():
        size = max(hf32(b).logits.abs().max().item() for b in batches)
        own = max((mine16(b).float() - mine32(b)).abs().max().item() for b in batches)
        agree = [
            (m(b).argmax(-1) == h(b).logits.argmax(-1)).float().mean().item()
            for m, h in [(mine32, hf32), (mine16, hf16)]
            for b in batches
        ]
    result |= {
        "largest_logit": size,
        "max_diff_float32": max_diff(mine32, hf32, batches),
        "max_diff_float16": max_diff(mine16, hf16, batches),
        "max_diff_mine_float16_vs_mine_float32": own,
        "same_top_token_float32": min(agree[:4]),
        "same_top_token_float16": min(agree[4:]),
    }
    a, b = generate(mine32, batches[1], 20), generate_cached(mine32, batches[1], 20)
    theirs = hf32.generate(batches[1], max_new_tokens=20, do_sample=False, pad_token_id=50256)
    result["cached_equals_uncached"] = torch.equal(a, b)
    result["generation_equals_hf"] = torch.equal(b, theirs)
    result["sample"] = tok.decode(b[0])
    for k, v in result.items():
        print(f"{k}: {v}")

    # Fault-finding drill: plant one wrong detail in one block and locate it.
    broken = copy.deepcopy(mine32)
    broken.blocks[5].mlp[1] = nn.GELU()  # exact GELU where GPT-2 uses the tanh version
    good, bad = (layer_differences(m, hf32, batches[1]) for m in (mine32, broken))
    print("\nstage                 correct     planted bug (exact GELU in block 5)")
    for (name, g), (_, x) in zip(good, bad, strict=True):
        if name.startswith(("block 4", "block 5", "block 6")) or name in ("embeddings", "logits"):
            print(f"{name:20} {g:9.1e}   {x:9.1e}")
    result["planted_bug_max_diff"] = max_diff(broken, hf32, batches)
    result["planted_bug_first_stage"] = next(
        n for (n, g), (_, x) in zip(good, bad, strict=True) if x > 1e-5 and x > 10 * g
    )
    print("first bad stage:", result["planted_bug_first_stage"])
    out = Path(__file__).resolve().parents[2] / "results" / "gpt2.json"
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

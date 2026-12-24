"""Load GPT-2 weights into our own Decoder."""

import torch

from .config import ModelConfig
from .model import Decoder

# Hugging Face name -> our name, inside one block.
BLOCK = {
    "ln_1": "norm1",
    "attn.c_attn": "attn.qkv",
    "attn.c_proj": "attn.out",
    "ln_2": "norm2",
    "mlp.c_fc": "mlp.0",
    "mlp.c_proj": "mlp.2",
}


def from_hf(hf) -> Decoder:
    """hf is a transformers GPT2LMHeadModel. Returns a Decoder with the same weights."""
    c = hf.config
    cfg = ModelConfig(c.vocab_size, c.n_positions, c.n_layer, c.n_head, c.n_embd)
    src = hf.transformer.state_dict()
    dst = {
        "tok_emb.weight": src["wte.weight"],
        "head.weight": src["wte.weight"],  # tied
        "pos_emb.weight": src["wpe.weight"],
        "norm.weight": src["ln_f.weight"],
        "norm.bias": src["ln_f.bias"],
    }
    for i in range(c.n_layer):
        for theirs, ours in BLOCK.items():
            w = src[f"h.{i}.{theirs}.weight"]
            # GPT-2 stores its linear weights as (in, out); nn.Linear wants (out, in).
            dst[f"blocks.{i}.{ours}.weight"] = w.T if ".c_" in theirs else w
            dst[f"blocks.{i}.{ours}.bias"] = src[f"h.{i}.{theirs}.bias"]
    model = Decoder(cfg).to(hf.dtype)
    model.load_state_dict(dst)  # strict: fails on any missing or extra weight
    return model.eval()


@torch.inference_mode()
def layer_differences(mine: Decoder, hf, ids: torch.Tensor) -> list[tuple[str, float]]:
    """Largest relative difference after each stage, in order.

    When two models disagree, the first stage that jumps is where to look.
    """
    ours, theirs, hooks = {}, {}, []

    def save(store, name):
        def hook(_module, _args, out):
            store[name] = (out[0] if isinstance(out, tuple) else out).float()

        return hook

    # The input of block 0 is the embedding, so watch what goes in, then what comes out.
    def save_input(store):
        return lambda _module, args: store.__setitem__("embeddings", args[0].float())

    hooks.append(mine.blocks[0].register_forward_pre_hook(save_input(ours)))
    hooks.append(hf.transformer.h[0].register_forward_pre_hook(save_input(theirs)))
    for i, (a, b) in enumerate(zip(mine.blocks, hf.transformer.h, strict=True)):
        parts = [("attention", a.attn, b.attn), ("mlp", a.mlp, b.mlp), ("output", a, b)]
        for part, ours_mod, theirs_mod in parts:
            name = f"block {i} {part}"
            hooks.append(ours_mod.register_forward_hook(save(ours, name)))
            hooks.append(theirs_mod.register_forward_hook(save(theirs, name)))
    ours["logits"], theirs["logits"] = mine(ids).float(), hf(ids).logits.float()
    for h in hooks:
        h.remove()

    order = ["embeddings"]
    for i in range(len(mine.blocks)):
        order += [f"block {i} {part}" for part in ("attention", "mlp", "output")]
    order.append("logits")
    return [
        (n, ((ours[n] - theirs[n]).abs().max() / theirs[n].abs().max()).item()) for n in order
    ]

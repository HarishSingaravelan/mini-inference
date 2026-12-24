"""The weight mapping, on a tiny random GPT-2 so no download is needed."""

import pytest
import torch
from torch import nn

from mini_inference.gpt2 import from_hf, layer_differences

transformers = pytest.importorskip("transformers")


@pytest.fixture
def hf():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(
        vocab_size=50, n_positions=64, n_layer=3, n_head=4, n_embd=32,
        bos_token_id=0, eos_token_id=0,
    )
    return transformers.GPT2LMHeadModel(cfg).eval()


@torch.inference_mode()
def test_logits_match_hugging_face(hf, tokens):
    torch.testing.assert_close(from_hf(hf)(tokens), hf(tokens).logits, atol=1e-5, rtol=0)


def test_layer_differences_finds_the_broken_stage(hf, tokens):
    mine = from_hf(hf)
    assert all(d < 1e-5 for _, d in layer_differences(mine, hf, tokens))
    mine.blocks[1].mlp[1] = nn.ReLU()
    bad = [name for name, d in layer_differences(mine, hf, tokens) if d > 1e-3]
    assert bad[0] == "block 1 mlp"

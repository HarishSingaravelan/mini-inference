"""TODOs 3-5. The cache must change the speed and nothing else.

Logit tolerance: 1e-5 absolute, in float32 on the CPU.
"""

import pytest
import torch

from mini_inference.cache import KVCache
from mini_inference.generate import generate, generate_cached

ATOL = 1e-5


def run_in_chunks(model, ids, sizes):
    cache = KVCache(model.cfg, batch=ids.shape[0])
    return torch.cat([model(chunk, cache) for chunk in ids.split(sizes, dim=1)], dim=1)


@torch.inference_mode()
@pytest.mark.parametrize("prompt_len", [1, 17, 63])
def test_logits_match(model, tokens, prompt_len):
    """Prefill the prompt, then feed one token at a time up to max_len."""
    sizes = [prompt_len] + [1] * (model.cfg.max_len - prompt_len)
    torch.testing.assert_close(
        run_in_chunks(model, tokens, sizes), model(tokens), atol=ATOL, rtol=0
    )


@torch.inference_mode()
def test_logits_match_with_several_new_tokens_at_once(model, tokens):
    """Catches a causal mask that ignores the past length."""
    torch.testing.assert_close(
        run_in_chunks(model, tokens, [10, 7, 1, 46]), model(tokens), atol=ATOL, rtol=0
    )


@pytest.mark.parametrize("prompt_len, n_new", [(1, 63), (17, 20), (63, 1), (60, 4)])
def test_greedy_output_is_identical(model, tokens, prompt_len, n_new):
    prompt = tokens[:, :prompt_len]
    out = generate_cached(model, prompt, n_new)
    assert out.shape == (2, prompt_len + n_new)
    assert torch.equal(out, generate(model, prompt, n_new))


def test_decode_feeds_one_token_at_a_time(model, tokens):
    """Prefill sees the prompt once; every later call sees exactly one token."""
    seen = []
    hook = model.register_forward_pre_hook(lambda m, args: seen.append(args[0].shape[1]))
    generate_cached(model, tokens[:, :8], 5)
    hook.remove()
    assert seen == [8, 1, 1, 1, 1]


def test_too_long_is_rejected(model, tokens):
    with pytest.raises(ValueError):
        generate_cached(model, tokens[:, :60], 5)

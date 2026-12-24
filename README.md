# mini-inference

A small decoder-only transformer in PyTorch with a hand-written KV cache, built to understand how LLM inference works before using a real serving engine (vLLM).

It follows on from [Decoder-transformer-](https://github.com/HarishSingaravelan/Decoder-transformer-), a one-head model with no cache.

**Status: Milestone 1 in progress.** The attention and KV cache code is not written yet, so most tests fail for now.

## How it works

```mermaid
flowchart LR
    P[Prompt] -->|prefill: all tokens at once| M[Decoder]
    M -->|store keys and values| C[(KV cache)]
    M --> N[Next token]
    N -->|decode: one token at a time| M
    C -->|reuse the past| M
```

- `generate()` re-runs the whole sequence for every new token.
- `generate_cached()` runs the prompt once, then feeds one token at a time.

## Run it

Needs Python 3.11+ and PyTorch.

```
pip install -e ".[dev]"
python tasks.py test
python tasks.py train
python tasks.py bench
```

## How it is checked

- Attention is compared with PyTorch's own `nn.MultiheadAttention` using the same weights.
- Cached and uncached logits must agree within 1e-5 (float32, CPU), for prompts from 1 token up to one short of the maximum length.
- Greedy output must be identical with and without the cache.

## Results

Not measured yet. Numbers go here once the cache is written and `python tasks.py bench` has been run.

## Limits

- One laptop GPU, a 10.9M-parameter character-level model, and sequences of at most 512 tokens.
- Greedy decoding only, and every sequence in a batch must have the same prompt length.
- Not a production server.

## Data

[Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) (1.1 MB), from Andrej Karpathy's char-rnn repo. Shakespeare's text is in the public domain.

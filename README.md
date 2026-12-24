# mini-inference

How LLM inference works, from a KV cache written by hand to a real serving engine. It has four parts:

1. A small transformer in PyTorch with its own **KV cache**.
2. The same code running the real **GPT-2** weights, checked against Hugging Face.
3. **vLLM** benchmarks: batching, prefix caching and speculative decoding.
4. vLLM connected to a real application, [IncidentLens](https://github.com/HarishSingaravelan/IncidentLens).

It follows on from [Decoder-transformer-](https://github.com/HarishSingaravelan/Decoder-transformer-), a one-head model with no cache.

```mermaid
flowchart LR
    P[Prompt] -->|prefill: all tokens at once| M[Decoder]
    M -->|store keys and values| C[(KV cache)]
    M --> N[Next token]
    N -->|decode: one token at a time| M
    C -->|reuse the past| M
```

## Results

All on one laptop: Intel i7-13650HX, RTX 4050 Laptop GPU (6 GB). Values are medians, with the lowest and highest run in brackets where shown.

### 1. KV cache

A 10.9M-parameter character model, float32, 256 new tokens after a 32-token prompt.

| Setup | No cache (tokens/s) | KV cache (tokens/s) | Speedup |
|---|---|---|---|
| CPU, 1 sequence | 44.7 (41.0–46.4) | 208.1 (189.8–258.1) | **4.7x** |
| GPU, 16 sequences | 784 (760–825) | 3,964 (2,834–4,382) | **5.1x** |
| GPU, 1 sequence | 347 (295–375) | 331 (289–364) | 0.95x |

- **The cache did not help one sequence on the GPU.** The model is so small that starting the GPU work costs more than the work itself.
- The speedup grows with length. On the CPU it was 2.0x at 32 tokens, 3.3x at 128 and 4.7x at 256.
- The cache takes 9 MiB per sequence.

`python tasks.py bench --cpus 0-11` (add `--batch 16`, or `--device cpu --trials 5`)

### 2. GPT-2 against Hugging Face

Four prompts of 1 to 281 tokens, on the GPU. The largest logit is about 330.

| | Largest logit difference | Same top token |
|---|---|---|
| float32 | 0.0025 | 100% |
| float16 | 5.1 | 100% |

`python tasks.py gpt2` (downloads 548 MB)

### 3. vLLM

vLLM 0.35.0 serving Qwen3-0.6B in WSL2, with `--max-model-len 2048 --max-num-seqs 16`. Each value is the median of 3 runs with different prompts. Raw runs are in [results/vllm.json](results/vllm.json).

**Batching** (256 tokens in, 128 out)

| Requests at once | Output tokens/s | Time to first token | Time per token |
|---|---|---|---|
| 1 | 136 | 21 ms | 7.0 ms |
| 2 | 246 | 34 ms | 7.7 ms |
| 4 | 485 | 55 ms | 7.6 ms |
| 8 | 834 | 101 ms | 8.5 ms |
| 16 | 1,324 | 171 ms | 10.7 ms |
| 32 | 1,314 | 1,664 ms | 10.9 ms |

Going from 1 to 16 requests gave **9.8x the throughput**, while each user's tokens came 1.5x slower. Past 16, the limit set on the server, extra requests only wait in line.

**Prefix caching** (5 shared prefixes of 512 tokens, 8 requests at once)

| | Time to first token | Output tokens/s | Prompt tokens reused |
|---|---|---|---|
| Off | 296 ms | 520 | 0% |
| On | 75 ms | 699 | 76% |

**Speculative decoding** (n-gram, up to 5 guessed tokens, 1 request at a time)

| Task | Time per token, off | Time per token, on (all 3 runs) | Guesses accepted |
|---|---|---|---|
| Light edit of a text | 6.83 ms | 3.43 ms (4.07, 2.48, 3.43) | 18% |
| Same text, answered in capitals | 6.89 ms | 6.75 ms (6.95, 6.75, 4.61) | 2% |
| Story writing | 6.80 ms | 6.84 ms (6.84, 6.84, 6.93) | 0% |

N-gram guessing copies from text already seen, so it only helps when the answer repeats the prompt. It did not slow the other tasks down.

`python serving/bench_vllm.py`

### 4. vLLM in a real application

IncidentLens finds the root cause of production incidents. I added vLLM as one of its model providers and ran its existing test of 17 replayed incidents.

| Model | Correct root cause (top 1) |
|---|---|
| Qwen3-0.6B on vLLM, my laptop | 41.2% |
| llama3.2 3B on Ollama (measured earlier) | 52.9% |
| Amazon Nova Pro on Bedrock (measured earlier) | 70.6% |

The small model was the least accurate, as expected. With 4 analyses at once the laptop handled 34.5 per minute (95% finished within 9.7 s). At 8 at once it handled 36.0, but the wait doubled.

## Run it

Needs Python 3.11+ and PyTorch.

```
pip install -e ".[dev,gpt2]"
python tasks.py test
python tasks.py train
python tasks.py bench
```

The vLLM part needs Linux or WSL2, an NVIDIA GPU and about 13 GB of disk. It also needs a C compiler and the Python headers.

```
sudo apt install gcc libc6-dev python3.12-dev
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "vllm[bench]==0.35.0" --torch-backend=auto
python serving/bench_vllm.py
```

## How it is checked

- Attention is compared with PyTorch's own `nn.MultiheadAttention` using the same weights.
- Cached and uncached logits must agree within 1e-5 (float32, CPU), for prompts from 1 token up to one short of the maximum length.
- Greedy output must be identical with and without the cache.
- The GPT-2 weight mapping is tested on a tiny random model, so CI needs no download.

## Limits

- One laptop GPU, small models and synthetic traffic. The numbers show trends, not production capacity.
- My own decoder is greedy only, and every sequence in a batch must have the same prompt length.
- The vLLM benchmark client and server share one machine.
- Not covered: multi-GPU serving, production operation, GPU kernels or quantization.

## What I would do next

- Add sampling and prompts of different lengths to my own decoder.
- Repeat the vLLM tests with a larger model on a cloud GPU.
- Try speculative decoding with a small draft model.

## Data and models

- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) (1.1 MB), from Andrej Karpathy's char-rnn repo (MIT). Shakespeare's text is in the public domain.
- [GPT-2 small](https://huggingface.co/openai-community/gpt2) (MIT) and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache 2.0).

# Milestone 1: what you write

There are five TODOs, about 30 lines in total. Do them in order and run the matching test after each one.
Everything else (model shell, training, tests, benchmark) is already there.

Use these letters throughout: `B` batch, `T` tokens passed in now, `H` heads, `D` size of each head, `P` tokens already in the cache.

## TODO 1: attention, no cache ([attention.py](src/mini_inference/attention.py))

`python tasks.py test tests/test_attention.py`

**Idea.** Each token asks a question (Q), and every token offers a label (K) and content (V). A token mixes the contents whose labels match its question. Several heads do this side by side on smaller vectors.

1. `self.qkv(x)` gives `(B, T, 3 * H * D)`. Split it into three.
2. Reshape each to `(B, H, T, D)`. You need `view` and then `transpose`. Why can't you `view` straight to that shape?
3. Scores are `(B, H, T, T)`. Your notebook divided by the square root of `embed_dim`. What should it be now that there are several heads?
4. Hide the future, apply softmax, multiply by V.
5. Put the heads back together and apply `self.out`.

## TODO 2: the cache ([cache.py](src/mini_inference/cache.py))

`python tasks.py test tests/test_cache.py`

**Idea.** An old token's K and V never change, because a token cannot see anything after it. So compute them once and keep them.

- Write the new values into the slots starting at `self.length`, then move `self.length` forward.
- Return only the filled part. What would softmax do with the empty slots?

## TODO 3: attention with the cache ([attention.py](src/mini_inference/attention.py))

- Which of Q, K and V go into the cache, and which one doesn't? Why?
- Scores are now `(B, H, T, P + T)`, so the mask is no longer square.
- Draw the mask on paper for `P = 2, T = 3`. New token 0 may look at positions 0 to 2.
- Read the past length **before** you update the cache.

## TODO 4: positions ([model.py](src/mini_inference/model.py))

One line. In decode you pass one token, but it is not at position 0.

## TODO 5: generate_cached ([generate.py](src/mini_inference/generate.py))

`python tasks.py test`

- **Prefill:** pass the whole prompt once. Which row of the logits gives the first new token?
- **Decode:** pass only the newest token, `n_new - 1` times. Why minus one?

## If a test fails

| What you see | Look at |
|---|---|
| Prompt-of-1 logits differ from the second token on | TODO 4, positions |
| Only `several_new_tokens_at_once` fails | TODO 3, the mask ignores `P` |
| Only `matches_pytorch` fails | TODO 1, scaling or head reshape |
| Only `feeds_one_token_at_a_time` fails | TODO 5, you are re-sending old tokens |

## After the tests pass

```
python tasks.py train                                        # about 1.5 minutes on the GPU
python tasks.py bench                                        # GPU, one sequence
python tasks.py bench --batch 16                             # GPU, 16 sequences
python tasks.py bench --device cpu                           # CPU, one sequence
```

Before you look at the results, **predict** which of the three gains most from the cache, and why.
One of them may surprise you, and explaining it makes a good interview answer.

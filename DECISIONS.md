# TinyStories GPT: how the code works and why

Read this before the code. Each decision says what was chosen, why, and what to try instead later.

## How to run it

```
python make_slice.py                      # 20 MB of training stories
python make_slice.py --mb 2 --split valid # 2 MB of validation stories
python prepare.py                         # characters -> data/train.bin, val.bin, meta.pkl
pytest tests/test_model.py -v             # 17 checks, a few seconds on CPU
python train.py --max_iters 300           # short test run
python train.py                           # full run (gpu preset if CUDA works, else cpu)
python sample.py                          # 5 stories from out/ckpt.pt
```

On the laptop, run the full run inside tmux so it survives a closed terminal:
`tmux new -s gpt`, then `python train.py 2>&1 | tee out/train.log`, then Ctrl+B, D.

## Reading order

1. `prepare.py`: text to integers.
2. `train.py`, only `get_batch`: how one training example is cut out of the data.
3. `model.py`, top to bottom: `GPTConfig`, `CausalSelfAttention`, `MLP`, `Block`, `GPT.forward`.
4. `train.py`, `main`: the loop.
5. `model.py`, `GPT.generate`, then `sample.py`.
6. `tests/test_model.py`: each test is one claim about the code. Break the code on purpose and watch a test fail.

## Data decisions

- **Characters as tokens.** Every distinct character is one token, so the vocabulary is about 100 or more (TinyStories has some odd characters). Why: it needs no tokenizer, so the run doesn't wait on your BPE. Cost: sequences are about 4 times longer than with BPE, so the model sees less story per context window. Later: train your BPE on 1 to 2 MB and compare.
- **20 MB train, 2 MB validation.** About 20 million training characters. Why: big enough that the small model doesn't just memorise it, and small enough to prepare in seconds.
- **The vocabulary comes from the training text only.** A character that appears only in validation is dropped and counted. Why: the model can't have an id for something it never trained on.
- **`<|endoftext|>` stays in the text as 13 ordinary characters.** Why: the model learns where stories end, and sampling can stop there. Later: make it one special token, as GPT-2 does.
- **uint16 files read with `np.memmap`.** Why: half the size of int32, and memmap reads only the windows each batch needs.

## Batch decisions

- **Random windows, target moved one place right.** `x` is `block_size` characters from a random point, `y` is the same window shifted by one. So every position is its own example: predict the next character from everything before it. One batch of 32 × 256 holds 8,192 such examples.

## Model decisions

- **GPT-2 shape: pre-norm blocks.** Each block does `x = x + attn(ln1(x))` then `x = x + mlp(ln2(x))`. Why: normalising before each sublayer and adding back onto `x` (the residual stream) keeps gradients healthy as you stack layers. The original 2017 transformer normalised after; GPT-2 moved it before because it trains more reliably.
- **Learned position embeddings.** A table of `block_size` vectors, one per position, added to the token vectors. Why: simplest, same as GPT-2. Later (week 3 item): swap for RoPE and compare validation loss.
- **LayerNorm, not RMSNorm.** Same reason: simplest, GPT-2. Later: try RMSNorm.
- **Attention written twice.** `use_sdpa=True` uses PyTorch's fused `scaled_dot_product_attention` (fast). `use_sdpa=False` uses the hand-written version: scores = q·kᵀ / √head_size, mask the future with −∞, softmax, multiply by v. A test proves the two give the same numbers, so read the hand-written one and train with the fast one.
- **Scale by √head_size.** Without it, dot products of 64-wide vectors are large, softmax puts almost all weight on one position, and gradients vanish early in training.
- **Causal mask.** Position t may only attend to positions 0..t. Without it the model can read the answer (the next character) and the loss drops to near zero, but generation produces nonsense because at sampling time the future doesn't exist yet.
- **Several heads.** 6 heads of 64 instead of one of 384. Why: each head can attend to something different (the previous letter, the start of the word, the character's name) for the same cost.
- **MLP widens 4×, GELU.** Attention moves information between positions; the MLP processes each position on its own. 4× and GELU are GPT-2's choices.
- **Weight tying.** The output layer reuses the token embedding matrix. Why: GPT-2 does it, it saves parameters, and it usually helps a little.
- **Init: normal(0, 0.02), residual projections smaller.** Why: small random weights make every next character about equally likely at the start, so the first loss is about ln(vocab size). The extra shrink on `proj` layers keeps the residual stream from growing with depth (GPT-2).
- **Dropout 0.1 on the GPU model, 0 on the CPU model.** Why: the GPU model is big enough to memorise the 20 MB slice over 2 passes; the CPU model makes about 1 pass and is small, so dropout would only slow it down.

## Size decisions

| | GPU preset (RTX 3060) | CPU preset |
| --- | --- | --- |
| Layers, heads, width | 6, 6, 384 | 6, 6, 192 |
| Context | 256 | 128 |
| Parameters | about 10.7M | about 2.7M |
| Steps × tokens per step | 5000 × 8,192 = 41M | 5000 × 4,096 = 20M |
| Precision | bf16 autocast | float32 |

The CPU preset was timed on a 4-core cloud machine at about 7,000 tokens per second; a 12-core laptop should be faster. Every 50 steps the log prints tokens per second and minutes left.

## Training decisions

- **AdamW, learning rate 1e-3.** Small models tolerate a higher rate than big ones; 1e-3 is what nanoGPT uses for its character-level Shakespeare model of the same size.
- **Warmup 100 steps, then cosine decay to 1e-4.** Why: at the start the gradients are noisy and Adam's statistics are empty, so a ramp avoids an early blow-up; the decay lets the model settle at the end.
- **Weight decay 0.1 on matrices only.** Biases and LayerNorm gains are left alone, because shrinking them toward zero doesn't regularise anything useful.
- **Gradient clipping at 1.0.** One bad batch can't throw the weights far.
- **Evaluate every 250 steps on 50 batches of train and 50 of val, dropout off.** Keep `out/ckpt.pt` at the best validation loss. Why: the best checkpoint is the one to sample from; if val loss rises while train loss falls, the model has started memorising.
- **Stop on NaN.** The loop exits with a message instead of training on garbage.

## Sampling decisions

- **Temperature** divides the logits before softmax. Below 1 sharpens toward the likeliest characters (safer, more repetitive); above 1 flattens (wilder, more typos). 0 means always take the top one.
- **Top-k** keeps only the k likeliest characters before sampling, which cuts off rare mistakes. Default 40, about a third of the vocabulary.
- **Crop to the last `block_size` tokens** before each step, because the position table only has that many rows.

## Heat guard

- **`watch_temp.py` runs beside training.** Every 30 seconds it reads the CPU sensors straight from `/sys` (no sudo, no lm-sensors) and logs the hottest one to `out/temps.csv`. It warns at 80 °C. At 85 °C it writes `out/STOPPED_FOR_HEAT.txt` and sends SIGTERM to the training process.
- **`train.py` stops cleanly on SIGTERM or Ctrl+C.** It finishes the current step, saves `out/stopped.pt` and exits, so a heat stop loses at most one step. The best checkpoint so far stays in `out/ckpt.pt`.
- **Why CPU sensors only.** NVMe and Wi-Fi chips report temperatures too, and an NVMe drive can sit near 85 °C without anything being wrong, so they would cause false stops.

## What to check in the results

- First loss near ln(vocab size), printed at the start.
- Train and val loss falling together. A big gap means memorising.
- Samples: spelling first, then grammar, then whether a story hangs together. A character model at this size usually spells well and drifts in meaning.

## Questions to answer for yourself tonight

1. Why does `get_batch` use `len(data) - block_size - 1` as the upper bound?
2. In `CausalSelfAttention`, what is the shape of `att`, and why is it the same for every head?
3. What breaks if you remove `.contiguous()` before `.view(B, T, C)`?
4. Why does `generate` only use `logits[:, -1, :]`?
5. With weight tying, how many parameters does the CPU model save?

# TinyStories GPT: first training run roadmap

Dec 22, 2026 · Week 4 of the AI roadmap

## Where you’ll be tonight

- **Model:** a small GPT (about 10.7M parameters) that you wrote yourself, trained on a 20 MB slice of TinyStories.
- **Tokens:** single characters for this first run. Your own BPE replaces them later this week, so today doesn’t wait on it.
- **Proof it works:** a recorded validation loss, 5 sample stories that start with “Once upon a time”, and a saved checkpoint.
- **Time:** about 2 hours 45 minutes this morning and 1 hour 15 minutes this evening. The training itself runs while you’re at the office.

## How to use Claude Code without it doing the learning for you

Put this in a file called `CLAUDE.md` at the top of the project folder. Claude Code reads it at the start of every session.

```
I'm learning to build a GPT from scratch (Karpathy Zero to Hero style).
- Don't write model.py, train.py or sample.py for me.
- When I'm stuck, explain the idea and the tensor shapes, then give a hint.
  Show at most 3 lines of code at a time.
- Review my code when I ask: point out bugs and say why, but don't rewrite the file.
- You may write setup commands, data scripts (make_slice.py, prepare.py) and tests.
- Run my scripts and read errors with me when I ask.
```

Prompts that work well:

- “Explain what CausalSelfAttention has to do, with the shape of every tensor for B=2, T=8, C=32, 4 heads. Don’t write the class.”
- “I wrote MLP and Block. Review them against the CLAUDE.md rules.”
- “Write a quick script that prints the output shape of each part of my model for a random batch.”
- “My loss is stuck at 4.6. What are the three most likely causes? Look at my code.”

## Folder layout

```
tinystories-gpt/
  CLAUDE.md
  make_slice.py      # cuts the data (source at the end of this doc)
  prepare.py         # characters -> token ids -> train.bin, val.bin, meta.pkl
  model.py           # the GPT (you write this)
  train.py           # training loop (you write this)
  sample.py          # generate stories (you write this, evening)
  tests/
  data/              # slices and .bin files (keep out of git)
  out/               # checkpoints and train.log (keep out of git)
```

Add `data/` and `out/` to `.gitignore` before your first commit.

## Morning, before office

### Step 0. Setup (6:30 to 6:45, 15 min)

1. Make the folder, a virtual environment, and install PyTorch with CUDA and numpy.
2. Check the GPU: `nvidia-smi` should show the RTX 3060 and its memory. `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` should print `True`.
3. If your kind cluster is running, stop it for today so it doesn’t compete for CPU and memory.
4. Install tmux if you don’t have it.

Done when: CUDA prints `True` and you know the GPU memory (6 GB or 12 GB).

### Step 1. Get the data (6:45 to 7:00, 15 min)

1. Save `make_slice.py` from the end of this doc.
2. Run `python make_slice.py` (20 MB train) and `python make_slice.py --mb 2 --split valid` (2 MB validation).
3. Open each file and read two or three stories. Stories end with `<|endoftext|>`.

Done when: `data/tinystories_20mb.txt` and `data/tinystories_2mb_valid.txt` exist and the script printed a story count for each.

### Step 2. Turn text into token ids (7:00 to 7:20, 20 min)

Write `prepare.py`. Claude Code may write this one with you.

1. Read both files. Build the vocabulary from the training text: `chars = sorted(set(text))`.
2. Make `stoi` (character to id) and `itos` (id to character), plus `encode` and `decode`.
3. Check `decode(encode(s)) == s` on a few stories.
4. Encode both files and save them as `np.uint16` arrays to `train.bin` and `val.bin`.
5. Save `stoi`, `itos` and the vocab size to `meta.pkl`.
6. If a validation character isn’t in the training vocab, drop it and print how many you dropped.

Done when: it prints the vocab size (expect around 100 or more, because TinyStories has some odd characters) and about 20 million training ids.

### Step 3. Write the model (7:20 to 8:30, 70 min)

Write `model.py` yourself, one part at a time. After each part, run a random tensor through it and check the shape. B is batch, T is sequence length, C is the embedding width.

1. **Config (5 min):** a dataclass with `vocab_size`, `block_size=256`, `n_layer=6`, `n_head=6`, `n_embd=384`, `dropout=0.1`.
2. **CausalSelfAttention (30 min):**
   - One `Linear(C, 3C)` makes q, k and v. Split them, then reshape each to (B, n\_head, T, head\_size).
   - Scores are `q @ k.transpose(-2, -1)` divided by the square root of head\_size, giving (B, n\_head, T, T).
   - Mask: a lower-triangular `torch.tril` matrix saved with `register_buffer`. Set positions above the diagonal to minus infinity before the softmax, so a token can’t see the future.
   - Softmax on the last dimension, dropout, then multiply by v to get (B, n\_head, T, head\_size).
   - Put the heads back together as (B, T, C) and pass through an output `Linear(C, C)`.
   - Write it by hand first. Once it works, you can swap in `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, which is faster.
3. **MLP (5 min):** `Linear(C, 4C)`, GELU, `Linear(4C, C)`, dropout.
4. **Block (10 min):** `x = x + attn(ln1(x))`, then `x = x + mlp(ln2(x))`. This is pre-norm, as in GPT-2.
5. **GPT (20 min):**
   - Token embedding (vocab\_size, C) and position embedding (block\_size, C), added together.
   - The stack of blocks, a final LayerNorm, then `lm_head = Linear(C, vocab_size)`.
   - `forward(idx, targets=None)` returns logits of shape (B, T, vocab\_size). With targets, the loss is `F.cross_entropy(logits.view(-1, V), targets.view(-1))`.
   - Initialise Linear and Embedding weights with mean 0 and std 0.02.

Done when: a random batch of shape (2, 256) gives logits of shape (2, 256, vocab\_size) and a loss.

### Step 4. Write the training loop (8:30 to 8:50, 20 min)

Write `train.py`.

1. **Batches:** open `train.bin` with `np.memmap`. Pick B random start points. `x` is 256 ids from each start point, and `y` is the same window moved one id to the right. Move both to the GPU.
2. **Optimiser:** AdamW with learning rate 1e-3, weight decay 0.1. Clip gradients to 1.0.
3. **Speed:** wrap the forward pass in `torch.autocast(device_type="cuda", dtype=torch.bfloat16)`. The 3060 supports bf16.
4. **Evaluation:** every 250 steps, average the loss over 50 batches of train data and 50 of validation data, with `model.eval()` and `torch.no_grad()`. Print both.
5. **Logging:** print step, loss and tokens per second every 50 steps.
6. **Checkpoint:** when validation loss improves, save the model weights, optimiser state, config, step and `meta.pkl` contents to `out/ckpt.pt`.
7. **Settings at the top:** batch\_size 32, max\_iters 5000, plus a `--max_iters` flag so you can do short runs.

### Step 5. Sanity checks (8:50 to 9:05, 15 min)

These catch most bugs before you waste a run.

1. **Parameter count:** about 10.7M. Each block has roughly 12 × 384² weights.
2. **First loss:** before any training it should be close to ln(vocab size). For a vocab of 100 that’s about 4.6. Much higher means the init is off.
3. **Overfit one batch:** train on the same single batch for 200 steps. The loss should fall below 0.1. If it doesn’t, something in the model or loss is broken.
4. **Mask check:** run a sequence, then change only its last token and run it again. The logits for every earlier position must be identical. If they change, the mask leaks the future.

### Step 6. Short test run (9:05 to 9:20, 15 min)

1. Run `python train.py --max_iters 300`.
2. Watch that the loss falls steadily and never shows NaN.
3. Note tokens per second and check GPU memory in `nvidia-smi`.
4. Work out the full run time: 5000 steps × 8,192 tokens per step is about 41 million tokens. Divide by your tokens per second, then by 3,600, to get hours. If it’s more than about 8 hours, cut max\_iters.

If you run out of memory, halve batch\_size to 16.

### Step 7. Start the full run (9:20 to 9:30, 10 min)

1. `tmux new -s gpt`
2. `python train.py 2>&1 | tee out/train.log`
3. Detach with Ctrl+B then D. The run keeps going after you close the terminal.
4. Check it with `tmux attach -t gpt` or `tail out/train.log`.

Keep the laptop plugged in and set it not to sleep.

## Evening

### Step 8. Read the result (7:30 to 7:45, 15 min)

1. Stop the run if it’s still going. The best checkpoint is already saved.
2. Write down the final train and validation loss and the step it was best at.
3. If validation loss rose while training loss kept falling, the model started to memorise. Note the step where that happened.

### Step 9. Sampling (7:45 to 8:15, 30 min)

Write `generate` in `model.py` and a small `sample.py`.

1. Load the checkpoint and `meta.pkl`, and encode the prompt “Once upon a time”.
2. In a loop: crop the input to the last 256 ids, run the model, keep the logits of the last position only.
3. **Temperature:** divide those logits by the temperature. Below 1 is safer, above 1 is wilder.
4. **Top-k:** keep the k largest logits and set the rest to minus infinity.
5. Softmax, `torch.multinomial` to pick one id, append it, repeat.
6. Stop when the text produces `<|endoftext|>` or after 500 characters.
7. Print 5 stories at temperature 0.8 and top-k 40, then try 1.2 and compare.

### Step 10. Tests (8:15 to 8:45, 30 min)

Send me your `model.py` and `sample.py`, or push them to GitHub. I’ll write tests for the causal mask, the logits shapes, temperature and top-k, and you run them with `pytest`.

## When something goes wrong

- **Out of GPU memory:** halve batch\_size, or cut block\_size to 128.
- **NaN loss:** lower the learning rate to 3e-4, and check that gradient clipping runs before `optimizer.step()`.
- **Loss stays at ln(vocab size):** targets probably aren’t moved one position to the right, or `optimizer.zero_grad()` is missing.
- **Loss drops close to zero very fast on real data:** the mask is leaking the future. Run the mask check from Step 5.
- **CUDA not available:** the installed PyTorch is the CPU build. Reinstall the CUDA build from pytorch.org.
- **Very slow, GPU mostly idle:** confirm the model and batches are on `"cuda"`, and that the kind cluster is stopped.

## Rest of week 4

1. **Finish your BPE:** in your notebook, `merge` takes its arguments in a different order from the tests, it reads past the end of the list on the last item, and `decode` and `train` are still empty. Move the code into `bpe.py` so the 37 tests can import it.
2. **Train the tokenizer:** use a 1 to 2 MB slice with a vocab of 2,000 to 4,000. Training on all 20 MB in pure Python would take hours.
3. **Retrain with BPE tokens:** encode the 20 MB slice (use multiprocessing, since encoding is slow) and compare samples with today’s character model.
4. **Week 3 extras:** swap learned position embeddings for RoPE, and LayerNorm for RMSNorm, one at a time, and compare validation loss.
5. **Into week 5:** add a KV cache to `generate` and measure tokens per second with and without it.

## make\_slice.py

Tested on a 24 MB file in the same format: slices stay under the size limit and end on a whole story. It hasn’t been run on the real download yet, so Step 1 is the first real check.

```python
#!/usr/bin/env python3
"""Cut a small slice of TinyStories for tokenizer training.

Streams the start of TinyStoriesV2-GPT4 from Hugging Face (or reads a local
copy) and stops after --mb megabytes, ending on a whole story so no story is
cut in half. Standard library only.

Examples:
  python make_slice.py                         # 20 MB train slice -> data/tinystories_20mb.txt
  python make_slice.py --mb 2 --split valid    # 2 MB from the validation file
  python make_slice.py --src ~/data/TinyStoriesV2-GPT4-train.txt --mb 50
"""
import argparse
import os
import sys
import urllib.request

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "valid": "TinyStoriesV2-GPT4-valid.txt"}
SEP = b"<|endoftext|>"
CHUNK = 1 << 20  # 1 MiB


def open_source(src, split):
    if src:
        return open(os.path.expanduser(src), "rb")
    url = BASE + FILES[split]
    print(f"streaming {url}", file=sys.stderr)
    return urllib.request.urlopen(url)


def cut(stream, limit):
    """Read until `limit` bytes, then trim back to the last story separator."""
    buf = bytearray()
    while len(buf) < limit:
        chunk = stream.read(min(CHUNK, limit - len(buf) + len(SEP)))
        if not chunk:
            break  # source is smaller than the limit; keep it all
        buf += chunk
    else:
        end = buf.rfind(SEP, 0, limit)
        if end == -1:
            sys.exit("no story separator found inside the limit; raise --mb")
        buf = buf[: end + len(SEP)]
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mb", type=float, default=20, help="slice size in MB (default 20)")
    ap.add_argument("--split", choices=FILES, default="train")
    ap.add_argument("--src", help="local TinyStories file instead of downloading")
    ap.add_argument("--out", help="output path (default data/tinystories_<mb>mb[_valid].txt)")
    a = ap.parse_args()

    limit = int(a.mb * 1_000_000)
    suffix = "" if a.split == "train" else "_valid"
    out = a.out or os.path.join("data", f"tinystories_{a.mb:g}mb{suffix}.txt")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    with open_source(a.src, a.split) as s:
        data = cut(s, limit)
    text = data.decode("utf-8")  # trimming on the separator keeps UTF-8 whole
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)

    stories = text.count(SEP.decode())
    print(f"wrote {out}: {len(data)/1e6:.2f} MB, {stories:,} stories, {len(text):,} characters")


if __name__ == "__main__":
    main()
```

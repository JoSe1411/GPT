# GPT4 Trainer

A small GPT trained from scratch on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), using a byte-level BPE tokenizer that is also written from scratch (Karpathy's [minbpe exercise](https://github.com/karpathy/minbpe/blob/master/exercise.md) and "Let's build GPT").

## Files

- `bpe.py` - `get_stats`, `merge`, `BasicTokenizer` and `RegexTokenizer` (GPT-4o `O200K_SPLIT_PATTERN`).
- `data.py` - trains the tokenizer (vocab 2048, id 2047 = `<|endoftext|>`) and encodes the stories to `data/train.bin` and `data/valid.bin`.
- `model.py` - the GPT, with an optional KV cache.
- `train.py` - training loop; saves the model to `data/model.pt`.
- `engine.py` - batched generation, with or without the KV cache.
- `minbpe.ipynb` - notebook the tokenizer was developed in.
- `tests/test_gpt.py` - KV cache, causal mask, batching and EOT tests.
- `test_bpe.txt` - tokenizer test suite (copy it to `tests/test_bpe.py` to run it).

## Setup

```bash
uv sync
```

`pyproject.toml` installs CPU-only PyTorch. For a GPU, delete the two `pytorch-cpu` sections at the bottom of it, then run `uv sync` again.

## Data

Put the TinyStories text files in `data/` as `train.txt` and `valid.txt` (`TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from the link above, or a slice of them). `data/` is not committed.

## Run

```bash
uv run python data.py                       # tokenizer.json, train.bin, valid.bin
uv run python train.py --steps 3000         # data/model.pt
uv run python engine.py "Once upon a time" "The little dog"
uv run pytest
```

`train.py` flags: `--steps`, `--batch`, `--lr`, `--eval-every`, `--device`.
`engine.py` flags: `--max-new-tokens`, `--temperature`, `--top-k`, `--device`.

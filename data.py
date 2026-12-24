"""Train the BPE tokenizer on TinyStories and encode the corpus to uint16 files.

Expects data/train.txt and data/valid.txt. Writes data/tokenizer.json,
data/train.bin and data/valid.bin.
"""
import json
import time
from pathlib import Path

import numpy as np

from bpe import RegexTokenizer

DATA = Path(__file__).parent / "data"
EOT_TEXT = "<|endoftext|>"
VOCAB_SIZE = 2048  # 256 bytes + 1791 merges + 1 end-of-text token
EOT = VOCAB_SIZE - 1
BPE_TRAIN_CHARS = 1_000_000


def save_tokenizer(tok, path=DATA / "tokenizer.json"):
    path.write_text(json.dumps([list(pair) for pair in tok.merges]))


def load_tokenizer(path=DATA / "tokenizer.json"):
    tok = RegexTokenizer()
    for idx, (a, b) in enumerate(json.loads(path.read_text()), start=256):
        tok.merges[a, b] = idx
        tok.vocab[idx] = tok.vocab[a] + tok.vocab[b]
    tok.vocab[EOT] = EOT_TEXT.encode()
    return tok


def read_stories(path):
    # The download is cut at a byte offset, so the last character may be partial.
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [s for s in (s.strip() for s in text.split(EOT_TEXT)) if s]


def encode_stories(tok, stories):
    """Same ids as tok.encode(), but each distinct chunk is only encoded once."""
    cache, out = {}, []
    for story in stories:
        for chunk in tok.compiled_pattern.findall(story):
            if chunk not in cache:
                cache[chunk] = tok.encode(chunk)
            out.extend(cache[chunk])
        out.append(EOT)
    return np.array(out, dtype=np.uint16)


if __name__ == "__main__":
    train = read_stories(DATA / "train.txt")
    if not (DATA / "tokenizer.json").exists():
        t0 = time.time()
        tok = RegexTokenizer()
        tok.train("\n".join(train)[:BPE_TRAIN_CHARS], EOT)
        save_tokenizer(tok)
        print(f"trained tokenizer in {time.time() - t0:.0f}s", flush=True)
    tok = load_tokenizer()
    for name, stories in ("train", train), ("valid", read_stories(DATA / "valid.txt")):
        t0 = time.time()
        ids = encode_stories(tok, stories)
        ids.tofile(DATA / f"{name}.bin")
        chars = sum(map(len, stories))
        print(f"{name}: {chars:,} chars -> {len(ids):,} tokens "
              f"({chars / len(ids):.2f} chars/token, {time.time() - t0:.0f}s)", flush=True)

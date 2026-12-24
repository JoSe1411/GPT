#!/usr/bin/env python3
"""Turn the TinyStories text slices into character token ids.

Reads the two slices that make_slice.py wrote, builds a character vocabulary
from the training text, and writes:

  data/train.bin   token ids of the training slice, uint16
  data/val.bin     token ids of the validation slice, uint16
  data/meta.pkl    {"vocab_size", "stoi", "itos"} so train.py and sample.py
                   can rebuild the same encoder and decoder

Run after make_slice.py:
  python make_slice.py
  python make_slice.py --mb 2 --split valid
  python prepare.py
"""
import argparse
import os
import pickle

import numpy as np


def build_vocab(text):
    """Every distinct character in the training text gets one id, in sorted order."""
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode(text, stoi):
    return [stoi[ch] for ch in text]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default="data/tinystories_20mb.txt")
    ap.add_argument("--valid", default="data/tinystories_2mb_valid.txt")
    ap.add_argument("--out", default="data", help="folder for train.bin, val.bin, meta.pkl")
    a = ap.parse_args()

    with open(a.train, encoding="utf-8") as f:
        train_text = f.read()
    with open(a.valid, encoding="utf-8") as f:
        val_text = f.read()

    # The vocabulary comes from the training text only. A character that shows up
    # only in the validation text has no id, so it is dropped (and counted).
    stoi, itos = build_vocab(train_text)
    unknown = set(val_text) - set(stoi)
    dropped = sum(val_text.count(ch) for ch in unknown)
    if unknown:
        val_text = "".join(ch for ch in val_text if ch in stoi)

    # Round trip check: decoding what we encoded must give back the same text.
    sample = train_text[:5000]
    assert decode(encode(sample, stoi), itos) == sample, "encode/decode round trip failed"

    # uint16 holds ids up to 65,535. A character vocabulary is a few hundred at most,
    # and uint16 halves the file size compared with int32.
    assert len(stoi) < 2**16
    train_ids = np.array(encode(train_text, stoi), dtype=np.uint16)
    val_ids = np.array(encode(val_text, stoi), dtype=np.uint16)

    os.makedirs(a.out, exist_ok=True)
    train_ids.tofile(os.path.join(a.out, "train.bin"))
    val_ids.tofile(os.path.join(a.out, "val.bin"))
    with open(os.path.join(a.out, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": len(stoi), "stoi": stoi, "itos": itos}, f)

    print(f"vocab size: {len(stoi)}")
    print(f"train tokens: {len(train_ids):,}   val tokens: {len(val_ids):,}")
    if unknown:
        print(f"dropped {dropped:,} validation characters not in the training vocab: {sorted(unknown)!r}")


if __name__ == "__main__":
    main()

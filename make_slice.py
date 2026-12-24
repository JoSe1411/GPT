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

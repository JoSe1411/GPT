"""Tokenizer code from minbpe.ipynb, unchanged, as an importable module."""
import regex as re

O200K_SPLIT_PATTERN = "|".join([
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])

def get_stats(ids, counts=None):
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    i = 0
    trimmed_id = []
    if len(ids) <= 1:
        return ids
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            trimmed_id.append(idx)
            i += 2
        else:
            trimmed_id.append(ids[i])
            i += 1
    return trimmed_id


class BasicTokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pairs = get_stats(ids)
            ideal_pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if ideal_pair not in self.merges:
                break
            ids = merge(ids, ideal_pair, self.merges[ideal_pair])
        return ids

    def decode(self, ids):
        # we already have vocab
        tokens = b"".join(self.vocab[idx] for idx in ids)
        return tokens.decode("utf-8", errors="replace")

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        merges = {}
        vocab = {k: bytes([k]) for k in range(256)}
        i = 0
        idx = 256
        ids = list(text.encode("utf-8"))
        while i < num_merges:
            pairs = get_stats(ids)
            if not pairs:
                break
            ideal_pair = max(pairs, key=pairs.get)
            ids = merge(ids, ideal_pair, idx)
            merges[ideal_pair] = idx
            vocab[idx] = vocab[ideal_pair[0]] + vocab[ideal_pair[1]]
            if verbose:
                print(
                    f"merge {i + 1}/{num_merges}: {ideal_pair} -> {idx} "
                    f"({vocab[idx]}) had {pairs[ideal_pair]} occurrences"
                )
            idx += 1
            i += 1

        self.vocab = vocab
        self.merges = merges


class RegexTokenizer:
    def __init__(self, pattern=None):
        self.pattern = O200K_SPLIT_PATTERN if pattern is None else pattern
        self.compiled_pattern = re.compile(self.pattern)
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}

    def encode(self, text):
        chunks = re.findall(self.compiled_pattern, text)
        final_ids = []
        for chunk in chunks:
            ids = list(chunk.encode("utf-8"))
            while len(ids) >= 2:
                pairs = get_stats(ids)
                ideal_pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
                if ideal_pair not in self.merges:
                    break
                ids = merge(ids, ideal_pair, self.merges[ideal_pair])
            final_ids.extend(ids)
        return final_ids

    def decode(self, ids):
        tokens = b"".join(self.vocab[idx] for idx in ids)
        return tokens.decode("utf-8", errors="replace")

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        merges = {}
        vocab = {k: bytes([k]) for k in range(256)}
        chunks = re.findall(self.compiled_pattern, text)
        ids = [list(ch.encode("utf-8")) for ch in chunks]

        i = 0
        idx = 256
        while i < num_merges:
            pairs = {}
            for chunk_ids in ids:
                get_stats(chunk_ids, pairs)
            if not pairs:
                break
            ideal_pair = max(pairs, key=pairs.get)
            ids = [merge(chunk_ids, ideal_pair, idx) for chunk_ids in ids]
            merges[ideal_pair] = idx
            vocab[idx] = vocab[ideal_pair[0]] + vocab[ideal_pair[1]]
            if verbose:
                print(
                    f"merge {i + 1}/{num_merges}: {ideal_pair} -> {idx} "
                    f"({vocab[idx]}) had {pairs[ideal_pair]} occurrences"
                )
            idx += 1
            i += 1

        self.vocab = vocab
        self.merges = merges

import pytest
import torch

from bpe import RegexTokenizer
from data import EOT, encode_stories
from engine import generate
from model import GPT, GPTConfig, KVCache

PROMPTS = [[1, 2, 3, 4, 5, 6, 7], [8, 9], [10, 11, 12, 13]]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    # float64, so rounding cannot flip an argmax between the code paths
    return GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=3, n_head=2, n_embd=16)).double().eval()


def test_cached_logits_match_full_forward(model):
    idx = torch.randint(64, (2, 20))
    cache = KVCache(model.cfg, 2, 20, model.lm_head.weight)
    model(idx[:, :5], cache=cache)
    for t in range(5, 20):
        cached, _ = model(idx[:, t:t + 1], cache=cache)
        full, _ = model(idx[:, :t + 1])
        torch.testing.assert_close(cached, full)


def test_no_peeking_at_future_tokens(model):
    a = torch.randint(64, (1, 12))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % 64
    la, _ = model(a, targets=a)
    lb, _ = model(b, targets=b)
    torch.testing.assert_close(la[:, :8], lb[:, :8])
    assert not torch.allclose(la[:, 8:], lb[:, 8:])


@pytest.mark.parametrize("use_cache", [True, False])
def test_uneven_batch_matches_one_at_a_time(model, use_cache):
    batched = generate(model, PROMPTS, 20, temperature=0, use_cache=use_cache)
    single = [generate(model, [p], 20, temperature=0, use_cache=False)[0] for p in PROMPTS]
    assert batched == single


def test_rows_stop_at_eot(model):
    full = generate(model, PROMPTS, 20, temperature=0)
    eot = full[0][len(PROMPTS[0]) + 3]
    for got, whole, prompt in zip(generate(model, PROMPTS, 20, temperature=0, eot=eot), full, PROMPTS):
        new = whole[len(prompt):]
        assert got == prompt + (new[:new.index(eot)] if eot in new else new)


def test_rejects_bad_requests(model):
    with pytest.raises(ValueError):
        generate(model, [[1] * 20], 20)
    with pytest.raises(ValueError):
        generate(model, [[1], []], 5)


def test_chunk_cache_gives_same_ids_as_tokenizer():
    tok = RegexTokenizer()
    stories = ["Once upon a time, there was a dog.\n\nThe  dog said, \"Hi!\"  \n It's 100 dogs."] * 2
    tok.train(stories[0], 280)
    assert encode_stories(tok, stories).tolist() == (tok.encode(stories[0]) + [EOT]) * 2

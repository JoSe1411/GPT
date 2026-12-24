# Drills and exercises

The GPT code in this repo was written for you. These are the parts you write yourself, so it stays in your head.

- **Drills** rebuild a piece of the existing code from memory. The real code is the answer key, so don't open it until the tests pass.
- **Exercises** are new features from the roadmap. The tests were written first; you write the code until they pass, then swap it into the model.

| Order | File | What you write | Time | Tests |
| --- | --- | --- | --- | --- |
| 1 | `drills/batch_drill.py` | `get_batch` | 15 min | `pytest tests/test_drills.py -k batch -v` |
| 2 | `drills/attention_drill.py` | split heads, merge heads, causal attention | 30 min | `pytest tests/test_drills.py -k attention -v` |
| 3 | `drills/sampling_drill.py` | temperature and top-k | 20 min | `pytest tests/test_drills.py -k sampling -v` |
| 4 | `exercises/rmsnorm.py` | RMSNorm | 30 min | `pytest tests/test_exercises.py -k rmsnorm -v` |
| 5 | `exercises/rope.py` | rotary position embeddings | 45 to 60 min | `pytest tests/test_exercises.py -k rope -v` |

A test for something you haven't written yet is skipped, not failed.

## How to do one

1. Open the drill file and read its docstring. Close everything else.
2. Write the function from memory. Stuck for more than 5 minutes? Write down the question you're stuck on, then look at only that part of the answer key.
3. Run its tests until they pass.
4. Now compare with the answer key (`train.py`, `model.py`). Note anything you did differently.
5. Write 3 lines in `drills/notes.md`, in your own words: what it does, why, and what you got wrong.

## Doing it again

Recall fades, so redo the attention drill a week later from a blank file: `git checkout drills/attention_drill.py` brings the blank back (commit your answer to a branch first if you want to keep it). The second time should take half as long.

## After the exercises

- **RMSNorm:** replace the three `nn.LayerNorm` in `model.py` with yours, train the same number of steps, and compare validation loss.
- **RoPE:** apply it to q and k after splitting heads, remove the `wpe` table, train, compare.
- Write each result as one row in `drills/notes.md`: change, val loss before, val loss after.

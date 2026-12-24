# GPT

A small character-level GPT (GPT-2 shape) trained on a 20 MB slice of TinyStories. Week 4 of my AI roadmap.

Read [DECISIONS.md](DECISIONS.md) first: it explains every design choice and gives a reading order for the code. Then do the drills in [drills/README.md](drills/README.md): the parts you rewrite yourself.

## Run

```
python3 make_slice.py                       # 20 MB of training stories (streams from Hugging Face)
python3 make_slice.py --mb 2 --split valid  # 2 MB of validation stories
python3 prepare.py                          # characters -> data/train.bin, val.bin, meta.pkl
python3 -m pytest tests -q                  # checks for the model, batches, sampling and heat guard
mkdir -p out
python3 watch_temp.py --check               # can the CPU temperature be read?
tmux new -d -s gpt 'python3 train.py 2>&1 | tee out/train.log'
tmux new -d -s heat 'python3 watch_temp.py 2>&1 | tee out/watch.log'
python3 sample.py                           # after training: 5 stories from out/ckpt.pt
```

`train.py` uses the gpu preset (10.8M parameters) when CUDA works and the cpu preset (2.7M) otherwise.
`watch_temp.py` stops training with SIGTERM if the CPU reaches 85 °C; `train.py` then saves `out/stopped.pt`.

Needs Python 3.10+, PyTorch, NumPy, and pytest for the tests.

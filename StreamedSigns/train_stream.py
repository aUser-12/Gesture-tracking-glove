import os
import sys
import time

import numpy as np
import torch

from glove_io import Glove, WINDOW, WORDS, MODEL_PATH
from model import FlexGloveCNN

DATA = "takes.npz"
TAKES_PER_WORD = 8
FRAMES_PER_TAKE = 100
STRIDE = 3


def load():
    return dict(np.load(DATA)) if os.path.exists(DATA) else {}


def record():
    glove, takes = Glove(), load()
    if any(t.shape[1] != glove.num_features for t in takes.values()):
        sys.exit(f"{DATA} has a different value count: move it and record again")
    for _ in range(TAKES_PER_WORD):
        for word in WORDS:
            hint = " (relax, and also move between signs)" if word == "rest" else ""

            if os.path.exists("speak.py"):
                try:
                    subprocess.run([sys.executable, "speak.py", word.upper()])
                except Exception:
                    pass
            input(f"Form '{word}'{hint}, hold it, then press Enter")
            time.sleep(0.3)
            glove.flush()
            take = np.stack([glove.next() for _ in range(FRAMES_PER_TAKE)])
            takes[f"{word}__{time.time_ns()}"] = take
            np.savez(DATA, **takes)


def windows(items):
    x, y = [], []
    for label, take in items:
        for i in range(0, len(take) - WINDOW + 1, STRIDE):
            x.append(take[i:i + WINDOW])
            y.append(label)
    return torch.tensor(np.stack(x)), torch.tensor(y)


def train():
    takes = load()
    train_set, val_set = [], []
    for label, word in enumerate(WORDS):
        keys = sorted(k for k in takes if k.split("__")[0] == word)
        if len(keys) < 4:
            sys.exit(f"Need at least 4 takes of '{word}'")
        cut = int(len(keys) * 0.75)
        train_set += [(label, takes[k]) for k in keys[:cut]]
        val_set += [(label, takes[k]) for k in keys[cut:]]

    x, y = windows(train_set)
    vx, vy = windows(val_set)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")
    x, y, vx, vy = (t.to(device) for t in (x, y, vx, vy))
    model = FlexGloveCNN(x.shape[2], WINDOW, len(WORDS)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(30):
        model.train()
        for batch in torch.randperm(len(x)).split(32):
            if len(batch) < 2:
                continue
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(vx).argmax(1) == vy).float().mean().item()
        print(f"epoch {epoch + 1:2d}  validation accuracy {acc:.1%}")

    torch.save({"state": model.state_dict(), "words": WORDS, "num_features": x.shape[2]}, MODEL_PATH)


if __name__ == "__main__":
    {"record": record, "train": train}[sys.argv[1]]()

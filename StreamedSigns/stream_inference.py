"""Continuous recognition: shows the current best guess on one live line."""
from collections import deque

import numpy as np
import torch

from glove_io import Glove, WINDOW, MODEL_PATH
from model import FlexGloveCNN

STEP = 3 #predict every STEP frames


def main():
    saved = torch.load(MODEL_PATH, map_location="cpu")
    words = saved["words"]
    model = FlexGloveCNN(saved["num_features"], WINDOW, len(words))
    model.load_state_dict(saved["state"])
    model.eval()

    glove = Glove()
    if glove.num_features != saved["num_features"]:
        raise SystemExit(f"Model expects {saved['num_features']} values, board sends {glove.num_features}")
    window = deque(maxlen=WINDOW)
    count = 0
    print("Listening")
    while True:
        window.append(glove.next())
        count += 1
        if len(window) < WINDOW or count % STEP:
            continue
        with torch.no_grad():
            probs = model(torch.tensor(np.stack(window))[None]).softmax(1)[0]
        best = words[probs.argmax().item()]
        scores = "  ".join(f"{w} {p:4.0%}" for w, p in zip(words, probs.tolist()))
        print(f"\r\033[K{best.upper():<6} | {scores}", end="", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()

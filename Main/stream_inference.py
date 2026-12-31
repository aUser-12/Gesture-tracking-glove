import sys
from collections import deque
import subprocess
import numpy as np
import torch

from glove_io import Glove, WINDOW, MODEL_PATH
from model import FlexGloveCNN
from speller import Speaker, Speller

STEP = 3
SAMPLE_HZ = 50

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "word"
    if mode not in ("word", "letter"):
        raise SystemExit("Mode must be 'word' or 'letter'")

    saved = torch.load(MODEL_PATH, map_location="cpu")
    words = saved["words"]
    model = FlexGloveCNN(saved["num_features"], WINDOW, len(words))
    model.load_state_dict(saved["state"])
    model.eval()

    glove = Glove()
    if glove.num_features != saved["num_features"]:
        raise SystemExit(f"Model expects {saved['num_features']} values, board sends {glove.num_features}")
    speller = Speller(Speaker().say, mode=mode, step_seconds=STEP / SAMPLE_HZ)
    window = deque(maxlen=WINDOW)
    count = 0
    print(f"Listening ({mode} mode)")
    while True:
        window.append(glove.next())
        count += 1
        if len(window) < WINDOW or count % STEP:
            continue
        with torch.no_grad():
            probs = model(torch.tensor(np.stack(window))[None]).softmax(1)[0]
        confidence, index = probs.max(0)
        best = words[index.item()]
        speller.update(best, confidence.item())
        spelled = "".join(speller.letters).upper()
        print(f"\r\033[K{best.upper():<10} {confidence.item():4.0%} | {spelled}", end="", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()

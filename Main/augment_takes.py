"""Make simulated takes from real ones. Run from the folder that holds takes.npz:
    python3 augment_takes.py
Keys are word__sourceid__copy, so each simulated take can be traced to its real one.
"""
import argparse
from pathlib import Path

import numpy as np

# Per channel, in sensor units: 5 flex (V), 3 accel (g), 3 gyro (deg/s)
SCALE = np.array([0.5] * 5 + [1] * 3 + [250] * 3)  # must match scale_for() in glove_io.py
NOISE_STD = np.array([0.005] * 5 + [0.01] * 3 + [2.0] * 3)
OFFSET_LIMIT = np.array([0.03] * 5 + [0.05] * 3 + [1.0] * 3)
GAIN_LIMIT = 0.05  # flex range varies by +/- 5% (glove fit)
WARP_LIMIT = 0.10  # signing speed varies by +/- 10%


def simulate(take, rng):
    frames, channels = take.shape
    t = np.arange(frames)
    # Resample around the middle; np.interp holds the end values if we run past them
    middle = (frames - 1) / 2
    speed = rng.uniform(1 - WARP_LIMIT, 1 + WARP_LIMIT)
    new_t = middle + (t - middle) * speed
    out = np.stack([np.interp(new_t, t, take[:, c]) for c in range(channels)], axis=1)

    out[:, :5] *= rng.uniform(1 - GAIN_LIMIT, 1 + GAIN_LIMIT, size=5)
    out += rng.uniform(-OFFSET_LIMIT, OFFSET_LIMIT) / SCALE  # same for the whole take
    out += rng.normal(0, NOISE_STD / SCALE, size=out.shape)
    return out.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="takes.npz")
    p.add_argument("--output", default="takes_sim.npz")
    p.add_argument("--copies", type=int, default=5, help="simulated takes per real take")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if Path(args.output).resolve() == Path(args.input).resolve():
        p.error("output must differ from input, so real recordings are not overwritten")

    rng = np.random.default_rng(args.seed)
    real = np.load(args.input)
    sim = {}
    for key in real.files:
        take = real[key]
        if take.ndim != 2 or take.shape[1] != len(SCALE):
            p.error(f"{key}: expected (frames, {len(SCALE)}), got {take.shape}")
        for i in range(args.copies):
            sim[f"{key}__{i}"] = simulate(take, rng)

    np.savez(args.output, **sim)
    print(f"{len(real.files)} real takes -> {len(sim)} simulated takes in {args.output}")


if __name__ == "__main__":
    main()

"""Live graph of the five flex sensors.

    python liveGraphs.py            glove (ESP32 + PCB, 115200 baud, volts)
    python liveGraphs.py shield     old Arduino shield (raw_data.ino, 9600 baud)
"""
import sys
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import serial
import serial.tools.list_ports

DEFAULT_PORT = "/dev/ttyUSB0"
SECONDS_SHOWN = 5

# Order of the flex values in each DATA: line. Check by bending one finger at a time.
FINGERS = ["Ring", "Pinky", "Index", "Middle", "Thumb"]

# y_range None means the graph scales itself to the data on screen.
MODES = {
    "glove": {"baud": 115200, "y_range": (-0.8, 0.8), "unit": "Change from flat hand (V)"},
    "shield": {"baud": 9600, "y_range": None, "unit": "Change from flat hand (ADC counts)"},
}


def find_port():
    for p in serial.tools.list_ports.comports():
        if any(k in f"{p.device} {p.description}" for k in ("USB", "ACM", "Arduino", "CH340", "CP210")):
            return p.device
    return DEFAULT_PORT


def parse(line):
    """Return the five flex values, or None if the line is not a complete reading."""
    if not line.startswith("DATA:"):
        return None
    try:
        values = [float(v) for v in line[5:].split(",")]
    except ValueError:
        return None
    if len(values) not in (5, 11):  # 5 = flex only, 11 = flex + motion sensor
        return None
    return values[:5]


def read_serial(ser, samples, lock):
    while True:
        try:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
        except (serial.SerialException, OSError, TypeError):
            print("Serial connection closed")
            return
        flex = parse(line)
        if flex is not None:
            with lock:
                samples.append((time.monotonic(), flex))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "glove"
    if mode not in MODES:
        raise SystemExit("Mode must be 'glove' or 'shield'")
    settings = MODES[mode]
    port = sys.argv[2] if len(sys.argv) > 2 else find_port()

    ser = serial.Serial(port, settings["baud"], timeout=1)
    print(f"Reading {mode} on {port}. Keep your hand flat and still while it calibrates.")

    samples = deque(maxlen=1000)
    lock = threading.Lock()
    threading.Thread(target=read_serial, args=(ser, samples, lock), daemon=True).start()

    fig, ax = plt.subplots(figsize=(11, 6))
    lines = [ax.plot([], [], linewidth=2.5, label=name)[0] for name in FINGERS]
    ax.set_xlim(-SECONDS_SHOWN, 0)
    ax.set_xlabel("Seconds ago", fontsize=13)
    ax.set_ylabel(settings["unit"], fontsize=13)
    ax.set_title(f"Flex sensors: {mode}", fontsize=16)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=12, frameon=False)
    if settings["y_range"]:
        ax.set_ylim(*settings["y_range"])
    fig.tight_layout()
    plt.show(block=False)

    try:
        while plt.fignum_exists(fig.number):
            now = time.monotonic()
            with lock:
                recent = [(t - now, flex) for t, flex in samples if now - t <= SECONDS_SHOWN]
            if recent:
                times = [t for t, _ in recent]
                flex = np.array([f for _, f in recent])
                for i, line in enumerate(lines):
                    line.set_data(times, flex[:, i])
                if settings["y_range"] is None:
                    low, high = flex.min(), flex.max()
                    margin = max(0.1 * (high - low), 5)
                    ax.set_ylim(low - margin, high + margin)
                fig.canvas.draw_idle()
            plt.pause(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
        plt.close("all")


if __name__ == "__main__":
    main()

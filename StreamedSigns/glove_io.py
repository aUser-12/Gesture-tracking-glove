import queue
import threading

import numpy as np
import serial

PORT = "/dev/ttyUSB0"
BAUD = 115200
WINDOW = 60
WORDS = ["rest", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", 's', 't', 'u', 'v', 'w', 'x', 'y', 'z','hello', 'goodbye', 'thank you', 'my']
MODEL_PATH = "glove_stream.pt"
CONFIRM = 5

def scale_for(n):
    if n == 11:  #5 sensor 6 IMU
        return np.array([0.5] * 5 + [1] * 3 + [250] * 3, dtype=np.float32)
    return np.full(n, 100.0, dtype=np.float32)


def parse(line):
    if not line.startswith("DATA:"):
        return None
    try:
        return np.array([float(x) for x in line[5:].split(",")], dtype=np.float32)
    except ValueError:
        return None


class Glove:
    def __init__(self):
        self.ser = serial.Serial(PORT, BAUD, timeout=1)
        self.frames = queue.Queue()
        self.num_features = None
        threading.Thread(target=self._read, daemon=True).start()
        first = self.next()
        print(f"Detected {len(first)} values per DATA: line")

    def _read(self):
        length, seen = 0, 0
        while self.ser.is_open:
            frame = parse(self.ser.readline().decode("utf-8", errors="ignore").strip())
            if frame is None:
                continue
            if self.num_features is None:
                seen = seen + 1 if len(frame) == length else 1
                length = len(frame)
                if seen < CONFIRM:
                    continue
                self.num_features = length
            if len(frame) == self.num_features:
                self.frames.put(frame / scale_for(self.num_features))

    def next(self):
        try:
            return self.frames.get(timeout=10)
        except queue.Empty:
            raise RuntimeError("No valid data check PORT and BAUD")

    def flush(self):
        while not self.frames.empty():
            self.frames.get_nowait()

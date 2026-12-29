from collections import deque
import threading
import time
import matplotlib.pyplot as plt
import numpy as np
import serial
import serial.tools.list_ports

SERIAL_PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200
BUFFER_SIZE = 150
MARGIN_RATIO = 0.20


def find_serial_port():
    for p in serial.tools.list_ports.comports():
        if any(k in p.device or k in p.description for k in ("USB", "ACM", "Arduino", "CH340", "CP210")):
            return p.device
    return SERIAL_PORT


class RawStreamRangeTracker:
    def __init__(self, margin_ratio=MARGIN_RATIO, buffer_size=BUFFER_SIZE):
        self.margin_ratio = margin_ratio
        self.buffer_size = buffer_size
        self.lock = threading.Lock()
        self.buffer = deque(maxlen=buffer_size)
        self.num_channels = None
        self.global_min = None
        self.global_max = None
        self.widest_span = 0.0

    def push_sample(self, values):
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            return

        with self.lock:
            if self.num_channels is None:
                self.num_channels = arr.size
            elif arr.size != self.num_channels:
                return

            self.buffer.append(arr)

            sample_min = float(arr.min())
            sample_max = float(arr.max())
            if self.global_min is None:
                self.global_min = sample_min
                self.global_max = sample_max
            else:
                self.global_min = min(self.global_min, sample_min)
                self.global_max = max(self.global_max, sample_max)

            current_span = self.global_max - self.global_min
            if current_span > self.widest_span:
                self.widest_span = current_span

    def get_snapshot(self):
        with self.lock:
            if not self.buffer or self.global_min is None:
                return None, (-1.0, 1.0)

            data = np.vstack(self.buffer)
            center = 0.5 * (self.global_min + self.global_max)
            half_range = 0.5 * self.widest_span * (1.0 + self.margin_ratio)
            if half_range == 0.0:
                half_range = 1.0
            return data, (center - half_range, center + half_range)


def serial_reader(ser, tracker):
    while ser.is_open:
        try:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            if line.startswith("DATA:"):
                line = line[5:]
            parts = [p.strip() for p in line.split(",") if p.strip() != ""]
            if parts:
                tracker.push_sample([float(v) for v in parts])
        except Exception:
            pass


def main():
    port = find_serial_port()
    ser = serial.Serial(port, BAUD_RATE, timeout=1)
    time.sleep(1.5)

    tracker = RawStreamRangeTracker()
    thread = threading.Thread(target=serial_reader, args=(ser, tracker), daemon=True)
    thread.start()

    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 5))
    lines = []

    try:
        while plt.fignum_exists(fig.number):
            data, (ylim_low, ylim_high) = tracker.get_snapshot()
            if data is not None:
                n_samples, n_channels = data.shape
                while len(lines) < n_channels:
                    (ln,) = ax.plot([], [], linewidth=1.2, label=f"ch{len(lines)}")
                    lines.append(ln)
                    ax.legend(loc="upper right", ncol=2, fontsize=8)

                x = np.arange(n_samples)
                for i in range(n_channels):
                    lines[i].set_data(x, data[:, i])

                ax.set_xlim(0, max(BUFFER_SIZE - 1, n_samples - 1))
                ax.set_ylim(ylim_low, ylim_high)
                fig.canvas.draw_idle()

            plt.pause(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
        plt.close("all")


if __name__ == "__main__":
    main()

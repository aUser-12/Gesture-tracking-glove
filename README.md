# Gesture Tracking Glove

A sign language gesture recognition glove combining **5 flex sensors** and an **IMU**, paired with on-device signal conditioning and a **PyTorch** classifier on the host device.

## Project Overview

The system captures multi-channel finger flex data over a rolling time window (`WINDOW_SIZE = 30`, 5 sensors per frame) and classifies gestures into vocabulary classes. Different classifier architectures may be swapped out; I/O shape is consistant.


---

## Signal Processing & Hardware Notes

- **Oversampling & Averaging:** Reads multiple rapid ADC samples per channel and averages them to cut raw electrical noise.
- **Exponential Moving Average (EMA):** Smooths high-frequency jitter without needing large buffers.
- **Adaptive Baseline Tracking / Dynamic Zeroing:** Slowly updates resting baselines during stillness to compensate for drift, wear, and temperature shifts.
- **Dynamic Threshold Spike Filtering:** Rejects sudden outlier jumps using variance-aware thresholds.
- **Sliding Window Variance Test:** Checks stationarity over a rolling window to detect stillness for auto-recalibration.
- **Serial Reliability:** Supports `/dev/ttyUSB*` and `/dev/ttyACM*` ports on Linux, with `38400` baud recommended over `115200` when dealing with breadboard capacitance, cable length, or USB-serial bridge quirks.

---

## Model Architectures (`model.py`)

All classifier architectures accept `(batch_size, window_size, num_sensors)`—such as `(1, 30, 5)`—and output raw class logits of shape `(batch_size, num_classes)`:

| Architecture | Class Name | How It Processes the Window |
| :--- | :--- | :--- |
| **1D CNN** | `FlexGloveCNN` | Permutes to `(batch, sensors, time)`, applies `Conv1d` + `BatchNorm1d` + `ReLU` blocks and `AdaptiveAvgPool1d`, then classifies via linear layers. |
| **RNN (LSTM)** | `FlexGloveRNN` | Runs a multi-layer `nn.LSTM` (`batch_first=True`) step-by-step across time and passes the final hidden state `h_n[-1]` to the classifier head. |
| **Buffered MLP** | `FlexGloveMLP` | Flattens `(batch, window_size, num_sensors)` into a 1D vector and passes it through dense linear, activation, and dropout layers. |
| **Transformer Encoder** | `FlexGloveTransformer` | Projects sensor frames to `d_model`, adds learnable positional embeddings, applies `nn.TransformerEncoder` self-attention, pools across time, and classifies. |

---

## Repository Scripts & Workflow

### 1. Collect Raw Sensor Data to CSV (`collect_csv.py`)
Reads `DATA:` lines from the serial port for a set duration (default `5.0` seconds), strips status/debug messages, and saves numeric sensor columns (`Sensor_0`–`Sensor_4`) to a CSV file.

```bash
python collect_csv.py

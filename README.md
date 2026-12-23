```markdown
# Gesture Tracking Glove

A gesture recognition glove using flex sensors and an IMU, alongside sign language translation classifiers using the glove.

## Project Overview

The system captures multi-channel finger flex data over a rolling time window (`WINDOW_SIZE = 30`, 5 sensors per frame) and classifies gestures into vocabulary classes. Different classifier architectures may be swapped out; I/O shape is consistent.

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

## Usage Guide

1. **Install dependencies:**
   ```bash
   pip install pyserial torch numpy pandas matplotlib
   ```

2. **Connect and check your Linux serial port:**
   ```bash
   ls /dev/ttyUSB* /dev/ttyACM*
   sudo usermod -aG dialout $USER
   ```
   *(Log out and back in if you were added to `dialout`.)*

3. **Match firmware and script settings:**
   Set `BAUD_RATE` (recommended: `38400`), `SERIAL_PORT`, `WINDOW_SIZE`, and your target vocabulary consistently across your firmware and Python scripts.

4. **Record, plot, and augment sample CSVs (optional):**
   ```bash
   python collect_csv.py
   python plot_sensors.py
   python augment_data.py
   ```

5. **Select a classifier in `model.py`:**
   ```python
   from model import FlexGloveCNN
   # from model import FlexGloveRNN as FlexGloveCNN
   # from model import FlexGloveMLP as FlexGloveCNN
   # from model import FlexGloveTransformer as FlexGloveCNN
   ```
   *(Remove any old `glove_model.pt` before training if the number of classes changes.)*

6. **Train interactively:**
   ```bash
   python main.py
   ```
   Watch the live sensor graph, follow the countdown and recording window for each prompted sign, and save weights to `glove_model.pt`.

7. **Run live inference:**
   ```bash
   python inference.py
   ```
   Uses the saved weights with the same class list and window settings to output predictions and confidence scores alongside the live plot.

```

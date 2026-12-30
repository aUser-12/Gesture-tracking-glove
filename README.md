# Gesture Tracking Glove

A sign language glove that uses 5 flex sensors, an IMU and an ESP32 to stream hand data to a computer. A PyTorch model recognizes the signs and speaks them aloud.


<img width="509" height="827" alt="image" src="https://github.com/user-attachments/assets/cd6507c7-7d53-4297-a992-33a7312afbdd" />

## Usage

1. **Flash the ESP32.** Upload `firmware/raw_data_esp32/raw_data_esp32.ino` with the Arduino IDE, using the ESP32 core. Close the Serial Monitor afterwards.

2. **Install the dependencies.**

       pip install pyserial torch numpy pyttsx3

   On Linux, also install eSpeak for speech: `sudo apt install espeak-ng`

3. **Connect the glove.** Plug in the ESP32 and set `PORT` in `Main/glove_io.py` (default `/dev/ttyUSB0`). On Linux, run `sudo usermod -aG dialout $USER`, then log out and back in.

4. **Record your signs** from the repository root.

       python Main/train_stream.py record

   Keep your hand flat and still while the script starts. For each prompt, form the sign, hold it and press Enter, and keep holding for about 2 seconds. There are 8 rounds, and each word needs at least 4 takes. New takes are added to `takes.npz`.

5. **Train the model.**

       python Main/train_stream.py train

   This saves `glove_stream.pt` and prints the validation accuracy.

6. **Run live recognition**, again starting with your hand flat and still.

       python Main/stream_inference.py word

   Spell a word letter by letter, then rest to hear it. Whole-word signs are spoken immediately. Use `letter` instead of `word` to hear individual letters when you rest.

To skip recording and training, go straight to step 6 and use the included model.

## Architecture

### Data flow

    ESP32 (50 Hz) → USB serial → glove_io.py → model → speller.py → speak.py

- **ESP32:** reads the 5 flex sensors and the IMU, and sends 11 values per frame. Flex values are relative to the boot baseline.
- **`glove_io.py`:** reads serial data on a background thread and scales it (flex by 0.5, acceleration by 1, gyro by 250, each as a divisor).
- **Sliding window:** holds the latest 60 frames (about 1.2 s). The model runs every 3 frames.
- **`speller.py`:** accepts a sign once it stays stable for about 0.4 s with at least 70% confidence, then builds words from letters.
- **`speak.py`:** speaks the text using `pyttsx3`.

### Model

The default model is a 1D CNN (`Main/model.py`) that looks for movement patterns across time.

| Stage | Output shape (per window) |
| :--- | :--- |
| Input (time × sensors, then swapped) | 11 × 60 |
| Conv1d (kernel 3) + BatchNorm + ReLU | 32 × 60 |
| Conv1d (kernel 3) + BatchNorm + ReLU | 64 × 60 |
| Adaptive average pooling | 64 × 8 |
| Flatten + Linear + ReLU + Dropout (0.4) | 256 |
| Linear | one score per word |

Softmax turns the scores into confidence values. LSTM, MLP and Transformer alternatives are in `modelRNN.py`, `modelMLP.py` and `modelTransformer.py`.

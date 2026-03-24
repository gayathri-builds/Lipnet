# 👄 LipNet — Deep Learning Lip Reading

A TensorFlow implementation of **LipNet**, an end-to-end lip reading model that transcribes spoken words directly from video frames of a speaker's mouth — no audio required.

---

## 🧠 How It Works

LipNet takes short video clips of a person speaking and predicts the spoken text by analyzing lip movements frame by frame. The pipeline combines:

- **3D Convolutional layers** to extract spatiotemporal features from video
- **Bidirectional LSTMs** to model temporal sequences
- **CTC (Connectionist Temporal Classification) loss** for sequence-to-sequence alignment without explicit frame-level labels

---

## 🗂️ Project Structure

```
LipNet/
├── data/
│   ├── s1/               # Video files (.mpg)
│   └── alignments/s1/    # Alignment files (.align)
├── models/
│   └── checkpoint        # Saved model weights
├── animation.gif         # Sample output animation
└── LipNet.ipynb          # Main notebook
```

---

## 🔧 Setup & Installation

### Prerequisites

- Python 3.8+
- GPU recommended (CUDA-compatible)

### Install Dependencies

```bash
pip install opencv-python matplotlib imageio gdown tensorflow
```

---

## 📦 Dataset

The dataset is downloaded automatically via `gdown` from Google Drive. It includes:

- `.mpg` video files of a speaker (speaker `s1`)
- `.align` text alignment files with frame-level word annotations

The data pipeline crops each frame to the lip region `[190:236, 80:220]`, converts to grayscale, and normalizes by mean and standard deviation.

---

## 🏗️ Model Architecture

```
Input: (75 frames, 46 height, 140 width, 1 channel)

Conv3D(128) → ReLU → MaxPool3D
Conv3D(256) → ReLU → MaxPool3D
Conv3D(75)  → ReLU → MaxPool3D
TimeDistributed(Flatten)
Bidirectional LSTM(128) → Dropout(0.5)
Bidirectional LSTM(128) → Dropout(0.5)
Dense(vocab_size + 1, softmax)
```

- **Optimizer:** Adam (lr = 0.0001)
- **Loss:** CTC Loss
- **Epochs:** 100
- **Batch size:** 2

---

## 🚀 Running the Notebook

1. Clone this repository
2. Open `LipNet.ipynb` in Jupyter or Google Colab
3. Run all cells in order:
   - **Section 0** — Install dependencies
   - **Section 1** — Build data loading functions
   - **Section 2** — Create the data pipeline
   - **Section 3** — Design the neural network
   - **Section 4** — Train the model
   - **Section 5** — Make predictions

> **Tip:** Pre-trained checkpoints are available via Google Drive and will be downloaded automatically in Section 5 if you skip training.

---

## 📊 Vocabulary

The model predicts over a character-level vocabulary of 41 tokens:

```
a–z, ', ?, !, 1–9, (space)
```

---

## 🔮 Inference Example

```python
sample = load_data(tf.convert_to_tensor('./data/s1/bras9a.mpg'))
yhat = model.predict(tf.expand_dims(sample[0], axis=0))
decoded = tf.keras.backend.ctc_decode(yhat, input_length=[75], greedy=True)[0][0].numpy()
```

---

## 📚 Reference

This project is based on the original LipNet paper:

> Assael, Y., Shillingford, B., Whiteson, S., & de Freitas, N. (2016). [LipNet: End-to-End Sentence-level Lipreading](https://arxiv.org/abs/1611.01599). *arXiv preprint arXiv:1611.01599.*

---

## 🛠️ Built With

- [TensorFlow](https://www.tensorflow.org/)
- [OpenCV](https://opencv.org/)
- [ImageIO](https://imageio.readthedocs.io/)
- [gdown](https://github.com/wkentaro/gdown)

---

## 📝 License

This project is for educational purposes. Feel free to fork and build on it!

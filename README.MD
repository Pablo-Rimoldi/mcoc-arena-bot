# MCOC Arena Bot - Action Predictor

An artificial intelligence system to predict actions in the game Marvel Contest of Champions (MCOC) using convolutional neural networks (CNN) and recurrent neural networks (RNN).

## 🧠 Model Architecture

The system uses a **CNN + RNN** architecture to predict 5 possible actions:

- `light_attack` (a)
- `special` (s)
- `block` (d)
- `evade` (w)
- `medium_attack` (space)

### Model Structure

```
[Frame_1] [Frame_2] ... [Frame_10]
    ↓         ↓              ↓
[ CNN Backbone (MobileNetV2) ]
    ↓         ↓              ↓
[Feature_1] [Feature_2] ... [Feature_10]
                  ↓
            [GRU (2 layer)]
                  ↓
          [Dense + Softmax]
                  ↓
           [Predicted Action]
```

**Features:**
- **Input**: Sequences of 10 frames (2.5 seconds at 4 FPS)
- **CNN**: Pre-trained MobileNetV2 for feature extraction
- **RNN**: 2-layer GRU for temporal learning
- **Output**: Prediction every 200–250ms over 5 classes

## 📁 Project Structure

```
mcoc-arena-bot/
├── assets/
│   ├── config/           # Game configurations
│   └── data/
│       └── raw/          # Numbered screenshots with labels
├── models/               # Trained models
├── results/              # Results and plots
├── scripts/
│   ├── train_model.py    # Model training
│   ├── inference.py      # Real-time inference
│   └── test_model.py     # Testing and analysis
└── requirements.txt      # Python dependencies
```

## 🚀 Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd mcoc-arena-bot
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Prepare the data:**
   - Place your screenshots in `assets/data/raw/`
   - Files must be numbered sequentially (e.g. `003631_a.png`)
   - The label is in the filename after the underscore

## 🎯 Usage

### 1. Model Training

```bash
cd scripts
python train_model.py
```

**Configurable parameters in `train_model.py`:**
- `SEQUENCE_LENGTH`: Sequence length (default: 10)
- `BATCH_SIZE`: Batch size (default: 16)
- `LEARNING_RATE`: Learning rate (default: 1e-4)
- `NUM_EPOCHS`: Number of epochs (default: 30)

**Output:**
- Model saved to `models/best_model.pth`
- Training plots in `results/`
- Performance report

### 2. Model Testing

```bash
python test_model.py
```

Analyzes:
- Class distribution in the data
- Model performance
- Temporal predictions

### 3. Real-Time Inference

#### From webcam:
```bash
python inference.py --mode camera
```

#### From video:
```bash
python inference.py --mode video --source video.mp4
```

#### From screenshots:
```bash
python inference.py --mode screenshots --screenshot_dir assets/data/raw
```

**Controls:**
- `q`: Quit
- `s`: Save current frame

## 📊 Results

The system automatically generates:

1. **Training Plots:**
   - Loss and accuracy over time
   - Confusion matrix

2. **Data Analysis:**
   - Class distribution
   - Per-class performance

3. **Temporal Predictions:**
   - Action sequences over time
   - Confidence scores

## 🔧 Advanced Configuration

### Modifying the Architecture

In `train_model.py`, you can change:

```python
class Config:
    SEQUENCE_LENGTH = 10      # Sequence length
    FEATURE_DIM = 256         # CNN feature dimensions
    HIDDEN_SIZE = 128         # GRU hidden size
    DROPOUT_RATE = 0.3        # Dropout for regularization
```

### Changing the CNN Backbone

```python
# In MCOCActionPredictor.__init__()
self.cnn = models.efficientnet_b0(pretrained=True)  # Instead of MobileNetV2
```

### Using TCN instead of GRU

```python
# Replace GRU with TCN for temporal convolutions
self.tcn = TemporalConvNet(...)
```

## 🎮 Bot Integration

The trained model can be integrated into the existing bot:

```python
from scripts.inference import MCOCPredictor

predictor = MCOCPredictor("models/best_model.pth")
action, confidence = predictor.predict_action(frame)
```

## 📈 Typical Performance

With well-balanced data:
- **Accuracy**: 85–95%
- **FPS**: 4–5 (inference)
- **Latency**: 200–250ms per prediction

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA out of memory:**
   - Reduce `BATCH_SIZE`
   - Use a smaller `feature_dim`

2. **Overfitting:**
   - Increase `DROPOUT_RATE`
   - Add data augmentation

3. **Low performance:**
   - Check class balance
   - Increase `SEQUENCE_LENGTH`
   - Use more training data

### Debug

```bash
# Quick test on a small subset
python test_model.py

# Check class distribution
python -c "from scripts.test_model import analyze_data_distribution; analyze_data_distribution()"
```

## 🤝 Contributing

1. Fork the project
2. Create a branch for your feature
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License. See `LICENSE` for details.

## 🙏 Acknowledgments

- PyTorch for the deep learning framework
- OpenCV for computer vision
- The MCOC community for training data

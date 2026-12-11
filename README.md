# CNN Image Classification — CIFAR-10 (PyTorch)

This project trains a convolutional neural network from scratch to classify CIFAR-10 images into 10 classes.

## Requirements
- Python 3.10 or newer
- pip
- Internet connection for the first run (downloads CIFAR-10)
- Optional NVIDIA GPU with compatible PyTorch CUDA installation

## Setup

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

Default training is configured for up to 30 epochs with early stopping (patience 5). It will not stop before 10 epochs. You can customize:

```bash
python train.py --epochs 30 --batch-size 128 --patience 5
```

CIFAR-10 is downloaded automatically into `data/` on first run. The training split uses random horizontal flips, rotations, and small random zoom/scale changes. Validation and test images are not augmented.

## CNN architecture
- Conv2D (32 filters) -> BatchNorm -> ReLU -> MaxPool
- Conv2D (64 filters) -> BatchNorm -> ReLU -> MaxPool
- Conv2D (128 filters) -> BatchNorm -> ReLU -> MaxPool
- Flatten -> Dense(256) -> ReLU -> Dropout -> Dense(10)

The model uses AdamW, weight decay, dropout, batch normalization, and a learning-rate scheduler.

## Outputs
After training, inspect:
- `models/best_cnn.pth` — best weights selected by validation loss
- `outputs/classification_report.txt` — precision, recall, F1-score and support
- `outputs/confusion_matrix.csv` and `.png`
- `outputs/loss_curve.png`
- `outputs/training_history.json`

## Predict a single image

```bash
python predict.py path/to/image.jpg
```

The model was trained on CIFAR-10's 32x32 natural-image categories. Predictions on unrelated image types may be unreliable.

## Notes
- The script trains for at least 10 epochs when `--epochs` is 10 or greater, even if validation loss stops improving earlier.
- Use a chronological or carefully stratified split if adapting this project to a dataset with time, patient, or subject groups to avoid leakage.
- Report the test metrics produced by your run; do not claim fixed accuracy before training.

# Brain tumor MRI classification

[Read the report](MRI-report.pdf) · [Epoch history](results/history.csv) · [Per-class results](results/metrics.csv) · [Test predictions](results/predictions.csv)

## Reproduce the experiment

Extract the instructor's archive locally. Replace `/path/to/archive` with the folder that directly contains `Training` and `Testing`. Work in a fresh copy of this folder. To run a new experiment, move the existing results folder somewhere safe first. The evaluation script refuses to overwrite saved test predictions.

```bash
python -m pip install -r requirements.txt
python train.py /path/to/archive
python evaluate.py /path/to/archive
python report.py /path/to/archive
```

The last command regenerates figures and metrics using saved predictions. It does not run inference. The PDF documents the submitted run. The raw dataset and local checkpoint are excluded from Git.

## Data and preprocessing

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Glioma | 702 | 124 | 100 |
| Meningioma | 698 | 124 | 115 |
| No tumor | 336 | 59 | 105 |
| Pituitary | 703 | 124 | 74 |
| Total | 2,439 | 431 | 394 |

The training split has about twice as many examples of each tumor class as of no tumor. I used a stratified 15% validation split (seed 42) and kept the instructor's test folder intact. I converted scans to RGB, resized them to 128 × 128, scaled pixel values to [0, 1] and normalized all splits using the training mean (0.17940) and standard deviation (0.18340).

Training uses horizontal reflection (50%), rotations up to 12 degrees, translations up to 6 pixels along each axis, and independent brightness and contrast multipliers from 0.9 to 1.1.

![One training scan with seven random transformations](results/augmentation.png)

## Architecture

Each of the four blocks uses three 3 × 3 convolutions with stride 1 and padding 1. Every convolution is followed by batch normalization and ReLU. A 2 × 2 max pool with stride 2 ends each block.

| Layers | Filters or units | Output after block |
|---|---:|---|
| 1–3 | 32 | 64 × 64 × 32 |
| 4–6 | 64 | 32 × 32 × 64 |
| 7–9 | 128 | 16 × 16 × 128 |
| 10–12 | 256 | 8 × 8 × 256 |
| 13 | 256 | Flatten 16,384 → dropout 0.5 → dense → BN → ReLU |
| 14 | 4 | Dropout 0.5 → dense → softmax |

Training uses Adam (0.001), categorical cross-entropy and batches of 32. The loss receives logits for numerical stability. After three consecutive epochs without lower validation loss the learning rate falls tenfold, and after five training stops. The limit is 20 epochs. The first checkpoint with the highest validation accuracy is used for final evaluation.

## Results

Epoch 20 had the highest validation accuracy (95.36%). The selected model classified 281 of 394 test images correctly (71.32%), with a macro F1 of 0.6685. The model classified 44 of the 100 glioma images as no tumor, its most frequent error.

Of 394 test files, 88 matched files in the original Training folder byte for byte, including 80 matches in the training subset. I kept the required split. This overlap may inflate the score on unseen scans.

![Learning curves](results/curves.png)

![Counts and within-class percentages](results/confusion.png)

![Eight test errors with true and predicted labels](results/errors.png)

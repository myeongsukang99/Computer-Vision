# Computer Vision

| Assignment | Code | Results |
| --- | --- | --- |
| [01 · Binary morphology](01-morphology/) | [Python](01-morphology/morphology.py) | [Original and four operations](01-morphology/images/comparison.png) |
| [02 · K-nearest neighbors](02-knn/) | [Executed notebook](02-knn/KNN_CIFAR10.ipynb) | [Cross-validation and test metrics](02-knn/README.md) |
| [03 · Linear classification](03-linear-classification/) | [Python](03-linear-classification/linear_classifier.py) | [Scores and hinge loss](03-linear-classification/results/scores.csv) · [Softmax](03-linear-classification/results/probabilities.csv) · [Weights](03-linear-classification/results/weights.png) |
| [04 · Brain tumor MRI classification](04-mri/) | [Training](04-mri/train.py) · [Evaluation](04-mri/evaluate.py) | [Report](04-mri/MRI-report.pdf) · [Metrics](04-mri/results/metrics.csv) |

## Results

**01** · A 5 × 5 square kernel thickens or thins the flower outline. Opening removes fine petal lines, while closing fills narrow gaps in the stem.

![Comparison of the flower outline before and after processing](01-morphology/images/comparison.png)

**02** · Of 18 configurations, Manhattan distance with k = 9 gave the highest mean accuracy across five folds (30.66%). Using 5,000 training images, this configuration achieved 31.27% accuracy on the 10,000 test images.

**03** · On the first ten test images, the untrained classifier produced a mean multiclass hinge loss of 8.538226. Softmax preserved the top-scoring class for each image.

![Predictions for the first ten test images](03-linear-classification/results/predictions.png)

**04** · Epoch 20 had the highest validation accuracy (95.36%). The selected model classified 281 of 394 test images correctly (71.32%), with a macro F1 of 0.6685. See the report for the dataset overlap.

## Reproducing the experiments

Open each assignment folder for setup instructions. The flower image is included. For assignments 02 and 03, download the [CIFAR-10 Python version](https://www.cs.toronto.edu/~kriz/cifar.html) separately.

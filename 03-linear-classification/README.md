# CIFAR-10 linear classification

I used the first 10 test images to see what a linear classifier predicts before training. It got 4 out of 10 right, including all three frog images.

## Running the code

Download the [CIFAR-10 Python dataset](https://cave.cs.toronto.edu/kriz/cifar.html). From this folder, run the commands below with the path to your downloaded archive. A .tar file also works.

```bash
python -m pip install numpy matplotlib
python linear_classifier.py /path/to/cifar-10-python.tar.gz
```

The script prints the scores, probabilities and average loss. It also saves the tables and plots in the results folder.

## Predictions

I divided the pixel values by 255 and used each image as a vector of 3,072 numbers. For each class, I calculated one score using its row of weights in $f(x) = Wx + b$. The weights were small random numbers (seed 42, standard deviation 0.01), and the biases were all zero.

![Actual and predicted classes](results/predictions.png)

The first image (#0) is a cat, but dog had the highest score. The next two images are both ships. The classifier got the first ship right and called the second one a dog. Since the weights were random, a correct guess here doesn't tell us that the classifier learned what a ship looks like.

## SVM loss

For each image, I added up the margins for the nine other classes using `max(0, 1 + other_score - true_score)`. The average loss for the 10 images was **8.538226**.

The correctly predicted ship (#1) still had a loss of 2.754030. Its ship score was 0.9062 and its dog score was 0.7591. The gap was only 0.1471, so dog alone added about 0.8529 to the loss.

## Softmax

| Class for image #0 | Score | Probability |
| --- | ---: | ---: |
| dog (prediction) | 0.588500 | 0.142327 |
| cat (actual label) | -0.360996 | 0.055072 |

Dog still ranked first after Softmax, even though its probability was only about 14%. I subtracted the highest score before taking the exponentials, then divided by their sum. The probabilities added up to 1 for each image before rounding (within 1e-12).

[Scores and losses](results/scores.csv) · [Probabilities for all 10 classes](results/probabilities.csv)

## What the weights look like

![Weights for the ten classes](results/weights.png)

I reshaped each class's 3,072 weights into a 32 × 32 RGB image. The ship and dog weights both look like scattered colors. This makes sense because the weights were sampled independently and never updated.

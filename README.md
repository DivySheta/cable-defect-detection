# Cable Defect Detection with PyTorch

Classifies images of electrical cables as **ok** or **not_ok** (defective) for
visual quality inspection. The project compares a convolutional neural network
(CNN) with a fully connected (dense) network on the cable images of the
[MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad).

![Augmented training samples](results/samples.png)

## Results

Mean and standard deviation over five random data splits (seeds 0-4), measured
on test sets of 75 images:

| Model | Parameters | F1 (defects) | Balanced accuracy | Accuracy |
|---|---|---|---|---|
| Dense network | 6.36 M | 0.52 ± 0.06 | 0.69 ± 0.05 | 0.71 ± 0.02 |
| CNN | **0.56 M** | 0.52 ± 0.08 | 0.68 ± 0.06 | 0.73 ± 0.06 |

**What we learned**

- The CNN matches the dense network with **11x fewer parameters**, but it is
  not clearly more accurate.
- A single split is misleading here. With seed 0 the CNN wins clearly
  (F1 0.62 vs. 0.43); with seeds 1, 3 and 4 the dense network has the higher F1.
- Accuracy alone is not a useful measure: always predicting "ok" already gives
  76%, because only about a quarter of the images show defects. F1 and balanced
  accuracy are more informative.

All five runs are in [`results/seeds.csv`](results/seeds.csv). The charts below
show seed 0.

| CNN training | CNN confusion matrix |
|---|---|
| ![CNN training curves](results/curves_cnn.png) | ![CNN confusion matrix](results/confusion_cnn.png) |

### Influence of weight decay

Values from 0 to 1e-3 changed the validation F1 only slightly (0.56 to 0.59),
which is within the variation between data splits. No value was clearly best.

![Weight decay study](results/sweep_cnn_weight_decay.png)

## How it works

- **Data:** 374 images (282 ok, 92 defective, 8 defect types), split 60/20/20
  into training, validation and test sets with the same class ratio
- **Preprocessing:** images scaled to 64x64 and normalised with training-set statistics
- **Augmentation:** flips, rotation, colour changes and noise, on training images only
- **CNN:** four blocks (16, 32, 64, 128 channels) with batch normalisation,
  strided convolutions instead of pooling, and dropout
- **Training:** Adam, early stopping on the validation loss, and a weighted loss
  to handle the class imbalance

## Getting started

Tested with Python 3.14.

```bash
pip install -r requirements.txt
```

Classify an image with the trained CNN included in this repository:

```bash
python predict.py path/to/image.png
```

To train the models, download the *cable* category of MVTec AD and unpack it so
that `cable/train/good` and `cable/test/...` are in the project folder. Then run:

```bash
# train and compare both models (use --seed 1 to 4 for the other splits)
python main.py --mode compare

# study one hyperparameter: lr, dropout, weight_decay or batch_size
python main.py --mode sweep --model cnn --param weight_decay --epochs 30

# grid search for the CNN
python main.py --mode gridsearch --model cnn

# quick test with 4 epochs
python main.py --mode quick --out_dir quick_results --ckpt_dir quick_checkpoints
```

Results can differ slightly between computers and library versions.

## Project structure

```
config.py       settings and hyperparameters
data.py         dataset, split, preprocessing and augmentation
models.py       dense network and CNN
engine.py       training loop with early stopping
metrics.py      accuracy, precision, recall, F1
hyperparam.py   hyperparameter sweeps and grid search
visualize.py    charts
main.py         command line for training and evaluation
predict.py      classify new images
checkpoints/    trained CNN
results/        metrics and charts
```

## Limitations and next steps

- The model is a learning project and is **not accurate enough for real
  inspection**: it misses about 40% of the defects on average.
- The dataset is small, and at 64x64 pixels fine defects are hard to see.
- Promising next steps are higher image resolution, a pretrained network such
  as ResNet-18, and anomaly detection trained on good cables only.

## Team

University project at Hochschule Albstadt-Sigmaringen by Hadia Asif,
Viraj Jesani, Divy Sheta (CNN) and Sankhavara Karan. See
[CONTRIBUTIONS.md](CONTRIBUTIONS.md) for who did what.

## Dataset

Bergmann et al., *MVTec AD - A Comprehensive Real-World Dataset for Unsupervised
Anomaly Detection*, CVPR 2019. The dataset is licensed under CC BY-NC-SA 4.0
(non-commercial use) and is not included here. The sample images above come from it.

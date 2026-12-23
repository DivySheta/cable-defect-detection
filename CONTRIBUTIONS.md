# Contributions

This was a team project by four students. Each member owned one part of the
code and studied the influence of one hyperparameter.

| Member | Code | Hyperparameter study |
|---|---|---|
| Hadia Asif | Data pipeline: `data.py` | Learning rate |
| Viraj Jesani | Dense network: `DenseNet` in `models.py` | Dropout |
| Divy Sheta | Convolutional network: `ConvNet` in `models.py` | Weight decay |
| Sankhavara Karan | Training loop, metrics, model comparison and grid search: `engine.py`, `metrics.py`, `main.py`, `hyperparam.py` | Batch size |

Weight initialisation (`_init_weights` in `models.py`) was shared between
Viraj Jesani and Divy Sheta.

All four members reviewed each other's code and agreed on the data split, the
metrics, the image size and the random seed.

After the project, Divy Sheta prepared this repository: tidied comments and
documentation, a simpler sweep command, saved models and `predict.py`.

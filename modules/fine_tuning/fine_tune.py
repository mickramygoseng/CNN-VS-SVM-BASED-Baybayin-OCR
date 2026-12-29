import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.svm import SVC


def to_array(X) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        if X.shape[1] == 1 and X.dtypes.iloc[0] == object:
            X = list(X.iloc[:, 0])
        else:
            X = X.to_numpy()
    elif isinstance(X, pd.Series):
        X = list(X)
    return np.asarray(X, dtype=np.float32)


class SVMClassifier:
    """RBF SVM (base: Model A-2). The data is used as preprocessed."""

    n_jobs = -1

    def __init__(self, C=1e10, gamma="auto", kernel="rbf"):
        self.model_ = SVC(C=C, gamma=gamma, kernel=kernel)

    @staticmethod
    def _flatten(X):
        X = to_array(X)
        return X.reshape(len(X), -1)

    def fit(self, X, y):
        self.model_.fit(self._flatten(X), y)
        return self

    def predict(self, X):
        return self.model_.predict(self._flatten(X))


class CNNClassifier:
    """CNN for 32x32 grayscale images (base: Model B-2)."""

    n_jobs = 1  # one at a time, to share the GPU and memory
    input_shape = (32, 32, 1)

    def __init__(self, lr=1e-4, dropout=0.2, batch_size=32, epochs=50,
                 num_classes=59, seed=42):  # defaults follow Model B-2
        self.lr = lr
        self.dropout = dropout
        self.batch_size = batch_size
        self.epochs = epochs
        self.num_classes = num_classes
        self.seed = seed

    def _images(self, X):
        X = to_array(X)
        if X.shape[1:] == self.input_shape[:2]:  # add the missing channel axis
            X = X[..., np.newaxis]
        if X.shape[1:] != self.input_shape:
            raise ValueError(f"Expected images of shape {self.input_shape}, got {X.shape[1:]}")
        return X

    def _build(self):
        from tensorflow.keras import Input, Sequential, layers

        return Sequential([
            Input(shape=self.input_shape),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(self.dropout),
            layers.Dense(512, activation="relu"),
            layers.Dense(self.num_classes, activation="softmax"),
        ])

    def fit(self, X, y):
        import tensorflow as tf  # imported here so SVM runs without TensorFlow

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.seed)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} classes in training data, got {len(self.classes_)}"
            )
        self.model_ = self._build()
        self.model_.compile(
            optimizer=tf.keras.optimizers.Adam(self.lr),
            loss="sparse_categorical_crossentropy",
        )
        self.model_.fit(self._images(X), y_idx, batch_size=self.batch_size,
                        epochs=self.epochs, verbose=0)
        return self

    def predict(self, X):
        probs = self.model_.predict(self._images(X), batch_size=self.batch_size, verbose=0)
        return self.classes_[probs.argmax(axis=1)]


class FineTuner:
    MODELS = {"svm": SVMClassifier, "cnn": CNNClassifier}

    def __init__(self, param_grid: dict | list, dataset_path: str, label: str, 
                 output_dir: str, n_folds: int = 10 ):
        self.param_grid = param_grid
        self.dataset_path = Path(dataset_path)
        self.label = label
        self.n_folds = n_folds
        self.output_dir = Path(output_dir)

    def _load(self, path: Path):
        data = pd.read_pickle(path)
        if isinstance(data, pd.DataFrame):
            X, y = data.drop(columns=self.label), data[self.label]
        elif isinstance(data, dict):
            X, y = data["X"], data["y"]
        else:
            X, y = data
        y = np.asarray(y)
        if y.ndim == 2:
            y = y.argmax(axis=1) if y.shape[1] > 1 else y.ravel()
        return X, y

    def _evaluate(self, estimator, params: dict, folds: list) -> dict:
        scores = []
        for X_train, y_train, X_test, y_test in folds:
            model = estimator(**params).fit(X_train, y_train)
            scores.append(f1_score(y_test, model.predict(X_test), average="macro"))
        return {
            "params": json.dumps(params, sort_keys=True),
            **params,
            "mean_f1": float(np.mean(scores)),
            "std_f1": float(np.std(scores, ddof=1)),
        }

    def run(self, model_type: str) -> dict:
        if model_type not in self.MODELS:
            raise ValueError(f"Unknown model type: {model_type!r}")
        estimator = self.MODELS[model_type]

        folds = [
            (*self._load(fold / "train.pkl"), *self._load(fold / "test.pkl"))
            for fold in sorted(self.dataset_path.glob("Iteration */Fold *"))
        ]
        if len(folds) != self.n_folds:
            raise ValueError(
                f"Expected {self.n_folds} folds in {self.dataset_path.resolve()}, found {len(folds)}"
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        results_file = self.output_dir / f"{model_type}_grid_results.csv"
        results = (
            pd.read_csv(results_file).to_dict("records") if results_file.exists() else []
        )
        grid = list(ParameterGrid(self.param_grid))
        keys = {json.dumps(p, sort_keys=True) for p in grid}
        results = [r for r in results if r["params"] in keys]
        done = {r["params"] for r in results}
        todo = [p for p in grid if json.dumps(p, sort_keys=True) not in done]
        print(f"{model_type}: {len(done)} of {len(grid)} combinations already done")

        new_results = Parallel(n_jobs=estimator.n_jobs, return_as="generator")(
            delayed(self._evaluate)(estimator, p, folds) for p in todo
        )

        for result in new_results:  # save after each one so progress is kept
            results.append(result)
            pd.DataFrame(results).to_csv(results_file, index=False)
            print(f"[{len(results)}/{len(grid)}] {result['params']} "
                  f"mean_f1={result['mean_f1']:.4f}", flush=True)

        table = pd.DataFrame(results).sort_values("mean_f1", ascending=False)
        table.to_csv(results_file, index=False)
        table.head(1).to_csv(self.output_dir / f"{model_type}_best_params.csv", index=False)
        best = table.iloc[0].to_dict()
        print(f"Best {model_type}: {best['params']} "
              f"mean_f1={best['mean_f1']:.4f} std_f1={best['std_f1']:.4f}")
        return best
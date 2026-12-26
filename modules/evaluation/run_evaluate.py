from models.CNN import CNN
from models.SVM import SVM
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

# variables
dataset_path = "data/augmented_dataset"
save_path = "data/metrics_dataset"
models = ["cnn", "svm"]
test_sets = [
    "original",
    "cropped",
    "noisy",
    "peppered",
    "pixelated",
    "rotated",
    "shifted",
]
n_iterations = 10
n_folds = 5


def fold_path(model, iteration, fold, filename):
    return os.path.join(
        dataset_path, model, "evaluation",
        f"Iteration {iteration}", f"Fold {fold}", filename
    )


os.makedirs(save_path, exist_ok=True)

columns = ["model", "iteration", "fold", "accuracy", "precision", "recall", "f1"]


def metrics_path(test_set):
    return os.path.join(save_path, f"model_metrics_{test_set}.csv")


# load existing progress (if any), one file per test set
all_data = {}
completed = set()
for test_set in test_sets:
    if os.path.exists(metrics_path(test_set)):
        data = pd.read_csv(metrics_path(test_set)).to_dict(orient="list")
    else:
        data = {column: [] for column in columns}
    all_data[test_set] = data

    for model, iteration, fold in zip(data["model"], data["iteration"], data["fold"]):
        completed.add((model, iteration, fold, test_set))


def save_progress(accuracy, precision, recall, f1, iteration, fold, model, test_set):
    data = all_data[test_set]
    row = [model, iteration, fold, accuracy, precision, recall, f1]
    for column, value in zip(columns, row):
        data[column].append(value)

    pd.DataFrame(data).to_csv(metrics_path(test_set), index=False)
    completed.add((model, iteration, fold, test_set))


# Create and fit label encoder (for CNN)
encoder = LabelEncoder()
all_labels = set()
filenames = ["train.pkl"] + [f"test_{name}.pkl" for name in test_sets]

for iteration in range(1, n_iterations + 1):
    for fold in range(1, n_folds + 1):
        for filename in filenames:
            df = pd.read_pickle(fold_path("cnn", iteration, fold, filename))
            all_labels.update(df["Character"].tolist())

encoder.fit(list(all_labels))

# Start evaluation
for model in models:
    for iteration in range(1, n_iterations + 1):
        for fold in range(1, n_folds + 1):
            for test_set in test_sets:
                if (model, iteration, fold, test_set) in completed:
                    continue

                train_data_path = fold_path(model, iteration, fold, "train.pkl")
                test_data_path = fold_path(model, iteration, fold, f"test_{test_set}.pkl")

                label = f"{model} iter {iteration} fold {fold} test {test_set}"
                print(f"[DEBUG] Currently: {label}", flush=True)

                if model == "svm":
                    runner = SVM(train_data_path, test_data_path)
                else:
                    runner = CNN(train_data_path, test_data_path, encoder)

                accuracy, precision, recall, f1 = runner.run()

                save_progress(accuracy, precision, recall, f1, iteration, fold, model, test_set)
                print(f"[DEBUG] Done: {label}", flush=True)
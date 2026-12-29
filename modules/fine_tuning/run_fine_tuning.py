from fine_tune import FineTuner

LABEL = "Character" 

# params to be fine tuned
CONFIGS = {
    "svm": {
        "dataset_path": "data/augmented_dataset/svm/tuning",
        "output_dir": "data/fine_tuning_results/svm",
        "param_grid": {
            "kernel": ["rbf"],
            "C": [1, 10, 1e2, 1e4, 1e6, 1e8, 1e10],
            "gamma": ["auto", "scale"],
        },
    },
    "cnn": {
        "dataset_path": "data/augmented_dataset/cnn/tuning",
        "output_dir": "data/fine_tuning_results/cnn",
        "param_grid": {
            "lr": [1e-2, 1e-3, 1e-4, 1e-5],
            "dropout": [0.2, 0.3, 0.5],
            "batch_size": [16, 32, 64, 128],
            "epochs": [50],
        },
    },
}

# select which model to fine tune
choice = input("Select a model to fine-tune: \n1. SVM\n2. CNN\nSelection: ").strip()
models = {"1": "svm", "2": "cnn"}
if choice not in models:
    raise SystemExit("Invalid selection, enter 1 or 2.")

name = models[choice]
FineTuner(label=LABEL, **CONFIGS[name]).run(name)


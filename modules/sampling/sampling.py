import os
import pandas as pd

from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    train_test_split
)


class Sample:

    def __init__(self, mainDataset: str, targetDir: str) -> None:

        self.df = pd.read_pickle(mainDataset)
        self.main_sampling_folder = targetDir

    def split(self, split: tuple, seed: int) -> None:

        os.makedirs(self.main_sampling_folder, exist_ok=True)

        # 70% selection, 30% evaluation
        model_selection_set, model_evaluation_set = train_test_split(
            self.df,
            test_size=split[0],
            stratify=self.df["Character"],
            random_state=seed
        )

        model_evaluation_set.to_pickle(
            os.path.join(self.main_sampling_folder, "evaluation_set.pkl")
        )

        model_selection_set.to_pickle(
            os.path.join(self.main_sampling_folder, "tuning_set.pkl")
        )

    def RSKF(
        self,
        dataset,
        folds: int,
        repeat: int,
        seed: int,
        output_dir: str
    ) -> None:
        X = dataset.drop(columns="Character")
        y = dataset["Character"]

        rskf = RepeatedStratifiedKFold(
            n_splits=folds,
            n_repeats=repeat,
            random_state=seed
        )

        os.makedirs(output_dir, exist_ok=True)

        for split, (train_idx, test_idx) in enumerate(
            rskf.split(X, y), start=1
        ):

            repetition = (split - 1) // folds + 1
            fold = (split - 1) % folds + 1

            print(
                f"\r[DEBUG] Iteration: {repetition} || Fold {fold}",
                end="",
                flush=True
            )

            repetition_folder = os.path.join(
                output_dir, f"Iteration {repetition}"
            )

            fold_folder = os.path.join(
                repetition_folder, f"Fold {fold}"
            )

            os.makedirs(fold_folder, exist_ok=True)

            # Use the dataset argument, not self.df
            train_df = dataset.iloc[train_idx]
            test_df = dataset.iloc[test_idx]

            train_df.to_pickle(
                os.path.join(fold_folder, "train.pkl")
            )

            test_df.to_pickle(
                os.path.join(fold_folder, "test.pkl")
            )

        print("\n[DEBUG] RSKF completed.")

    
    def sample(
        self,
        evaluation_folds: int,
        evaluation_repeat: int,
        tuning_folds: int,
        tuning_repeat: int,
        split: tuple,
        seed: int
    ) -> None:

        # Initial stratified split
        self.split(
            split=split,
            seed=seed
        )

        # Load datasets
        evaluation_set_df = pd.read_pickle(
            os.path.join(
                self.main_sampling_folder,
                "evaluation_set.pkl"
            )
        )

        selection_set_df = pd.read_pickle(
            os.path.join(
                self.main_sampling_folder,
                "tuning_set.pkl"
            )
        )

        # Evaluation RSKF
        self.RSKF(
            dataset=evaluation_set_df,
            folds=evaluation_folds,
            repeat=evaluation_repeat,
            seed=seed,
            output_dir=os.path.join(
                self.main_sampling_folder, "evaluation"
            )
        )

        # Selection RSKF
        self.RSKF(
            dataset=selection_set_df,
            folds=tuning_folds,
            repeat=tuning_repeat,
            seed=seed,
            output_dir=os.path.join(
                self.main_sampling_folder, "tuning"
            )
        )

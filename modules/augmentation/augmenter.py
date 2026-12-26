from apply_augmentation import ApplyAugment

import pandas as pd
import os


class Augmenter:
    def __init__(self, sampledDataset: str, targetDir: str, augmentionType: str, seed: int) -> None:
        self.sampled_dataset = sampledDataset
        self.augmented_dataset_folder = targetDir
        self.augmentation_type = augmentionType
        self.seed = seed

    def _fold_dirs(self, split: str, fold: int, repeat: int):
        for iteration in range(1, repeat + 1):
            for current_fold in range(1, fold + 1):
                print(f"[{split}] iteration {iteration}/{repeat}, fold {current_fold}/{fold}", flush=True)
                sub_dir = os.path.join(split, f"Iteration {iteration}", f"Fold {current_fold}")
                input_dir = os.path.join(self.sampled_dataset, sub_dir)
                output_dir = os.path.join(self.augmented_dataset_folder, sub_dir)
                os.makedirs(output_dir, exist_ok=True)
                yield input_dir, output_dir

    def _make_augmenter(self) -> ApplyAugment:
        return ApplyAugment(
            augmentionType=self.augmentation_type,
            image_col="Image",
            strata_col="Character",
            seed=self.seed,
        )

    def augment_evaluation_set(self, fold: int, repeat: int) -> None:
        for input_dir, output_dir in self._fold_dirs("evaluation", fold, repeat):
            train_df = pd.read_pickle(os.path.join(input_dir, "train.pkl"))
            test_df = pd.read_pickle(os.path.join(input_dir, "test.pkl"))
            augmenter = self._make_augmenter()

            train_out = augmenter.augment(train_df, augment_frac=0.30)
            train_out.to_pickle(os.path.join(output_dir, "train.pkl"))

            test_outs = augmenter.augment(test_df, augment_frac=1.0)
            for name, test_copy in test_outs.items():
                test_copy.to_pickle(os.path.join(output_dir, f"test_{name}.pkl"))

    def augment_tuning_set(self, fold: int, repeat: int) -> None:
        for input_dir, output_dir in self._fold_dirs("tuning", fold, repeat):
            augmenter = self._make_augmenter()

            for filename in ("train.pkl", "test.pkl"):
                df = pd.read_pickle(os.path.join(input_dir, filename))
                augmented = augmenter.augment(df, augment_frac=0.30)
                augmented.to_pickle(os.path.join(output_dir, filename))
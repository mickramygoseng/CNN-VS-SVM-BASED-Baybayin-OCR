import albumentations as A
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Mild noise vanishes when re-binarizing, so binary images need more of it
BINARY_NOISE = A.GaussNoise(std_range=(0.25, 0.35), p=1)

PRESETS = {
    "default": {
        # Geometric
        "rotated": A.Rotate(limit=15, border_mode=cv2.BORDER_REPLICATE, p=1),
        "cropped": A.CropAndPad(percent=(-0.10, 0.0), keep_size=True, p=1), 
        "shifted": A.Affine(translate_percent=(-0.08, 0.08), border_mode=cv2.BORDER_REPLICATE, p=1),

        # Photometric
        "noisy": A.GaussNoise(std_range=(0.05, 0.15), p=1),
        "peppered": A.SaltAndPepper(amount=(0.01, 0.03), p=1),
        "pixelated": A.Downscale(
            scale_range=(0.4, 0.6),
            interpolation_pair={
                "downscale": cv2.INTER_AREA,
                "upscale": cv2.INTER_LINEAR,
            },
            p=1,
        )
    },
}


class ApplyAugment:
    def __init__(
        self,
        augmentionType: str,
        image_col: str,
        strata_col: str,
        seed: int = 42,
    ):
        if augmentionType not in PRESETS:
            raise ValueError(f"Unknown augmentation type: {augmentionType!r}")
        self.augment_type = augmentionType
        self.image_col = image_col
        self.strata_col = strata_col
        self.seed = seed
        self.transforms = {
            name: A.Compose([transform], seed=seed)
            for name, transform in PRESETS[augmentionType].items()
        }
        self.binary_noise = A.Compose([BINARY_NOISE], seed=seed)

    def _split(self, df: pd.DataFrame):
        """Stratified split: (part to augment, untouched part)."""
        return train_test_split(
            df,
            train_size=self.augment_frac,
            stratify=df[self.strata_col],
            random_state=self.seed,
        )

    def _assign(self, subset: pd.DataFrame) -> pd.Series:
        """Deal the techniques round-robin within each stratum."""
        rng = np.random.default_rng(self.seed)
        names = list(self.transforms)
        assigned = pd.Series(index=subset.index, dtype=object)
        offset = 0  # carried across strata so the overall totals stay balanced

        for _, group in subset.groupby(self.strata_col, sort=True):
            for i, idx in enumerate(rng.permutation(group.index.to_numpy())):
                assigned.loc[idx] = names[(offset + i) % len(names)]
            offset += len(group)
        return assigned

    def _augment_image(self, image: np.ndarray, name: str) -> np.ndarray:
        image = np.ascontiguousarray(image)
        transform = self.transforms[name]

        # SVM input: binary uint8 (0/1). Augment at 0/255, then re-binarize.
        if image.dtype == np.uint8 and image.max() <= 1:
            if name == "noisy":
                transform = self.binary_noise
            result = transform(image=image * 255)["image"]
            return (result > 127).astype(np.uint8)

        # CNN input: float32 (0-1), passed through as is
        if image.dtype == np.float64:
            image = image.astype(np.float32)
        return transform(image=image)["image"]

    def _full_copies(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """The original dataset plus one augmented copy per technique."""
        copies = {"original": df.assign(augmentation="original")}
        for name in self.transforms:
            copy = df.assign(augmentation=name)
            copy[self.image_col] = pd.Series(
                [self._augment_image(image, name) for image in df[self.image_col]],
                index=df.index,
                dtype=object,
            )
            copies[name] = copy
        return copies

    def augment(
        self, dataset: pd.DataFrame, augment_frac: float
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        if not 0 < augment_frac <= 1:
            raise ValueError("augment_frac must be above 0 and at most 1")
        
        self.augment_frac = augment_frac

        df = dataset.reset_index(drop=True)

        # At 100% there is nothing to split: return separate DataFrames
        if self.augment_frac == 1:
            return self._full_copies(df)

        # 1. Stratified 30:70 split
        to_augment, untouched = self._split(df)
        to_augment, untouched = to_augment.copy(), untouched.copy()

        # 2. Augment all of the 30%, spread evenly across techniques
        to_augment["augmentation"] = self._assign(to_augment)
        to_augment[self.image_col] = pd.Series(
            [
                self._augment_image(image, name)
                for image, name in zip(
                    to_augment[self.image_col], to_augment["augmentation"]
                )
            ],
            index=to_augment.index,
            dtype=object,
        )

        # 3. The 70% stays as it was
        untouched["augmentation"] = "original"

        # 4. Combine and shuffle
        combined = pd.concat([to_augment, untouched])
        return combined.sample(frac=1, random_state=self.seed).reset_index(drop=True)
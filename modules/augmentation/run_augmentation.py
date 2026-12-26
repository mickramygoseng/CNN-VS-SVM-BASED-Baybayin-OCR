from augmenter import Augmenter

# --------------------------------------------------------------------#
#           INITIALIZATION
# --------------------------------------------------------------------#
sampled_svm_dataset= "data/sampled_dataset/svm"
sampled_cnn_dataset = "data/sampled_dataset/cnn"

svm_target_dir = "data/augmented_dataset/svm"
cnn_target_dir = "data/augmented_dataset/cnn"

# For Model Evaluation
model_evaluation_folds = 5
model_evaluation_repeat = 10

# For Model Selection
model_tuning_folds = 5
model_tuning_repeat = 2

seed = 42
augmentation_type = "default"


# --------------------------------------------------------------------#
#           For SVM
# --------------------------------------------------------------------#
svm_augmenter = Augmenter(
    sampledDataset=sampled_svm_dataset,
    targetDir=svm_target_dir,
    augmentionType=augmentation_type,
    seed=seed
)
svm_augmenter.augment_evaluation_set(
    fold=model_evaluation_folds, 
    repeat=model_evaluation_repeat)

svm_augmenter.augment_tuning_set(
    fold=model_tuning_folds, 
    repeat=model_tuning_repeat)


# --------------------------------------------------------------------#
#           For CNN
# --------------------------------------------------------------------#
cnn_augmenter = Augmenter(
    sampledDataset=sampled_cnn_dataset,
    targetDir=cnn_target_dir,
    augmentionType=augmentation_type,
    seed=seed
)
cnn_augmenter.augment_evaluation_set(
    fold=model_evaluation_folds, 
    repeat=model_evaluation_repeat)

cnn_augmenter.augment_tuning_set(
    fold=model_tuning_folds, 
    repeat=model_tuning_repeat)






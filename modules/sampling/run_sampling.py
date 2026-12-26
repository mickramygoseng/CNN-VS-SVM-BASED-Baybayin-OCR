
from sampling import Sample

# --------------------------------------------------------------------#
#           INITIALIZATION
# --------------------------------------------------------------------#

svm_dataset = "data/processed_dataset/svm_dataset.pkl"
cnn_dataset = "data/processed_dataset/cnn_dataset.pkl"

svm_target_dir = "data/sampled_dataset/svm"
cnn_target_dir = "data/sampled_dataset/cnn"

seed = 42

# Initial stratified split
split = (0.30,0.70)  # % evaluation, % selection

# For Model Evaluation
model_evaluation_folds = 5
model_evaluation_repeat = 10

# For Model Selection
model_tuning_folds = 5
model_tuning_repeat = 2


# --------------------------------------------------------------------#
#                   FOR SVM
# --------------------------------------------------------------------#

svm_sample = Sample(
    mainDataset=svm_dataset,
    targetDir=svm_target_dir
)

svm_sample.sample(
    evaluation_folds=model_evaluation_folds,
    evaluation_repeat=model_evaluation_repeat,
    tuning_folds = model_tuning_folds,
    tuning_repeat = model_tuning_repeat,
    split=split,
    seed=seed
)


# --------------------------------------------------------------------#
#                   FOR CNN
# --------------------------------------------------------------------#

cnn_sample = Sample(
    mainDataset=cnn_dataset,
    targetDir=cnn_target_dir
)

cnn_sample.sample(
    evaluation_folds=model_evaluation_folds,
    evaluation_repeat=model_evaluation_repeat,
    tuning_folds = model_tuning_folds,
    tuning_repeat = model_tuning_repeat,
    split=split,
    seed=seed
)

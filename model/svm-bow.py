from sklearn.svm import LinearSVC

from evaluate import run_experiment

C_VALUES = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
CLASS_WEIGHTS = [None, "balanced"]

if __name__ == "__main__":
    run_experiment(
        model_name="svm-bow",
        feature="bow",
        estimator=LinearSVC(max_iter=20000, random_state=42),
        param_grid={"C": C_VALUES, "class_weight": CLASS_WEIGHTS},
        note="LinearSVC trên vector đếm từ (BoW)",
    )
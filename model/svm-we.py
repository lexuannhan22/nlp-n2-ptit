from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from evaluate import run_experiment

estimator = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", random_state=42)),
])
param_grid = {
    "svm__C": [0.1, 1.0, 10.0, 100.0],
    "svm__gamma": ["scale", 0.001, 0.01, 0.1],
    "svm__class_weight": [None, "balanced"],
}

if __name__ == "__main__":
    run_experiment(
        model_name="svm-we",
        feature="we",
        estimator=estimator,
        param_grid=param_grid,
        note="SVC (nhân RBF) + StandardScaler trên vector Word2Vec trung bình của câu",
    )
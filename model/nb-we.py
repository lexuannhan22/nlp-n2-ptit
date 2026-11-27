from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from evaluate import run_experiment

ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]

# Pipeline: scale về [0,1] trước (fit trên train) -> MultinomialNB sau
estimator = Pipeline([
    ("scaler", MinMaxScaler()),
    ("nb",     MultinomialNB()),
])

if __name__ == "__main__":
    run_experiment(
        model_name="nb-we",
        feature="we",
        estimator=estimator,
        param_grid={"nb__alpha": ALPHAS},
        note="MultinomialNB trên vector Word2Vec trung bình (MinMaxScaler về [0,1] trước)",
        balance_classes=True,
    )

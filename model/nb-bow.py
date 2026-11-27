from sklearn.naive_bayes import MultinomialNB

from evaluate import run_experiment

ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]   # các giá trị alpha sẽ thử

if __name__ == "__main__":
    run_experiment(
        model_name="nb-bow",
        feature="bow",
        estimator=MultinomialNB(),
        param_grid={"alpha": ALPHAS},
        note="MultinomialNB trên vector đếm từ (BoW)",
        balance_classes=True,
    )

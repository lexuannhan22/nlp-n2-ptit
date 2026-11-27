from sklearn.naive_bayes import MultinomialNB

from evaluate import run_experiment

ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]

if __name__ == "__main__":
    run_experiment(
        model_name="nb-tfidf",
        feature="tfidf",
        estimator=MultinomialNB(),
        param_grid={"alpha": ALPHAS},
        note="MultinomialNB trên vector TF-IDF",
        balance_classes=True,
    )

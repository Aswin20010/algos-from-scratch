import numpy as np
from algos_from_scratch.logistic_regression import LogisticRegression

def test_logistic_regression_simple_or():
    # OR gate dataset
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    y = np.array([0,1,1,1])

    model = LogisticRegression(lr=0.1, epochs=2000)
    model.fit(X, y)
    preds = model.predict(X)

    assert np.array_equal(preds, y)

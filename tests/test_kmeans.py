import numpy as np
from algos_from_scratch.kmeans import KMeans

def test_kmeans_simple_clusters():
    # Two distinct clusters
    X = np.vstack((
        np.random.randn(10, 2) + np.array([0, 0]),
        np.random.randn(10, 2) + np.array([5, 5])
    ))

    model = KMeans(k=2, max_iter=100)
    model.fit(X)

    # Check we got 2 clusters
    assert len(np.unique(model.labels)) == 2
    assert model.centroids.shape == (2, 2)

    # Predict should return 0 or 1 for each sample
    preds = model.predict(X)
    assert set(preds).issubset({0, 1})

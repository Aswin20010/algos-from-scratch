import numpy as np

class KMeans:
    """
    KMeans clustering (unsupervised learning) implemented from scratch using NumPy.

    Math:
    - Objective: Minimize within-cluster variance
        J = Σ (xᵢ - μc)²
        where μc = cluster centroid of point xᵢ

    - Algorithm (Lloyd’s Algorithm):
        1. Initialize k centroids randomly from data
        2. Repeat until convergence or max_iter:
            a. Assign each point to nearest centroid
            b. Recompute centroids as mean of assigned points

    Args:
        k (int): number of clusters
        max_iter (int): maximum number of iterations
        tol (float): tolerance for centroid shift to declare convergence
    """

    def __init__(self, k: int = 2, max_iter: int = 100, tol: float = 1e-4):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.centroids = None
        self.labels = None

    def fit(self, X: np.ndarray):
        """
        Fit KMeans clustering on dataset X.
        Args:
            X (np.ndarray): shape (m, n) data points
        """
        m, n = X.shape

        # Randomly choose k unique points as initial centroids
        rng = np.random.default_rng()
        indices = rng.choice(m, size=self.k, replace=False)
        self.centroids = X[indices]

        for _ in range(self.max_iter):
            # Assign labels based on closest centroid
            distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
            labels = np.argmin(distances, axis=1)

            # Compute new centroids
            new_centroids = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else self.centroids[i]
                                      for i in range(self.k)])

            # Check for convergence
            if np.linalg.norm(new_centroids - self.centroids) < self.tol:
                break

            self.centroids = new_centroids

        self.labels = labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Assign clusters for new data points.
        """
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)

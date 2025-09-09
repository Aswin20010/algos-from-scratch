# algos-from-scratch ⚡  

![tests](https://img.shields.io/badge/tests-passing-brightgreen)  
![license](https://img.shields.io/badge/license-MIT-blue)  

Implementations of **classic algorithms and ML models from scratch** (using only Python + NumPy).  
This project demonstrates **CS fundamentals and mathematical reasoning** behind algorithms.  

---

## 🚀 Features  
- **Sorting** → Bubble, Merge, Quick, Heap  
- **Graphs** → BFS, DFS, Dijkstra  
- **Dynamic Programming** → Fibonacci, Knapsack, LIS  
- **Machine Learning (NumPy only)** → Logistic Regression, KMeans  

---

## 📦 Installation  
Clone the repo and install in editable mode:  

```bash
git clone https://github.com/yourusername/algos-from-scratch.git
cd algos-from-scratch
pip install -e .
```

## Quickstart
```
from algos_from_scratch.sorting import quick_sort
from algos_from_scratch.graph import bfs, dijkstra
from algos_from_scratch.dp import fib_tab, knapsack, lis
from algos_from_scratch.logistic_regression import LogisticRegression
from algos_from_scratch.kmeans import KMeans
import numpy as np

# Sorting
arr = [5, 2, 9, 1, 5, 6]
print("Quick Sort:", quick_sort(arr))

# Graph BFS + Dijkstra
graph = {0:[1,2], 1:[2], 2:[0,3], 3:[3]}
print("BFS starting at 2:", bfs(graph, 2))

weighted_graph = {
    0: [(1, 4), (2, 1)],
    1: [(3, 1)],
    2: [(1, 2), (3, 5)],
    3: []
}
print("Dijkstra from 0:", dijkstra(weighted_graph, 0))

# Dynamic Programming
print("Fib(10):", fib_tab(10))
print("Knapsack:", knapsack([1,2,3],[6,10,12], 5))
print("LIS:", lis([10,9,2,5,3,7,101,18]))

# Logistic Regression (AND gate)
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,0,0,1])
model = LogisticRegression(lr=0.1, epochs=2000)
model.fit(X,y)
print("LogReg Predictions:", model.predict(X))

# KMeans (two clusters)
X = np.vstack((
    np.random.randn(10,2) + np.array([0,0]),
    np.random.randn(10,2) + np.array([5,5])
))
kmeans = KMeans(k=2, max_iter=100)
kmeans.fit(X)
print("KMeans Centroids:", kmeans.centroids)

```
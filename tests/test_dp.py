from algos_from_scratch.dp import fib_recursive, fib_memo, fib_tab, knapsack, lis

def test_fibonacci():
    assert fib_recursive(5) == 5
    assert fib_memo(10) == 55
    assert fib_tab(15) == 610

def test_knapsack():
    weights = [1, 2, 3]
    values = [6, 10, 12]
    capacity = 5
    assert knapsack(weights, values, capacity) == 22  # items 2+3

def test_lis():
    arr = [10, 9, 2, 5, 3, 7, 101, 18]
    assert lis(arr) == 4  # [2,3,7,101]

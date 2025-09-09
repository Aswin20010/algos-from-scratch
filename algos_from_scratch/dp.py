from typing import List

def fib_recursive(n: int) -> int:
    """
    Fibonacci using plain recursion.
    Time Complexity: O(2^n)
    Space Complexity: O(n) (stack frames)
    """
    if n <= 1:
        return n
    return fib_recursive(n - 1) + fib_recursive(n - 2)


def fib_memo(n: int, memo=None) -> int:
    """
    Fibonacci using recursion + memoization (Top-Down DP).
    Time Complexity: O(n)
    Space Complexity: O(n) (stack + memo dict)
    """
    if memo is None:
        memo = {}
    if n in memo:
        return memo[n]
    if n <= 1:
        memo[n] = n
    else:
        memo[n] = fib_memo(n - 1, memo) + fib_memo(n - 2, memo)
    return memo[n]


def fib_tab(n: int) -> int:
    """
    Fibonacci using bottom-up tabulation.
    Time Complexity: O(n)
    Space Complexity: O(n)
    """
    if n <= 1:
        return n
    dp: List[int] = [0, 1] + [0] * (n - 1)
    for i in range(2, n + 1):
        dp[i] = dp[i - 1] + dp[i - 2]
    return dp[n]

def knapsack(weights: List[int], values: List[int], capacity: int) -> int:
    """
    0/1 Knapsack Problem (Dynamic Programming).
    Args:
        weights: list of item weights
        values: list of item values
        capacity: max capacity of knapsack

    Returns:
        Maximum total value achievable.

    Recurrence:
        dp[i][w] = max(dp[i-1][w], values[i-1] + dp[i-1][w-weights[i-1]])
    Time Complexity: O(n * capacity)
    Space Complexity: O(n * capacity)
    """
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        for w in range(capacity + 1):
            if weights[i - 1] <= w:
                dp[i][w] = max(dp[i - 1][w],
                               values[i - 1] + dp[i - 1][w - weights[i - 1]])
            else:
                dp[i][w] = dp[i - 1][w]
    return dp[n][capacity]

def lis(nums: List[int]) -> int:
    """
    Longest Increasing Subsequence (LIS).
    Args:
        nums: list of integers

    Returns:
        Length of LIS.

    Recurrence:
        dp[i] = 1 + max(dp[j]) for all j < i and nums[j] < nums[i]
    Time Complexity: O(n^2)
    Space Complexity: O(n)
    """
    if not nums:
        return 0

    n = len(nums)
    dp = [1] * n

    for i in range(1, n):
        for j in range(i):
            if nums[j] < nums[i]:
                dp[i] = max(dp[i], dp[j] + 1)

    return max(dp)

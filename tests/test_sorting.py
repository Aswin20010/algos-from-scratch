import pytest
from algos_from_scratch.sorting import bubble_sort, quick_sort, merge_sort, heap_sort

@pytest.mark.parametrize("func", [bubble_sort, quick_sort, merge_sort, heap_sort])
def test_sorting_algorithms(func):
    arr = [5, 2, 9, 1, 5, 6]
    expected = sorted(arr)
    assert func(arr) == expected

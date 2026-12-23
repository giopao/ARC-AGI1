import numpy as np
from rows import identify_rows, Row

def run_tests():
    # Test 1: Solid Block / Rectangle Decomposition & Black Exclusion
    # A 2x3 block of color 2 should yield 2 separate rows of length 3.
    # A black (0) row of length 3 should be ignored.
    grid_1 = np.array([
        [0, 0, 0],
        [2, 2, 2],
        [2, 2, 2],
        [1, 0, 0],  # Single cell of color 1 (length 1 -> ignored)
    ])
    where_1 = np.ones_like(grid_1, dtype=bool)
    res_1 = identify_rows(grid_1, where_1)

    assert len(res_1) == 2
    assert res_1[0] == Row("Rows", 3, 2, 1, 2, [(1, 0), (1, 1), (1, 2)])
    assert res_1[1] == Row("Rows", 3, 2, 2, 2, [(2, 0), (2, 1), (2, 2)])

    # Test 2: Adjacent Different-Color Rows on the Same Horizontal Line & Border Touching
    grid_2 = np.array([
        [3, 3, 4, 4, 4], # Color 3 (len 2) attached to Color 4 (len 3) touching borders
        [5, 0, 5, 0, 5], # Alternating single cells -> 0 rows
    ])
    where_2 = np.ones_like(grid_2, dtype=bool)
    res_2 = identify_rows(grid_2, where_2)

    assert len(res_2) == 2
    assert res_2[0] == Row("Rows", 2, 3, 0, 1, [(0, 0), (0, 1)])
    assert res_2[1] == Row("Rows", 3, 4, 0, 4, [(0, 2), (0, 3), (0, 4)])

    # Test 3: Complex Shapes (T-shape and L-shape) & Masking (where_grid)
    # T-shape of color 8: top bar length 3, vertical stem has single cells (ignored)
    # L-shape of color 7: vertical stem has single cells, bottom bar length 3
    grid_3 = np.array([
        [8, 8, 8, 0, 7, 0, 0],
        [0, 8, 0, 0, 7, 0, 0],
        [0, 8, 0, 0, 7, 7, 7],
    ])
    where_3 = np.ones_like(grid_3, dtype=bool)
    # Mask out the middle cell of the top T-bar (0, 1) -> splits it into three 1-cell pieces (0 rows)
    where_3[0, 1] = False

    res_3 = identify_rows(grid_3, where_3)
    assert len(res_3) == 1
    assert res_3[0] == Row("Rows", 3, 7, 2, 6, [(2, 4), (2, 5), (2, 6)])

    # Test 4: Non-zero Background Independence
    # Background is color 9; all horizontal stretches of 9 are valid rows
    grid_4 = np.array([
        [9, 9, 9],
        [9, 1, 9],
    ])
    where_4 = np.ones_like(grid_4, dtype=bool)
    res_4 = identify_rows(grid_4, where_4)
    assert len(res_4) == 1
    assert res_4[0] == Row("Rows", 3, 9, 0, 2, [(0, 0), (0, 1), (0, 2)])

    print("All tests passed successfully!")


if __name__ == "__main__":
    run_tests()

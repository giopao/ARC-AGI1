import numpy as np
from cells import identify_cells, Cell

def run_tests():
    # Test 1: Basic isolation, borders, and touching different colors
    grid_1 = np.array([
        [2, 0, 0, 3], # (0,0) red on corner; (0,3) green on corner
        [0, 5, 0, 4], # (1,1) gray isolated; (1,3) yellow touching green (0,3) -> both valid!
        [0, 0, 0, 0],
        [7, 0, 8, 8]  # (3,0) orange on corner; (3,2)-(3,3) azure horizontal domino -> invalid
    ])
    where_1 = np.ones_like(grid_1, dtype=bool)
    res_1 = identify_cells(grid_1, where_1)

    assert len(res_1) == 5, f"Expected 5 cells, got {len(res_1)}"
    assert res_1[0] == Cell("Cells", 2, [(0, 0)])
    assert res_1[1] == Cell("Cells", 3, [(0, 3)])
    assert res_1[2] == Cell("Cells", 5, [(1, 1)])
    assert res_1[3] == Cell("Cells", 4, [(1, 3)])
    assert res_1[4] == Cell("Cells", 7, [(3, 0)])

    # Test 2: Diagonal touching (must invalidate both cells)
    grid_2 = np.array([
        [6, 0, 0],
        [0, 6, 0], # Diagonally touches (0,0) -> neither is a cell
        [0, 0, 9]  # Isolated maroon cell
    ])
    where_2 = np.ones_like(grid_2, dtype=bool)
    res_2 = identify_cells(grid_2, where_2)

    assert len(res_2) == 1
    assert res_2[0] == Cell("Cells", 9, [(2, 2)])

    # Test 3: Non-black background independence
    # Background is color 1 (blue), isolated cell is color 2 (red)
    grid_3 = np.array([
        [1, 1, 1],
        [1, 2, 1], # (1,1) is surrounded by 1s, which is != 2 -> valid cell!
        [1, 1, 1]
    ])
    where_3 = np.ones_like(grid_3, dtype=bool)
    res_3 = identify_cells(grid_3, where_3)

    assert len(res_3) == 1
    assert res_3[0] == Cell("Cells", 2, [(1, 1)])

    # Test 4: `where_grid` masking behavior
    # (0,0) is a valid cell in `grid`, but masked out by `where_grid`.
    # (1,2) is inside `where_grid`, but touches (0,2) of the same color outside `where_grid` -> invalid!
    grid_4 = np.array([
        [3, 0, 4],
        [0, 0, 4],
        [0, 5, 0]
    ])
    where_4 = np.array([
        [False, False, False],
        [True,  True,  True],
        [True,  True,  True]
    ])
    res_4 = identify_cells(grid_4, where_4)

    assert len(res_4) == 1
    assert res_4[0] == Cell("Cells", 5, [(2, 1)])

    # Test 5: All black grid returns empty dictionary
    grid_5 = np.zeros((3, 3), dtype=int)
    where_5 = np.ones((3, 3), dtype=bool)
    assert identify_cells(grid_5, where_5) == {}

    print("All tests passed successfully!")

if __name__ == "__main__":
    run_tests()

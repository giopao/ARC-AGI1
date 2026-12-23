import numpy as np
from columns import identify_columns

def run_tests():
    # Test 1: Solid 3x3 monochrome block (must decompose into 3 touching columns)
    grid_block = np.array([
        [0, 0, 0, 0, 0],
        [0, 2, 2, 2, 0],
        [0, 2, 2, 2, 0],
        [0, 2, 2, 2, 0],
        [0, 0, 0, 0, 0],
    ], dtype=int)
    mask_all = np.ones_like(grid_block, dtype=bool)
    res1 = identify_columns(grid_block, mask_all)
    assert len(res1) == 3, f"Expected 3 columns in 3x3 block, got {len(res1)}"
    assert all(col.length == 3 and col.color == 2 and col.end_row == 3 for col in res1.values())
    assert [col.column_index for col in res1.values()] == [1, 2, 3]

    # Test 2: Stacked columns of different colors on the same vertical line & single-cell filtering
    grid_stacked = np.array([
        [5], # Length 1 -> ignored
        [3], # Start of color 3
        [3], # End of color 3 (length 2, rows 1..2)
        [8], # Start of color 8
        [8], # Middle of color 8
        [8], # End of color 8 (length 3, rows 3..5)
    ], dtype=int)
    res2 = identify_columns(grid_stacked, np.ones_like(grid_stacked, dtype=bool))
    assert len(res2) == 2
    assert res2[0].color == 3 and res2[0].length == 2 and res2[0].coordinates == [(1, 0), (2, 0)]
    assert res2[1].color == 8 and res2[1].length == 3 and res2[1].coordinates == [(3, 0), (4, 0), (5, 0)]

    # Test 3: Composite shapes (T-shape and U-shape)
    # T-shape of color 4: top bar at row 0 (cols 0,1,2 -> length 1 each), stem at col 1 (rows 0,1,2 -> length 3)
    grid_t = np.array([
        [4, 4, 4],
        [0, 4, 0],
        [0, 4, 0],
    ], dtype=int)
    res3 = identify_columns(grid_t, np.ones_like(grid_t, dtype=bool))
    assert len(res3) == 1, "Only the central stem of the T-shape has vertical length >= 2"
    assert res3[0].column_index == 1 and res3[0].length == 3

    # U-shape of color 6: left wall (col 0, len 3), bottom bridge (col 1, len 1), right wall (col 2, len 3)
    grid_u = np.array([
        [6, 0, 6],
        [6, 0, 6],
        [6, 6, 6],
    ], dtype=int)
    res4 = identify_columns(grid_u, np.ones_like(grid_u, dtype=bool))
    assert len(res4) == 2, "Left and right walls of U-shape should be detected"
    assert [c.column_index for c in res4.values()] == [0, 2]

    # Test 4: where_grid masking splits a vertical line and excludes masked cells
    grid_masked = np.array([
        [7, 9],[7, 9],
        [7, 9],
        [7, 9],
        [7, 9],
    ], dtype=int)
    where_masked = np.array([
        [True,  False],
        [True,  False],
        [False, True],   # Breaks col 0 into two length-2 columns (rows 0-1 and rows 3-4)
        [True,  True],
        [True,  True],   # Col 1 has length 3 (rows 2-4)
    ], dtype=bool)
    res5 = identify_columns(grid_masked, where_masked)
    assert len(res5) == 3
    assert res5[0].coordinates == [(0, 0), (1, 0)]
    assert res5[1].coordinates == [(3, 0), (4, 0)]
    assert res5[2].coordinates == [(2, 1), (3, 1), (4, 1)]
    assert res5[2].abstract_description == "Columns"

    print("All tests passed successfully!")


if __name__ == "__main__":
    run_tests()

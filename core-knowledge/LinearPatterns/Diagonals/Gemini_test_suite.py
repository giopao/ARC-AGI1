import numpy as np
from diagonals import identify_diagonals

def run_tests():
    # Test 1: Standard Main & Anti-diagonals, Black filtering, Single-cell filtering
    grid1 = np.array([
        [2, 0, 0, 3],
        [0, 2, 3, 0],
        [0, 3, 2, 0],
        [3, 0, 0, 5], # (3,3)=5 is isolated (length 1 -> ignored)
    ])
    where1 = np.ones_like(grid1, dtype=bool)
    res1 = identify_diagonals(grid1, where1)
    assert len(res1) == 2
    assert res1[0].type == "Main-diagonals"
    assert res1[0].color == 2
    assert res1[0].length == 3
    assert res1[0].intercept == 0
    assert res1[0].first_cell == (0, 0)
    assert res1[0].last_cell == (2, 2)

    assert res1[1].type == "Anti-diagonals"
    assert res1[1].color == 3
    assert res1[1].length == 4
    assert res1[1].intercept == 3
    assert res1[1].first_cell == (3, 0)  # Lowest col = 0
    assert res1[1].last_cell == (0, 3)   # Highest col = 3

    # Test 2: Two diagonals of different colors on the exact same line (Constraint 4)
    grid2 = np.array([
        [4, 0, 0, 0],
        [0, 4, 0, 0],
        [0, 0, 7, 0],
        [0, 0, 0, 7],
    ])
    res2 = identify_diagonals(grid2, np.ones_like(grid2, dtype=bool))
    assert len(res2) == 2
    assert (res2[0].color, res2[0].length, res2[0].intercept) == (4, 2, 0)
    assert (res2[1].color, res2[1].length, res2[1].intercept) == (7, 2, 0)

    # Test 3: 2x2 Solid Block (Constraints 2, 3, 10)
    # Contains 1 main diagonal (k=0, len=2) and 1 anti-diagonal (k=1, len=2)
    grid3 = np.array([
        [6, 6],
        [6, 6],
    ])
    res3 = identify_diagonals(grid3, np.ones_like(grid3, dtype=bool))
    assert len(res3) == 2
    assert res3[0].type == "Main-diagonals" and res3[0].coordinates == [(0, 0), (1, 1)]
    assert res3[1].type == "Anti-diagonals" and res3[1].coordinates == [(0, 1), (1, 0)]

    # Test 4: Submatrix masking via `where_grid`
    # Masking out (1, 1) splits a length-3 diagonal into two length-1 cells -> 0 diagonals
    where_masked = np.array([
        [True,  True,  True,  True],
        [True,  False, True,  True],
        [True,  True,  True,  True],
        [True,  True,  True,  True],
    ])
    res4 = identify_diagonals(grid1, where_masked)
    # Only the anti-diagonal (color 3) remains intact because (1,1) was not on it
    assert len(res4) == 1
    assert res4[0].color == 3

    print("All tests passed successfully!")


if __name__ == "__main__":
    run_tests()

from rows import find_rows

def run_tests():
    # Test 1: Solid Rectangle Block (Constraints 2, 3, 10)
    # A 3x4 block of color 2 should yield 3 separate rows of length 4.
    grid_rect = [
        [0, 0, 0, 0, 0, 0],
        [0, 2, 2, 2, 2, 0],
        [0, 2, 2, 2, 2, 0],
        [0, 2, 2, 2, 2, 0],
        [0, 0, 0, 0, 0, 0],
    ]
    res_rect = find_rows(grid_rect)
    assert len(res_rect) == 3
    for row in res_rect.values():
        assert row.abstract_description == "Rows"
        assert row.length == 4
        assert row.color == 2

    # Test 2: Adjacent Different Colors on Same Line & Borders (Constraints 4 & 6)
    grid_adjacent = [[3, 3, 4, 4, 4, 1]]  # Color 1 at end has length 1 -> ignored
    res_adj = find_rows(grid_adjacent)
    assert len(res_adj) == 2
    assert res_adj["row_0"].color == 3 and res_adj["row_0"].length == 2
    assert res_adj["row_1"].color == 4 and res_adj["row_1"].length == 3

    # Test 3: T-Shape and Single-Cell Width Filtering (Constraints 7 & 10)
    # Top bar of T has length 3 (valid), vertical stem has width 1 (ignored)
    grid_t_shape = [
        [5, 5, 5],
        [0, 5, 0],
        [0, 5, 0],
    ]
    res_t = find_rows(grid_t_shape)
    assert len(res_t) == 1
    assert res_t["row_0"].length == 3
    assert res_t["row_0"].row_index == 0

    # Test 4: U-Shape & L-Shape (Constraint 10)
    # U-shape: top two tips have width 1 (ignored), bottom base has width 3 (valid)
    grid_u_shape = [
        [7, 0, 7],
        [7, 0, 7],
        [7, 7, 7],
    ]
    res_u = find_rows(grid_u_shape)
    assert len(res_u) == 1
    assert res_u["row_0"].row_index == 2
    assert res_u["row_0"].length == 3

    # Test 5: Non-Black Background Independence & Black Exclusion (Constraints 8 & 9)
    # Grid is mostly color 8 ("background"), with a black (0) row of length 3 inside
    grid_bg = [
        [8, 8, 8, 8],
        [8, 0, 0, 0],
        [8, 8, 8, 8],
    ]
    res_bg = find_rows(grid_bg)
    # Row 0: [8,8,8,8] (len 4)
    # Row 1: [8] (len 1 -> ignored), [0,0,0] (black -> ignored)
    # Row 2: [8,8,8,8] (len 4)
    assert len(res_bg) == 2
    assert res_bg["row_0"].length == 4 and res_bg["row_0"].color == 8
    assert res_bg["row_1"].length == 4 and res_bg["row_1"].color == 8

    print("All tests passed successfully!")


if __name__ == "__main__":
    run_tests()


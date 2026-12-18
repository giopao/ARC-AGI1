from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class Row:
    abstract_description: str
    length: int
    color: int
    row_index: int
    end_col: int
    coordinates: List[Tuple[int, int]]


def identify_rows(
    grid: np.ndarray, where_grid: np.ndarray
) -> Dict[int, Row]:
    """
    Identifies horizontal single-color rows of thickness 1 and length >= 2
    within the masked region of an ARC-AGI-style grid using a vertical-slice RLE scan.
    """
    if grid.shape != where_grid.shape:
        raise ValueError("grid and where_grid must have the exact same dimensions.")
    if grid.ndim != 2:
        raise ValueError("Inputs must be 2D matrices.")

    num_rows, num_cols = grid.shape
    rows_dict: Dict[int, Row] = {}
    row_id_counter = 0

    # Active runs mapped by row_index -> (color, start_col, length)
    active_runs: Dict[int, Tuple[int, int, int]] = {}

    def finalize_run(r_idx: int, color: int, start_c: int, length: int) -> None:
        nonlocal row_id_counter
        # Constraints: length >= 2 and color != 0 (exclude black)
        if length >= 2 and color != 0:
            end_c = start_c + length - 1
            coords = [(r_idx, c) for c in range(start_c, end_c + 1)]
            rows_dict[row_id_counter] = Row(
                abstract_description="Rows",
                length=length,
                color=int(color),
                row_index=r_idx,
                end_col=end_c,
                coordinates=coords,
            )
            row_id_counter += 1

    # Step 1: Iterate column by column (vertical slices)
    for col in range(num_cols):
        grid_slice = grid[:, col]
        mask_slice = where_grid[:, col]

        # Step 2: Perform 1D Run-Length Encoding down the current vertical slice
        r = 0
        while r < num_rows:
            is_valid = bool(mask_slice[r])
            curr_val = int(grid_slice[r]) if is_valid else -1

            # Find the vertical extent of identical (is_valid, curr_val)
            run_end = r + 1
            while run_end < num_rows:
                next_valid = bool(mask_slice[run_end])
                next_val = int(grid_slice[run_end]) if next_valid else -1
                if next_valid == is_valid and next_val == curr_val:
                    run_end += 1
                else:
                    break

            # Step 3: Process every horizontal track r_idx within this vertical RLE segment
            for r_idx in range(r, run_end):
                if not is_valid or curr_val == 0:
                    # Masked-out cell or black cell breaks any active horizontal run
                    if r_idx in active_runs:
                        prev_color, start_c, length = active_runs.pop(r_idx)
                        finalize_run(r_idx, prev_color, start_c, length)
                else:
                    if r_idx in active_runs:
                        prev_color, start_c, length = active_runs[r_idx]
                        if prev_color == curr_val:
                            # Extend the existing horizontal row
                            active_runs[r_idx] = (prev_color, start_c, length + 1)
                        else:
                            # Color changed on the same horizontal line: finalize old, start new
                            finalize_run(r_idx, prev_color, start_c, length)
                            active_runs[r_idx] = (curr_val, col, 1)
                    else:
                        # Start a new horizontal run
                        active_runs[r_idx] = (curr_val, col, 1)

            r = run_end

    # Step 4: Flush any runs that reached the right border of the grid
    for r_idx in sorted(active_runs.keys()):
        prev_color, start_c, length = active_runs[r_idx]
        finalize_run(r_idx, prev_color, start_c, length)

    return rows_dict

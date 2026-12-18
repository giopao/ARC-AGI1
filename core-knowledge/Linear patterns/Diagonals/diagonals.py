from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from numpy.typing import NDArray


@dataclass
class Diagonal:
    abstract_description: str
    type: str
    intercept: int
    length: int
    color: int
    first_cell: Tuple[int, int]
    last_cell: Tuple[int, int]
    coordinates: List[Tuple[int, int]]


def identify_diagonals(
    grid: NDArray[np.int_], where_grid: NDArray[np.bool_]
) -> Dict[int, Diagonal]:
    """
    Identifies all main diagonals and anti-diagonals of single non-black colors
    within the masked regions of a 2D ARC-AGI style grid using 1D Run-Length Encoding.
    """
    if grid.shape != where_grid.shape:
        raise ValueError("grid and where_grid must have the exact same dimensions.")

    rows, cols = grid.shape
    if rows == 0 or cols == 0:
        return {}

    # Create a working grid where unmasked cells (where_grid == False) are set to -1.
    # Since valid ARC colors are 0..9, -1 acts as an unambiguous boundary/break marker.
    masked_grid = np.where(where_grid, grid, -1)

    diagonals_found: Dict[int, Diagonal] = {}
    diag_id = 0

    def process_1d_slice(
        values: NDArray[np.int_],
        coords: List[Tuple[int, int]],
        diag_type: str,
        k: int,
    ) -> None:
        nonlocal diag_id
        n = len(values)
        if n < 2:
            return

        # 1D Run-Length Encoding (RLE) using vectorized numpy operations
        # Find indices where the color changes from one cell to the next
        change_indices = np.flatnonzero(values[:-1] != values[1:]) + 1
        run_starts = np.concatenate(([0], change_indices))
        run_ends = np.concatenate((change_indices, [n]))

        for start, end in zip(run_starts, run_ends):
            length = int(end - start)
            color = int(values[start])

            # Constraint 7: Must have at least 2 cells
            # Constraint 9: Ignore black (color 0) and masked-out cells (-1)
            if length >= 2 and color > 0:
                run_coords = coords[start:end]

                # Constraint 12 (f & g): Lowest and highest abscissa (column index)
                # Note: For main diagonals, col increases strictly with index.
                # For anti-diagonals extracted via fliplr, col decreases with index.
                first_cell = min(run_coords, key=lambda c: c[1])
                last_cell = max(run_coords, key=lambda c: c[1])

                diagonals_found[diag_id] = Diagonal(
                    abstract_description="Diagonals",
                    type=diag_type,
                    intercept=int(k),
                    length=length,
                    color=color,
                    first_cell=first_cell,
                    last_cell=last_cell,
                    coordinates=run_coords,
                )
                diag_id += 1

    # 1. Scan Main Diagonals: col = row + k  =>  k = col - row
    # In numpy.diagonal(offset), offset = col - row = k
    for k in range(-(rows - 1), cols):
        diag_vals = np.diagonal(masked_grid, offset=k)
        if len(diag_vals) < 2:
            continue

        start_row = max(0, -k)
        start_col = max(0, k)
        diag_coords = [
            (start_row + i, start_col + i) for i in range(len(diag_vals))
        ]
        process_1d_slice(diag_vals, diag_coords, "Main-diagonals", k)

    # 2. Scan Anti-Diagonals: col = -row + k  =>  k = row + col
    # Flipping the grid horizontally maps column `col` to `flipped_col = (cols - 1) - col`.
    # The numpy offset on the flipped grid is:
    # offset = flipped_col - row = (cols - 1 - col) - row = (cols - 1) - k
    flipped_grid = np.fliplr(masked_grid)
    for k in range(0, rows + cols - 1):
        offset = (cols - 1) - k
        diag_vals = np.diagonal(flipped_grid, offset=offset)
        if len(diag_vals) < 2:
            continue

        start_row = max(0, k - (cols - 1))
        start_col = min(cols - 1, k)
        diag_coords = [
            (start_row + i, start_col - i) for i in range(len(diag_vals))
        ]
        process_1d_slice(diag_vals, diag_coords, "Anti-diagonals", k)

    return diagonals_found

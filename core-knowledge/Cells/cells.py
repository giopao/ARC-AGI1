import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass
class Cell:
    abstract_description: str
    color: int
    coordinates: List[Tuple[int, int]]

def identify_cells(grid: np.ndarray, where_grid: np.ndarray) -> Dict[int, Cell]:
    """
    Identifies isolated single-pixel "cells" in `grid` where `where_grid` is True.
    """
    if grid.shape != where_grid.shape:
        raise ValueError("`grid` and `where_grid` must have the exact same dimensions.")
    if grid.ndim != 2:
        raise ValueError("Input `grid` must be a 2D array.")

    rows, cols = grid.shape
    detected_cells: Dict[int, Cell] = {}
    cell_id = 0

    # Define 8-connectivity neighbor offsets (orthogonal and diagonal)
    neighbors_8 = [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1)
    ]

    # Iterate through all coordinates in row-major order
    for r in range(rows):
        for c in range(cols):
            # 1. Check if the coordinate is inside the active search mask
            if not where_grid[r, c]:
                continue

            color = int(grid[r, c])

            # 2. Exclude black cells (color 0 in ARC-AGI)
            if color == 0:
                continue

            # 3. Verify 8-connectivity isolation in the full `grid`
            is_isolated = True
            for dr, dc in neighbors_8:
                nr, nc = r + dr, c + dc
                
                # Ensure neighbor is within grid boundaries (allows cells on borders)
                if 0 <= nr < rows and 0 <= nc < cols:
                    # If any neighbor shares the same color, it's not an isolated cell
                    if int(grid[nr, nc]) == color:
                        is_isolated = False
                        break

            # 4. If isolated, record the cell object
            if is_isolated:
                detected_cells[cell_id] = Cell(
                    abstract_description="Cells",
                    color=color,
                    coordinates=[(r, c)]
                )
                cell_id += 1

    return detected_cells

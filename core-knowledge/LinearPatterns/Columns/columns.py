from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from numpy.typing import NDArray


@dataclass
class Column:
    """Represents a vertical 1-cell-thick monochrome column in an ARC-AGI grid."""
    abstract_description: str
    length: int
    color: int
    column_index: int
    end_row: int
    coordinates: List[Tuple[int, int]]


def identify_columns(
    grid: NDArray[np.integer],
    where_grid: NDArray[np.bool_]
) -> Dict[int, Column]:
    """
    Identifies all vertical columns in `grid` where `where_grid` is True
    using a 1D Run-Length Encoding (RLE) scan per vertical slice.

    Args:
        grid: 2D integer NDArray with values in [0, 9] (0 = black).
        where_grid: 2D boolean NDArray with the same shape as `grid`.

    Returns:
        A dictionary mapping sequential integer IDs (0, 1, ...) to Column objects.
    """
    if grid.shape != where_grid.shape:
        raise ValueError(
            f"Shape mismatch: grid {grid.shape} vs where_grid {where_grid.shape}"
        )
    if grid.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {grid.ndim}D")

    rows, cols = grid.shape
    columns_dict: Dict[int, Column] = {}
    col_obj_id = 0

    # Scan each vertical slice (column_index) independently from left to right
    for c in range(cols):
        grid_slice = grid[:, c]
        mask_slice = where_grid[:, c]

        # 1D Run-Length Encoding state variables
        current_color: int | None = None
        start_row: int = 0

        for r in range(rows):
            is_active = bool(mask_slice[r])
            cell_color = int(grid_slice[r])

            # Treat masked-out cells (False) and black cells (0) as run breakers
            valid_cell = is_active and (cell_color != 0)

            if valid_cell:
                if current_color is None:
                    # Start a new run
                    current_color = cell_color
                    start_row = r
                elif cell_color != current_color:
                    # Color changed: finalize the previous run, then start a new one
                    run_length = r - start_row
                    if run_length >= 2:
                        columns_dict[col_obj_id] = Column(
                            abstract_description="Columns",
                            length=run_length,
                            color=current_color,
                            column_index=c,
                            end_row=r - 1,
                            coordinates=[(row_i, c) for row_i in range(start_row, r)],
                        )
                        col_obj_id += 1

                    current_color = cell_color
                    start_row = r
                # If cell_color == current_color, the run continues automatically
            else:
                # Hit a black cell (0) or where_grid == False: finalize any active run
                if current_color is not None:
                    run_length = r - start_row
                    if run_length >= 2:
                        columns_dict[col_obj_id] = Column(
                            abstract_description="Columns",
                            length=run_length,
                            color=current_color,
                            column_index=c,
                            end_row=r - 1,
                            coordinates=[(row_i, c) for row_i in range(start_row, r)],
                        )
                        col_obj_id += 1
                    current_color = None

        # Flush any active run that reaches the bottom border of the grid
        if current_color is not None:
            run_length = rows - start_row
            if run_length >= 2:
                columns_dict[col_obj_id] = Column(
                    abstract_description="Columns",
                    length=run_length,
                    color=current_color,
                    column_index=c,
                    end_row=rows - 1,
                    coordinates=[(row_i, c) for row_i in range(start_row, rows)],
                )
                col_obj_id += 1

    return columns_dict

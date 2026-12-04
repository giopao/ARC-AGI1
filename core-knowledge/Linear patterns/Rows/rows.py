from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class Row:
    """Represents a horizontal monocolor row structure in an ARC-AGI matrix."""

    length: int
    color: int
    row_index: int
    start_col: int
    end_col: int
    coordinates: List[Tuple[int, int]]
    abstract_description: str = field(default="Rows", init=False)


def find_rows(matrix: List[List[int]]) -> Dict[str, Row]:
    """Identifies all horizontal monocolor rows of length >= 2 (excluding color 0)

    within a 2D integer matrix.

    Args:
        matrix: A 2D list of integers (0-9), where 0 represents black.

    Returns:
        A dictionary mapping unique row IDs (e.g., "row_0") to Row objects.
    """
    if not matrix or not matrix[0]:
        return {}

    num_rows = len(matrix)
    num_cols = len(matrix[0])
    detected_rows: Dict[str, Row] = {}
    row_counter = 0

    for r in range(num_rows):
        c = 0
        while c < num_cols:
            current_color = matrix[r][c]

            # Constraint 9: Ignore black cells (color 0)
            if current_color == 0:
                c += 1
                continue

            # Expand horizontally as long as the color matches (Constraints 1 & 4)
            start_col = c
            while c < num_cols and matrix[r][c] == current_color:
                c += 1
            end_col = c - 1

            length = end_col - start_col + 1

            # Constraint 7: A row must have at least two cells
            if length >= 2:
                coords = [(r, col_idx) for col_idx in range(start_col, c)]
                row_obj = Row(
                    length=length,
                    color=current_color,
                    row_index=r,
                    start_col=start_col,
                    end_col=end_col,
                    coordinates=coords,
                )
                detected_rows[f"row_{row_counter}"] = row_obj
                row_counter += 1

    return detected_rows


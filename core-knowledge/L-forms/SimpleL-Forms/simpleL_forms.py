from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
import numpy as np
from numpy.typing import NDArray

from pathlib import Path
import sys
parent_folder = Path(__file__).resolve().parents[2]
if str(parent_folder) not in sys.path:
    sys.path.insert(0, str(parent_folder))

from LinearPatterns.Rows.rows import Row
from LinearPatterns.Columns.columns import Column


@dataclass
class Vertex:
    """Represents the single shared corner pixel of a SimpleL-form."""
    abstract_description: str
    color: int
    coordinates: List[Tuple[int, int]]


@dataclass
class SimpleLForm:
    """Represents a monochrome 90-degree L-shaped structure in an ARC-AGI grid."""
    abstract_description: str
    horizontal_arm: Row
    vertical_arm: Column
    vertex: Vertex
    length: int
    coordinates: List[Tuple[int, int]]
    type: int


def _extract_maximal_runs(
    grid: NDArray[np.integer],
    where_grid: NDArray[np.bool_],
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
    """
    Extracts all maximal horizontal and vertical monochrome runs of length >= 2
    and non-black color (color != 0) inside the True region of where_grid.

    Returns:
        h_runs: List of (row_index, start_col, end_col, color)
        v_runs: List of (col_index, start_row, end_row, color)
    """
    rows, cols = grid.shape
    h_runs: List[Tuple[int, int, int, int]] = []
    v_runs: List[Tuple[int, int, int, int]] = []

    # Horizontal maximal runs
    for r in range(rows):
        c = 0
        while c < cols:
            if where_grid[r, c] and int(grid[r, c]) != 0:
                color = int(grid[r, c])
                start_c = c
                while c < cols and where_grid[r, c] and int(grid[r, c]) == color:
                    c += 1
                end_c = c - 1
                if end_c - start_c + 1 >= 2:
                    h_runs.append((r, start_c, end_c, color))
            else:
                c += 1

    # Vertical maximal runs
    for c in range(cols):
        r = 0
        while r < rows:
            if where_grid[r, c] and int(grid[r, c]) != 0:
                color = int(grid[r, c])
                start_r = r
                while r < rows and where_grid[r, c] and int(grid[r, c]) == color:
                    r += 1
                end_r = r - 1
                if end_r - start_r + 1 >= 2:
                    v_runs.append((c, start_r, end_r, color))
            else:
                r += 1

    return h_runs, v_runs


def _classify_l_type(
    vr: int,
    vc: int,
    h_start: int,
    h_end: int,
    v_start: int,
    v_end: int,
) -> int:
    """
    Determines the SimpleL-form orientation type (1, 2, 3, or 4) based on the
    relative position of the short horizontal arm and short vertical arm:
      - Type 1: short horizontal arm below short vertical arm, and to its right
      - Type 2: short horizontal arm above short vertical arm, and to its right
      - Type 3: short horizontal arm above short vertical arm, and to its left
      - Type 4: short horizontal arm below short vertical arm, and to its left
    """
    horiz_right = (vc == h_start)  # short horizontal arm extends to col > vc
    vert_above = (vr == v_end)     # short vertical arm extends to row < vr

    if vert_above and horiz_right:
        return 1
    if (not vert_above) and horiz_right:
        return 2
    if (not vert_above) and (not horiz_right):
        return 3
    return 4


def _is_clean_l_shape(
    grid: NDArray[np.integer],
    where_grid: NDArray[np.bool_],
    vr: int,
    vc: int,
    h_start: int,
    h_end: int,
    v_start: int,
    v_end: int,
    color: int,
) -> bool:
    """
    Verifies Constraint 5 & Definition 6:
    Inside a solid monochrome block (e.g., filled rectangle or thick corner),
    no SimpleL-form exists. Specifically:
    1) The inner diagonal cell adjacent to the vertex inside the L-angle must NOT
       have the same color (otherwise the corner is filled/thickened into a block).
    2) Every pixel of the L-form must have orthogonal same-color neighbors ONLY
       along the L-form's own arm trajectories (no T-junctions, thick bars, or
       attached extra segments of the same color).
    """
    rows, cols = grid.shape
    l_pixels: Set[Tuple[int, int]] = set()
    for c in range(h_start, h_end + 1):
        l_pixels.add((vr, c))
    for r in range(v_start, v_end + 1):
        l_pixels.add((r, vc))

    # Check the inner diagonal corner pixel inside the 90-degree angle
    dr_inner = -1 if vr == v_end else 1
    dc_inner = 1 if vc == h_start else -1
    ir, ic = vr + dr_inner, vc + dc_inner
    if 0 <= ir < rows and 0 <= ic < cols:
        if where_grid[ir, ic] and int(grid[ir, ic]) == color:
            return False

    # Check that no pixel of the L-form touches an external same-color pixel orthogonally
    # (prevents extracting false Ls from solid rectangles, T-shapes, crosses, or thick lines)
    for r, c in l_pixels:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if (nr, nc) not in l_pixels:
                    if where_grid[nr, nc] and int(grid[nr, nc]) == color:
                        return False

    return True


def identify_SimpleL_forms(
    grid: NDArray[np.integer],
    where_grid: NDArray[np.bool_],
) -> Dict[int, SimpleLForm]:
    """
    Identifies all valid 'SimpleL-forms' within the masked region of `grid` where
    `where_grid` is True, adhering to all geometric, topological, and color constraints.

    Args:
        grid: 2D integer NDArray with values in [0, 9] (0 = black).
        where_grid: 2D boolean NDArray with the same dimensions as `grid`.

    Returns:
        A dictionary mapping sequential integer IDs (0, 1, ...) to SimpleLForm objects.
    """
    if grid.shape != where_grid.shape:
        raise ValueError("`grid` and `where_grid` must have the exact same dimensions.")
    if grid.ndim != 2:
        raise ValueError("Inputs must be 2D matrices.")

    h_runs, v_runs = _extract_maximal_runs(grid, where_grid)

    # Index vertical runs by column_index for fast endpoint intersection lookup
    v_runs_by_col: Dict[int, List[Tuple[int, int, int]]] = {}
    for col_idx, start_r, end_r, color in v_runs:
        v_runs_by_col.setdefault(col_idx, []).append((start_r, end_r, color))

    candidates: List[Tuple[int, int, int, SimpleLForm]] = []

    for row_idx, h_start, h_end, h_color in h_runs:
        # A 90-degree L-corner can only occur at the two endpoints of a maximal horizontal run
        for vc in (h_start, h_end):
            if vc not in v_runs_by_col:
                continue

            for v_start, v_end, v_color in v_runs_by_col[vc]:
                if v_color != h_color:
                    continue

                # Vertex must also be an endpoint of the maximal vertical run (single 90-degree angle)
                if row_idx not in (v_start, v_end):
                    continue

                # Ensure the L-form is clean and not embedded inside a solid block or larger connected shape
                if not _is_clean_l_shape(
                    grid=grid,
                    where_grid=where_grid,
                    vr=row_idx,
                    vc=vc,
                    h_start=h_start,
                    h_end=h_end,
                    v_start=v_start,
                    v_end=v_end,
                    color=h_color,
                ):
                    continue

                h_coords = [(row_idx, c) for c in range(h_start, h_end + 1)]
                v_coords = [(r, vc) for r in range(v_start, v_end + 1)]

                horizontal_arm = Row(
                    abstract_description="Rows",
                    length=len(h_coords),
                    color=h_color,
                    row_index=row_idx,
                    end_col=h_end,
                    coordinates=h_coords,
                )

                vertical_arm = Column(
                    abstract_description="Columns",
                    length=len(v_coords),
                    color=v_color,
                    column_index=vc,
                    end_row=v_end,
                    coordinates=v_coords,
                )

                vertex = Vertex(
                    abstract_description="Vertex",
                    color=h_color,
                    coordinates=[(row_idx, vc)],
                )

                # Union of unique pixels ordered cleanly
                seen: Set[Tuple[int, int]] = set()
                combined_coords: List[Tuple[int, int]] = []
                for coord in v_coords + h_coords:
                    if coord not in seen:
                        seen.add(coord)
                        combined_coords.append(coord)

                l_type = _classify_l_type(
                    vr=row_idx,
                    vc=vc,
                    h_start=h_start,
                    h_end=h_end,
                    v_start=v_start,
                    v_end=v_end,
                )

                # Calc3: length = horizontal_arm.length + vertical_arm.length
                total_arm_length = horizontal_arm.length + vertical_arm.length - 1

                l_form = SimpleLForm(
                    abstract_description="SimpleL-forms",
                    horizontal_arm=horizontal_arm,
                    vertical_arm=vertical_arm,
                    vertex=vertex,
                    length=total_arm_length,
                    coordinates=combined_coords,
                    type=l_type,
                )

                candidates.append((row_idx, vc, l_type, l_form))

    # Deterministic ordering by vertex position (row, col) and type
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    result: Dict[int, SimpleLForm] = {}
    for idx, (_, _, _, form) in enumerate(candidates):
        result[idx] = form

    return result

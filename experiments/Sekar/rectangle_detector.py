from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np


# ==========================================
# BOX / RECTANGLE DETECTION CONSTANTS
# ==========================================
ROLE_TO_PRIORITY: Dict[str, Tuple[int, str]] = {
    "pattern":              (0, "pattern"),
    "hollow_box":           (1, "box"),
    "filled_box":           (1, "box"),
    "partially_filled_box": (1, "box"),
    "uncomplete_box":       (1, "box"),
    "orthogonal_obj":       (2, "orthogonal object"),
    "diagonal_obj":         (2, "orthogonal object"),
    "ortho_line":           (3, "line/diagonal line"),
    "diagonal_line":        (3, "line/diagonal line"),
    "multicolor_cluster":   (4, "cluster"),
    "isolated_pixel":       (5, "isolated pixel"),
    "whole_grid":           (-1, "whole grid"),
}

BOX_MIN_PERIM_COVERAGE = 0.65  # share of the bounding-box outline that must be present
BOX_MIN_PERIM_PURITY = 0.85    # share of the pixels that must lie on the outline
BOX_MIN_FILLEDNESS = 0.65      # dense boxes: share of the bounding box the colour must cover
BOX_MAX_GAP = 2                # pieces closer than this (in cells) may belong to the same box

_BOX_ROLES = {"hollow_box", "filled_box", "partially_filled_box", "uncomplete_box"}
_FRAGMENT_ROLES = {
    "isolated_pixel",
    "ortho_line",
    "orthogonal_obj",
    "uncomplete_box",
    "diagonal_line",
    "diagonal_obj",
}


# ==========================================
# ENTITY DATA STRUCTURE
# ==========================================
class Entity:
    def __init__(
        self,
        entity_id: str,
        role: str,
        color: int,
        coords: List[Tuple[int, int]],
        filledness: Optional[float] = None,
        category: str = "Unknown",
        pixel_colors: Optional[Dict[Tuple[int, int], int]] = None,
    ):
        self.id = entity_id
        self.category = category
        self.role = role
        self.priority_rank, self.priority_category = ROLE_TO_PRIORITY.get(role, (99, "other"))
        self.color = color
        self.coords = coords
        self.state = len(coords)  # State = size/mass
        self.filledness = filledness  # Degree of filledness (0.0 to 1.0)
        self.pixel_colors = pixel_colors

    def __repr__(self) -> str:
        fill_str = f" | filledness={self.filledness:.0%}" if self.filledness is not None else ""
        return (
            f"Entity({self.category:^7} | {self.id:^5} | tier={self.priority_rank}:{self.priority_category:<18} | "
            f"role='{self.role:<20}' | color={self.color:^2} | size={self.state:<3}{fill_str})"
        )


# ==========================================
# CONNECTED COMPONENTS & GEOMETRY HELPERS
# ==========================================
def get_connected_component(
    grid: np.ndarray,
    start_r: int,
    start_c: int,
    visited: np.ndarray,
    directions: List[Tuple[int, int]],
    match_color: bool = True,
) -> List[Tuple[int, int]]:
    rows, cols = grid.shape
    color = grid[start_r, start_c]
    queue = deque([(start_r, start_c)])
    visited[start_r, start_c] = True
    cluster = [(start_r, start_c)]

    while queue:
        curr_r, curr_c = queue.popleft()
        for dr, dc in directions:
            nr, nc = curr_r + dr, curr_c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                if (match_color and grid[nr, nc] == color) or (not match_color and grid[nr, nc] != 0):
                    visited[nr, nc] = True
                    queue.append((nr, nc))
                    cluster.append((nr, nc))
    return cluster


def _outline_stats(coords: set) -> Tuple[float, float, int, int]:
    rs = [r for r, _ in coords]
    cs = [c for _, c in coords]
    min_r, max_r, min_c, max_c = min(rs), max(rs), min(cs), max(cs)
    h, w = max_r - min_r + 1, max_c - min_c + 1
    perimeter = {(r, c) for r in range(min_r, max_r + 1) for c in (min_c, max_c)}
    perimeter |= {(r, c) for c in range(min_c, max_c + 1) for r in (min_r, max_r)}
    on = len(coords & perimeter)
    return on / len(perimeter), on / len(coords), h, w


def _bbox(coords) -> Tuple[int, int, int, int]:
    rs = [r for r, _ in coords]
    cs = [c for _, c in coords]
    return min(rs), max(rs), min(cs), max(cs)


def _bboxes_near(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], gap: int) -> bool:
    return not (a[1] + gap < b[0] or b[1] + gap < a[0] or a[3] + gap < b[2] or b[3] + gap < a[2])


def _zero_prefix(grid: np.ndarray) -> np.ndarray:
    """2-D running count of background cells, so the background inside any box is counted in O(1)."""
    return np.pad((grid == 0).astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _holes_are_intruders(coords: set, grid: np.ndarray, zero_prefix: Optional[np.ndarray] = None) -> bool:
    """True if every bounding-box cell the shape is missing is painted another (non-zero) colour.
    The shape's own pixels are never background, so this is the same as 'its bounding box contains
    no background cell', which the running count answers instantly."""
    min_r, max_r, min_c, max_c = _bbox(coords)
    rows, cols = grid.shape
    if min_r < 0 or min_c < 0 or max_r >= rows or max_c >= cols:
        return False  # part of the bounding box lies outside the grid
    P = zero_prefix if zero_prefix is not None else _zero_prefix(grid)
    zeros = P[max_r + 1, max_c + 1] - P[min_r, max_c + 1] - P[max_r + 1, min_c] + P[min_r, min_c]
    return zeros == 0


# ==========================================
# BOX CLASSIFICATION & GAPPED BOX ASSEMBLY
# ==========================================
def box_role_for(
    coords: set,
    grid: np.ndarray,
    require_intruders: bool = True,
    zero_prefix: Optional[np.ndarray] = None,
) -> Optional[Tuple[str, float]]:
    """
    Decide whether a same-colour shape (possibly not 4-connected) is a box. Returns (role, filledness) or None.
      - complete rectangle                                     -> filled_box
      - hollow outline with gaps (>= 3x3)                      -> uncomplete_box
      - dense rectangle (>= 65% filled, any size >= 2x2, area >= 6) whose missing cells are
        other colours ("intruders", e.g. 3 3 1 9 3 3 / 8 6 3 3 3 3) -> uncomplete_box
        With require_intruders=False the missing cells may also be background (0); used for shapes
        that are already one connected object.
    """
    if len(coords) < 2:
        return None
    cov, pur, h, w = _outline_stats(coords)
    area = h * w
    fill = len(coords) / area
    if h < 2 or w < 2:
        return None
    if len(coords) == area:
        return "filled_box", 1.0
    if h >= 3 and w >= 3 and area >= 6 and cov >= BOX_MIN_PERIM_COVERAGE and pur >= BOX_MIN_PERIM_PURITY:
        return "uncomplete_box", fill
    if area >= 6 and len(coords) >= 5 and fill >= BOX_MIN_FILLEDNESS:
        if not require_intruders or _holes_are_intruders(coords, grid, zero_prefix):
            return "uncomplete_box", fill
    return None


def drop_box_fragments(entities: List[Entity]) -> List[Entity]:
    """Drop same-colour pieces that are strictly contained in a bigger box entity (they are parts of it)."""
    boxes = [e for e in entities if e.role in _BOX_ROLES and e.color >= 0]
    if not boxes:
        return entities
    box_sets = [(b, b.color, set(b.coords)) for b in boxes]
    kept = []
    for e in entities:
        if e.color >= 0 and (e.role in _FRAGMENT_ROLES or e.role in _BOX_ROLES):
            es = set(e.coords)
            if any(b is not e and col == e.color and es < bs for b, col, bs in box_sets):
                continue
        kept.append(e)
    return kept


def assemble_gapped_boxes(
    entities: List[Entity],
    grid: np.ndarray,
    category: str = "Unknown",
    start_id: int = 1,
) -> List[Entity]:
    """
    A box can be split into several same-colour pieces, none of which looks like a box on its own:
      - a hollow outline broken by gaps, or
      - a solid box with some cells painted other colours (the intruders cut it into pieces).
    Greedily merge nearby same-colour pieces while the union still looks like part of a box; if the
    final union qualifies (see box_role_for), add it as one uncomplete_box and drop the fragments.
    """
    entities = drop_box_fragments(entities)
    zero_prefix = _zero_prefix(grid)
    by_color: Dict[int, List[Entity]] = {}
    for e in entities:
        if e.role in _FRAGMENT_ROLES and e.color >= 0:
            by_color.setdefault(e.color, []).append(e)

    new_boxes: List[Entity] = []
    for color, pieces in by_color.items():
        # 4-connected pieces only as building blocks (diagonal entities overlap them)
        blocks = [p for p in pieces if p.role in {"isolated_pixel", "ortho_line", "orthogonal_obj", "uncomplete_box"}]
        blocks.sort(key=lambda e: -e.state)
        block_boxes = [_bbox(b.coords) for b in blocks]
        used = set()
        for i, seed in enumerate(blocks):
            if i in used:
                continue
            group, union = [i], set(seed.coords)
            while True:
                # Add the nearby piece that keeps the union on a box outline and gives the best coverage.
                # Coverage may dip while the outline is still being assembled; it is checked at the end.
                best_j, best_union, best_cov = None, None, -1.0
                union_box = _bbox(union)
                for j, other in enumerate(blocks):
                    if j in used or j in group:
                        continue
                    if not _bboxes_near(union_box, block_boxes[j], BOX_MAX_GAP):
                        continue
                    cand = union | set(other.coords)
                    cov, pur, h, w = _outline_stats(cand)
                    # Keep growing if the union still traces an outline, or if everything it is
                    # missing inside its bounding box is painted other colours (intruders)
                    if (pur >= BOX_MIN_PERIM_PURITY or _holes_are_intruders(cand, grid, zero_prefix)) and cov > best_cov:
                        best_j, best_union, best_cov = j, cand, cov
                if best_j is None:
                    break
                group.append(best_j)
                union = best_union
            if len(group) < 2:
                continue
            box_res = box_role_for(union, grid, require_intruders=True, zero_prefix=zero_prefix)
            if box_res is not None:
                used.update(group)
                role, fill = box_res
                box = Entity(
                    f"e_{start_id + len(new_boxes)}",
                    role,
                    color,
                    sorted(union),
                    filledness=fill,
                    category=category,
                )
                new_boxes.append(box)

    if not new_boxes:
        return entities
    absorbed = [(b.color, set(b.coords)) for b in new_boxes]
    kept = [
        e
        for e in entities
        if not (e.role in _FRAGMENT_ROLES and any(e.color == col and set(e.coords) <= cs for col, cs in absorbed))
    ]
    return kept + new_boxes


# ==========================================
# STANDALONE RECTANGLE / BOX DETECTOR
# ==========================================
def detect_rectangles(grid: np.ndarray, category: str = "Unknown") -> List[Entity]:
    """
    Detect complete and incomplete rectangles (boxes) in an ARC-style 2D integer grid.

    Returns a list of Entity objects whose role is one of:
      - 'filled_box'           : complete solid rectangle
      - 'hollow_box'           : complete 1-pixel-thick rectangular outline
      - 'partially_filled_box' : complete perimeter with a partially filled interior
      - 'uncomplete_box'       : hollow or dense rectangle with missing cells, holes,
                                 or split into nearby fragments by gaps / intruder colours
    """
    grid = np.asarray(grid, dtype=int)
    rows, cols = grid.shape
    entities: List[Entity] = []
    entity_count = 1

    dir_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    dir_8 = dir_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    visited_4 = np.zeros_like(grid, dtype=bool)
    visited_8 = np.zeros_like(grid, dtype=bool)

    for r in range(rows):
        for c in range(cols):
            color = int(grid[r, c])
            if color == 0:
                continue

            # Isolated pixels (needed as building blocks for gapped box assembly)
            is_isolated = True
            for dr, dc in dir_8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == color:
                    is_isolated = False
                    break

            if is_isolated:
                entities.append(Entity(f"e_{entity_count}", "isolated_pixel", color, [(r, c)], category=category))
                entity_count += 1

            # 4-connected components: boxes, orthogonal objects, and orthogonal lines
            cluster_4: List[Tuple[int, int]] = []
            if not visited_4[r, c]:
                cluster_4 = get_connected_component(grid, r, c, visited_4, dir_4, match_color=True)
                if len(cluster_4) > 1:
                    rs = [pt[0] for pt in cluster_4]
                    cs = [pt[1] for pt in cluster_4]
                    min_r, max_r, min_c, max_c = min(rs), max(rs), min(cs), max(cs)
                    width = max_c - min_c + 1
                    height = max_r - min_r + 1

                    role = "orthogonal_obj"
                    filledness = None

                    if width == 1 or height == 1:
                        role = "ortho_line"
                    elif width > 1 and height > 1:
                        cluster_set = set(cluster_4)
                        total_area = width * height

                        perimeter = set()
                        for i in range(min_r, max_r + 1):
                            perimeter.add((i, min_c))
                            perimeter.add((i, max_c))
                        for j in range(min_c, max_c + 1):
                            perimeter.add((min_r, j))
                            perimeter.add((max_r, j))

                        if perimeter.issubset(cluster_set):
                            filledness = len(cluster_4) / total_area

                            # Check "filled" first so solid 2xN rectangles (all-perimeter) are filled_box
                            if len(cluster_4) == total_area:
                                role = "filled_box"
                            elif len(cluster_4) == len(perimeter):
                                role = "hollow_box"
                            else:
                                role = "partially_filled_box"
                        else:
                            on_perimeter = cluster_set & perimeter
                            perim_coverage = len(on_perimeter) / len(perimeter)
                            perim_purity = len(on_perimeter) / len(cluster_set)
                            candidate_filledness = len(cluster_set) / total_area

                            # 1. Hollow box with random gaps anywhere along its border
                            is_random_uncomplete_hollow = (
                                total_area >= 6
                                and perim_coverage >= 0.65
                                and perim_purity >= 0.85
                            )

                            # 2. Filled/partially filled box with random holes or missing edge/corner pixels
                            is_random_uncomplete_filled = (
                                total_area >= 6
                                and len(cluster_set) >= 5
                                and candidate_filledness >= 0.65
                            )

                            if is_random_uncomplete_hollow or is_random_uncomplete_filled:
                                role = "uncomplete_box"
                                filledness = candidate_filledness

                    entities.append(
                        Entity(f"e_{entity_count}", role, color, cluster_4, filledness=filledness, category=category)
                    )
                    entity_count += 1

            # 8-connected components: pieces touching only at corners can still make up one box
            if not visited_8[r, c]:
                cluster_8 = get_connected_component(grid, r, c, visited_8, dir_8, match_color=True)
                if len(cluster_8) > 1:
                    is_pure_diagonal = True
                    for pt in cluster_8:
                        for dr, dc in dir_4:
                            if (pt[0] + dr, pt[1] + dc) in cluster_8:
                                is_pure_diagonal = False
                                break

                    role = "diagonal_line" if is_pure_diagonal else "diagonal_obj"
                    diag_filledness = None
                    if role == "diagonal_obj":
                        box_res = box_role_for(set(cluster_8), grid, require_intruders=False)
                        if box_res is not None:
                            role, diag_filledness = box_res
                    if role == "diagonal_line" or len(cluster_8) > len(cluster_4):
                        entities.append(
                            Entity(
                                f"e_{entity_count}",
                                role,
                                color,
                                cluster_8,
                                filledness=diag_filledness,
                                category=category,
                            )
                        )
                        entity_count += 1

    # Reassemble boxes whose border gaps or intruder pixels split them into several pieces
    entities = assemble_gapped_boxes(entities, grid, category=category, start_id=entity_count)
    entities = drop_box_fragments(entities)

    # Return only the detected rectangle/box entities
    return [e for e in entities if e.role in _BOX_ROLES]


if __name__ == "__main__":
    sample_grid = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 2, 6, 6, 3, 3, 4, 5, 6, 8, 0],
           [0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 8, 0],
           [0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 8, 0],
           [0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 8, 0],
           [0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 8, 0],
           [0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 8, 0],
           [0, 0, 0, 0, 0, 6, 3, 3, 3, 3, 2, 2, 2, 2, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])

    rectangles = detect_rectangles(sample_grid)
    for rect in rectangles:
        print(rect)

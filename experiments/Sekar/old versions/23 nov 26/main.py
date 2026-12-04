import numpy as np
import json
import os
import random
import copy
import itertools
import sys
from collections import Counter, deque
from typing import List, Tuple, Dict, Any, Optional


# ==========================================
# AGENT PRIORITY HIERARCHY
# ==========================================
# 0. pattern (periodic motif, possibly with damaged cells)
# 1. box
# 2. orthogonal object
# 3. line/diagonal line
# 4. cluster
# 5. isolated pixel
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
    "whole_grid":           (-1, "whole grid"),  # used only by the whole-grid solver
}


class Entity:
    def __init__(
        self,
        entity_id: str,
        role: str,
        color: int,
        coords: List[Tuple[int, int]],
        filledness: float = None,
        category: str = "Unknown",
        pixel_colors: Optional[Dict[Tuple[int, int], int]] = None
    ):
        self.id = entity_id
        self.category = category  # 'Agent' or 'Patient'
        self.role = role
        self.priority_rank, self.priority_category = ROLE_TO_PRIORITY.get(role, (99, "other"))
        self.color = color
        self.coords = coords
        self.state = len(coords)  # State = size/mass
        self.filledness = filledness  # Degree of filledness (0.0 to 1.0)
        self.pixel_colors = pixel_colors  # Optional per-pixel color map
        # Pattern-only metadata (set by detect_pattern_entities)
        self.motif: Optional[np.ndarray] = None            # the repeating tile
        self.pattern_region: Optional[Tuple[int, int, int, int]] = None  # (top, left, height, width)
        self.pattern_agreement: Optional[float] = None     # fraction of region cells matching the motif

    def __repr__(self):
        fill_str = f" | filledness={self.filledness:.0%}" if self.filledness is not None else ""
        if self.motif is not None:
            pr, pc = self.motif.shape
            fill_str += f" | motif={pr}x{pc} | agreement={self.pattern_agreement:.0%}"
        return (
            f"Entity({self.category:^7} | {self.id:^5} | tier={self.priority_rank}:{self.priority_category:<18} | "
            f"role='{self.role:<20}' | color={self.color:^2} | size={self.state:<3}{fill_str})"
        )


# ==========================================
# COLOR HELPERS (multicolor-safe)
# ==========================================
def pixel_color_of(entity: Entity, pt: Tuple[int, int]) -> int:
    """Colour of one pixel of an entity, using the per-pixel map when there is one."""
    if entity.pixel_colors and pt in entity.pixel_colors:
        return entity.pixel_colors[pt]
    return entity.color


def dominant_color(entity: Entity) -> int:
    """Single colour that best represents the entity (most common pixel colour for multicolor entities)."""
    if entity.color != -1:
        return entity.color
    if entity.pixel_colors:
        valid = [c for c in entity.pixel_colors.values() if c >= 0]
        if valid:
            return Counter(valid).most_common(1)[0][0]
    return -1


def trim_pixel_colors(entity: Entity) -> None:
    """Drop per-pixel colour entries for pixels the entity no longer has."""
    if entity.pixel_colors:
        keep = set(entity.coords)
        entity.pixel_colors = {pt: col for pt, col in entity.pixel_colors.items() if pt in keep}


def entity_colors(entity: Entity) -> Dict[Tuple[int, int], int]:
    """{pixel: colour} for every pixel of the entity (multicolor-safe)."""
    return {pt: pixel_color_of(entity, pt) for pt in entity.coords}


def set_entity_colors(entity: Entity, colors: Dict[Tuple[int, int], int]) -> Entity:
    """Replace the entity's pixels by a {pixel: colour} map and keep coords/state/color consistent."""
    entity.coords = list(colors.keys())
    entity.pixel_colors = dict(colors)
    entity.state = len(entity.coords)
    distinct = {c for c in colors.values() if c >= 0}
    entity.color = next(iter(distinct)) if len(distinct) == 1 else -1
    return entity


def _in_bounds(pt: Tuple[int, int], shape: Tuple[int, int]) -> bool:
    return 0 <= pt[0] < shape[0] and 0 <= pt[1] < shape[1]


DIR_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
DIR_8 = DIR_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


# ==========================================
# EXTRACTION HELPERS
# ==========================================
def get_connected_component(
    grid: np.ndarray,
    start_r: int,
    start_c: int,
    visited: np.ndarray,
    directions: List[Tuple[int, int]],
    match_color: bool = True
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


def load_grids_from_json(filepath: str) -> List[Tuple[str, np.ndarray]]:
    """Reads a JSON file and returns a list of (grid_name, NumPy grid) pairs."""
    with open(filepath, 'r') as file:
        data = json.load(file)
    
    grids = []
    
    if isinstance(data, dict) and ("train" in data or "test" in data):
        for phase in ["train", "test"]:
            if phase in data:
                for i, pair in enumerate(data[phase]):
                    if "input" in pair:
                        grids.append((f"{phase}_{i}_input", np.array(pair["input"], dtype=int)))
                    if "output" in pair:
                        grids.append((f"{phase}_{i}_output", np.array(pair["output"], dtype=int)))
    elif isinstance(data, dict) and "grid" in data:
        grids.append(("main_0_grid", np.array(data["grid"], dtype=int)))
    elif isinstance(data, list):
        grids.append(("raw_0_grid", np.array(data, dtype=int)))
    else:
        raise ValueError("Unrecognized JSON format. Cannot find grid data.")
        
    return grids


# ==========================================
# EXTRACTION PIPELINE
# ==========================================
def extract_color_entities(grid: np.ndarray, category: str = "Unknown") -> List[Entity]:
    rows, cols = grid.shape
    entities = []
    entity_count = 1
    
    dir_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    dir_8 = dir_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    visited_4 = np.zeros_like(grid, dtype=bool)
    visited_8 = np.zeros_like(grid, dtype=bool)
    visited_multi = np.zeros_like(grid, dtype=bool)

    for r in range(rows):
        for c in range(cols):
            color = grid[r, c]
            if color == 0:
                continue

            # 5: Isolated Pixels
            is_isolated = True
            for dr, dc in dir_8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == color:
                    is_isolated = False
                    break
            
            if is_isolated:
                entities.append(Entity(f"e_{entity_count}", "isolated_pixel", color, [(r, c)], category=category))
                entity_count += 1

            # 1, 2, 3: Boxes, Orthogonal Objects, and Orthogonal Lines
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

                            # FIX: check "filled" first so solid 2xN rectangles (all-perimeter) are filled_box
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

                    entities.append(Entity(f"e_{entity_count}", role, color, cluster_4, filledness=filledness, category=category))
                    entity_count += 1

            # 2, 3: Diagonal Objects and Diagonal Lines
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
                    # NEW: pieces that touch only at corners can still make up one box
                    # (e.g. a 2-row box whose corner cells are joined diagonally)
                    if role == "diagonal_obj":
                        box_res = box_role_for(set(cluster_8), grid, require_intruders=False)
                        if box_res is not None:
                            role, diag_filledness = box_res
                    if role == "diagonal_line" or len(cluster_8) > len(cluster_4):
                        entities.append(Entity(f"e_{entity_count}", role, color, cluster_8,
                                               filledness=diag_filledness, category=category))
                        entity_count += 1

            # 4: Multi-Colored Clusters (Skip if cluster is larger than 60% of grid to avoid swamping)
            if not visited_multi[r, c]:
                cluster_multi = get_connected_component(grid, r, c, visited_multi, dir_8, match_color=False)
                if len(cluster_multi) > 1:
                    colors_in_cluster = {grid[pt[0], pt[1]] for pt in cluster_multi}
                    if len(colors_in_cluster) > 1:
                        if len(cluster_multi) < (rows * cols * 0.60):
                            # FIX: keep each pixel's colour so the cluster survives being moved/transformed
                            multi_colors = {pt: int(grid[pt[0], pt[1]]) for pt in cluster_multi}
                            entities.append(Entity(f"e_{entity_count}", "multicolor_cluster", -1, cluster_multi,
                                                   category=category, pixel_colors=multi_colors))
                            entity_count += 1

    # 1b: Boxes whose border gaps split them into several pieces -> reassemble into one uncomplete_box
    entities = assemble_gapped_boxes(entities, grid, category=category, start_id=entity_count)
    entities = drop_box_fragments(entities)
    entity_count += len(entities)  # keep ids unique (merged boxes took ids from entity_count onward)

    # 0: Patterns (periodic motifs)
    entities.extend(detect_pattern_entities(grid, category=category, start_id=entity_count, existing=entities))
    return entities


# ==========================================
# GAPPED BOX ASSEMBLY
# ==========================================
BOX_MIN_PERIM_COVERAGE = 0.65  # share of the bounding-box outline that must be present
BOX_MIN_PERIM_PURITY = 0.85    # share of the pixels that must lie on the outline
BOX_MIN_FILLEDNESS = 0.65      # dense boxes: share of the bounding box the colour must cover
BOX_MAX_GAP = 2                # pieces closer than this (in cells) may belong to the same box
_FRAGMENT_ROLES = {"isolated_pixel", "ortho_line", "orthogonal_obj", "uncomplete_box", "diagonal_line", "diagonal_obj"}


def _outline_stats(coords: set) -> Tuple[float, float, int, int]:
    rs = [r for r, _ in coords]; cs = [c for _, c in coords]
    min_r, max_r, min_c, max_c = min(rs), max(rs), min(cs), max(cs)
    h, w = max_r - min_r + 1, max_c - min_c + 1
    perimeter = {(r, c) for r in range(min_r, max_r + 1) for c in (min_c, max_c)}
    perimeter |= {(r, c) for c in range(min_c, max_c + 1) for r in (min_r, max_r)}
    on = len(coords & perimeter)
    return on / len(perimeter), on / len(coords), h, w


def _bbox(coords) -> Tuple[int, int, int, int]:
    rs = [r for r, _ in coords]; cs = [c for _, c in coords]
    return min(rs), max(rs), min(cs), max(cs)


def _bboxes_near(a, b, gap: int) -> bool:
    return not (a[1] + gap < b[0] or b[1] + gap < a[0] or a[3] + gap < b[2] or b[3] + gap < a[2])


def _zero_prefix(grid: np.ndarray) -> np.ndarray:
    """2-D running count of background cells, so the background inside any box is counted in O(1)."""
    return np.pad((grid == 0).astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _holes_are_intruders(coords: set, grid: np.ndarray, zero_prefix: Optional[np.ndarray] = None) -> bool:
    """True if every bounding-box cell the shape is missing is painted another (non-zero) colour.
    The shape's own pixels are never background, so this is the same as 'its bounding box contains
    no background cell', which the running count answers instantly (was a full scan per call)."""
    min_r, max_r, min_c, max_c = _bbox(coords)
    rows, cols = grid.shape
    if min_r < 0 or min_c < 0 or max_r >= rows or max_c >= cols:
        return False  # part of the bounding box lies outside the grid
    P = zero_prefix if zero_prefix is not None else _zero_prefix(grid)
    zeros = P[max_r + 1, max_c + 1] - P[min_r, max_c + 1] - P[max_r + 1, min_c] + P[min_r, min_c]
    return zeros == 0


def box_role_for(coords: set, grid: np.ndarray, require_intruders: bool = True,
                 zero_prefix: Optional[np.ndarray] = None) -> Optional[Tuple[str, float]]:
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


_BOX_ROLES = {"hollow_box", "filled_box", "partially_filled_box", "uncomplete_box"}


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
    start_id: int = 1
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
        block_boxes = [_bbox(b.coords) for b in blocks]  # computed once instead of in every inner step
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
                group.append(best_j); union = best_union
            if len(group) < 2:
                continue
            box_res = box_role_for(union, grid, require_intruders=True, zero_prefix=zero_prefix)
            if box_res is not None:
                used.update(group)
                role, fill = box_res
                box = Entity(f"e_{start_id + len(new_boxes)}", role, color, sorted(union),
                             filledness=fill, category=category)
                new_boxes.append(box)

    if not new_boxes:
        return entities
    absorbed = [(b.color, set(b.coords)) for b in new_boxes]
    kept = [
        e for e in entities
        if not (e.role in _FRAGMENT_ROLES and any(e.color == col and set(e.coords) <= cs for col, cs in absorbed))
    ]
    return kept + new_boxes


# ==========================================
# PATTERN DETECTION
# ==========================================
PATTERN_MIN_AGREEMENT = 0.85  # share of region cells that must match the motif (rest = damaged cells)
PATTERN_MIN_CELL_AGREEMENT = 0.7  # each motif cell must match at least this share of its repeats
PATTERN_MIN_TILES = 4         # motif must fit at least this many whole times in the region (>= 2 x 2)
PATTERN_MIN_AREA = 9          # smallest region (cells) considered


def find_periodic_motif(region: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """
    Smallest tile (pr x pc) that explains the region by repetition.
    Each motif cell is the majority colour of all region cells at that position mod (pr, pc),
    so a minority of damaged/noisy cells is tolerated. Returns (motif, agreement) or None.
    """
    h, w = region.shape
    if h * w < PATTERN_MIN_AREA:
        return None
    vals = region.ravel().astype(int)
    n_colors = int(vals.max()) + 1
    ii, jj = np.indices((h, w))

    def repeats_ok(size: int, p: int) -> bool:
        # The motif must repeat at least twice in full along every axis (true 2-D tiling).
        # Only very thin regions (1-2 cells on an axis) may skip repetition on that axis.
        # This rejects "two parallel lines" (e.g. the sides of a box) posing as a stripe pattern.
        return size // p >= 2 or (size <= 2 and p == size)

    periods = sorted(
        ((pr, pc) for pr in range(1, h + 1) for pc in range(1, w + 1)
         if (h // pr) * (w // pc) >= PATTERN_MIN_TILES and repeats_ok(h, pr) and repeats_ok(w, pc)),
        key=lambda p: (p[0] * p[1], p)
    )
    for pr, pc in periods:
        cls = ((ii % pr) * pc + (jj % pc)).ravel()
        counts = np.bincount(cls * n_colors + vals, minlength=pr * pc * n_colors).reshape(pr * pc, n_colors)
        agreement = counts.max(axis=1).sum() / vals.size
        if agreement < PATTERN_MIN_AGREEMENT:
            continue
        # Every motif cell must be clearly confirmed by its repeats, not just the average
        class_agreement = counts.max(axis=1) / np.maximum(counts.sum(axis=1), 1)
        if class_agreement.min() < PATTERN_MIN_CELL_AGREEMENT:
            continue
        motif = counts.argmax(axis=1).reshape(pr, pc)
        # A motif needs at least two values and some foreground, otherwise it's just background/solid fill
        if len(np.unique(motif)) < 2 or not motif.any():
            continue
        return motif, float(agreement)
    return None


def _is_single_object(region: np.ndarray) -> bool:
    """True if all non-zero cells are one colour forming one 4-connected component (an object, not a pattern)."""
    nonzero = region[region != 0]
    if len(np.unique(nonzero)) != 1:
        return False
    visited = np.zeros_like(region, dtype=bool)
    start = tuple(np.argwhere(region != 0)[0])
    comp = get_connected_component(region, start[0], start[1], visited, [(-1, 0), (1, 0), (0, -1), (0, 1)])
    return len(comp) == len(nonzero)


def detect_pattern_entities(
    grid: np.ndarray,
    category: str = "Unknown",
    start_id: int = 1,
    existing: Optional[List[Entity]] = None
) -> List[Entity]:
    """
    Finds periodic regions. Candidate regions: the whole grid, the bounding box of all non-zero content,
    and the bounding box of each 8-connected non-zero blob. Larger regions are tried first; a region
    inside an already-found pattern is skipped, and so is a region whose content is just one box
    already found by the box detector (e.g. a hollow box with gaps).
    """
    rows, cols = grid.shape
    box_coord_sets = [set(e.coords) for e in (existing or []) if e.priority_rank == 1]
    regions = {(0, 0, rows, cols)}

    nz = np.argwhere(grid != 0)
    if len(nz):
        (r0, c0), (r1, c1) = nz.min(axis=0), nz.max(axis=0)
        regions.add((int(r0), int(c0), int(r1 - r0 + 1), int(c1 - c0 + 1)))

    visited = np.zeros_like(grid, dtype=bool)
    dir_8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for r, c in nz:
        if not visited[r, c]:
            comp = get_connected_component(grid, int(r), int(c), visited, dir_8, match_color=False)
            rs = [p[0] for p in comp]; cs = [p[1] for p in comp]
            regions.add((min(rs), min(cs), max(rs) - min(rs) + 1, max(cs) - min(cs) + 1))

    entities: List[Entity] = []
    accepted: List[Tuple[int, int, int, int]] = []
    for r0, c0, h, w in sorted(regions, key=lambda x: -x[2] * x[3]):
        if any(r0 >= a0 and c0 >= b0 and r0 + h <= a0 + ah and c0 + w <= b0 + aw for a0, b0, ah, aw in accepted):
            continue
        region = grid[r0:r0 + h, c0:c0 + w]
        found = find_periodic_motif(region)
        if found is None:
            continue
        motif, agreement = found
        # A single solid object with a few off cells is an object, not a pattern
        if agreement < 1.0 and _is_single_object(region):
            continue

        coords = [(r0 + int(i), c0 + int(j)) for i, j in np.argwhere(region != 0)]
        if not coords:
            continue
        coord_set = set(coords)
        if any(coord_set <= box for box in box_coord_sets):
            continue
        pixel_colors = {pt: int(grid[pt[0], pt[1]]) for pt in coords}
        motif_colors = {int(v) for v in np.unique(motif) if v != 0}
        color = next(iter(motif_colors)) if len(motif_colors) == 1 else -1

        ent = Entity(f"e_{start_id + len(entities)}", "pattern", color, coords,
                     category=category, pixel_colors=pixel_colors)
        ent.motif = motif
        ent.pattern_region = (r0, c0, h, w)
        ent.pattern_agreement = agreement
        entities.append(ent)
        accepted.append((r0, c0, h, w))

    return entities


def select_most_significant_agent(entities: List[Entity], keep_all_top_tier=True) -> List[Entity]:
    if not entities:
        return []

    highest_priority_rank = min(e.priority_rank for e in entities)
    category_candidates = [e for e in entities if e.priority_rank == highest_priority_rank]

    # FIX: sort/filter by numeric tier (priority_rank), not the category name string.
    # Sorting by the string put "cluster" and "isolated pixel" ahead of lines and orthogonal objects.
    if keep_all_top_tier:
        return sorted(category_candidates, key=lambda e: -e.state)

    most_significant = max(
        category_candidates,
        key=lambda e: (
            e.state,
            -min(r for r, _ in e.coords),
            -min(c for _, c in e.coords)
        )
    )
    return [most_significant]


# When True, entities from lower tiers also become agents as long as their pixels are not already
# covered by a selected agent (e.g. noise pixels next to a box can then be deleted).
# Off by default because it changes results and makes the GA run on more agents.
INCLUDE_UNCOVERED_LOWER_TIERS = False


def select_agents(entities: List[Entity]) -> List[Entity]:
    """Top-tier agents (as before), plus uncovered lower-tier entities if INCLUDE_UNCOVERED_LOWER_TIERS."""
    selected = select_most_significant_agent(entities)
    if not INCLUDE_UNCOVERED_LOWER_TIERS or not selected:
        return selected
    covered = set().union(*(set(e.coords) for e in selected))
    top = selected[0].priority_rank
    for e in sorted((e for e in entities if e.priority_rank > top), key=lambda e: (e.priority_rank, -e.state)):
        es = set(e.coords)
        if es and not (es & covered):
            selected.append(e)
            covered |= es
    return selected


# ==========================================
# 1. EA-AWARE PROPAGATORS (CORE RULES)
# ==========================================
class EA_Propagator:
    @classmethod
    def random_init(cls):
        raise NotImplementedError
    def mutate_params(self):
        raise NotImplementedError
    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        raise NotImplementedError

# ------------------------------------------
# CATEGORY 1: Spatial & Geometric Actions
# ------------------------------------------
class ShiftPropagator(EA_Propagator):
    """Translation: moves object along dr, dc axis."""
    def __init__(self, dr: int, dc: int):
        self.dr = dr
        self.dc = dc
        
    @classmethod
    def random_init(cls):
        return cls(random.randint(-15, 15), random.randint(-15, 15))
        
    def mutate_params(self):
        self.dr += random.choice([-1, 0, 1])
        self.dc += random.choice([-1, 0, 1])
        return self
        
    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        entity.coords = [(r + self.dr, c + self.dc) for r, c in entity.coords]
        if entity.pixel_colors:
            entity.pixel_colors = {(r + self.dr, c + self.dc): col for (r, c), col in entity.pixel_colors.items()}
        return entity

    def __repr__(self):
        return f"Shift(dr={self.dr}, dc={self.dc})"


class GravityShiftPropagator(EA_Propagator):
    """Slides entity until boundary/obstacle."""
    DIRECTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

    def __init__(self, direction: str):
        self.direction = direction

    @classmethod
    def random_init(cls):
        return cls(random.choice(["up", "down", "left", "right"]))

    def mutate_params(self):
        self.direction = random.choice([d for d in ["up", "down", "left", "right"] if d != self.direction])
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if grid is None or not entity.coords:
            return entity
        rows, cols = grid.shape
        dr, dc = self.DIRECTIONS[self.direction]
        original_set = set(entity.coords)
        curr_coords = list(entity.coords)
        total_dr, total_dc = 0, 0

        while True:
            next_coords = [(r + dr, c + dc) for r, c in curr_coords]
            if any(nr < 0 or nr >= rows or nc < 0 or nc >= cols for nr, nc in next_coords):
                break
            if any(grid[nr, nc] != 0 and (nr, nc) not in original_set for nr, nc in next_coords):
                break
            curr_coords = next_coords
            total_dr += dr
            total_dc += dc

        entity.coords = curr_coords
        if entity.pixel_colors and (total_dr != 0 or total_dc != 0):
            entity.pixel_colors = {(r + total_dr, c + total_dc): col for (r, c), col in entity.pixel_colors.items()}
        return entity

    def __repr__(self):
        return f"GravityShift('{self.direction}')"


class RotatePropagator(EA_Propagator):
    """Rotates entity by 90, 180, or 270 degrees."""
    def __init__(self, angle: int):
        self.angle = angle
        
    @classmethod
    def random_init(cls):
        return cls(random.choice([90, 180, 270]))
        
    def mutate_params(self):
        opts = [90, 180, 270]
        if self.angle in opts: opts.remove(self.angle)
        self.angle = random.choice(opts)
        return self
        
    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords: return entity
        rs = [r for r, c in entity.coords]
        cs = [c for r, c in entity.coords]
        min_r, max_r, min_c, max_c = min(rs), max(rs), min(cs), max(cs)
        
        def transform_pt(r: int, c: int) -> Tuple[int, int]:
            lr, lc = r - min_r, c - min_c
            if self.angle == 90: return (lc + min_r, -lr + min_c + (max_r - min_r))
            elif self.angle == 180: return (-lr + min_r + (max_r - min_r), -lc + min_c + (max_c - min_c))
            elif self.angle == 270: return (-lc + min_r + (max_c - min_c), lr + min_c)
            return (r, c)

        entity.coords = list({transform_pt(r, c) for r, c in entity.coords})
        if entity.pixel_colors:
            entity.pixel_colors = {transform_pt(r, c): col for (r, c), col in entity.pixel_colors.items()}
        return entity
        
    def __repr__(self):
        return f"Rotate({self.angle}°)"


class ReflectionPropagator(EA_Propagator):
    """Flips an entity horizontally (upside down), vertically (left-right), diagonally (transpose)
    or anti-diagonally (anti-transpose) inside its own bounding box."""
    AXES = ['horizontal', 'vertical', 'diagonal', 'anti_diagonal']

    def __init__(self, axis: str):
        self.axis = axis # 'horizontal', 'vertical', 'diagonal', 'anti_diagonal'

    @classmethod
    def random_init(cls):
        return cls(random.choice(cls.AXES))

    def mutate_params(self):
        opts = list(self.AXES)
        if self.axis in opts: opts.remove(self.axis)
        self.axis = random.choice(opts)
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords: return entity
        rs = [r for r, c in entity.coords]
        cs = [c for r, c in entity.coords]
        min_r, max_r, min_c, max_c = min(rs), max(rs), min(cs), max(cs)

        def reflect_pt(r: int, c: int) -> Tuple[int, int]:
            if self.axis == 'horizontal':
                return (max_r - (r - min_r), c)
            elif self.axis == 'vertical':
                return (r, max_c - (c - min_c))
            elif self.axis == 'diagonal':
                return (min_r + (c - min_c), min_c + (r - min_r))
            elif self.axis == 'anti_diagonal':
                h, w = max_r - min_r + 1, max_c - min_c + 1
                return (min_r + (w - 1 - (c - min_c)), min_c + (h - 1 - (r - min_r)))
            return (r, c)

        new_coords = list({reflect_pt(r, c) for r, c in entity.coords})
        if entity.pixel_colors:
            entity.pixel_colors = {reflect_pt(r, c): col for (r, c), col in entity.pixel_colors.items()}
        entity.coords = new_coords
        return entity

    def __repr__(self):
        return f"Reflection('{self.axis}')"


class ScalePropagator(EA_Propagator):
    """Scales entity by a factor."""
    def __init__(self, factor: int, mode: str = "global"):
        self.factor = factor
        self.mode = mode

    @classmethod
    def random_init(cls):
        return cls(random.choice([2, 3, 4]), random.choice(["global", "local"]))

    def mutate_params(self):
        if random.random() < 0.5:
            opts = [f for f in [2, 3, 4] if f != self.factor]
            self.factor = random.choice(opts)
        else:
            self.mode = "local" if self.mode == "global" else "global"
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords or self.factor <= 1: return entity
        min_r = min(r for r, c in entity.coords)
        min_c = min(c for r, c in entity.coords)
        new_coords = []
        new_pixel_colors = {} if entity.pixel_colors else None

        for r, c in entity.coords:
            base_r = r * self.factor if self.mode == "global" else min_r + (r - min_r) * self.factor
            base_c = c * self.factor if self.mode == "global" else min_c + (c - min_c) * self.factor
            pt_color = entity.pixel_colors.get((r, c), entity.color) if entity.pixel_colors else entity.color
            for dr in range(self.factor):
                for dc in range(self.factor):
                    scaled_pt = (base_r + dr, base_c + dc)
                    new_coords.append(scaled_pt)
                    if new_pixel_colors is not None:
                        new_pixel_colors[scaled_pt] = pt_color

        entity.coords = list(set(new_coords))
        entity.state = len(entity.coords)
        if new_pixel_colors is not None: entity.pixel_colors = new_pixel_colors
        return entity

    def __repr__(self):
        return f"Scale({self.factor}x, mode='{self.mode}')"


class CropPropagator(EA_Propagator):
    """Crops entity to sub-bounding box defined by margin offset."""
    def __init__(self, margin: int):
        self.margin = margin

    @classmethod
    def random_init(cls):
        # FIX: margin 0 keeps every pixel (a no-op), so it is no longer drawn
        return cls(random.choice([1, 2]))

    def mutate_params(self):
        self.margin = 2 if self.margin == 1 else 1
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if len(entity.coords) <= 4: return entity
        rs = [r for r, c in entity.coords]
        cs = [c for r, c in entity.coords]
        min_r, max_r, min_c, max_c = min(rs), max(rs), min(cs), max(cs)
        
        cropped = [
            (r, c) for r, c in entity.coords
            if (min_r + self.margin) <= r <= (max_r - self.margin) and (min_c + self.margin) <= c <= (max_c - self.margin)
        ]
        if cropped:
            entity.coords = cropped
            entity.state = len(cropped)
            trim_pixel_colors(entity)
        return entity

    def __repr__(self):
        return f"Crop(margin={self.margin})"


class PaddingPropagator(EA_Propagator):
    """Adds a border padding around the entity bounding box."""
    def __init__(self, pad_width: int, pad_color: int = -1):
        self.pad_width = pad_width
        self.pad_color = pad_color

    @classmethod
    def random_init(cls):
        return cls(1, random.choice([-1, 1, 2, 3, 4]))

    def mutate_params(self):
        self.pad_color = random.randint(1, 9)
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords: return entity
        rs = [r for r, c in entity.coords]
        cs = [c for r, c in entity.coords]
        min_r, max_r, min_c, max_c = min(rs) - self.pad_width, max(rs) + self.pad_width, min(cs) - self.pad_width, max(cs) + self.pad_width
        
        padded_coords = set(entity.coords)
        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                if r == min_r or r == max_r or c == min_c or c == max_c:
                    padded_coords.add((r, c))

        # FIX: "self" colour of a multicolor entity is its dominant colour, never -1
        color_val = dominant_color(entity) if self.pad_color == -1 else self.pad_color
        original = set(entity.coords)
        entity.pixel_colors = {
            pt: (pixel_color_of(entity, pt) if pt in original else color_val)
            for pt in padded_coords
        }
        entity.coords = list(padded_coords)
        entity.state = len(entity.coords)
        return entity

    def __repr__(self):
        return f"Padding(w={self.pad_width}, col={self.pad_color})"

# ------------------------------------------
# CATEGORY 2: Object Manipulation
# ------------------------------------------
class ExtractionPropagator(EA_Propagator):
    """Groups / filters adjacent pixels based on connectivity."""
    def __init__(self, connectivity: int):
        self.connectivity = connectivity # 4 or 8

    @classmethod
    def random_init(cls):
        return cls(random.choice([4, 8]))

    def mutate_params(self):
        self.connectivity = 8 if self.connectivity == 4 else 4
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if len(entity.coords) <= 1: return entity
        dirs = [(-1,0), (1,0), (0,-1), (0,1)]
        if self.connectivity == 8:
            dirs += [(-1,-1), (-1,1), (1,-1), (1,1)]
        
        coord_set = set(entity.coords)
        visited = set()
        components = []

        for r, c in entity.coords:
            if (r, c) not in visited:
                comp = []
                q = deque([(r, c)])
                visited.add((r, c))
                while q:
                    curr = q.popleft()
                    comp.append(curr)
                    for dr, dc in dirs:
                        neighbor = (curr[0] + dr, curr[1] + dc)
                        if neighbor in coord_set and neighbor not in visited:
                            visited.add(neighbor)
                            q.append(neighbor)
                components.append(comp)

        largest_comp = max(components, key=len)
        entity.coords = largest_comp
        entity.state = len(largest_comp)
        trim_pixel_colors(entity)
        return entity

    def __repr__(self):
        return f"Extraction(conn={self.connectivity})"


class OverlayPropagator(EA_Propagator):
    """
    Lays the entity on top of a solid layer of blend_color the size of its bounding box:
    background cells inside the bounding box become blend_color, the entity's own pixels stay.
    FIX: the old version recoloured the entity's colour-0 pixels, which never exist, so it never did anything.
    (Stacking whole grid parts on top of each other is OverlayPartsPropagator.)
    """
    def __init__(self, blend_color: int):
        self.blend_color = blend_color

    @classmethod
    def random_init(cls):
        return cls(random.randint(1, 9))

    def mutate_params(self):
        self.blend_color = random.randint(1, 9)
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords: return entity
        min_r, max_r, min_c, max_c = _bbox(entity.coords)
        colors = entity_colors(entity)
        changed = False
        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                if (r, c) in colors:
                    continue
                # never paint over another object that sits inside the bounding box
                if grid is not None and _in_bounds((r, c), grid.shape) and grid[r, c] != 0:
                    continue
                colors[(r, c)] = self.blend_color
                changed = True
        return set_entity_colors(entity, colors) if changed else entity

    def __repr__(self):
        return f"Overlay(blend_col={self.blend_color})"


class DeletionPropagator(EA_Propagator):
    """Removes an agent entirely from the grid."""
    def __init__(self):
        pass

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        entity.coords = []
        entity.state = 0
        entity.pixel_colors = {}
        return entity

    def __repr__(self):
        return "Deletion()"

# ------------------------------------------
# CATEGORY 3: Recoloring & Painting Actions
# ------------------------------------------
class RecolorPropagator(EA_Propagator):
    """Swaps color of entity."""
    def __init__(self, new_color: int):
        self.new_color = new_color
        
    @classmethod
    def random_init(cls):
        return cls(random.randint(1, 9))
        
    def mutate_params(self):
        self.new_color = random.randint(1, 9)
        return self
        
    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        entity.color = self.new_color
        if entity.pixel_colors:
            entity.pixel_colors = {pt: self.new_color for pt in entity.coords}
        return entity
        
    def __repr__(self):
        return f"Recolor({self.new_color})"


class ConditionalRecoloringPropagator(EA_Propagator):
    """Colors an agent based on its inherent properties (size/role)."""
    def __init__(self, condition_role: str, new_color: int):
        self.condition_role = condition_role
        self.new_color = new_color

    @classmethod
    def random_init(cls):
        return cls(random.choice(["hollow_box", "ortho_line", "uncomplete_box", "all"]), random.randint(1, 9))

    def mutate_params(self):
        self.new_color = random.randint(1, 9)
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if self.condition_role == "all" or entity.role == self.condition_role:
            entity.color = self.new_color
            if entity.pixel_colors:
                entity.pixel_colors = {pt: self.new_color for pt in entity.coords}
        return entity

    def __repr__(self):
        return f"ConditionalRecolor(rule='{self.condition_role}', col={self.new_color})"


class FloodFillPropagator(EA_Propagator):
    """Fills enclosed interior pixels of a hollow box or closed contour."""
    def __init__(self, fill_color: int = -1):
        self.fill_color = fill_color

    @classmethod
    def random_init(cls):
        return cls(random.choice([-1, -1, -1] + list(range(1, 10))))

    def mutate_params(self):
        self.fill_color = random.choice([-1, -1] + list(range(1, 10)))
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if len(entity.coords) < 4: return entity
        rs = [r for r, c in entity.coords]
        cs = [c for r, c in entity.coords]
        min_r, max_r = min(rs), max(rs)
        min_c, max_c = min(cs), max(cs)
        if (max_r - min_r) < 2 or (max_c - min_c) < 2: return entity

        wall_set = set(entity.coords)
        exterior = set()
        queue = deque()

        for r in range(min_r, max_r + 1):
            for c in (min_c, max_c):
                if (r, c) not in wall_set and (r, c) not in exterior:
                    exterior.add((r, c)); queue.append((r, c))
        for c in range(min_c, max_c + 1):
            for r in (min_r, max_r):
                if (r, c) not in wall_set and (r, c) not in exterior:
                    exterior.add((r, c)); queue.append((r, c))

        while queue:
            cr, cc = queue.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = cr + dr, cc + dc
                if min_r <= nr <= max_r and min_c <= nc <= max_c:
                    if (nr, nc) not in wall_set and (nr, nc) not in exterior:
                        exterior.add((nr, nc)); queue.append((nr, nc))

        enclosed = [(r, c) for r in range(min_r, max_r + 1) for c in range(min_c, max_c + 1) if (r, c) not in wall_set and (r, c) not in exterior]
        if not enclosed: return entity

        target_color = entity.color if (self.fill_color == -1 or entity.color == -1) else self.fill_color
        if target_color == entity.color:
            entity.coords = list(wall_set.union(enclosed))
            entity.state = len(entity.coords)
            if entity.role == "hollow_box": entity.role = "filled_box"; entity.filledness = 1.0
        else:
            # FIX: keep each wall pixel's own colour (was entity.color, i.e. -1 for multicolor walls)
            new_pixel_colors = {pt: pixel_color_of(entity, pt) for pt in wall_set}
            for pt in enclosed: new_pixel_colors[pt] = target_color
            entity.pixel_colors = new_pixel_colors
            entity.coords = list(wall_set.union(enclosed))
            entity.state = len(entity.coords)
            entity.color = -1
        return entity

    def __repr__(self):
        col_label = "self" if self.fill_color == -1 else str(self.fill_color)
        return f"FloodFill(color={col_label})"


class LineDrawingPropagator(EA_Propagator):
    """Shoots a straight ray line of pixels in direction until hitting border or obstacle.
    All 8 directions; both=True also shoots the opposite way (a full line through the entity)."""
    DIRECTIONS = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]

    def __init__(self, direction: Tuple[int, int], line_color: int = -1, both: bool = False):
        self.direction = direction
        self.line_color = line_color
        self.both = both

    @classmethod
    def random_init(cls):
        return cls(random.choice(cls.DIRECTIONS), random.choice([-1, 1, 2, 3, 4, 5]), random.random() < 0.3)

    def mutate_params(self):
        if random.random() < 0.7:
            self.direction = random.choice(self.DIRECTIONS)
        else:
            self.both = not self.both
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords or grid is None: return entity
        rows, cols = grid.shape
        original = set(entity.coords)
        # FIX: entity keeps its own pixel colours; only the new ray pixels get the line colour.
        # With line_color == -1 each ray inherits the colour of the pixel it starts from (never -1).
        new_colors = {pt: pixel_color_of(entity, pt) for pt in original}
        directions = [self.direction]
        if self.both:
            directions.append((-self.direction[0], -self.direction[1]))

        for dr, dc in directions:
            for start_r, start_c in entity.coords:
                ray_color = pixel_color_of(entity, (start_r, start_c)) if self.line_color == -1 else self.line_color
                cr, cc = start_r + dr, start_c + dc
                while 0 <= cr < rows and 0 <= cc < cols:
                    if grid[cr, cc] != 0 and (cr, cc) not in original:
                        break
                    if (cr, cc) not in new_colors:
                        new_colors[(cr, cc)] = ray_color
                    cr += dr
                    cc += dc

        entity.coords = list(new_colors.keys())
        entity.pixel_colors = new_colors
        entity.state = len(entity.coords)
        return entity

    def __repr__(self):
        both = ", both" if self.both else ""
        return f"LineDrawing(dir={self.direction}, col={self.line_color}{both})"

# ------------------------------------------
# CATEGORY 4: Composition & Pattern Generation
# ------------------------------------------
class DuplicationPropagator(EA_Propagator):
    """Copies and pastes agent at relative offset locations."""
    def __init__(self, offset_r: int, offset_c: int):
        self.offset_r = offset_r
        self.offset_c = offset_c

    @classmethod
    def random_init(cls):
        return cls(random.choice([-3, 0, 3]), random.choice([-3, 0, 3]))

    def mutate_params(self):
        self.offset_r += random.choice([-1, 0, 1])
        self.offset_c += random.choice([-1, 0, 1])
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords: return entity
        duplicated = set(entity.coords)
        for r, c in entity.coords:
            duplicated.add((r + self.offset_r, c + self.offset_c))

        entity.coords = list(duplicated)
        if entity.pixel_colors:
            new_map = copy.deepcopy(entity.pixel_colors)
            for (r, c), col in entity.pixel_colors.items():
                new_map[(r + self.offset_r, c + self.offset_c)] = col
            entity.pixel_colors = new_map
        entity.state = len(entity.coords)
        return entity

    def __repr__(self):
        return f"Duplication(dr={self.offset_r}, dc={self.offset_c})"


class TilingPropagator(EA_Propagator):
    """Repeats a small motif across grid bounds."""
    def __init__(self, stride_r: int, stride_c: int):
        self.stride_r = stride_r
        self.stride_c = stride_c

    @classmethod
    def random_init(cls):
        return cls(random.randint(2, 5), random.randint(2, 5))

    def mutate_params(self):
        self.stride_r = max(1, self.stride_r + random.choice([-1, 1]))
        self.stride_c = max(1, self.stride_c + random.choice([-1, 1]))
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords or grid is None: return entity
        rows, cols = grid.shape
        sr, sc = max(1, self.stride_r), max(1, self.stride_c)
        tiled = set(entity.coords)
        new_pixel_colors = dict(entity.pixel_colors) if entity.pixel_colors else None

        # FIX: offsets are whole multiples of the stride (always include 0), so tiles stay in phase
        # with the original motif regardless of grid size.
        for tr in range(-(rows // sr) * sr, rows, sr):
            for tc in range(-(cols // sc) * sc, cols, sc):
                for r, c in entity.coords:
                    nr, nc = r + tr, c + tc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        tiled.add((nr, nc))
                        if new_pixel_colors is not None and (nr, nc) not in new_pixel_colors:
                            new_pixel_colors[(nr, nc)] = pixel_color_of(entity, (r, c))

        entity.coords = list(tiled)
        if new_pixel_colors is not None:
            entity.pixel_colors = new_pixel_colors
        entity.state = len(entity.coords)
        return entity

    def __repr__(self):
        return f"Tiling(stride=({self.stride_r},{self.stride_c}))"


class SymmetryCompletionPropagator(EA_Propagator):
    """Reflects partially drawn agent to make it perfectly symmetrical."""
    def __init__(self, sym_type: str):
        self.sym_type = sym_type # 'horizontal', 'vertical'

    @classmethod
    def random_init(cls):
        return cls(random.choice(['horizontal', 'vertical']))

    def mutate_params(self):
        self.sym_type = 'vertical' if self.sym_type == 'horizontal' else 'horizontal'
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords: return entity
        rs = [r for r, c in entity.coords]
        cs = [c for r, c in entity.coords]
        min_r, max_r, min_c, max_c = min(rs), max(rs), min(cs), max(cs)

        completed = set(entity.coords)
        new_pixel_colors = copy.deepcopy(entity.pixel_colors) if entity.pixel_colors else {}
        
        for r, c in entity.coords:
            base_color = entity.pixel_colors.get((r, c), entity.color) if entity.pixel_colors else entity.color
            
            if self.sym_type == 'horizontal':
                new_pt = (max_r - (r - min_r), c)
            elif self.sym_type == 'vertical':
                new_pt = (r, max_c - (c - min_c))
            else:
                continue
                
            completed.add(new_pt)
            new_pixel_colors[new_pt] = base_color

        entity.coords = list(completed)
        if entity.pixel_colors: 
            entity.pixel_colors = new_pixel_colors
        entity.state = len(completed)
        return entity

    def __repr__(self):
        return f"SymmetryCompletion(type='{self.sym_type}')"

class BoxCompletionPropagator(EA_Propagator):
    """
    Completes an incomplete box using its bounding box.
      mode='border'      -> fills every gap in the perimeter (box colour)           -> hollow/partial box
      mode='fill'        -> fills the whole bounding box (box colour)               -> filled_box
      mode='border+fill' -> completes the perimeter, paints the interior fill_color  -> filled_box
                            (fill_color=-1 means the box's own colour)
    Pixels the box already has keep their colour, except the interior in 'border+fill' mode.
    """
    MODES = ["border", "fill", "border+fill"]

    def __init__(self, mode: str = "border", fill_color: int = -1):
        self.mode = mode
        self.fill_color = fill_color

    @classmethod
    def random_init(cls):
        return cls(random.choice(cls.MODES), random.choice([-1, -1, -1] + list(range(1, 10))))

    def mutate_params(self):
        if random.random() < 0.5:
            self.mode = random.choice([m for m in self.MODES if m != self.mode])
        else:
            self.fill_color = random.choice([-1] + list(range(1, 10)))
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if len(entity.coords) < 3:
            return entity
        rs = [r for r, _ in entity.coords]
        cs = [c for _, c in entity.coords]
        min_r, max_r, min_c, max_c = min(rs), max(rs), min(cs), max(cs)
        if max_r == min_r or max_c == min_c:  # a line has no box to complete
            return entity

        box_color = dominant_color(entity)
        if box_color < 0:
            return entity

        perimeter = {(r, c) for r in range(min_r, max_r + 1) for c in (min_c, max_c)}
        perimeter |= {(r, c) for c in range(min_c, max_c + 1) for r in (min_r, max_r)}
        interior = {(r, c) for r in range(min_r + 1, max_r) for c in range(min_c + 1, max_c)}

        colors = {pt: pixel_color_of(entity, pt) for pt in entity.coords}
        for pt in perimeter:
            colors.setdefault(pt, box_color)

        if self.mode == "fill":
            for pt in interior:
                colors.setdefault(pt, box_color)
        elif self.mode == "border+fill":
            inner_color = box_color if self.fill_color == -1 else self.fill_color
            for pt in interior:
                colors[pt] = inner_color

        entity.coords = list(colors.keys())
        entity.pixel_colors = colors
        entity.state = len(entity.coords)
        total_area = (max_r - min_r + 1) * (max_c - min_c + 1)
        entity.filledness = entity.state / total_area

        interior_have = sum(1 for pt in interior if pt in colors)
        if not interior or interior_have == len(interior):
            entity.role = "filled_box" if interior else "hollow_box"
        elif interior_have == 0:
            entity.role = "hollow_box"
        else:
            entity.role = "partially_filled_box"

        if len({c for c in colors.values() if c >= 0}) > 1:
            entity.color = -1  # now multicolour; per-pixel colours carry the detail
        return entity

    def __repr__(self):
        col = "self" if self.fill_color == -1 else str(self.fill_color)
        return f"BoxCompletion(mode='{self.mode}'" + (f", fill={col})" if self.mode == "border+fill" else ")")


class PatternCompletionPropagator(EA_Propagator):
    """
    Repaints a pattern entity from its motif.
      scope='region' -> repairs damaged cells inside the pattern's own area
      scope='grid'   -> extends the motif (same phase) across the whole grid
    No-op for entities that are not patterns.
    """
    SCOPES = ["region", "grid"]

    def __init__(self, scope: str = "region"):
        self.scope = scope

    @classmethod
    def random_init(cls):
        return cls(random.choice(cls.SCOPES))

    def mutate_params(self):
        self.scope = "grid" if self.scope == "region" else "region"
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        motif = getattr(entity, "motif", None)
        region = getattr(entity, "pattern_region", None)
        if motif is None or region is None:
            return entity
        r0, c0, h, w = region
        if self.scope == "grid":
            if grid is None:
                return entity
            top, left, height, width = 0, 0, grid.shape[0], grid.shape[1]
        else:
            top, left, height, width = r0, c0, h, w

        pr, pc = motif.shape
        new_colors = {}
        for r in range(top, top + height):
            for c in range(left, left + width):
                v = int(motif[(r - r0) % pr, (c - c0) % pc])
                if v != 0:
                    new_colors[(r, c)] = v

        entity.coords = list(new_colors.keys())
        entity.pixel_colors = new_colors
        entity.state = len(entity.coords)
        if self.scope == "grid":
            entity.pattern_region = (top, left, height, width)
        entity.pattern_agreement = 1.0
        return entity

    def __repr__(self):
        return f"PatternCompletion(scope='{self.scope}')"


# ------------------------------------------
# CATEGORY 5: Topology & Logical Actions
# ------------------------------------------
class ConnectivityPropagator(EA_Propagator):
    """
    Connects the entity to other pixels of the same colour.
      mode='orthogonal' -> straight lines along rows/columns to the next same-colour pixel that lines up
      mode='all'        -> the same, also along diagonals
      mode='endpoints'  -> old behaviour: L-shaped path between the entity's own first and last pixel
    Lines only cross background. path_color=-1 uses the colour being connected.
    FIX: the old version only joined pixels inside one entity, so two separate dots could never be connected.
    """
    MODES = ["orthogonal", "all", "endpoints"]

    def __init__(self, path_color: int = -1, mode: str = "orthogonal"):
        self.path_color = path_color
        self.mode = mode

    @classmethod
    def random_init(cls):
        return cls(random.choice([-1, -1, 1, 2, 3, 4, 5]), random.choice(cls.MODES))

    def mutate_params(self):
        if random.random() < 0.5:
            self.mode = random.choice([m for m in self.MODES if m != self.mode])
        else:
            self.path_color = random.choice([-1] + list(range(1, 10)))
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if self.mode != "endpoints":
            return self._connect_straight(entity, grid)
        if len(entity.coords) < 2: return entity
        pts = sorted(entity.coords)
        p1, p2 = pts[0], pts[-1]
        
        # FIX: original pixels keep their colours; with path_color == -1 the path takes the
        # start point's colour (never -1 for multicolor entities).
        color_val = pixel_color_of(entity, p1) if self.path_color == -1 else self.path_color
        new_colors = {pt: pixel_color_of(entity, pt) for pt in entity.coords}
        cr, cc = p1
        tr, tc = p2

        while cr != tr:
            cr += 1 if tr > cr else -1
            new_colors.setdefault((cr, cc), color_val)
        while cc != tc:
            cc += 1 if tc > cc else -1
            new_colors.setdefault((cr, cc), color_val)

        entity.coords = list(new_colors.keys())
        entity.pixel_colors = new_colors
        entity.state = len(entity.coords)
        return entity

    def _connect_straight(self, entity: Entity, grid: Optional[np.ndarray]) -> Entity:
        if not entity.coords or grid is None:
            return entity
        own = set(entity.coords)
        colors = entity_colors(entity)
        dirs = DIR_8 if self.mode == "all" else DIR_4
        changed = False
        for r, c in entity.coords:
            src = pixel_color_of(entity, (r, c))
            for dr, dc in dirs:
                path = []
                cr, cc = r + dr, c + dc
                while _in_bounds((cr, cc), grid.shape):
                    if (cr, cc) in own:          # runs back into the entity itself
                        break
                    v = int(grid[cr, cc])
                    if v != 0:
                        if v == src and path:    # reached another pixel of the same colour
                            col = src if self.path_color == -1 else self.path_color
                            for pt in path:
                                colors.setdefault(pt, col)
                            colors.setdefault((cr, cc), v)
                            changed = True
                        break
                    path.append((cr, cc))
                    cr += dr
                    cc += dc
        return set_entity_colors(entity, colors) if changed else entity

    def __repr__(self):
        if self.mode == "endpoints":
            return f"Connectivity(path_col={self.path_color})"
        return f"Connectivity(path_col={self.path_color}, mode='{self.mode}')"


# ------------------------------------------
# CATEGORY 6: Extended object actions
# (relational ones find the other objects from the grid, so the apply(entity, grid) signature stays)
# ------------------------------------------
def find_objects(grid: np.ndarray, connectivity: int = 8, by_color: bool = True) -> List[List[Tuple[int, int]]]:
    """All non-background objects of a grid (single-colour if by_color, else multicolour)."""
    dirs = DIR_8 if connectivity == 8 else DIR_4
    visited = np.zeros_like(grid, dtype=bool)
    objs = []
    for r, c in np.argwhere(grid != 0):
        r, c = int(r), int(c)
        if not visited[r, c]:
            objs.append(get_connected_component(grid, r, c, visited, dirs, match_color=by_color))
    return objs


def other_objects(entity: Entity, grid: np.ndarray, connectivity: int = 8, by_color: bool = True) -> List[List[Tuple[int, int]]]:
    """Objects of the grid once this entity's own pixels are masked out."""
    masked = grid.copy()
    for pt in entity.coords:
        if _in_bounds(pt, grid.shape):
            masked[pt] = 0
    return find_objects(masked, connectivity, by_color)


def enclosed_cells(coords) -> List[Tuple[int, int]]:
    """Cells inside the bounding box that the shape walls off from the bounding-box border (holes)."""
    if not coords:
        return []
    wall = set(coords)
    min_r, max_r, min_c, max_c = _bbox(coords)
    outside, queue = set(), deque()
    for r in range(min_r, max_r + 1):
        for c in range(min_c, max_c + 1):
            if (r in (min_r, max_r) or c in (min_c, max_c)) and (r, c) not in wall:
                outside.add((r, c)); queue.append((r, c))
    while queue:
        cr, cc = queue.popleft()
        for dr, dc in DIR_4:
            p = (cr + dr, cc + dc)
            if min_r <= p[0] <= max_r and min_c <= p[1] <= max_c and p not in wall and p not in outside:
                outside.add(p); queue.append(p)
    return [(r, c) for r in range(min_r, max_r + 1) for c in range(min_c, max_c + 1)
            if (r, c) not in wall and (r, c) not in outside]


def _translate(entity: Entity, dr: int, dc: int) -> Entity:
    return set_entity_colors(entity, {(r + dr, c + dc): col for (r, c), col in entity_colors(entity).items()})


class HollowPropagator(EA_Propagator):
    """Removes the interior of an entity, keeping only pixels that touch the outside (its outline)."""
    def __init__(self, connectivity: int = 4):
        self.connectivity = connectivity

    @classmethod
    def random_init(cls):
        return cls(random.choice([4, 8]))

    def mutate_params(self):
        self.connectivity = 8 if self.connectivity == 4 else 4
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if len(entity.coords) < 5:
            return entity
        own = set(entity.coords)
        dirs = DIR_4 if self.connectivity == 4 else DIR_8
        keep = {pt: col for pt, col in entity_colors(entity).items()
                if any((pt[0] + dr, pt[1] + dc) not in own for dr, dc in dirs)}
        if len(keep) == len(own):
            return entity
        set_entity_colors(entity, keep)
        if entity.role == "filled_box":
            entity.role = "hollow_box"
        return entity

    def __repr__(self):
        return f"Hollow(conn={self.connectivity})"


class SurroundPropagator(EA_Propagator):
    """Paints a one-pixel ring of ring_color around the entity, on background cells only.
    ring_color=-1 uses each pixel's own colour."""
    def __init__(self, ring_color: int = 1, connectivity: int = 8):
        self.ring_color = ring_color
        self.connectivity = connectivity

    @classmethod
    def random_init(cls):
        return cls(random.choice([-1] + list(range(1, 10))), random.choice([4, 8]))

    def mutate_params(self):
        if random.random() < 0.7:
            self.ring_color = random.choice([-1] + list(range(1, 10)))
        else:
            self.connectivity = 8 if self.connectivity == 4 else 4
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords or grid is None:
            return entity
        own = set(entity.coords)
        colors = entity_colors(entity)
        dirs = DIR_4 if self.connectivity == 4 else DIR_8
        for r, c in entity.coords:
            col = pixel_color_of(entity, (r, c)) if self.ring_color == -1 else self.ring_color
            for dr, dc in dirs:
                p = (r + dr, c + dc)
                if p not in own and _in_bounds(p, grid.shape) and grid[p] == 0:
                    colors.setdefault(p, col)
        return set_entity_colors(entity, colors)

    def __repr__(self):
        return f"Surround(col={self.ring_color}, conn={self.connectivity})"


class CrossPropagator(EA_Propagator):
    """Draws the full row and column through every pixel of the entity.
    stop_at_obstacle=True stops at the first non-background cell; False skips over it and keeps going."""
    def __init__(self, line_color: int = -1, stop_at_obstacle: bool = True):
        self.line_color = line_color
        self.stop_at_obstacle = stop_at_obstacle

    @classmethod
    def random_init(cls):
        return cls(random.choice([-1, -1] + list(range(1, 10))), random.choice([True, False]))

    def mutate_params(self):
        if random.random() < 0.5:
            self.stop_at_obstacle = not self.stop_at_obstacle
        else:
            self.line_color = random.choice([-1] + list(range(1, 10)))
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords or grid is None:
            return entity
        own = set(entity.coords)
        colors = entity_colors(entity)
        for r, c in entity.coords:
            col = pixel_color_of(entity, (r, c)) if self.line_color == -1 else self.line_color
            for dr, dc in DIR_4:
                cr, cc = r + dr, c + dc
                while _in_bounds((cr, cc), grid.shape):
                    if grid[cr, cc] != 0 and (cr, cc) not in own:
                        if self.stop_at_obstacle:
                            break
                    else:
                        colors.setdefault((cr, cc), col)
                    cr += dr
                    cc += dc
        return set_entity_colors(entity, colors)

    def __repr__(self):
        return f"Cross(col={self.line_color}, stop={self.stop_at_obstacle})"


class FillRowsColsPropagator(EA_Propagator):
    """Fills the background cells of every row and/or column the entity occupies."""
    AXES = ["row", "col", "both"]

    def __init__(self, axis: str = "row", fill_color: int = -1):
        self.axis = axis
        self.fill_color = fill_color

    @classmethod
    def random_init(cls):
        return cls(random.choice(cls.AXES), random.choice([-1, -1] + list(range(1, 10))))

    def mutate_params(self):
        if random.random() < 0.5:
            self.axis = random.choice([a for a in self.AXES if a != self.axis])
        else:
            self.fill_color = random.choice([-1] + list(range(1, 10)))
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords or grid is None:
            return entity
        col = dominant_color(entity) if self.fill_color == -1 else self.fill_color
        if col < 0:
            return entity
        rows, cols = grid.shape
        colors = entity_colors(entity)
        if self.axis in ("row", "both"):
            for r in {r for r, _ in entity.coords if 0 <= r < rows}:
                for c in range(cols):
                    if grid[r, c] == 0:
                        colors.setdefault((r, c), col)
        if self.axis in ("col", "both"):
            for c in {c for _, c in entity.coords if 0 <= c < cols}:
                for r in range(rows):
                    if grid[r, c] == 0:
                        colors.setdefault((r, c), col)
        return set_entity_colors(entity, colors)

    def __repr__(self):
        return f"FillRowsCols(axis='{self.axis}', col={self.fill_color})"


def _bbox_gap(a, b) -> int:
    """Number of empty rows + columns between two bounding boxes (0 if they touch/overlap)."""
    gap_r = max(0, b[0] - a[1] - 1, a[0] - b[1] - 1)
    gap_c = max(0, b[2] - a[3] - 1, a[2] - b[3] - 1)
    return gap_r + gap_c


def pick_target(entity: Entity, grid: np.ndarray, target: str) -> Optional[List[Tuple[int, int]]]:
    """Another object of the grid: 'nearest', 'same_color', 'other_color' (nearest of each) or 'largest'."""
    objs = other_objects(entity, grid, connectivity=8, by_color=False)
    me = dominant_color(entity)
    if target == "same_color":
        objs = [o for o in objs if any(grid[p] == me for p in o)]
    elif target == "other_color":
        objs = [o for o in objs if not any(grid[p] == me for p in o)]
    if not objs:
        return None
    if target == "largest":
        return max(objs, key=len)
    eb = _bbox(entity.coords)
    return min(objs, key=lambda o: (_bbox_gap(eb, _bbox(o)), -len(o)))


class MoveToPropagator(EA_Propagator):
    """
    Moves the entity relative to another object found in the grid.
      mode='touch'     -> slides toward the target until it touches it (or any obstacle)
      mode='align_row' -> shifts vertically so its centre row matches the target's
      mode='align_col' -> shifts horizontally so its centre column matches the target's
    """
    TARGETS = ["nearest", "same_color", "other_color", "largest"]
    MODES = ["touch", "align_row", "align_col"]

    def __init__(self, target: str = "nearest", mode: str = "touch"):
        self.target = target
        self.mode = mode

    @classmethod
    def random_init(cls):
        return cls(random.choice(cls.TARGETS), random.choice(cls.MODES))

    def mutate_params(self):
        if random.random() < 0.5:
            self.target = random.choice([t for t in self.TARGETS if t != self.target])
        else:
            self.mode = random.choice([m for m in self.MODES if m != self.mode])
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords or grid is None:
            return entity
        tgt = pick_target(entity, grid, self.target)
        if tgt is None:
            return entity
        er0, er1, ec0, ec1 = _bbox(entity.coords)
        tr0, tr1, tc0, tc1 = _bbox(tgt)

        if self.mode == "align_row":
            dr = int(round(((tr0 + tr1) - (er0 + er1)) / 2))
            return _translate(entity, dr, 0) if dr else entity
        if self.mode == "align_col":
            dc = int(round(((tc0 + tc1) - (ec0 + ec1)) / 2))
            return _translate(entity, 0, dc) if dc else entity

        # touch: move along the axis that separates the two boxes
        rows_overlap = not (er1 < tr0 or tr1 < er0)
        cols_overlap = not (ec1 < tc0 or tc1 < ec0)
        gap_r = max(tr0 - er1, er0 - tr1)
        gap_c = max(tc0 - ec1, ec0 - tc1)
        if rows_overlap and cols_overlap:
            return entity
        if cols_overlap or (not rows_overlap and gap_r >= gap_c):
            step = (1 if tr0 > er1 else -1, 0)
        else:
            step = (0, 1 if tc0 > ec1 else -1)
        own = set(entity.coords)
        cur = list(entity.coords)
        moved = 0
        while moved < max(grid.shape):
            nxt = [(r + step[0], c + step[1]) for r, c in cur]
            if any(not _in_bounds(p, grid.shape) or (grid[p] != 0 and p not in own) for p in nxt):
                break
            cur = nxt
            moved += 1
        return _translate(entity, step[0] * moved, step[1] * moved) if moved else entity

    def __repr__(self):
        return f"MoveTo(target='{self.target}', mode='{self.mode}')"


def has_property(entity: Entity, grid: Optional[np.ndarray], prop: str) -> bool:
    n = len(entity.coords)
    if prop in ("largest", "smallest", "not_largest"):
        if grid is None:
            return False
        others = [len(o) for o in other_objects(entity, grid, connectivity=8, by_color=True)]
        if not others:
            return prop == "largest"
        if prop == "largest":
            return n > max(others)
        if prop == "smallest":
            return n < min(others)
        return n <= max(others)
    if prop == "touches_border":
        if grid is None:
            return False
        h, w = grid.shape
        return any(r == 0 or c == 0 or r == h - 1 or c == w - 1 for r, c in entity.coords)
    if prop == "has_hole":
        return len(enclosed_cells(entity.coords)) > 0
    if prop == "symmetric":
        min_r, max_r, min_c, max_c = _bbox(entity.coords)
        own = set(entity.coords)
        return ({(max_r - (r - min_r), c) for r, c in own} == own
                or {(r, max_c - (c - min_c)) for r, c in own} == own)
    return False


class RecolorByPropertyPropagator(EA_Propagator):
    """Recolours the entity only if it has a property relative to the other objects in the grid."""
    PROPS = ["largest", "smallest", "not_largest", "touches_border", "has_hole", "symmetric"]

    def __init__(self, prop: str = "largest", new_color: int = 1):
        self.prop = prop
        self.new_color = new_color

    @classmethod
    def random_init(cls):
        return cls(random.choice(cls.PROPS), random.randint(1, 9))

    def mutate_params(self):
        if random.random() < 0.5:
            self.prop = random.choice([p for p in self.PROPS if p != self.prop])
        else:
            self.new_color = random.randint(1, 9)
        return self

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        if not entity.coords or not has_property(entity, grid, self.prop):
            return entity
        entity.color = self.new_color
        if entity.pixel_colors:
            entity.pixel_colors = {pt: self.new_color for pt in entity.coords}
        return entity

    def __repr__(self):
        return f"RecolorIf(prop='{self.prop}', col={self.new_color})"


# ==========================================
# 2. EVOLUTIONARY SOLVER
# ==========================================
class AgentPatientSolver:
    def __init__(self):
        self.propagators = [
            ShiftPropagator,
            GravityShiftPropagator,
            RotatePropagator,
            ReflectionPropagator,
            ScalePropagator,
            CropPropagator,
            PaddingPropagator,
            ExtractionPropagator,
            OverlayPropagator,
            DeletionPropagator,
            RecolorPropagator,
            ConditionalRecoloringPropagator,
            FloodFillPropagator,
            LineDrawingPropagator,
            DuplicationPropagator,
            TilingPropagator,
            SymmetryCompletionPropagator,
            BoxCompletionPropagator,
            PatternCompletionPropagator,
            ConnectivityPropagator,
            HollowPropagator,
            SurroundPropagator,
            CrossPropagator,
            FillRowsColsPropagator,
            MoveToPropagator,
            RecolorByPropertyPropagator,
        ]
        self.pop_size = 60
        self.generations = 40
        self.mutation_rate = 0.45
        self.max_length = 3

    def fitness(
        self,
        agent: Entity,
        patient: Entity,
        genome: List[EA_Propagator],
        input_grid: Optional[np.ndarray] = None,
        output_grid: Optional[np.ndarray] = None
    ) -> float:
        sim_agent = copy.deepcopy(agent)
        
        for prop in genome:
            sim_agent = prop.apply(sim_agent, grid=input_grid)

        if sim_agent.pixel_colors and output_grid is not None and (patient.color == -1 or sim_agent.color == -1):
            # FIX: score every pixel the entity covers, not just those with a colour entry.
            # Pixels with no known colour (-1) count as wrong, so e.g. FloodFill(self) on a multicolor
            # entity no longer looks perfect while painting its holes black.
            rows, cols = output_grid.shape
            matching_pixels = sum(
                1 for (r, c) in sim_agent.coords
                if 0 <= r < rows and 0 <= c < cols
                and pixel_color_of(sim_agent, (r, c)) >= 0
                and output_grid[r, c] == pixel_color_of(sim_agent, (r, c))
            )
            color_score = 0.3 * (matching_pixels / max(len(sim_agent.coords), 1))
        else:
            color_score = 0.3 if sim_agent.color == patient.color else 0.0

        set_sim = set(sim_agent.coords)
        set_pat = set(patient.coords)
        
        intersection = len(set_sim.intersection(set_pat))
        union = len(set_sim.union(set_pat))
        iou_score = (intersection / union) * 0.7 if union > 0 else 0.0

        length_penalty = sum(
            0.005 if isinstance(p, GravityShiftPropagator) else 0.01
            for p in genome
        )
        
        return color_score + iou_score - length_penalty

    def mutate_genome(self, genome: List[EA_Propagator]) -> List[EA_Propagator]:
        if not genome:
            return [random.choice(self.propagators).random_init()]
        if random.random() > self.mutation_rate:
            return genome
            
        mutated = copy.deepcopy(genome)
        mutation = random.choice(['tweak', 'insert', 'delete', 'swap'])
        
        if mutation == 'tweak' and mutated:
            idx = random.randrange(len(mutated))
            mutated[idx] = mutated[idx].mutate_params()
        elif mutation == 'insert' and len(mutated) < self.max_length:
            mutated.insert(random.randrange(len(mutated) + 1), random.choice(self.propagators).random_init())
        elif mutation == 'delete' and len(mutated) > 1:
            mutated.pop(random.randrange(len(mutated)))
        elif mutation == 'swap' and len(mutated) > 1:
            i, j = random.sample(range(len(mutated)), 2)
            mutated[i], mutated[j] = mutated[j], mutated[i]
            
        return mutated

    def _build_seed_population(self) -> List[List[EA_Propagator]]:
        seeds = [
            [],
            [FloodFillPropagator(-1)],
            [GravityShiftPropagator("up")],
            [GravityShiftPropagator("down")],
            [GravityShiftPropagator("left")],
            [GravityShiftPropagator("right")],
            [ScalePropagator(2, "global")],
            [ScalePropagator(2, "local")],
            [RotatePropagator(90)],
            [ReflectionPropagator("horizontal")],
            [ReflectionPropagator("vertical")],
            [LineDrawingPropagator((0, 1))],
            [SymmetryCompletionPropagator("horizontal")],
            [BoxCompletionPropagator("border")],
            [BoxCompletionPropagator("fill")],
            [PatternCompletionPropagator("region")],
            [PatternCompletionPropagator("grid")],
            [ConnectivityPropagator(-1, "orthogonal")],
            [ConnectivityPropagator(-1, "all")],
            [HollowPropagator(4)],
            [CrossPropagator(-1, True)],
            [MoveToPropagator("nearest", "touch")],
            [LineDrawingPropagator((0, 1), both=True)],
            [LineDrawingPropagator((1, 0), both=True)],
        ]
        while len(seeds) < self.pop_size:
            length = random.randint(1, self.max_length)
            seeds.append([random.choice(self.propagators).random_init() for _ in range(length)])
        return seeds[:self.pop_size]

    def solve_joint(self, contexts: List[Dict[str, Any]], extra_seeds: Optional[List[List[EA_Propagator]]] = None,
                    tolerance: float = 0.02) -> Optional[List[EA_Propagator]]:
        """
        One genome for several agents at once (usually the same kind of object in different training
        pairs). Fitness = the worst agent's score, so a genome only wins by working for all of them.
        Returns a genome that scores within `tolerance` of each agent's own best, or None.
        """
        def scores(genome):
            return [self.fitness(c["agent"], c["patient"], genome,
                                 input_grid=c["input_grid"], output_grid=c["output_grid"]) for c in contexts]

        def good_enough(sc):
            return all(f >= c["fitness"] - tolerance for f, c in zip(sc, contexts))

        population = (extra_seeds or []) + self._build_seed_population()
        population = population[:self.pop_size]
        best_genome, best_fit = None, -1.0
        for _ in range(self.generations):
            scored = []
            for g in population:
                sc = scores(g)
                if good_enough(sc):
                    return g
                scored.append((min(sc), g))
            scored.sort(key=lambda x: x[0], reverse=True)
            if scored[0][0] > best_fit:
                best_fit, best_genome = scored[0]
            survivors = [g for _, g in scored[:self.pop_size // 4]]
            population = copy.deepcopy(survivors)
            while len(population) < self.pop_size:
                population.append(self.mutate_genome(random.choice(survivors)))
        return None

    def solve(
        self,
        agent: Entity,
        patient: Entity,
        input_grid: Optional[np.ndarray] = None,
        output_grid: Optional[np.ndarray] = None
    ) -> Tuple[float, List[EA_Propagator]]:
        population = self._build_seed_population()
        best_genome, best_fit = [], -1.0

        for _ in range(self.generations):
            scored = [
                (self.fitness(agent, patient, g, input_grid=input_grid, output_grid=output_grid), g)
                for g in population
            ]
            scored.sort(key=lambda x: x[0], reverse=True)
            
            if scored[0][0] > best_fit:
                best_fit, best_genome = scored[0]
                
            if best_fit >= 0.985:
                break

            survivors = [g for _, g in scored[:self.pop_size // 4]]
            population = copy.deepcopy(survivors)
            
            while len(population) < self.pop_size:
                population.append(self.mutate_genome(random.choice(survivors)))

        cleaned_genome = []
        sim_check = copy.deepcopy(agent)
        for prop in best_genome:
            prev_coords = set(sim_check.coords)
            prev_color = sim_check.color
            prev_pixel_colors = copy.deepcopy(sim_check.pixel_colors)

            sim_check = copy.deepcopy(prop).apply(sim_check, grid=input_grid)

            if (
                set(sim_check.coords) == prev_coords
                and sim_check.color == prev_color
                and sim_check.pixel_colors == prev_pixel_colors
            ):
                continue
            cleaned_genome.append(prop)

        return best_fit, cleaned_genome


# ==========================================
# 3. TEST PREDICTION & GRID RECONSTRUCTION HELPERS
# ==========================================
def format_genome(genome: List[EA_Propagator]) -> str:
    if not genome:
        return "[No Change]"
    return " -> ".join(repr(p) for p in genome)


def print_grid(grid: np.ndarray, title: str):
    print(f"\n  {title} (Shape: {grid.shape}):")
    for row in grid:
        print("    " + " ".join(str(cell) for cell in row))


def infer_target_grid_shape(
    test_input_shape: Tuple[int, int],
    train_shapes: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    applied_actions: List[Any]
) -> Tuple[int, int]:
    in_r, in_c = test_input_shape
    target_r, target_c = in_r, in_c

    if train_shapes:
        r_ratios = [out_s[0] / in_s[0] for in_s, out_s in train_shapes if in_s[0] > 0]
        c_ratios = [out_s[1] / in_s[1] for in_s, out_s in train_shapes if in_s[1] > 0]
        if (
            len(r_ratios) == len(train_shapes)
            and len(set(r_ratios)) == 1
            and len(set(c_ratios)) == 1
        ):
            target_r = int(round(in_r * r_ratios[0]))
            target_c = int(round(in_c * c_ratios[0]))
        else:
            unique_out_shapes = set(out_s for _, out_s in train_shapes)
            if len(unique_out_shapes) == 1:
                target_r, target_c = next(iter(unique_out_shapes))

    for action in applied_actions:
        if isinstance(action, list):
            for prop in action:
                if isinstance(prop, ScalePropagator) and prop.mode == "global":
                    target_r = max(target_r, in_r * prop.factor)
                    target_c = max(target_c, in_c * prop.factor)

    return (target_r, target_c)


def select_best_rule_for_agent(
    agent: Entity,
    global_rules: Dict[Tuple[str, Any], Dict[str, Any]],
    criteria_extractors: Dict[str, Any]
) -> Tuple[str, str, Any]:
    priority_order = [
        "Role + Color",
        "Role",
        "Priority Category",
        "Color",
        "Size",
        "Universal (All Agents)"
    ]
    
    for require_full_global in [True, False]:
        for crit_name in priority_order:
            attr_val = criteria_extractors[crit_name](agent)
            rule_entry = global_rules.get((crit_name, attr_val))
            if rule_entry is not None:
                if require_full_global and not rule_entry["is_global"]:
                    continue
                matched_by = f"{crit_name}={attr_val} ({rule_entry.get('scope', 'GLOBAL')})"
                return matched_by, rule_entry["rule_sig"], rule_entry["action"]

    return "Fallback (No matching global rule)", "[No Change]", []


RESOLVE_TOLERANCE = 0.02  # a borrowed genome may score this much below the agent's own best and still count


def resolve_conflict(entries: List[Tuple], solver: "AgentPatientSolver") -> Optional[Tuple[str, Any, int]]:
    """
    Several genomes for one criterion value: different training pairs often find different but
    equally good genomes (GA ties). Re-test every candidate genome on EVERY agent in the group;
    keep one that does as well as each agent's own genome. Prefer the most-voted candidate, then the
    best average score. Returns (rule_sig, action, n_agents) or None if no single genome explains all.
    """
    votes = Counter(sig for sig, *_ in entries)
    candidates = {}
    for sig, action, *_ in entries:
        if action != "DELETED":
            candidates.setdefault(sig, action)

    best = None
    for sig, action in candidates.items():
        scores = []
        for entry in entries:
            ctx = entry[2] if len(entry) > 2 else None
            if ctx is None or ctx.get("patient") is None:  # a deleted agent can't be explained by a genome
                scores = None
                break
            # Best score against any object of that pair's output (the GA may have settled on a
            # smaller patient for this pair while the candidate explains a bigger one just as well)
            f = max(
                solver.fitness(ctx["agent"], p, action,
                               input_grid=ctx["input_grid"], output_grid=ctx["output_grid"])
                for p in ctx.get("patients") or [ctx["patient"]]
            )
            if f < ctx["fitness"] - RESOLVE_TOLERANCE:
                scores = None
                break
            scores.append(f)
        if scores is None:
            continue
        rank = (votes[sig], sum(scores) / len(scores))
        if best is None or rank > best[0]:
            best = (rank, sig, action)

    if best is None:
        # No genome found for a single pair works for all of them. Search for one genome that works
        # for every agent of the group at once (e.g. "move toward the other object until touching",
        # where each pair alone was explained by a gravity shift in a different direction).
        joint = joint_resolve(entries, solver, list(candidates.values()))
        if joint is None:
            return None
        return format_genome(joint), joint, len(entries)
    return best[1], best[2], len(entries)


JOINT_MAX_AGENTS = 8       # joint search only for groups up to this size (it costs one GA run per group)
_JOINT_CACHE: Dict[Tuple[int, ...], Optional[List[EA_Propagator]]] = {}


def joint_resolve(entries: List[Tuple], solver: "AgentPatientSolver",
                  seeds: List[List[EA_Propagator]]) -> Optional[List[EA_Propagator]]:
    contexts = [e[2] for e in entries if len(e) > 2]
    if (len(contexts) != len(entries) or len(contexts) > JOINT_MAX_AGENTS
            or any(c is None or c.get("patient") is None for c in contexts)):
        return None
    key = tuple(sorted(id(c) for c in contexts))  # the same agents often show up under several criteria
    if key not in _JOINT_CACHE:
        genome = solver.solve_joint(contexts, extra_seeds=seeds, tolerance=RESOLVE_TOLERANCE)
        _JOINT_CACHE[key] = genome
        if genome is not None:
            print(f"  ✔ JOINT     | one genome for all {len(contexts)} agents: {format_genome(genome)}")
    return _JOINT_CACHE[key]


def discover_rules(
    cross_train_data: Dict[str, Dict[Any, Dict[str, List[Tuple]]]],
    solved_train_ids: List[str],
    genome_tracker: Dict[str, Dict[str, Any]],
    solver: Optional["AgentPatientSolver"] = None
) -> Dict[Tuple[str, Any], Dict[str, Any]]:
    """
    Generalise rules per criterion value (Role + Color, Role, Priority Category, Color, Size, Universal).

    A rule is recorded for (criterion, value) only when EVERY training agent with that value got the
    same rule signature (including "[DELETED]" and "[No Change]"). Conflicting values are skipped.
      is_global = True  -> that value appeared in every solved training pair
      is_global = False -> consistent, but seen in only some pairs (used only as a second-pass fallback)
    """
    rules: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    total_trains = len(solved_train_ids)
    _JOINT_CACHE.clear()  # keyed by object ids, which Python reuses between tasks

    for crit_name, by_value in cross_train_data.items():
        for attr_val, by_pair in by_value.items():
            entries = [entry for pair_entries in by_pair.values() for entry in pair_entries]
            sigs = Counter(entry[0] for entry in entries)
            pairs_seen = len(by_pair)
            is_global = pairs_seen == total_trains

            if len(sigs) != 1:
                summary = ", ".join(f"'{s}' x{n}" for s, n in sigs.most_common())
                resolved = resolve_conflict(entries, solver) if solver is not None else None
                if resolved is None:
                    print(f"  ✗ CONFLICT  | {crit_name}={attr_val} -> {summary}")
                    continue
                rule_sig, action, n_agents = resolved
                scope = f"{pairs_seen}/{total_trains} trains, {n_agents} agents, resolved"
                print(f"  ✔ RESOLVED  | {crit_name}={attr_val} -> '{rule_sig}' works for all of: {summary}")
                rules[(crit_name, attr_val)] = {
                    "rule_sig": rule_sig, "action": action, "is_global": is_global, "scope": scope,
                }
                mark = "✅ GLOBAL   " if is_global else "⚠️ PARTIAL  "
                print(f"  {mark}| {crit_name}={attr_val} -> '{rule_sig}' ({scope})")
                continue

            rule_sig = entries[0][0]
            action = entries[0][1]
            scope = f"{pairs_seen}/{total_trains} trains, {len(entries)} agents"
            rules[(crit_name, attr_val)] = {
                "rule_sig": rule_sig,
                "action": action,
                "is_global": is_global,
                "scope": scope,
            }
            mark = "✅ GLOBAL   " if is_global else "⚠️ PARTIAL  "
            print(f"  {mark}| {crit_name}={attr_val} -> '{rule_sig}' ({scope})")

    # Backward-compatible fallback: a genome present in every training pair (even if some other agents
    # did something else) becomes a non-global Universal rule, used only if nothing more specific fits.
    if ("Universal (All Agents)", "ALL") not in rules:
        for rule_sig, data in genome_tracker.items():
            if total_trains and len(data['train_ids']) == total_trains:
                rules[("Universal (All Agents)", "ALL")] = {
                    "rule_sig": rule_sig,
                    "action": data['action'],
                    "is_global": False,
                    "scope": f"present in all {total_trains} trains, not unanimous",
                }
                print(f"  ⚠️ FALLBACK | Universal -> '{rule_sig}' (present in every train pair, not unanimous)")
                break

    return rules


def reconstruct_test_grid(
    test_input_grid: np.ndarray,
    test_agents: List[Entity],
    global_rules: Dict[Tuple[str, Any], Dict[str, Any]],
    criteria_extractors: Dict[str, Any],
    train_shapes: List[Tuple[Tuple[int, int], Tuple[int, int]]]
) -> np.ndarray:
    agent_plans = []
    for agent in test_agents:
        matched_by, rule_sig, action = select_best_rule_for_agent(
            agent, global_rules, criteria_extractors
        )
        agent_plans.append((agent, matched_by, rule_sig, action))

    target_rows, target_cols = infer_target_grid_shape(
        test_input_grid.shape,
        train_shapes,
        [plan[3] for plan in agent_plans]
    )

    same_shape = (target_rows, target_cols) == test_input_grid.shape
    predicted_grid = test_input_grid.copy() if same_shape else np.zeros((target_rows, target_cols), dtype=int)
    
    transformed_entities = []

    for agent, matched_by, rule_sig, action in agent_plans:
        print(f"  Selected Test Agent: {agent}")
        print(f"    Matched By : {matched_by}")
        print(f"    Applied    : {rule_sig}")

        if action == "DELETED":
            if same_shape:
                for r, c in agent.coords:
                    if 0 <= r < target_rows and 0 <= c < target_cols:
                        predicted_grid[r, c] = 0
            continue

        sim_agent = copy.deepcopy(agent)
        if isinstance(action, list) and len(action) > 0:
            if same_shape:
                for r, c in agent.coords:
                    if 0 <= r < target_rows and 0 <= c < target_cols:
                        predicted_grid[r, c] = 0

            for prop in action:
                sim_agent = copy.deepcopy(prop).apply(sim_agent, grid=test_input_grid)
            transformed_entities.append(sim_agent)
        elif not same_shape:
            transformed_entities.append(sim_agent)

    for ent in transformed_entities:
        for r, c in ent.coords:
            if 0 <= r < target_rows and 0 <= c < target_cols:
                if ent.pixel_colors and (r, c) in ent.pixel_colors and ent.pixel_colors[(r, c)] >= 0:
                    predicted_grid[r, c] = ent.pixel_colors[(r, c)]
                elif ent.color == -1 and r < test_input_grid.shape[0] and c < test_input_grid.shape[1]:
                    predicted_grid[r, c] = test_input_grid[r, c]
                elif ent.color != -1:
                    predicted_grid[r, c] = ent.color

    return predicted_grid


# ==========================================
# 3b. WHOLE-GRID PROPAGATORS
# ==========================================
# These act on one 'whole_grid' entity holding every non-zero pixel of the input, and may change the
# canvas size (crop, tile, scale, split, count ...). They use the same EA_Propagator interface; each
# also lists its parameter grid in PARAMS so the solver can enumerate them exhaustively.
GRID_MAX = 30  # ARC grids are at most 30x30


def make_grid_entity(grid: np.ndarray, category: str = "Agent") -> Entity:
    colors = {(int(r), int(c)): int(grid[r, c]) for r, c in np.argwhere(grid != 0)}
    ent = Entity("grid", "whole_grid", -1, list(colors), category=category, pixel_colors=colors)
    set_entity_colors(ent, colors)
    ent.canvas_shape = tuple(grid.shape)
    return ent


def grid_entity_to_array(entity: Entity, grid: Optional[np.ndarray] = None) -> np.ndarray:
    shape = getattr(entity, "canvas_shape", None)
    if shape is None:
        shape = grid.shape if grid is not None else (
            (max(r for r, _ in entity.coords) + 1, max(c for _, c in entity.coords) + 1) if entity.coords else (1, 1))
    arr = np.zeros(shape, dtype=int)
    for pt, col in entity_colors(entity).items():
        if col >= 0 and _in_bounds(pt, shape):
            arr[pt] = col
    return arr


def load_array_into_entity(entity: Entity, arr: np.ndarray) -> Entity:
    colors = {(int(r), int(c)): int(arr[r, c]) for r, c in np.argwhere(arr != 0)}
    set_entity_colors(entity, colors)
    entity.canvas_shape = tuple(arr.shape)
    return entity


def _main_color(arr: np.ndarray) -> int:
    vals = arr[arr != 0]
    return int(Counter(vals.tolist()).most_common(1)[0][0]) if vals.size else 0


def _separator_indices(arr: np.ndarray, axis: int) -> Dict[int, List[int]]:
    """{colour: indices} of rows (axis=0) or columns (axis=1) made of a single non-zero colour.
    Grouped by colour because a solid row of content can look like a separator too."""
    lines = arr if axis == 0 else arr.T
    found: Dict[int, List[int]] = {}
    if lines.shape[1] < 2:
        return found
    # Any non-zero colour can form separator lines. Colour 0 only when it is not used as background,
    # i.e. every 0 in the grid lies on a full row or column of 0s (e.g. black lines on a grid of 1s).
    zero_rows = np.all(arr == 0, axis=1)
    zero_cols = np.all(arr == 0, axis=0)
    zeros_only_on_lines = bool(np.all((arr != 0) | zero_rows[:, None] | zero_cols[None, :]))
    for i, line in enumerate(lines):
        if np.all(line == line[0]) and (line[0] != 0 or zeros_only_on_lines):
            found.setdefault(int(line[0]), []).append(i)
    return found


def _segments(n: int, seps: List[int]) -> List[Tuple[int, int]]:
    out, start = [], 0
    for s in seps + [n]:
        if s > start:
            out.append((start, s))
        start = s + 1
    return out


def split_parts(arr: np.ndarray, layout: str) -> Optional[List[np.ndarray]]:
    """'side_by_side' splits columns, 'stacked' splits rows. Uses separator lines if there are any,
    else two equal halves. Returns None unless all parts have the same shape."""
    axis = 1 if layout == "side_by_side" else 0
    n = arr.shape[axis]
    cut = lambda segs: [arr[:, a:b] if axis == 1 else arr[a:b, :] for a, b in segs]
    # separator lines of one colour that cut the grid into equal parts (most separators first)
    for _, seps in sorted(_separator_indices(arr, axis).items(), key=lambda kv: -len(kv[1])):
        parts = cut(_segments(n, seps))
        if len(parts) >= 2 and len({p.shape for p in parts}) == 1:
            return parts
    if n % 2 == 0:
        return cut([(0, n // 2), (n // 2, n)])
    return None


def cell_layout(arr: np.ndarray, equal: bool = True) -> Optional[Tuple[int, List[Tuple[int, int]], List[Tuple[int, int]]]]:
    """(separator colour, row segments, column segments) of a grid divided into cells by separator
    lines of one colour; None if there is no such division. equal=True also requires all cells to
    have the same size (equal=False allows e.g. 2-, 8- and 1-wide columns, ARC task 1190e5a7)."""
    rows_by_col, cols_by_col = _separator_indices(arr, 0), _separator_indices(arr, 1)
    best = None
    for col in set(rows_by_col) | set(cols_by_col):
        rsegs = _segments(arr.shape[0], rows_by_col.get(col, []))
        csegs = _segments(arr.shape[1], cols_by_col.get(col, []))
        if len(rsegs) * len(csegs) < 2:
            continue
        shapes = {(b - a, d - c) for a, b in rsegs for c, d in csegs}
        if (len(shapes) == 1 or not equal) and (best is None or len(rsegs) * len(csegs) > len(best[1]) * len(best[2])):
            best = (col, rsegs, csegs)
    return best


def split_cells(arr: np.ndarray) -> Optional[List[List[np.ndarray]]]:
    """Cells of a grid divided by separator lines (one colour) in both directions (rows of cells)."""
    layout = cell_layout(arr)
    if layout is None:
        return None
    _, rsegs, csegs = layout
    return [[arr[a:b, c:d] for c, d in csegs] for a, b in rsegs]


class GridPropagator(EA_Propagator):
    """Base class: subclasses set PARAMS = {name: [options]} and implement transform(arr) -> arr or None."""
    PARAMS: Dict[str, List[Any]] = {}

    def __init__(self, **kwargs):
        for name, options in self.PARAMS.items():
            setattr(self, name, kwargs.get(name, options[0]))

    @classmethod
    def random_init(cls):
        return cls(**{name: random.choice(opts) for name, opts in cls.PARAMS.items()})

    def mutate_params(self):
        if self.PARAMS:
            name = random.choice(list(self.PARAMS))
            opts = [o for o in self.PARAMS[name] if o != getattr(self, name)]
            if opts:
                setattr(self, name, random.choice(opts))
        return self

    @classmethod
    def all_params(cls) -> List["GridPropagator"]:
        names = list(cls.PARAMS)
        return [cls(**dict(zip(names, combo))) for combo in itertools.product(*(cls.PARAMS[n] for n in names))]

    def transform(self, arr: np.ndarray) -> Optional[np.ndarray]:
        raise NotImplementedError

    def apply(self, entity: Entity, grid: Optional[np.ndarray] = None) -> Entity:
        arr = grid_entity_to_array(entity, grid)
        try:
            out = self.transform(arr)
        except (ValueError, IndexError):
            out = None
        if out is None:
            entity.not_applicable = True
            return entity  # not applicable: leave unchanged
        out = np.asarray(out, dtype=int)
        if out.ndim != 2 or min(out.shape) == 0 or max(out.shape) > GRID_MAX:
            entity.not_applicable = True
            return entity
        return load_array_into_entity(entity, out)

    def __repr__(self):
        args = ", ".join(f"{n}={getattr(self, n)!r}" for n in self.PARAMS)
        return f"{type(self).__name__.replace('Propagator', '')}({args})"


_COLORS = list(range(1, 10))

# --- whole-grid geometry -------------------------------------------------
class GridRotatePropagator(GridPropagator):
    """Rotates the whole grid clockwise."""
    PARAMS = {"angle": [90, 180, 270]}

    def transform(self, arr):
        return np.rot90(arr, -(self.angle // 90))


class GridFlipPropagator(GridPropagator):
    """'horizontal' = upside down, 'vertical' = left-right (same naming as ReflectionPropagator)."""
    PARAMS = {"axis": ["horizontal", "vertical", "transpose", "anti_transpose"]}

    def transform(self, arr):
        return {"horizontal": np.flipud, "vertical": np.fliplr,
                "transpose": lambda a: a.T, "anti_transpose": lambda a: np.rot90(a, 2).T}[self.axis](arr)


class GridTilePropagator(GridPropagator):
    """Repeats the grid nr x nc times. mode='mirror' flips every other copy (kaleidoscope tiling)."""
    PARAMS = {"nr": [1, 2, 3, 4], "nc": [1, 2, 3, 4], "mode": ["plain", "mirror"]}

    def transform(self, arr):
        if self.nr == 1 and self.nc == 1:
            return None
        if self.mode == "plain":
            return np.tile(arr, (self.nr, self.nc))
        rows = []
        for i in range(self.nr):
            row = []
            for j in range(self.nc):
                block = np.flipud(arr) if i % 2 else arr
                row.append(np.fliplr(block) if j % 2 else block)
            rows.append(np.hstack(row))
        return np.vstack(rows)


class GridExtendPeriodicPropagator(GridPropagator):
    """
    Finds the smallest period of the grid along rows (or columns) and continues the pattern to
    `factor` times the size, e.g. 6 rows repeating every 4 -> 9 rows (ARC task 017c7c7b).
    Not applicable if the grid does not repeat along that axis.
    """
    PARAMS = {"axis": ["rows", "cols"], "factor": [1.5, 2, 2.5, 3]}

    @staticmethod
    def period(lines: np.ndarray) -> Optional[int]:
        n = lines.shape[0]
        for p in range(1, n):
            if np.array_equal(lines[p:], lines[:n - p]):
                return p
        return None

    def transform(self, arr):
        lines = arr if self.axis == "rows" else arr.T
        n = lines.shape[0]
        new_n = n * self.factor
        if new_n != int(new_n):
            return None
        p = self.period(lines)
        if p is None:
            return None
        out = lines[[i % p for i in range(int(new_n))]]
        return out if self.axis == "rows" else out.T


def periodic_class_maps(shape: Tuple[int, int]):
    """Candidate repeat structures, fewest distinct cells first. Each is (name, n_classes, class map):
      rect(pr, pc)  -> rectangular tile: class of (r, c) is (r % pr, c % pc)
      anti(p)       -> colour depends on (r + c) % p   (stripes along anti-diagonals)
      diag(p)       -> colour depends on (r - c) % p   (stripes along diagonals)
    The pattern must actually repeat (period at most half the size along the axis it repeats on)."""
    h, w = shape
    ii, jj = np.indices((h, w))
    cands = []
    for pr in range(1, h + 1):
        for pc in range(1, w + 1):
            if (pr <= h // 2 or pr == h) and (pc <= w // 2 or pc == w) and (pr, pc) != (h, w):
                cands.append((pr * pc, f"rect({pr},{pc})", lambda pr=pr, pc=pc: (ii % pr) * pc + (jj % pc)))
    for p in range(2, (h + w - 1) // 2 + 1):
        cands.append((p, f"anti({p})", lambda p=p: (ii + jj) % p))
        cands.append((p, f"diag({p})", lambda p=p: (ii - jj) % p))
    for n, name, make in sorted(cands, key=lambda x: (x[0], x[1])):
        yield name, n, make()


def consistent_class_maps(arr: np.ndarray, valid: np.ndarray):
    """Repeat structures (fewest cells first) that every `valid` cell agrees with exactly."""
    vals = arr[valid]
    for name, n, cls_map in periodic_class_maps(arr.shape):
        cls = cls_map[valid]
        lo = np.full(n, 10)
        hi = np.full(n, -1)
        np.minimum.at(lo, cls, vals)
        np.maximum.at(hi, cls, vals)
        seen = hi >= 0
        if np.all(lo[seen] == hi[seen]):
            yield name, n, cls_map


def find_period_ignoring(arr: np.ndarray, valid: np.ndarray) -> Optional[str]:
    """Name of the simplest repeat structure the valid cells agree with (for inspection), or None."""
    return next((name for name, _, _ in consistent_class_maps(arr, valid)), None)


class GridPeriodicRepairPropagator(GridPropagator):
    """
    The grid is a repeating 2-D pattern with holes painted hole_color: finds the simplest repeat
    structure that every non-hole cell agrees with exactly, and fills each hole from its repeats.
    Repeats can be rectangular tiles (ARC task 0dfd9992) or diagonal stripes (ARC task 05269061).
      output='grid'       -> the repaired grid
      output='holes_only' -> just what belongs inside the holes, cropped to their bounding box
    The simplest structure that leaves no hole unfilled is used; not applicable if there is none.
    """
    PARAMS = {"hole_color": list(range(0, 10)), "output": ["grid", "holes_only"]}

    def transform(self, arr):
        holes = arr == self.hole_color
        if not holes.any() or holes.all():
            return None
        for _, n, cls in consistent_class_maps(arr, ~holes):
            tile = np.full(n, -1)
            tile[cls[~holes]] = arr[~holes]
            filled = tile[cls]
            if np.any(filled[holes] < 0):
                continue  # some hole has no repeat outside the holes: try the next structure
            out = np.where(holes, filled, arr)
            if self.output == "grid":
                return out
            rs, cs = np.where(holes)
            return out[rs.min():rs.max() + 1, cs.min():cs.max() + 1]
        return None


SYMMETRY_MIN_OVERLAP = 0.5  # a mirror must map at least this share of known cells onto known cells


def consistent_symmetries(arr: np.ndarray, valid: np.ndarray) -> List[Tuple[str, int]]:
    """Mirrors the known (`valid`) cells agree with exactly. The axis can be anywhere, not only the centre:
      ('cols', a)  -> (r, c) mirrors to (r, a - c)          left-right
      ('rows', a)  -> (r, c) mirrors to (a - r, c)          up-down
      ('diag', t)  -> (r, c) mirrors to (c + t, r - t)      across a diagonal
      ('anti', s)  -> (r, c) mirrors to (s - c, s - r)      across an anti-diagonal
    A mirror counts only if at least SYMMETRY_MIN_OVERLAP of the known cells land on known cells."""
    h, w = arr.shape
    rr, cc = np.nonzero(valid)
    vals = arr[rr, cc]
    found = []
    cands = ([("cols", a) for a in range(1, 2 * w - 2)] + [("rows", a) for a in range(1, 2 * h - 2)] +
             [("diag", t) for t in range(-(h - 1), w)] + [("anti", s) for s in range(1, h + w - 2)])
    for kind, k in cands:
        r2, c2 = _mirror(kind, k, rr, cc)
        inside = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        idx = np.nonzero(inside)[0]
        both = idx[valid[r2[idx], c2[idx]]]
        if len(both) < SYMMETRY_MIN_OVERLAP * len(vals):
            continue
        if np.all(arr[r2[both], c2[both]] == vals[both]):
            found.append((kind, k))
    return found


def _mirror(kind: str, k: int, r, c):
    if kind == "cols":
        return r, k - c
    if kind == "rows":
        return k - r, c
    if kind == "diag":
        return c + k, r - k
    return k - c, k - r


class GridSymmetryRepairPropagator(GridPropagator):
    """
    The grid is mirror-symmetric (left-right, up-down and/or diagonal, with the axis anywhere) and
    holes are painted hole_color: every hole is filled from its mirror images, repeating until no
    hole is left (so combinations of mirrors, e.g. a 180-degree turn, are used too).
      output='grid'       -> the repaired grid
      output='holes_only' -> just what belongs inside the holes, cropped to their bounding box
    Not applicable if no mirror fits or some hole can't be filled.
    """
    PARAMS = {"hole_color": list(range(0, 10)) + [-1], "output": ["grid", "holes_only"]}

    @staticmethod
    def _occluder_color(arr):
        """hole_color=-1: the one colour whose cells form a single solid rectangle (area >= 4)
        while other content exists, i.e. a patch laid over the picture."""
        found = []
        for col in np.unique(arr):
            col = int(col)
            if col == 0:
                continue
            pts = np.argwhere(arr == col)
            (r0, c0), (r1, c1) = pts.min(axis=0), pts.max(axis=0)
            area = (r1 - r0 + 1) * (c1 - c0 + 1)
            if area >= 4 and len(pts) == area and min(r1 - r0, c1 - c0) >= 1:
                found.append(col)
        if len(found) != 1 or len(np.unique(arr[arr != 0])) < 2:
            return None
        return found[0]

    def transform(self, arr):
        hole_color = self.hole_color
        if hole_color == -1:
            hole_color = self._occluder_color(arr)
            if hole_color is None:
                return None
        holes = arr == hole_color
        if not holes.any() or holes.all():
            return None
        syms = consistent_symmetries(arr, ~holes)
        if not syms:
            return None
        h, w = arr.shape
        out = arr.copy()
        known = ~holes
        while True:
            todo_r, todo_c = np.nonzero(~known)
            if len(todo_r) == 0:
                break
            progress = False
            for kind, k in syms:
                r2, c2 = _mirror(kind, k, todo_r, todo_c)
                ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
                ok[ok] = known[r2[ok], c2[ok]]
                if ok.any():
                    out[todo_r[ok], todo_c[ok]] = out[r2[ok], c2[ok]]
                    known[todo_r[ok], todo_c[ok]] = True
                    progress = True
                    todo_r, todo_c = np.nonzero(~known)
                    if len(todo_r) == 0:
                        break
            if not progress:
                return None  # some holes have no known mirror image
        if self.output == "grid":
            return out
        rs, cs = np.where(holes)
        return out[rs.min():rs.max() + 1, cs.min():cs.max() + 1]


class GridObjectShearPropagator(GridPropagator):
    """
    For every object: all its lines except one anchor line move one cell sideways; a pixel already
    at the object's edge on that side stays put (so a slanted side becomes straight).
      direction='right'/'left' -> rows move; anchor='last' is the bottom row, 'first' the top row
      direction='down'/'up'    -> columns move; anchor='last' is the right column, 'first' the left one
    E.g. ARC task 025d127b: every row of each parallelogram except the bottom one shifts right by 1,
    stopping at the shape's rightmost column.
    """
    PARAMS = {"direction": ["right", "left", "down", "up"], "anchor": ["last", "first"]}

    def transform(self, arr):
        vertical = self.direction in ("down", "up")
        work = arr.T if vertical else arr
        step = 1 if self.direction in ("right", "down") else -1
        objs = find_objects(work, 8, by_color=True)
        if not objs:
            return None
        out = np.zeros_like(work)
        moved = False
        for obj in objs:
            rows = [r for r, _ in obj]
            anchor_row = max(rows) if self.anchor == "last" else min(rows)
            edge = max(c for _, c in obj) if step == 1 else min(c for _, c in obj)
            for r, c in obj:
                nc = c if (r == anchor_row or c == edge) else c + step
                moved |= nc != c
                out[r, nc] = work[r, c]
        if not moved:
            return None
        return out.T if vertical else out


class GridRepeatTemplatePropagator(GridPropagator):
    """
    The largest object is a template; every other object is an 'indicator' lying beside it in some
    direction (8 directions). The template is copied again and again in that direction, `gap` cells
    apart, until it leaves the grid. The indicator itself is replaced by the copies.
      paint='indicator' -> copies take the indicator's colour; 'template' keeps the template's colours
    E.g. ARC task 045e512c.
    """
    PARAMS = {"paint": ["indicator", "template"], "gap": [1, 0, 2]}

    def transform(self, arr):
        objs = find_objects(arr, 8, by_color=True)
        if len(objs) < 2:
            return None
        sizes = [len(o) for o in objs]
        if sizes.count(max(sizes)) != 1:
            return None
        tpl = objs[sizes.index(max(sizes))]
        t0, t1, l0, l1 = _bbox(tpl)
        th, tw = t1 - t0 + 1, l1 - l0 + 1
        shape = [(r - t0, c - l0, int(arr[r, c])) for r, c in tpl]
        h, w = arr.shape
        out = arr.copy()
        jobs = []
        for obj in objs:
            if obj is tpl:
                continue
            r0, r1, c0, c1 = _bbox(obj)
            dr = -1 if r1 < t0 else (1 if r0 > t1 else 0)
            dc = -1 if c1 < l0 else (1 if c0 > l1 else 0)
            if (dr, dc) == (0, 0):
                return None  # overlaps the template: not this kind of task
            jobs.append((dr, dc, int(arr[obj[0]])))
            for p in obj:
                out[p] = 0
        for dr, dc, col in jobs:
            k = 1
            while True:
                br, bc = t0 + dr * k * (th + self.gap), l0 + dc * k * (tw + self.gap)
                if br >= h or bc >= w or br + th <= 0 or bc + tw <= 0:
                    break  # copy is completely off the grid
                for r, c, v in shape:
                    p = (br + r, bc + c)
                    if _in_bounds(p, arr.shape):
                        out[p] = col if self.paint == "indicator" else v
                k += 1
        return out


def _components(arr: np.ndarray, background: int, connectivity: int = 8) -> List[List[Tuple[int, int]]]:
    """Multicolour 8-connected components of all cells that are not the background colour."""
    return find_objects(np.where(arr == background, 0, 1), connectivity, by_color=False)


class GridLegendStampPropagator(GridPropagator):
    """
    A small 'legend' shape (the smallest multicolour object, with odd height/width) shows what to draw
    around its centre pixel. Every other pixel of the centre's colour is a marker: the legend is
    stamped onto it, and with extend=True each legend arm that sticks out 2+ cells from the centre is
    continued as a full line across the region (connected non-background area) holding the marker.
    The legend itself is erased. Background = the most common colour (not necessarily 0).
    """
    PARAMS = {"extend": [True, False]}

    def transform(self, arr):
        bg = int(Counter(arr.ravel().tolist()).most_common(1)[0][0])
        comps = _components(arr, bg)
        multi = [c for c in comps if len({int(arr[p]) for p in c}) >= 2]
        if len(multi) < 2:
            return None
        legend = min(multi, key=len)
        r0, r1, c0, c1 = _bbox(legend)
        if (r1 - r0) % 2 or (c1 - c0) % 2:
            return None  # needs a centre pixel
        cr, cc = (r0 + r1) // 2, (c0 + c1) // 2
        center_color = int(arr[cr, cc])
        legend_set = set(legend)
        stamp = [(r - cr, c - cc, int(arr[r, c])) for r, c in legend]
        markers = [(int(r), int(c)) for r, c in np.argwhere(arr == center_color) if (r, c) not in legend_set]
        if not markers:
            return None
        # arms that stick out at least 2 cells from the centre: (axis, colour at the tip)
        offsets = {(dr, dc): v for dr, dc, v in stamp}
        arms = []
        if self.extend:
            for axis, d in (("v", (1, 0)), ("v", (-1, 0)), ("h", (0, 1)), ("h", (0, -1))):
                if (2 * d[0], 2 * d[1]) in offsets:
                    arms.append((axis, offsets[(2 * d[0], 2 * d[1])]))
        region_of = {}
        for comp in comps:
            if comp is not legend:
                box = _bbox(comp)
                for p in comp:
                    region_of[p] = box
        out = arr.copy()
        for p in legend:
            out[p] = bg
        for mr, mc in markers:
            rr0, rr1, rc0, rc1 = region_of.get((mr, mc), (0, arr.shape[0] - 1, 0, arr.shape[1] - 1))
            for axis, col in arms:
                if axis == "v":
                    out[rr0:rr1 + 1, mc] = col
                else:
                    out[mr, rc0:rc1 + 1] = col
            for dr, dc, v in stamp:
                p = (mr + dr, mc + dc)
                if rr0 <= p[0] <= rr1 and rc0 <= p[1] <= rc1:  # stays inside the marker's region
                    out[p] = v
        return out


class GridChainPiecesPropagator(GridPropagator):
    """
    Pieces (8-connected non-background objects, ordered left to right) carry link cells of
    link_color: the first piece has one link (its exit), middle pieces two (the leftmost is the
    entry, the other the exit), the last piece one (its entry). The first piece stays put; each
    next piece moves so its entry sits right next to the previous exit. Link cells take their
    piece's colour and the output is cropped to the chain's width.
    direction='down' does the same top to bottom (on the transposed grid).
    """
    PARAMS = {"link_color": _COLORS, "direction": ["right", "down"]}

    def transform(self, arr):
        work = arr if self.direction == "right" else arr.T
        pieces = sorted(find_objects(work, 8, by_color=False), key=lambda o: (min(c for _, c in o), min(r for r, _ in o)))
        if len(pieces) < 2:
            return None
        h = work.shape[0]
        placed: Dict[Tuple[int, int], int] = {}
        prev_exit = None
        for k, piece in enumerate(pieces):
            links = sorted((p for p in piece if work[p] == self.link_color), key=lambda p: (p[1], p[0]))
            body = [int(work[p]) for p in piece if work[p] != self.link_color]
            if not body:
                return None
            color = Counter(body).most_common(1)[0][0]
            first, last = k == 0, k == len(pieces) - 1
            if len(links) != (1 if first or last else 2):
                return None
            if first:
                dr = dc = 0
                exit_cell = links[0]
            else:
                entry = links[0]
                dr, dc = prev_exit[0] - entry[0], prev_exit[1] + 1 - entry[1]
                exit_cell = links[1] if not last else None
            for r, c in piece:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h) or nc < 0:
                    return None
                placed[(nr, nc)] = color
            if exit_cell is not None:
                prev_exit = (exit_cell[0] + dr, exit_cell[1] + dc)
        width = max(c for _, c in placed) + 1
        out = np.zeros((h, width), dtype=int)
        for (r, c), v in placed.items():
            out[r, c] = v
        return out if self.direction == "right" else out.T


class GridAssembleAtAnchorPropagator(GridPropagator):
    """
    Every piece (8-connected non-background object) holds exactly one pixel of anchor_color. All
    pieces are moved so their anchors coincide, and the overlay of all of them, cropped to its
    bounding box, is the output (the pieces fit together like a jigsaw around one shared centre).
    Overlapping pixels of different colours: not applicable.
    """
    PARAMS = {"anchor_color": _COLORS}

    def transform(self, arr):
        pieces = find_objects(arr, 8, by_color=False)
        if len(pieces) < 2:
            return None
        cells: Dict[Tuple[int, int], int] = {(0, 0): self.anchor_color}
        for piece in pieces:
            anchors = [p for p in piece if arr[p] == self.anchor_color]
            if len(anchors) != 1:
                return None
            ar, ac = anchors[0]
            for r, c in piece:
                off, v = (r - ar, c - ac), int(arr[r, c])
                if cells.setdefault(off, v) != v:
                    return None
        r0 = min(r for r, _ in cells); c0 = min(c for _, c in cells)
        h = max(r for r, _ in cells) - r0 + 1; w = max(c for _, c in cells) - c0 + 1
        out = np.zeros((h, w), dtype=int)
        for (r, c), v in cells.items():
            out[r - r0, c - c0] = v
        return out


class GridRepeatLinesPropagator(GridPropagator):
    """
    Exactly two pixels: each becomes a full line across the grid, and the pair repeats with the same
    spacing (alternating colours) until the far edge (ARC task 0a938d79).
      axis='auto' -> lines repeat along the longer side of the grid
      axis='cols' -> vertical lines repeating left to right; 'rows' -> horizontal lines top to bottom
    """
    PARAMS = {"axis": ["auto", "cols", "rows"]}

    def transform(self, arr):
        pts = [(int(r), int(c)) for r, c in np.argwhere(arr != 0)]
        if len(pts) != 2:
            return None
        h, w = arr.shape
        axis = self.axis if self.axis != "auto" else ("cols" if w > h else "rows" if h > w else None)
        if axis is None:
            return None
        k = 1 if axis == "cols" else 0
        (p1, p2) = sorted(pts, key=lambda p: p[k])
        d = p2[k] - p1[k]
        if d <= 0:
            return None
        colors = [int(arr[p1]), int(arr[p2])]
        out = np.zeros_like(arr)
        size = w if axis == "cols" else h
        pos, i = p1[k], 0
        while pos < size:
            if axis == "cols":
                out[:, pos] = colors[i % 2]
            else:
                out[pos, :] = colors[i % 2]
            pos += d
            i += 1
        return out


class GridCropInsideFramePropagator(GridPropagator):
    """
    Finds the largest rectangle whose whole border is one colour (a frame, at least 3x3) and returns
    what is inside it (content='inside') or the frame with its contents ('with_frame').
    Works on noisy backgrounds too (ARC task 1c786137). Ties between frames: not applicable.
    """
    PARAMS = {"content": ["inside", "with_frame"]}

    def transform(self, arr):
        best, tie = None, False
        for col in set(arr.ravel().tolist()):
            objs = find_objects(np.where(arr == col, 1, 0), 4, by_color=True)
            for obj in objs:
                if len(obj) < 8:
                    continue
                r0, r1, c0, c1 = _bbox(obj)
                if r1 - r0 < 2 or c1 - c0 < 2:
                    continue
                border_ok = (np.all(arr[r0, c0:c1 + 1] == col) and np.all(arr[r1, c0:c1 + 1] == col)
                             and np.all(arr[r0:r1 + 1, c0] == col) and np.all(arr[r0:r1 + 1, c1] == col))
                if not border_ok:
                    continue
                area = (r1 - r0 + 1) * (c1 - c0 + 1)
                if best is None or area > best[0]:
                    best, tie = (area, r0, r1, c0, c1), False
                elif area == best[0]:
                    tie = True
        if best is None or tie:
            return None
        _, r0, r1, c0, c1 = best
        if self.content == "inside":
            return arr[r0 + 1:r1, c0 + 1:c1].copy()
        return arr[r0:r1 + 1, c0:c1 + 1].copy()


_DIHEDRAL = [lambda r, c: (r, c), lambda r, c: (r, -c), lambda r, c: (-r, c), lambda r, c: (-r, -c),
             lambda r, c: (c, r), lambda r, c: (c, -r), lambda r, c: (-c, r), lambda r, c: (-c, -r)]


class GridFitShapeToMarkersPropagator(GridPropagator):
    """
    Shapes carry marker pixels (colours that appear exactly once in the shape); elsewhere lie loose
    single pixels. Each shape is moved by a rotation/mirror + shift so that all its markers land on
    loose pixels of the same colours; the original shape is erased.
    Not applicable if a shape fits nowhere, or fits several places that would look different.
    """
    PARAMS = {}

    def transform(self, arr):
        comps = find_objects(arr, 8, by_color=False)
        # a shape has a body colour (one that repeats); groups of all-different pixels are loose targets
        is_shape = lambda comp: max(Counter(int(arr[p]) for p in comp).values()) > 1
        loose = {p: int(arr[p]) for comp in comps if not is_shape(comp) for p in comp}
        shapes = [c for c in comps if is_shape(c)]
        if not shapes or not loose:
            return None
        out = arr.copy()
        used = set()
        paints = []
        for shape in shapes:
            counts = Counter(int(arr[p]) for p in shape)
            markers = [(p, int(arr[p])) for p in shape if counts[int(arr[p])] == 1]
            if len(markers) < 2:
                return None
            (m0, col0) = markers[0]
            placements = set()
            for f in _DIHEDRAL:
                rel = [(f(p[0] - m0[0], p[1] - m0[1]), col) for p, col in markers]
                for t, tcol in loose.items():
                    if tcol != col0 or t in used:
                        continue
                    hits = [(t[0] + dr, t[1] + dc) for (dr, dc), _ in rel]
                    if all(loose.get(h) == col and h not in used for h, (_, col) in zip(hits, rel)):
                        cells = frozenset(((t[0] + f(p[0] - m0[0], p[1] - m0[1])[0],
                                            t[1] + f(p[0] - m0[0], p[1] - m0[1])[1]), int(arr[p])) for p in shape)
                        placements.add((cells, frozenset(hits)))
            if len({cells for cells, _ in placements}) != 1:
                return None  # fits nowhere, or in several different ways
            cells, hits = next(iter(placements))
            used |= hits
            paints.append(cells)
            for p in shape:
                out[p] = 0
        for cells in paints:
            for (r, c), v in cells:
                if not _in_bounds((r, c), arr.shape):
                    return None
                out[r, c] = v
        return out


class GridRayToBlockPropagator(GridPropagator):
    """
    The biggest object is a block; every other pixel that lies in the block's row range (or column
    range) draws a straight line of its own colour toward the block until it touches it. Pixels not
    lined up with the block stay as they are. Background = most common colour (not necessarily 0).
    E.g. ARC task 2c608aff.
    mode='line'    -> draw the whole line up to the block
    mode='project' -> only paint the block's own cell facing the pixel (the pixel's colour is
                      projected onto the block's edge); the pixel stays where it is
    """
    PARAMS = {"mode": ["line", "project"]}

    def transform(self, arr):
        bg = int(Counter(arr.ravel().tolist()).most_common(1)[0][0])
        labels = np.where(arr == bg, 0, arr.astype(int) + 1)  # non-background colours, 0 = background
        objs = find_objects(labels, 8, by_color=True)
        if len(objs) < 2:
            return None
        sizes = [len(o) for o in objs]
        if sizes.count(max(sizes)) != 1:
            return None
        block = objs[sizes.index(max(sizes))]
        r0, r1, c0, c1 = _bbox(block)
        out = arr.copy()
        drew = False
        for obj in objs:
            if obj is block:
                continue
            for r, c in obj:
                col = int(arr[r, c])
                if r0 <= r <= r1 and not (c0 <= c <= c1):
                    if self.mode == "project":
                        out[r, c0 if c < c0 else c1] = col
                    else:
                        for cc in (range(c + 1, c0) if c < c0 else range(c1 + 1, c)):
                            out[r, cc] = col
                    drew = True
                elif c0 <= c <= c1 and not (r0 <= r <= r1):
                    if self.mode == "project":
                        out[r0 if r < r0 else r1, c] = col
                    else:
                        for rr in (range(r + 1, r0) if r < r0 else range(r1 + 1, r)):
                            out[rr, c] = col
                    drew = True
        return out if drew else None


def gap_regions(arr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Rectangles (r0, r1, c0, c1, inclusive) between empty gaps: rows and columns that are all background.
    Gaps can be any width; empty rectangles are left out."""
    def runs(full):
        segs, start = [], None
        for i, empty in enumerate(list(full) + [True]):
            if not empty and start is None:
                start = i
            elif empty and start is not None:
                segs.append((start, i - 1))
                start = None
        return segs
    rsegs = runs(np.all(arr == 0, axis=1))
    csegs = runs(np.all(arr == 0, axis=0))
    return [(a, b, c, d) for a, b in rsegs for c, d in csegs if arr[a:b + 1, c:d + 1].any()]


class GridSelectRegionPropagator(GridPropagator):
    """
    Grid split into blocks by empty gaps (all-background rows/columns of any width): output = the one
    block picked by the selector. 'unique_color' = the block whose colours no other block has.
    Ties: not applicable. Blocks may be sparse (full of holes), unlike SelectObject's objects.
    """
    PARAMS = {"selector": ["unique_color", "most_pixels", "fewest_pixels", "largest", "smallest"]}

    def transform(self, arr):
        regions = gap_regions(arr)
        if len(regions) < 2:
            return None
        crops = [arr[a:b + 1, c:d + 1] for a, b, c, d in regions]
        if self.selector == "unique_color":
            keys = [frozenset(x[x != 0].tolist()) for x in crops]
            counts = Counter(keys)
            hits = [x for x, k in zip(crops, keys) if counts[k] == 1]
            return hits[0].copy() if len(hits) == 1 and len(crops) > 2 else None
        score = {"most_pixels": lambda x: int((x != 0).sum()), "fewest_pixels": lambda x: -int((x != 0).sum()),
                 "largest": lambda x: x.size, "smallest": lambda x: -x.size}[self.selector]
        scores = [score(x) for x in crops]
        if scores.count(max(scores)) != 1:
            return None
        return crops[scores.index(max(scores))].copy()


class GridSymmetrizeContentPropagator(GridPropagator):
    """
    Completes the symmetry of a pattern: within the bounding box of all non-background content (or of
    each object, scope='objects'), every image of a coloured pixel under the chosen symmetry group is
    painted with its colour where it is still background.
      group='d4' -> all rotations and mirrors (square boxes only); 'mirrors' -> left-right + up-down;
      'lr' / 'ud' -> one mirror; 'rot180' -> half turn.
    Different colours landing on the same cell: not applicable. E.g. ARC task 11852cab.
    """
    PARAMS = {"group": ["d4", "mirrors", "lr", "ud", "rot180"], "scope": ["content", "objects"]}

    def _maps(self, h, w):
        lr = lambda r, c: (r, w - 1 - c)
        ud = lambda r, c: (h - 1 - r, c)
        rot = lambda r, c: (h - 1 - r, w - 1 - c)
        if self.group == "lr":
            return [lr]
        if self.group == "ud":
            return [ud]
        if self.group == "rot180":
            return [rot]
        if self.group == "mirrors":
            return [lr, ud, rot]
        if h != w:
            return None
        n = h - 1
        return [lr, ud, rot, lambda r, c: (c, r), lambda r, c: (n - c, n - r),
                lambda r, c: (c, n - r), lambda r, c: (n - c, r)]

    def transform(self, arr):
        if self.scope == "content":
            nz = np.argwhere(arr != 0)
            if not len(nz):
                return None
            boxes = [(int(nz[:, 0].min()), int(nz[:, 0].max()), int(nz[:, 1].min()), int(nz[:, 1].max()))]
        else:
            boxes = [_bbox(o) for o in find_objects(arr, 8, by_color=False)]
        out = arr.copy()
        changed = False
        for r0, r1, c0, c1 in boxes:
            h, w = r1 - r0 + 1, c1 - c0 + 1
            maps = self._maps(h, w)
            if maps is None or h < 2 or w < 2:
                return None
            box = arr[r0:r1 + 1, c0:c1 + 1]
            new = out[r0:r1 + 1, c0:c1 + 1]
            for r, c in np.argwhere(box != 0):
                v = int(box[r, c])
                for f in maps:
                    rr, cc = f(int(r), int(c))
                    if new[rr, cc] == 0:
                        new[rr, cc] = v
                        changed = True
                    elif new[rr, cc] != v:
                        return None
        return out if changed else None


class GridAttractToLinesPropagator(GridPropagator):
    """
    The grid has full lines (whole rows/columns of one colour). Every loose pixel moves straight toward
    the nearest line of its own colour and stops right next to it, on the side it came from (passing
    through other lines). Pixels with no line of their colour are deleted (unmatched='delete') or stay
    ('keep'). E.g. ARC task 1a07d186.
    """
    PARAMS = {"unmatched": ["delete", "keep"]}

    def transform(self, arr):
        h, w = arr.shape
        rows = {r: int(arr[r, 0]) for r in range(h) if arr[r, 0] != 0 and np.all(arr[r] == arr[r, 0])}
        cols = {c: int(arr[0, c]) for c in range(w) if arr[0, c] != 0 and np.all(arr[:, c] == arr[0, c])}
        if not rows and not cols:
            return None
        on_line = lambda r, c: r in rows or c in cols
        out = np.zeros_like(arr)
        for r in rows:
            out[r, :] = rows[r]
        for c in cols:
            out[:, c] = cols[c]
        moved = False
        for r, c in np.argwhere(arr != 0):
            r, c = int(r), int(c)
            if on_line(r, c):
                continue
            col = int(arr[r, c])
            options = [(abs(c - L), "col", L) for L, v in cols.items() if v == col]
            options += [(abs(r - L), "row", L) for L, v in rows.items() if v == col]
            if not options:
                if self.unmatched == "keep":
                    out[r, c] = col
                moved = True
                continue
            _, kind, L = min(options)
            if kind == "col":
                target = (r, L - 1 if c < L else L + 1)
            else:
                target = (L - 1 if r < L else L + 1, c)
            if _in_bounds(target, arr.shape):
                out[target] = col
            moved = True
        return out if moved else None


class GridCompleteSymmetryPropagator(GridPropagator):
    """
    The content is mostly symmetric (a half turn, a left-right or an up-down mirror) around a centre or
    axis found automatically: the one that maps the most cells onto cells. The images of the cells that
    break the symmetry are drawn in `color` (on background only). The symmetric part must be at least
    half the content; ties between centres: not applicable.
    E.g. a symmetric body with an extra branch: the branch's turned copy appears in a new colour.
    """
    PARAMS = {"group": ["rot180", "lr", "ud"], "color": _COLORS}

    def transform(self, arr):
        cells = [(int(r), int(c)) for r, c in np.argwhere(arr != 0)]
        if len(cells) < 3:
            return None
        cellset = set(cells)
        h, w = arr.shape
        best, tie = None, False
        r_sums = range(0, 2 * h - 1) if self.group in ("rot180", "ud") else [None]
        c_sums = range(0, 2 * w - 1) if self.group in ("rot180", "lr") else [None]
        for sr in r_sums:
            for sc in c_sums:
                img = lambda r, c: (sr - r if sr is not None else r, sc - c if sc is not None else c)
                matched = sum(1 for p in cells if img(*p) in cellset and img(*p) != p)
                if best is None or matched > best[0]:
                    best, tie = (matched, sr, sc), False
                elif matched == best[0]:
                    tie = True
        if best is None or tie or best[0] < len(cells) / 2 or best[0] == len(cells):
            return None
        _, sr, sc = best
        img = lambda r, c: (sr - r if sr is not None else r, sc - c if sc is not None else c)
        out = arr.copy()
        for p in cells:
            q = img(*p)
            if q not in cellset and _in_bounds(q, arr.shape) and out[q] == 0:
                out[q] = self.color
        return out


class GridAlignToAnchorPropagator(GridPropagator):
    """
    One object of anchor_color stays put; every other object slides straight along one axis until its
    bounding box lines up with the anchor's (axis='rows': up/down to the same top/centre/bottom row;
    axis='cols': left/right). Objects are 8-connected, one colour each. Overlaps: not applicable.
    """
    PARAMS = {"anchor_color": _COLORS, "axis": ["rows", "cols"], "align": ["start", "center", "end"]}

    def transform(self, arr):
        objs = find_objects(arr, 8, by_color=True)
        anchors = [o for o in objs if arr[o[0]] == self.anchor_color]
        if len(anchors) != 1 or len(objs) < 2:
            return None
        anchor = anchors[0]
        a = _bbox(anchor)
        k = 0 if self.axis == "rows" else 2  # index of the bbox start along the moving axis

        def ref(box):
            lo, hi = box[k], box[k + 1]
            return {"start": 2 * lo, "end": 2 * hi, "center": lo + hi}[self.align]

        out = np.zeros_like(arr)
        for p in anchor:
            out[p] = arr[p]
        moved = False
        for obj in objs:
            if obj is anchor:
                continue
            diff = ref(a) - ref(_bbox(obj))
            if diff % 2:
                return None  # centres can't line up on whole cells
            d = diff // 2
            moved |= d != 0
            for r, c in obj:
                q = (r + d, c) if self.axis == "rows" else (r, c + d)
                if not _in_bounds(q, arr.shape) or out[q] != 0:
                    return None
                out[q] = arr[r, c]
        return out if moved else None


class GridGravityPropagator(GridPropagator):
    """Every pixel falls on its own toward one side, keeping its order within its column (or row),
    so pixels stack up against the edge."""
    PARAMS = {"direction": ["down", "up", "left", "right"]}

    def transform(self, arr):
        work = arr if self.direction in ("down", "up") else arr.T
        out = np.zeros_like(work)
        n = work.shape[0]
        for c in range(work.shape[1]):
            vals = [int(v) for v in work[:, c] if v != 0]
            if self.direction in ("down", "right"):
                out[n - len(vals):, c] = vals
            else:
                out[:len(vals), c] = vals
        out = out if self.direction in ("down", "up") else out.T
        return out if not np.array_equal(out, arr) else None


class GridCornerRaysPropagator(GridPropagator):
    """
    Objects whose bounding-box corners may hold marker_color: every marked corner shoots a diagonal
    band in its direction, made of copies of the whole object shifted one step at a time to the grid
    edge. The object and its bands take the object's main (non-marker) colour.
    Markers not on a corner: not applicable.
    """
    PARAMS = {"marker_color": _COLORS}

    def transform(self, arr):
        out = arr.copy()
        drew = False
        for obj in find_objects(arr, 8, by_color=False):
            marks = [p for p in obj if arr[p] == self.marker_color]
            body = [int(arr[p]) for p in obj if arr[p] != self.marker_color]
            if not marks or not body:
                continue
            main = Counter(body).most_common(1)[0][0]
            r0, r1, c0, c1 = _bbox(obj)
            corners = {(r0, c0): (-1, -1), (r0, c1): (-1, 1), (r1, c0): (1, -1), (r1, c1): (1, 1)}
            if any(p not in corners for p in marks):
                return None
            for p in obj:
                out[p] = main
            h, w = arr.shape
            for p in marks:
                dr, dc = corners[p]
                k = 1
                while True:
                    cells = [(r + k * dr, c + k * dc) for r, c in obj]
                    inside = [q for q in cells if _in_bounds(q, arr.shape)]
                    if not inside:
                        break
                    for q in inside:
                        if out[q] == 0:
                            out[q] = main
                    k += 1
                drew = True
        return out if drew else None


class GridTakePartPropagator(GridPropagator):
    """
    Output = one half or quarter of the grid (scope='grid') or of the content's bounding box
    (scope='content', i.e. crop to content first). Odd sizes can't be halved: not applicable.
    """
    PARAMS = {"part": ["top_left", "top_right", "bottom_left", "bottom_right", "top", "bottom", "left", "right"],
              "scope": ["content", "grid"]}

    def transform(self, arr):
        a = arr
        if self.scope == "content":
            nz = np.argwhere(arr != 0)
            if not len(nz):
                return None
            (r0, c0), (r1, c1) = nz.min(axis=0), nz.max(axis=0)
            a = arr[r0:r1 + 1, c0:c1 + 1]
        h, w = a.shape
        need_h = self.part not in ("left", "right")
        need_w = self.part not in ("top", "bottom")
        if (need_h and h % 2) or (need_w and w % 2):
            return None
        hh, hw = h // 2, w // 2
        rows = slice(0, hh) if "top" in self.part else slice(hh, h) if "bottom" in self.part else slice(0, h)
        cols = slice(0, hw) if "left" in self.part else slice(hw, w) if "right" in self.part else slice(0, w)
        return a[rows, cols].copy()


_DIHEDRAL = [lambda r, c: (r, c), lambda r, c: (c, -r), lambda r, c: (-r, -c), lambda r, c: (-c, r),
             lambda r, c: (r, -c), lambda r, c: (-r, c), lambda r, c: (c, r), lambda r, c: (-c, -r)]


class GridGravityToBandPropagator(GridPropagator):
    """
    One band of full lines (consecutive whole rows, or whole columns, of one colour) crosses the grid.
    Every loose pixel slides straight toward the band and piles up against it, without overlapping
    others; with recolor=True it takes the band's colour.
    """
    PARAMS = {"recolor": [True, False]}

    def transform(self, arr):
        h, w = arr.shape
        full_rows = [r for r in range(h) if arr[r, 0] != 0 and np.all(arr[r] == arr[r, 0])]
        full_cols = [c for c in range(w) if arr[0, c] != 0 and np.all(arr[:, c] == arr[0, c])]
        if bool(full_rows) == bool(full_cols):
            return None
        a = arr if full_rows else arr.T
        lines = full_rows or full_cols
        band = int(a[lines[0], 0])
        if any(a[L, 0] != band for L in lines) or lines != list(range(lines[0], lines[-1] + 1)):
            return None
        top, bot = lines[0], lines[-1]
        out = np.zeros_like(a)
        out[top:bot + 1, :] = band
        moved = False
        for c in range(a.shape[1]):
            above = [int(a[r, c]) for r in range(top - 1, -1, -1) if a[r, c] != 0]   # nearest first
            below = [int(a[r, c]) for r in range(bot + 1, a.shape[0]) if a[r, c] != 0]
            for i, v in enumerate(above):
                out[top - 1 - i, c] = band if self.recolor else v
            for i, v in enumerate(below):
                out[bot + 1 + i, c] = band if self.recolor else v
            moved |= bool(above or below)
        if not moved:
            return None
        return out if full_rows else out.T


class GridCropBarsPropagator(GridPropagator):
    """
    Parallel bars of `bar` colour frame a region; their end caps are one cell beyond the bars.
    Output = the bounding box of all bar cells, extended by one cell at both ends along the bars
    (axis='rows': bars are vertical, so one row is added above and below; 'cols': horizontal bars).
    """
    PARAMS = {"bar": _COLORS, "axis": ["rows", "cols"]}

    def transform(self, arr):
        if self.bar == 0:
            return None
        pts = np.argwhere(arr == self.bar)
        if len(pts) < 2:
            return None
        (r0, c0), (r1, c1) = pts.min(axis=0), pts.max(axis=0)
        h, w = arr.shape
        if self.axis == "rows":
            if c1 - c0 < 1 or r0 == 0 or r1 == h - 1:
                return None
            r0, r1 = r0 - 1, r1 + 1
        else:
            if r1 - r0 < 1 or c0 == 0 or c1 == w - 1:
                return None
            c0, c1 = c0 - 1, c1 + 1
        return arr[r0:r1 + 1, c0:c1 + 1].copy()


class GridCropInsideCornersPropagator(GridPropagator):
    """
    Exactly one colour has four pixels sitting on the corners of a rectangle. Output = the area
    strictly inside those corners; with recolor=True the content takes the corner colour.
    """
    PARAMS = {"recolor": [True, False]}

    def transform(self, arr):
        found = []
        for col in np.unique(arr):
            col = int(col)
            if col == 0:
                continue
            pts = np.argwhere(arr == col)
            if len(pts) != 4:
                continue
            rs, cs = sorted({int(r) for r, _ in pts}), sorted({int(c) for _, c in pts})
            if len(rs) == 2 and len(cs) == 2 and rs[1] - rs[0] >= 2 and cs[1] - cs[0] >= 2:
                found.append((col, rs, cs))
        if len(found) != 1:
            return None
        col, (r0, r1), (c0, c1) = found[0]
        inner = arr[r0 + 1:r1, c0 + 1:c1].copy()
        if self.recolor:
            inner[inner != 0] = col
        return inner


class GridPunchBarsPropagator(GridPropagator):
    """
    Every solid single-colour rectangle with an odd thickness of at least 3 (rows for axis='rows',
    columns for 'cols') gets every second cell of its middle line punched out to background,
    starting at offset `start` from its left (or top) end.
    """
    PARAMS = {"axis": ["rows", "cols"], "start": [1, 0]}

    def transform(self, arr):
        a = arr if self.axis == "rows" else arr.T
        out = a.copy()
        punched = False
        for obj in find_objects(a, 4, by_color=True):
            r0, r1, c0, c1 = _bbox(obj)
            hgt = r1 - r0 + 1
            if len(obj) != hgt * (c1 - c0 + 1) or hgt < 3 or hgt % 2 == 0 or c1 - c0 + 1 < 3:
                continue
            mid = (r0 + r1) // 2
            for c in range(c0 + self.start, c1 + 1, 2):
                out[mid, c] = 0
                punched = True
        if not punched:
            return None
        return out if self.axis == "rows" else out.T


class GridWallFloorDiagonalPropagator(GridPropagator):
    """
    The only content is one full wall line along an edge (rotated so the wall is on the left).
    The floor (the bottom row, or the top row with floor='top') next to the wall becomes
    new_color, and a diagonal of `color` runs from the corner cell above the floor away from the
    wall until it leaves the grid.
    """
    PARAMS = {"wall": ["left", "top", "right", "bottom"], "floor": ["bottom", "top"],
              "color": _COLORS, "new_color": _COLORS}
    _ROT = {"left": 0, "top": 1, "right": 2, "bottom": 3}  # turns that bring this wall to the left

    def transform(self, arr):
        if 0 in (self.color, self.new_color):
            return None
        k = self._ROT[self.wall]
        a = np.rot90(arr, k) if k else arr
        if self.floor == "top":
            a = a[::-1]
        h, w = a.shape
        if h < 2 or w < 2 or a[0, 0] == 0 or np.any(a[:, 0] != a[0, 0]) or np.any(a[:, 1:] != 0):
            return None
        out = a.copy()
        out[h - 1, 1:] = self.new_color
        r, c = h - 2, 1
        while r >= 0 and c < w:
            out[r, c] = self.color
            r, c = r - 1, c + 1
        if self.floor == "top":
            out = out[::-1]
        return np.rot90(out, -k) if k else out


class GridZigzagFromEdgePropagator(GridPropagator):
    """
    All content sits on one edge row/column. Each pixel there grows a zigzag across the grid:
    on every second line it is in its own column, on the lines between it splits into the two
    neighbouring columns (clipped at the sides).
    """
    PARAMS = {"edge": ["top", "bottom", "left", "right"]}
    _ROT = {"top": 0, "left": 1, "bottom": 2, "right": 3}  # turns that bring this edge to the top

    def transform(self, arr):
        k = self._ROT[self.edge]
        a = np.rot90(arr, -k) if k else arr
        h, w = a.shape
        if h < 2 or np.any(a[1:] != 0) or not np.any(a[0]):
            return None
        out = a.copy()
        for c in np.nonzero(a[0])[0]:
            col = a[0, c]
            for r in range(1, h):
                if r % 2 == 0:
                    out[r, c] = col
                else:
                    for cc in (c - 1, c + 1):
                        if 0 <= cc < w:
                            out[r, cc] = col
        return np.rot90(out, k) if k else out


class GridFillObjectBoxesPropagator(GridPropagator):
    """
    For every object (single colour, 8-connected), the background cells inside its bounding box are
    painted `color`. E.g. each 3-cell L in a 2x2 box gets its missing corner filled.
    """
    PARAMS = {"color": _COLORS}

    def transform(self, arr):
        if self.color == 0:
            return None
        out = arr.copy()
        drew = False
        for obj in find_objects(arr, 8, by_color=True):
            r0, r1, c0, c1 = _bbox(obj)
            sub = out[r0:r1 + 1, c0:c1 + 1]
            mask = arr[r0:r1 + 1, c0:c1 + 1] == 0
            if mask.any():
                sub[mask] = self.color
                drew = True
        return out if drew else None


class GridDecorateCopiesPropagator(GridPropagator):
    """
    Objects whose core is `body` cells plus one `anchor` pixel. One of them (the reference) also has
    decoration pixels of other colours touching it. Every other core is a rotated / mirrored copy of
    the reference core; it receives the reference's decorations under the same transform, aligned on
    the anchor pixel. Background cells only are painted.
    """
    PARAMS = {"anchor": _COLORS, "body": _COLORS}

    def transform(self, arr):
        a, b = self.anchor, self.body
        if 0 in (a, b) or a == b:
            return None
        h, w = arr.shape
        refs, targets = [], []
        for comp in _components(arr, background=0, connectivity=8):
            cols = {int(arr[p]) for p in comp}
            anchors = [p for p in comp if arr[p] == a]
            if len(anchors) != 1 or b not in cols:
                continue
            (ar, ac) = anchors[0]
            core = {(r - ar, c - ac): int(arr[r, c]) for r, c in comp if arr[r, c] in (a, b)}
            deco = {(r - ar, c - ac): int(arr[r, c]) for r, c in comp if arr[r, c] not in (a, b)}
            (refs if deco else targets).append((anchors[0], core, deco))
        if len(refs) != 1 or not targets:
            return None
        _, rcore, rdeco = refs[0]
        out = arr.copy()
        drew = False
        for (ar, ac), core, _ in targets:
            results = set()
            for t in _DIHEDRAL:
                if {t(*p): v for p, v in rcore.items()} == core:
                    results.add(frozenset((t(*p), v) for p, v in rdeco.items()))
            if len(results) != 1:
                continue  # no matching transform, or symmetric core with conflicting decorations
            for (dr, dc), v in results.pop():
                rr, cc = ar + dr, ac + dc
                if 0 <= rr < h and 0 <= cc < w and out[rr, cc] == 0:
                    out[rr, cc] = v
                    drew = True
        return out if drew else None


class GridRecolorInGroupBoxesPropagator(GridPropagator):
    """
    Pixels of `key` colour form loose groups: clusters at most one empty cell apart are merged.
    Inside each group's bounding box, every other non-background cell becomes new_color.
    """
    PARAMS = {"key": _COLORS, "new_color": _COLORS}

    def transform(self, arr):
        if 0 in (self.key, self.new_color) or self.key == self.new_color:
            return None
        boxes = [_bbox(c) for c in _components(arr == self.key, background=0, connectivity=8)]
        if not boxes:
            return None
        merged = True
        while merged:
            merged = False
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    if _bboxes_near(boxes[i], boxes[j], 2):
                        a, b = boxes[i], boxes[j]
                        boxes[i] = (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))
                        boxes.pop(j)
                        merged = True
                        break
                if merged:
                    break
        out = arr.copy()
        changed = False
        for r0, r1, c0, c1 in boxes:
            sub = out[r0:r1 + 1, c0:c1 + 1]
            mask = (sub != self.key) & (sub != 0)
            if mask.any():
                sub[mask] = self.new_color
                changed = True
        return out if changed else None


class GridStampOnMarkersPropagator(GridPropagator):
    """
    The template = bounding box of every non-background cell that is neither a `marker` pixel nor
    part of a full separator line (a whole row/column of one colour); it must have odd sides. Each
    marker pixel is replaced by a copy of the template centred on it (clipped at the edge).
    The template stays where it is.
    """
    PARAMS = {"marker": _COLORS}

    def transform(self, arr):
        h, w = arr.shape
        if self.marker == 0:
            return None
        markers = [(int(r), int(c)) for r, c in np.argwhere(arr == self.marker)]
        if not markers:
            return None
        line = np.zeros_like(arr, dtype=bool)
        for r in range(h):
            if arr[r, 0] != 0 and np.all(arr[r] == arr[r, 0]):
                line[r, :] = True
        for c in range(w):
            if arr[0, c] != 0 and np.all(arr[:, c] == arr[0, c]):
                line[:, c] = True
        tmask = (arr != 0) & (arr != self.marker) & ~line
        pts = np.argwhere(tmask)
        if not len(pts):
            return None
        (r0, c0), (r1, c1) = pts.min(axis=0), pts.max(axis=0)
        th, tw = r1 - r0 + 1, c1 - c0 + 1
        if th % 2 == 0 or tw % 2 == 0 or th * tw < 4:
            return None
        tpl = arr[r0:r1 + 1, c0:c1 + 1]
        if np.any(tpl == self.marker):
            return None
        out = arr.copy()
        for mr, mc in markers:
            out[mr, mc] = 0
            for dr in range(th):
                for dc in range(tw):
                    rr, cc = mr - th // 2 + dr, mc - tw // 2 + dc
                    if 0 <= rr < h and 0 <= cc < w and tpl[dr, dc] != 0:
                        out[rr, cc] = tpl[dr, dc]
        return out


class GridCellLegendStampPropagator(GridPropagator):
    """
    Works on the cell grid (equal cells between separator lines, each cell one colour). One
    multicolour group of cells with an odd-sized bounding box is the legend; its centre cell's colour
    marks where to stamp. Every lone cell of that colour gets the legend's pattern stamped around it
    (clipped at the edge). keep_legend=False erases the original legend.
    """
    PARAMS = {"keep_legend": [True, False]}

    def transform(self, arr):
        layout = cell_layout(arr, equal=True)
        if layout is None:
            return None
        sep, rsegs, csegs = layout
        small = np.zeros((len(rsegs), len(csegs)), dtype=arr.dtype)
        for i, (a, b) in enumerate(rsegs):
            for j, (c, d) in enumerate(csegs):
                cell = arr[a:b, c:d]
                if not np.all(cell == cell[0, 0]):
                    return None
                small[i, j] = cell[0, 0]
        comps = _components(small, background=0, connectivity=8)
        legends = []
        for comp in comps:
            if len({int(small[p]) for p in comp}) < 2:
                continue
            r0, r1, c0, c1 = _bbox(comp)
            if (r1 - r0) % 2 or (c1 - c0) % 2:
                continue
            legends.append((comp, ((r0 + r1) // 2, (c0 + c1) // 2), r0, c0))
        if len(legends) != 1:
            return None
        comp, (cr, cc), r0, c0 = legends[0]
        key = int(small[cr, cc])
        if key == 0:
            return None
        pattern = {(r - cr, c - cc): int(small[r, c]) for r, c in comp}
        markers = [c[0] for c in comps if len(c) == 1 and small[c[0]] == key]
        if not markers:
            return None
        out_small = small.copy()
        if not self.keep_legend:
            for p in comp:
                out_small[p] = 0
        H, W = small.shape
        for mr, mc in markers:
            for (dr, dc), col in pattern.items():
                rr, cc2 = mr + dr, mc + dc
                if 0 <= rr < H and 0 <= cc2 < W:
                    out_small[rr, cc2] = col
        out = arr.copy()
        for i, (a, b) in enumerate(rsegs):
            for j, (c, d) in enumerate(csegs):
                out[a:b, c:d] = out_small[i, j]
        return out


class GridRecolorInBoxPropagator(GridPropagator):
    """
    Inside the bounding box of all `box`-coloured cells, every other non-background cell is
    recoloured to new_color. Background and everything outside the box stay.
    """
    PARAMS = {"box": _COLORS, "new_color": _COLORS}

    def transform(self, arr):
        if 0 in (self.box, self.new_color) or self.box == self.new_color:
            return None
        pts = np.argwhere(arr == self.box)
        if not len(pts):
            return None
        (r0, c0), (r1, c1) = pts.min(axis=0), pts.max(axis=0)
        out = arr.copy()
        sub = out[r0:r1 + 1, c0:c1 + 1]
        mask = (sub != 0) & (sub != self.box) & (sub != self.new_color)
        if not mask.any():
            return None
        sub[mask] = self.new_color
        return out


class GridPaintSilhouettesPropagator(GridPropagator):
    """
    Objects of one `silhouette` colour are blank copies of a coloured template object with the same
    outline (same cells up to translation). Each silhouette is painted with its template's colours;
    with keep_template=False the template itself is erased.
    """
    PARAMS = {"silhouette": _COLORS, "keep_template": [False, True]}

    @staticmethod
    def _norm(cells):
        r0 = min(r for r, _ in cells); c0 = min(c for _, c in cells)
        return frozenset((r - r0, c - c0) for r, c in cells), (r0, c0)

    def transform(self, arr):
        k = self.silhouette
        if k == 0 or not np.any(arr == k):
            return None
        templates = []
        for comp in _components(np.where(arr == k, 0, arr), background=0, connectivity=8):
            shape, (r0, c0) = self._norm(comp)
            templates.append((shape, {(r - r0, c - c0): int(arr[r, c]) for r, c in comp}, comp))
        if not templates:
            return None
        out = arr.copy()
        used, painted = set(), False
        for comp in _components(arr == k, background=0, connectivity=8):
            shape, (r0, c0) = self._norm(comp)
            match = [i for i, t in enumerate(templates) if t[0] == shape]
            if len(match) != 1:
                continue
            i = match[0]
            used.add(i)
            for (dr, dc), col in templates[i][1].items():
                out[r0 + dr, c0 + dc] = col
            painted = True
        if not painted:
            return None
        if not self.keep_template:
            for i in used:
                for p in templates[i][2]:
                    out[p] = 0
        return out


class GridUniquePixelRingPropagator(GridPropagator):
    """
    Exactly one colour occurs only once in the grid. That pixel is kept, its 8 neighbours become a
    ring of `color` (clipped at the edges), and everything else is erased to 0.
    """
    PARAMS = {"color": _COLORS}

    def transform(self, arr):
        if self.color == 0:
            return None
        cnt = Counter(arr[arr != 0].tolist())
        once = [k for k, v in cnt.items() if v == 1]
        if len(once) != 1:
            return None
        r, c = (int(x) for x in np.argwhere(arr == once[0])[0])
        h, w = arr.shape
        out = np.zeros_like(arr)
        out[max(r - 1, 0):min(r + 2, h), max(c - 1, 0):min(c + 2, w)] = self.color
        out[r, c] = once[0]
        return out


class GridTakeSlicePropagator(GridPropagator):
    """
    Output = one of n equal slices of the grid along an axis: axis='cols' cuts it into n side-by-side
    strips, 'rows' into n stacked strips; index picks the first, middle or last strip.
    Not applicable when the size is not divisible by n.
    """
    PARAMS = {"axis": ["cols", "rows"], "n": [3, 4, 5], "index": ["first", "last", "middle"]}

    def transform(self, arr):
        size = arr.shape[1] if self.axis == "cols" else arr.shape[0]
        if size % self.n:
            return None
        k = size // self.n
        if self.index == "middle":
            if self.n % 2 == 0:
                return None
            i = self.n // 2
        else:
            i = 0 if self.index == "first" else self.n - 1
        if self.axis == "cols":
            return arr[:, i * k:(i + 1) * k].copy()
        return arr[i * k:(i + 1) * k, :].copy()


class GridRecolorByNearestLinePropagator(GridPropagator):
    """
    The grid has full lines (whole rows/columns of one colour). Every other pixel takes the colour of
    the nearest line. A pixel exactly halfway between lines of different colours: not applicable.
    """
    PARAMS = {}

    def transform(self, arr):
        h, w = arr.shape
        rows = {r: int(arr[r, 0]) for r in range(h) if arr[r, 0] != 0 and np.all(arr[r] == arr[r, 0])}
        cols = {c: int(arr[0, c]) for c in range(w) if arr[0, c] != 0 and np.all(arr[:, c] == arr[0, c])}
        lines = [("row", k, v) for k, v in rows.items()] + [("col", k, v) for k, v in cols.items()]
        if len({v for *_, v in lines}) < 2:
            return None
        out = arr.copy()
        changed = False
        for r, c in np.argwhere(arr != 0):
            r, c = int(r), int(c)
            if r in rows or c in cols:
                continue
            dists = sorted((abs(r - k) if kind == "row" else abs(c - k), v) for kind, k, v in lines)
            if len(dists) > 1 and dists[0][0] == dists[1][0] and dists[0][1] != dists[1][1]:
                return None
            if out[r, c] != dists[0][1]:
                out[r, c] = dists[0][1]
                changed = True
        return out if changed else None


class GridFillSpansPropagator(GridPropagator):
    """
    For every object (8-connected, one colour), the background between its leftmost and rightmost pixel
    in each row (axis='rows'), or topmost and bottommost in each column ('cols'), is filled with the
    object's colour. E.g. V shapes become solid triangles.
    """
    PARAMS = {"axis": ["rows", "cols", "both"]}

    def transform(self, arr):
        out = arr.copy()
        changed = False
        for obj in find_objects(arr, 8, by_color=True):
            col = int(arr[obj[0]])
            if self.axis in ("rows", "both"):
                by_row: Dict[int, List[int]] = {}
                for r, c in obj:
                    by_row.setdefault(r, []).append(c)
                for r, cs in by_row.items():
                    for c in range(min(cs), max(cs) + 1):
                        if out[r, c] == 0:
                            out[r, c] = col
                            changed = True
            if self.axis in ("cols", "both"):
                by_col: Dict[int, List[int]] = {}
                for r, c in obj:
                    by_col.setdefault(c, []).append(r)
                for c, rs in by_col.items():
                    for r in range(min(rs), max(rs) + 1):
                        if out[r, c] == 0:
                            out[r, c] = col
                            changed = True
        return out if changed else None


class GridSnakePathPropagator(GridPropagator):
    """
    A straight `start` piece sends a line (of `color`) out of one of its ends along its own axis.
    The line runs straight until the next cell is blocked, then turns 90 degrees toward the `target`
    piece, and so on, until it reaches a target cell. Of the possible starting directions, the one
    whose path reaches the target is drawn (the shortest if several do).
    """
    PARAMS = {"start": _COLORS, "target": _COLORS, "color": _COLORS}

    def _walk(self, arr, pos, d, tcells, tset):
        h, w = arr.shape
        ty = sum(r for r, _ in tcells) / len(tcells)
        tx = sum(c for _, c in tcells) / len(tcells)
        path = []
        (r, c), (dr, dc) = pos, d
        for _ in range(4 * h * w):
            nr, nc = r + dr, c + dc
            if (nr, nc) in tset:
                return path
            if 0 <= nr < h and 0 <= nc < w and arr[nr, nc] == 0 and (nr, nc) not in path:
                r, c = nr, nc
                path.append((r, c))
                continue
            # blocked: turn toward the target, perpendicular to the current direction
            if dr:
                diff = tx - c
                nd = (0, 1 if diff > 0 else -1)
            else:
                diff = ty - r
                nd = (1 if diff > 0 else -1, 0)
            if diff == 0:
                return None
            if (dr, dc) == nd:
                return None
            nr, nc = r + nd[0], c + nd[1]
            if (nr, nc) not in tset and not (0 <= nr < h and 0 <= nc < w and arr[nr, nc] == 0):
                return None
            dr, dc = nd
        return None

    def transform(self, arr):
        if len({self.start, self.target, self.color}) < 2 or 0 in (self.start, self.target, self.color):
            return None
        scells = [(int(r), int(c)) for r, c in np.argwhere(arr == self.start)]
        tcells = [(int(r), int(c)) for r, c in np.argwhere(arr == self.target)]
        if not scells or not tcells or self.start == self.target:
            return None
        rows, cols = {r for r, _ in scells}, {c for _, c in scells}
        if len(scells) > 1 and len(rows) == 1:
            ends = [(min(scells, key=lambda p: p[1]), (0, -1)), (max(scells, key=lambda p: p[1]), (0, 1))]
        elif len(scells) > 1 and len(cols) == 1:
            ends = [(min(scells), (-1, 0)), (max(scells), (1, 0))]
        elif len(scells) == 1:
            ends = [(scells[0], d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        else:
            return None
        tset = set(tcells)
        paths = [p for p in (self._walk(arr, pos, d, tcells, tset) for pos, d in ends) if p]
        if not paths:
            return None
        out = arr.copy()
        for p in min(paths, key=len):
            out[p] = self.color
        return out


class GridOpenLinesPropagator(GridPropagator):
    """
    The grid is enclosed by a frame (every border cell non-background). A row or column whose
    interior (between the two opposite frame sides) is completely empty is a clear passage from
    wall to wall, and is filled with `color`.
    """
    PARAMS = {"color": _COLORS}

    def transform(self, arr):
        h, w = arr.shape
        if self.color == 0 or h < 3 or w < 3:
            return None
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
        if np.any(border == 0):
            return None
        inner = arr[1:-1, 1:-1]
        rows = [i for i in range(inner.shape[0]) if not np.any(inner[i])]
        cols = [j for j in range(inner.shape[1]) if not np.any(inner[:, j])]
        if not rows and not cols:
            return None
        out = arr.copy()
        for i in rows:
            out[i + 1, 1:-1] = self.color
        for j in cols:
            out[1:-1, j + 1] = self.color
        return out


class GridMirrorAtMarkerPropagator(GridPropagator):
    """
    A straight line of `marker` colour touches a shape on one side. The shape is mirrored across
    the edge between it and the marker (the marker is overwritten by the reflection), and the
    background becomes `fill_color` (or stays 0 with fill_color=0).
    """
    PARAMS = {"marker": _COLORS, "fill_color": _COLORS}

    def transform(self, arr):
        h, w = arr.shape
        mk = [(int(r), int(c)) for r, c in np.argwhere(arr == self.marker)]
        shape = [(int(r), int(c)) for r, c in np.argwhere((arr != 0) & (arr != self.marker))]
        if self.marker == 0 or not mk or not shape:
            return None
        sset = set(shape)
        dirs = {(dr, dc) for r, c in mk for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (r + dr, c + dc) in sset}
        if len(dirs) != 1:
            return None
        dr, dc = dirs.pop()
        if dr:  # shape above/below: marker must lie in one row, axis is horizontal
            if len({r for r, _ in mk}) != 1:
                return None
            m = mk[0][0]
            flip = lambda r, c: (2 * m + dr - r, c)
        else:
            if len({c for _, c in mk}) != 1:
                return None
            m = mk[0][1]
            flip = lambda r, c: (r, 2 * m + dc - c)
        out = np.where(arr == 0, self.fill_color, arr).astype(arr.dtype)
        for p in mk:
            out[p] = self.fill_color
        for r, c in shape:
            fr, fc = flip(r, c)
            if not (0 <= fr < h and 0 <= fc < w):
                return None
            out[fr, fc] = arr[r, c]
        return out


class GridMeetMiddlePropagator(GridPropagator):
    """
    A row (axis='rows') or column ('cols') holding exactly two pixels with only background between
    them: each pixel grows toward the other in its own colour until they meet; when the gap is odd,
    the single middle cell becomes `color`.
    """
    PARAMS = {"axis": ["rows", "cols"], "color": _COLORS}

    def transform(self, arr):
        a = arr if self.axis == "rows" else arr.T
        out = a.copy()
        drew = False
        for i, line in enumerate(a):
            nz = np.nonzero(line)[0]
            if len(nz) != 2 or nz[1] - nz[0] < 2:
                continue
            p, q = int(nz[0]), int(nz[1])
            gap = q - p - 1
            half = gap // 2
            out[i, p + 1:p + 1 + half] = line[p]
            out[i, q - half:q] = line[q]
            if gap % 2:
                out[i, p + 1 + half] = self.color
            drew = True
        if not drew:
            return None
        return out if self.axis == "rows" else out.T


class GridSpiralPropagator(GridPropagator):
    """
    On an empty grid, draw a clockwise spiral of `color` from the top-left corner along the top row,
    keeping a one-cell gap between neighbouring turns, until it cannot continue.
    """
    PARAMS = {"color": _COLORS}

    def transform(self, arr):
        if self.color == 0 or np.any(arr != 0):
            return None
        h, w = arr.shape
        out = np.zeros_like(arr)
        inside = lambda r, c: 0 <= r < h and 0 <= c < w
        dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        r, c, d = 0, 0, 0
        out[r, c] = self.color
        turns = 0
        while turns < 2:
            dr, dc = dirs[d]
            nr, nc = r + dr, c + dc
            ar, ac = nr + dr, nc + dc
            if inside(nr, nc) and out[nr, nc] == 0 and not (inside(ar, ac) and out[ar, ac] != 0):
                r, c = nr, nc
                out[r, c] = self.color
                turns = 0
            else:
                d = (d + 1) % 4
                turns += 1
        return out


class GridShiftPropagator(GridPropagator):
    """
    The whole picture moves by (dr, dc) cells. wrap=False: what falls off the edge is lost and the
    uncovered side becomes background 0; wrap=True: it re-enters on the opposite side.
    """
    # ordered so the smallest, non-wrapping shift is tried first
    PARAMS = {"dr": [0, 1, -1, 2, -2, 3, -3], "dc": [0, 1, -1, 2, -2, 3, -3], "wrap": [False, True]}

    def transform(self, arr):
        if self.dr == 0 and self.dc == 0:
            return None
        h, w = arr.shape
        if abs(self.dr) >= h or abs(self.dc) >= w:
            return None
        if self.wrap:
            return np.roll(arr, (self.dr, self.dc), axis=(0, 1))
        out = np.zeros_like(arr)
        r0, r1 = max(self.dr, 0), h + min(self.dr, 0)
        c0, c1 = max(self.dc, 0), w + min(self.dc, 0)
        out[r0:r1, c0:c1] = arr[r0 - self.dr:r1 - self.dr, c0 - self.dc:c1 - self.dc]
        return out


class GridCellExtremeFillPropagator(GridPropagator):
    """
    The grid is split into cells by separator lines. The cell(s) with the most (which='max') or
    fewest non-empty ('min') coloured pixels are filled solid with their most common colour;
    every other cell is cleared to 0. Separators stay.
    """
    PARAMS = {"which": ["max", "min"]}

    def transform(self, arr):
        layout = cell_layout(arr, equal=False)
        if layout is None:
            return None
        sep, rsegs, csegs = layout
        cells = [(a, b, c, d) for a, b in rsegs for c, d in csegs]
        counts = []
        for a, b, c, d in cells:
            sub = arr[a:b, c:d]
            counts.append(int(np.count_nonzero((sub != 0) & (sub != sep))))
        pool = counts if self.which == "max" else [n for n in counts if n > 0]
        if not pool:
            return None
        target = max(pool) if self.which == "max" else min(pool)
        if target == 0 or counts.count(target) == len(cells):
            return None
        out = arr.copy()
        for (a, b, c, d), n in zip(cells, counts):
            sub = arr[a:b, c:d]
            if n == target:
                vals = sub[(sub != 0) & (sub != sep)]
                out[a:b, c:d] = Counter(vals.tolist()).most_common(1)[0][0]
            else:
                out[a:b, c:d] = 0
        return out


class GridUniformLinesPropagator(GridPropagator):
    """
    Every row (axis='rows') or column ('cols') made of a single colour becomes `color`;
    every other line becomes background 0.
    """
    PARAMS = {"axis": ["rows", "cols"], "color": _COLORS}

    def transform(self, arr):
        if self.color == 0:
            return None
        a = arr if self.axis == "rows" else arr.T
        out = np.zeros_like(a)
        for i, line in enumerate(a):
            if np.all(line == line[0]):
                out[i, :] = self.color
        return out if self.axis == "rows" else out.T


class GridConnectPairsPropagator(GridPropagator):
    """
    Two pixels of the same colour on the same row or column, with only background between them,
    are joined by a straight line of `color`. Pixels with no partner are left alone (a grid with no
    pairs is returned unchanged, so 'nothing to connect' examples still fit).
    """
    PARAMS = {"color": _COLORS}

    def transform(self, arr):
        pts = [(int(r), int(c)) for r, c in np.argwhere(arr != 0)]
        if not pts or self.color == 0:
            return None
        out = arr.copy()
        for axis in (0, 1):
            lines: Dict[int, List[Tuple[int, int]]] = {}
            for r, c in pts:
                lines.setdefault(r if axis == 0 else c, []).append((r, c))
            for key, ps in lines.items():
                ps.sort()
                for (r1, c1), (r2, c2) in zip(ps, ps[1:]):
                    if arr[r1, c1] != arr[r2, c2]:
                        continue
                    if axis == 0:
                        seg = [(r1, c) for c in range(c1 + 1, c2)]
                    else:
                        seg = [(r, c1) for r in range(r1 + 1, r2)]
                    if seg and all(arr[p] == 0 for p in seg):
                        for p in seg:
                            out[p] = self.color
        return out


class GridCrossDiagonalPairPropagator(GridPropagator):
    """
    Two equal square blocks touching corner to corner form a short diagonal. Two blocks of `color` are
    added on the other diagonal, one step beyond each of the pair's two empty corners (clipped to the grid).
    Blocks are 4-connected single-colour squares; each block is used in at most one pair.
    """
    PARAMS = {"color": _COLORS}

    def transform(self, arr):
        blocks = []
        for obj in find_objects(arr, 4, by_color=True):
            r0, r1, c0, c1 = _bbox(obj)
            s = r1 - r0 + 1
            if c1 - c0 + 1 == s and len(obj) == s * s:
                blocks.append((r0, c0, s))
        used, out, drew = set(), arr.copy(), False
        for i, (ra, ca, s) in enumerate(blocks):
            for j, (rb, cb, t) in enumerate(blocks):
                if j <= i or i in used or j in used or s != t:
                    continue
                if abs(ra - rb) != s or abs(ca - cb) != s:
                    continue  # not touching corner to corner
                used |= {i, j}
                m1, m2 = (ra, cb), (rb, ca)
                v = (ra - rb, cb - ca)
                for er, ec in ((m1[0] + v[0], m1[1] + v[1]), (m2[0] - v[0], m2[1] - v[1])):
                    for r in range(er, er + s):
                        for c in range(ec, ec + s):
                            if _in_bounds((r, c), arr.shape) and out[r, c] == 0:
                                out[r, c] = self.color
                                drew = True
        return out if drew else None


class GridArrowRayPropagator(GridPropagator):
    """
    An object holding exactly one pixel of a different colour on its edge is an arrow: the ray
    leaves that pixel in the one straight direction that points into the object (background behind,
    object in front), passes through the object and continues to the grid edge in the pixel's colour,
    painting only background cells.
    """
    PARAMS = {"connectivity": [8]}

    def transform(self, arr):
        h, w = arr.shape
        out = arr.copy()
        drew = False
        for comp in _components(arr, background=0, connectivity=self.connectivity):
            cnt = Counter(int(arr[p]) for p in comp)
            odd = [c for c, n in cnt.items() if n == 1]
            if len(cnt) != 2 or len(odd) != 1 or len(comp) < 3:
                continue
            cs = set(comp)
            r, c = next(p for p in comp if arr[p] == odd[0])
            dirs = [(dr, dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    if (r + dr, c + dc) in cs and (r - dr, c - dc) not in cs]
            if len(dirs) != 1:
                continue
            dr, dc = dirs[0]
            y, x = r + dr, c + dc
            while 0 <= y < h and 0 <= x < w and (y, x) in cs:
                y, x = y + dr, x + dc
            while 0 <= y < h and 0 <= x < w:
                if out[y, x] == 0:
                    out[y, x] = odd[0]
                    drew = True
                y, x = y + dr, x + dc
        return out if drew else None


class GridConnectedCheckPropagator(GridPropagator):
    """
    Yes/no question answered as a 1x1 grid: are two (or more) separate `anchor`-coloured objects
    joined by a chain of non-background cells (any other colour)? Output [[color]] if yes, [[0]] if no.
    """
    PARAMS = {"anchor": _COLORS, "connectivity": [4, 8], "color": _COLORS}

    def transform(self, arr):
        if self.anchor == 0 or self.color == 0:
            return None
        anchors = _components(arr == self.anchor, background=0, connectivity=4)
        if len(anchors) < 2:
            return None
        label = {}
        for i, comp in enumerate(_components(arr != 0, background=0, connectivity=self.connectivity)):
            for p in comp:
                label[p] = i
        groups = Counter(label[a[0]] for a in anchors)
        joined = max(groups.values()) >= 2
        return np.array([[self.color if joined else 0]], dtype=arr.dtype)


class GridFitIntoHolesPropagator(GridPropagator):
    """
    Holes are background regions fully enclosed by `container` colour. Each loose single-colour
    piece whose shape exactly matches a hole (same cells up to translation) is moved into that
    hole; the piece's old cells become background. Unmatched pieces stay where they are.
    """
    PARAMS = {"container": _COLORS}

    @staticmethod
    def _norm(cells):
        r0 = min(r for r, _ in cells); c0 = min(c for _, c in cells)
        return frozenset((r - r0, c - c0) for r, c in cells), (r0, c0)

    def transform(self, arr):
        h, w = arr.shape
        k = self.container
        if not np.any(arr == k):
            return None
        holes = []
        for comp in _components(arr == 0, background=0, connectivity=4):
            if any(r in (0, h - 1) or c in (0, w - 1) for r, c in comp):
                continue
            cs = set(comp)
            ok = True
            for r, c in comp:
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if (nr, nc) not in cs and arr[nr, nc] != k:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                holes.append(comp)
        if not holes:
            return None
        pieces = []
        for col in np.unique(arr):
            col = int(col)
            if col in (0, k):
                continue
            for comp in _components(arr == col, background=0, connectivity=8):
                pieces.append((col, comp))
        piece_count = Counter(col for col, _ in pieces)
        out = arr.copy()
        used = set()
        moved = False
        for hole in holes:
            hshape, (hr, hc) = self._norm(hole)
            match = [i for i, (_, p) in enumerate(pieces)
                     if i not in used and self._norm(p)[0] == hshape]
            if len(match) > 1:   # tie-break: a colour used by only one piece beats scattered noise
                match = [i for i in match if piece_count[pieces[i][0]] == 1]
            if len(match) != 1:
                continue
            i = match[0]
            used.add(i)
            col, p = pieces[i]
            for r, c in p:
                out[r, c] = 0
            for dr, dc in hshape:
                out[hr + dr, hc + dc] = col
            moved = True
        return out if moved else None


class GridPixelCrossLinesPropagator(GridPropagator):
    """
    Every isolated pixel draws a full horizontal and vertical line in its own colour.
    Cells covered by lines of two or more different colours become `cross_color`.
    """
    PARAMS = {"cross_color": _COLORS}

    def transform(self, arr):
        h, w = arr.shape
        pts = list(zip(*np.nonzero(arr)))
        if not pts or len(pts) > 12:
            return None
        for r, c in pts:                       # only isolated single pixels
            r0, r1, c0, c1 = max(r - 1, 0), min(r + 2, h), max(c - 1, 0), min(c + 2, w)
            if np.count_nonzero(arr[r0:r1, c0:c1]) != 1:
                return None
        cover = [[set() for _ in range(w)] for _ in range(h)]
        for r, c in pts:
            col = int(arr[r, c])
            for x in range(w):
                cover[r][x].add(col)
            for y in range(h):
                cover[y][c].add(col)
        out = np.zeros_like(arr)
        for y in range(h):
            for x in range(w):
                s = cover[y][x]
                if len(s) == 1:
                    out[y, x] = next(iter(s))
                elif len(s) > 1:
                    out[y, x] = self.cross_color
        return out


class GridMarkerIntersectionsPropagator(GridPropagator):
    """
    Markers on one horizontal edge (top or bottom row) mark columns; markers on one vertical edge
    (left or right column) mark rows. Every background cell where a marked row crosses a marked
    column is painted `color`.
    """
    PARAMS = {"col_edge": ["top", "bottom"], "row_edge": ["right", "left"], "color": _COLORS}

    def transform(self, arr):
        h, w = arr.shape
        er = 0 if self.col_edge == "top" else h - 1
        ec = w - 1 if self.row_edge == "right" else 0
        cols = [c for c in range(w) if arr[er, c] != 0 and c != ec]
        rows = [r for r in range(h) if arr[r, ec] != 0 and r != er]
        if not cols or not rows:
            return None
        out = arr.copy()
        drew = False
        for r in rows:
            for c in cols:
                if out[r, c] == 0:
                    out[r, c] = self.color
                    drew = True
        return out if drew else None


class GridKronSelfPropagator(GridPropagator):
    """Places a copy of the grid in every non-background cell of itself (mode='inverse': every background cell)."""
    PARAMS = {"mode": ["self", "inverse"]}

    def transform(self, arr):
        h, w = arr.shape
        if h * h > GRID_MAX or w * w > GRID_MAX:
            return None
        out = np.zeros((h * h, w * w), dtype=int)
        for i in range(h):
            for j in range(w):
                if (arr[i, j] != 0) != (self.mode == "inverse"):
                    out[i * h:(i + 1) * h, j * w:(j + 1) * w] = arr
        return out


class GridConcatPropagator(GridPropagator):
    """Joins the grid with a transformed copy of itself on one side."""
    PARAMS = {"side": ["right", "down", "left", "up"], "copy": ["identity", "horizontal", "vertical", "rot180"]}

    def transform(self, arr):
        other = {"identity": arr, "horizontal": np.flipud(arr), "vertical": np.fliplr(arr),
                 "rot180": np.rot90(arr, 2)}[self.copy]
        if self.side == "right":
            return np.hstack([arr, other])
        if self.side == "left":
            return np.hstack([other, arr])
        if self.side == "down":
            return np.vstack([arr, other])
        return np.vstack([other, arr])


class GridUpscalePropagator(GridPropagator):
    """Every pixel becomes a kr x kc block."""
    PARAMS = {"kr": [1, 2, 3, 4, 5], "kc": [1, 2, 3, 4, 5]}

    def transform(self, arr):
        if self.kr == 1 and self.kc == 1:
            return None
        return np.kron(arr, np.ones((self.kr, self.kc), dtype=int))


class GridDownscalePropagator(GridPropagator):
    """Every kr x kc block becomes one pixel: 'majority' (any colour incl. background),
    'any' (most common non-background colour if there is one), or 'top_left'."""
    PARAMS = {"kr": [1, 2, 3, 4, 5], "kc": [1, 2, 3, 4, 5], "mode": ["majority", "any", "top_left"]}

    def transform(self, arr):
        h, w = arr.shape
        if (self.kr == 1 and self.kc == 1) or h % self.kr or w % self.kc:
            return None
        out = np.zeros((h // self.kr, w // self.kc), dtype=int)
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                block = arr[i * self.kr:(i + 1) * self.kr, j * self.kc:(j + 1) * self.kc]
                if self.mode == "top_left":
                    out[i, j] = block[0, 0]
                elif self.mode == "majority":
                    out[i, j] = Counter(block.ravel().tolist()).most_common(1)[0][0]
                else:
                    out[i, j] = _main_color(block)
        return out


class GridCropToContentPropagator(GridPropagator):
    """Crops to the bounding box of all non-background pixels (optionally ignoring one colour, e.g. a frame or noise)."""
    PARAMS = {"ignore_color": [-1] + _COLORS}

    def transform(self, arr):
        mask = (arr != 0) & (arr != self.ignore_color)
        if not mask.any():
            return None
        rs, cs = np.where(mask)
        out = arr[rs.min():rs.max() + 1, cs.min():cs.max() + 1]
        return None if out.shape == arr.shape else out


# --- object selection as output (crop-to-object) -------------------------
def _shape_key(obj) -> frozenset:
    r0, _, c0, _ = _bbox(obj)
    return frozenset((r - r0, c - c0) for r, c in obj)


class SelectObjectPropagator(GridPropagator):
    """Output = one selected object, cropped to its bounding box.
    content='bbox' keeps everything inside the box, 'object' only the object's own pixels.
    Ambiguous selections (ties) are not applicable."""
    SELECTORS = ["largest", "smallest", "largest_bbox", "most_colors", "unique_color", "unique_shape",
                 "topmost", "bottommost", "leftmost", "rightmost"]
    PARAMS = {"selector": SELECTORS, "connectivity": [8, 4], "multicolor": [True, False], "content": ["bbox", "object"]}

    def _select(self, arr, objs):
        def unique_by(key):
            keys = [key(o) for o in objs]
            counts = Counter(keys)
            hits = [o for o, k in zip(objs, keys) if counts[k] == 1]
            return hits[0] if len(hits) == 1 else None

        def best(score):
            scores = [score(o) for o in objs]
            top = max(scores)
            hits = [o for o, s in zip(objs, scores) if s == top]
            return hits[0] if len(hits) == 1 else None

        colors_of = lambda o: frozenset(int(arr[p]) for p in o)
        s = self.selector
        if s == "largest":      return best(len)
        if s == "smallest":     return best(lambda o: -len(o))
        if s == "largest_bbox":
            return best(lambda o: (_bbox(o)[1] - _bbox(o)[0] + 1) * (_bbox(o)[3] - _bbox(o)[2] + 1))
        if s == "most_colors":  return best(lambda o: len(colors_of(o)))
        if s == "unique_color": return unique_by(colors_of)
        if s == "unique_shape": return unique_by(_shape_key)
        if s == "topmost":      return min(objs, key=lambda o: (_bbox(o)[0], _bbox(o)[2]))
        if s == "bottommost":   return max(objs, key=lambda o: (_bbox(o)[1], -_bbox(o)[2]))
        if s == "leftmost":     return min(objs, key=lambda o: (_bbox(o)[2], _bbox(o)[0]))
        if s == "rightmost":    return max(objs, key=lambda o: (_bbox(o)[3], -_bbox(o)[0]))
        return None

    def transform(self, arr):
        objs = find_objects(arr, self.connectivity, by_color=not self.multicolor)
        if len(objs) < 2:
            return None
        obj = self._select(arr, objs)
        if obj is None:
            return None
        r0, r1, c0, c1 = _bbox(obj)
        if self.content == "bbox":
            return arr[r0:r1 + 1, c0:c1 + 1].copy()
        out = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=int)
        for r, c in obj:
            out[r - r0, c - c0] = arr[r, c]
        return out


# --- partitions and boolean logic ----------------------------------------
class SplitBooleanPropagator(GridPropagator):
    """Splits the grid into equal parts (by separator lines, else halves) and combines their masks.
    'first_only' = in the first part but not the others; 'last_only' the reverse."""
    PARAMS = {"layout": ["side_by_side", "stacked"],
              "op": ["and", "or", "xor", "nor", "first_only", "last_only"],
              "color": _COLORS}

    def transform(self, arr):
        parts = split_parts(arr, self.layout)
        if parts is None:
            return None
        masks = [p != 0 for p in parts]
        if self.op == "and":
            m = np.logical_and.reduce(masks)
        elif self.op == "or":
            m = np.logical_or.reduce(masks)
        elif self.op == "xor":
            m = np.sum(masks, axis=0) == 1
        elif self.op == "nor":
            m = ~np.logical_or.reduce(masks)
        elif self.op == "first_only":
            m = masks[0] & ~np.logical_or.reduce(masks[1:])
        else:
            m = masks[-1] & ~np.logical_or.reduce(masks[:-1])
        return np.where(m, self.color, 0)


class OverlayPartsPropagator(GridPropagator):
    """Splits the grid into equal parts and stacks them; non-background pixels of the top layer win."""
    PARAMS = {"layout": ["side_by_side", "stacked"], "order": ["first_on_top", "last_on_top"]}

    def transform(self, arr):
        parts = split_parts(arr, self.layout)
        if parts is None:
            return None
        layers = parts if self.order == "last_on_top" else parts[::-1]
        out = np.zeros_like(parts[0])
        for layer in layers:
            out = np.where(layer != 0, layer, out)
        return out


class SelectCellPropagator(GridPropagator):
    """Grid divided by separator lines: output = the one cell picked by the selector (ties: not applicable)."""
    PARAMS = {"selector": ["most_pixels", "fewest_pixels", "most_colors", "odd_one_out"]}

    def transform(self, arr):
        cells = split_cells(arr)
        if cells is None:
            return None
        flat = [c for row in cells for c in row]
        if self.selector == "odd_one_out":
            keys = [c.tobytes() + bytes(c.shape) for c in flat]
            counts = Counter(keys)
            hits = [c for c, k in zip(flat, keys) if counts[k] == 1]
            return hits[0] if len(hits) == 1 and len(flat) > 2 else None
        score = {"most_pixels": lambda c: int((c != 0).sum()),
                 "fewest_pixels": lambda c: -int((c != 0).sum()),
                 "most_colors": lambda c: len(set(c[c != 0].tolist()))}[self.selector]
        scores = [score(c) for c in flat]
        top = max(scores)
        hits = [c for c, s in zip(flat, scores) if s == top]
        return hits[0] if len(hits) == 1 else None


class CellTemplatePropagator(GridPropagator):
    """
    Grid divided into equal cells by separator lines: the shape in one source cell is copied into
    every other cell.
      source='top_left'    -> the top-left cell is the template
      source='most_pixels' -> the cell with the most non-background pixels (ties: not applicable)
      paint='separator'    -> the copy is drawn in the separator colour
      paint='template'     -> the copy keeps the template's own colours
      keep=True            -> pixels a cell already has are never overwritten (only background is painted)
    E.g. ARC task 1e32b0e9: the top-left shape is drawn in the line colour in every other cell,
    around the pieces of it that are already there.
    """
    PARAMS = {"source": ["top_left", "most_pixels"], "paint": ["separator", "template"], "keep": [True, False]}

    def transform(self, arr):
        layout = cell_layout(arr)
        if layout is None:
            return None
        sep_color, rsegs, csegs = layout
        boxes = [(a, b, c, d) for a, b in rsegs for c, d in csegs]
        cells = [arr[a:b, c:d] for a, b, c, d in boxes]
        if self.source == "top_left":
            src = 0
        else:
            counts = [int((cell != 0).sum()) for cell in cells]
            if counts.count(max(counts)) != 1:
                return None
            src = counts.index(max(counts))
        template = cells[src]
        mask = template != 0
        if not mask.any():
            return None
        out = arr.copy()
        for k, (a, b, c, d) in enumerate(boxes):
            if k == src:
                continue
            region = out[a:b, c:d]
            paint = np.full_like(template, sep_color) if self.paint == "separator" else template
            target = mask & (region == 0) if self.keep else mask
            region[target] = paint[target]
        return out if not np.array_equal(out, arr) else None


class GridCellConnectPropagator(GridPropagator):
    """
    Grid divided into equal cells by separator lines: when two non-empty cells in the same row and/or
    column of cells have identical contents, and only empty cells lie between them, the cells between
    them get the same contents (ARC task 06df4c85). Cells of another colour in between block the line.
    """
    PARAMS = {"lines": ["both", "rows", "cols"]}

    def transform(self, arr):
        layout = cell_layout(arr)
        if layout is None:
            return None
        _, rsegs, csegs = layout
        cells = [[arr[a:b, c:d] for c, d in csegs] for a, b in rsegs]
        filled = [[bool(cell.any()) for cell in row] for row in cells]
        out = arr.copy()
        changed = False

        def connect(line):  # line: list of (i, j) cell positions in order
            nonlocal changed
            occupied = [k for k, (i, j) in enumerate(line) if filled[i][j]]
            for k1, k2 in zip(occupied, occupied[1:]):
                (i1, j1), (i2, j2) = line[k1], line[k2]
                if k2 - k1 > 1 and np.array_equal(cells[i1][j1], cells[i2][j2]):
                    for i, j in line[k1 + 1:k2]:
                        (a, b), (c, d) = rsegs[i], csegs[j]
                        out[a:b, c:d] = cells[i1][j1]
                        changed = True

        n_r, n_c = len(rsegs), len(csegs)
        if self.lines in ("both", "rows"):
            for i in range(n_r):
                connect([(i, j) for j in range(n_c)])
        if self.lines in ("both", "cols"):
            for j in range(n_c):
                connect([(i, j) for i in range(n_r)])
        return out if changed else None


class CellKeyMapPropagator(GridPropagator):
    """
    Grid divided into R x C equal cells, each R x C pixels: one 'key' cell (picked by the selector)
    says what every cell becomes: cell (i, j) is filled entirely with the key's pixel (i, j)
    (0 = empty). Separator lines stay. Ties in the selection: not applicable.
    """
    PARAMS = {"selector": ["fewest_pixels", "most_pixels", "most_colors", "odd_one_out"]}

    def transform(self, arr):
        layout = cell_layout(arr)
        if layout is None:
            return None
        _, rsegs, csegs = layout
        ch, cw = rsegs[0][1] - rsegs[0][0], csegs[0][1] - csegs[0][0]
        if (len(rsegs), len(csegs)) != (ch, cw):
            return None  # the key needs one pixel per cell
        flat = [arr[a:b, c:d] for a, b in rsegs for c, d in csegs]
        if self.selector == "odd_one_out":
            keys = [cell.tobytes() for cell in flat]
            counts = Counter(keys)
            hits = [cell for cell, k in zip(flat, keys) if counts[k] == 1]
            if len(hits) != 1:
                return None
            key = hits[0]
        else:
            score = {"most_pixels": lambda c: int((c != 0).sum()),
                     "fewest_pixels": lambda c: -int((c != 0).sum()),
                     "most_colors": lambda c: len(set(c[c != 0].tolist()))}[self.selector]
            scores = [score(c) for c in flat]
            if scores.count(max(scores)) != 1:
                return None
            key = flat[scores.index(max(scores))]
        out = arr.copy()
        for i, (a, b) in enumerate(rsegs):
            for j, (c, d) in enumerate(csegs):
                out[a:b, c:d] = key[i, j]
        return out


class CellsToPixelsPropagator(GridPropagator):
    """Grid divided by separator lines: every cell becomes one pixel ('any' = main non-background
    colour of the cell, 'majority' = most common colour including background).
    cells='any_size' also accepts cells of different sizes."""
    PARAMS = {"mode": ["any", "majority"], "cells": ["equal", "any_size"]}

    def transform(self, arr):
        layout = cell_layout(arr, equal=(self.cells == "equal"))
        if layout is None:
            return None
        _, rsegs, csegs = layout
        cells = [[arr[a:b, c:d] for c, d in csegs] for a, b in rsegs]
        out = np.zeros((len(cells), len(cells[0])), dtype=int)
        for i, row in enumerate(cells):
            for j, cell in enumerate(row):
                out[i, j] = _main_color(cell) if self.mode == "any" else \
                    Counter(cell.ravel().tolist()).most_common(1)[0][0]
        return out


# --- counting ------------------------------------------------------------
class CountPropagator(GridPropagator):
    """Output = a 1xN row (or Nx1 column) of `color`, where N counts objects, distinct colours or
    non-background pixels. color=-1 uses the grid's most common colour."""
    PARAMS = {"what": ["objects", "colors", "pixels"], "layout": ["row", "col"], "color": [-1] + _COLORS}

    def transform(self, arr):
        if self.what == "objects":
            n = len(find_objects(arr, 8, by_color=True))
        elif self.what == "colors":
            n = len(set(arr[arr != 0].tolist()))
        else:
            n = int((arr != 0).sum())
        if n == 0 or n > GRID_MAX:
            return None
        col = _main_color(arr) if self.color == -1 else self.color
        return np.full((1, n) if self.layout == "row" else (n, 1), col, dtype=int)


# --- colour operations ---------------------------------------------------
class InvertPropagator(GridPropagator):
    """Foreground becomes background and background becomes `color` (-1 = the grid's main colour)."""
    PARAMS = {"color": [-1] + _COLORS}

    def transform(self, arr):
        col = _main_color(arr) if self.color == -1 else self.color
        return np.where(arr == 0, col, 0) if col else None


class RecolorRankPropagator(GridPropagator):
    """Recolours the most / least frequent non-background colour."""
    PARAMS = {"rank": ["most", "least"], "new_color": _COLORS}

    def transform(self, arr):
        vals = arr[arr != 0].tolist()
        if not vals:
            return None
        counts = Counter(vals).most_common()
        target = counts[0][0] if self.rank == "most" else counts[-1][0]
        return np.where(arr == target, self.new_color, arr)


class ColorSwapPropagator(GridPropagator):
    """Swaps the two non-background colours (only when there are exactly two)."""
    PARAMS = {}

    def transform(self, arr):
        cols = sorted(set(arr[arr != 0].tolist()))
        if len(cols) != 2:
            return None
        a, b = cols
        return np.where(arr == a, b, np.where(arr == b, a, arr))


# --- cleaning and filling ------------------------------------------------
class DenoisePropagator(GridPropagator):
    """Removes single-colour components smaller than min_size."""
    PARAMS = {"min_size": [2, 3, 4], "connectivity": [8, 4]}

    def transform(self, arr):
        out = arr.copy()
        for obj in find_objects(arr, self.connectivity, by_color=True):
            if len(obj) < self.min_size:
                for p in obj:
                    out[p] = 0
        return out


class FillEnclosedPropagator(GridPropagator):
    """Fills every background cell that cannot reach the grid border (all holes) with fill_color."""
    PARAMS = {"fill_color": _COLORS}

    def transform(self, arr):
        h, w = arr.shape
        outside = np.zeros_like(arr, dtype=bool)
        queue = deque((r, c) for r in range(h) for c in range(w)
                      if (r in (0, h - 1) or c in (0, w - 1)) and arr[r, c] == 0)
        for p in queue:
            outside[p] = True
        while queue:
            r, c = queue.popleft()
            for dr, dc in DIR_4:
                p = (r + dr, c + dc)
                if _in_bounds(p, arr.shape) and arr[p] == 0 and not outside[p]:
                    outside[p] = True
                    queue.append(p)
        holes = (arr == 0) & ~outside
        return np.where(holes, self.fill_color, arr) if holes.any() else None


class FillBackgroundPropagator(GridPropagator):
    """Paints every background cell `color`."""
    PARAMS = {"color": _COLORS}

    def transform(self, arr):
        return np.where(arr == 0, self.color, arr)


# --- learned actions (fitted to the training pairs, not searched) --------
LOCAL_RULE_MIN_LOO = 0.75  # share of held-out changed cells a learned local rule must predict


class LocalRulePropagator(GridPropagator):
    """
    Cellular rule: each output cell is a function of the input cell's neighbourhood.
      feature='center' -> a pure colour map
      feature='cross'  -> cell + 4 neighbours
      feature='full'   -> the 3x3 neighbourhood
    Built with LocalRulePropagator.fit(train_pairs); neighbourhoods never seen in training keep their colour.
    """
    FEATURES = ["center", "cross", "full"]
    PARAMS = {}

    def __init__(self, feature: str = "center", table: Optional[Dict[tuple, int]] = None):
        self.feature = feature
        self.table = table or {}

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self  # learned, nothing to mutate

    @classmethod
    def all_params(cls):
        return []

    @staticmethod
    def _keys(arr: np.ndarray, feature: str) -> np.ndarray:
        p = np.pad(arr, 1, constant_values=-1)
        h, w = arr.shape
        if feature == "center":
            offs = [(0, 0)]
        elif feature == "cross":
            offs = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            offs = [(0, 0)] + [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
        return np.stack([p[1 + dr:1 + dr + h, 1 + dc:1 + dc + w] for dr, dc in offs], axis=-1)

    @classmethod
    def _fit_table(cls, pairs, feature) -> Optional[Dict[tuple, int]]:
        """Neighbourhood -> colour table that is consistent on every pair, or None."""
        table: Dict[tuple, int] = {}
        for inp, out in pairs:
            keys = cls._keys(inp, feature)
            for r in range(inp.shape[0]):
                for c in range(inp.shape[1]):
                    k = tuple(keys[r, c].tolist())
                    v = int(out[r, c])
                    if table.setdefault(k, v) != v:
                        return None
        return {k: v for k, v in table.items() if v != k[0]}  # keep only real changes

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["LocalRulePropagator"]:
        """
        Simplest consistent rule wins (generalises best). A rule must also pass a leave-one-out check:
        learned from all training pairs but one, it has to predict at least LOCAL_RULE_MIN_LOO of the
        changed cells of the held-out pair. Without this a big enough neighbourhood just memorises the
        training pairs (every neighbourhood seen once), and predicts nothing on a new grid.
        """
        if not pairs or any(i.shape != o.shape for i, o in pairs):
            return None
        for feature in cls.FEATURES:
            table = cls._fit_table(pairs, feature)
            if not table:
                continue
            if len(pairs) >= 2 and cls._loo_coverage(pairs, feature) < LOCAL_RULE_MIN_LOO:
                continue
            return cls(feature, table)
        return None

    @classmethod
    def _loo_coverage(cls, pairs, feature) -> float:
        hits = changes = 0
        for k in range(len(pairs)):
            sub = cls._fit_table(pairs[:k] + pairs[k + 1:], feature) or {}
            inp, out = pairs[k]
            keys = cls._keys(inp, feature)
            for r, c in np.argwhere(inp != out):
                changes += 1
                hits += sub.get(tuple(keys[r, c].tolist())) == int(out[r, c])
        return hits / changes if changes else 0.0

    def transform(self, arr):
        keys = self._keys(arr, self.feature)
        out = arr.copy()
        for r in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                v = self.table.get(tuple(keys[r, c].tolist()))
                if v is not None:
                    out[r, c] = v
        return out

    def __repr__(self):
        return f"LocalRule(feature='{self.feature}', {len(self.table)} learned cases)"


class TemplateStampPropagator(GridPropagator):
    """
    Every input pixel becomes a learned kr x kc template (one template per colour, or one shared shape
    painted in the pixel's colour). Built with TemplateStampPropagator.fit(train_pairs).
    """
    PARAMS = {}

    def __init__(self, kr: int = 1, kc: int = 1, templates: Optional[Dict[int, np.ndarray]] = None,
                 shared: Optional[np.ndarray] = None):
        self.kr, self.kc = kr, kc
        self.templates = templates or {}
        self.shared = shared  # boolean mask used for colours without their own template

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["TemplateStampPropagator"]:
        if not pairs:
            return None
        ratios = {(o.shape[0] / i.shape[0], o.shape[1] / i.shape[1]) for i, o in pairs}
        if len(ratios) != 1:
            return None
        kr, kc = next(iter(ratios))
        if kr != int(kr) or kc != int(kc) or (kr, kc) == (1, 1):
            return None
        kr, kc = int(kr), int(kc)
        templates: Dict[int, np.ndarray] = {}
        shared, shared_ok = None, True
        for inp, out in pairs:
            for i in range(inp.shape[0]):
                for j in range(inp.shape[1]):
                    col = int(inp[i, j])
                    block = out[i * kr:(i + 1) * kr, j * kc:(j + 1) * kc]
                    if col in templates and not np.array_equal(templates[col], block):
                        return None
                    templates[col] = block.copy()
                    if col != 0:
                        mask = block == col
                        if not np.all((block == col) | (block == 0)):
                            shared_ok = False
                        elif shared is None:
                            shared = mask
                        elif not np.array_equal(shared, mask):
                            shared_ok = False
        return cls(kr, kc, templates, shared if shared_ok else None)

    def transform(self, arr):
        out = np.zeros((arr.shape[0] * self.kr, arr.shape[1] * self.kc), dtype=int)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                col = int(arr[i, j])
                if col in self.templates:
                    block = self.templates[col]
                elif col != 0 and self.shared is not None:
                    block = np.where(self.shared, col, 0)
                else:
                    return None  # colour never seen in training
                out[i * self.kr:(i + 1) * self.kr, j * self.kc:(j + 1) * self.kc] = block
        return out

    def __repr__(self):
        return f"TemplateStamp({self.kr}x{self.kc}, {len(self.templates)} colours)"


class PixelStampPropagator(GridPropagator):
    """
    Every pixel of a colour stamps a fixed pattern around itself onto the background, e.g.
    'each 2 gets 4 on its diagonals, each 1 gets 7 on its sides' (ARC task 0ca9ddb6).
    Learned with PixelStampPropagator.fit(train_pairs): for each colour, an offset is part of its
    stamp if in every training example where that offset lands on background, it becomes the same
    colour. Unlike LocalRule it ignores what else is nearby, so it still works next to other objects
    and at the grid edge. Colours never seen in training stamp nothing.
    """
    PARAMS = {}
    RADII = [1, 2]

    def __init__(self, radius: int = 1, stamps: Optional[Dict[int, Dict[Tuple[int, int], int]]] = None,
                 generic: Optional[Dict[Tuple[int, int], int]] = None):
        self.radius = radius
        self.stamps = stamps or {}
        self.generic = generic or {}  # one stamp for every colour (also colours never seen in training)

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @staticmethod
    def _learn(pairs, radius) -> Dict[int, Dict[Tuple[int, int], int]]:
        seen: Dict[int, Dict[Tuple[int, int], set]] = {}
        for inp, out in pairs:
            for r, c in np.argwhere(inp != 0):
                col = int(inp[r, c])
                for dr in range(-radius, radius + 1):
                    for dc in range(-radius, radius + 1):
                        p = (int(r) + dr, int(c) + dc)
                        if (dr, dc) != (0, 0) and _in_bounds(p, inp.shape) and inp[p] == 0:
                            seen.setdefault(col, {}).setdefault((dr, dc), set()).add(int(out[p]))
        stamps = {col: {off: next(iter(vals)) for off, vals in offs.items() if len(vals) == 1 and 0 not in vals}
                  for col, offs in seen.items()}
        return {col: s for col, s in stamps.items() if s}

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["PixelStampPropagator"]:
        """
        Smallest radius whose stamps reproduce every training pair exactly. Like LocalRule it must also
        pass leave-one-out: stamps learned without one training pair must predict at least
        LOCAL_RULE_MIN_LOO of that pair's changed cells (rejects e.g. a stamp per colour when every
        training pair uses a different colour, which says nothing about a new colour in the test).
        """
        if not pairs or any(i.shape != o.shape for i, o in pairs):
            return None
        # the input pixels themselves must not change (only background gets painted)
        if any(np.any((i != 0) & (i != o)) for i, o in pairs):
            return None
        for radius in cls.RADII:
            # first: the same stamp around every colour (generalises to colours not seen in training)
            pooled = cls._learn([(np.where(i != 0, 1, 0), o) for i, o in pairs], radius).get(1)
            if pooled:
                prop = cls(radius, {}, pooled)
                if all(np.array_equal(prop.transform(i), o) for i, o in pairs):
                    return prop
            stamps = cls._learn(pairs, radius)
            if not stamps:
                continue
            prop = cls(radius, stamps)
            if not all(np.array_equal(prop.transform(i), o) for i, o in pairs):
                continue
            if len(pairs) >= 2:
                hits = changes = 0
                for k in range(len(pairs)):
                    sub = cls(radius, cls._learn(pairs[:k] + pairs[k + 1:], radius))
                    inp, out = pairs[k]
                    pred = sub.transform(inp)
                    changed = inp != out
                    changes += int(changed.sum())
                    hits += int((changed & (pred == out)).sum())
                if not changes or hits / changes < LOCAL_RULE_MIN_LOO:
                    continue
            return prop
        return None

    def transform(self, arr):
        out = arr.copy()
        for r, c in np.argwhere(arr != 0):
            for (dr, dc), v in self.stamps.get(int(arr[r, c]), self.generic).items():
                p = (int(r) + dr, int(c) + dc)
                if _in_bounds(p, arr.shape) and arr[p] == 0:
                    out[p] = v
        return out

    def __repr__(self):
        if self.generic and not self.stamps:
            return f"PixelStamp(radius={self.radius}, every colour -> {len(self.generic)} cells)"
        desc = "; ".join(f"colour {col} -> {len(s)} cells" for col, s in sorted(self.stamps.items()))
        return f"PixelStamp(radius={self.radius}, {desc})"


class ObjectRoleRewritePropagator(GridPropagator):
    """
    Learned rewrite of each object into a bigger pattern around it, with colours abstracted into
    roles: inside an object, role 0 is its most common colour, role 1 the next, ... For every
    object shape seen in training (shape + roles), the output window around it (its bounding box
    grown by `radius`) is learned in terms of those roles, so it carries over to new colours.
    E.g. a plus of A around B grows into a 5x5 star of A and B, whatever A and B are.
    Built with ObjectRoleRewritePropagator.fit(train_pairs); shapes never seen: not applicable.
    """
    PARAMS = {}
    RADII = [0, 1, 2, 3]

    def __init__(self, radius: int = 1, table: Optional[Dict[Any, Dict[Tuple[int, int], Any]]] = None):
        self.radius = radius
        self.table = table or {}

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @staticmethod
    def _key(arr, obj):
        counts = Counter(int(arr[p]) for p in obj)
        r0 = min(r for r, _ in obj); c0 = min(c for _, c in obj)
        first = {}
        for r, c in sorted(obj):
            first.setdefault(int(arr[r, c]), (r, c))
        order = sorted(counts, key=lambda col: (-counts[col], first[col]))
        role = {col: k for k, col in enumerate(order)}
        key = frozenset((r - r0, c - c0, role[int(arr[r, c])]) for r, c in obj)
        return key, role, order, (r0, c0)

    @classmethod
    def _learn(cls, pairs, radius):
        table: Dict[Any, Dict[Tuple[int, int], Any]] = {}
        for inp, out in pairs:
            for obj in find_objects(inp, 8, by_color=False):
                key, role, _, (r0, c0) = cls._key(inp, obj)
                pattern = table.setdefault(key, {})
                r1 = max(r for r, _ in obj); c1 = max(c for _, c in obj)
                for r in range(r0 - radius, r1 + radius + 1):
                    for c in range(c0 - radius, c1 + radius + 1):
                        if not _in_bounds((r, c), out.shape):
                            continue
                        v = int(out[r, c])
                        val = ("role", role[v]) if v in role else ("lit", v)
                        if pattern.setdefault((r - r0, c - c0), val) != val:
                            return None
        return table

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["ObjectRoleRewritePropagator"]:
        if not pairs or any(i.shape != o.shape for i, o in pairs):
            return None
        for radius in cls.RADII:  # smallest window that reproduces every training output
            table = cls._learn(pairs, radius)
            if table is None:
                continue
            prop = cls(radius, table)
            if all(np.array_equal(prop.transform(i), o) for i, o in pairs):
                # a rewrite that changes nothing is not a rule
                if any(not np.array_equal(i, o) for i, o in pairs) and cls._generalises(pairs, radius):
                    return prop
        return None

    @classmethod
    def _generalises(cls, pairs, radius) -> bool:
        """Leave-one-out: learned without one training pair, the rewrite must predict at least
        LOCAL_RULE_MIN_LOO of that pair's changed cells. Otherwise it only memorised each pair's shapes."""
        if len(pairs) < 2:
            return False
        hits = changes = 0
        for k in range(len(pairs)):
            sub_table = cls._learn(pairs[:k] + pairs[k + 1:], radius)
            inp, out = pairs[k]
            changed = inp != out
            changes += int(changed.sum())
            if sub_table is None:
                continue
            sub = cls(radius, sub_table)
            out_k = inp.copy()
            for obj in find_objects(inp, 8, by_color=False):  # apply only the shapes it knows
                key, _, order, (r0, c0) = cls._key(inp, obj)
                pattern = sub.table.get(key)
                if pattern is None:
                    continue
                for (dr, dc), (kind, v) in pattern.items():
                    p = (r0 + dr, c0 + dc)
                    if _in_bounds(p, inp.shape) and (kind == "lit" or v < len(order)):
                        out_k[p] = order[v] if kind == "role" else v
            hits += int((changed & (out_k == out)).sum())
        return changes > 0 and hits / changes >= LOCAL_RULE_MIN_LOO

    def transform(self, arr):
        out = arr.copy()
        for obj in find_objects(arr, 8, by_color=False):
            key, _, order, (r0, c0) = self._key(arr, obj)
            pattern = self.table.get(key)
            if pattern is None:
                return None
            for (dr, dc), (kind, v) in pattern.items():
                p = (r0 + dr, c0 + dc)
                if not _in_bounds(p, arr.shape):
                    continue
                if kind == "role":
                    if v >= len(order):
                        return None
                    out[p] = order[v]
                else:
                    out[p] = v
        return out

    def __repr__(self):
        return f"ObjectRoleRewrite(radius={self.radius}, {len(self.table)} shapes)"


def _piece(cells):
    """Offsets of a piece, shifted so its first cell in reading order is (0, 0)."""
    cells = sorted(cells)
    r0, c0 = cells[0]
    return [(r - r0, c - c0) for r, c in cells]


TILE_KINDS: Dict[str, List[List[Tuple[int, int]]]] = {
    "square2": [_piece([(0, 0), (0, 1), (1, 0), (1, 1)])],
    "square3": [_piece([(r, c) for r in range(3) for c in range(3)])],
    "bar4": [_piece([(0, c) for c in range(4)]), _piece([(r, 0) for r in range(4)])],
    "bar3": [_piece([(0, c) for c in range(3)]), _piece([(r, 0) for r in range(3)])],
    "bar2": [_piece([(0, 0), (0, 1)]), _piece([(0, 0), (1, 0)])],
}
TILE_SEARCH_LIMIT = 50000  # backtracking steps per tiling before giving up


class ExactCoverTilingPropagator(GridPropagator):
    """
    Every cell of region_color is covered exactly once by pieces (2x2 squares, straight bars ...), and
    each kind of piece gets its own colour: e.g. grey shapes tiled by 2x2 squares (8) and 3-long bars (2).
    Learned with ExactCoverTilingPropagator.fit: it finds the smallest set of piece kinds and the colour of
    each that explain all training outputs, and an order of trying pieces under which the plain search
    (not looking at the outputs) reproduces every training output. No tiling: not applicable.
    """
    PARAMS = {}

    def __init__(self, region_color: int = 5, order: Tuple[str, ...] = (), colors: Optional[Dict[str, int]] = None):
        self.region_color = region_color
        self.order = order
        self.colors = colors or {}

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @staticmethod
    def _tile(cells: set, order, guide: Optional[np.ndarray] = None, colors=None):
        """Backtracking exact cover. With guide (a training output), every piece must be one colour
        and each kind must keep one colour. Returns [(kind, cells)] or None."""
        steps = [0]
        colors = dict(colors or {})
        placed = []

        def rec(remaining):
            if not remaining:
                return True
            steps[0] += 1
            if steps[0] > TILE_SEARCH_LIMIT:
                return False
            r, c = min(remaining)
            for kind in order:
                for offs in TILE_KINDS[kind]:
                    piece = [(r + dr, c + dc) for dr, dc in offs]
                    if not all(p in remaining for p in piece):
                        continue
                    if guide is not None:
                        vals = {int(guide[p]) for p in piece}
                        if len(vals) != 1:
                            continue
                        v = vals.pop()
                        if colors.get(kind, v) != v or (kind not in colors and v in colors.values()):
                            continue
                        new_kind = kind not in colors
                        colors[kind] = v
                    placed.append((kind, piece))
                    if rec(remaining - set(piece)):
                        return True
                    placed.pop()
                    if guide is not None and new_kind:
                        del colors[kind]
            return False

        ok = rec(frozenset(cells))
        return (placed, colors) if ok else None

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["ExactCoverTilingPropagator"]:
        if not pairs or any(i.shape != o.shape for i, o in pairs):
            return None
        changed_from = {int(i[p]) for i, o in pairs for p in map(tuple, np.argwhere(i != o))}
        if len(changed_from) != 1:
            return None
        region = changed_from.pop()
        if region == 0 or any(np.any((i == region) & (i == o)) for i, o in pairs):
            return None  # every region cell must be recoloured
        kinds = list(TILE_KINDS)
        for size in (1, 2, 3):
            for subset in itertools.combinations(kinds, size):
                colors: Dict[str, int] = {}
                ok = True
                for inp, out in pairs:
                    cells = {tuple(map(int, p)) for p in np.argwhere(inp == region)}
                    res = cls._tile(cells, subset, guide=out, colors=colors)
                    if res is None:
                        ok = False
                        break
                    colors = res[1]
                if not ok or set(colors) != set(subset):
                    continue
                for order in itertools.permutations(subset):
                    prop = cls(region, order, colors)
                    if all(np.array_equal(prop.transform(i), o) for i, o in pairs):
                        return prop
        return None

    def transform(self, arr):
        if not self.order:
            return None
        cells = {tuple(map(int, p)) for p in np.argwhere(arr == self.region_color)}
        if not cells:
            return None
        res = self._tile(cells, self.order)
        if res is None:
            return None
        out = arr.copy()
        for kind, piece in res[0]:
            for p in piece:
                out[p] = self.colors[kind]
        return out

    def __repr__(self):
        kinds = ", ".join(f"{k}->{self.colors[k]}" for k in self.order)
        return f"ExactCoverTiling(region={self.region_color}, {kinds})"


class ColorLinesPropagator(GridPropagator):
    """
    Every pixel becomes a full line across the grid, and the direction depends on its colour
    (learned): 'row', 'col', 'both' (a cross) or 'none' (stays a pixel). Where lines cross, the colour
    drawn last wins; the drawing order is learned too. E.g. ARC: 2s become vertical lines, 1s and 3s
    horizontal lines on top. Built with ColorLinesPropagator.fit; colours never seen: not applicable.
    """
    PARAMS = {}
    DIRS = ("row", "col", "both", "none")

    def __init__(self, dirs: Optional[Dict[int, str]] = None, order: Tuple[int, ...] = ()):
        self.dirs = dirs or {}
        self.order = order

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["ColorLinesPropagator"]:
        if not pairs or any(i.shape != o.shape for i, o in pairs):
            return None
        colors = sorted({int(v) for i, _ in pairs for v in i[i != 0].tolist()})
        if not colors or len(colors) > 5:
            return None
        # direction per colour: the one under which its lines are mostly that colour in the outputs
        dirs: Dict[int, str] = {}
        for col in colors:
            row_hits = col_hits = total = 0
            for inp, out in pairs:
                for r, c in np.argwhere(inp == col):
                    total += 1
                    row_hits += np.mean(out[r, :] == col) > 0.5
                    col_hits += np.mean(out[:, c] == col) > 0.5
            dirs[col] = ("both" if row_hits == total and col_hits == total else
                         "row" if row_hits == total else "col" if col_hits == total else "none")
        if all(d == "none" for d in dirs.values()):
            return None
        for order in itertools.permutations(colors):
            prop = cls(dirs, order)
            if all(np.array_equal(prop.transform(i), o) for i, o in pairs):
                return prop
        return None

    def transform(self, arr):
        present = {int(v) for v in arr[arr != 0].tolist()}
        if not present or not present <= set(self.dirs):
            return None
        out = np.zeros_like(arr)
        for col in self.order:
            for r, c in np.argwhere(arr == col):
                d = self.dirs[col]
                if d in ("row", "both"):
                    out[r, :] = col
                if d in ("col", "both"):
                    out[:, c] = col
                if d == "none":
                    out[r, c] = col
        return out

    def __repr__(self):
        desc = ", ".join(f"{c}->{self.dirs[c]}" for c in self.order)
        return f"ColorLines({desc})"


def _count_features():
    """(name, function) pairs, simplest first, each counting something in a grid."""
    feats = []
    for col in range(1, 10):
        feats.append((f"objects of colour {col}", lambda a, col=col: len(find_objects(np.where(a == col, col, 0), 8))))
        feats.append((f"objects of colour {col} bigger than one pixel",
                      lambda a, col=col: sum(len(o) > 1 for o in find_objects(np.where(a == col, col, 0), 8))))
        feats.append((f"single pixels of colour {col}",
                      lambda a, col=col: sum(len(o) == 1 for o in find_objects(np.where(a == col, col, 0), 8))))
        feats.append((f"pixels of colour {col}", lambda a, col=col: int((a == col).sum())))
    feats.append(("objects", lambda a: len(find_objects(a, 8, by_color=True))))
    feats.append(("colours", lambda a: len(set(a[a != 0].tolist()))))
    return feats


class KeyedTemplateStampPropagator(GridPropagator):
    """
    Templates are objects holding exactly one pixel of a 'key' colour (all their other cells are
    another colour). Every lone pixel of a key colour gets that key's template stamped around it,
    after a rotation/mirror that is learned per key colour from the training pairs (e.g. templates
    keyed by 2 are copied mirrored, those keyed by 3 unchanged). Built with KeyedTemplateStampPropagator.fit.
    """
    PARAMS = {}

    def __init__(self, transforms: Optional[Dict[int, int]] = None):
        self.transforms = transforms or {}

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @staticmethod
    def _parse(arr):
        """{key colour: template cells relative to the key pixel}, [(lone pixel, colour)]; None if unclear."""
        templates, lone = {}, []
        for comp in _components(arr, background=0, connectivity=8):
            if len(comp) == 1:
                lone.append((comp[0], int(arr[comp[0]])))
                continue
            cnt = Counter(int(arr[p]) for p in comp)
            keys = [k for k, v in cnt.items() if v == 1]
            if len(keys) != 1 or len(cnt) != 2:
                continue
            k = keys[0]
            kr, kc = next(p for p in comp if arr[p] == k)
            if k in templates:
                return None
            templates[k] = {(r - kr, c - kc): int(arr[r, c]) for r, c in comp if (r, c) != (kr, kc)}
        lone = [(p, k) for p, k in lone if k in templates]
        return templates, lone

    @staticmethod
    def _stamp(arr, templates, lone, transforms):
        h, w = arr.shape
        out = arr.copy()
        for (r, c), k in lone:
            t = _DIHEDRAL[transforms[k]]
            for (dr, dc), col in templates[k].items():
                tr, tc = t(dr, dc)
                rr, cc = r + tr, c + tc
                if 0 <= rr < h and 0 <= cc < w:
                    out[rr, cc] = col
        return out

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["KeyedTemplateStampPropagator"]:
        allowed: Dict[int, set] = {}
        parsed = []
        for inp, out in pairs:
            if inp.shape != out.shape:
                return None
            p = cls._parse(inp)
            if p is None or not p[1]:
                return None
            templates, lone = p
            parsed.append((inp, out, templates, lone))
            h, w = inp.shape
            for (r, c), k in lone:
                ok = set()
                for i, t in enumerate(_DIHEDRAL):
                    cells = [((r + t(dr, dc)[0], c + t(dr, dc)[1]), col) for (dr, dc), col in templates[k].items()]
                    if all(0 <= rr < h and 0 <= cc < w and out[rr, cc] == col for (rr, cc), col in cells
                           if 0 <= rr < h and 0 <= cc < w):
                        ok.add(i)
                allowed[k] = allowed.get(k, ok) & ok
        transforms = {}
        for k, ok in allowed.items():
            if not ok:
                return None
            transforms[k] = min(ok)  # identity first, then turns, then mirrors
        for inp, out, templates, lone in parsed:
            if not np.array_equal(cls._stamp(inp, templates, lone, transforms), out):
                return None
        return cls(transforms)

    def transform(self, arr):
        p = self._parse(arr)
        if p is None or not p[1]:
            return None
        templates, lone = p
        if any(k not in self.transforms for _, k in lone):
            return None
        return self._stamp(arr, templates, lone, self.transforms)

    def __repr__(self):
        names = ["same", "rot90", "rot180", "rot270", "mirror-lr", "mirror-ud", "transpose", "anti-transpose"]
        return "KeyedTemplateStamp(" + ", ".join(f"key {k}: {names[i]}" for k, i in sorted(self.transforms.items())) + ")"


class ShapeToOutputPropagator(GridPropagator):
    """
    The output depends only on the input's shape (which cells are non-background), not on its
    colours: a lookup table shape -> output learned from the training pairs. An input whose shape
    was never seen is not applicable. Fit requires the same shape to appear more than once (in
    different colours or pairs) so a pure memorisation of distinct inputs is rejected.
    Built with ShapeToOutputPropagator.fit.
    """
    PARAMS = {}

    def __init__(self, table: Optional[Dict[Tuple, np.ndarray]] = None):
        self.table = table or {}

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @staticmethod
    def _key(arr):
        return (arr.shape, tuple((arr != 0).ravel().tolist()))

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["ShapeToOutputPropagator"]:
        if len(pairs) < 3:
            return None
        table, colours = {}, {}
        for inp, out in pairs:
            if out.size > 9:
                return None  # meant for small answers (codes, counts), not whole pictures
            k = cls._key(inp)
            if k in table and not np.array_equal(table[k], out):
                return None
            table[k] = out
            colours.setdefault(k, set()).add(tuple(sorted(set(inp[inp != 0].tolist()))))
        distinct_outs = {o.tobytes() + bytes(o.shape) for o in table.values()}
        if len(table) == len(pairs) or len(distinct_outs) < 2:
            return None
        if not any(len(c) > 1 for c in colours.values()):
            return None  # no evidence that colour is irrelevant
        return cls(table)

    def transform(self, arr):
        out = self.table.get(self._key(arr))
        return None if out is None else out.copy()

    def __repr__(self):
        return f"ShapeToOutput({len(self.table)} shapes)"


class CellPositionFillPropagator(GridPropagator):
    """
    The grid is split into cells by separator lines (cells may differ in size). Each cell position
    (row i, column j of the cell grid) has a fixed fill colour learned from the training pairs, or
    is left unchanged. E.g. a 3x3 layout whose plus-shaped cells become 2/4/6/3/1 and corners stay.
    Built with CellPositionFillPropagator.fit.
    """
    PARAMS = {}

    def __init__(self, dims: Tuple[int, int] = (1, 1), fills: Optional[Dict[Tuple[int, int], int]] = None):
        self.dims = dims
        self.fills = fills or {}

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["CellPositionFillPropagator"]:
        dims, fills, kept = None, {}, set()
        for inp, out in pairs:
            if inp.shape != out.shape:
                return None
            layout = cell_layout(inp, equal=False)
            if layout is None:
                return None
            _, rsegs, csegs = layout
            d = (len(rsegs), len(csegs))
            if dims is None:
                dims = d
            elif d != dims:
                return None
            mask = np.zeros(inp.shape, dtype=bool)
            for i, (a, b) in enumerate(rsegs):
                for j, (c, e) in enumerate(csegs):
                    mask[a:b, c:e] = True
                    ic, oc = inp[a:b, c:e], out[a:b, c:e]
                    if np.array_equal(ic, oc):
                        kept.add((i, j))
                        continue
                    if not np.all(oc == oc[0, 0]):
                        return None
                    k = int(oc[0, 0])
                    if fills.setdefault((i, j), k) != k:
                        return None
            if not np.array_equal(inp[~mask], out[~mask]):
                return None  # separators must stay as they are
        if not fills or kept & set(fills):
            return None  # a position that is sometimes filled and sometimes kept is not a fixed rule
        return cls(dims, fills)

    def transform(self, arr):
        layout = cell_layout(arr, equal=False)
        if layout is None:
            return None
        _, rsegs, csegs = layout
        if (len(rsegs), len(csegs)) != self.dims:
            return None
        out = arr.copy()
        for (i, j), k in self.fills.items():
            a, b = rsegs[i]
            c, e = csegs[j]
            out[a:b, c:e] = k
        return out

    def __repr__(self):
        cells = ", ".join(f"{p}->{k}" for p, k in sorted(self.fills.items()))
        return f"CellPositionFill({self.dims[0]}x{self.dims[1]} cells: {cells})"


class CountToBarPropagator(GridPropagator):
    """
    Output = a fixed-size bar (one row or one column) whose first N cells are bar_color, where N is a
    count over the input, learned from the training pairs: e.g. 'blue objects bigger than one pixel'.
    The simplest count that matches every training bar wins. Built with CountToBarPropagator.fit.
    """
    PARAMS = {}

    def __init__(self, shape: Tuple[int, int] = (1, 1), bar_color: int = 1, feature: str = ""):
        self.shape = shape
        self.bar_color = bar_color
        self.feature = feature

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["CountToBarPropagator"]:
        if len(pairs) < 2 or len({o.shape for _, o in pairs}) != 1:
            return None
        shape = pairs[0][1].shape
        if min(shape) != 1:
            return None
        counts, colors = [], set()
        for _, out in pairs:
            flat = out.ravel()
            n = int((flat != 0).sum())
            if n and not np.all(flat[:n] == flat[0]) or np.any(flat[n:] != 0):
                return None  # not a bar filled from the start
            counts.append(n)
            if n:
                colors.add(int(flat[0]))
        if len(colors) != 1 or len(set(counts)) < 2:
            return None  # one colour, and the count must actually vary
        for name, f in _count_features():
            if all(f(i) == n for (i, _), n in zip(pairs, counts)):
                return cls(shape, colors.pop(), name)
        return None

    def transform(self, arr):
        f = dict(_count_features()).get(self.feature)
        if f is None:
            return None
        n = f(arr)
        size = self.shape[0] * self.shape[1]
        if n > size:
            return None
        flat = np.zeros(size, dtype=int)
        flat[:n] = self.bar_color
        return flat.reshape(self.shape)

    def __repr__(self):
        return f"CountToBar({self.shape[0]}x{self.shape[1]}, colour {self.bar_color}, count={self.feature!r})"


class FixedTemplateByRolesPropagator(GridPropagator):
    """
    Every output is the same picture, only in different colours: colour roles come from the input
    (role 0 = the first non-background colour in reading order, role 1 the next, ...). The picture
    is learned from the training pairs with FixedTemplateByRolesPropagator.fit; it needs at least two
    pairs that agree, so a single example is never just copied.
    """
    PARAMS = {}

    def __init__(self, template: Optional[List[List[Any]]] = None):
        self.template = template

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @staticmethod
    def _roles(arr):
        order = []
        for v in arr.ravel().tolist():
            if v != 0 and v not in order:
                order.append(int(v))
        return order

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["FixedTemplateByRolesPropagator"]:
        if len(pairs) < 2 or len({o.shape for _, o in pairs}) != 1:
            return None
        template = None
        for inp, out in pairs:
            role = {c: k for k, c in enumerate(cls._roles(inp))}
            t = [[("role", role[int(v)]) if int(v) in role else ("lit", int(v)) for v in row] for row in out.tolist()]
            if template is None:
                template = t
            elif t != template:
                return None
        if not any(kind == "role" for row in template for kind, _ in row):
            return None  # a constant picture is not a rule
        return cls(template)

    def transform(self, arr):
        if self.template is None:
            return None
        order = self._roles(arr)
        out = np.zeros((len(self.template), len(self.template[0])), dtype=int)
        for i, row in enumerate(self.template):
            for j, (kind, v) in enumerate(row):
                if kind == "role":
                    if v >= len(order):
                        return None
                    out[i, j] = order[v]
                else:
                    out[i, j] = v
        return out

    def __repr__(self):
        h, w = (len(self.template), len(self.template[0])) if self.template else (0, 0)
        return f"FixedTemplateByRoles({h}x{w})"


class RecolorBySizeRankPropagator(GridPropagator):
    """
    Every object (same-colour, 8-connected) is recoloured according to its size rank: e.g. the biggest
    becomes 1, the second 2, ... (ARC task 08ed6ac7). The rank -> colour table is learned with
    RecolorBySizeRankPropagator.fit(train_pairs); order='desc' ranks biggest first, 'asc' smallest
    first. Objects of equal size share a rank. Not applicable if the test has more ranks than seen.
    """
    PARAMS = {}

    def __init__(self, order: str = "desc", table: Optional[Dict[int, int]] = None):
        self.order = order
        self.table = table or {}

    @classmethod
    def random_init(cls):
        return cls()

    def mutate_params(self):
        return self

    @classmethod
    def all_params(cls):
        return []

    @staticmethod
    def _ranked(arr: np.ndarray, order: str):
        objs = find_objects(arr, 8, by_color=True)
        sizes = sorted({len(o) for o in objs}, reverse=(order == "desc"))
        rank_of = {s: k for k, s in enumerate(sizes)}
        return [(rank_of[len(o)], o) for o in objs]

    @classmethod
    def fit(cls, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional["RecolorBySizeRankPropagator"]:
        if not pairs or any(i.shape != o.shape for i, o in pairs):
            return None
        if any(np.any((i == 0) != (o == 0)) for i, o in pairs):
            return None  # only recolouring, no pixels added or removed
        for order in ("desc", "asc"):
            table: Dict[int, int] = {}
            ok = True
            for inp, out in pairs:
                for rank, obj in cls._ranked(inp, order):
                    cols = {int(out[p]) for p in obj}
                    if len(cols) != 1 or table.setdefault(rank, next(iter(cols))) != next(iter(cols)):
                        ok = False
                        break
                if not ok:
                    break
            if ok and len(set(table.values())) > 1:  # a single colour for every rank is just a recolour
                return cls(order, table)
        return None

    def transform(self, arr):
        out = arr.copy()
        for rank, obj in self._ranked(arr, self.order):
            if rank not in self.table:
                return None
            for p in obj:
                out[p] = self.table[rank]
        return out

    def __repr__(self):
        return f"RecolorBySizeRank(order='{self.order}', {len(self.table)} ranks)"


GRID_PROPAGATORS = [
    GridRotatePropagator, GridFlipPropagator, GridTilePropagator, GridExtendPeriodicPropagator,
    GridPeriodicRepairPropagator, GridSymmetryRepairPropagator, GridObjectShearPropagator, GridRepeatTemplatePropagator,
    GridLegendStampPropagator, GridChainPiecesPropagator, GridAssembleAtAnchorPropagator,
    GridRepeatLinesPropagator, GridCropInsideFramePropagator,
    GridFitShapeToMarkersPropagator, GridRayToBlockPropagator,
    GridSelectRegionPropagator, GridSymmetrizeContentPropagator,
    GridAttractToLinesPropagator, GridCompleteSymmetryPropagator,
    GridAlignToAnchorPropagator, GridGravityPropagator,
    GridCornerRaysPropagator, GridTakePartPropagator,
    GridRecolorByNearestLinePropagator, GridFillSpansPropagator,
    GridCrossDiagonalPairPropagator, GridMarkerIntersectionsPropagator, GridPixelCrossLinesPropagator, GridFitIntoHolesPropagator, GridConnectedCheckPropagator, GridArrowRayPropagator, GridConnectPairsPropagator, GridUniformLinesPropagator, GridCellExtremeFillPropagator, GridShiftPropagator, GridSpiralPropagator, GridMeetMiddlePropagator, GridMirrorAtMarkerPropagator, GridOpenLinesPropagator, GridSnakePathPropagator, GridTakeSlicePropagator, GridUniquePixelRingPropagator, GridPaintSilhouettesPropagator, GridRecolorInBoxPropagator, GridCellLegendStampPropagator, GridStampOnMarkersPropagator, GridRecolorInGroupBoxesPropagator, GridDecorateCopiesPropagator, GridFillObjectBoxesPropagator, GridZigzagFromEdgePropagator, GridWallFloorDiagonalPropagator, GridPunchBarsPropagator, GridCropInsideCornersPropagator, GridCropBarsPropagator, GridGravityToBandPropagator,    GridKronSelfPropagator,
    GridConcatPropagator, GridUpscalePropagator, GridDownscalePropagator, GridCropToContentPropagator,
    SelectObjectPropagator, SplitBooleanPropagator, OverlayPartsPropagator, SelectCellPropagator,
    CellTemplatePropagator, GridCellConnectPropagator, CellKeyMapPropagator, CellsToPixelsPropagator, CountPropagator, InvertPropagator, RecolorRankPropagator,
    ColorSwapPropagator, DenoisePropagator, FillEnclosedPropagator, FillBackgroundPropagator,
]
# PixelStamp comes before LocalRule: when both explain the training pairs, the stamp generalises better
LEARNED_GRID_PROPAGATORS = [PixelStampPropagator, RecolorBySizeRankPropagator, LocalRulePropagator,
                            TemplateStampPropagator, ObjectRoleRewritePropagator,
                            FixedTemplateByRolesPropagator, ExactCoverTilingPropagator,
                            ColorLinesPropagator, CountToBarPropagator,
                            CellPositionFillPropagator, ShapeToOutputPropagator,
                            KeyedTemplateStampPropagator]
_COLOR_PARAMS = {"color", "new_color", "fill_color"}


class WholeGridSolver:
    """
    Searches programs of whole-grid propagators that turn every training input into its output exactly.
    Depth 1 is exhaustive; deeper programs grow from the best `beam_width` partial programs.
    Colour parameters are limited to colours that appear in the training outputs.
    """
    def __init__(self, max_length: int = 2, beam_width: int = 30, shape_slots: int = 10):
        self.shape_slots = shape_slots
        self.max_length = max_length
        self.beam_width = beam_width

    @staticmethod
    def run(genome: List[EA_Propagator], grid: np.ndarray) -> np.ndarray:
        ent = make_grid_entity(grid)
        for prop in genome:
            ent = prop.apply(ent, grid=grid)
        return grid_entity_to_array(ent)

    def score(self, genome, pairs) -> float:
        total = 0.0
        for inp, out in pairs:
            pred = self.run(genome, inp)
            if pred.shape == out.shape:
                total += float(np.mean(pred == out))
        return total / len(pairs)

    def shape_score(self, genome, pairs) -> float:
        """For partial programs that change the size: 0 unless every prediction's shape divides the
        target's shape (and differs from it on at least one pair); then the pixel accuracy of the
        prediction tiled up to the target size. Keeps e.g. 'crop' alive so 'then tile' can follow."""
        total, differs = 0.0, False
        for inp, out in pairs:
            pred = self.run(genome, inp)
            ph, pw = pred.shape
            oh, ow = out.shape
            if ph == 0 or pw == 0 or oh % ph or ow % pw:
                return 0.0
            differs |= pred.shape != out.shape
            total += float(np.mean(np.tile(pred, (oh // ph, ow // pw)) == out))
        return total / len(pairs) if differs else 0.0

    def candidate_steps(self, pairs) -> List[EA_Propagator]:
        out_colors = set().union(*(set(o[o != 0].tolist()) for _, o in pairs))
        steps = []
        for cls in GRID_PROPAGATORS:
            for p in cls.all_params():
                if any(getattr(p, n) not in out_colors and getattr(p, n) != -1
                       for n in _COLOR_PARAMS if n in p.PARAMS):
                    continue
                steps.append(p)
        for cls in LEARNED_GRID_PROPAGATORS:
            learned = cls.fit(pairs)
            if learned is not None:
                steps.append(learned)
        return steps

    def learned_after(self, prefix, pairs) -> List[EA_Propagator]:
        mids = [(self.run(prefix, i), o) for i, o in pairs]
        found = []
        for cls in LEARNED_GRID_PROPAGATORS:
            learned = cls.fit(mids)
            if learned is not None:
                found.append(learned)
        return found

    @staticmethod
    def applies(genome: List[EA_Propagator], grid: np.ndarray) -> bool:
        """False if some step of the genome is not applicable to this grid."""
        ent = make_grid_entity(grid)
        for prop in genome:
            ent = prop.apply(ent, grid=grid)
            if getattr(ent, "not_applicable", False):
                return False
        return True

    def solve(self, pairs: List[Tuple[np.ndarray, np.ndarray]],
              test_inputs: Optional[List[np.ndarray]] = None) -> Optional[List[EA_Propagator]]:
        """test_inputs (inputs only, never outputs): a rule that fits the training pairs but cannot be
        applied to a test input is skipped, and the search goes on to the next rule that fits."""
        if not pairs:
            return None
        ok_on_tests = lambda g: all(self.applies(g, t) for t in (test_inputs or []))
        steps = self.candidate_steps(pairs)
        beam = [[]]
        for _ in range(self.max_length):
            scored = []
            for prefix in beam:
                # learned steps fitted on what the partial program produces (e.g. tile, then stamp)
                extra = self.learned_after(prefix, pairs) if prefix else []
                for step in steps + extra:
                    genome = prefix + [step]
                    s = self.score(genome, pairs)
                    if s == 1.0 and ok_on_tests(genome):
                        return genome
                    scored.append((s, genome))
            scored.sort(key=lambda x: -x[0])
            beam = [g for s, g in scored[:self.beam_width] if s > 0]
            # a few extra slots for size-changing partial programs that score 0 on plain pixels
            in_beam = {id(g) for g in beam}
            resized = [(self.shape_score(g, pairs), g) for s, g in scored if s == 0 and id(g) not in in_beam]
            resized = sorted((x for x in resized if x[0] > 0), key=lambda x: -x[0])
            beam += [g for _, g in resized[:self.shape_slots]]
            if not beam:
                break
        return None


# ==========================================
# 4. MAIN EXECUTION: TRAIN -> COMPARE -> PREDICT TEST
# ==========================================
DEFAULT_FOLDER = "/Users/sekarnugraheni/Desktop/PosDoc/Sekars/ARC AGI/ARC-AGI 1 Sekar /ARC-AGI 1 ver.1/input_data"
RANDOM_SEED = 0  # fixed so runs are reproducible; set to None for a different run each time
PATIENT_TIE_TOLERANCE = 0.005  # patients scoring within this of each other count as a tie
USE_WHOLE_GRID_SOLVER = True   # try whole-grid programs first; fall back to the object pipeline


def print_evaluation(test_id: str, predicted_grid: np.ndarray, actual_output: Optional[np.ndarray]) -> None:
    if actual_output is None:
        return
    print_grid(actual_output, f"{test_id} ACTUAL GROUND-TRUTH OUTPUT GRID")
    if predicted_grid.shape == actual_output.shape:
        exact_match = np.array_equal(predicted_grid, actual_output)
        pixel_acc = np.mean(predicted_grid == actual_output) * 100
        verdict = "✅ EXACT SOLVE!" if exact_match else "❌ PARTIAL / MISMATCH"
        print(f"\n  >>> EVALUATION ({test_id}): {verdict} | Pixel Accuracy: {pixel_acc:.2f}% <<<")
    else:
        print(f"\n  >>> EVALUATION ({test_id}): ❌ SHAPE MISMATCH (Predicted {predicted_grid.shape} vs Actual {actual_output.shape}) <<<")



def evaluate_prediction(predicted_grid: np.ndarray, actual_output: Optional[np.ndarray]) -> Dict[str, Any]:
    """status: EXACT / PARTIAL / SHAPE_MISMATCH / NO_GROUND_TRUTH; pixel accuracy in % (0 on shape mismatch)."""
    if actual_output is None:
        return {"status": "NO_GROUND_TRUTH", "pixel_acc": None}
    if predicted_grid.shape != actual_output.shape:
        return {"status": "SHAPE_MISMATCH", "pixel_acc": 0.0}
    acc = float(np.mean(predicted_grid == actual_output) * 100)
    return {"status": "EXACT" if acc == 100.0 else "PARTIAL", "pixel_acc": acc}


CRITERIA_EXTRACTORS = {
    "Universal (All Agents)": lambda a: "ALL",
    "Priority Category":      lambda a: f"tier_{a.priority_rank} ({a.priority_category})",
    "Role":                   lambda a: a.role,
    "Color":                  lambda a: a.color,
    "Size":                   lambda a: a.state,
    "Role + Color":           lambda a: f"{a.role} (color={a.color})"
}


def load_task_pairs(filepath: str) -> Dict[str, Dict[str, Any]]:
    task_pairs = {}
    for grid_name, grid in load_grids_from_json(filepath):
        parts = grid_name.split('_')
        if len(parts) < 3:
            continue
        pair_id, grid_type = f"{parts[0]}_{parts[1]}", parts[2]
        if pair_id not in task_pairs:
            task_pairs[pair_id] = {'agents': [], 'patients': [], 'input_grid': None, 'output_grid': None}
        if grid_type == "input":
            task_pairs[pair_id]['input_grid'] = grid
            raw_agents = extract_color_entities(grid, category="Agent")
            task_pairs[pair_id]['agents'] = select_agents(raw_agents)
        elif grid_type == "output":
            task_pairs[pair_id]['output_grid'] = grid
            task_pairs[pair_id]['patients'] = extract_color_entities(grid, category="Patient")
    return task_pairs


def _pair_ids(task_pairs, phase: str) -> List[str]:
    # numeric order: train_2 before train_10
    ids = [pid for pid in task_pairs if pid.startswith(phase + "_")]
    return sorted(ids, key=lambda pid: int(pid.split("_")[1]) if pid.split("_")[1].isdigit() else 0)


def solve_task(filepath: str, solver: AgentPatientSolver) -> Dict[str, Any]:
    """
    Solves one task file and returns its results:
      method      : 'whole-grid' or 'object'
      rule        : the program / rules used
      train_exact : training pairs the found rule reproduces exactly (out of train_total)
      tests       : [{test_id, status, pixel_acc, pred_shape, true_shape}]
    """
    task_pairs = load_task_pairs(filepath)
    train_ids, test_ids = _pair_ids(task_pairs, "train"), _pair_ids(task_pairs, "test")
    result = {"method": None, "rule": "", "train_exact": 0, "train_total": len(train_ids), "tests": []}

    def record_test(test_id, predicted_grid):
        actual = task_pairs[test_id]['output_grid']
        ev = evaluate_prediction(predicted_grid, actual)
        result["tests"].append({
            "test_id": test_id, **ev,
            "pred_shape": "x".join(map(str, predicted_grid.shape)),
            "true_shape": "x".join(map(str, actual.shape)) if actual is not None else "",
        })
        print_grid(predicted_grid, f"{test_id} PREDICTED OUTPUT GRID")
        print_evaluation(test_id, predicted_grid, actual)

    # --- STEP 0: WHOLE-GRID PROGRAMS (crop, tile, flip, split + boolean, count, learned rules ...) ---
    if USE_WHOLE_GRID_SOLVER:
        train_io = [(task_pairs[p]['input_grid'], task_pairs[p]['output_grid']) for p in train_ids
                    if task_pairs[p]['input_grid'] is not None and task_pairs[p]['output_grid'] is not None]
        test_inputs = [task_pairs[t]['input_grid'] for t in test_ids if task_pairs[t]['input_grid'] is not None]
        grid_genome = WholeGridSolver().solve(train_io, test_inputs=test_inputs)
        if grid_genome is not None:
            print(f"\n  ✅ WHOLE-GRID RULE (exact on all {len(train_io)} training pairs): {format_genome(grid_genome)}")
            result.update(method="whole-grid", rule=format_genome(grid_genome), train_exact=len(train_io))
            for test_id in test_ids:
                test_input = task_pairs[test_id]['input_grid']
                if test_input is None:
                    continue
                print_grid(test_input, f"{test_id} INPUT GRID")
                record_test(test_id, WholeGridSolver.run(grid_genome, test_input))
            return result
        print("\n  No whole-grid rule fits every training pair -> object (agent/patient) pipeline")

    result["method"] = "object"
    cross_train_data = {crit: {} for crit in CRITERIA_EXTRACTORS}
    solved_train_ids = []
    train_shapes = []
    genome_tracker = {}

    # --- STEP 1: SOLVE EACH TRAINING PAIR ---
    for pair_id in train_ids:
        data = task_pairs[pair_id]
        agents = data['agents']
        patients = data['patients']
        in_grid = data['input_grid']
        out_grid = data['output_grid']

        print(f"\n--- SOLVING TRAINING PAIR: {pair_id} ---")
        if not agents or not patients:
            print("  Skipping: Missing agents or patients.")
            continue

        solved_train_ids.append(pair_id)
        if in_grid is not None and out_grid is not None:
            train_shapes.append((in_grid.shape, out_grid.shape))

        for agent in agents:
            print(f"  Selected Agent: {agent}")
            best_match_patient = None
            best_match_fitness = -1.0
            best_match_genome = []

            for patient in patients:
                fitness, genome = solver.solve(agent, patient, input_grid=in_grid, output_grid=out_grid)
                # On a (near-)tie prefer the patient that explains more of the output,
                # e.g. "border + filled interior" over "just the border".
                is_tie = (best_match_patient is not None
                          and abs(fitness - best_match_fitness) <= PATIENT_TIE_TOLERANCE)
                if (fitness > best_match_fitness + PATIENT_TIE_TOLERANCE
                        or (is_tie and len(patient.coords) > len(best_match_patient.coords))):
                    best_match_fitness = fitness
                    best_match_patient = patient
                    best_match_genome = genome

            if best_match_fitness > 0.6:
                rule_sig = format_genome(best_match_genome)
                action_obj = best_match_genome
                if rule_sig not in genome_tracker:
                    genome_tracker[rule_sig] = {'action': action_obj, 'train_ids': set()}
                genome_tracker[rule_sig]['train_ids'].add(pair_id)
                print(f"  -> Matched Patient | Rule: {rule_sig}")
            else:
                rule_sig = "[DELETED]"
                action_obj = "DELETED"
                print("  -> [DELETED] (No valid patient matched above 60%)")

            # Context kept so conflicting genomes can be re-tested on this agent later
            agent_ctx = {
                "agent": agent,
                "patient": best_match_patient if action_obj != "DELETED" else None,
                "patients": patients,
                "input_grid": in_grid,
                "output_grid": out_grid,
                "fitness": best_match_fitness,
            }
            for crit_name, extractor in CRITERIA_EXTRACTORS.items():
                attr_val = extractor(agent)
                cross_train_data[crit_name].setdefault(attr_val, {}).setdefault(pair_id, []).append(
                    (rule_sig, action_obj, agent_ctx))

    # --- STEP 2: COMPARE RULES & EXTRACT GLOBAL MATCHES ---
    print(f"\n{'*'*70}\nCROSS-TRAIN RULE GENERALISATION (per Role / Color / ...)\n{'*'*70}")
    discovered_global_rules = discover_rules(cross_train_data, solved_train_ids, genome_tracker, solver=solver)
    global_sigs = sorted({f"{k[0]}={k[1]}: {v['rule_sig']}" for k, v in discovered_global_rules.items() if v["is_global"]})
    result["rule"] = " | ".join(global_sigs) if global_sigs else "(no global rule)"

    # How many training pairs do the discovered rules reproduce exactly? (train fit)
    print(f"\n{'-'*70}\nTRAIN FIT CHECK\n{'-'*70}")
    for pair_id in train_ids:
        data = task_pairs[pair_id]
        if data['input_grid'] is None or data['output_grid'] is None:
            continue
        pred = reconstruct_test_grid(data['input_grid'], data['agents'], discovered_global_rules,
                                     CRITERIA_EXTRACTORS, train_shapes)
        if evaluate_prediction(pred, data['output_grid'])["status"] == "EXACT":
            result["train_exact"] += 1

    # --- STEP 3: APPLY DISCOVERED RULES TO TEST PAIRS & RECONSTRUCT GRID ---
    for test_id in test_ids:
        print(f"\n{'#'*70}\nTEST PREDICTION & GRID RECONSTRUCTION FOR: {test_id}\n{'#'*70}")
        test_data = task_pairs[test_id]
        test_input = test_data['input_grid']
        if test_input is None:
            print(f"  Skipping {test_id}: No input grid found.")
            continue
        print_grid(test_input, f"{test_id} INPUT GRID")
        print(f"\n  Applying Global Rules to Selected Test Agent:")
        predicted_grid = reconstruct_test_grid(
            test_input_grid=test_input,
            test_agents=test_data['agents'],
            global_rules=discovered_global_rules,
            criteria_extractors=CRITERIA_EXTRACTORS,
            train_shapes=train_shapes
        )
        record_test(test_id, predicted_grid)

    return result


# ==========================================
# 5. RESULTS REPORT (one row per test pair + overall accuracy)
# ==========================================
REPORT_COLUMNS = ["task", "test_id", "status", "pixel_acc", "method", "train_exact", "train_total",
                  "pred_shape", "true_shape", "seconds", "rule"]


def task_rows(task_name: str, res: Dict[str, Any], seconds: float) -> List[Dict[str, Any]]:
    base = {"task": task_name, "method": res.get("method") or "", "rule": res.get("rule", ""),
            "train_exact": res.get("train_exact", 0), "train_total": res.get("train_total", 0),
            "seconds": round(seconds, 1)}
    if not res.get("tests"):
        return [{**base, "test_id": "", "status": res.get("status", "NO_TEST"), "pixel_acc": None,
                 "pred_shape": "", "true_shape": ""}]
    return [{**base, **t} for t in res["tests"]]


def summarize(rows: List[Dict[str, Any]]) -> str:
    """Overall accuracy: tasks fully solved, test pairs solved, pixel accuracy, by method and by status."""
    graded = [r for r in rows if r["status"] not in ("NO_GROUND_TRUTH", "NO_TEST")]
    tasks: Dict[str, List[Dict[str, Any]]] = {}
    for r in graded:
        tasks.setdefault(r["task"], []).append(r)
    solved_tasks = [t for t, rs in tasks.items() if all(r["status"] == "EXACT" for r in rs)]
    exact_pairs = [r for r in graded if r["status"] == "EXACT"]
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "n/a"
    mean = lambda xs: f"{sum(xs) / len(xs):.1f}%" if xs else "n/a"
    same_shape = [r["pixel_acc"] for r in graded if r["status"] in ("EXACT", "PARTIAL")]

    lines = [
        "=" * 70, "OVERALL ACCURACY", "=" * 70,
        f"Tasks fully solved        : {len(solved_tasks)} / {len(tasks)}  ({pct(len(solved_tasks), len(tasks))})",
        f"Test pairs solved exactly : {len(exact_pairs)} / {len(graded)}  ({pct(len(exact_pairs), len(graded))})",
        f"Mean pixel accuracy       : {mean([r['pixel_acc'] for r in graded])}  (shape mismatch / error = 0%)",
        f"Mean pixel acc, right size: {mean(same_shape)}  ({len(same_shape)} pairs with the correct output size)",
        "", "By status:",
    ]
    for status, n in Counter(r["status"] for r in rows).most_common():
        lines.append(f"  {status:<16} {n}")
    lines += ["", "By method:"]
    for method in sorted({r["method"] for r in graded}):
        rs = [r for r in graded if r["method"] == method]
        ex = sum(r["status"] == "EXACT" for r in rs)
        lines.append(f"  {method or '(none)':<12} {ex} / {len(rs)} test pairs exact ({pct(ex, len(rs))})")
    total_s = sum({r["task"]: r["seconds"] for r in rows}.values())
    lines += ["", f"Total time: {total_s / 60:.1f} min for {len({r['task'] for r in rows})} tasks"]
    return "\n".join(lines)


def results_table(rows: List[Dict[str, Any]]) -> str:
    out = [f"{'task':<28} {'test':<7} {'status':<15} {'pixel acc':>9}  {'method':<10} {'train fit':>9}  rule"]
    for r in rows:
        acc = f"{r['pixel_acc']:.1f}%" if r["pixel_acc"] is not None else "-"
        fit = f"{r['train_exact']}/{r['train_total']}"
        rule = r["rule"] if len(r["rule"]) <= 70 else r["rule"][:67] + "..."
        out.append(f"{r['task'][:28]:<28} {r['test_id']:<7} {r['status']:<15} {acc:>9}  {r['method']:<10} {fit:>9}  {rule}")
    return "\n".join(out)


def write_report(out_dir: str, rows: List[Dict[str, Any]]) -> None:
    import csv
    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else (round(r[k], 2) if k == "pixel_acc" else r[k]))
                             for k in REPORT_COLUMNS})
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summarize(rows) + "\n\n" + results_table(rows) + "\n")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def find_task_files(folder: str) -> List[str]:
    """Every .json file in the folder AND its subfolders (any capitalisation), as paths relative to folder."""
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("results_"))  # skip our own result folders
        for f in files:
            if f.lower().endswith(".json") and not f.startswith("."):
                found.append(os.path.relpath(os.path.join(root, f), folder))
    return sorted(found)


class TaskTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise TaskTimeout()


if __name__ == "__main__":
    import argparse
    import contextlib
    import signal
    import time
    import traceback
    from datetime import datetime

    parser = argparse.ArgumentParser(description="Run the ARC-AGI 1 solver on a folder of task JSON files.")
    parser.add_argument("folder", nargs="?", default=DEFAULT_FOLDER, help="folder with task .json files")
    parser.add_argument("--out", default=None, help="where to write results (default: results_<date_time>/ here)")
    parser.add_argument("--verbose", action="store_true", help="print the full solver log to the screen too")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N tasks (for a quick check)")
    parser.add_argument("--timeout", type=int, default=600,
                        help="seconds per task before it is marked TIMEOUT and skipped (0 = no limit)")
    args = parser.parse_args()

    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)
    solver = AgentPatientSolver()

    if not os.path.isdir(args.folder):
        print(f"Error: The folder '{args.folder}' does not exist.")
        sys.exit(1)

    json_files = find_task_files(args.folder)
    in_subfolders = sum(os.sep in f for f in json_files)
    print(f"Folder : {os.path.abspath(args.folder)}")
    print(f"Found  : {len(json_files)} .json task files" +
          (f" ({in_subfolders} of them in subfolders)" if in_subfolders else ""))
    if args.limit:
        json_files = json_files[:args.limit]
        print(f"Running: first {len(json_files)} (--limit {args.limit})")
    if not json_files:
        sys.exit(1)

    signal.signal(signal.SIGINT, signal.default_int_handler)  # make sure Ctrl+C always stops the run cleanly
    use_alarm = args.timeout > 0 and hasattr(signal, "SIGALRM")  # not available on Windows
    if use_alarm:
        signal.signal(signal.SIGALRM, _on_alarm)
    elif args.timeout > 0:
        print("Note   : per-task time limit is not available on Windows; tasks run until they finish.")

    out_dir = args.out or f"results_{datetime.now():%Y%m%d_%H%M%S}"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.txt")
    print(f"Results: {os.path.abspath(out_dir)}\n")

    rows: List[Dict[str, Any]] = []
    stopped_early = False
    with open(log_path, "w", encoding="utf-8") as log:
        for i, file_name in enumerate(json_files, 1):
            filepath = os.path.join(args.folder, file_name)
            task_name = os.path.splitext(file_name)[0]
            # printed BEFORE solving, so you can always see which task is running
            print(f"[{i}/{len(json_files)}] {task_name:<24} ", end="", flush=True)
            t0 = time.time()
            # The detailed solver output always goes to log.txt (and also to the screen with --verbose)
            sink = _Tee(log, sys.stdout) if args.verbose else log
            try:
                with contextlib.redirect_stdout(sink):
                    print(f"\n{'='*70}\nFILE: {file_name}\n{'='*70}")
                    if use_alarm:
                        signal.alarm(args.timeout)
                    try:
                        res = solve_task(filepath, solver)
                    except TaskTimeout:
                        print(f"  TIMEOUT after {args.timeout}s")
                        res = {"method": "timeout", "rule": "", "status": "TIMEOUT", "tests": [],
                               "train_exact": 0, "train_total": 0}
                    except Exception:
                        traceback.print_exc(file=sink)
                        res = {"method": "error", "rule": "", "status": "ERROR", "tests": [],
                               "train_exact": 0, "train_total": 0}
                    finally:
                        if use_alarm:
                            signal.alarm(0)
            except KeyboardInterrupt:
                print("\n\nStopped by you (Ctrl+C). Summary of the tasks finished so far:")
                stopped_early = True
                break
            log.flush()
            new_rows = task_rows(task_name, res, time.time() - t0)
            if res.get("status") in ("ERROR", "TIMEOUT"):
                for r in new_rows:
                    r["status"], r["pixel_acc"] = res["status"], 0.0
            rows.extend(new_rows)

            # Rest of the progress line + a running score
            verdict = ", ".join(f"{r['status']}" + (f" {r['pixel_acc']:.0f}%" if r["pixel_acc"] is not None else "")
                                for r in new_rows)
            n_solved = len({r["task"] for r in rows}) - len({r["task"] for r in rows if r["status"] != "EXACT"})
            print(f"{res.get('method') or '-':<10} {verdict:<28} "
                  f"{time.time() - t0:6.1f}s | solved so far: {n_solved}/{i}", flush=True)
            write_report(out_dir, rows)  # saved after every task, so a stopped run keeps its results

    if rows:
        print("\n" + results_table(rows))
        print("\n" + summarize(rows))
    if stopped_early:
        print(f"\n(Run stopped after {len({r['task'] for r in rows})} of {len(json_files)} tasks.)")
    print(f"\nSaved: {os.path.join(out_dir, 'results.csv')}, {os.path.join(out_dir, 'summary.txt')}, {log_path}")
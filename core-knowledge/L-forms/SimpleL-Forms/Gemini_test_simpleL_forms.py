import unittest
import numpy as np

from pathlib import Path
import sys
parent_folder = Path(__file__).resolve().parents[2]
if str(parent_folder) not in sys.path:
    sys.path.insert(0, str(parent_folder))

from simpleL_forms import identify_SimpleL_forms, Vertex
from LinearPatterns.Rows.rows import Row
from LinearPatterns.Columns.columns import Column


class TestSimpleLForms(unittest.TestCase):
    def test_all_four_types_and_side_touching_different_colors(self):
        """
        Tests detection and exact classification of Type 1, Type 2, Type 3, and Type 4 SimpleL-forms
        in a multi-color grid, including Constraint 1 (different colors touching at side).
        """
        grid = np.array([
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 2, 2, 2, 0, 0, 0],  # Type 1 (color 1) & Type 2 (color 2)
            [0, 1, 0, 0, 2, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 2, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 3, 3, 3, 0, 0, 0, 0, 4, 0],  # Type 3 (color 3) & Type 4 (color 4)
            [0, 0, 0, 3, 0, 0, 0, 0, 4, 0],
            [0, 0, 0, 3, 0, 5, 4, 4, 4, 0],  # color 4 L-form + separate color 5 pixel touching at side
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=int)
        where_grid = np.ones_like(grid, dtype=bool)

        res = identify_SimpleL_forms(grid, where_grid)
        self.assertEqual(len(res), 4)

        by_color = {obj.vertex.color: obj for obj in res.values()}

        # Verify Type 1 (color 1)
        l1 = by_color[1]
        self.assertEqual(l1.abstract_description, "SimpleL-forms")
        self.assertEqual(l1.type, 1)
        self.assertEqual(l1.vertex, Vertex("Vertex", 1, [(3, 1)]))
        self.assertEqual(l1.horizontal_arm, Row("Rows", 3, 1, 3, 3, [(3, 1), (3, 2), (3, 3)]))
        self.assertEqual(l1.vertical_arm, Column("Columns", 3, 1, 1, 3, [(1, 1), (2, 1), (3, 1)]))
        self.assertEqual(l1.length, 6)
        self.assertEqual(set(l1.coordinates), {(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)})

        # Verify Type 2 (color 2)
        l2 = by_color[2]
        self.assertEqual(l2.type, 2)
        self.assertEqual(l2.vertex.coordinates, [(1, 4)])
        self.assertEqual(l2.length, 6)

        # Verify Type 3 (color 3)
        l3 = by_color[3]
        self.assertEqual(l3.type, 3)
        self.assertEqual(l3.vertex.coordinates, [(5, 3)])
        self.assertEqual(l3.length, 6)

        # Verify Type 4 (color 4)
        l4 = by_color[4]
        self.assertEqual(l4.type, 4)
        self.assertEqual(l4.vertex.coordinates, [(7, 8)])
        self.assertEqual(l4.length, 6)

    def test_solid_block_exclusion_con5(self):
        """
        Constraint 5: Inside any solid block of pixels having only one color (e.g. filled rectangle),
        there are NO SimpleL-forms.
        """
        grid = np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 6, 6, 6, 0, 0],
            [0, 6, 6, 6, 0, 0],
            [0, 6, 6, 6, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=int)
        where_grid = np.ones_like(grid, dtype=bool)

        res = identify_SimpleL_forms(grid, where_grid)
        self.assertEqual(len(res), 0)

    def test_same_color_touching_at_pixel_corner_con2(self):
        """
        Constraint 2 & 3: Distinct SimpleL-forms of the same color can touch diagonally
        at a pixel vertex (corner-to-corner) without sharing any pixels or orthogonal sides.
        """
        grid = np.array([
            [0, 0, 0, 0, 0, 0, 0],
            [0, 8, 0, 0, 0, 0, 0],
            [0, 8, 8, 0, 0, 0, 0],  # Type 1 L-form at (2, 1)
            [0, 0, 0, 8, 8, 0, 0],  # Type 2 L-form at (3, 3) touching (2, 2) diagonally
            [0, 0, 0, 8, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ], dtype=int)
        where_grid = np.ones_like(grid, dtype=bool)

        res = identify_SimpleL_forms(grid, where_grid)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0].type, 1)
        self.assertEqual(res[0].vertex.coordinates, [(2, 1)])
        self.assertEqual(res[0].length, 4)
        self.assertEqual(res[1].type, 2)
        self.assertEqual(res[1].vertex.coordinates, [(3, 3)])
        self.assertEqual(res[1].length, 4)

    def test_where_grid_masking_and_black_exclusion_con7(self):
        """
        Verifies that where_grid restricts detection strictly to the True submatrix
        and that black (color 0) L-shapes are excluded.
        """
        grid = np.array([
            [0, 0, 0, 7, 0],
            [0, 2, 0, 7, 7],
            [0, 2, 2, 0, 0],
            [0, 0, 0, 0, 0],
        ], dtype=int)

        where_grid = np.array([
            [False, False, False, True, True],
            [False, False, False, True, True],
            [False, False, False, False, False],
            [False, False, False, False, False],
        ], dtype=bool)

        res = identify_SimpleL_forms(grid, where_grid)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].vertex.color, 7)
        self.assertEqual(res[0].type, 1)
        self.assertEqual(res[0].vertex.coordinates, [(1, 3)])

    def test_minimal_arm_length_and_border_contact(self):
        """
        Constraint 4 & 6: Short arms can have length 1 (full arms length 2, total L pixels = 3)
        and the L-form can touch the matrix borders.
        """
        grid = np.array([
            [9, 9, 0],
            [9, 0, 0],
            [0, 0, 0],
        ], dtype=int)
        where_grid = np.ones_like(grid, dtype=bool)

        res = identify_SimpleL_forms(grid, where_grid)
        self.assertEqual(len(res), 1)
        l_obj = res[0]
        self.assertEqual(l_obj.type, 2)
        self.assertEqual(l_obj.horizontal_arm.length, 2)
        self.assertEqual(l_obj.vertical_arm.length, 2)
        self.assertEqual(l_obj.length, 4)
        self.assertEqual(len(l_obj.coordinates), 3)


if __name__ == "__main__":
    unittest.main()

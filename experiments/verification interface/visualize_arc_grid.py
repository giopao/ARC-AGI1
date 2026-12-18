from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np


# Example class representing your dictionary values
@dataclass
class GridObject:
    coordinates: List[Tuple[int, int]]


def visualize_arc_grid(
    grid: np.ndarray,
    objects: Dict[str, GridObject],
    save_path: Optional[str] = None,
    show_gridlines: bool = True,
) -> None:
    """
    Displays a matrix matching the dimensions of `grid` with the specified
    object coordinates rendered in official ARC-AGI colors (0-9).

    Args:
        grid: A 2D numpy NDArray defining the dimensions (and optional base values).
        objects: A dictionary mapping string keys to objects with a `coordinates` attribute.
                 Note: If coordinates only contain (row, col), the color is fetched from
                 `grid[row, col]`. If they contain (row, col, color), that color is used.
        save_path: Optional file path to save the rendered image (e.g., 'output.png').
        show_gridlines: Whether to draw crisp cell borders between pixels.
    """
    if grid.ndim != 2:
        raise ValueError(f"Expected a 2D array for `grid`, got {grid.ndim}D.")

    # Official ARC-AGI 10-color palette (0 to 9)
    arc_colors = [
        "#000000",  # 0: Black
        "#0074D9",  # 1: Blue
        "#FF4136",  # 2: Red
        "#2ECC40",  # 3: Green
        "#FFDC00",  # 4: Yellow
        "#AAAAAA",  # 5: Grey
        "#F012BE",  # 6: Magenta / Fuchsia
        "#FF851B",  # 7: Orange
        "#7FDBFF",  # 8: Teal / Light Blue
        "#870C25",  # 9: Maroon / Dark Red
    ]
    cmap = ListedColormap(arc_colors)
    norm = BoundaryNorm(np.arange(-0.5, 10, 1), cmap.N)

    # Create a canvas matching `grid` dimensions, initialized to 0 (Black)
    canvas = np.zeros_like(grid, dtype=int)
    rows, cols = grid.shape

    # Populate the canvas using the coordinates from each object
    for obj_name, obj in objects.items():
        for coord in obj.coordinates:
            r, c = coord[0], coord[1]
            if not (0 <= r < rows and 0 <= c < cols):
                raise IndexError(
                    f"Coordinate ({r}, {c}) in '{obj_name}' is out of bounds for grid shape {grid.shape}."
                )

            # Use explicit 3rd value as color if provided; otherwise read color (0-9) from `grid`
            color_val = coord[2] if len(coord) > 2 else int(grid[r, c])

            if not (0 <= color_val <= 9):
                raise ValueError(
                    f"ARC-AGI color value must be between 0 and 9, got {color_val}."
                )

            canvas[r, c] = color_val

    # Set up the figure in a separate window
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(canvas, cmap=cmap, norm=norm)

    # Configure gridlines to match standard ARC-AGI cell styling
    if show_gridlines:
        ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
        ax.grid(which="minor", color="#555555", linestyle="-", linewidth=1)
        ax.tick_params(which="minor", bottom=False, left=False)

    # Clean up major axis ticks
    ax.set_xticks(np.arange(0, cols, 1))
    ax.set_yticks(np.arange(0, rows, 1))
    ax.set_title("ARC-AGI Grid Visualization", pad=12, fontweight="bold")

    plt.tight_layout()

    # Save programmatically if a path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Image saved to: {save_path}")

    # Open the interactive window (includes a built-in 'Save' icon in the toolbar)
    plt.show()


# --- Example Usage ---
if __name__ == "__main__":
    # 1. Create a sample 10x10 grid containing ARC color codes (0-9)
    sample_grid = np.zeros((10, 10), dtype=int)
    sample_grid[1:4, 1:4] = 2  # Red square
    sample_grid[5:8, 2:7] = 1  # Blue rectangle
    sample_grid[2, 7] = 4  # Yellow pixel
    sample_grid[8, 8] = 3  # Green pixel

    # 2. Define the dictionary of objects with `coordinates: List[Tuple[int, int]]`
    detected_objects = {
        "red_box": GridObject(
            coordinates=[(r, c) for r in range(1, 4) for c in range(1, 4)]
        ),
        "blue_bar": GridObject(
            coordinates=[(r, c) for r in range(5, 8) for c in range(2, 7)]
        ),
        "single_dots": GridObject(coordinates=[(2, 7), (8, 8)]),
    }

    # 3. Render in a separate window and optionally save directly to disk
    visualize_arc_grid(
        grid=sample_grid,
        objects=detected_objects,
        save_path="arc_grid_output.png",  # Set to None if you only want to use the window's save button
    )

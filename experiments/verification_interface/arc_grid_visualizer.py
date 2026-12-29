from pathlib import Path
from typing import Any, Dict, Union
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageFont

# Standard ARC-AGI color palette (0 to 9)
ARC_COLORS = {
    0: "#000000",  # Black
    1: "#0074D9",  # Blue
    2: "#FF4136",  # Red
    3: "#2ECC40",  # Green
    4: "#FFDC00",  # Yellow
    5: "#AAAAAA",  # Gray
    6: "#F012BE",  # Magenta / Fuchsia
    7: "#FF851B",  # Orange
    8: "#7FDBFF",  # Light Blue / Azure
    9: "#870C25",  # Maroon / Brown
}


def visualize_arc_grid(
    grid: np.ndarray,
    objects: Dict[int, Any],
    path: Union[str, Path],
    name: str,
) -> None:
    """
    Launches an interactive Tkinter GUI to visualize objects on a black grid
    matching the dimensions of 'grid', inspect object attributes via persistent
    tooltips, and export PNG snapshots at maximized window dimensions.

    Parameters
    ----------
    grid : np.ndarray
        2D matrix of integers (0-9) representing pixel colors.
    objects : Dict[int, Any]
        Dictionary keyed by integers starting from 0. Each object must expose a
        'coordinates' attribute (via attribute access or dict key) containing
        List[Tuple[int, int]] of (row, col) coordinates.
    path : Union[str, Path]
        Directory path where PNG files will be saved.
    name : str
        Base name used for the window title and output PNG filenames.
    """
    if grid.ndim != 2:
        raise ValueError("Input 'grid' must be a two-dimensional NDArray.")

    rows, cols = grid.shape
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Helper to extract an attribute from either a custom object or a dict
    def get_obj_attr(obj: Any, attr_name: str):
        if isinstance(obj, dict):
            if attr_name in obj:
                return True, obj[attr_name]
            return False, None
        if hasattr(obj, attr_name):
            return True, getattr(obj, attr_name)
        return False, None

    # Out3 & Out6: Start with a black grid (0) of the same dimensions as 'grid',
    # then render only the objects using their 'coordinates' attribute and colors from 'grid'.
    display_grid = np.zeros((rows, cols), dtype=int)
    pixel_to_obj_id: Dict[tuple, int] = {}

    for obj_id, obj in objects.items():
        has_coords, coords = get_obj_attr(obj, "coordinates")
        if has_coords and coords is not None:
            for r, c in coords:
                ri, ci = int(r), int(c)
                if 0 <= ri < rows and 0 <= ci < cols:
                    pixel_to_obj_id[(ri, ci)] = obj_id
                    color_idx = int(grid[ri, ci])
                    display_grid[ri, ci] = color_idx if color_idx in ARC_COLORS else ((obj_id % 9) + 1)

    # Out5: Standard window with native minimize, maximize, close, and resize controls
    root = tk.Tk()
    root.minsize(640, 520)

    # State variables
    attr_var = tk.StringVar(value="")
    save_mode_var = tk.StringVar(value="no_tooltips")
    status_var = tk.StringVar(value="")

    # Persistent tooltips keyed by object ID:
    # {obj_id: {"rel_r": float, "rel_c": float, "text": str, "is_error": bool, "bbox": tuple}}
    active_tooltips: Dict[int, Dict[str, Any]] = {}

    layout_info = {
        "x0": 0.0,
        "y0": 0.0,
        "cell_size": 30.0,
    }

    # --- Top Control Bar ---
    control_frame = ttk.Frame(root, padding=(10, 8))
    control_frame.pack(side=tk.TOP, fill=tk.X)

    # Out1: Input box with message near it being only "Attribute name"
    ttk.Label(control_frame, text="Attribute name").pack(side=tk.LEFT, padx=(0, 6))
    attr_entry = ttk.Entry(control_frame, textvariable=attr_var, width=22)
    attr_entry.pack(side=tk.LEFT, padx=(0, 18))

    # Out11(a) & Out11(b): Radio buttons displaying '<name>.png' and '<name>_<attr>'
    radio_frame = ttk.Frame(control_frame)
    radio_frame.pack(side=tk.LEFT, padx=(0, 12))

    rb_clean = ttk.Radiobutton(
        radio_frame,
        text=f"{name}.png",
        variable=save_mode_var,
        value="no_tooltips",
    )
    rb_clean.pack(side=tk.LEFT, padx=(0, 10))

    rb_tooltips = ttk.Radiobutton(
        radio_frame,
        text=f"{name}_",
        variable=save_mode_var,
        value="with_tooltips",
    )
    rb_tooltips.pack(side=tk.LEFT, padx=(0, 10))

    # Out2 & Out11(b): Keep window title and tooltip radio button label synchronized with 'attr'
    def update_dynamic_labels(*args):
        current_attr = attr_var.get()
        root.title(f"{name}, {current_attr}")
        rb_tooltips.config(text=f"{name}_{current_attr}")

    update_dynamic_labels()

    # Save Button
    btn_frame = ttk.Frame(control_frame)
    btn_frame.pack(side=tk.RIGHT)

    # --- Canvas Area ---
    canvas = tk.Canvas(root, bg="#FFFFFF", highlightthickness=0)
    canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    # --- Status Bar ---
    status_label = ttk.Label(root, textvariable=status_var, padding=(10, 4), foreground="#333333")
    status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def compute_geometry(width: int, height: int):
        margin_left = 48.0
        margin_top = 42.0
        margin_right = 28.0
        margin_bottom = 28.0

        avail_w = max(width - margin_left - margin_right, cols * 4)
        avail_h = max(height - margin_top - margin_bottom, rows * 4)
        cell_size = min(avail_w / cols, avail_h / rows)

        grid_w = cell_size * cols
        grid_h = cell_size * rows

        x0 = margin_left + (avail_w - grid_w) / 2.0
        y0 = margin_top + (avail_h - grid_h) / 2.0
        return x0, y0, cell_size

    def remove_tooltip(obj_id: int):
        if obj_id in active_tooltips:
            canvas.delete(f"tooltip_{obj_id}")
            del active_tooltips[obj_id]

    def draw_tooltip_on_canvas(obj_id: int, tip_data: Dict[str, Any]):
        canvas.delete(f"tooltip_{obj_id}")

        x0 = layout_info["x0"]
        y0 = layout_info["y0"]
        cs = layout_info["cell_size"]

        px = x0 + tip_data["rel_c"] * cs
        py = y0 + tip_data["rel_r"] * cs

        text = tip_data["text"]
        is_error = tip_data["is_error"]

        bg_color = "#FFE6E6" if is_error else "#FFFDF0"
        border_color = "#CC0000" if is_error else "#333333"
        text_color = "#990000" if is_error else "#111111"

        tag = f"tooltip_{obj_id}"

        text_id = canvas.create_text(
            px + 8,
            py + 6,
            text=text,
            anchor="nw",
            fill=text_color,
            font=("Arial", 10, "bold" if is_error else "normal"),
            tags=("tooltip", tag),
        )
        bbox = canvas.bbox(text_id)
        if bbox is None:
            bbox = (px + 8, py + 6, px + 88, py + 26)

        pad_x, pad_y = 6, 4
        x1, y1, x2, y2 = bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y

        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        dx, dy = 0.0, 0.0
        if x2 > cw - 4:
            dx = (cw - 4) - x2
        if x1 + dx < 4:
            dx = 4 - x1
        if y2 > ch - 4:
            dy = (ch - 4) - y2
        if y1 + dy < 4:
            dy = 4 - y1

        if dx != 0.0 or dy != 0.0:
            canvas.move(text_id, dx, dy)
            x1 += dx
            y1 += dy
            x2 += dx
            y2 += dy

        rect_id = canvas.create_rectangle(
            x1,
            y1,
            x2,
            y2,
            fill=bg_color,
            outline=border_color,
            width=1.5,
            tags=("tooltip", tag),
        )
        canvas.tag_raise(rect_id)
        canvas.tag_raise(text_id)

        tip_data["bbox"] = (x1, y1, x2, y2)

    def redraw_canvas(event=None):
        canvas.delete("all")
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw <= 1 or ch <= 1:
            return

        x0, y0, cs = compute_geometry(cw, ch)
        layout_info["x0"] = x0
        layout_info["y0"] = y0
        layout_info["cell_size"] = cs

        # Out4: Column coordinates on top just outside the grid
        coord_font_size = max(7, min(11, int(cs * 0.35)))
        for c in range(cols):
            cx = x0 + (c + 0.5) * cs
            canvas.create_text(
                cx,
                y0 - 12.0,
                text=str(c),
                font=("Arial", coord_font_size),
                fill="#444444",
            )

        # Out4: Row coordinates on left just outside the grid
        for r in range(rows):
            cy = y0 + (r + 0.5) * cs
            canvas.create_text(
                x0 - 14.0,
                cy,
                text=str(r),
                font=("Arial", coord_font_size),
                fill="#444444",
            )

        # Out3, Out4 & Out6: Black grid with gray pixel borders and colored objects
        for r in range(rows):
            for c in range(cols):
                val = int(display_grid[r, c])
                fill_hex = ARC_COLORS.get(val, "#000000")
                px1 = x0 + c * cs
                py1 = y0 + r * cs
                px2 = px1 + cs
                py2 = py1 + cs

                canvas.create_rectangle(
                    px1,
                    py1,
                    px2,
                    py2,
                    fill=fill_hex,
                    outline="#808080",
                    width=1,
                    tags=("pixel",),
                )

        # Redraw persistent tooltips in z-order
        for oid, tip_data in list(active_tooltips.items()):
            draw_tooltip_on_canvas(oid, tip_data)

    def on_attr_change(*args):
        update_dynamic_labels()
        attr_name = attr_var.get()
        for oid, tip_data in active_tooltips.items():
            obj = objects[oid]
            exists, val = get_obj_attr(obj, attr_name)
            if exists:
                tip_data["text"] = f"Object {oid} | {attr_name}: {val}"
                tip_data["is_error"] = False
            else:
                tip_data["text"] = f"Error: attribute '{attr_name}' not found on object {oid}"
                tip_data["is_error"] = True
        redraw_canvas()

    attr_var.trace_add("write", on_attr_change)

    def on_canvas_click(event):
        # Out8: Check active tooltips first (topmost first) so clicking a tooltip closes it
        for oid in reversed(list(active_tooltips.keys())):
            bbox = active_tooltips[oid].get("bbox")
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                    remove_tooltip(oid)
                    return

        # Check if click landed on an object pixel
        x0 = layout_info["x0"]
        y0 = layout_info["y0"]
        cs = layout_info["cell_size"]

        rel_c = (event.x - x0) / cs
        rel_r = (event.y - y0) / cs

        r = int(np.floor(rel_r))
        c = int(np.floor(rel_c))

        if 0 <= r < rows and 0 <= c < cols and (r, c) in pixel_to_obj_id:
            oid = pixel_to_obj_id[(r, c)]

            # Out9: Clicking the same object in a different location closes old tooltip first
            if oid in active_tooltips:
                remove_tooltip(oid)

            # Out10: Show error message in tooltip if object lacks the specified attribute
            attr_name = attr_var.get()
            obj = objects[oid]
            exists, val = get_obj_attr(obj, attr_name)
            if exists:
                tip_text = f"Object {oid} | {attr_name}: {val}"
                is_error = False
            else:
                tip_text = f"Error: attribute '{attr_name}' not found on object {oid}"
                is_error = True

            # Out7: Display persistent tooltip at the exact click position
            active_tooltips[oid] = {
                "rel_r": rel_r,
                "rel_c": rel_c,
                "text": tip_text,
                "is_error": is_error,
                "bbox": None,
            }
            draw_tooltip_on_canvas(oid, active_tooltips[oid])

    canvas.bind("<Button-1>", on_canvas_click)
    canvas.bind("<Configure>", redraw_canvas)

    def get_maximized_canvas_dimensions():
        """
        Determines the exact canvas pixel dimensions (width, height) when the
        window is maximized.
        """
        root.update_idletasks()
        prev_state = root.state()
        prev_geom = root.geometry()

        if prev_state == "zoomed":
            return max(canvas.winfo_width(), 640), max(canvas.winfo_height(), 480)

        try:
            root.state("zoomed")
            root.update_idletasks()
            max_w = canvas.winfo_width()
            max_h = canvas.winfo_height()
        except tk.TclError:
            max_w = root.winfo_screenwidth()
            max_h = max(
                root.winfo_screenheight() - control_frame.winfo_height() - status_label.winfo_height(),
                480,
            )
        finally:
            try:
                root.state(prev_state)
                if prev_state == "normal":
                    root.geometry(prev_geom)
                root.update_idletasks()
            except tk.TclError:
                pass

        return max(max_w, 640), max(max_h, 480)

    def save_png():
        include_tooltips = save_mode_var.get() == "with_tooltips"
        current_attr = attr_var.get()
        # Out11(a) & Out11(b): Exact output filenames
        filename = f"{name}_{current_attr}.png" if include_tooltips else f"{name}.png"
        filepath = out_dir / filename

        # Out11(c): Same dimensions as maximized window
        img_w, img_h = get_maximized_canvas_dimensions()
        x0, y0, cs = compute_geometry(img_w, img_h)

        img = Image.new("RGB", (img_w, img_h), "#FFFFFF")
        draw = ImageDraw.Draw(img)

        try:
            coord_font = ImageFont.truetype("DejaVuSans.ttf", max(9, min(14, int(cs * 0.35))))
            tip_font = ImageFont.truetype("DejaVuSans.ttf", 13)
            tip_bold_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
        except OSError:
            coord_font = ImageFont.load_default()
            tip_font = ImageFont.load_default()
            tip_bold_font = ImageFont.load_default()

        # Column coordinates on top
        for c in range(cols):
            c_str = str(c)
            cb = draw.textbbox((0, 0), c_str, font=coord_font)
            cw_txt = cb[2] - cb[0]
            ch_txt = cb[3] - cb[1]
            cx = x0 + (c + 0.5) * cs - cw_txt / 2.0
            cy = y0 - 10.0 - ch_txt
            draw.text((cx, cy), c_str, fill="#444444", font=coord_font)

        # Row coordinates on left
        for r in range(rows):
            r_str = str(r)
            rb = draw.textbbox((0, 0), r_str, font=coord_font)
            rw_txt = rb[2] - rb[0]
            rh_txt = rb[3] - rb[1]
            rx = x0 - 10.0 - rw_txt
            ry = y0 + (r + 0.5) * cs - rh_txt / 2.0
            draw.text((rx, ry), r_str, fill="#444444", font=coord_font)

        # Grid pixels with gray borders
        for r in range(rows):
            for c in range(cols):
                val = int(display_grid[r, c])
                fill_hex = ARC_COLORS.get(val, "#000000")
                px1 = x0 + c * cs
                py1 = y0 + r * cs
                px2 = px1 + cs
                py2 = py1 + cs
                draw.rectangle([px1, py1, px2, py2], fill=fill_hex, outline="#808080", width=1)

        # Tooltips if selected
        if include_tooltips:
            for oid, tip_data in active_tooltips.items():
                px = x0 + tip_data["rel_c"] * cs
                py = y0 + tip_data["rel_r"] * cs
                text = tip_data["text"]
                is_error = tip_data["is_error"]

                bg_color = "#FFE6E6" if is_error else "#FFFDF0"
                border_color = "#CC0000" if is_error else "#333333"
                text_color = "#990000" if is_error else "#111111"
                font_to_use = tip_bold_font if is_error else tip_font

                bbox = draw.textbbox((px + 8, py + 6), text, font=font_to_use)
                pad_x, pad_y = 6, 4
                x1, y1, x2, y2 = bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y

                dx, dy = 0, 0
                if x2 > img_w - 4:
                    dx = (img_w - 4) - x2
                if x1 + dx < 4:
                    dx = 4 - x1
                if y2 > img_h - 4:
                    dy = (img_h - 4) - y2
                if y1 + dy < 4:
                    dy = 4 - y1

                x1 += dx
                y1 += dy
                x2 += dx
                y2 += dy

                draw.rectangle([x1, y1, x2, y2], fill=bg_color, outline=border_color, width=2)
                draw.text((x1 + pad_x, y1 + pad_y), text, fill=text_color, font=font_to_use)

        img.save(filepath, format="PNG")
        status_var.set(f"Saved: {filepath} ({img_w}x{img_h})")

    ttk.Button(btn_frame, text="Save PNG", command=save_png).pack(side=tk.LEFT)

    root.mainloop()


if __name__ == "__main__":
    class GridObject:
        def __init__(self, coordinates, color_name, area):
            self.coordinates = coordinates
            self.color_name = color_name
            self.area = area

    sample_grid = np.zeros((10, 12), dtype=int)
    sample_grid[1:4, 2:5] = 2
    sample_grid[5:8, 6:10] = 1
    sample_grid[2, 8:11] = 4

    sample_objects = {
        0: GridObject([(r, c) for r in range(1, 4) for c in range(2, 5)], "Red", 9),
        1: GridObject([(r, c) for r in range(5, 8) for c in range(6, 10)], "Blue", 12),
        2: {"coordinates": [(2, 8), (2, 9), (2, 10)], "color_name": "Yellow"},
    }

    visualize_arc_grid(
        grid=sample_grid,
        objects=sample_objects,
        path=".",
        name="arc_sample",
    )

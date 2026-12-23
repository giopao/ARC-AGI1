import keyword
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

matplotlib.use("TkAgg")


class MembershipFunctionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Membership Function Builder")
        self.root.geometry("1150x720")

        # Parameters
        self.x_subdiv_var = tk.StringVar(value="4")
        self.y_subdiv_var = tk.StringVar(value="4")
        self.mx_var = tk.StringVar(value="0")
        self.Mx_var = tk.StringVar(value="100")
        self.label_x_var = tk.StringVar(value="x")
        self.label_mu_var = tk.StringVar(value="mu")

        # Modes
        # False = point-based, True = line-based
        self.line_based_var = tk.BooleanVar(value=True)
        # C^1 spline interpolation toggle
        self.spline_var = tk.BooleanVar(value=False)

        # Data structure for points:
        # List of dicts kept sorted by "x":
        # {
        #   "x": float,
        #   "y_list": [float] or [float, float] (max 2 for discontinuity),
        #   "active_idx": int (0 or 1, indicating which y is mu(x))
        # }
        self.points = []

        # Dragging state
        self.drag_target = None  # tuple: (point_index, y_subindex)
        self.ctrl_pressed = False

        self._build_ui()
        self._bind_events()
        self.redraw_plot()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left control panel
        ctrl_frame = ttk.LabelFrame(main_frame, text="Parameters & Controls", padding=10)
        ctrl_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        # Parameter entries
        fields = [
            ("X-axis Subdivisions:", self.x_subdiv_var),
            ("Min X (m_x):", self.mx_var),
            ("Max X (M_x):", self.Mx_var),
            ("Y-axis Subdivisions:", self.y_subdiv_var),
            ("X-axis Label (label_x):", self.label_x_var),
            ("Y-axis Label (label_mu):", self.label_mu_var),
        ]

        for row_idx, (text, var) in enumerate(fields):
            ttk.Label(ctrl_frame, text=text).grid(row=row_idx, column=0, sticky=tk.W, pady=4)
            entry = ttk.Entry(ctrl_frame, textvariable=var, width=18)
            entry.grid(row=row_idx, column=1, sticky=tk.EW, pady=4, padx=(5, 0))
            var.trace_add("write", lambda *args: self.on_param_change())

        # Checkboxes
        row_idx = len(fields)
        ttk.Separator(ctrl_frame, orient=tk.HORIZONTAL).grid(
            row=row_idx, column=0, columnspan=2, sticky=tk.EW, pady=10
        )

        row_idx += 1
        self.chk_mode = ttk.Checkbutton(
            ctrl_frame,
            text="Line-based Representation\n(Unchecked = Point-based)",
            variable=self.line_based_var,
            command=self.on_mode_change,
        )
        self.chk_mode.grid(row=row_idx, column=0, columnspan=2, sticky=tk.W, pady=4)

        row_idx += 1
        self.chk_spline = ttk.Checkbutton(
            ctrl_frame,
            text="C^1 spline interpolation",
            variable=self.spline_var,
            command=self.redraw_plot,
        )
        self.chk_spline.grid(row=row_idx, column=0, columnspan=2, sticky=tk.W, pady=4)

        # Action Buttons
        row_idx += 1
        ttk.Separator(ctrl_frame, orient=tk.HORIZONTAL).grid(
            row=row_idx, column=0, columnspan=2, sticky=tk.EW, pady=10
        )

        row_idx += 1
        ttk.Button(ctrl_frame, text="Reset Interface", command=self.reset_interface).grid(
            row=row_idx, column=0, columnspan=2, sticky=tk.EW, pady=4
        )

        row_idx += 1
        ttk.Button(ctrl_frame, text="Save Plot as PNG", command=self.save_png).grid(
            row=row_idx, column=0, columnspan=2, sticky=tk.EW, pady=4
        )

        row_idx += 1
        ttk.Button(
            ctrl_frame, text="Export Python Function", command=self.export_python_function
        ).grid(row=row_idx, column=0, columnspan=2, sticky=tk.EW, pady=4)

        # Instructions box
        row_idx += 1
        ttk.Separator(ctrl_frame, orient=tk.HORIZONTAL).grid(
            row=row_idx, column=0, columnspan=2, sticky=tk.EW, pady=10
        )

        row_idx += 1
        help_text = (
            "Mouse & Keyboard Guide:\n"
            "• Left-click empty area: Add point (x, y)\n"
            "• Left-click existing x (Line-based,\n"
            "  no spline): Add discontinuity (2nd y)\n"
            "• Drag point vertically: Move y-value\n"
            "  (snaps to nearest axis ticks on release)\n"
            "• Ctrl + Left-click on double point:\n"
            "  Toggle active value (solid vs hollow)\n"
            "• Right-click point: Delete point"
        )
        ttk.Label(
            ctrl_frame, text=help_text, justify=tk.LEFT, foreground="#333333", font=("Arial", 9)
        ).grid(row=row_idx, column=0, columnspan=2, sticky=tk.W, pady=4)

        # Right plot panel (using Figure directly instead of pyplot to prevent Figure 1 window)
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(7.5, 5.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Tooltip annotation
        self.tooltip = self.ax.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.3", fc="#ffffcc", ec="#666666", lw=1),
            fontsize=9,
            zorder=20,
        )
        self.tooltip.set_visible(False)

    def _bind_events(self):
        self.canvas.mpl_connect("button_press_event", self.on_mouse_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.canvas.mpl_connect("button_release_event", self.on_mouse_release)

        self.root.bind("<Control_L>", lambda e: self._set_ctrl(True))
        self.root.bind("<Control_R>", lambda e: self._set_ctrl(True))
        self.root.bind("<KeyRelease-Control_L>", lambda e: self._set_ctrl(False))
        self.root.bind("<KeyRelease-Control_R>", lambda e: self._set_ctrl(False))

    def _set_ctrl(self, state):
        self.ctrl_pressed = state

    def get_params(self):
        try:
            x_sub = max(1, int(self.x_subdiv_var.get()))
        except ValueError:
            x_sub = 4

        try:
            y_sub = max(1, int(self.y_subdiv_var.get()))
        except ValueError:
            y_sub = 4

        try:
            mx = float(self.mx_var.get())
        except ValueError:
            mx = 0.0

        try:
            Mx = float(self.Mx_var.get())
        except ValueError:
            Mx = 100.0

        if Mx <= mx:
            Mx = mx + 1.0

        label_x = self.label_x_var.get()
        label_mu = self.label_mu_var.get()
        return x_sub, y_sub, mx, Mx, label_x, label_mu

    def _get_axis_ticks(self):
        x_sub, y_sub, mx, Mx, _, _ = self.get_params()
        x_ticks = np.linspace(mx, Mx, x_sub + 1)
        y_ticks = np.linspace(0.0, 1.0, y_sub + 1)
        return x_ticks, y_ticks

    def _snap_to_nearest_axis_ticks(self, x_val, y_val):
        x_ticks, y_ticks = self._get_axis_ticks()
        snapped_x = float(x_ticks[np.argmin(np.abs(x_ticks - x_val))])
        snapped_y = float(y_ticks[np.argmin(np.abs(y_ticks - y_val))])
        return round(snapped_x, 6), round(snapped_y, 6)

    def on_param_change(self):
        self.redraw_plot()

    def on_mode_change(self):
        if self.line_based_var.get():
            self.chk_spline.state(["!disabled"])
        else:
            self.spline_var.set(False)
            self.chk_spline.state(["disabled"])
            # Collapse any double points into single points when switching to point-based
            for pt in self.points:
                if len(pt["y_list"]) > 1:
                    active_y = pt["y_list"][pt["active_idx"]]
                    pt["y_list"] = [active_y]
                    pt["active_idx"] = 0
        self.redraw_plot()

    def reset_interface(self):
        self.points.clear()
        self.drag_target = None
        self.x_subdiv_var.set("4")
        self.y_subdiv_var.set("4")
        self.mx_var.set("0")
        self.Mx_var.set("100")
        self.label_x_var.set("x")
        self.label_mu_var.set("mu")
        self.line_based_var.set(True)
        self.spline_var.set(False)
        self.chk_spline.state(["!disabled"])
        self.tooltip.set_visible(False)
        self.redraw_plot()

    def _find_nearest_point(self, x_click, y_click):
        _, _, mx, Mx, _, _ = self.get_params()
        x_tol = (Mx - mx) * 0.025
        y_tol = 0.04

        best_dist = float("inf")
        best_target = None

        for idx, pt in enumerate(self.points):
            dx = abs(pt["x"] - x_click) / (Mx - mx)
            if abs(pt["x"] - x_click) <= x_tol:
                for sub_idx, y_val in enumerate(pt["y_list"]):
                    dy = abs(y_val - y_click)
                    if dy <= y_tol:
                        dist = math.hypot(dx, dy)
                        if dist < best_dist:
                            best_dist = dist
                            best_target = (idx, sub_idx)

        return best_target

    def _find_x_match(self, x_click):
        _, _, mx, Mx, _, _ = self.get_params()
        x_tol = (Mx - mx) * 0.015
        for idx, pt in enumerate(self.points):
            if abs(pt["x"] - x_click) <= x_tol:
                return idx
        return None

    def _clamp_y(self, y_raw):
        return round(max(0.0, min(1.0, float(y_raw))), 4)

    def on_mouse_press(self, event):
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return

        _, _, mx, Mx, _, _ = self.get_params()
        x_val = max(mx, min(Mx, float(event.xdata)))
        y_val = self._clamp_y(event.ydata)

        target = self._find_nearest_point(x_val, y_val)

        # Right-click deletes point (Constraint K)
        if event.button == 3:
            if target is not None:
                p_idx, sub_idx = target
                pt = self.points[p_idx]
                if len(pt["y_list"]) > 1:
                    pt["y_list"].pop(sub_idx)
                    pt["active_idx"] = 0
                else:
                    self.points.pop(p_idx)
                self.tooltip.set_visible(False)
                self.redraw_plot()
            return

        # Left-click actions
        if event.button == 1:
            is_ctrl = self.ctrl_pressed or (
                event.key is not None and "control" in str(event.key).lower()
            )
            if target is not None:
                p_idx, sub_idx = target
                pt = self.points[p_idx]
                # Ctrl + Click on double point toggles active value (Constraint G)
                if is_ctrl and len(pt["y_list"]) == 2:
                    pt["active_idx"] = sub_idx
                    self.redraw_plot()
                    return
                # Start vertical dragging (Constraint C & J)
                self.drag_target = target
                self._update_tooltip(pt["x"], pt["y_list"][sub_idx])
                self.canvas.draw_idle()
                return

            # Check if clicking at an existing x-coordinate for piecewise linear discontinuity (Constraint G)
            x_match_idx = self._find_x_match(x_val)
            is_piecewise_linear = self.line_based_var.get() and not self.spline_var.get()

            if x_match_idx is not None:
                pt = self.points[x_match_idx]
                if is_piecewise_linear and len(pt["y_list"]) == 1:
                    if abs(pt["y_list"][0] - y_val) > 0.02:
                        pt["y_list"].append(y_val)
                        pt["active_idx"] = 1
                        self.drag_target = (x_match_idx, 1)
                        self._update_tooltip(pt["x"], y_val)
                        self.redraw_plot()
                return

            # Add new point (Constraint A)
            new_pt = {"x": round(x_val, 4), "y_list": [y_val], "active_idx": 0}
            self.points.append(new_pt)
            self.points.sort(key=lambda item: item["x"])
            new_idx = self.points.index(new_pt)
            self.drag_target = (new_idx, 0)
            self._update_tooltip(new_pt["x"], y_val)
            self.redraw_plot()

    def on_mouse_move(self, event):
        if self.drag_target is None:
            return
        if event.ydata is None:
            return

        p_idx, sub_idx = self.drag_target
        if p_idx >= len(self.points):
            self.drag_target = None
            return

        pt = self.points[p_idx]
        # Constraint C: Move point by adjusting only its ordinate (y-coordinate)
        new_y = self._clamp_y(event.ydata)
        pt["y_list"][sub_idx] = new_y

        # Constraint J: While moving vertically, show in tooltip the updated values of x and y
        self._update_tooltip(pt["x"], new_y)
        self.redraw_plot()

    def on_mouse_release(self, event):
        if event.button != 1 or self.drag_target is None:
            return

        p_idx, sub_idx = self.drag_target
        if p_idx < len(self.points):
            pt = self.points[p_idx]
            current_x = pt["x"]
            current_y = pt["y_list"][sub_idx]

            # Constraint C: Once left-button is released, force x and y to nearest coordinates on the axes
            snapped_x, snapped_y = self._snap_to_nearest_axis_ticks(current_x, current_y)
            pt["x"] = snapped_x
            pt["y_list"][sub_idx] = snapped_y

            # Handle potential collision if snapped_x matches another existing point's x
            merged_with_existing = False
            for other_idx, other_pt in enumerate(self.points):
                if other_idx != p_idx and abs(other_pt["x"] - snapped_x) <= 1e-9:
                    is_piecewise_linear = self.line_based_var.get() and not self.spline_var.get()
                    if (
                        is_piecewise_linear
                        and len(pt["y_list"]) == 1
                        and len(other_pt["y_list"]) == 1
                        and abs(other_pt["y_list"][0] - snapped_y) > 1e-6
                    ):
                        other_pt["y_list"].append(snapped_y)
                        other_pt["active_idx"] = 1
                        self.points.pop(p_idx)
                        pt = other_pt
                        merged_with_existing = True
                    else:
                        other_pt["y_list"] = [snapped_y]
                        other_pt["active_idx"] = 0
                        self.points.pop(p_idx)
                        pt = other_pt
                        merged_with_existing = True
                    break

            # Constraint G: If user moves one of the two points (x1, y1) and (x1, y2) over the other,
            # one of the two is deleted and the function becomes continuous at that point.
            if not merged_with_existing and len(pt["y_list"]) == 2:
                if abs(pt["y_list"][0] - pt["y_list"][1]) <= 1e-6:
                    pt["y_list"] = [snapped_y]
                    pt["active_idx"] = 0

            self.points.sort(key=lambda item: item["x"])

            # Constraint C: At the end, show in a tooltip the new updated forced values of x and y
            self._update_tooltip(snapped_x, snapped_y)
            self.drag_target = None
            self.redraw_plot()
            return

        self.drag_target = None
        self.canvas.draw_idle()

    def _update_tooltip(self, x_val, y_val):
        self.tooltip.xy = (x_val, y_val)
        self.tooltip.set_text(f"x = {x_val:g}, y = {y_val:g}")
        self.tooltip.set_visible(True)

    def _compute_c1_spline_segments(self):
        n = len(self.points)
        if n < 2:
            return []

        xs = [p["x"] for p in self.points]
        y_lefts = [p["y_list"][0] for p in self.points]
        y_rights = [p["y_list"][-1] for p in self.points]

        slopes = []
        for i in range(n - 1):
            dx = xs[i + 1] - xs[i]
            if dx == 0:
                slopes.append(0.0)
            else:
                slopes.append((y_lefts[i + 1] - y_rights[i]) / dx)

        segments = []
        use_spline = self.spline_var.get()

        for i in range(n - 1):
            x1, x2 = xs[i], xs[i + 1]
            y1, y2 = y_rights[i], y_lefts[i + 1]

            if use_spline and i >= 1 and (i + 1) <= (n - 2):
                m1 = slopes[i - 1]
                m2 = slopes[i + 1]
                segments.append(("cubic", x1, x2, y1, y2, m1, m2))
            else:
                segments.append(("linear", x1, x2, y1, y2, None, None))

        return segments

    def redraw_plot(self):
        x_sub, y_sub, mx, Mx, label_x, label_mu = self.get_params()

        tooltip_visible = self.tooltip.get_visible()
        tooltip_xy = self.tooltip.xy
        tooltip_text = self.tooltip.get_text()

        self.ax.clear()

        self.ax.set_xlim(mx, Mx)
        self.ax.set_ylim(0.0, 1.0)

        x_ticks = np.linspace(mx, Mx, x_sub + 1)
        y_ticks = np.linspace(0.0, 1.0, y_sub + 1)

        self.ax.set_xticks(x_ticks)
        self.ax.set_yticks(y_ticks)
        self.ax.grid(True, linestyle="--", alpha=0.5)

        self.ax.set_xlabel(label_x, fontsize=11)
        self.ax.set_ylabel(label_mu, fontsize=11)
        self.ax.set_title(f"Function {label_mu}({label_x})", fontsize=12)

        # Plot curves if line-based
        if self.line_based_var.get() and len(self.points) >= 2:
            segments = self._compute_c1_spline_segments()
            for seg_type, x1, x2, y1, y2, m1, m2 in segments:
                if seg_type == "linear":
                    self.ax.plot([x1, x2], [y1, y2], color="red", linewidth=2.0, zorder=3)
                else:
                    h = x2 - x1
                    xs_dense = np.linspace(x1, x2, 120)
                    t = (xs_dense - x1) / h
                    h00 = 2 * t**3 - 3 * t**2 + 1
                    h10 = t**3 - 2 * t**2 + t
                    h01 = -2 * t**3 + 3 * t**2
                    h11 = t**3 - t**2
                    ys_dense = h00 * y1 + h10 * h * m1 + h01 * y2 + h11 * h * m2
                    self.ax.plot(xs_dense, ys_dense, color="red", linewidth=2.0, zorder=3)

        # Plot points (solid for active, hollow for inactive)
        for pt in self.points:
            x = pt["x"]
            y_list = pt["y_list"]
            active_idx = pt["active_idx"]

            if len(y_list) == 2:
                self.ax.plot(
                    [x, x], [y_list[0], y_list[1]], color="gray", linestyle=":", linewidth=1.2, zorder=2
                )

            for idx, y in enumerate(y_list):
                if idx == active_idx:
                    self.ax.plot(
                        x,
                        y,
                        marker="o",
                        markersize=8,
                        markerfacecolor="red",
                        markeredgecolor="darkred",
                        linestyle="None",
                        zorder=5,
                    )
                else:
                    self.ax.plot(
                        x,
                        y,
                        marker="o",
                        markersize=8,
                        markerfacecolor="white",
                        markeredgecolor="red",
                        markeredgewidth=1.8,
                        linestyle="None",
                        zorder=5,
                    )

        # Re-attach tooltip
        self.tooltip = self.ax.annotate(
            tooltip_text,
            xy=tooltip_xy,
            xytext=(12, 12),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.3", fc="#ffffcc", ec="#666666", lw=1),
            fontsize=9,
            zorder=20,
        )
        self.tooltip.set_visible(tooltip_visible)

        self.canvas.draw_idle()

    def save_png(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
            title="Save Plot as PNG",
        )
        if not file_path:
            return
        try:
            self.tooltip.set_visible(False)
            self.fig.savefig(file_path, dpi=300, bbox_inches="tight")
            messagebox.showinfo("Success", f"Plot saved successfully to:\n{file_path}")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to save PNG:\n{exc}")

    def _validate_function_name(self, name):
        if not name or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(
                f"Invalid Python function name '{name}'. "
                "The label 'label_mu' must be a valid Python identifier and not a reserved keyword."
            )

    def export_python_function(self):
        _, _, mx, Mx, label_x, label_mu = self.get_params()

        try:
            self._validate_function_name(label_mu)
        except ValueError as err:
            messagebox.showerror("Invalid Function Name", str(err))
            raise err

        if not self.points:
            messagebox.showwarning("No Points", "Please define at least one point before exporting.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".py",
            initialfile=f"{label_mu}.py",
            filetypes=[("Python File", "*.py")],
            title="Export Python Function",
        )
        if not file_path:
            return

        code_str = self._generate_python_code(label_mu, mx, Mx)
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(code_str)
            messagebox.showinfo("Success", f"Python function '{label_mu}' exported to:\n{file_path}")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to export Python file:\n{exc}")

    def _generate_python_code(self, func_name, mx, Mx):
        lines = []
        lines.append("# Auto-generated membership function")
        lines.append(f"def {func_name}(x: float):")
        lines.append(f'    """Membership function defined on [{mx}, {Mx}]."""')

        # Property 10(b): Point-based function
        if not self.line_based_var.get():
            lines.append("    points = {")
            for pt in self.points:
                x_val = pt["x"]
                y_val = pt["y_list"][pt["active_idx"]]
                lines.append(f"        {x_val}: {y_val},")
            lines.append("    }")
            lines.append("    for px, py in points.items():")
            lines.append("        if abs(float(x) - px) <= 1e-6:")
            lines.append("            return py")
            lines.append('    raise ValueError(f"Value x={x} is not defined in this point-based function.")')
            return "\n".join(lines) + "\n"

        # Property 10(c), E, F, G: Line-based function
        lines.append("    x = float(x)")
        lines.append(f"    if x < {mx} or x > {Mx}:")
        lines.append(f'        raise ValueError(f"Input x={{x}} is outside the domain [{mx}, {Mx}].")')
        lines.append("")

        lines.append("    # Exact defined points (respecting active values at discontinuities)")
        for pt in self.points:
            x_val = pt["x"]
            y_active = pt["y_list"][pt["active_idx"]]
            lines.append(f"    if abs(x - {x_val}) <= 1e-9:")
            lines.append(f"        return {y_active}")
        lines.append("")

        segments = self._compute_c1_spline_segments()
        if segments:
            lines.append("    # Interval evaluations")
            for seg_type, x1, x2, y1, y2, m1, m2 in segments:
                lines.append(f"    if {x1} < x < {x2}:")
                if seg_type == "linear":
                    lines.append(f"        return {y1} + ({y2} - {y1}) * (x - {x1}) / ({x2} - {x1})")
                else:
                    h = x2 - x1
                    lines.append(f"        h = {h}")
                    lines.append(f"        t = (x - {x1}) / h")
                    lines.append("        h00 = 2 * t**3 - 3 * t**2 + 1")
                    lines.append("        h10 = t**3 - 2 * t**2 + t")
                    lines.append("        h01 = -2 * t**3 + 3 * t**2")
                    lines.append("        h11 = t**3 - t**2")
                    lines.append(
                        f"        return h00 * {y1} + h10 * h * ({m1}) + h01 * {y2} + h11 * h * ({m2})"
                    )
            lines.append("")

        lines.append('    raise ValueError(f"Function is not defined at x={x}.")')
        return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = tk.Tk()
    app = MembershipFunctionGUI(root)
    root.mainloop()

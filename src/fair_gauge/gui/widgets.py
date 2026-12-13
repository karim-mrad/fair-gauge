"""Shared desktop controls and the visual tokens from the GUI handoff."""
import tkinter as tk
from tkinter import font, ttk

import customtkinter as ctk

from fair_gauge.gui.display import pixels

BG = "#F1F3F5"
WHITE = "#FFFFFF"
SUBTLE = "#F8F9FA"
INK = "#202B38"
MUTED = "#536170"
BORDER = "#D5DBE2"
BLUE = "#24547A"
HOVER = "#1B405F"
TINT = "#E8EFF5"
FOCUS = "#83B1D6"
NAV = "#202D3B"
NAV_ACTIVE = "#344C61"
NAV_TEXT = "#E1E8EF"
NAV_MUTED = "#BFCBD7"
CHART = "#426D91"
TONES = {
    "info": (TINT, BLUE),
    "warning": ("#FFF7E6", "#956200"),
    "error": ("#FFF2F1", "#AA3029"),
    "success": ("#E8F6EF", "#146F56"),
}
FONT = "Segoe UI"
WHEEL_EVENTS = ("<MouseWheel>", "<Button-4>", "<Button-5>")


def wheel_direction(event):
    return -1 if event.num == 4 or event.delta > 0 else 1


def configure_styles(root):
    px = root.px
    style = ttk.Style(root)
    style.theme_use("clam")
    root.option_add("*TCombobox*Listbox.font", (FONT, -px(13)))
    style.configure(".", background=WHITE, foreground=INK, font=(FONT, -px(13)))
    style.configure("TScrollbar", arrowsize=px(14), width=px(14))
    style.configure("TButton", padding=(px(11), px(6)), background=WHITE, bordercolor=BORDER,
                    relief="flat", focusthickness=px(2), focuscolor=BLUE)
    style.map("TButton", background=[("disabled", SUBTLE), ("pressed", TINT), ("active", TINT)])
    style.configure("Primary.TButton", background=BLUE, foreground=WHITE, bordercolor=BLUE,
                    focuscolor=WHITE, font=(FONT, -px(13), "bold"))
    style.map("Primary.TButton", background=[("disabled", "#94ACC0"), ("active", HOVER)],
              foreground=[("disabled", WHITE)])
    style.configure("Step.TButton", background=NAV, foreground=NAV_TEXT, bordercolor=NAV,
                    focuscolor=FOCUS, padding=(px(11), px(8)), anchor="w", font=(FONT, -px(13), "bold"))
    style.map("Step.TButton", background=[("active", NAV_ACTIVE)],
              foreground=[("disabled", "#8998A7")])
    style.configure("Current.Step.TButton", background=NAV_ACTIVE, bordercolor=NAV_ACTIVE,
                    foreground=WHITE)
    style.configure("Tab.TButton", background=BG, foreground=MUTED, bordercolor=BG)
    style.configure("Selected.Tab.TButton", background=TINT, foreground=BLUE, bordercolor=BLUE,
                    font=(FONT, -px(13), "bold"))
    style.configure("TEntry", padding=px(5), bordercolor=BORDER, fieldbackground=WHITE)
    style.configure("TCombobox", padding=px(5), bordercolor=BORDER, arrowsize=px(13))
    style.map("TCombobox", fieldbackground=[("readonly", WHITE)],
              foreground=[("readonly", "focus", INK)], bordercolor=[("focus", BLUE)])
    style.map("TEntry", bordercolor=[("focus", BLUE)])
    style.configure("TRadiobutton", background=WHITE, padding=(0, px(3)), focuscolor=BLUE)
    style.configure("TCheckbutton", background=WHITE, padding=(0, px(3)), focuscolor=BLUE)
    style.configure("Treeview", background=WHITE, fieldbackground=WHITE, rowheight=px(32),
                    bordercolor=BORDER, font=(FONT, -px(12)))
    style.configure("Treeview.Heading", background="#E9EDF1", foreground=INK,
                    font=(FONT, -px(12), "bold"), padding=(px(6), px(7)), relief="flat")
    style.map("Treeview", background=[("selected", BLUE)], foreground=[("selected", WHITE)],
              bordercolor=[("focus", BLUE)])
    _configure_column_dividers(root, style)


def _configure_column_dividers(root, style):
    if tk.TkVersion >= 9:
        style.configure("Divided.Treeview", columnseparatorwidth=1)
        style.configure("Divided.Treeview.Separator", background=BORDER)
        return
    if hasattr(root, "_column_divider_images"):
        return

    # Tk 8.6 insets data cells by four pixels. Inset the heading line to match.
    cell_line = tk.PhotoImage(master=root, width=1, height=1)
    heading_line = tk.PhotoImage(master=root, width=5, height=1)
    cell_line.put(BORDER, to=(0, 0))
    heading_line.put(BORDER, to=(0, 0))
    root._column_divider_images = (cell_line, heading_line)
    style.element_create("Treecolumn.CellDivider", "image", cell_line, sticky="ns")
    style.element_create("Treecolumn.HeadingDivider", "image", heading_line, sticky="ns")
    style.layout("Divided.Treeview.Cell", [
        ("Treecolumn.CellDivider", {"side": "right", "sticky": "ns"}),
        *style.layout("Treeview.Cell"),
    ])
    style.layout("Divided.Treeview.Heading", [
        *style.layout("Treeview.Heading"),
        ("Treecolumn.HeadingDivider", {"sticky": "nse"}),
    ])


def label(parent, text, *, size=13, bold=False, color=INK, wrap=False, width=0):
    if isinstance(parent, (ctk.CTkFrame, ctk.CTkToplevel, ctk.CTk)):
        background = parent.cget("fg_color")
        if background == "transparent":
            background = parent.cget("bg_color")
        if isinstance(background, (list, tuple)):
            background = background[0]
    else:
        background = parent.cget("background")

    def px(value):
        return pixels(parent, value)

    widget = tk.Label(
        parent, text=str(text), fg=color, bg=background, anchor="w", justify="left",
        borderwidth=0, padx=0, pady=px(2), font=(FONT, -px(size), "bold" if bold else "normal"),
        wraplength=px(480) if wrap else 0, width=round(width / (size * 0.55)),
    )
    if wrap:
        last_width = px(480)

        def adjust_wrap(event):
            nonlocal last_width
            available = max(40, (event.width - 4) // 8 * 8)
            if available != last_width:
                last_width = available
                widget.configure(wraplength=available)

        widget.bind("<Configure>", adjust_wrap)
    return widget


def text(parent, value, *, size=13, bold=False, color=INK, pady=(0, 6)):
    widget = label(parent, value, size=size, bold=bold, color=color, wrap=True)
    padding = tuple(pixels(parent, amount) for amount in pady) if isinstance(pady, tuple) else pixels(parent, pady)
    widget.pack(fill="x", pady=padding)
    return widget


def card(parent, title=None, *, pack=True):
    frame = ctk.CTkFrame(parent, fg_color=WHITE, border_width=1, border_color=BORDER,
                         corner_radius=3)
    if pack:
        frame.pack(fill="x", pady=(0, 12))
    content = ctk.CTkFrame(frame, fg_color="transparent")
    content.pack(fill="x", padx=15, pady=13)
    if title:
        text(content, title, size=16, bold=True)
    return frame, content


def message(parent, value, tone="info", *, lead=None):
    """A tinted note. A `lead`, such as a warning code, is shown in bold before the wrapped text."""
    background, foreground = TONES[tone]
    frame = ctk.CTkFrame(parent, fg_color=background, corner_radius=3)
    frame.pack(fill="x", pady=(3, 8))
    widget = label(frame, value, color=foreground, wrap=True)
    if lead is None:
        widget.pack(fill="x", padx=10, pady=7)
        return frame
    frame.columnconfigure(1, weight=1)
    label(frame, lead, color=foreground, bold=True).grid(row=0, column=0, sticky="nw", padx=(10, 6), pady=7)
    widget.grid(row=0, column=1, sticky="ew", padx=(0, 10), pady=7)
    return frame


class ProgressBar(ctk.CTkProgressBar):
    def destroy(self):
        # CustomTkinter's animation timer can outlive the widget.
        self.stop()
        super().destroy()


class ScrollBody(tk.Canvas):
    """One vertical scrolling region, with automatic reveal for keyboard focus."""

    def __init__(self, parent, *, background=BG, inset=0):
        super().__init__(parent, bg=background, highlightthickness=0)
        self.inner = ctk.CTkFrame(self, fg_color=background, corner_radius=0)
        self.window = self.create_window(inset, 0, anchor="nw", window=self.inner)
        self.inner.bind("<Configure>", self._update_scroll)
        self.bind("<Configure>", self._resize)
        self.inset = inset

    def _update_scroll(self, _event=None):
        self.configure(scrollregion=self.bbox("all"), yscrollincrement=pixels(self, 18))

    def _resize(self, event):
        self.itemconfigure(self.window, width=max(1, event.width - self.inset * 2))
        self._update_scroll()

    def reveal(self, widget):
        if not widget.winfo_ismapped() or widget is self.inner:
            return
        y = widget.winfo_rooty() - self.inner.winfo_rooty()
        top = self.canvasy(0)
        bottom = top + self.winfo_height()
        height = max(1, self.inner.winfo_height())
        margin = pixels(self, 10)
        if y < top:
            self.yview_moveto(max(0, y - margin) / height)
        elif y + widget.winfo_height() > bottom:
            self.yview_moveto((y + widget.winfo_height() - self.winfo_height() + margin) / height)


def data_table(parent, headings, rows, *, numeric=(), detail=None, column_dividers=False):
    """Render rows in a scrollable viewport with keyboard row details."""
    def px(value):
        return pixels(parent, value)

    rows = list(rows)
    box = tk.Frame(parent, bg=WHITE)
    box.pack(fill="x", pady=(px(4), px(8)))
    box.columnconfigure(0, weight=1)
    visible_rows = 8
    tree = ttk.Treeview(box, columns=tuple(map(str, range(len(headings)))), show="headings",
                        style="Divided.Treeview" if column_dividers else "Treeview",
                        height=max(1, min(len(rows), visible_rows)))
    tree.grid(row=0, column=0, sticky="ew")
    horizontal = ttk.Scrollbar(box, orient="horizontal", command=tree.xview)
    horizontal.grid(row=1, column=0, sticky="ew")
    tree.configure(xscrollcommand=horizontal.set)
    if len(rows) > visible_rows:
        vertical = ttk.Scrollbar(box, orient="vertical", command=tree.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        tree.configure(yscrollcommand=vertical.set)

        def scroll(direction):
            before = tree.yview()
            tree.yview_scroll(direction, "units")
            return tree.yview() != before

        box.scroll_vertical = scroll

    measurement = font.Font(root=tree, family=FONT, size=-px(12))
    for index, (key, heading) in enumerate(zip(tree["columns"], headings, strict=True)):
        samples = [str(row[index]) for row in rows[:100]]
        width = max(measurement.measure(str(value)) for value in (heading, *samples)) + px(24)
        anchor = "e" if index in numeric else "w"
        tree.heading(key, text=heading, anchor=anchor)
        tree.column(key, width=max(px(72), min(px(440), width)), minwidth=px(65),
                    anchor=anchor, stretch=False)
        if column_dividers and tk.TkVersion >= 9:
            tree.column(key, separator=True)
    tree.tag_configure("alternate", background=SUBTLE)
    for index, row in enumerate(rows):
        tree.insert("", "end", iid=str(index), values=row, tags=("alternate",) if index % 2 else ())

    def activate(_event=None):
        chosen = tree.selection()
        if not chosen:
            return
        if detail is not None:
            detail(int(chosen[0]), tree)
        else:
            dialog(tree, "Row details", list(zip(headings, rows[int(chosen[0])], strict=True)))
        return "break"

    tree.bind("<Return>", activate)
    tree.bind("<Double-1>", activate)
    return tree


def dialog(invoker, title, items):
    root = invoker.winfo_toplevel()
    window = tk.Toplevel(root, bg=WHITE)
    window.withdraw()
    window.ui_scale = getattr(root, "ui_scale", 1)

    def px(value):
        return pixels(window, value)

    window.title(title)
    window.transient(root)

    def close(_event=None):
        window.destroy()
        if invoker.winfo_exists():
            invoker.focus_set()

    window.protocol("WM_DELETE_WINDOW", close)
    window.bind("<Escape>", close)
    width = min(px(520), root.winfo_width() - px(40))
    height = min(px(560), root.winfo_height() - px(50))
    x = root.winfo_rootx() + (root.winfo_width() - width) // 2
    y = root.winfo_rooty() + (root.winfo_height() - height) // 2
    window.geometry(f"{width}x{height}+{x}+{y}")
    text(window, title, size=18, bold=True, pady=8)
    wrap = tk.Frame(window, bg=WHITE)
    wrap.pack(fill="both", expand=True)
    scroll = ScrollBody(wrap, background=WHITE, inset=px(14))
    bar = ttk.Scrollbar(wrap, orient="vertical", command=scroll.yview)
    bar.pack(side="right", fill="y")
    scroll.pack(side="left", fill="both", expand=True)
    scroll.configure(yscrollcommand=bar.set)
    for heading, value in items:
        text(scroll.inner, heading, size=13, bold=True, pady=(5, 2))
        text(scroll.inner, value, color=MUTED)
    button = ttk.Button(window, text="Close", command=close)
    button.pack(anchor="e", padx=px(14), pady=px(10))
    window.bind("<MouseWheel>", lambda e: scroll.yview_scroll(-1 if e.delta > 0 else 1, "units"))
    window.bind("<Prior>", lambda _e: scroll.yview_scroll(-1, "pages"))
    window.bind("<Next>", lambda _e: scroll.yview_scroll(1, "pages"))
    window.deiconify()
    button.focus_set()

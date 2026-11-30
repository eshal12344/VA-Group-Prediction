"""
step5_gui_app.py  -  RetinaVision: GUI that predicts the Visual Acuity group
                     (grouped_VA) from retinal OCT biomarkers + patient data.
Owner: ESHAL  (GitHub Step 7)

Built only with Tkinter (included with Python - nothing extra to install).

How it works
  1. On start it loads the best checkpoint (models/best_model.joblib) and
     models/model_metadata.json (feature names, ranges, categories).
  2. The input form is generated AUTOMATICALLY from the metadata, so it
     always matches the features the model was trained on.
  3. "Predict" -> src/gui_helpers.predict() validates the inputs, builds a
     1-row DataFrame and the saved Pipeline returns the class + probabilities.

Visual effects (all made with Tkinter's after() loop, ~60 frames/second)
  * splash screen with a spinning iris while the app starts
  * header with a moving "neural network" of particles + glowing title
  * neon gauge: the needle scans, then swings (with a bounce) to the
    predicted VA group; ripple rings when the result lands
  * probability bars that grow and count up, result text that fades in
  * gradient "Predict" button with a light sweep, glowing hover buttons
  * shimmering neon strip on top of the prediction card

Buttons
  Predict VA group     validate inputs and predict
  Random test patient  fill the form with a real patient from test.csv and
                       show whether the prediction matches the true label
  Reset                median / most frequent values of the training data
  Clear                empty all fields (empty = "unknown", filled by the
                       model's imputer)

Run:  python step5_gui_app.py
"""
import math
import random
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox, ttk

import pandas as pd

import config
from src.gui_helpers import (BINARY_LABELS, default_values, fmt_hint,
                             load_model_and_metadata, predict, row_to_raw)

# ----------------------------------------------------------------------------
# Theme  (neon on deep space blue)
# ----------------------------------------------------------------------------
FONT = "Segoe UI"
FONT_BLACK = "Segoe UI Black"
BG = "#070A17"          # window background
PANEL = "#0D1328"       # cards
PANEL_2 = "#141C38"     # input fields
BORDER = "#222D55"
TEXT = "#EAF0FF"
MUTED = "#8A97BD"
FAINT = "#56628A"
CYAN = "#00E5FF"
VIOLET = "#7C5CFF"
PINK = "#FF3CAC"
ERROR = "#FF5C7A"
WARN = "#FFC857"
OK = "#2EF2A0"
# classes are ordered worst -> best vision: red ... green
CLASS_COLOURS = ["#FF3B5C", "#FF8A3D", "#FFD23F", "#2EF2A0", "#B967FF", "#00E5FF"]
CLASS_NAMES = {"0-35": "Poor vision", "36-52": "Low vision",
               "53-69": "Moderate vision", "ge70": "Good vision"}

# short explanations shown under each input (from the dataset README)
FEATURE_INFO = {
    "Eye": "Eye that was scanned",
    "FirstTreatedEye": "Eye that received the first injection",
    "Gender": "Patient gender",
    "grouped_ethnicity": "Ethnic group",
    "grouped_age": "Age group (years)",
    "DaysSinceBaseline": "Days since the first injection (day 0)",
    "Neurosensory": "Neurosensory retina · voxels",
    "RPE": "Retinal pigment epithelium · voxels",
    "IRF": "Intraretinal fluid · voxels",
    "SRF": "Subretinal fluid · voxels",
    "SHRM": "Subretinal hyperreflective material · voxels",
    "Drusenoid_PED": "Drusenoid PED (drusen) · voxels",
    "Serous_PED": "Serous PED · voxels",
    "Fibrovascular_PED": "Fibrovascular PED · voxels",
}

SCAN_TIME = 0.9         # seconds the needle "scans" before answering
SETTLE_TIME = 1.0       # seconds for needle + bars to reach the result
FRAME_MS = 16           # ~60 frames per second


# ----------------------------------------------------------------------------
# Drawing / animation helpers
# ----------------------------------------------------------------------------
def blend(c1, c2, t):
    """Mix two hex colours: t=0 -> c1, t=1 -> c2."""
    t = max(0.0, min(1.0, t))
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def gradient(colours, t):
    """Colour at position t (0..1) along a list of colours."""
    t = max(0.0, min(1.0, t)) * (len(colours) - 1)
    k = min(int(t), len(colours) - 2)
    return blend(colours[k], colours[k + 1], t - k)


def ease_out_cubic(t):
    return 1 - (1 - t) ** 3


def ease_out_back(t):
    """Ease with a small overshoot - makes the needle 'bounce' into place."""
    c1 = 1.70158
    return 1 + (c1 + 1) * (t - 1) ** 3 + c1 * (t - 1) ** 2


def rr_points(x1, y1, x2, y2, r):
    r = max(0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
    return [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
            x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]


def rounded_rect(canvas, x1, y1, x2, y2, r, **kw):
    return canvas.create_polygon(rr_points(x1, y1, x2, y2, r), smooth=True, **kw)


def glow_text(canvas, x, y, text, font, colour, glow, tags=(), anchor="w"):
    """Fake neon glow: the text drawn several times around itself in a dim
    colour, then once on top in the bright colour."""
    for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)]:
        canvas.create_text(x + dx, y + dy, text=text, font=font, fill=glow,
                           anchor=anchor, tags=tags)
    return canvas.create_text(x, y, text=text, font=font, fill=colour,
                              anchor=anchor, tags=tags)


def letters_text(c):
    return f"≥ {c[2:]} ETDRS letters" if c.startswith("ge") else f"{c} ETDRS letters"


def short_label(c):
    return f"≥{c[2:]}" if c.startswith("ge") else c


# ----------------------------------------------------------------------------
# Buttons
# ----------------------------------------------------------------------------
class GradientButton(tk.Canvas):
    """Pill-shaped button with a cyan -> violet -> pink gradient, a light
    sweep that runs across it every few seconds and a hover glow."""

    def __init__(self, parent, text, command, width=220, height=48, bg=PANEL):
        super().__init__(parent, width=width, height=height, bg=bg,
                         highlightthickness=0, cursor="hand2")
        self.command, self.w, self.h = command, width, height
        self.cols = [CYAN, VIOLET, PINK]
        r = height / 2
        self.strips = []
        for x in range(width):                     # 1-px strips form the pill
            if x < r:
                half = math.sqrt(max(0.0, r * r - (r - x - 0.5) ** 2))
            elif x > width - r:
                half = math.sqrt(max(0.0, r * r - (x + 0.5 - (width - r)) ** 2))
            else:
                half = r
            s = self.create_line(x, r - half, x, r + half,
                                 fill=gradient(self.cols, x / width))
            self.strips.append(s)
        self.sweep = self.create_polygon(0, 0, 0, 0, 0, 0, 0, 0,
                                         fill="#D9FBFF", outline="")
        self.create_text(width / 2 + 1, height / 2 + 1, text=text, fill="#1A0B33",
                         font=(FONT, 12, "bold"))
        self.create_text(width / 2, height / 2, text=text, fill="#FFFFFF",
                         font=(FONT, 12, "bold"))
        self.hover, self.target, self.job = 0.0, 0.0, None
        self.bind("<Enter>", lambda e: self._go(1.0))
        self.bind("<Leave>", lambda e: self._go(0.0))
        self.bind("<ButtonRelease-1>", lambda e: self.command())
        self.after(800, self._run_sweep)

    def _go(self, target):
        self.target = target
        if self.job is None:
            self._step()

    def _step(self):
        self.hover += (self.target - self.hover) * 0.3
        if abs(self.target - self.hover) < 0.02:
            self.hover = self.target
        for x, s in enumerate(self.strips):
            self.itemconfig(s, fill=blend(gradient(self.cols, x / self.w),
                                          "#FFFFFF", 0.22 * self.hover))
        self.job = None if self.hover == self.target else self.after(FRAME_MS, self._step)

    def _run_sweep(self):
        t0 = time.perf_counter()

        def frame():
            t = (time.perf_counter() - t0) / 0.7
            if t > 1:
                self.coords(self.sweep, 0, 0, 0, 0, 0, 0, 0, 0)
                self.after(2600, self._run_sweep)
                return
            x = -40 + (self.w + 80) * ease_out_cubic(t)
            lo, hi = self.h / 2, self.w - self.h / 2
            xs = [max(lo, min(hi, v)) for v in (x, x + 12, x + 4, x - 8)]
            self.coords(self.sweep, xs[0], 4, xs[1], 4, xs[2], self.h - 4,
                        xs[3], self.h - 4)
            self.after(FRAME_MS, frame)
        frame()


class GhostButton(tk.Canvas):
    """Dark pill button whose border lights up in neon on hover."""

    def __init__(self, parent, text, command, width=120, height=42, bg=PANEL):
        super().__init__(parent, width=width, height=height, bg=bg,
                         highlightthickness=0, cursor="hand2")
        self.command = command
        self.shape = rounded_rect(self, 2, 2, width - 2, height - 2, height / 2 - 2,
                                  fill=PANEL_2, outline=BORDER, width=2)
        self.label = self.create_text(width / 2, height / 2, text=text, fill=TEXT,
                                      font=(FONT, 10, "bold"))
        self.t, self.target, self.job = 0.0, 0.0, None
        self.bind("<Enter>", lambda e: self._go(1.0))
        self.bind("<Leave>", lambda e: self._go(0.0))
        self.bind("<ButtonRelease-1>", lambda e: self.command())

    def _go(self, target):
        self.target = target
        if self.job is None:
            self._step()

    def _step(self):
        self.t += (self.target - self.t) * 0.3
        if abs(self.target - self.t) < 0.02:
            self.t = self.target
        self.itemconfig(self.shape, outline=blend(BORDER, CYAN, self.t),
                        fill=blend(PANEL_2, "#18264A", self.t))
        self.itemconfig(self.label, fill=blend(TEXT, CYAN, self.t))
        self.job = None if self.t == self.target else self.after(FRAME_MS, self._step)


# ----------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------
class RetinaVisionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.withdraw()                            # hidden until the splash ends
        self.configure(bg=BG)
        self._show_splash()

        self.model, self.meta = load_model_and_metadata()
        self.classes = self.meta["classes"]
        self.colour = {c: CLASS_COLOURS[i % len(CLASS_COLOURS)]
                       for i, c in enumerate(self.classes)}
        self.test_df = (pd.read_csv(config.TEST_CSV)
                        if config.TEST_CSV.exists() else None)
        self.vars, self.inputs = {}, {}
        self.anim_job = None
        self.needle_angle = 90.0
        self.particles = []
        self.frame_no = 0

        self.title("RetinaVision · Visual Acuity Group Predictor")
        h = min(760, self.winfo_screenheight() - 70)
        self.geometry(f"1300x{h}")
        self.minsize(1120, 640)
        self._style()

        self._build_header()
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=18, pady=(14, 6))
        self._build_form(body)
        self._build_results(body)
        tk.Label(self, bg=BG, fg=FAINT, font=(FONT, 8),
                 text=("Academic ML project · Moorfields AMD OCT dataset · "
                       "decision-support demo only, not a medical diagnosis")
                 ).pack(pady=(0, 6))

        self.reset_defaults()
        self.after(1500, self._open_main)

    # ------------------------------------------------------------- splash
    def _show_splash(self):
        sp = tk.Toplevel(self)
        sp.overrideredirect(True)
        sp.configure(bg=BG)
        w, h = 420, 260
        x = (sp.winfo_screenwidth() - w) // 2
        y = (sp.winfo_screenheight() - h) // 2
        sp.geometry(f"{w}x{h}+{x}+{y}")
        c = tk.Canvas(sp, width=w, height=h, bg=BG, highlightthickness=1,
                      highlightbackground=VIOLET)
        c.pack()
        cx, cy = w / 2, 105
        rings = [c.create_arc(cx - r, cy - r, cx + r, cy + r, start=0, extent=90,
                              style="arc", outline=col, width=3)
                 for r, col in [(58, CYAN), (48, VIOLET), (38, PINK)]]
        c.create_oval(cx - 26, cy - 26, cx + 26, cy + 26, fill="#0B3B5A", outline=CYAN, width=2)
        pupil = c.create_oval(cx - 10, cy - 10, cx + 10, cy + 10, fill=BG, outline="")
        c.create_oval(cx + 6, cy - 16, cx + 14, cy - 8, fill="#E8FDFF", outline="")
        glow_text(c, cx, 200, "RetinaVision", (FONT_BLACK, 22), TEXT, "#2A1F5C",
                  anchor="center")
        status = c.create_text(cx, 232, text="loading model", fill=MUTED,
                               font=(FONT, 10))
        self.splash, t0 = sp, time.perf_counter()

        def spin():
            if not sp.winfo_exists():
                return
            t = time.perf_counter() - t0
            for i, ring in enumerate(rings):
                c.itemconfig(ring, start=(t * (220 + 90 * i) * (-1) ** i) % 360)
            r = 9 + 4 * math.sin(t * 5)
            c.coords(pupil, cx - r, cy - r, cx + r, cy + r)
            c.itemconfig(status, text="loading model" + "." * (int(t * 4) % 4))
            sp.after(FRAME_MS, spin)
        spin()
        sp.update()

    def _open_main(self):
        self.splash.destroy()
        self.deiconify()
        self.lift()
        self._animate_header()
        self._animate_strip()
        self.after(200, self._intro_sweep)

    # ------------------------------------------------------------ styling
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("Neon.TCombobox", fieldbackground=PANEL_2, background=PANEL_2,
                    foreground=TEXT, arrowcolor=CYAN, bordercolor=BORDER,
                    lightcolor=PANEL_2, darkcolor=PANEL_2, padding=5,
                    selectbackground=PANEL_2, selectforeground=TEXT)
        s.map("Neon.TCombobox",
              fieldbackground=[("readonly", PANEL_2)],
              foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", PANEL_2)],
              selectforeground=[("readonly", TEXT)],
              bordercolor=[("focus", CYAN), ("hover", VIOLET)],
              arrowcolor=[("active", PINK)])
        s.configure("Neon.Vertical.TScrollbar", troughcolor=PANEL,
                    background="#1C2650", bordercolor=PANEL, arrowcolor=MUTED,
                    lightcolor="#1C2650", darkcolor="#1C2650")
        self.option_add("*TCombobox*Listbox.background", PANEL_2)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", VIOLET)
        self.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
        self.option_add("*TCombobox*Listbox.font", (FONT, 10))

    # ------------------------------------------------------------- header
    def _build_header(self):
        self.header = tk.Canvas(self, height=100, bg=BG, highlightthickness=0)
        self.header.pack(fill="x")
        self.header.bind("<Configure>", lambda e: self._draw_header())

    def _draw_header(self):
        h = self.header
        h.delete("all")
        w = max(h.winfo_width(), 400)
        self.hw = w
        stops = ["#070A17", "#140C35", "#0B1F45", "#160B33", "#070A17"]
        for i in range(160):                       # gradient background
            h.create_rectangle(i * w / 160, 0, (i + 1) * w / 160 + 1, 100,
                               fill=gradient(stops, i / 159), outline="", tags="bg")
        for i in range(3):                         # neon bottom line
            h.create_line(0, 99 - i, w, 99 - i,
                          fill=blend(BG, VIOLET, [0.9, 0.35, 0.12][i]), tags="bg")
        # particles for the moving network
        if not self.particles:
            rnd = random.Random(7)
            self.particles = [[rnd.uniform(0, w), rnd.uniform(0, 96),
                               rnd.uniform(-0.45, 0.45), rnd.uniform(-0.25, 0.25)]
                              for _ in range(34)]

        # iris logo
        cx, cy = 58, 50
        self.logo_c = (cx, cy)
        h.create_oval(cx - 36, cy - 36, cx + 36, cy + 36, outline="#1B2A5C", width=1, tags="fg")
        self.ring1 = h.create_arc(cx - 32, cy - 32, cx + 32, cy + 32, start=0, extent=80,
                                  style="arc", outline=CYAN, width=3, tags="fg")
        self.ring2 = h.create_arc(cx - 32, cy - 32, cx + 32, cy + 32, start=180, extent=80,
                                  style="arc", outline=PINK, width=3, tags="fg")
        self.ring3 = h.create_arc(cx - 25, cy - 25, cx + 25, cy + 25, start=90, extent=60,
                                  style="arc", outline=VIOLET, width=2, tags="fg")
        h.create_oval(cx - 18, cy - 18, cx + 18, cy + 18, fill="#0B3B5A",
                      outline=CYAN, width=2, tags="fg")
        h.create_oval(cx - 12, cy - 12, cx + 12, cy + 12, fill="#0E5E7A",
                      outline="", tags="fg")
        self.pupil = h.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, fill=BG,
                                   outline="", tags="fg")
        h.create_oval(cx + 4, cy - 11, cx + 10, cy - 5, fill="#E8FDFF",
                      outline="", tags="fg")

        glow_text(h, 112, 38, "RetinaVision", (FONT_BLACK, 24), TEXT, "#2B2066",
                  tags="fg")
        h.create_text(114, 70, anchor="w", fill="#A9B6E0", font=(FONT, 10),
                      text="AI visual-acuity prediction from retinal OCT biomarkers",
                      tags="fg")

        # info chips on the right
        f1 = self.meta["cv_scores"].get("f1_macro_mean", float("nan"))
        chips = [(f"MODEL  {self.meta['model_name'].upper()}", CYAN),
                 (f"CV MACRO-F1  {f1:.3f}", VIOLET),
                 (f"{len(self.classes)} VA GROUPS", PINK)]
        x = w - 22
        for text, col in reversed(chips):
            tw = 7.4 * len(text) + 30
            rounded_rect(h, x - tw, 34, x, 64, 15, fill=blend(BG, col, 0.10),
                         outline=blend(BG, col, 0.75), width=1, tags="fg")
            h.create_oval(x - tw + 12, 46, x - tw + 18, 52, fill=col, outline="", tags="fg")
            h.create_text(x - tw / 2 + 6, 49, text=text, fill=TEXT,
                          font=(FONT, 8, "bold"), tags="fg")
            x -= tw + 10

    def _animate_header(self):
        """Moving particle network + spinning iris rings (runs forever)."""
        if not hasattr(self, "ring1"):              # header not drawn yet
            self.after(50, self._animate_header)
            return
        h = self.header
        self.frame_no += 1
        w = getattr(self, "hw", 1300)
        h.delete("net")
        pts = self.particles
        for p in pts:
            p[0] += p[2]
            p[1] += p[3]
            if p[0] < 0 or p[0] > w:
                p[2] *= -1
            if p[1] < 2 or p[1] > 96:
                p[3] *= -1
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dx, dy = pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]
                d = math.hypot(dx, dy)
                if d < 120:
                    col = blend(BG, gradient([CYAN, VIOLET, PINK], pts[i][0] / w),
                                0.55 * (1 - d / 120))
                    h.create_line(pts[i][0], pts[i][1], pts[j][0], pts[j][1],
                                  fill=col, tags="net")
        for x, y, _, _ in pts:
            col = gradient([CYAN, VIOLET, PINK], x / w)
            h.create_oval(x - 1.8, y - 1.8, x + 1.8, y + 1.8, fill=col,
                          outline="", tags="net")
        h.tag_raise("net", "bg")
        h.tag_raise("fg")

        a = self.frame_no * 3
        cx, cy = self.logo_c
        h.itemconfig(self.ring1, start=a % 360)
        h.itemconfig(self.ring2, start=(a + 180) % 360)
        h.itemconfig(self.ring3, start=(-a * 1.6) % 360)
        r = 5.5 + 2.0 * math.sin(self.frame_no / 10)
        h.coords(self.pupil, cx - r, cy - r, cx + r, cy + r)
        self.after(33, self._animate_header)

    # --------------------------------------------------------------- form
    def _build_form(self, parent):
        card = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER,
                        highlightthickness=1)
        card.pack(side="left", fill="both", expand=True)

        top = tk.Frame(card, bg=PANEL)
        top.pack(fill="x", padx=22, pady=(16, 2))
        tk.Label(top, text="Patient parameters", bg=PANEL, fg=TEXT,
                 font=(FONT, 15, "bold")).pack(side="left")
        tk.Label(top, text="empty field = unknown · filled automatically",
                 bg=PANEL, fg=FAINT, font=(FONT, 9)).pack(side="right")

        area = tk.Frame(card, bg=PANEL)
        area.pack(fill="both", expand=True, padx=(22, 6))
        canvas = tk.Canvas(area, bg=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(area, orient="vertical", command=canvas.yview,
                           style="Neon.Vertical.TScrollbar")
        self.form = tk.Frame(canvas, bg=PANEL)
        self.form.bind("<Configure>",
                       lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.form, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        wheel = lambda e: canvas.yview_scroll(int(-e.delta / 120), "units")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        num = self.meta["numeric_features"]
        sections = [
            ("PATIENT & EYE", self.meta["categorical_features"], "cat", CYAN),
            ("OCT BIOMARKERS & VISIT", [f for f in num if not f["is_binary"]], "num", VIOLET),
            ("BINARY BIOMARKERS", [f for f in num if f["is_binary"]], "bin", PINK),
        ]
        row = 0
        for title, feats, kind, col in sections:
            if not feats:
                continue
            head = tk.Canvas(self.form, width=740, height=26, bg=PANEL,
                             highlightthickness=0)
            head.grid(row=row, column=0, columnspan=3, sticky="w", pady=(12, 0))
            head.create_oval(2, 9, 10, 17, fill=col, outline="")
            head.create_oval(0, 7, 12, 19, outline=blend(PANEL, col, 0.4))
            head.create_text(22, 13, anchor="w", text=title, fill=col,
                             font=(FONT, 9, "bold"))
            x0 = 36 + tkfont.Font(family=FONT, size=9, weight="bold").measure(title)
            for i in range(160):                    # fading neon rule
                step = (720 - x0) / 160
                head.create_line(x0 + i * step, 13, x0 + (i + 1) * step, 13,
                                 fill=blend(blend(PANEL, col, 0.5), PANEL, i / 159))
            row += 1
            for i, f in enumerate(feats):          # 3 fields per line
                cell = tk.Frame(self.form, bg=PANEL)
                cell.grid(row=row + i // 3, column=i % 3, sticky="nw",
                          padx=(0, 22), pady=5)
                self._add_field(cell, f, kind)
            row += (len(feats) + 2) // 3

        bar = tk.Frame(card, bg=PANEL)
        bar.pack(fill="x", padx=22, pady=(4, 16))
        rule = tk.Canvas(bar, height=2, bg=PANEL, highlightthickness=0)
        rule.pack(fill="x", pady=(0, 14))
        rule.bind("<Configure>", lambda e: self._draw_rule(rule))
        GradientButton(bar, "Predict VA group", self.on_predict).pack(side="left")
        GhostButton(bar, "Random test patient", self.load_example,
                    width=184).pack(side="left", padx=(16, 0))
        GhostButton(bar, "Reset", self.reset_defaults, width=96).pack(side="left", padx=(10, 0))
        GhostButton(bar, "Clear", self.clear, width=96).pack(side="left", padx=(10, 0))

    @staticmethod
    def _draw_rule(c):
        c.delete("all")
        w = c.winfo_width()
        for i in range(0, w, 3):
            c.create_line(i, 1, i + 3, 1, fill=blend(
                PANEL, gradient([CYAN, VIOLET, PINK], i / max(w, 1)),
                0.6 * (1 - abs(i / max(w, 1) - 0.5) * 1.6)))

    def _add_field(self, cell, f, kind):
        name = f["name"]
        var = tk.StringVar()
        self.vars[name] = var
        tk.Label(cell, text=name, bg=PANEL, fg=TEXT,
                 font=(FONT, 10, "bold")).pack(anchor="w")
        tk.Label(cell, text=FEATURE_INFO.get(name, ""), bg=PANEL, fg=MUTED,
                 font=(FONT, 8)).pack(anchor="w")
        if kind in ("cat", "bin"):
            values = f["categories"] if kind == "cat" else list(BINARY_LABELS)
            w = ttk.Combobox(cell, textvariable=var, values=values, state="readonly",
                             width=21, style="Neon.TCombobox", font=(FONT, 10))
            hint = None if kind == "cat" else "0 = absent · 1 = present"
        else:
            w = tk.Entry(cell, textvariable=var, width=23, bg=PANEL_2, fg=TEXT,
                         insertbackground=CYAN, relief="flat", font=(FONT, 11),
                         highlightthickness=1, highlightbackground=BORDER,
                         highlightcolor=CYAN, selectbackground=VIOLET)
            hint = f"range {fmt_hint(f['min'])} – {fmt_hint(f['max'])}"
            w.bind("<Enter>", lambda e, x=w: x.configure(
                highlightbackground=VIOLET) if x.cget("highlightbackground") != ERROR else None)
            w.bind("<Leave>", lambda e, x=w: x.configure(
                highlightbackground=BORDER) if x.cget("highlightbackground") != ERROR else None)
        w.pack(anchor="w", pady=(4, 2), ipady=5 if kind == "num" else 0)
        if hint:
            tk.Label(cell, text=hint, bg=PANEL, fg=FAINT,
                     font=(FONT, 8)).pack(anchor="w")
        self.inputs[name] = w

    # ------------------------------------------------------------ results
    def _build_results(self, parent):
        card = tk.Frame(parent, bg=PANEL, width=440, highlightbackground=BORDER,
                        highlightthickness=1)
        card.pack(side="right", fill="y", padx=(16, 0))
        card.pack_propagate(False)

        # shimmering neon strip on top of the card
        self.strip = tk.Canvas(card, height=3, bg=PANEL, highlightthickness=0)
        self.strip.pack(fill="x")
        self.strip_items = [self.strip.create_rectangle(i * 8, 0, i * 8 + 8, 3,
                                                        outline="", fill=CYAN)
                            for i in range(56)]

        tk.Label(card, text="Prediction", bg=PANEL, fg=TEXT,
                 font=(FONT, 15, "bold")).pack(anchor="w", padx=22, pady=(12, 0))

        # ---- neon gauge ----
        self.gauge = tk.Canvas(card, width=400, height=212, bg=PANEL,
                               highlightthickness=0)
        self.gauge.pack(pady=(0, 0))
        g = self.gauge
        self.g_cx, self.g_cy, self.g_r = 200, 190, 132
        cx, cy, r = self.g_cx, self.g_cy, self.g_r
        for k in range(0, 181, 6):                 # tick marks
            a = math.radians(k)
            r1, r2 = r + 18, r + (25 if k % 30 == 0 else 21)
            g.create_line(cx + r1 * math.cos(a), cy - r1 * math.sin(a),
                          cx + r2 * math.cos(a), cy - r2 * math.sin(a),
                          fill=BORDER if k % 30 else "#3A4A80", width=2 if k % 30 == 0 else 1)
        n = len(self.classes)
        span = 180 / n
        self.seg, self.seg_glow, self.seg_dim = {}, {}, {}
        for i, c in enumerate(self.classes):
            start = 180 - (i + 1) * span
            col = self.colour[c]
            self.seg_dim[c] = blend(col, PANEL, 0.6)
            self.seg_glow[c] = g.create_arc(cx - r, cy - r, cx + r, cy + r,
                                            start=start + 1.5, extent=span - 3,
                                            style="arc", width=34,
                                            outline=blend(PANEL, col, 0.06))
            self.seg[c] = g.create_arc(cx - r, cy - r, cx + r, cy + r,
                                       start=start + 1.5, extent=span - 3,
                                       style="arc", width=18, outline=self.seg_dim[c])
            mid = math.radians(start + span / 2)
            g.create_text(cx + (r + 42) * math.cos(mid), cy - (r + 42) * math.sin(mid),
                          text=short_label(c), fill=MUTED, font=(FONT, 9, "bold"))
        g.create_text(cx - r - 4, cy + 14, text="worse", fill=FAINT, font=(FONT, 8))
        g.create_text(cx + r + 4, cy + 14, text="better", fill=FAINT, font=(FONT, 8))
        self.needle_glow = g.create_line(0, 0, 0, 0, width=9, capstyle="round",
                                         fill=blend(PANEL, CYAN, 0.25))
        self.needle = g.create_polygon(0, 0, 0, 0, 0, 0, fill="#FFFFFF", outline="")
        g.create_oval(cx - 14, cy - 14, cx + 14, cy + 14, fill=PANEL_2,
                      outline=blend(PANEL, CYAN, 0.4), width=4)
        self.hub = g.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, fill=CYAN, outline="")
        self._draw_needle(90)

        # ---- result text ----
        self.res_main = tk.Label(card, text="—", bg=PANEL, fg=MUTED,
                                 font=(FONT_BLACK, 28))
        self.res_main.pack(pady=(0, 0))
        self.res_sub = tk.Label(card, text="enter parameters and press Predict",
                                bg=PANEL, fg=MUTED, font=(FONT, 10))
        self.res_sub.pack()
        self.badge = tk.Label(card, text="", bg=PANEL, fg=MUTED,
                              font=(FONT, 9, "bold"), padx=12, pady=3)
        self.badge.pack(pady=(6, 0))

        # ---- probability bars ----
        tk.Label(card, text="CLASS PROBABILITIES", bg=PANEL, fg=VIOLET,
                 font=(FONT, 9, "bold")).pack(anchor="w", padx=24, pady=(10, 2))
        self.bars = {}
        for c in reversed(self.classes):            # best vision on top
            cv = tk.Canvas(card, width=400, height=30, bg=PANEL, highlightthickness=0)
            cv.pack(pady=1)
            cv.create_text(6, 15, anchor="w", fill=MUTED, font=(FONT, 10, "bold"),
                           text=short_label(c))
            name = cv.create_text(56, 15, anchor="w", fill=TEXT, font=(FONT, 10),
                                  text=CLASS_NAMES.get(c, c))
            rounded_rect(cv, 172, 10, 340, 20, 5, fill=PANEL_2, outline="")
            glow = rounded_rect(cv, 170, 7, 171, 23, 8, fill=PANEL, outline="")
            fill = rounded_rect(cv, 172, 10, 173, 20, 5, fill=self.colour[c], outline="")
            pct = cv.create_text(394, 15, anchor="e", fill=MUTED,
                                 font=(FONT, 10, "bold"), text="")
            self.bars[c] = {"cv": cv, "fill": fill, "glow": glow, "pct": pct, "name": name}

        self.status = tk.Label(card, text="", bg=PANEL, fg=WARN, wraplength=390,
                               justify="left", font=(FONT, 8))
        self.status.pack(anchor="w", padx=24, pady=(6, 0))

    def _animate_strip(self):
        """Colours flowing along the neon strip on the prediction card."""
        t = time.perf_counter()
        for i, item in enumerate(self.strip_items):
            self.strip.itemconfig(item, fill=gradient(
                [CYAN, VIOLET, PINK, VIOLET, CYAN], ((i / 56) + t * 0.25) % 1.0))
        self.after(40, self._animate_strip)

    # ------------------------------------------------------ gauge drawing
    def _draw_needle(self, angle):
        self.needle_angle = angle
        cx, cy, L = self.g_cx, self.g_cy, self.g_r - 20
        a = math.radians(angle)
        tip = (cx + L * math.cos(a), cy - L * math.sin(a))
        p = math.radians(angle + 90)
        b1 = (cx + 6 * math.cos(p), cy - 6 * math.sin(p))
        b2 = (cx - 6 * math.cos(p), cy + 6 * math.sin(p))
        self.gauge.coords(self.needle, *tip, *b1, *b2)
        self.gauge.coords(self.needle_glow, cx, cy, *tip)

    def _class_angle(self, c):
        i = self.classes.index(c)
        return 180 - (i + 0.5) * 180 / len(self.classes)

    def _light_segment(self, c, t):
        """t=0 dim, t=1 full neon glow."""
        col = self.colour[c]
        self.gauge.itemconfig(self.seg[c], outline=blend(self.seg_dim[c], col, t))
        self.gauge.itemconfig(self.seg_glow[c], outline=blend(PANEL, col, 0.06 + 0.26 * t))

    def _set_bar(self, c, frac):
        b = self.bars[c]
        x2 = 172 + max(10, 168 * frac)
        b["cv"].coords(b["fill"], *rr_points(172, 10, x2, 20, 5))
        b["cv"].coords(b["glow"], *rr_points(170, 7, x2 + 2, 23, 8))
        b["cv"].itemconfig(b["glow"], fill=blend(PANEL, self.colour[c], 0.18 * min(1, frac * 3)))
        b["cv"].itemconfig(b["pct"], text=f"{frac * 100:4.1f}%")

    def _ripple(self, colour):
        """Two neon rings expanding from the gauge hub."""
        cx, cy, g = self.g_cx, self.g_cy, self.gauge
        rings = [g.create_oval(cx, cy, cx, cy, outline=colour, width=3) for _ in range(2)]
        g.tag_raise(self.needle_glow)
        g.tag_raise(self.needle)
        t0 = time.perf_counter()

        def frame():
            t = time.perf_counter() - t0
            if t > 1.3:
                for ring in rings:
                    g.delete(ring)
                return
            for k, ring in enumerate(rings):
                p = max(0.0, min(1.0, (t - k * 0.25) / 0.9))
                rad = 14 + 150 * ease_out_cubic(p)
                g.coords(ring, cx - rad, cy - rad, cx + rad, cy + rad)
                g.itemconfig(ring, outline=blend(colour, PANEL, p),
                             width=max(1, int(4 * (1 - p))))
            self.after(FRAME_MS, frame)
        frame()

    def _intro_sweep(self):
        """'Self-test' sweep of the needle when the app opens."""
        t0 = time.perf_counter()

        def step():
            t = (time.perf_counter() - t0) / 1.6
            if t >= 1:
                self._draw_needle(90)
                for c in self.classes:
                    self._light_segment(c, 0)
                return
            # 0 -> 0.5: sweep left -> right, 0.5 -> 1: return to the middle
            angle = 180 - 180 * math.sin(math.pi * t) if t < 0.5 else \
                90 * ease_out_cubic((t - 0.5) * 2)
            self._draw_needle(angle)
            for c in self.classes:
                d = abs(self._class_angle(c) - angle) / (180 / len(self.classes))
                self._light_segment(c, max(0.0, 1 - d))
            self.after(FRAME_MS, step)
        step()

    # ------------------------------------------------------------ actions
    def _read_form(self):
        return {n: v.get() for n, v in self.vars.items()}

    def _mark_errors(self, message):
        bad = {line.split(":")[0].split(" ")[0] for line in message.splitlines()}
        for name, w in self.inputs.items():
            if not isinstance(w, ttk.Combobox):      # only text boxes
                w.configure(highlightbackground=ERROR if name in bad else BORDER)

    def on_predict(self, true_label=None):
        try:
            out = predict(self.model, self.meta, self._read_form())
        except ValueError as err:
            self._mark_errors(str(err))
            messagebox.showerror("Please check the inputs", str(err))
            return
        self._mark_errors("")
        self._start_animation(out, true_label)

    def _start_animation(self, out, true_label):
        if self.anim_job:
            self.after_cancel(self.anim_job)
        label = out["label"]
        self.anim = {"out": out, "label": label, "true": true_label,
                     "t0": time.perf_counter(), "from": None,
                     "target": self._class_angle(label)}
        for c in self.classes:
            self._light_segment(c, 0)
            b = self.bars[c]
            b["cv"].itemconfig(b["name"], fill=TEXT, font=(FONT, 10))
            b["cv"].itemconfig(b["pct"], fill=MUTED)
            self._set_bar(c, 0)
        self.gauge.itemconfig(self.hub, fill=CYAN)
        self.res_main.config(text="SCANNING", fg=MUTED)
        self.res_sub.config(text="analysing OCT biomarkers", fg=MUTED)
        self.badge.config(text="", bg=PANEL)
        self.status.config(text="")
        self._tick()

    def _tick(self):
        a = self.anim
        t = time.perf_counter() - a["t0"]
        label, colour = a["label"], self.colour[a["label"]]
        probs = a["out"]["probabilities"]
        span = 180 / len(self.classes)

        if t < SCAN_TIME:                                 # phase 1: scanning
            self._draw_needle(90 + 80 * math.sin(t / SCAN_TIME * 2 * math.pi * 1.5))
            for c in self.classes:                        # segment under needle glows
                d = abs(self._class_angle(c) - self.needle_angle) / span
                self._light_segment(c, max(0.0, 1 - d) * 0.8)
            self.gauge.itemconfig(self.hub, fill=gradient([CYAN, VIOLET, PINK, CYAN],
                                                          (t * 2) % 1.0))
            self.res_main.config(text="SCANNING" + "." * (int(t * 6) % 4),
                                 fg=blend(MUTED, CYAN, 0.5 + 0.5 * math.sin(t * 12)))
        else:                                             # phase 2: settle
            if a["from"] is None:
                a["from"] = self.needle_angle
                for c in self.classes:
                    self._light_segment(c, 0)
                self.res_main.config(text=label)
                self.res_sub.config(text=f"{CLASS_NAMES.get(label, label)}  ·  "
                                         f"{letters_text(label)}")
            p = min(1.0, (t - SCAN_TIME) / SETTLE_TIME)
            self._draw_needle(a["from"] + (a["target"] - a["from"]) * ease_out_back(p))
            e = ease_out_cubic(p)
            for c in self.classes:
                self._set_bar(c, probs.get(c, 0.0) * e)
            self._light_segment(label, e)
            self.gauge.itemconfig(self.hub, fill=blend(CYAN, colour, e))
            self.gauge.itemconfig(self.needle_glow, fill=blend(PANEL, colour, 0.3 * e + 0.1))
            self.res_main.config(fg=blend(PANEL, colour, min(1.0, p * 1.6)))
            self.res_sub.config(fg=blend(PANEL, TEXT, min(1.0, p * 1.6)))
            if p >= 1.0:
                self._finish()
                return
        self.anim_job = self.after(FRAME_MS, self._tick)

    def _finish(self):
        a = self.anim
        self.anim_job = None
        label = a["label"]
        col = self.colour[label]
        probs = a["out"]["probabilities"]
        b = self.bars[label]
        b["cv"].itemconfig(b["name"], fill=col, font=(FONT, 10, "bold"))
        b["cv"].itemconfig(b["pct"], fill=col)
        self._ripple(col)
        conf = probs.get(label, 0.0) * 100
        self.res_sub.config(text=f"{CLASS_NAMES.get(label, label)}  ·  "
                                 f"{letters_text(label)}  ·  confidence {conf:.1f}%")
        if a["true"] is not None:
            ok = str(a["true"]).strip() == label
            self.badge.config(
                text=(f"ACTUAL GROUP  {a['true']}   " + ("✓ MATCH" if ok else "✗ DIFFERENT")),
                bg=blend(PANEL, OK if ok else ERROR, 0.16), fg=OK if ok else ERROR)
        warns = a["out"]["warnings"]
        self.status.config(text="\n".join("⚠  " + w for w in warns[:3]))

    def load_example(self):
        if self.test_df is None or self.test_df.empty:
            messagebox.showinfo("No test data", "data/test.csv was not found.")
            return
        row = self.test_df.sample(1).iloc[0]
        for name, value in row_to_raw(row, self.meta).items():
            self.vars[name].set(value)
        self.on_predict(true_label=row.get(config.TARGET_COL))

    def reset_defaults(self):
        for name, value in default_values(self.meta).items():
            self.vars[name].set(value)
        self._clear_result()

    def clear(self):
        for var in self.vars.values():
            var.set("")
        self._clear_result()

    def _clear_result(self):
        if self.anim_job:
            self.after_cancel(self.anim_job)
            self.anim_job = None
        self._mark_errors("")
        self.res_main.config(text="—", fg=MUTED)
        self.res_sub.config(text="enter parameters and press Predict", fg=MUTED)
        self.badge.config(text="", bg=PANEL)
        self.status.config(text="")
        self.gauge.itemconfig(self.hub, fill=CYAN)
        self.gauge.itemconfig(self.needle_glow, fill=blend(PANEL, CYAN, 0.25))
        for c in self.classes:
            self._light_segment(c, 0)
            b = self.bars[c]
            b["cv"].itemconfig(b["name"], fill=TEXT, font=(FONT, 10))
            b["cv"].itemconfig(b["pct"], fill=MUTED)
            self._set_bar(c, 0)
            b["cv"].itemconfig(b["pct"], text="")
        self._draw_needle(90)


if __name__ == "__main__":
    try:
        app = RetinaVisionApp()
    except FileNotFoundError as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Model not found", str(e))
        raise SystemExit(1)
    app.mainloop()
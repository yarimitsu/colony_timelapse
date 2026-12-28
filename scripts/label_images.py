#!/usr/bin/env python3
"""
Label murre attendance by eye, one image at a time.

    python scripts/label_images.py             open the labeling window
    python scripts/label_images.py --summary   print counts, and how often the current model agrees with you
    python scripts/label_images.py --recheck   label a short list a second time (labels/recheck_list.csv), without seeing
                                               your first answer. Saved to labels/recheck.csv; labels.csv is not touched
    python scripts/label_images.py --targeted  label the extra images from scripts/make_targeted_sample.py. Saved to
                                               labels/labels_targeted.csv and labels/eggs_targeted.csv
    python scripts/label_images.py --targeted --recheck   second look at some of the extra images (recheck_targeted_list.csv).
                                               Saved to labels/recheck_targeted.csv

Draw the images first with scripts/make_label_sample.py. Every click is saved at once to labels/labels.csv, so you can
stop at any time and carry on later. The current model's answer is never shown while labeling, so it cannot sway you.

Rule (Yumi, 2026-12-23): only murres on the foreground ledge count. Birds in the background are ignored.

Keys: 1 Zero, 2 less than half, 3 more than half, 4 can't tell, left/right arrow to move.
D darkens the image, which brings out birds washed out by glare; press it again to go back.
Mouse: wheel to zoom, drag to move around when zoomed in.
Eggs: left-click a whole egg, right-click a broken one, click a mark again to remove it. Saved to labels/eggs.csv, one
row per egg, with x and y as fractions of the image (0,0 is the top left corner). Mark eggs before choosing the
attendance class, because choosing moves on to the next image.
"""

import argparse
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

import pandas as pd
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "labels" / "sample.csv"
LABELS = ROOT / "labels" / "labels.csv"
RECHECK_LIST = ROOT / "labels" / "recheck_list.csv"
RECHECK = ROOT / "labels" / "recheck.csv"
EGGS = ROOT / "labels" / "eggs.csv"
# The extra images were picked, not drawn at random, so they and their labels stay apart from the random sample
SAMPLE_TARGETED = ROOT / "labels" / "sample_targeted.csv"
LABELS_TARGETED = ROOT / "labels" / "labels_targeted.csv"
EGGS_TARGETED = ROOT / "labels" / "eggs_targeted.csv"
RECHECK_LIST_TARGETED = ROOT / "labels" / "recheck_targeted_list.csv"
RECHECK_TARGETED = ROOT / "labels" / "recheck_targeted.csv"
IMAGES = ROOT / "processed_images" / "label_sample"

# Saved name (same as the model's classes), button text, button color, text color. Colors match the attendance plot.
CLASSES = [
    ("Zero", "1   Zero", "#440154", "white"),
    ("Few_Half", "2   Less than half", "#21908C", "white"),
    ("Many_All", "3   More than half", "#FDE725", "black"),
    ("Unreadable", "4   Can't tell", "#777777", "white"),
]

# The 2017 camera was wide-angle and the colony is a small part of the frame, so start zoomed in on it.
# Fractions of the image: left, top, right, bottom. The wheel zooms back out to the whole frame.
START_VIEW = {2017: (0.23, 0.08, 0.79, 0.64)}
FULL_VIEW = (0.0, 0.0, 1.0, 1.0)
# After the 2020 camera tipped, the ledge is only the top of the frame. Used in the second look at the extra images.
TIPPED_2020, TIPPED_VIEW = "2020-08-26 12:16:30", (0.0, 0.0, 1.0, 0.5)
DARKEN = [round(255 * (v / 255) ** 2.5) for v in range(256)] * 3


# Type of egg -> color of its mark
EGG_COLORS = {"whole": "#00E5FF", "broken": "#FF5252"}
MARK_RADIUS = 11   # pixels on screen; clicking inside a mark removes it
DRAG_START = 5     # pixels the pointer must travel before a press counts as a drag and not a click


def save_csv(table, path):
    """Write beside the target, then swap in one step, so a crash cannot leave half a file."""
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(path)


class Labels:
    """The labels file: one row per labeled image, rewritten safely after every change."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = {}  # id -> (label, time labeled)
        if self.path.exists():
            df = pd.read_csv(self.path, dtype=str, keep_default_na=False)
            self.data = {r.id: (r.label, r.labeled_at) for r in df.itertuples()}

    def get(self, image_id):
        return self.data.get(image_id, ("", ""))[0]

    def set(self, sample, image_id, label):
        old = self.data.get(image_id)
        self.data[image_id] = (label, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        try:
            self._write(sample)
        except OSError:
            # Put things back so the screen never shows a label that is not on disk
            if old is None:
                del self.data[image_id]
            else:
                self.data[image_id] = old
            raise

    def _write(self, sample):
        done = sample[sample["id"].isin(list(self.data))]
        missing = set(self.data) - set(done["id"])
        if missing:
            raise OSError(f"{len(missing)} labeled images are not in the image list")
        out = done[["id", "year", "datetime", "source", "frame"]].copy()
        out["label"] = [self.data[i][0] for i in out["id"]]
        out["labeled_at"] = [self.data[i][1] for i in out["id"]]
        save_csv(out, self.path)


class Eggs:
    """The eggs file: one row per marked egg, rewritten safely after every change."""

    COLUMNS = ["id", "year", "datetime", "source", "frame", "egg", "type", "x", "y", "marked_at"]

    def __init__(self, path):
        self.path = Path(path)
        self.data = {}  # image id -> list of (type, x, y, time marked)
        if self.path.exists():
            for r in pd.read_csv(self.path, dtype={"id": str}).itertuples():
                self.data.setdefault(r.id, []).append((r.type, float(r.x), float(r.y), r.marked_at))

    def get(self, image_id):
        return self.data.get(image_id, [])

    def add(self, sample, image_id, kind, x, y):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._replace(sample, image_id, self.get(image_id) + [(kind, round(x, 5), round(y, 5), now)])

    def remove(self, sample, image_id, number):
        self._replace(sample, image_id, [e for k, e in enumerate(self.get(image_id)) if k != number])

    def _replace(self, sample, image_id, eggs):
        """Save first and keep the change only if that worked, so the screen always matches the file."""
        data = {**self.data, image_id: eggs}
        info = sample.set_index("id")
        missing = {i for i, e in data.items() if e} - set(info.index)
        if missing:
            raise OSError(f"{len(missing)} images with eggs are not in the image list")
        rows = [(i, info.at[i, "year"], info.at[i, "datetime"], info.at[i, "source"], info.at[i, "frame"], n, *egg)
                for i in sorted(data) for n, egg in enumerate(data[i], start=1)]
        save_csv(pd.DataFrame(rows, columns=self.COLUMNS), self.path)
        self.data = data


class App:
    def __init__(self, root, sample, labels, eggs, zoom_tipped=False):
        self.root, self.sample, self.labels, self.eggs = root, sample, labels, eggs
        self.zoom_tipped, self.dark = zoom_tipped, False
        self.press = None  # where the left button went down, while it is held
        self.photo = self.img = None
        self.view = FULL_VIEW
        self.pos = 0

        root.title("Marker camera labeling")
        root.minsize(900, 600)

        # The bars are packed before the image so they always keep their space on a small screen
        top = tk.Frame(root)
        top.pack(side="top", fill="x", padx=10, pady=4)
        self.status = tk.Label(top, font=("Segoe UI", 12), anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        years = ["All years"] + [str(y) for y in sorted(sample["year"].unique())]
        self.year = tk.StringVar(value=years[0])
        tk.OptionMenu(top, self.year, *years, command=lambda _: self.choose_year()).pack(side="right")

        bar = tk.Frame(root)
        bar.pack(side="bottom", fill="x", padx=10, pady=8)
        tk.Label(root, text="How much of the FOREGROUND ledge has murres?   (Ignore background birds. Zero = none; even one is Less than half)",
                 font=("Segoe UI", 13)).pack(side="bottom")
        tk.Label(root, text="Second look: attendance only, eggs are switched off   D = darken glare   wheel = zoom   drag = move" if eggs is None else
                            "Eggs first:  left-click = whole   right-click = broken   click a mark again = remove   "
                            "D = darken glare   wheel = zoom   drag = move", font=("Segoe UI", 11), fg="#555555").pack(side="bottom")
        tk.Button(bar, text="< Back", font=("Segoe UI", 13), command=lambda: self.move(-1)).pack(side="left", padx=4)
        self.buttons = {}
        for name, text, color, ink in CLASSES:
            b = tk.Button(bar, text=text, bg=color, fg=ink, activebackground=color, font=("Segoe UI", 15, "bold"),
                          height=2, relief="raised", bd=4, command=lambda n=name: self.choose(n))
            b.pack(side="left", fill="x", expand=True, padx=4)
            self.buttons[name] = b
        tk.Button(bar, text="Skip >", font=("Segoe UI", 13), command=lambda: self.move(1)).pack(side="left", padx=4)

        self.canvas = tk.Canvas(root, bg="black", highlightthickness=0)
        self.canvas.pack(side="top", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<ButtonPress-1>", self.start_press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.end_press)
        self.canvas.bind("<Button-3>", lambda e: self.mark_egg(e, "broken"))

        for key, (name, *_rest) in zip("1234", CLASSES):
            root.bind(key, lambda _e, n=name: self.choose(n))
        for key in "dD":
            root.bind(key, lambda _: self.toggle_dark())
        root.bind("<Left>", lambda _: self.move(-1))
        root.bind("<Right>", lambda _: self.move(1))
        self.choose_year()

    # Moving between images -------------------------------------------------
    def choose_year(self):
        """Limit to one year (or all) and go to the first image without a label."""
        y = self.year.get()
        self.rows = self.sample if y == "All years" else self.sample[self.sample["year"] == int(y)]
        self.rows = self.rows.reset_index(drop=True)
        self.pos = self.next_unlabeled(0)
        self.show()

    def next_unlabeled(self, start):
        """Position of the next image without a label, wrapping round; stays put when all are done."""
        n = len(self.rows)
        for step in range(n):
            k = (start + step) % n
            if not self.labels.get(self.rows["id"][k]):
                return k
        return min(start, n - 1)

    def move(self, step):
        self.pos = max(0, min(len(self.rows) - 1, self.pos + step))
        self.show()

    def choose(self, name):
        image_id = self.rows["id"][self.pos]
        if self.img is None:  # never label an image that could not be displayed
            return
        relabel = bool(self.labels.get(image_id))
        try:
            self.labels.set(self.sample, image_id, name)
        except OSError as err:
            messagebox.showerror("Not saved", f"That label was NOT saved. If {self.labels.path.name} is open in Excel, close it and "
                                              f"click again.\n\n{err}")
            return
        if self.done() == len(self.rows) and not relabel:
            self.show()
            messagebox.showinfo("Finished", f"All {len(self.rows)} images for {self.year.get()} are labeled.")
            return
        # After fixing an old label just step forward; otherwise jump to the next image that needs one
        self.pos = min(self.pos + 1, len(self.rows) - 1) if relabel else self.next_unlabeled(self.pos + 1)
        self.show()

    def done(self):
        return sum(bool(self.labels.get(i)) for i in self.rows["id"])

    # Drawing ---------------------------------------------------------------
    def show(self):
        row = self.rows.iloc[self.pos]
        try:
            with Image.open(IMAGES / row["image"]) as im:
                self.img = im.convert("RGB")
        except OSError as err:
            self.img = None
            messagebox.showerror("Cannot open image", str(err))
        self.view = START_VIEW.get(row["year"], FULL_VIEW)
        if self.zoom_tipped and row["year"] == 2020 and row["datetime"] >= TIPPED_2020:
            self.view = TIPPED_VIEW
        self.dark = False  # every image starts as the camera took it
        self.press = None
        current = self.labels.get(row["id"])
        for name, b in self.buttons.items():
            b.config(relief="sunken" if name == current else "raised")
        self.show_status()
        self.draw()

    def show_status(self):
        row = self.rows.iloc[self.pos]
        current = self.labels.get(row["id"])
        kinds = [e[0] for e in self.eggs.get(row["id"])] if self.eggs else []
        self.status.config(text=f"{row['datetime']}     {self.done()} of {len(self.rows)} labeled"
                                + (f"     this image: {current}" if current else "")
                                + (f"     eggs: {kinds.count('whole')} whole, {kinds.count('broken')} broken" if kinds else ""))

    def toggle_dark(self):
        self.dark = not self.dark
        self.draw()

    def draw(self):
        self.canvas.delete("all")
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.img is None or cw < 10 or ch < 10:
            return
        w, h = self.img.size
        l, t, r, b = self.view
        box = (l * w, t * h, r * w, b * h)
        scale = min(cw / (box[2] - box[0]), ch / (box[3] - box[1]))
        size = (max(1, round((box[2] - box[0]) * scale)), max(1, round((box[3] - box[1]) * scale)))
        shown = self.img.resize(size, Image.Resampling.BILINEAR, box=box)
        self.photo = ImageTk.PhotoImage(shown.point(DARKEN) if self.dark else shown)
        self.corner = ((cw - size[0]) / 2, (ch - size[1]) / 2, size)
        self.canvas.create_image(cw / 2, ch / 2, image=self.photo)
        for n, (kind, x, y, _) in enumerate(self.eggs.get(self.rows["id"][self.pos]) if self.eggs else [], start=1):
            if l <= x <= r and t <= y <= b:
                sx, sy = self.to_screen(x, y)
                # An open ring, so the egg itself stays visible
                self.canvas.create_oval(sx - MARK_RADIUS, sy - MARK_RADIUS, sx + MARK_RADIUS, sy + MARK_RADIUS,
                                        outline=EGG_COLORS[kind], width=2, tags="egg")
                self.canvas.create_text(sx + MARK_RADIUS + 3, sy - MARK_RADIUS, text=f"{n}", anchor="w",
                                        fill=EGG_COLORS[kind], font=("Segoe UI", 10, "bold"), tags="egg")

    # Eggs and moving around the image ---------------------------------------
    def to_screen(self, x, y):
        l, t, r, b = self.view
        x0, y0, size = self.corner
        return x0 + (x - l) / (r - l) * size[0], y0 + (y - t) / (b - t) * size[1]

    def to_image(self, sx, sy):
        """Screen position as fractions of the full image, or None when it is on the black border."""
        l, t, r, b = self.view
        x0, y0, size = self.corner
        fx, fy = (sx - x0) / size[0], (sy - y0) / size[1]
        if not (0 <= fx <= 1 and 0 <= fy <= 1):
            return None
        return l + fx * (r - l), t + fy * (b - t)

    def start_press(self, event):
        self.press = {"x": event.x, "y": event.y, "view": self.view, "dragging": False}

    def drag(self, event):
        if self.press is None or self.img is None:
            return
        dx, dy = event.x - self.press["x"], event.y - self.press["y"]
        if max(abs(dx), abs(dy)) >= DRAG_START:
            self.press["dragging"] = True
        if self.press["dragging"]:
            l, t, r, b = self.press["view"]
            w, h, size = r - l, b - t, self.corner[2]
            l = min(1 - w, max(0, l - dx / size[0] * w))
            t = min(1 - h, max(0, t - dy / size[1] * h))
            self.view = (l, t, l + w, t + h)
            self.draw()

    def end_press(self, event):
        press, self.press = self.press, None
        if press is not None and not press["dragging"]:
            self.mark_egg(event, "whole")

    def mark_egg(self, event, kind):
        """Add an egg where clicked, or remove the mark that is already there."""
        if self.img is None or self.eggs is None:
            return
        spot = self.to_image(event.x, event.y)
        if spot is None:
            return
        image_id = self.rows["id"][self.pos]
        near = []
        for n, (_, x, y, _) in enumerate(self.eggs.get(image_id)):
            sx, sy = self.to_screen(x, y)
            near.append(((sx - event.x) ** 2 + (sy - event.y) ** 2, n))
        try:
            if near and min(near)[0] <= MARK_RADIUS ** 2:
                self.eggs.remove(self.sample, image_id, min(near)[1])
            else:
                self.eggs.add(self.sample, image_id, kind, *spot)
        except OSError as err:
            messagebox.showerror("Not saved", f"That egg was NOT saved. If {self.eggs.path.name} is open in Excel, close it and "
                                              f"click again.\n\n{err}")
            return
        self.show_status()
        self.draw()

    def zoom(self, event):
        """Zoom toward the pointer."""
        if self.img is None:
            return
        l, t, r, b = self.view
        x0, y0, size = self.corner
        fx = min(1, max(0, (event.x - x0) / size[0]))
        fy = min(1, max(0, (event.y - y0) / size[1]))
        k = 0.8 if event.delta > 0 else 1.25
        w, h = min(1, max(0.1, (r - l) * k)), min(1, max(0.1, (b - t) * k))
        px, py = l + fx * (r - l), t + fy * (b - t)
        l = min(1 - w, max(0, px - fx * w))
        t = min(1 - h, max(0, py - fy * h))
        self.view = (l, t, l + w, t + h)
        self.draw()


def load_sample(path=None):
    path = path or SAMPLE
    if not path.exists():
        maker = "make_targeted_sample.py" if path == SAMPLE_TARGETED else "make_label_sample.py"
        sys.exit(f"ERROR: {path.name} does not exist yet. Run: python scripts/{maker}")
    df = pd.read_csv(path, keep_default_na=False, dtype={"id": str})
    # Take one image from every year in turn, so stopping early still leaves the years evenly covered
    return df.assign(turn=df["id"].str[5:].astype(int)).sort_values(["turn", "year"]).drop(columns="turn").reset_index(drop=True)


def summary(sample, labels, eggs):
    df = sample.assign(label=[labels.get(i) for i in sample["id"]])
    done = df[df["label"] != ""]
    print(f"{len(done)} of {len(df)} images labeled\n")
    marked = pd.DataFrame([(i[:4], e[0]) for i, found in eggs.data.items() for e in found], columns=["year", "type"])
    if len(marked):
        with_eggs = sum(bool(found) for found in eggs.data.values())
        print(f"Eggs marked, in {with_eggs} images")
        print(pd.crosstab(marked["year"], marked["type"]).reindex(columns=list(EGG_COLORS), fill_value=0).to_string() + "\n")
    if done.empty:
        return
    names = [c[0] for c in CLASSES]
    print(pd.crosstab(done["year"], done["label"]).reindex(columns=names, fill_value=0).to_string())
    # 2016 and 2017 have no model results yet, and an unreadable frame has no right answer
    both = done[(done["model_class"] != "") & (done["label"] != "Unreadable")]
    if len(both):
        print("\nYour label (rows) against the current model (columns)")
        print(pd.crosstab(both["label"], both["model_class"]).to_string())
        agree = both.assign(agree=both["label"] == both["model_class"]).groupby("year")["agree"].agg(["size", "mean"])
        agree["mean"] = (100 * agree["mean"]).round().astype(int)
        print("\n" + agree.rename(columns={"size": "images", "mean": "agree %"}).to_string())


def main():
    ap = argparse.ArgumentParser(description="Label murre attendance by eye")
    ap.add_argument("--summary", action="store_true", help="print counts and model agreement, then exit")
    ap.add_argument("--recheck", action="store_true", help="label a short list a second time")
    ap.add_argument("--targeted", action="store_true", help="label the extra images in sample_targeted.csv")
    args = ap.parse_args()
    if args.targeted:
        sample, labels, eggs = load_sample(SAMPLE_TARGETED), Labels(LABELS_TARGETED), Eggs(EGGS_TARGETED)
    else:
        sample, labels, eggs = load_sample(), Labels(LABELS), Eggs(EGGS)
    if args.summary:
        summary(sample, labels, eggs)
        return
    if args.recheck:
        chosen, answers = (RECHECK_LIST_TARGETED, RECHECK_TARGETED) if args.targeted else (RECHECK_LIST, RECHECK)
        if not chosen.exists():
            sys.exit(f"ERROR: {chosen} does not exist")
        ids = pd.read_csv(chosen, dtype=str)["id"]
        sample = sample.set_index("id", drop=False).loc[ids].reset_index(drop=True)  # keep the shuffled order of the list
        labels, eggs = Labels(answers), None
    root = tk.Tk()
    try:
        root.state("zoomed")  # fill the screen
    except tk.TclError:
        pass  # only Windows has this
    App(root, sample, labels, eggs, zoom_tipped=args.recheck and args.targeted)
    root.mainloop()


if __name__ == "__main__":
    main()

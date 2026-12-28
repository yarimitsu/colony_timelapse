#!/usr/bin/env python3
"""
Attendance figure for every year in results/v3/: date across, time of day down.

    python scripts/make_plot.py      -> figs/colony_attendance.png
                                        results/attendance_5min.csv   the same data, one row per 5 minutes, for sharing

Each cell is the commonest class in 5 minutes. Three things are drawn differently from the results files, which are not changed:
- ">50%" images that a second model scores as looking empty (score below 1) are drawn as "Unclear", about 0.8% of them. Many are an empty
  ledge in haze or low sun, but some do show murres, so they are not turned into Zero. The cutoff was chosen by eye.
- 2020: after the camera tipped on 26 Aug only the top edge of the ledge is in view, so murres are shown as present or absent.
- 2020: from 10 Sept two cameras overlap. Only the main one is drawn, because it covers the whole period.
2016 and 2017 are video, classified every 2 minutes (scripts/classify_videos.py). They have no score, so nothing there is marked unclear.
"""

from pathlib import Path

import pandas as pd
from plotnine import (
    aes, element_blank, element_text, facet_wrap, geom_rect, geom_text, ggplot, guide_legend, guides, labs, scale_fill_manual, scale_x_datetime,
    scale_y_continuous, scale_y_reverse, theme, theme_bw,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "v3"
PRESENT = "Present, amount unknown"
UNCLEAR = "Unclear"
UNCLEAR_BELOW = 1.0  # score
NAMES = {"Zero": "Zero", "Few_Half": "<50%", "Many_All": ">50%"}
COLORS = {"Zero": "#440154", "<50%": "#21908C", ">50%": "#FDE725", UNCLEAR: "#E8743B", PRESENT: "#B0B0B0"}
LEVELS = list(COLORS)
YEARS = sorted(int(f.name[6:10]) for f in RESULTS.glob("Marker*_attendance_v3.csv"))  # every year that has been classified
TIP_2020 = pd.Timestamp("2020-08-26 12:16:30")
SECOND_CAMERA_2020 = r"[\\/]10[0-2]RECNX[\\/]"
BIN = 5  # minutes
CAPTION = ("White: no usable images (night, or camera not running). Orange: hard to judge, often haze or low sun\n"
           "(not checked for in 2016-2017). Gray: the camera tipped on 26 Aug 2020, so only presence is known.\n"
           "2016-2017 are video from a different view, and 2017 is the least reliable year.")
PAGE = (7.5, 10)  # inches: a letter page with half-inch margins. Text sizes below are what prints at this size


def load():
    parts = []
    for year in YEARS:
        d = pd.read_csv(RESULTS / f"Marker{year}_attendance_v3.csv", usecols=["original_path", "datetime_taken", "top_class", "score"])
        d["dt"] = pd.to_datetime(d["datetime_taken"], errors="coerce")
        lost = d["dt"].isna() | d["top_class"].isna()
        wrong_year = (d["dt"].dt.year != year) & ~lost
        if lost.any() or wrong_year.any():
            print(f"{year}: left out {lost.sum()} images without a class or time, {wrong_year.sum()} dated in another year")
        d = d[~lost & ~wrong_year].copy()
        d["class_name"] = d["top_class"].map(NAMES)
        if d["class_name"].isna().any():
            raise ValueError(f"{year}: unknown class in the results")
        d.loc[(d["class_name"] == ">50%") & (d["score"] < UNCLEAR_BELOW), "class_name"] = UNCLEAR
        if year == 2020:
            second = d["original_path"].str.contains(SECOND_CAMERA_2020)
            print(f"2020: left out {second.sum():,} images from the second camera")
            d = d[~second].copy()
            d.loc[(d["dt"] >= TIP_2020) & (d["class_name"] != "Zero"), "class_name"] = PRESENT
        # Move every year to 2000 so the dates line up. 2000 is a leap year; other years need a day added after February
        d["when"] = d["dt"] + (pd.Timestamp("2000-01-01") - pd.Timestamp(f"{year}-01-01"))
        if year % 4:
            d.loc[d["dt"].dt.month > 2, "when"] += pd.Timedelta(days=1)
        if (d["when"].dt.strftime("%m%d") != d["dt"].dt.strftime("%m%d")).any():
            raise ValueError(f"{year}: dates moved when lining up the years")
        parts.append(d.assign(year=str(year))[["year", "when", "class_name"]])
    df = pd.concat(parts, ignore_index=True)
    df["class_name"] = pd.Categorical(df["class_name"], categories=LEVELS, ordered=True)
    return df.sort_values(["year", "when"], kind="stable").reset_index(drop=True)


def join(d, gap, length):
    """Join neighbors of the same class into one rectangle: the same picture with far fewer shapes to draw.
    gap: a longer pause between images starts a new rectangle. length: how long one image stands for."""
    new = (d["class_name"].cat.codes.diff() != 0) | (d["year"] != d["year"].shift()) | (d["when"].diff() > gap) \
        | (d["when"].dt.normalize().diff() != pd.Timedelta(0))  # a rectangle never crosses midnight
    r = d.assign(length=length).groupby(new.cumsum()).agg(year=("year", "first"), class_name=("class_name", "first"), xmin=("when", "first"), xmax=("when", "last"),
                                   length=("length", "first"))
    r["xmax"] += r.pop("length")
    return r


def by_hour(df):
    """The commonest class in every 5 minutes. Ties go to the class listed first in LEVELS, so a short flush is not hidden."""
    b = df.assign(when=df["when"].dt.floor(f"{BIN}min")).groupby(["year", "when", "class_name"], observed=True).size().reset_index(name="n")
    b["n_images"] = b.groupby(["year", "when"])["n"].transform("sum")
    b = b.sort_values(["year", "when", "n", "class_name"], ascending=[True, True, False, True]).drop_duplicates(["year", "when"])
    step = pd.Timedelta(minutes=BIN)
    r = join(b.reset_index(drop=True), step, step)
    r["day"] = r["xmin"].dt.normalize()
    r["next_day"] = r["day"] + pd.Timedelta(days=1)
    r["top"] = (r["xmin"] - r["day"]).dt.total_seconds() / 3600
    r["bottom"] = (r["xmax"] - r["day"]).dt.total_seconds() / 3600
    return b, r


def save_table(b):
    """What the figure shows, with real dates (the figure moves every year to 2000). Times are the start of the 5 minutes, Alaska daylight time."""
    out = pd.DataFrame({"year": b["year"], "date": b["year"] + b["when"].dt.strftime("-%m-%d"), "time": b["when"].dt.strftime("%H:%M"),
                        "attendance": b["class_name"].astype(str), "n_images": b["n_images"]})
    if out.isna().any().any() or out.duplicated(["date", "time"]).any():
        raise ValueError("empty cells or repeated times in the table")
    out.to_csv(ROOT / "results" / "attendance_5min.csv", index=False)
    print(f"saved results/attendance_5min.csv, {len(out):,} rows")


def finish(p, name, **extra):
    p = (p + scale_x_datetime(date_labels="%m/%d", date_breaks="10 days", expand=(0, 0))
         + scale_fill_manual(values=COLORS, breaks=LEVELS, name="Murres on the ledge") + guides(fill=guide_legend(nrow=1))
         + facet_wrap("~ year", ncol=1) + theme_bw(base_size=10)
         + theme(axis_title_x=element_text(margin={"t": 4}), legend_position="bottom", strip_background=element_blank(),
                 strip_text=element_blank(), panel_grid_major_y=element_blank(), panel_grid_minor=element_blank(),
                 plot_caption=element_text(ha="left", size=8, color="#333333", linespacing=1.3), panel_spacing=0.006,
                 plot_title=element_text(size=13), plot_subtitle=element_text(size=10), axis_text=element_text(size=8.5, color="#222222"),
                 legend_title=element_text(size=9.5), legend_text=element_text(size=9), legend_key_size=12, legend_box_margin=0, **extra))
    p.save(ROOT / "figs" / name, dpi=600, width=PAGE[0], height=PAGE[1], units="in", verbose=False)
    print(f"saved figs/{name}", flush=True)


def main():
    df = load()
    print(f"{len(df):,} images", flush=True)
    (ROOT / "figs").mkdir(exist_ok=True)
    title = "Gull Island Common Murre Attendance"

    b, h = by_hour(df)
    save_table(b)
    # Year inside the upper left corner of its panel. That corner is always empty: it is night, and no image is taken before about 3:00 there
    years = pd.DataFrame({"year": sorted(h["year"].unique())}).assign(day=h["day"].min() + pd.Timedelta(hours=14), top=0.4)
    finish(ggplot(h) + geom_rect(aes(xmin="day", xmax="next_day", ymin="top", ymax="bottom", fill="class_name"))
           + geom_text(aes(x="day", y="top", label="year"), data=years, ha="left", va="top", size=11, fontweight="bold")
           + scale_y_reverse(breaks=[6, 12, 18], labels=["6:00", "12:00", "18:00"], limits=(24, 0), expand=(0, 0))
           + labs(x="Date", y="Time of day", title=title, caption=CAPTION,
                  subtitle=f"Marker camera, foreground ledge. Commonest class in each {BIN} minutes"),
           "colony_attendance.png")


if __name__ == "__main__":
    main()

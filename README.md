# Gull Island Common Murre Attendance

Common Murre attendance on one plot on top of Gull Island, Kachemak Bay, Alaska, from about 1.9 million time-lapse images taken by the Marker camera, 2016-2025.
A model trained on images classified by eye puts each image in one of three classes: no murres, ledge less than half full, or ledge more than half full.

![Common Murre attendance by date and time of day, 2016-2025](figs/colony_attendance.png)

## Reading the figure

Each panel is one year, with the date across and the time of day from top to bottom. Each cell is the commonest class in 5 minutes.

| Color | Meaning |
|---|---|
| Purple | no murres |
| Teal | ledge less than half full |
| Yellow | ledge more than half full |
| Orange | hard to judge, often haze or low sun |
| Gray | murres present, amount unknown (2020, after the camera tipped) |
| White | no usable images |

## How reliable is it?

- The model agrees with images classified by eye **93%** of the time (2016-2025). By year, this ranges from 85% in 2016 to 97% in 2020.
- Daily hours of disturbance closely match Caitlin Marsteller's independent flush record for 2016-2022 (**correlation 0.90-1.00**). 2017 is the lowest: large flushes were relatively rare after 4 July that year (37, the fewest of any year), and the model caught about two-thirds of them.
- It is good for overall attendance and large flushes. It mostly misses flushes where fewer than 60% of the birds left.
- Be careful with 2017 (when the camera view was farther from the ledge), frames with haze and low sun (mostly in September), and with 2021 (when the top of the ledge was out of view).

See [methods.md](methods.md) for details.

## Running the code

The code was used with Python 3.13 on Windows.
First change the folder paths in `config/config.yaml` to your own.

```bash
pip install -r requirements.txt

# Read image times and make small copies (also runs the original model; the next step replaces its answers)
python scripts/process_year.py --year MarkerYYYY --source "path/to/images"

# Classify -> results/v3/MarkerYYYY_attendance_v3.csv
python scripts/rerun_attendance.py --years YYYY

# Draw the figure from every year in results/v3
python scripts/make_plot.py
```

The 2016 and 2017 videos are handled by `scripts/classify_videos.py`.

| Folder | Contents |
|---|---|
| `figs/` | the attendance figure |
| `models/` | `attendance_v3.pt` (attendance classes), `attendance_score.pt` (orange flag in the figure), `yolo_weights.pt` (original model) |
| `scripts/` | labeling, training, classifying and plotting |
| `src/`, `config/` | supporting code and settings |

## Credits

Flush record: Caitlin Marsteller (2016-2020 published in Marsteller et al. 2024, Marine Ornithology 52: 129-139), with updated data in 2021-2022.
The orange flag uses scores learned from the [USGS Flow Photo Explorer](https://www.usgs.gov/apps/ecosheds/fpe/).

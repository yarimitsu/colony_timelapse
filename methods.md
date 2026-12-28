# Methods

This analysis uses Machine Learning Image Processing to index Common Murre attendance on Gull Island, Kachemak Bay, Alaska, from the Marker time-lapse camera, 2016-2025.

## 1. Images

| Year | Dates | Images | One image every | Notes |
|---|---|---|---|---|
| 2016 | 23 July-28 Aug | 18,897 | 2 min | video, different view |
| 2017 | 6 June-2 Sept | 50,697 | 2 min | video, wide-angle view, camera moved several times |
| 2018 | 28 June-5 Oct | 190,623 | 30 s | |
| 2019 | 19 June-12 Sept | 353,621 | 15 s | |
| 2020 | 7 July-28 Sept | 347,225 | 15 s | camera tipped 26 Aug |
| 2021 | 29 June-15 Sept | 160,228 | 15 s | no images 21 July-9 Aug or 26 Aug-13 Sept |
| 2022 | 28 June-17 Sept | 181,436 | 15-30 s | |
| 2023 | 23 June-20 Sept | 179,722 | 30 s | |
| 2024 | 16 May-28 Sept | 278,778 | 30 s | |
| 2025 | 18 June-12 Sept | 178,773 | 30 s | 149 images from before the camera was in position left out |

Images were shrunk to 224 x 224 pixels before classification. The 2017 video was first cropped to the ledge.

## 2. Attendance classes

Each image was put in one of three classes. Only murres on the foreground ledge count; birds in the background are ignored.

| Class | Meaning |
|---|---|
| Zero | no murres |
| <50% | at least one murre, ledge less than half full |
| >50% | ledge more than half full |

After the camera tipped on 26 August 2020, only the top edge of the ledge is in view. From then on, 2020 shows only whether murres were present.

## 3. Model

Yumi Arimitsu classified 1,242 images by eye: about 100 chosen at random from each year, plus extra images from 2016, 2017 and 2020, where the views are harder. An image classification model (YOLO11n) was trained on 1,216 of them and then used to classify every image.

## 4. Accuracy

**Against images classified by eye.** The model gave the same class as the observer for 93% of 997 randomly chosen images from 2016-2025 (85% in 2016, 91-97% in the other years). Each image was tested with a version of the model that had not been trained on any labeled image from that date. The <50% class is the least reliable.

**Against an independent record of disturbance.** Caitlin Marsteller recorded every flush by eye (2016-2020 are published in Marsteller et al. 2024). This record was not used to train the model, only to help find 2016 and 2017 images to classify by eye. We compared hours per day with the ledge below >50% (model) with hours per day in flushes where at least 60% of the birds left (record).

| Year | Dates compared | Correlation |
|---|---|---|
| 2016 | 23 July-20 Aug | 0.95 |
| 2017 | 28 June-20 Aug | 0.90 |
| 2018 | 28 June-20 Aug | 0.99 |
| 2019 | 28 June-20 Aug | 0.96 |
| 2020 | 7 July-20 Aug | 1.00 |
| 2021 | 29 June-20 Aug | 1.00 |
| 2022 | 30 June-20 Aug | 0.97 |

Dates follow Marsteller et al. 2024: 28 June-20 August, except 2016, when the camera started on 23 July. Our images start on 7 July in 2020 and 29 June in 2021, with none from 21 July to 9 August 2021. The 2022 record starts on 30 June.

The 2017 value is mostly due to heavy disturbance up to 4 July and little after. From 5 July to 20 August 2017 there were only 37 large flushes (at least 60% of the birds left), compared to 65-187 flushes in other years. The model caught about two-thirds of 2017 flushes, against 83-97% in other years.

## 5. Figure

`figs/colony_attendance.png` shows the commonest class in every 5 minutes.

Orange cells are images classed as >50% that a second model rated as looking empty. They are often haze or low sun on an empty ledge, but some do show murres, so they are shown as unclear. They are 0.8% of the >50% images in 2018-2025. The second model was trained on scores from the [USGS Flow Photo Explorer](https://www.usgs.gov/apps/ecosheds/fpe/), which rank images from fewer to more birds. We used it only for this flag, because the scores are relative and unavailable for 2016-2017. In our 2018-2022 tests, the flow rankings picked up partial flushes better than the classes did. 

## 6. Limits

- **Small flushes.** Flushes where fewer than 60% of the birds left are mostly missed.
- **Haze and low sun**, mostly in September, can make an empty ledge look full. Many of these are flagged orange, but some may be missed.
- **2017** is the least reliable year. Some empty ledges in June are classed as >50%, and about a third of the large flushes after 4 July are missed by the model.
- **2020 after 18 September:** haze can be mistaken for murres.
- **2021:** the top of the ledge is out of view, so attendance may be too low.

## References

Marsteller CE, Arimitsu ML, Schoen SK, Stark SB, Piatt JF. 2024. Predator disturbance contributed to Common Murre *Uria aalge* breeding failures in Cook Inlet, Alaska following the 2014-2016
Pacific marine heatwave. Marine Ornithology 52: 129-139.

USGS Flow Photo Explorer: <https://www.usgs.gov/apps/ecosheds/fpe/>

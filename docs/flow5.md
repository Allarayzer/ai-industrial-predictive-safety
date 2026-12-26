# Flow5 R2 · Two alarm rules on one simulated turbofan

[Download MP4 · 30 s · 1080p](https://github.com/Allarayzer/ai-industrial-predictive-safety/releases/download/flow5-r2/Flow5_Final_2026-12-26_0001-0900.mp4) · [Download Blender ZIP · 48.4 MB](https://github.com/Allarayzer/ai-industrial-predictive-safety/releases/download/flow5-r2/Flow5_R2.zip) · [Release notes and checksums](https://github.com/Allarayzer/ai-industrial-predictive-safety/releases/tag/flow5-r2)

**At 17.8 seconds, one alarm is on and the other is off.** Both rules see the same three channel scores for engine 008. Equal averages them, giving 0.430, below its cutoff of 0.4424. Fitted gives all its weight to the neural channel in this run. Its score of 0.594 exceeds its own cutoff of 0.5143.

This 30-second Blender replay follows 150 cycles from NASA C-MAPSS FD001. It illustrates how channel weights and thresholds affect a decision on one trajectory. It cannot establish which rule performs better across engines.

## How to read the panel

- **ANOM**, **RUL-CH** and **NEURAL** are dimensionless outputs from an Isolation Forest, a transformed LSTM remaining-life estimate and a neural classifier. RUL-CH is on the score scale. None of the displayed scores should be read as a calibrated probability.
- **EQ** and **FIT** show the score histories up to the yellow cursor. The horizontal orange lines mark the cutoffs. Each alarm is 1 only when its unrounded score strictly exceeds its own cutoff.
- **Cyan** marks the retrospective boundary at cycle 120. At 23.8 seconds the cursor and marker coincide. The cursor then moves on. The known end of the record determines this marker. It provides no estimate of when a defect began or when a forecast was made.
- **FAN / CORE** show shaft speeds in rpm. **T30 / P30** give total temperature in °C and absolute total pressure in bar at the high-pressure compressor exit. The displayed rotation is slowed by a factor of 800.

| Rule | Weights (ANOM, RUL-CH, NEURAL) | Strict alarm cutoff |
| --- | --- | ---: |
| Equal | 1/3, 1/3, 1/3 | 0.4424285967900213 |
| Fitted | 0, 0, 1 | 0.514291524887085 |

## Five checkpoints

Frames start at 1. Each cycle spans six frames at 30 fps. For frame `f`, elapsed seconds are `(f − 1) / 30` and the cycle is `1 + floor((f − 1) / 6)`. The reference flag is 1 when `150 − cycle ≤ 30`. This includes cycle 150, with zero cycles remaining.

| Frame | Cycle | Equal | EQ alarm | Fitted | FIT alarm | Remaining cycles | Reference flag |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.655 | 1 | 0.001 | 0 | 149 | 0 |
| 535 | 90 | 0.430 | 0 | 0.594 | 1 | 60 | 0 |
| 714 | 119 | 0.627 | 1 | 0.871 | 1 | 31 | 0 |
| 715 | 120 | 0.627 | 1 | 0.888 | 1 | 30 | 1 |
| 900 | 150 | 0.977 | 1 | 1.000 | 1 | 0 | 1 |

The table uses display precision. Between frames 714 and 715 the reference flag changes while both alarms stay on.

## Provenance and limits

NASA supplied the simulated measurements in `train_FD001.txt`, unit 8. The project took fan and core speed from one-based columns 13 and 14, T30 from column 8 (°R × 5/9 − 273.15) and P30 from column 12 (psia × 0.06894757293168).

The **AI-CTA** scores and thresholds come from a separate FD001 seed-0 recheck. Project records describe a 60/20/20 engine split for training, calibration and testing, with unit 8 held out. Ten calibration engines were used to fit the weights. The other ten provided 1,704 scores per rule with more than 30 cycles remaining. Each cutoff is the 1,620th smallest of those scores. R2 replays the precomputed results. The [frozen study files](../experiments/peerj/README.md) preserve the original study protocol separately.

The team modeled the schematic cutaway from primitives. The geometry and blade counts are illustrative. Particle paths illustrate airflow without CFD and carry no fault signal. This educational replay has no field validation or operational safety role.

## Opening the Blender package

1. Extract all of `Flow5_R2.zip`. To watch the movie, open `Output/Flow5_Final_2026-12-26_0001-0900.mp4` at 1920 × 1080.
2. Open `Flow5_Final_2026-12-26.blend` in Blender 5.2.2 LTS. Keep `blendcache_Flow5_Final_2026-12-26/` and `Libraries/` beside the scene. Preserve the names and both baked caches. Render only from a duplicate to avoid overwriting the movie.
3. Use **File → External Data → Report Missing Files**. Compare the camera view at the five frames above with `FD001_engine08_30fps.csv`. Blender already stores the animation. Replacing the CSV alone does not change it.

The MP4 contains 900 frames. Five still renders were checked against the CSV. A fresh extraction opened on the same Mac with the original folders available. Portability to another machine remains untested. `CHECKSUMS_CRC32.txt` covers six principal files and helps detect accidental corruption.

## Credits and reuse

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA. See [NASA Ames PCoE, dataset 6](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/).

The [NASA dataset record](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) and [source archive record](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data/resource/5224bcd1-ad61-490b-93b9-2817288accb8) list no specific license. The replay uses a derived table for one engine and omits the original NASA archive. The repository's MIT software license does not grant rights to third-party data. The Blender Essentials library has its own CC0 notice in `Libraries/BLENDER_ASSETS_LICENSE`. No endorsement by NASA, Blender or PeerJ is implied.

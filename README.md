# gasket-inspection

Automatic inspection of a die-cut gasket from one backlit image. It measures the part in millimetres, compares it with the drawing, and gives a reason for every reject. The study then asks the questions a production line would: how many bad parts get through, how many good ones are thrown away, and can the gauge be trusted?

![A pass, two rejects, and the effect of light level](docs/inspection.png)

## Results

`python3 run_study.py`: 700 good parts and 700 bad ones, 100 of each defect. Defect sizes run from right at the limit to obvious, so many are hard on purpose.

An **escape** is a bad part that passes. A **false reject** is a good part thrown away.

| Defect | Bad parts | Escapes |
|---|---|---|
| size | 100 | 0 |
| hole size | 100 | 1 |
| hole position | 100 | 0 |
| missing hole | 100 | 0 |
| nick | 100 | 4 |
| flash | 100 | 4 |
| slug in hole | 100 | 1 |

### Choosing the guard band

A guard band tightens every limit a little, so a part near the edge is rejected instead of passed.

| Guard band (mm) | Escapes | Escape rate (95% interval) | False rejects | False reject rate (95% interval) |
|---|---|---|---|---|
| 0.00 | 10/700 | 1.4% (0.8% to 2.6%) | 0/700 | 0.0% (0.0% to 0.5%) |
| 0.01 | 5/700 | 0.7% (0.3% to 1.7%) | 0/700 | 0.0% (0.0% to 0.5%) |
| 0.02 | 4/700 | 0.6% (0.2% to 1.5%) | 0/700 | 0.0% (0.0% to 0.5%) |
| 0.03 | 2/700 | 0.3% (0.1% to 1.0%) | 0/700 | 0.0% (0.0% to 0.5%) |
| 0.05 | 0/700 | 0.0% (0.0% to 0.5%) | 44/700 | 6.3% (4.7% to 8.3%) |

0.03 mm is the best trade here. It was chosen on these parts, so I checked it on 1,400 new ones: 1 of 700 bad parts escaped and 0 of 700 good parts were rejected. Going to 0.05 mm removes the last escapes but throws away 1 good part in 16, because the limit now cuts into normal hole variation.

The escapes are nearly all faults just over the limit. Blur rounds the sharp tip of a nick, so its depth reads slightly low.

### Can the gauge be trusted?

Gauge R&R: 10 parts, 3 operators, 3 repeats, two-way ANOVA. The simulated operators differ in backlight level and focus. A common rule: under 10% of tolerance is good, 10 to 30% may be acceptable, over 30% is not.

| Method | Feature | Repeatability (um) | Reproducibility (um) | Gauge R&R, % of tolerance |
|---|---|---|---|---|
| Whole pixels, fixed threshold | width | 4.5 | 34.0 | 68.6% |
| Whole pixels, fixed threshold | hole | 1.9 | 30.1 | 90.6% |
| Sub-pixel, halfway level | width | 3.5 | 5.5 | 13.1% |
| Sub-pixel, halfway level | hole | 0.7 | 5.4 | 16.3% |

The simple method looks excellent if you only repeat it under one light: it varies by a few microns. It fails because **a different light level gives a different size**. A repeatability test alone would have approved a bad gauge.

### Light level

| Backlight level | Fixed threshold: hole error (um) | Halfway level: hole error (um) |
|---|---|---|
| 0.8 | -55 | -3 |
| 1.0 | +7 | -3 |
| 1.2 | +41 | -3 |
| 1.4 | +64 | +12 |
| 1.6 | +81 | +31 |
| 2.0 | +108 | +60 |

Placing the edge halfway between dark and bright cancels changes in light, until the image clips at 255 (above level 1.28). After that the true bright level is lost, and software cannot get it back. Fix the light first.

## How it works

1. **Edges.** Threshold, trace the outlines, then move every edge point along its normal to the halfway brightness.
2. **Part frame.** Fit a line to each of the four straight sides. That gives width, height, position and angle. The fits ignore outliers, so a nick does not change the measured size.
3. **Holes.** Fit a circle to each, for diameter and position from the part's own centre.
4. **Local faults.** Find the deepest place where an edge leaves its fitted shape. This catches nicks, flash and slugs left in holes.
5. **Judge.** Compare with the drawing. Anything that cannot be measured is rejected, never passed.

| File | Contents |
|---|---|
| `inspect2d/part.py` | drawing, tolerances, process variation, defects |
| `inspect2d/scene.py` | the simulated backlit camera, 0.05 mm per pixel |
| `inspect2d/measure.py` | edges, fits, measurement, pass or reject |
| `inspect2d/grr.py` | gauge R&R and the Wilson interval |
| `run_study.py` | every table above and the figure |

## Quick start

Python 3.9+, NumPy and OpenCV. Matplotlib is only needed for the figure.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .    # 17 tests, a few seconds
python3 run_study.py                          # about 2 minutes
```

## Limits

- **Simulated images.** A real backlit image adds dust, curl, glare through thin material and lens distortion. A real line needs real parts, including borderline ones, measured on a trusted reference gauge.
- The defect mix is made up: half the parts are bad. Real escape numbers depend on how often each defect really happens.
- The guard band is the same for every feature. Setting one per feature would do better.
- Backlighting shows outlines only. Scratches, stains and surface contamination need a different light and a different method.

## How it was built

Built with [Claude Code](https://claude.com/claude-code), an AI coding agent, as a pair programmer. Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).

# f1-pit-strategy

Predicting Formula 1 pit stops from lap-by-lap timing data, and checking the predictions on a season the models never saw.

Two questions, one model each:

1. **The 3-lap call.** At the end of every lap: will this driver pit on one of the next 3 laps?
2. **The safety-car call.** The moment a safety car or virtual safety car (VSC) comes out: does this driver take the cheap stop?

Trained on 2023-2025 (70 races), tested once on 2026 (21 races). 2026 is the first season under the new technical rules, so the test also measures how well the models carry over to new cars.

## Results on 2026 (held out)

### The 3-lap call

24,282 driver-laps. 9.7% of them are followed by a stop within 3 laps.

| | PR-AUC | PR-AUC, planned stops | Stops called | Alarm precision | Alarms per driver per race |
|---|---|---|---|---|---|
| Base rate | 0.097 | 0.058 | | | |
| "Cover the car ahead" | 0.159 | 0.081 | 10% | 28% | 0.7 |
| "Pit at the usual stint length" | 0.185 | 0.150 | 3% | 26% | 0.5 |
| **LightGBM** | **0.285** | **0.229** | **29%** | **42%** | **2.2** |

A stop is "called" if an alarm went off on at least one of the 3 laps before it. Called stops got 2.1 laps of warning on average.

Accuracy isn't reported: 90% of laps have no stop coming, so "never pits" would score 90%.

Not every stop can be seen coming 3 laps out. Every stop is put in one bucket, checked in this order:

| Kind of stop | What it means | Stops | Model calls |
|---|---|---|---|
| Safety car | The in-lap ran under a safety car, VSC or red flag | 290 | 31% |
| Weather | Onto or off intermediates or wets | 57 | 32% |
| Early | The stint was under 60% of its usual length at this circuit: damage, a puncture, an undercut gamble | 64 | 0% |
| Planned | Everything else | 450 | 32% |

Safety-car stops are a third of all stops in 2026. Teams box on the lap the safety car comes out, so calling those 3 laps ahead would mean predicting the crash. They get their own model.

### The safety-car call

39 deployments, 735 driver decisions, 40% boxed.

| | PR-AUC | ROC-AUC | Accuracy |
|---|---|---|---|
| Always "no" | 0.404 | 0.500 | 60% |
| Tyre-age rule | 0.604 | 0.656 | 66% |
| **LightGBM** | **0.725** | **0.768** | **72%** |

Drivers under the same safety car decide together, so the confidence intervals resample whole deployments. Model PR-AUC: 0.55-0.84 (95%). Gain over the tyre rule: +0.03 to +0.22.

The gain comes from VSCs:

- **VSCs:** 23% boxed. The model scores 0.418, the rule 0.384.
- **Full safety cars:** 68% boxed in 2026, up from 50% in 2025. The model only ties the rule (0.854 vs 0.856).

### 2025 vs 2026

The decision threshold and every modelling choice were fixed on 2025, using models trained on 2023-24.

| | 2025 (tuning) | 2026 (test) |
|---|---|---|
| 3-lap PR-AUC, model / best baseline | 0.292 / 0.203 | 0.285 / 0.185 |
| Planned stops called | 42% | 32% |
| Alarm precision | 41% | 42% |
| Safety-car PR-AUC, model / rule | 0.749 / 0.521 | 0.725 / 0.604 |

Overall scores barely moved, but the model called fewer planned stops in 2026. A likely cause: the model leans on how long stints lasted at each circuit in earlier seasons, and the 2026 cars and tyres changed that.

## Three things that would have made these results lie

**1. Track temperature identified the race.** In the first version, track temperature was the most important feature. Temperature is close to unique per race, so the model was recognising races, not learning about tyres. Without it, 2025 PR-AUC went up (0.281 → 0.292), and on safety-car laps it went from 0.177 to 0.259. That took it from losing to the "cover the car ahead" baseline (0.221) to beating it.

**2. A feature leaked the answer.** The safety-car model uses how far round the lap a driver is when the safety car comes out. The first version divided by the current lap's time, which isn't known yet. A lap with a pit stop is 20+ seconds longer, so drivers who box looked "less far round". It now divides by the previous lap's time. A test checks for it.

**3. Race control changed its wording in 2026.** The first 2026 test run found 15 deployments where there were 39. Until 2025 the message read "VIRTUAL SAFETY CAR DEPLOYED"; in 2026 it reads "VSC DEPLOYED". The parser missed every VSC of the season, and the safety-car model seemed to tie the tyre rule (0.853 vs 0.856). This was a data bug, not a modelling problem. Only the parser was fixed; models, features and threshold stayed the same. Both runs are in the repo: [`results/2026_test_before_vsc_fix.json`](results/2026_test_before_vsc_fix.json) and [`results/2026_test.json`](results/2026_test.json).

## Data

[OpenF1](https://openf1.org)'s REST API: laps, pit stops, stints, weather, race control messages and results for every race from 2023 to 2026. No account or F1 TV subscription is needed for historical data.

- **Coverage:** 91 races, 101,688 driver-laps, 3,430 tyre-change stops. Imola 2023 (cancelled), and Bahrain and Jeddah 2026 (no data), are absent.
- **Stint boundaries.** A stop on lap P means new tyres from lap P+1. Boundaries come from the first source that has exactly one entry per tyre change:
  1. the `/pit` in-laps,
  2. the laps' pit-out flags,
  3. `/stints`' own lap ranges.

  `/stints` comes last because its ranges can be off by a lap around stops ([openf1#511](https://github.com/br-g/openf1/issues/511), [#512](https://github.com/br-g/openf1/issues/512)). `/pit` is empty for the first six races of 2023, so those come from out-lap flags.
- **Order on track and gaps** come from line-crossing times. The `/intervals` feed isn't needed.

## Method

**Row:** one per driver per lap, describing the state at the end of the lap. Features use only what was known at that moment:

- **Tyres:** age, compound, stint number, and whether the two-dry-compound rule still forces a stop.
- **Race:** laps left, race fraction, position, gaps ahead and behind.
- **Rivals:** whether the car ahead or behind pitted, and how many cars pitted this lap and over the last 3.
- **Track status:** safety car, VSC or red flag, and whether it just came out.
- **Weather:** rainfall.
- **Pace:** fuel-corrected delta to the stint's best lap, and the degradation slope over the last 5 clean laps.
- **Circuit history:** median stint length for this compound at this circuit, from earlier races only.

**Baselines** are logistic regressions on the inputs a strategist's rule of thumb would use:

- **Stint baseline:** tyre age against the usual stint, the two-compound rule, laps left.
- **Follow baseline:** car ahead or behind pitted, field pitted, fresh safety car.
- **Tyre-age rule** (safety-car call): tyre age against the usual stint, the two-compound rule, laps left.

**Model:** LightGBM for both questions.

**Splits:** by season, never shuffled. Tuning trained on 2023-24 and scored 2025. The final run trained on 2023-25 and scored 2026, once.

**Alarm threshold:** chosen on 2025 to minimise 4 × missed stops + false-alarm laps. The 4 is a choice: an alarm costs a glance, and a surprise stop is what the tool exists to prevent. Other ratios on 2026:

| A miss costs | Threshold | Stops called | Alarm precision | Alarms per driver per race |
|---|---|---|---|---|
| 2 alarms | 0.57 | 9% | 52% | 0.5 |
| **4 alarms** | **0.40** | **29%** | **42%** | **2.2** |
| 8 alarms | 0.29 | 43% | 36% | 4.8 |

## Limitations

- **"Early" stops are not predicted at all.** Nothing in timing data shows a puncture coming.
- **Team intent is invisible.** The data shows tyre age and gaps, not radio calls, tyre sets left, or the pit-window plan. Many false alarms come 4-8 laps before a real stop: the model saw it coming, but the exact lap depended on traffic.
- **Circuit history goes stale under new rules.** It's built from earlier seasons, and planned-stop recall fell from 42% to 32% in 2026.
- **Small safety-car sample.** 39 deployments in the test season, hence the wide intervals.
- **Stop kinds are heuristics,** used only to slice the evaluation, never as features.

## Run it

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

python -m pitstrat.fetch           # download 2023-2026 races into data/raw (slow once, then cached)
python -m pitstrat.build           # one row per driver-lap -> data/processed/laps.parquet
python -m pitstrat.evaluate        # tune: train 2023-24, score 2025
python -m pitstrat.evaluate --test # final: train 2023-25, score 2026
pytest
```

| File | Role |
|---|---|
| `src/pitstrat/fetch.py` | OpenF1 download with an on-disk cache and request throttling |
| `src/pitstrat/build.py` | Stint boundaries, safety-car laps, track order and gaps, labels |
| `src/pitstrat/features.py` | Features, circuit history from earlier races, stop kinds |
| `src/pitstrat/sc.py` | Safety-car decisions: one row per driver per deployment |
| `src/pitstrat/evaluate.py` | Baselines, LightGBM, cost threshold, bootstrap intervals, reports |
| `results/` | The saved 2025 and 2026 reports, including the 2026 run before the VSC fix |
| `tests/` | Stint sources, safety-car parsing (both wordings), label lookahead, the progress leak, the cost threshold |

---

Unofficial project, not associated with Formula 1 companies. Data from [OpenF1](https://openf1.org). F1 data © Formula One World Championship Limited.

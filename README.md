# f1-pit-strategy

Predicting Formula 1 pit stops from lap-by-lap timing data, checked on a season the models never saw, then run live on a race that hadn't happened yet.

Two questions, one model each:

1. **The 3-lap call.** At the end of every lap: will this driver pit on one of the next 3 laps?
2. **The safety-car call.** The moment a safety car or virtual safety car (VSC) comes out: does this driver take the cheap stop?

Trained on 2023-2025 (70 races), tested on 2026 (21 races). 2026 is the first season under the new technical rules, so the test also measures how well the models carry over to new cars.

**Live test: the 2026 Qatar Grand Prix** (29 November). During the race every call is committed to this repo as it is made, so the git history shows each prediction was public before the stop. The models in [`models/`](models) were trained and committed on 28 November, before FP3 and the race, and don't change during the weekend. Calls: [`live/2026-qatar-race/`](live/2026-qatar-race). Results will be added after the race.

## Results on 2026 (held out)

### The 3-lap call

24,282 driver-laps. 9.7% of them are followed by a stop within 3 laps.

| | PR-AUC | PR-AUC, planned stops | Stops called | Alarm precision | Alarms per driver per race |
|---|---|---|---|---|---|
| Base rate | 0.097 | 0.048 | | | |
| "Cover the car ahead" | 0.123 | 0.067 | 4% | 16% | 0.4 |
| "Pit at the usual stint length" | 0.184 | 0.124 | 3% | 25% | 0.7 |
| **LightGBM** | **0.250** | **0.207** | **12%** | **36%** | **0.9** |

A stop is "called" if an alarm went off on at least one of the 3 laps before it. Called stops got 2.0 laps of warning on average. The alarm threshold makes alarms rare on purpose; the trade-off is [below](#method).

Accuracy isn't reported: 90% of laps have no stop coming, so "never pits" would score 90%.

Not every stop can be seen coming 3 laps out. Every stop is put in one bucket, checked in this order:

| Kind of stop | What it means | Stops | Model calls |
|---|---|---|---|
| Safety car | The in-lap overlapped a safety car, VSC or red flag | 371 | 8% |
| Weather | Onto or off intermediates or wets | 57 | 11% |
| Early | The stint was under 60% of its usual length at this circuit: damage, a puncture, an undercut gamble | 60 | 2% |
| Planned | Everything else | 373 | 17% |

Safety-car stops are 43% of all stops in 2026. Teams box on the lap the safety car comes out, so calling those 3 laps ahead would mean predicting the crash. They get their own model.

### The safety-car call

39 deployments, 735 driver decisions, 40% boxed.

| | PR-AUC | ROC-AUC | Accuracy |
|---|---|---|---|
| Always "no" | 0.404 | 0.500 | 60% |
| Tyre-age rule | 0.604 | 0.656 | 66% |
| **LightGBM** | **0.739** | **0.787** | **73%** |

Drivers under the same safety car decide together, so the confidence intervals resample whole deployments. Model PR-AUC: 0.58-0.85 (95%). Gain over the tyre rule: +0.04 to +0.23.

- **VSCs:** 23% boxed. The model scores 0.403, the rule 0.384.
- **Full safety cars:** 68% boxed in 2026, up from 50% in 2025. The model scores 0.867, the rule 0.856.

### 2025 vs 2026

The decision threshold and every modelling choice were fixed on 2025, using models trained on 2023-24.

| | 2025 (tuning) | 2026 (test) |
|---|---|---|
| 3-lap PR-AUC, model / best baseline | 0.263 / 0.203 | 0.250 / 0.184 |
| Planned stops called | 25% | 17% |
| Alarm precision | 41% | 36% |
| Safety-car PR-AUC, model / rule | 0.732 / 0.521 | 0.739 / 0.604 |

The model holds its lead over the baselines in 2026, but calls fewer planned stops. A likely cause: it leans on how long stints lasted at each circuit in earlier seasons, and the 2026 cars and tyres changed that.

## Seven things that would have made these results lie

Three were found offline:

1. **Track temperature identified the race.** In the first version it was the most important feature. Temperature is close to unique per race, so the model was recognising races, not learning about tyres. Without it, 2025 PR-AUC went up (0.281 → 0.292 at the time), and on safety-car laps from 0.177 to 0.259.
2. **A feature leaked the answer.** The safety-car model uses how far round the lap a driver is when the safety car comes out. The first version divided by the current lap's time, which isn't known yet; a lap with a pit stop is 20+ seconds longer, so drivers who box looked "less far round". It now divides by the previous lap's time.
3. **Race control changed its wording in 2026.** The first 2026 run found 15 deployments where there were 39: until 2025 the message read "VIRTUAL SAFETY CAR DEPLOYED", in 2026 "VSC DEPLOYED". The parser missed every VSC of the season.

Four more turned up when the live system was built. A replay tool feeds a finished race to the live pipeline as if it were happening, and live predictions are compared with offline ones for the same laps. Wherever they differed, the offline features had been using something a live system can't know yet:

4. **Safety-car status by the leader's lap.** A race control message carries the leader's lap number, so a safety car that came out during lap 17 was marked on every driver's lap 17, including drivers who had finished lap 17 before it happened. Status now comes from message times, checked against each driver's own lap.
5. **Rivals' stops counted by lap number.** "How many cars pitted this lap" included cars behind that pitted after this driver had crossed the line, which on a safety-car lap is half the field. Stops now count only once the rival has crossed the line in the pit lane, and the car behind only if it's within the 20 s a live prediction waits.
6. **Wet race decided from the whole race.** The two-compound rule is lifted in a wet race, and "wet" was decided from all laps, so rain at lap 40 changed the features at lap 10. Now only wet tyres seen so far count.
7. **The race's median lap time.** Time windows used the median lap of the whole race. They now use the driver's own last lap, or the median of the laps run so far.

After the fixes, live and offline predictions agree. On a replay of Las Vegas 2026, the median difference is 0.000 and 99.6% of laps are within 0.05. That covers the 95% of laps where the replay's tyre data matched; the rest comes from the replay tool's approximate stint timing.

Fixes 4-7 lowered the 3-lap PR-AUC on 2026 from 0.285 to 0.250. Each fix changed only the data or the features, never a model setting, and every 2026 run is kept:

| 2026 run | 3-lap PR-AUC (model / stint baseline) | Safety-car PR-AUC (model / rule) | File |
|---|---|---|---|
| 1. First run | 0.276 / 0.185 | 0.853 / 0.856 (only 15 deployments) | [run 1](results/history/2026_test_run1_before_vsc_fix.json) |
| 2. VSC wording fixed (3) | 0.285 / 0.185 | 0.725 / 0.604 | [run 2](results/history/2026_test_run2_lap_number_safety_car.json) |
| 3. Safety-car status by time (4) | 0.281 / 0.185 | 0.720 / 0.604 | [run 3](results/history/2026_test_run3_time_based_safety_car.json) |
| 4. Rival stops and wet race by time (5, 6) | 0.250 / 0.184 | 0.724 / 0.604 | [run 4](results/history/2026_test_run4_time_based_rival_stops.json) |
| **5. Known lap times only (7): final** | **0.250 / 0.184** | **0.739 / 0.604** | [final](results/2026_test.json) |

## Data

[OpenF1](https://openf1.org)'s REST API: laps, pit stops, stints, weather, race control messages and results for every race from 2023 to 2026. No account or F1 TV subscription is needed for historical data.

- **Coverage:** 91 races, 101,688 driver-laps, 3,430 tyre-change stops. Imola 2023 (cancelled), and Bahrain and Jeddah 2026 (no data), are absent.
- **Stint boundaries.** A stop on lap P means new tyres from lap P+1. Boundaries come from the first source that has exactly one entry per tyre change:
  1. the `/pit` in-laps,
  2. the laps' pit-out flags,
  3. `/stints`' own lap ranges.

  `/stints` comes last because its ranges can be off by a lap around stops ([openf1#511](https://github.com/br-g/openf1/issues/511), [#512](https://github.com/br-g/openf1/issues/512)). `/pit` is empty for the first six races of 2023, so those come from out-lap flags.
- **Order on track and gaps** come from line-crossing times.

## Method

**Row:** one per driver per lap, describing the state when the lap ends. Features use only what was known at that moment, plus 20 seconds, the delay before a live prediction goes out:

- **Tyres:** age, compound, stint number, and whether the two-dry-compound rule still forces a stop.
- **Race:** laps left, race fraction, position, gaps ahead and behind.
- **Rivals:** whether the car ahead or behind just pitted, and how many cars pitted in the last lap-time and the last 3.
- **Track status:** safety car, VSC or red flag during the lap, and whether it just came out.
- **Weather:** rainfall.
- **Pace:** fuel-corrected delta to the stint's best lap, and the degradation slope over the last 5 clean laps.
- **Circuit history:** median stint length for this compound at this circuit, from earlier races only.

**Baselines** are logistic regressions on the inputs a strategist's rule of thumb would use:

- **Stint baseline:** tyre age against the usual stint, the two-compound rule, laps left.
- **Follow baseline:** car ahead or behind pitted, field pitted, fresh safety car.
- **Tyre-age rule** (safety-car call): tyre age against the usual stint, the two-compound rule, laps left.

**Model:** LightGBM for both questions.

**Splits:** by season, never shuffled. Tuning trained on 2023-24 and scored 2025. The final run trained on 2023-25 and scored 2026.

**Alarm threshold:** chosen on 2025 to minimise 4 × missed stops + false-alarm laps. The 4 is a choice: an alarm costs a glance, and a surprise stop is what the tool exists to prevent. Other ratios on 2026:

| A miss costs | Threshold | Stops called | Alarm precision | Alarms per driver per race |
|---|---|---|---|---|
| 2 alarms | 0.71 | 0.5% | 45% | 0.04 |
| **4 alarms** | **0.49** | **12%** | **36%** | **0.9** |
| 8 alarms | 0.29 | 39% | 33% | 4.6 |

## Live

During a session, three processes run side by side ([`live/run.ps1`](live/run.ps1)):

1. **Recorder** ([`live/record.py`](live/record.py)) records F1's live timing feed. No account is needed: the feed's SignalR Core endpoint accepts anonymous connections. Unlike the stock recorder, it keeps the starting state sent on connect (driver list, current tyres).
2. **Converter** ([`live/convert.py`](live/convert.py)) feeds the growing recording through OpenF1's own processing code, so the live records come out of the same code as the training data.
3. **Scorer** (`python -m pitstrat.live run`) builds the same features, publishes each driver's 3-lap call 20 s after they cross the line, and makes the safety-car call as soon as the message appears. It commits and pushes in batches; safety-car calls go out at once.

[`live/replay.py`](live/replay.py) plays a finished race through the same pipeline. That's how leaks 4-7 were found, and how the pipeline was rehearsed before Qatar.

## Limitations

- **Only planned stops are really called in advance.** Safety-car, weather and damage stops are mostly reactions to events nobody can see coming.
- **"Early" stops are not predicted.** Nothing in timing data shows a puncture coming.
- **Team intent is invisible.** The data shows tyre age and gaps, not radio calls, tyre sets left, or the pit-window plan.
- **Circuit history goes stale under new rules.** It's built from earlier seasons, and planned-stop recall fell from 25% to 17% in 2026.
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
python -m pitstrat.live train      # the frozen live models in models/
pytest
```

The live scripts also need a checkout of [OpenF1](https://github.com/br-g/openf1) next to this repo, with its virtualenv and `fastf1_livetiming`.

| File | Role |
|---|---|
| `src/pitstrat/fetch.py` | OpenF1 download with an on-disk cache and request throttling |
| `src/pitstrat/build.py` | Stint boundaries, safety-car periods by time, track order and gaps, rival stops, labels |
| `src/pitstrat/features.py` | Features, circuit history from earlier races, stop kinds |
| `src/pitstrat/sc.py` | Safety-car decisions: one row per driver per deployment |
| `src/pitstrat/evaluate.py` | Baselines, LightGBM, cost threshold, bootstrap intervals, reports |
| `src/pitstrat/live.py` | Frozen-model training, and the live scorer that commits its calls |
| `live/` | Recorder, converter, replay tool, the run script, and the calls from live sessions |
| `results/` | The 2025 and 2026 reports; `history/` keeps every earlier 2026 run |
| `tests/` | Stint sources, safety-car periods by time (both wordings), rival-stop timing, label lookahead, the progress leak, the cost threshold |

---

Unofficial project, not associated with Formula 1 companies. Data from [OpenF1](https://openf1.org) and the F1 live timing feed. F1 data © Formula One World Championship Limited.

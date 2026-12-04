# ODD Readiness map

A live map that colors roads in India by the automation mode our ODD rule
allows right now:

| Color | Mode | Meaning (SAE Level 2) |
|---|---|---|
| Green | **Normal** | Automation on, driver supervising |
| Amber | **Degraded** | Automation with extra caution, closer driver attention |
| Red | **Takeover** | Outside the ODD: the driver must take over |

The rule that decides the color is the pipeline's Stage 7 rule,
`assign_mode()`, with cut-offs calibrated on the GPU run's feature table. The
map feeds it live weather, air quality and traffic instead of camera frames.

Live site: https://odd-readiness-map.pages.dev

---

## 1. From the CSV to the map

```
final_features_combined.csv          103,923 camera frames x 22 features (GPU run)
odd_mode_thresholds.json             the cut-offs that run calibrated
        │
        │  python scripts/export_dashboard_rules.py
        │    1. scale every feature to 0..1 (same scaler as main.py)
        │    2. recompute the cut-offs and check they match the JSON
        │    3. write the cut-offs + a 0..100 percentile table per feature
        ▼
dashboard/odd_rules.js               ODD_RULES = { thresholds, percentile_tables }
        │
        │  in the browser, for every road segment in view:
        │    live signals ──► rule inputs ──► assignMode() ──► incident override
        ▼
road color + hover card
```

The browser never sees the CSV. Everything it needs from the 103,923 rows is in
`odd_rules.js`:

* **thresholds**: the seven cut-offs `assign_mode()` compares against.
* **percentile_tables**: for each rule feature, the value at every percentile
  0, 1, ..., 100 of the scaled corpus. These let live conditions be placed on
  the same scale as the camera features (section 3).

## 2. The ODD definition (the rule)

Each cut-off is a percentile of the scaled corpus, set in
`MODE_CALIBRATION_PERCENTILES` (`src/odd/odd_classifier.py`).

| Rule input | Measured from a camera frame as | Normal needs | Degraded needs | Cut-off (percentile) |
|---|---|---|---|---|
| Visibility | image sharpness (Laplacian variance) | above 0.0941 | above 0.0435 | 30th / 10th |
| Traffic density | vehicles detected | below 0.1538 | (no limit) | 60th |
| Detection confidence | mean detector confidence | above 0.5302 | above 0.4089 | 40th / 10th |
| Non drivable area | share of pixels segmented non drivable | below 0.0684 | (no limit) | 80th |
| People and animals | share of pixels segmented living things | below 0.0111 | (no limit) | 80th |

* **Normal**: every Normal condition holds.
* **Degraded**: not Normal, but visibility and detection confidence are above their Degraded limits.
* **Takeover**: anything else (visibility or detection confidence below the Degraded limit).

The rule exists twice and the two copies must stay identical:
`assign_mode()` in `src/odd/odd_classifier.py` (pipeline) and `assignMode()`
in `dashboard/app.js` (map). `odd_rules.js` carries only the numbers, not the
logic.

## 3. Live inputs and how they become rule inputs

| Rule input | Live source | Bridge |
|---|---|---|
| Visibility | Open-Meteo weather (visibility, 15 min rain, day/night) and Open-Meteo air quality (PM2.5, PM10, humidity) | camera clarity `g` (below), read off the visibility percentile table |
| Traffic density | TomTom Traffic Flow, live speed / free-flow speed per segment | congestion `1 - relative speed` (closed road = 1), read off the traffic percentile table |
| Detection confidence, Non drivable area, People and animals | none live | held at the corpus median, shown grey in the hover card |

**The percentile bridge.** A live condition is turned into a "goodness" from 0
to 1, and the rule input becomes the corpus value at that percentile. A
perfectly clear day lands on the corpus's sharpest frames; thick fog on its
blurriest.

```
g = min(1, visibility_m / 10000)
    x (1 - 0.6 x min(1, rain_mm_15min / 2))     rain blurs the image
    x (1 if day else 0.5)                       night halves it
visibility input = visibility percentile table at (100 x g)
```

With the current GPU rules this works out to:

| | Normal | Degraded | Takeover |
|---|---|---|---|
| Camera clarity `g` | above 0.30 | 0.10 to 0.30 | 0.10 or below |
| Dry, daytime | visibility above 3 km | 1 to 3 km | 1 km or less |
| Dry, night | visibility above 6 km | 2 to 6 km | 2 km or less |
| Congestion | below 0.65 | 0.65 or more | (congestion alone never forces Takeover) |

The three median inputs all pass their Normal limits, so on the live map the
mode is decided by visibility, congestion and incidents.

**Haze.** Weather-model visibility misses particulate haze, the main
visibility problem in north Indian winters. The map estimates a haze
visibility from PM2.5, PM10 and humidity and uses whichever visibility is
lower:

```
b_ext = 10 + 3 x f(RH) x PM2.5 + 0.6 x (PM10 - PM2.5)      f(RH) = min(4, (1 - RH)^-0.5)
haze visibility (m) = 3,912,000 / b_ext
```

The coefficients are textbook approximations: a modelling assumption, not a
measurement.

**Incidents.** TomTom incidents can only make a road worse, never better. The
final mode is the more severe of the rule's mode and the incident's level.
This is a dashboard policy, not calibrated from data:

| Incident | Forces |
|---|---|
| Accident, dangerous conditions, ice, road closed, roadworks, flooding, any major delay (TomTom magnitude 3 or more, the red arrows) | Takeover |
| Fog, rain, lane closed, wind, broken down vehicle, unspecified | Degraded |
| Minor or moderate jams | nothing (congestion already counts) |

**Worked example.** Delhi at night, no rain, weather visibility 8 km, PM2.5
146 and PM10 200 µg/m³ at 70% humidity. `f(RH) = 1.83`, `b_ext = 842`, so
haze visibility is about 4.6 km, lower than 8 km, and is used.
`g = 0.46 x 0.5 = 0.23`: above the Takeover limit (0.10), below Normal (0.30),
so the road is **Degraded** if traffic is light. If TomTom reports roadworks
on it, it becomes **Takeover**.

## 4. Files

| File | What it does |
|---|---|
| `index.html` | page layout |
| `styles.css` | look and motion; glass transparency variables at the top |
| `ui.js` | side panel, springs, number animation |
| `app.js` | the rule (`assignMode`), the bridge, haze, incident policy, hover card, the named demo roads, live refresh |
| `odd_network.js` | every road in view: decodes TomTom vector tiles, classifies each segment, matches incidents, road names, hover |
| `odd_rules.js` | **generated** cut-offs and percentile tables (do not edit by hand) |
| `odd_rules.previous.js` | the rules before the last export, for rollback |
| `config.js` | your TomTom key for local use (gitignored, never deployed) |
| `../deploy/` | build script and the Cloudflare proxy that adds the key on the server |
| `../scripts/export_dashboard_rules.py` | CSV to `odd_rules.js` |

## 5. Making changes

| You want to | Change | Then |
|---|---|---|
| Use a new training run's CSV | nothing in code | run the export (below), test, deploy |
| Make the ODD stricter or looser | the percentiles in `MODE_CALIBRATION_PERCENTILES` (`src/odd/odd_classifier.py`) | rerun the pipeline or the export without `--thresholds`, test, deploy |
| Change the rule's logic | `assign_mode()` in Python **and** `assignMode()` in `app.js`, identically | rerun the export, test, deploy |
| Change how weather maps to visibility | `cameraClarity()` in `app.js` | test, deploy |
| Change which incidents force which mode | `INCIDENT_POLICY` in `app.js` (major delay rule in `parseIncidents()`, `odd_network.js`) | test, deploy |
| Change the look | `styles.css` | test, deploy |
| Change what the proxy allows | `deploy/functions/api/tomtom/[[path]].js` | test with `wrangler pages dev`, deploy |

**Regenerating the rules from a CSV** (run from `project/`):

```bash
source ../.venv/bin/activate
python scripts/export_dashboard_rules.py \
    --features ../final_features_combined.csv \
    --thresholds ../odd_mode_thresholds.json
```

It prints the cut-offs side by side and refuses to write anything if they
don't match the JSON. It also prints the Normal / Degraded / Takeover split on
the corpus, and keeps the old file as `odd_rules.previous.js`. Leave out
`--thresholds` when you changed the percentiles and want new cut-offs computed
from the CSV.

## 6. Testing a change locally

1. Open `dashboard/index.html` in a browser (double click is fine). It uses the
   key in `config.js` and calls TomTom directly.
2. Hard refresh (`Ctrl+Shift+R`) after every edit.
3. Check the side panel: every Data row green, and road counts that make sense
   for the weather. Hover a few roads and read the rule inputs.

To test exactly what will be deployed, including the proxy:

```bash
cd ../deploy
echo 'TOMTOM_API_KEY=your_key' > .dev.vars        # once; gitignored
./build.sh && npx wrangler pages dev public       # open http://localhost:8788
```

## 7. Pushing to production

```bash
cd project/deploy
./build.sh && npx wrangler pages deploy public --project-name odd-readiness-map --branch main
```

* `build.sh` copies the dashboard into `deploy/public/`, writes a `config.js`
  with no key that points at `/api/tomtom`, and stops if your key is found
  anywhere in the output.
* `wrangler pages deploy` uploads `public/` (the site) and `functions/` (the
  proxy). The TomTom key is a Cloudflare secret and is added by the proxy on
  the server.
* **Always pass `--branch main`.** Without it the upload becomes a Preview,
  which has no key, and traffic shows "Unavailable".
* Changes are live as soon as the command finishes. Visitors need a hard
  refresh.

**Rolling back.** Cloudflare dashboard → Workers & Pages → odd-readiness-map →
Deployments → the menu on an earlier Production deployment → Rollback. For the
rules only, copy `odd_rules.previous.js` over `odd_rules.js` and deploy again.

**Changing the key.** `npx wrangler pages secret put TOMTOM_API_KEY --project-name odd-readiness-map`,
then deploy again.

## 8. Limitations to state in any write-up

* Only visibility and traffic density are live. The other three rule inputs
  are corpus medians, because they need a camera on the road.
* The percentile bridge and the haze formula are modelling assumptions that
  map road conditions onto camera feature space. They are not measurements.
* Stages 5 (copula ODD region) and 6 (perception monitor) need camera frames
  and are not run live; the map shows Stage 7's mode plus the incident policy.
* Weather is sampled on a 0.25° grid (about 25 km), so every road in one cell
  shares the same weather.
* All visitors share one TomTom free allowance (200,000 traffic tiles a month).

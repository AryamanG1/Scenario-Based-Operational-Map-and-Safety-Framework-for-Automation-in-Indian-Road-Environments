"""Fetch India's major road network from OpenStreetMap for the dashboard.

Queries the Overpass API once per Indian state / union territory (all 36
admin_level=4 regions, by ISO 3166-2 code) for every way tagged
highway=motorway|trunk|primary, then:

  1. de-duplicates ways that straddle a state border (by OSM way id),
  2. groups each state's ways by road identity (ref, else name),
  3. chains each group's segments into as few continuous polylines as
     possible (OSM splits a road at every junction; consecutive ways share
     an exact node coordinate),
  4. simplifies each polyline (Ramer-Douglas-Peucker) and rounds
     coordinates, to keep the output small enough for a browser,
  5. writes dashboard/india_roads.js as `const INDIA_ROADS = [...]`.

The output is a .js file, not .json, for the same reason as
pipeline_stats.js: the dashboard is opened over file://, where fetch() of a
local file is blocked but a <script src> is not.

Output contract (one entry per road per state):

    {
      "state": "Punjab",          # admin_level=4 region name (English)
      "state_code": "IN-PB",      # ISO 3166-2
      "name": "Grand Trunk Road", # OSM name tag, "" if absent
      "ref": "NH44",              # OSM ref tag, "" if absent
      "highway": "trunk",         # motorway | trunk | primary
      "lines": [[[lat, lng], ...], ...]   # one or more polylines
    }

OSM highway classes in India roughly correspond to:
  motorway -> expressways, trunk -> National Highways, primary -> State
  Highways / major district roads. This is OSM tagging convention, not an
  official NHAI/MoRTH classification.

Raw Overpass responses are cached per state in data/osm_cache/, so an
interrupted run resumes where it stopped; pass --refresh to re-download.
Stdlib only -- no extra dependencies.

Usage (from project/):
    python scripts/fetch_india_roads.py
    python scripts/fetch_india_roads.py --classes motorway,trunk          # NH only, smaller file
    python scripts/fetch_india_roads.py --states IN-PB,IN-HR,IN-CH       # subset
    python scripts/fetch_india_roads.py --tolerance 0.001                # coarser, smaller file

Data (c) OpenStreetMap contributors, ODbL 1.0. Attribution is shown on the map.
"""

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "osm_cache")
OUTPUT_JS = os.path.join(PROJECT_ROOT, "dashboard", "india_roads.js")

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
USER_AGENT = "odd-dashboard-road-fetcher/1.0 (academic project)"

# All 28 states + 8 union territories, as tagged on OSM admin_level=4 relations.
STATES = {
    "IN-AN": "Andaman and Nicobar Islands", "IN-AP": "Andhra Pradesh",
    "IN-AR": "Arunachal Pradesh", "IN-AS": "Assam", "IN-BR": "Bihar",
    "IN-CH": "Chandigarh", "IN-CG": "Chhattisgarh",
    "IN-DH": "Dadra and Nagar Haveli and Daman and Diu", "IN-DL": "Delhi",
    "IN-GA": "Goa", "IN-GJ": "Gujarat", "IN-HR": "Haryana",
    "IN-HP": "Himachal Pradesh", "IN-JK": "Jammu and Kashmir",
    "IN-JH": "Jharkhand", "IN-KA": "Karnataka", "IN-KL": "Kerala",
    "IN-LA": "Ladakh", "IN-LD": "Lakshadweep", "IN-MP": "Madhya Pradesh",
    "IN-MH": "Maharashtra", "IN-MN": "Manipur", "IN-ML": "Meghalaya",
    "IN-MZ": "Mizoram", "IN-NL": "Nagaland", "IN-OD": "Odisha",
    "IN-PY": "Puducherry", "IN-PB": "Punjab", "IN-RJ": "Rajasthan",
    "IN-SK": "Sikkim", "IN-TN": "Tamil Nadu", "IN-TS": "Telangana",
    "IN-TR": "Tripura", "IN-UP": "Uttar Pradesh", "IN-UK": "Uttarakhand",
    "IN-WB": "West Bengal",
}


def build_query(state_code: str, classes: list) -> str:
    pattern = "|".join(classes)
    return (
        "[out:json][timeout:600][maxsize:1073741824];"
        f'area["ISO3166-2"="{state_code}"]["admin_level"="4"]->.s;'
        f'way["highway"~"^({pattern})$"](area.s);'
        "out tags geom qt;"
    )


def overpass(query: str, max_attempts: int = 8) -> dict:
    """POSTs a query, rotating endpoints with exponential backoff on 429/5xx/timeouts."""
    body = urllib.parse.urlencode({"data": query}).encode()
    delay = 15
    last_err = None
    for attempt in range(max_attempts):
        url = ENDPOINTS[attempt % len(ENDPOINTS)]
        req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=660) as resp:
                raw = resp.read()
            data = json.loads(raw)
            if "remark" in data and not data.get("elements"):
                raise RuntimeError(f"Overpass remark: {data['remark'][:200]}")
            return data
        # OSError covers URLError, timeouts and dropped connections;
        # HTTPException covers RemoteDisconnected / IncompleteRead.
        except (OSError, http.client.HTTPException, json.JSONDecodeError, RuntimeError) as err:
            last_err = err
            print(f"    attempt {attempt + 1}/{max_attempts} via {urllib.parse.urlparse(url).netloc} failed: "
                  f"{str(err)[:120]} -- retrying in {delay}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 240)
    raise RuntimeError(f"Overpass query failed after {max_attempts} attempts: {last_err}")


def load_state(state_code: str, classes: list, refresh: bool) -> dict:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{state_code}_{'-'.join(classes)}.json")
    if os.path.exists(cache) and not refresh:
        with open(cache) as f:
            return json.load(f)
    data = overpass(build_query(state_code, classes))
    tmp = cache + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, cache)
    return data


def chain_segments(segments: list) -> list:
    """Joins segments that share an exact endpoint into longer polylines."""
    segments = [list(s) for s in segments if len(s) >= 2]
    by_end = defaultdict(set)
    for i, s in enumerate(segments):
        by_end[s[0]].add(i)
        by_end[s[-1]].add(i)
    used = [False] * len(segments)

    def take(point, exclude):
        for j in by_end.get(point, ()):
            if not used[j] and j != exclude:
                return j
        return None

    lines = []
    for i in range(len(segments)):
        if used[i]:
            continue
        used[i] = True
        line = list(segments[i])
        # extend forward
        while True:
            j = take(line[-1], i)
            if j is None:
                break
            used[j] = True
            seg = segments[j]
            line.extend(seg[1:] if seg[0] == line[-1] else list(reversed(seg))[1:])
        # extend backward
        while True:
            j = take(line[0], i)
            if j is None:
                break
            used[j] = True
            seg = segments[j]
            head = seg[:-1] if seg[-1] == line[0] else list(reversed(seg))[:-1]
            line = head + line
        lines.append(line)
    return lines


def simplify(points: list, tol: float) -> list:
    """Iterative Ramer-Douglas-Peucker in degree space."""
    if len(points) < 3 or tol <= 0:
        return points
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    tol2 = tol * tol
    while stack:
        a, b = stack.pop()
        (ay, ax), (by, bx) = points[a], points[b]
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        best, best_i = -1.0, -1
        for k in range(a + 1, b):
            py, px = points[k]
            if seg2 == 0:
                d2 = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg2))
                d2 = (px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2
            if d2 > best:
                best, best_i = d2, k
        if best > tol2:
            keep[best_i] = True
            stack.append((a, best_i))
            stack.append((best_i, b))
    return [p for p, k in zip(points, keep) if k]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classes", default="motorway,trunk,primary",
                        help="Comma-separated OSM highway classes (default: motorway,trunk,primary).")
    parser.add_argument("--states", default="", help="Comma-separated ISO 3166-2 codes (default: all 36).")
    parser.add_argument("--tolerance", type=float, default=0.0005,
                        help="Simplification tolerance in degrees (~0.0005 = ~50 m). 0 disables.")
    parser.add_argument("--min_length_points", type=int, default=2, help="Drop polylines shorter than this.")
    parser.add_argument("--refresh", action="store_true", help="Ignore cache and re-download.")
    parser.add_argument("--output", default=OUTPUT_JS)
    args = parser.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    codes = [c.strip() for c in args.states.split(",") if c.strip()] or list(STATES)
    unknown = [c for c in codes if c not in STATES]
    if unknown:
        sys.exit(f"Unknown state codes: {unknown}. Valid: {sorted(STATES)}")

    seen_way_ids = set()
    roads = []
    failed = []
    total_points = 0
    for n, code in enumerate(codes, 1):
        print(f"[{n}/{len(codes)}] {code} {STATES[code]}", flush=True)
        try:
            data = load_state(code, classes, args.refresh)
        except RuntimeError as err:
            print(f"    SKIPPED: {err}", flush=True)
            failed.append(code)
            continue

        groups = defaultdict(list)
        names = defaultdict(Counter)
        n_ways = 0
        for el in data.get("elements", []):
            if el.get("type") != "way" or el["id"] in seen_way_ids or "geometry" not in el:
                continue
            seen_way_ids.add(el["id"])
            n_ways += 1
            tags = el.get("tags", {})
            ref = tags.get("ref", "").strip()
            name = tags.get("name:en", tags.get("name", "")).strip()
            hw = tags.get("highway", "")
            key = (hw, ref, "" if ref else name)
            groups[key].append([(round(p["lat"], 6), round(p["lon"], 6)) for p in el["geometry"]])
            if name:
                names[key][name] += 1

        state_roads = 0
        for (hw, ref, name_key), segs in groups.items():
            counts = names.get((hw, ref, name_key))
            display_name = counts.most_common(1)[0][0] if counts else name_key
            lines = []
            for line in chain_segments(segs):
                s = simplify(line, args.tolerance)
                if len(s) >= args.min_length_points:
                    lines.append([[round(y, 5), round(x, 5)] for y, x in s])
            if not lines:
                continue
            total_points += sum(len(l) for l in lines)
            roads.append({
                "state": STATES[code],
                "state_code": code,
                "name": display_name,
                "ref": ref,
                "highway": hw,
                "lines": lines,
            })
            state_roads += 1
        print(f"    {n_ways} ways -> {state_roads} roads", flush=True)

    with open(args.output, "w") as f:
        f.write("// Auto-generated by scripts/fetch_india_roads.py -- do not edit by hand.\n")
        f.write("// Road geometry (c) OpenStreetMap contributors, ODbL 1.0.\n")
        f.write(f"// Classes: {','.join(classes)}; tolerance: {args.tolerance} deg; "
                f"generated {time.strftime('%Y-%m-%d')}.\n")
        f.write("const INDIA_ROADS = ")
        json.dump(roads, f, separators=(",", ":"))
        f.write(";\n")

    size_mb = os.path.getsize(args.output) / 1e6
    print(f"\nWrote {len(roads)} roads, {total_points} points, {size_mb:.1f} MB -> {args.output}")
    if failed:
        print(f"FAILED states (re-run to retry; cached states are skipped): {','.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

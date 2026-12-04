// ODD mode on every road TomTom has live traffic for.
//
// TomTom's Traffic Flow *vector* tiles (their own free quota, separate from
// the raster overlay: 200,000 tiles/month) carry each road segment's geometry
// plus its live relative speed (current speed / free-flow speed, 0..1). Every
// segment in view goes through the same classifyRoad() -> assign_mode() path
// as the named roads in app.js:
//
//   congestion = closed ? 1 : 1 - relative_speed            (TomTom, live)
//   weather    = Open-Meteo at the tile centre, snapped to a 0.25° (~25 km)
//                grid so one request covers many tiles       (live)
//
// Segments carry no street names in TomTom's tiles; the hover card shows the
// road class instead. Loaded after app.js and uses its globals (map,
// layerControl, classifyRoad, buildDetails, MODE_STYLE, tomtomUrl, TOMTOM_ON, WMO,
// REFRESH_MS, polylines, clamp01).

// Minimal Mapbox Vector Tile (protobuf) decoder: layers -> features with
// properties and geometry in tile units (0..extent). Spec:
// https://github.com/mapbox/vector-tile-spec/tree/master/2.1
function decodeMVT(arrayBuffer) {
  const buf = new Uint8Array(arrayBuffer);
  const view = new DataView(arrayBuffer);
  const text = new TextDecoder();
  const varint = (p) => {
    let result = 0;
    let mul = 1;
    let b;
    do {
      b = buf[p.i++];
      result += (b & 0x7f) * mul;
      mul *= 128;
    } while (b & 0x80);
    return result;
  };
  // Calls cb(field, wireType, a, b): varint -> a = value; length-delimited ->
  // [a, b) byte range; fixed32/fixed64 -> a = byte offset.
  const each = (start, end, cb) => {
    const p = { i: start };
    while (p.i < end) {
      const key = varint(p);
      const field = Math.floor(key / 8);
      const wire = key % 8;
      if (wire === 0) cb(field, wire, varint(p));
      else if (wire === 2) {
        const len = varint(p);
        const s = p.i;
        p.i += len;
        cb(field, wire, s, s + len);
      } else if (wire === 1) { cb(field, wire, p.i); p.i += 8; }
      else if (wire === 5) { cb(field, wire, p.i); p.i += 4; }
      else throw new Error(`Unsupported protobuf wire type ${wire}`);
    }
  };
  const packed = (s, e) => {
    const out = [];
    const p = { i: s };
    while (p.i < e) out.push(varint(p));
    return out;
  };
  const zigzag = (n) => (n % 2 ? -(n + 1) / 2 : n / 2);
  const readValue = (s, e) => {
    let v = null;
    each(s, e, (f, w, a, b) => {
      if (f === 1) v = text.decode(buf.subarray(a, b));
      else if (f === 2) v = view.getFloat32(a, true);
      else if (f === 3) v = view.getFloat64(a, true);
      else if (f === 4 || f === 5) v = a;
      else if (f === 6) v = zigzag(a);
      else if (f === 7) v = !!a;
    });
    return v;
  };
  const toLines = (g) => {
    const out = [];
    let x = 0;
    let y = 0;
    let cur = null;
    for (let i = 0; i < g.length;) {
      const cmd = g[i++];
      const id = cmd & 7;
      const count = cmd >> 3;
      if (id === 1 || id === 2) {
        for (let k = 0; k < count; k++) {
          x += zigzag(g[i++]);
          y += zigzag(g[i++]);
          if (id === 1) { cur = [[x, y]]; out.push(cur); } else cur.push([x, y]);
        }
      } else if (id === 7 && cur) cur.push(cur[0]);
    }
    return out;
  };

  const layers = [];
  each(0, buf.length, (f, w, s, e) => {
    if (f !== 3 || w !== 2) return;
    const layer = { name: "", extent: 4096, features: [] };
    const keys = [];
    const values = [];
    const rawFeatures = [];
    each(s, e, (lf, lw, a, b) => {
      if (lf === 1) layer.name = text.decode(buf.subarray(a, b));
      else if (lf === 2) rawFeatures.push([a, b]);
      else if (lf === 3) keys.push(text.decode(buf.subarray(a, b)));
      else if (lf === 4) values.push(readValue(a, b));
      else if (lf === 5) layer.extent = a;
    });
    rawFeatures.forEach(([a, b]) => {
      const feat = { type: 0, properties: {}, geometry: [] };
      each(a, b, (ff, fw, x, y) => {
        if (ff === 2 && fw === 2) {
          const t = packed(x, y);
          for (let j = 0; j + 1 < t.length; j += 2) feat.properties[keys[t[j]]] = values[t[j + 1]];
        } else if (ff === 3) feat.type = x;
        else if (ff === 4 && fw === 2) feat.geometry = toLines(packed(x, y));
      });
      layer.features.push(feat);
    });
    layers.push(layer);
  });
  return layers;
}

function initOddNetwork() {
  if (!TOMTOM_ON) {
    UI.setRoads({ Normal: 0, Degraded: 0, Takeover: 0 }, "Add a free TomTom key in config.js to color every road.");
    return;
  }

  const TILE = 512; // one 512 px tile = one TomTom tile one zoom level up: 4x fewer requests
  const TAGS = encodeURIComponent("[road_type,traffic_level,traffic_road_coverage,left_hand_traffic,road_closure,road_category,road_subcategory]");
  const tileUrl = (z, x, y) => tomtomUrl(`/traffic/map/4/tile/flow/relative/${z}/${x}/${y}.pbf`, `tags=${TAGS}`);
  const incidentUrl = (z, x, y) => tomtomUrl(`/traffic/map/4/tile/incidents/${z}/${x}/${y}.pbf`);
  const INCIDENT_TOL = 3; // px (of a 512 px tile) between a road segment and an incident's line
  const WIDTH = { motorway: 4.5, trunk: 4, primary: 3.5, secondary: 3, tertiary: 2.5, street: 2 };
  const DRAW_ORDER = { Normal: 0, Degraded: 1, Takeover: 2 };
  const ASSUMED_CLEAR = { visibility_m: 10000, precipitation_mm: 0, is_day: true, weather: "Unavailable (assumed clear)" };

  const store = new Map();       // tile key -> { coords, segments }
  const controllers = new Map(); // tile key -> AbortController
  const tileKeys = new WeakMap(); // tile element -> tile key
  const keyOf = (c) => `${c.x}:${c.y}:${c.z}`;
  let lastError = null;
  let tilesFetched = 0;

  // ---- weather: one Open-Meteo point per 0.25° cell, batched ----
  const weatherCells = new Map(); // "lat,lng" -> Promise<signals | null>
  let queue = [];
  let timer = null;
  function weatherAt(lat, lng) {
    const la = (Math.round(lat * 4) / 4).toFixed(2);
    const lo = (Math.round(lng * 4) / 4).toFixed(2);
    const key = `${la},${lo}`;
    if (!weatherCells.has(key)) {
      weatherCells.set(key, new Promise((resolve) => {
        queue.push({ la, lo, resolve });
        if (!timer) timer = setTimeout(flushWeather, 80);
      }));
    }
    return weatherCells.get(key);
  }
  async function flushWeather() {
    const batch = queue.splice(0, 100);
    timer = queue.length ? setTimeout(flushWeather, 80) : null;
    try {
      const url = "https://api.open-meteo.com/v1/forecast"
        + `?latitude=${batch.map((b) => b.la).join(",")}`
        + `&longitude=${batch.map((b) => b.lo).join(",")}`
        + "&current=precipitation,visibility,is_day,weather_code,temperature_2m,relative_humidity_2m&timezone=auto";
      const [resp, aqList] = await Promise.all([fetch(url), fetchAirQuality(batch.map((b) => [b.la, b.lo]))]);
      if (!resp.ok) throw new Error(`Open-Meteo HTTP ${resp.status}`);
      const data = await resp.json();
      const list = Array.isArray(data) ? data : [data];
      batch.forEach((b, i) => {
        const c = list[i] && list[i].current;
        if (!c) { b.resolve(null); return; }
        const signals = {
          visibility_m: c.visibility,
          precipitation_mm: c.precipitation,
          is_day: c.is_day === 1,
          weather: WMO[c.weather_code] || `WMO code ${c.weather_code}`,
          temperature: c.temperature_2m,
          humidity: c.relative_humidity_2m,
        };
        applyAirQuality(signals, aqList[i]);
        b.resolve(signals);
      });
    } catch (err) {
      console.warn(err);
      batch.forEach((b) => b.resolve(null));
    }
  }

  // ---- one TomTom segment -> a road object classifyRoad()/buildDetails() understand ----
  function classifySegment(props, wx) {
    const rel = typeof props.traffic_level === "number" ? clamp01(props.traffic_level) : null;
    const closed = props.road_closure === true || props.road_closure === "true";
    const road = {
      road_name: props.road_type || "Road segment", // replaced by the street name when one is found
      road_type: props.road_type || "Road",
      signals: {
        ...wx.signals,
        congestion: closed ? 1 : rel == null ? 0.5 : 1 - rel,
        relative_speed: rel,
        road_closure: closed,
      },
      sources: { weather: wx.source, traffic: rel == null && !closed ? "dataset median" : "live" },
    };
    road.mode = classifyRoad(road).mode;
    road.width = WIDTH[props.road_category] || 2.5;
    return road;
  }

  // ---- incidents: TomTom incident vector tile for the same z/x/y ----
  let incidentError = null;
  // Incidents are fetched one zoom level deeper than flow (the four 256 px
  // child tiles of this 512 px tile), i.e. at the zoom TomTom draws its
  // incident arrows. The coarser tile merges nearby incidents into clusters
  // and drops most of them (central Delhi, 2026-12-03: 4 incidents in the
  // z12 tile vs 27 in its four z13 children), which left arrows sitting on
  // uncolored roads.
  async function fetchIncidents(c, signal) {
    const quads = [[0, 0], [1, 0], [0, 1], [1, 1]];
    const parts = await Promise.all(quads.map(async ([dx, dy]) => {
      try {
        const resp = await fetch(incidentUrl(c.z, c.x * 2 + dx, c.y * 2 + dy), { signal });
        tilesFetched += 1;
        if (resp.status === 204) return [];
        if (!resp.ok) throw new Error(`TomTom incident tile HTTP ${resp.status}`);
        incidentError = null;
        return parseIncidents(decodeMVT(await resp.arrayBuffer()), dx * TILE / 2, dy * TILE / 2, TILE / 2);
      } catch (err) {
        if (err.name === "AbortError") throw err;
        incidentError = err.message;
        console.warn(err);
        return [];
      }
    }));
    return parts.flat();
  }

  const bboxOf = (lines, pad) => {
    const b = [Infinity, Infinity, -Infinity, -Infinity];
    lines.forEach((ln) => ln.forEach(([x, y]) => {
      b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y);
      b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y);
    }));
    return [b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad];
  };
  const overlaps = (a, b) => a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];

  // "Traffic incident flow" holds each incident as the line of road it covers,
  // with up to several categories (icon_category_0, _1, ...).
  // ox, oy, size: where this (possibly child) tile sits inside the 512 px tile.
  function parseIncidents(layers, ox = 0, oy = 0, size = TILE) {
    const out = [];
    layers.forEach((layer) => {
      if (layer.name !== "Traffic incident flow") return;
      const sc = size / layer.extent;
      layer.features.forEach((f) => {
        if (f.type !== 2 || !f.geometry.length) return;
        const entries = [];
        for (let k = 0; k < 8; k++) {
          const cat = f.properties[`icon_category_${k}`];
          if (cat == null) break;
          const pol = INCIDENT_POLICY[cat];
          const description = f.properties[`description_${k}`] || "";
          // TomTom magnitude: 0 unknown, 1 minor, 2 moderate, 3 major, 4
          // undefined (closures). Major delays are the red arrows on the
          // incident layer; any incident at that level forces Takeover, so
          // every red arrow sits on a Takeover road.
          const major = (f.properties.magnitude || 0) >= 3;
          let mode = pol ? pol.mode : null; // minor/moderate jams: congestion handles them
          if (major) mode = "Takeover";
          entries.push({
            label: pol ? pol.label : cat === 6 ? description || "Traffic jam" : `Incident type ${cat}`,
            mode,
            description,
            delay: f.properties.delay || 0,
          });
        }
        if (!entries.length) return;
        const lines = f.geometry.map((ln) => ln.map(([x, y]) => [ox + x * sc, oy + y * sc]));
        out.push({ entries, lines, bbox: bboxOf(lines, INCIDENT_TOL), roadType: f.properties.road_type || "" });
      });
    });
    return out;
  }

  // Line-to-line matching, shared by incidents and names. A road segment is
  // "on" another line when enough of its edge midpoints lie within `tol` of
  // it. Midpoints, not vertices, so a cross street that only touches the line
  // at a junction isn't caught.
  function segmentMidpoints(seg) {
    if (!seg.mids) {
      seg.mids = [];
      seg.lines.forEach((ln) => {
        for (let i = 1; i < ln.length; i++) seg.mids.push([(ln[i - 1][0] + ln[i][0]) / 2, (ln[i - 1][1] + ln[i][1]) / 2]);
      });
      seg.bbox = bboxOf(seg.lines, 0);
    }
    return seg.mids;
  }
  function fractionNear(mids, cand, tol) {
    if (!mids.length) return 0;
    let near = 0;
    mids.forEach(([px, py]) => {
      if (px < cand.bbox[0] || px > cand.bbox[2] || py < cand.bbox[1] || py > cand.bbox[3]) return;
      const close = cand.lines.some((ln) => {
        for (let i = 1; i < ln.length; i++) {
          if (distToSegment(px, py, ln[i - 1][0], ln[i - 1][1], ln[i][0], ln[i][1]) <= tol) return true;
        }
        return false;
      });
      if (close) near += 1;
    });
    return near / mids.length;
  }

  // Incidents: every incident covering at least half the segment applies.
  // 1. A segment takes an incident when the incident covers at least half of
  //    the segment.
  // 2. TomTom segments often run junction to junction, so a short jam on a
  //    long segment covers less than half of it. Coloring the whole segment
  //    would overstate the jam, and testing "most of the incident lies on
  //    this segment" wrongly catches every road at a junction. Instead, any
  //    downgrading incident not already carried by a segment that way is
  //    added as its OWN short stretch, drawn exactly where TomTom's arrow
  //    is, with the conditions and name of the road it lies on.
  const dedupe = (list) => {
    const seen = new Set();
    return list.filter((h) => !seen.has(h.label) && seen.add(h.label));
  };
  function attachIncidents(segments, incidents) {
    if (!incidents.length) return;
    const carried = new Set();
    segments.forEach((seg) => {
      const mids = segmentMidpoints(seg);
      const hits = [];
      incidents.forEach((inc) => {
        if (overlaps(seg.bbox, inc.bbox) && fractionNear(mids, inc, INCIDENT_TOL) >= 0.5) {
          hits.push(...inc.entries);
          carried.add(inc);
        }
      });
      if (!hits.length) return;
      seg.incidents = dedupe(hits);
      seg.mode = classifyRoad(seg).mode;
    });

    incidents.forEach((inc) => {
      if (carried.has(inc)) return;
      const forcing = inc.entries.some((e) => e.mode && SEVERITY[e.mode] > SEVERITY.Normal);
      if (!forcing) return;
      // The road it lies on: the segment closest to most of its points.
      const incMids = segmentMidpoints({ lines: inc.lines });
      let host = null;
      let hostF = 0;
      segments.forEach((seg) => {
        if (!overlaps(seg.bbox, inc.bbox) || seg.isIncident) return;
        const pad = INCIDENT_TOL * 2;
        const f = fractionNear(incMids, { lines: seg.lines, bbox: [seg.bbox[0] - pad, seg.bbox[1] - pad, seg.bbox[2] + pad, seg.bbox[3] + pad] }, pad);
        if (f > hostF) { hostF = f; host = seg; }
      });
      // No flow segment under it (minor roads are left out of flow tiles at
      // lower zoom): still draw the stretch, with this tile's weather and
      // the road type TomTom gives the incident, so every arrow is colored.
      const template = host || segments.find((sg) => !sg.isIncident);
      if (!template) return;
      const base = host || {
        ...template,
        road_name: inc.roadType || "Road segment",
        road_type: inc.roadType || "Road",
        street: "",
        routes: [],
        name_source: null,
        incidents: [],
        signals: { ...template.signals, congestion: 0.5, relative_speed: null, road_closure: false },
        sources: { weather: template.sources.weather, traffic: "dataset median" },
        width: 3,
      };
      const stretch = {
        ...base,
        lines: inc.lines,
        mids: null,
        bbox: null,
        isIncident: true,
        incidents: dedupe([...(base.incidents || []), ...inc.entries]),
        width: base.width + 1,
      };
      segmentMidpoints(stretch);
      stretch.mode = classifyRoad(stretch).mode;
      segments.push(stretch);
    });
  }

  // ---- road names: TomTom map vector tile for the same z/x/y ----
  // The map tile's road layers ("Major road", "Local road", "International
  // road", ...) carry each road's geometry with its `name` and route numbers
  // (`icon_text`, `icon_text_0`, ... e.g. "NH44"). Each traffic segment takes
  // the name of the road line it overlaps most (at least half its length).
  const mapUrl = (z, x, y) => tomtomUrl(`/map/1/tile/basic/main/${z}/${x}/${y}.pbf`);
  const NAME_TOL = 4; // px of a 512 px tile
  const ROAD_LAYER = /road|motorway|highway|tunnel|bridge|street/i;
  let namesError = null;

  async function fetchNames(c, signal) {
    try {
      const resp = await fetch(mapUrl(c.z - 1, c.x, c.y), { signal });
      tilesFetched += 1;
      if (resp.status === 204) return [];
      if (!resp.ok) throw new Error(`TomTom map tile HTTP ${resp.status}`);
      namesError = null;
      return parseNameLines(decodeMVT(await resp.arrayBuffer()));
    } catch (err) {
      if (err.name === "AbortError") throw err;
      namesError = err.message;
      console.warn(err);
      return [];
    }
  }

  function parseNameLines(layers) {
    const out = [];
    layers.forEach((layer) => {
      if (!ROAD_LAYER.test(layer.name)) return;
      const sc = TILE / layer.extent;
      layer.features.forEach((f) => {
        if (f.type !== 2 || !f.geometry.length) return;
        const p = f.properties;
        const routes = [...new Set(Object.keys(p)
          .filter((k) => /^icon_text(_\d+)?$/.test(k))
          .map((k) => p[k])
          .filter((v) => typeof v === "string" && v.trim()))];
        if (!p.name && !routes.length) return;
        const lines = f.geometry.map((ln) => ln.map(([x, y]) => [x * sc, y * sc]));
        out.push({ name: p.name || "", routes, lines, bbox: bboxOf(lines, NAME_TOL) });
      });
    });
    return out;
  }

  const streetLabel = (seg) => {
    const routes = (seg.routes || []).join(", ");
    if (seg.street) return routes ? `${seg.street} (${routes})` : seg.street;
    return routes || null;
  };

  function attachNames(segments, nameLines) {
    if (!nameLines.length) return;
    segments.forEach((seg) => {
      const mids = segmentMidpoints(seg);
      let best = null;
      let bestF = 0;
      nameLines.forEach((nl) => {
        if (!overlaps(seg.bbox, nl.bbox)) return;
        const f = fractionNear(mids, nl, NAME_TOL);
        if (f > bestF) { bestF = f; best = nl; }
      });
      if (!best || bestF < 0.5) return;
      seg.street = best.name;
      seg.routes = best.routes;
      seg.name_source = "TomTom map data";
      seg.road_name = streetLabel(seg);
    });
  }

  // Fallback for a segment the map tile didn't name: one TomTom reverse
  // geocode at the hovered point (20,000/month free), cached on the segment.
  function nameByGeocode(seg, latlng) {
    if (seg.geocoded) return;
    seg.geocoded = true;
    const url = tomtomUrl(`/search/2/reverseGeocode/${latlng.lat.toFixed(6)},${latlng.lng.toFixed(6)}.json`, "radius=30&returnRoadUse=true");
    fetch(url)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        const a = d && d.addresses && d.addresses[0] && d.addresses[0].address;
        if (!a || (!a.streetName && !(a.routeNumbers || []).length)) return;
        seg.street = a.streetName || "";
        seg.routes = a.routeNumbers || [];
        seg.name_source = "TomTom reverse geocode (nearest street)";
        seg.road_name = streetLabel(seg);
        if (hovered === seg) tip.setContent(buildDetails(seg));
      })
      .catch((err) => console.warn(err));
  }

  async function loadTile(c, signal) {
    const [resp, incidents, nameLines] = await Promise.all([
      fetch(tileUrl(c.z - 1, c.x, c.y), { signal }),
      fetchIncidents(c, signal),
      fetchNames(c, signal),
    ]);
    tilesFetched += 1;
    if (resp.status === 204) return [];
    if (!resp.ok) throw new Error(`TomTom vector tile HTTP ${resp.status}${resp.status === 403 ? " (key or quota)" : ""}`);
    const layers = decodeMVT(await resp.arrayBuffer());
    const centre = map.unproject(L.point((c.x + 0.5) * TILE, (c.y + 0.5) * TILE), c.z);
    const w = await weatherAt(Math.max(-85, Math.min(85, centre.lat)), centre.lng);
    const wx = w ? { signals: w, source: "live" } : { signals: ASSUMED_CLEAR, source: "assumed clear" };
    const segments = [];
    layers.forEach((layer) => {
      const s = TILE / layer.extent;
      layer.features.forEach((f) => {
        if (f.type !== 2 || !f.geometry.length) return; // LineStrings only
        const road = classifySegment(f.properties, wx);
        road.lines = f.geometry.map((line) => line.map(([x, y]) => [x * s, y * s]));
        segments.push(road);
      });
    });
    attachIncidents(segments, incidents);
    attachNames(segments, nameLines);
    return { segments, nameLines };
  }

  function draw(canvas, segments) {
    const dpr = window.devicePixelRatio || 1;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.globalAlpha = 0.9;
    [...segments].sort((a, b) => DRAW_ORDER[a.mode] - DRAW_ORDER[b.mode]).forEach((r) => {
      ctx.strokeStyle = MODE_STYLE[r.mode].color;
      ctx.lineWidth = r.width;
      ctx.beginPath();
      r.lines.forEach((ln) => ln.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))));
      ctx.stroke();
    });
  }

  map.createPane("oddNetwork");
  map.getPane("oddNetwork").style.zIndex = 390; // above basemap/traffic tiles, below the named roads
  map.getPane("oddNetwork").style.pointerEvents = "none";

  const OddNetworkLayer = L.GridLayer.extend({
    createTile(coords, done) {
      const tile = L.DomUtil.create("canvas", "odd-network-tile");
      const dpr = window.devicePixelRatio || 1;
      tile.width = TILE * dpr;
      tile.height = TILE * dpr;
      const key = keyOf(coords);
      tileKeys.set(tile, key);
      const ctrl = new AbortController();
      controllers.set(key, ctrl);
      loadTile(coords, ctrl.signal)
        .then(({ segments, nameLines }) => {
          if (ctrl.signal.aborted) return;
          draw(tile, segments);
          store.set(key, { coords, segments, nameLines });
          drawWaitingLabels(key);
          lastError = null;
          schedulePanel();
        })
        .catch((err) => {
          if (err.name === "AbortError") return;
          lastError = err.message;
          console.warn(err);
          schedulePanel();
        })
        .finally(() => {
          if (controllers.get(key) === ctrl) controllers.delete(key);
          done(null, tile);
        });
      return tile;
    },
  });

  const layer = new OddNetworkLayer({
    tileSize: TILE,
    pane: "oddNetwork",
    minZoom: 5,
    maxZoom: 22,
    updateWhenZooming: false,
    keepBuffer: 1,
    attribution: "Traffic &copy; TomTom",
  });
  layer.on("tileunload", (e) => {
    const key = tileKeys.get(e.tile);
    if (!key) return;
    const ctrl = controllers.get(key);
    if (ctrl) ctrl.abort();
    controllers.delete(key);
    store.delete(key);
    schedulePanel();
  });
  layer.addTo(map);
  layerControl.addOverlay(layer, "Every road ODD mode");

  // ---- road-name labels, drawn from the same map-tile name lines ----
  // TomTom's raster "labels" layer was tried first, but it is mostly POI icons
  // and place names, and its 512 px tiles are upscaled (double-size text).
  // Drawing names ourselves gives road names only, at no extra quota. Labels
  // sit in their own pane above every road layer; each label tile waits for
  // the ODD tile with the same key to finish loading.
  map.createPane("roadLabels");
  map.getPane("roadLabels").style.zIndex = 450; // above road layers, below markers/tooltips
  map.getPane("roadLabels").style.pointerEvents = "none";
  const labelWaiters = new Map(); // tile key -> label canvas waiting for data

  function polylineLength(ln) {
    let len = 0;
    for (let i = 1; i < ln.length; i++) len += Math.hypot(ln[i][0] - ln[i - 1][0], ln[i][1] - ln[i - 1][1]);
    return len;
  }
  // Point and direction at the middle (by length) of a polyline.
  function midpointAlong(ln, total) {
    let acc = 0;
    for (let i = 1; i < ln.length; i++) {
      const [ax, ay] = ln[i - 1];
      const [bx, by] = ln[i];
      const d = Math.hypot(bx - ax, by - ay);
      if (acc + d >= total / 2 && d > 0) {
        const t = (total / 2 - acc) / d;
        return { x: ax + t * (bx - ax), y: ay + t * (by - ay), angle: Math.atan2(by - ay, bx - ax) };
      }
      acc += d;
    }
    return null;
  }

  function drawLabels(canvas, nameLines) {
    const dpr = window.devicePixelRatio || 1;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, TILE, TILE);
    ctx.font = '600 11px "Helvetica Neue", Helvetica, "Nimbus Sans", Arial, sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    // Longest roads first, one label per name per tile, no overlaps.
    const candidates = [];
    nameLines.forEach((nl) => {
      const text = nl.name || nl.routes.join(" · ");
      if (!text) return;
      nl.lines.forEach((ln) => candidates.push({ text, ln, len: polylineLength(ln) }));
    });
    candidates.sort((a, b) => b.len - a.len);
    const used = new Set();
    const boxes = [];
    candidates.forEach(({ text, ln, len }) => {
      if (used.has(text)) return;
      const w = ctx.measureText(text).width;
      if (len < w + 16) return; // road too short on screen to carry its name
      const m = midpointAlong(ln, len);
      if (!m) return;
      let a = m.angle;
      if (a > Math.PI / 2) a -= Math.PI; // keep text upright
      if (a < -Math.PI / 2) a += Math.PI;
      const hw = (Math.abs(Math.cos(a)) * w + Math.abs(Math.sin(a)) * 12) / 2 + 2;
      const hh = (Math.abs(Math.sin(a)) * w + Math.abs(Math.cos(a)) * 12) / 2 + 2;
      const box = [m.x - hw, m.y - hh, m.x + hw, m.y + hh];
      if (box[0] < 2 || box[1] < 2 || box[2] > TILE - 2 || box[3] > TILE - 2) return; // would be cut at the tile edge
      if (boxes.some((b) => overlaps(b, box))) return;
      boxes.push(box);
      used.add(text);
      ctx.save();
      ctx.translate(m.x, m.y);
      ctx.rotate(a);
      ctx.strokeStyle = "rgba(255,255,255,0.95)";
      ctx.lineWidth = 3.5;
      ctx.strokeText(text, 0, 0);
      ctx.fillStyle = "#1e293b";
      ctx.fillText(text, 0, 0);
      ctx.restore();
    });
  }

  function drawWaitingLabels(key) {
    const canvas = labelWaiters.get(key);
    const t = store.get(key);
    if (!canvas || !t) return;
    labelWaiters.delete(key);
    drawLabels(canvas, t.nameLines || []);
  }

  const RoadLabelLayer = L.GridLayer.extend({
    createTile(coords) {
      const tile = L.DomUtil.create("canvas", "road-label-tile");
      const dpr = window.devicePixelRatio || 1;
      tile.width = TILE * dpr;
      tile.height = TILE * dpr;
      const key = keyOf(coords);
      labelWaiters.set(key, tile);
      drawWaitingLabels(key); // draws now if the ODD tile already loaded
      return tile;
    },
  });
  const labels = new RoadLabelLayer({
    tileSize: TILE, pane: "roadLabels", minZoom: 12, maxZoom: 22, updateWhenZooming: false, keepBuffer: 1,
  });
  labels.on("tileunload", (e) => {
    labelWaiters.forEach((canvas, key) => { if (canvas === e.tile) labelWaiters.delete(key); });
  });
  labels.addTo(map);
  layerControl.addOverlay(labels, "Road names");

  // ---- hover: hit-test the segments of the tile under the cursor ----
  const tip = L.tooltip({ direction: "top", className: "road-tooltip", opacity: 1, offset: [0, -12] });
  const highlight = L.polyline([], { weight: 8, opacity: 1, interactive: false });
  let hovered = null;

  function distToSegment(px, py, ax, ay, bx, by) {
    const dx = bx - ax;
    const dy = by - ay;
    const len2 = dx * dx + dy * dy;
    const t = len2 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2)) : 0;
    const cx = ax + t * dx - px;
    const cy = ay + t * dy - py;
    return Math.sqrt(cx * cx + cy * cy);
  }

  // Fluid hover card. Every road hover card (this one and the named roads'
  // cards in app.js) glides after the cursor once it is open; the glide is
  // switched off while closed and during zoom so the card never flies in from
  // its old spot. Styles live under "hover card" in styles.css.
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const isCard = (t) => t && t.options && t.options.className === "road-tooltip";
  map.on("tooltipopen", (e) => {
    if (!isCard(e.tooltip)) return;
    const el = e.tooltip.getElement();
    el.classList.remove("is-gliding");
    requestAnimationFrame(() => requestAnimationFrame(() => {
      if (e.tooltip.isOpen() && !map._animatingZoom) el.classList.add("is-gliding");
    }));
  });
  map.on("tooltipclose", (e) => {
    if (isCard(e.tooltip)) e.tooltip.getElement().classList.remove("is-gliding", "is-leaving");
  });
  map.on("zoomstart", () => {
    document.querySelectorAll(".road-tooltip.is-gliding").forEach((el) => el.classList.remove("is-gliding"));
  });

  let leaveTimer = null;
  function cancelLeave() {
    if (!leaveTimer) return;
    clearTimeout(leaveTimer);
    leaveTimer = null;
    const el = tip.getElement();
    if (el) el.classList.remove("is-leaving");
  }

  function clearHover(ev) {
    if (!hovered && !map.hasLayer(highlight) && !map.hasLayer(tip)) return;
    hovered = null;
    highlight.remove();
    map.getContainer().style.cursor = "";
    const el = tip.getElement();
    // Zooming moves the card with the map, so close it at once rather than fade.
    if (!el || !map.hasLayer(tip) || reduceMotion.matches || (ev && ev.type === "zoomstart")) {
      cancelLeave();
      map.closeTooltip(tip);
      return;
    }
    if (leaveTimer) return; // already fading out
    el.classList.add("is-leaving");
    leaveTimer = setTimeout(() => { leaveTimer = null; map.closeTooltip(tip); }, 150);
  }

  function hover(e) {
    if (!map.hasLayer(layer)) return clearHover();
    // The named roads have their own hover card; don't stack two.
    if ([...polylines.values()].some((l) => l.isTooltipOpen())) return clearHover();
    const z = map.getZoom();
    const p = map.project(e.latlng, z);
    const n = Math.pow(2, z - 1);
    const tx = Math.floor(p.x / TILE);
    const ty = Math.floor(p.y / TILE);
    const t = store.get(`${((tx % n) + n) % n}:${ty}:${z}`);
    if (!t) return clearHover();
    const lx = p.x - tx * TILE;
    const ly = p.y - ty * TILE;
    // Each direction of a road is its own overlapping segment, and the most
    // severe one is drawn on top. Among segments under the cursor, pick the
    // most severe (what you see), then the closest.
    let best = null;
    let bestD = Infinity;
    t.segments.forEach((road) => {
      const tol = road.width / 2 + 4;
      road.lines.forEach((ln) => {
        for (let i = 1; i < ln.length; i++) {
          const d = distToSegment(lx, ly, ln[i - 1][0], ln[i - 1][1], ln[i][0], ln[i][1]);
          if (d > tol) continue;
          const better = !best
            || SEVERITY[road.mode] > SEVERITY[best.mode]
            || (SEVERITY[road.mode] === SEVERITY[best.mode] && d < bestD);
          if (better) { bestD = d; best = road; }
        }
      });
    });
    if (!best) return clearHover();
    if (best !== hovered) {
      hovered = best;
      if (!best.street && !(best.routes || []).length && !best.geocoded) {
        // Snap the cursor onto the segment so the geocoder names this road,
        // not a building beside it; wait until the cursor rests on it.
        let snap = null;
        let snapD = Infinity;
        best.lines.forEach((ln) => {
          for (let i = 1; i < ln.length; i++) {
            const [ax, ay] = ln[i - 1];
            const [bx, by] = ln[i];
            const dx = bx - ax;
            const dy = by - ay;
            const len2 = dx * dx + dy * dy;
            const t = len2 ? Math.max(0, Math.min(1, ((lx - ax) * dx + (ly - ay) * dy) / len2)) : 0;
            const d = Math.hypot(ax + t * dx - lx, ay + t * dy - ly);
            if (d < snapD) { snapD = d; snap = [ax + t * dx, ay + t * dy]; }
          }
        });
        const seg = best;
        const ll = map.unproject(L.point(tx * TILE + snap[0], ty * TILE + snap[1]), z);
        setTimeout(() => { if (hovered === seg) nameByGeocode(seg, ll); }, 300);
      }
      const wasOpen = map.hasLayer(tip);
      tip.setContent(buildDetails(best));
      // Already showing another road: crossfade in place instead of re-popping.
      if (wasOpen) {
        const card = tip.getElement() && tip.getElement().querySelector(".hc");
        if (card) card.classList.add("is-swap");
      }
      highlight.setLatLngs(best.lines.map((ln) => ln.map(([x, y]) => map.unproject(L.point(tx * TILE + x, ty * TILE + y), z))));
      highlight.setStyle({ color: MODE_STYLE[best.mode].color, weight: best.width + 5 });
      if (!map.hasLayer(highlight)) highlight.addTo(map);
      map.getContainer().style.cursor = "pointer";
    }
    cancelLeave();
    placeTooltip(tip, e.containerPoint || map.latLngToContainerPoint(e.latlng));
    tip.setLatLng(e.latlng);
    if (!map.hasLayer(tip)) map.openTooltip(tip);
  }

  let rafPending = false;
  let lastEvt = null;
  map.on("mousemove", (e) => {
    lastEvt = e;
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => { rafPending = false; hover(lastEvt); });
  });
  map.on("mouseout zoomstart movestart", clearHover);

  // ---- sidebar counts for the segments currently in view ----
  let panelTimer = null;
  function schedulePanel() {
    if (!panelTimer) panelTimer = setTimeout(() => { panelTimer = null; updatePanel(); }, 150);
  }
  function updatePanel() {
    if (!map.hasLayer(layer)) {
      UI.setRoads({ Normal: 0, Degraded: 0, Takeover: 0 }, "Road colors are hidden. Turn on \"Every road ODD mode\" in the layers menu.");
      return;
    }
    const z = map.getZoom();
    const pb = map.getPixelBounds();
    const centre = map.project(map.getCenter(), z);
    const counts = { Normal: 0, Degraded: 0, Takeover: 0 };
    let forced = 0;
    let centreSignals = null;
    store.forEach(({ coords, segments }) => {
      if (coords.z !== z) return;
      const x0 = coords.x * TILE;
      const y0 = coords.y * TILE;
      if (x0 > pb.max.x || x0 + TILE < pb.min.x || y0 > pb.max.y || y0 + TILE < pb.min.y) return;
      if (segments.length && centre.x >= x0 && centre.x < x0 + TILE && centre.y >= y0 && centre.y < y0 + TILE) {
        centreSignals = segments[0].signals;
      }
      segments.forEach((s) => {
        counts[s.mode] += 1;
        if ((s.incidents || []).some((i) => i.mode && SEVERITY[i.mode] > SEVERITY.Normal)) forced += 1;
      });
    });
    const total = counts.Normal + counts.Degraded + counts.Takeover;
    const parts = [`${total.toLocaleString("en-IN")} segments`];
    if (forced) parts.push(`${forced} downgraded by incidents`);
    if (z < 12) parts.push("zoom in for side streets");
    let meta = parts.join(" · ");
    if (lastError) meta = `Traffic tiles unavailable (${lastError})`;
    else if (incidentError) meta += " · incidents unavailable";
    UI.setRoads(counts, meta);
    if (lastError) UI.setSource("traffic", "Unavailable", "warn");
    if (centreSignals) {
      UI.setConditions(centreSignals, 2);
      if (centreSignals.pm2_5 != null) UI.setSource("air", "Live", "ok");
    }
  }
  map.on("moveend zoomend overlayadd overlayremove", schedulePanel);
  layer.on("load", schedulePanel);
  updatePanel();

  // Re-pull traffic and weather on the dashboard's refresh interval.
  setInterval(() => {
    if (!map.hasLayer(layer)) return;
    weatherCells.clear();
    layer.redraw();
    if (map.hasLayer(labels)) labels.redraw();
  }, REFRESH_MS);
}

if (typeof map !== "undefined") initOddNetwork();

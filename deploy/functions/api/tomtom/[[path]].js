// Cloudflare Pages Function: /api/tomtom/<path>  ->  https://api.tomtom.com/<path>
//
// The deployed map asks this function for TomTom data; the function adds the
// key from the TOMTOM_API_KEY secret, so the key never reaches the browser.
//
// Guard rails, so this is not an open proxy for your key:
//   * only the exact TomTom endpoints the map uses are forwarded (ALLOWED)
//   * only the query parameters the map sends are passed on (PARAMS)
//   * requests that come from another website (Referer/Origin) are refused
//   * responses are cached at Cloudflare's edge and in the browser, so many
//     visitors looking at the same area share one TomTom request

const ALLOWED = [
  // [pattern, seconds to cache]
  [/^traffic\/map\/4\/tile\/flow\/relative0?\/\d{1,2}\/\d{1,7}\/\d{1,7}\.(pbf|png)$/, 120], // live traffic tiles
  [/^traffic\/map\/4\/tile\/incidents\/(s3\/)?\d{1,2}\/\d{1,7}\/\d{1,7}\.(pbf|png)$/, 120], // incidents
  [/^map\/1\/tile\/basic\/main\/\d{1,2}\/\d{1,7}\/\d{1,7}\.pbf$/, 86400], // road names (rarely change)
  [/^traffic\/services\/4\/flowSegmentData\/absolute\/\d{1,2}\/json$/, 120], // named roads' speeds
  [/^search\/2\/reverseGeocode\/-?\d{1,3}\.\d{1,8},-?\d{1,3}\.\d{1,8}\.json$/, 86400], // hover names
];
const PARAMS = new Set(["tags", "point", "unit", "radius", "returnRoadUse"]);

const deny = (status, msg) => new Response(msg, { status, headers: { "Content-Type": "text/plain" } });

export async function onRequestGet(context) {
  const { request, env, params } = context;
  const key = (env.TOMTOM_API_KEY || "").trim();
  if (!key) return deny(500, "TOMTOM_API_KEY is not set for this Pages project");

  const url = new URL(request.url);

  // Same-site only. Browsers attach Referer to the map's tile images and
  // fetches; a request with no Referer at all (privacy settings) is allowed.
  const from = request.headers.get("Origin") || request.headers.get("Referer");
  if (from) {
    let host = "";
    try { host = new URL(from).host; } catch { /* unparsable: treated as foreign */ }
    if (host !== url.host) return deny(403, "Requests from other sites are not allowed");
  }

  const path = [].concat(params.path || []).join("/");
  const rule = ALLOWED.find(([re]) => re.test(path));
  if (!rule) return deny(403, "Endpoint not allowed");
  const ttl = rule[1];

  // Cache key = the request without anything unexpected in the query.
  const clean = new URL(url.origin + url.pathname);
  url.searchParams.forEach((v, k) => { if (PARAMS.has(k)) clean.searchParams.set(k, v); });
  const cacheKey = new Request(clean.toString(), { method: "GET" });
  const cache = caches.default;
  const hit = await cache.match(cacheKey);
  if (hit) return hit;

  const upstream = new URL(`https://api.tomtom.com/${path}`);
  clean.searchParams.forEach((v, k) => upstream.searchParams.set(k, v));
  upstream.searchParams.set("key", key);

  let res;
  try {
    res = await fetch(upstream.toString(), { headers: { Accept: request.headers.get("Accept") || "*/*" } });
  } catch {
    return deny(502, "TomTom could not be reached");
  }
  // Pass the status on but never TomTom's error body (it is not needed, and
  // keeps anything about the key out of the browser).
  if (!res.ok) return deny(res.status, `TomTom HTTP ${res.status}`);

  const out = new Response(res.body, {
    status: res.status,
    headers: {
      "Content-Type": res.headers.get("Content-Type") || "application/octet-stream",
      "Cache-Control": `public, max-age=${ttl}`,
    },
  });
  context.waitUntil(cache.put(cacheKey, out.clone()));
  return out;
}

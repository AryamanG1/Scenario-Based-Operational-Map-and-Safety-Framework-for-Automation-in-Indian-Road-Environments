// Copy this file to config.js (same folder) and fill in your key.
// config.js is gitignored so the key is never committed.
//
// TomTom key: free at https://developer.tomtom.com (sign up -> Dashboard ->
// Keys). Free allowances are MONTHLY (Dashboard -> API usage):
//   Traffic Flow Segment Data   20,000/month: the named roads, 1 request
//                               per road per refresh (16 roads x 24/day at
//                               60 min = ~11,500/month if left open 24h)
//   Traffic Flow Vector Tiles  200,000/month: "ODD mode, every road" layer,
//                               ~12 tiles per screen per refresh/pan/zoom
//   Traffic Raster Tiles       200,000/month: flow/incident overlays
// Raise REFRESH_MINUTES if you get close to a limit.
//
// Leave TOMTOM_API_KEY empty to run with live weather only.
const LIVE_CONFIG = {
  TOMTOM_API_KEY: "",
  REFRESH_MINUTES: 10,
};

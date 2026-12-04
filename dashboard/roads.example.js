// Your own road network for the dashboard.
//
// Copy this file to roads.js (same folder). When roads.js defines
// CUSTOM_ROADS, it replaces the built-in Chandigarh demo roads, and every
// road below is classified Normal / Degraded / Takeover by the pipeline's
// ODD rule on its current conditions.
//
// Contract, one object per road:
//   road_name   (required) string shown in the hover card
//   coords      (required) [[lat, lng], ...] polyline, at least 2 points
//   road_type   (optional) string, display only
//   conditions  (optional) values YOU supply; each one given here overrides
//               the live API value for that road. Omit any field to use live data.
//     visibility_m      metres of visibility (10000+ = fully clear)
//     precipitation_mm  rain in the last 15 minutes, mm (2+ = heavy)
//     is_day            true / false
//     weather           text label, e.g. "Heavy rain"
//     temperature       °C
//     congestion        0..1  (0 = free flow, 1 = standstill/closed), or give
//     current_speed + free_flow_speed (km/h) and it is computed for you
//     road_closure      true / false
//
// Without `conditions`, weather comes live from Open-Meteo and traffic from
// TomTom (if a key is set in config.js).
const CUSTOM_ROADS = [
  {
    road_name: "Example: Madhya Marg (live data)",
    road_type: "arterial",
    coords: [[30.7465, 76.7862], [30.7440, 76.7880], [30.7412, 76.7905], [30.7373, 76.7939], [30.7351, 76.7958]],
  },
  {
    road_name: "Example: foggy stretch (provided data)",
    road_type: "highway",
    coords: [[30.7200, 76.7700], [30.7150, 76.7800], [30.7100, 76.7900]],
    conditions: { visibility_m: 300, precipitation_mm: 0, is_day: false, weather: "Fog", congestion: 0.3 },
  },
];

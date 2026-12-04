// UI layer: side panel, springs, gestures, and text formatting.
//
// Motion rules
//   * Everything that moves is driven by a spring, so any animation can be
//     interrupted mid flight and retargeted without a jump (the spring keeps
//     its current position and velocity).
//   * JS springs drive the draggable panel and the animated numbers. CSS
//     transitions use a spring curve generated below as a linear() easing.
//   * Dragging past the open/closed limits meets rubber band resistance.
//   * prefers-reduced-motion: springs jump straight to their target and CSS
//     transitions are switched off (styles.css).
//
// Text rules: the UI shows no hyphens or dashes of any kind. clean() turns
// them into spaces in any text that comes from data (road names, labels).
// Loaded before app.js.

const UI = (() => {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // ---------- text ----------
  const DASHES = /[-‐-―−﹘﹣－]+/g;
  const clean = (s) => String(s == null ? "" : s).replace(DASHES, " ").replace(/\s{2,}/g, " ").trim();
  const esc = (s) => String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const text = (s) => esc(clean(s));
  // Intl formatters follow the reader's locale (navigator.languages), not a hardcoded one.
  const fmtCache = {};
  const fmt = (d) => fmtCache[d] || (fmtCache[d] = new Intl.NumberFormat(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }));
  const num = (v, d = 0) => (v == null || Number.isNaN(Number(v)) ? "n/a" : fmt(d).format(Number(v)));
  const int = (v) => fmt(0).format(Math.max(0, Math.round(v)));
  const NBSP = "\u00a0";
  const temp = (t) => {
    if (t == null) return "";
    const r = Math.round(t);
    return r < 0 ? `${Math.abs(r)}° below zero` : `${r}°`;
  };
  const km = (m) => {
    if (m == null || Number.isNaN(m)) return "n/a";
    const k = m / 1000;
    return k >= 20 ? `20+${NBSP}km` : `${fmt(1).format(k)}${NBSP}km`;
  };

  // ---------- springs ----------
  // Semi implicit Euler integration; dt is capped so a background tab can't
  // make it explode. set() retargets a running spring (interruptible).
  function createSpring({ value = 0, stiffness = 380, damping = 34, mass = 1, precision = 0.05, onUpdate }) {
    let x = value;
    let v = 0;
    let target = value;
    let raf = null;
    let last = 0;
    const step = (now) => {
      const dt = Math.min(0.032, Math.max(0.001, (now - last) / 1000));
      last = now;
      const force = -stiffness * (x - target) - damping * v;
      v += (force / mass) * dt;
      x += v * dt;
      if (Math.abs(v) < precision && Math.abs(x - target) < precision) {
        x = target;
        v = 0;
        raf = null;
        onUpdate(x);
        return;
      }
      onUpdate(x);
      raf = requestAnimationFrame(step);
    };
    return {
      set(to, velocity) {
        target = to;
        if (velocity != null) v = velocity;
        if (reduceMotion.matches) { this.jump(to); return; }
        if (!raf) { last = performance.now(); raf = requestAnimationFrame(step); }
      },
      jump(to) {
        if (raf) cancelAnimationFrame(raf);
        raf = null;
        x = target = to;
        v = 0;
        onUpdate(x);
      },
      get value() { return x; },
      get target() { return target; },
    };
  }

  // Sample a spring from 0 to 1 into a CSS linear() easing, so CSS
  // transitions (hover, press, bars) share the same spring feel.
  (function installCssSpring() {
    if (!window.CSS || !CSS.supports("transition-timing-function", "linear(0, 1)")) return;
    const k = 300;
    const c = 24;
    const dt = 1 / 240;
    let x = 0;
    let v = 0;
    const samples = [];
    for (let t = 0; t < 2; t += dt) {
      const f = -k * (x - 1) - c * v;
      v += f * dt;
      x += v * dt;
      samples.push(x);
      if (t > 0.1 && Math.abs(v) < 0.002 && Math.abs(x - 1) < 0.002) break;
    }
    const n = 40;
    const pts = [];
    for (let i = 0; i <= n; i++) pts.push(samples[Math.round((i / n) * (samples.length - 1))].toFixed(4));
    pts[n] = "1";
    const root = document.documentElement.style;
    root.setProperty("--spring", `linear(${pts.join(", ")})`);
    root.setProperty("--spring-dur", `${Math.round(samples.length * dt * 1000)}ms`);
  })();

  // ---------- animated numbers ----------
  function animateNumber(el, to) {
    if (!el) return;
    if (!el._spring) {
      el._spring = createSpring({
        value: 0,
        stiffness: 170,
        damping: 26,
        precision: 0.4,
        onUpdate: (val) => { el.textContent = int(val); },
      });
    }
    el._spring.set(to);
  }

  // ---------- panel: drag, swipe, rubber band ----------
  // Desktop: a floating card on the left that slides out sideways; a round
  // button brings it back. Narrow screens: a bottom sheet that drags down to
  // a peek showing only its header.
  const PEEK = 64;
  const RUBBER = 90; // px: how far the panel can be pulled past a limit, asymptotically
  const rubber = (d) => (1 - 1 / ((d * 0.55) / RUBBER + 1)) * RUBBER;

  function initPanel() {
    const panel = document.getElementById("panel");
    const head = panel.querySelector(".panel-head");
    const grip = panel.querySelector(".panel-grip");
    const toggle = document.getElementById("panel-toggle");
    const reopen = document.getElementById("panel-reopen");
    const narrow = window.matchMedia("(max-width: 720px)");
    let axis = "x";
    let closed = 0; // offset (px) of the closed position
    let isOpen = true;

    const spring = createSpring({ value: 0, stiffness: 420, damping: 38, precision: 0.2, onUpdate: apply });

    function apply(off) {
      panel.style.transform = axis === "x" ? `translate3d(${off}px,0,0)` : `translate3d(0,${off}px,0)`;
      const p = closed ? Math.max(0, Math.min(1, off / closed)) : 0; // 0 open, 1 closed
      if (axis === "x") {
        reopen.style.opacity = String(p);
        reopen.style.transform = `scale(${0.7 + 0.3 * p})`;
        reopen.style.pointerEvents = p > 0.6 ? "auto" : "none";
      }
    }

    function measure() {
      axis = narrow.matches ? "y" : "x";
      panel.classList.toggle("is-sheet", axis === "y");
      closed = axis === "x" ? -(panel.offsetWidth + 32) : Math.max(0, panel.offsetHeight - PEEK);
      if (axis === "y") { reopen.style.opacity = "0"; reopen.style.pointerEvents = "none"; }
      syncInert();
      spring.jump(isOpen ? 0 : closed);
    }

    const body = panel.querySelector(".panel-body");
    // Off screen controls must leave the tab order. On the desktop card the
    // whole panel goes (the round button takes over); on the bottom sheet the
    // header stays reachable and only the body is hidden.
    function syncInert() {
      body.inert = !isOpen;
      head.inert = !isOpen && axis === "x";
      reopen.inert = isOpen || axis === "y";
    }

    function setOpen(open, velocity) {
      const hadFocus = panel.contains(document.activeElement) || document.activeElement === reopen;
      isOpen = open;
      syncInert();
      if (hadFocus) (open ? toggle : axis === "x" ? reopen : toggle).focus({ preventScroll: true });
      panel.classList.toggle("is-closed", !open);
      toggle.setAttribute("aria-expanded", String(open));
      toggle.setAttribute("aria-label", open ? "Hide panel" : "Show panel");
      spring.set(open ? 0 : closed, velocity);
    }

    toggle.addEventListener("click", () => setOpen(!isOpen));
    panel.addEventListener("keydown", (e) => { if (e.key === "Escape" && isOpen) setOpen(false); });
    reopen.addEventListener("click", () => setOpen(true));

    // Pointer drag on the header / grip. Movement under 5 px counts as a tap.
    let drag = null;
    function onDown(e) {
      if (e.button !== 0 || e.target.closest("button")) return;
      drag = { id: e.pointerId, start: axis === "x" ? e.clientX : e.clientY, from: spring.value, moved: false, samples: [] };
      try { e.currentTarget.setPointerCapture(e.pointerId); } catch (_) { /* pen/touch edge cases: drag still works */ }
      panel.classList.add("is-dragging");
    }
    function onMove(e) {
      if (!drag || e.pointerId !== drag.id) return;
      const pos = axis === "x" ? e.clientX : e.clientY;
      const delta = pos - drag.start;
      if (Math.abs(delta) > 5) drag.moved = true;
      const lo = Math.min(0, closed);
      const hi = Math.max(0, closed);
      let off = drag.from + delta;
      if (off > hi) off = hi + rubber(off - hi);
      if (off < lo) off = lo - rubber(lo - off);
      spring.jump(off);
      drag.samples.push({ t: performance.now(), off });
      if (drag.samples.length > 6) drag.samples.shift();
    }
    function onUp(e) {
      if (!drag || e.pointerId !== drag.id) return;
      panel.classList.remove("is-dragging");
      const d = drag;
      drag = null;
      if (!d.moved) { if (axis === "y") setOpen(!isOpen); else spring.set(isOpen ? 0 : closed); return; }
      const s = d.samples;
      let velocity = 0;
      if (s.length > 1) {
        const a = s[0];
        const b = s[s.length - 1];
        velocity = (b.off - a.off) / Math.max(0.001, (b.t - a.t) / 1000);
      }
      // Decide by where a flick would carry the panel, not just where it is.
      const projected = spring.value + velocity * 0.18;
      setOpen(Math.abs(projected) < Math.abs(projected - closed), velocity);
    }
    [head, grip].forEach((el) => el && el.addEventListener("pointerdown", onDown));
    [head, grip].forEach((el) => {
      if (!el) return;
      el.addEventListener("pointermove", onMove);
      el.addEventListener("pointerup", onUp);
      el.addEventListener("pointercancel", onUp);
    });

    narrow.addEventListener("change", measure);
    window.addEventListener("resize", measure);
    measure();
  }

  // ---------- panel content ----------
  const $ = (id) => document.getElementById(id);
  let conditionsPriority = 0;

  // sig: { weather, temperature, visibility_m, haze_limited, pm2_5, is_day }
  // priority: 1 = named roads (startup), 2 = tile at the map centre (wins).
  function setConditions(sig, priority = 1) {
    if (!sig || priority < conditionsPriority) return;
    conditionsPriority = priority;
    $("cond-sky").textContent = clean(sig.weather || "Unknown");
    $("cond-temp").textContent = temp(sig.temperature);
    $("cond-vis").textContent = km(sig.visibility_m);
    $("cond-vis-note").textContent = sig.haze_limited ? "haze" : "";
    $("cond-pm").textContent = sig.pm2_5 == null ? "n/a" : num(sig.pm2_5);
    $("cond-light").textContent = sig.is_day == null ? "n/a" : sig.is_day ? "Day" : "Night";
  }

  // status: "ok" | "warn" | "off"
  function setSource(key, value, status) {
    const row = document.querySelector(`.sources [data-src="${key}"]`);
    if (!row) return;
    row.querySelector(".src-v").textContent = clean(value);
    row.dataset.status = status;
  }

  function setLive(label, status) {
    $("live-pill-text").textContent = clean(label);
    $("live-pill").dataset.status = status;
  }

  // counts: { Normal, Degraded, Takeover }; meta: short text under the bar.
  function setRoads(counts, meta) {
    const total = counts.Normal + counts.Degraded + counts.Takeover;
    animateNumber($("n-normal"), counts.Normal);
    animateNumber($("n-degraded"), counts.Degraded);
    animateNumber($("n-takeover"), counts.Takeover);
    const pct = (n) => (total ? (100 * n) / total : 0);
    $("bar-normal").style.flexBasis = `${pct(counts.Normal)}%`;
    $("bar-degraded").style.flexBasis = `${pct(counts.Degraded)}%`;
    $("bar-takeover").style.flexBasis = `${pct(counts.Takeover)}%`;
    $("modebar").classList.toggle("is-empty", total === 0);
    $("modebar").setAttribute("aria-label", `${counts.Normal} Normal, ${counts.Degraded} Degraded, ${counts.Takeover} Takeover`);
    $("roads-meta").textContent = clean(meta || "");
  }

  return { clean, esc, text, num, int, temp, km, createSpring, initPanel, setConditions, setSource, setLive, setRoads };
})();

document.addEventListener("DOMContentLoaded", () => UI.initPanel());

"""
NE111 Term Project - Plot Digitizer (Streamlit, single file)

Flow:  1 Upload  ->  2 Calibrate (P1, P2, P3)  ->  3 Add points  ->  4 Download

Highlights
* Sidebar is tiered: one tier for the calibration points, one tier per dataset.
* Calibration points are labelled P1 / P2 / P3 on the image (with their typed values)
  and use the same names as the sidebar inputs.
* Data points are numbered on the image; the numbers match the rows of the data table.
* Magnifier: a round lens with a crosshair follows the pointer (turn it on with a button).
  Works with mouse, touch and keyboard (Tab to the image, arrow keys, Enter).
* Linear / log axes, rotated scans (3-point affine calibration), multiple datasets,
  live editable table, CSV download.
* Accessibility (WCAG 2.2 AA where within the app's control): colour is never the only
  cue (marker shapes + legend), high-contrast markers, visible labels, keyboard operation.

The image area is a tiny custom Streamlit component whose HTML/JS is embedded below
(LENS_HTML) and written to a temp folder at start-up, so no extra files are needed.
"""

import base64
import csv
import html
import io
import pathlib
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

st.set_page_config(page_title="Plot Digitizer", layout="wide")

# Colour-blind-friendly palette, each >= 3:1 contrast on white.
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # pink
    "#9A6700",  # dark orange
    "#6A3D9A",  # purple
    "#A50026",  # dark red
    "#006D77",  # teal
]
SHAPES = ["circle", "square", "triangle", "diamond", "inverted triangle", "hexagon"]
SYMBOLS = ["●", "■", "▲", "◆", "▼", "⬢"]

DISPLAY_W = 900       # on-screen width of the image area (CSS px, shrinks on small screens)
MAX_NATIVE_W = 1800   # largest width of the image crop sent to the browser
LENS_SIZE = 170       # magnifier diameter (CSS px)

CAL_ROLE = ["Origin", "X-axis point", "Y-axis point"]
CAL_NAME = ["P1", "P2", "P3"]

ss = st.session_state


# ----------------------------------------------------------------------------
# Custom component: image canvas + magnifier lens (HTML/JS embedded)
# ----------------------------------------------------------------------------
LENS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Graph image</title>
<style>
  html, body { margin: 0; padding: 0; background: transparent;
               font-family: "Source Sans Pro", Arial, sans-serif; color: #31333F; }
  body { padding: 6px; }
  #wrap { position: relative; width: max-content; line-height: 0; outline: 1px solid #767676; }
  canvas { display: block; }
  #main { cursor: crosshair; }
  #main:focus-visible { outline: 3px solid #005fcc; outline-offset: 3px; }
  #ov, #lens { position: absolute; left: 0; top: 0; pointer-events: none; }
  #lens { display: none; border-radius: 50%; box-shadow: 0 2px 10px rgba(0,0,0,.55); }
  #info { margin-top: 10px; font-size: 14px; line-height: 1.4; }
  #readout { min-height: 2.8em; font-weight: 600; }
  #help { font-size: 13px; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden;
        clip: rect(0 0 0 0); white-space: nowrap; }
</style>
</head>
<body>
<div id="wrap">
  <canvas id="main" tabindex="0" role="application" aria-describedby="help"></canvas>
  <canvas id="ov" aria-hidden="true"></canvas>
  <canvas id="lens" aria-hidden="true"></canvas>
</div>
<div id="info">
  <div id="readout"></div>
  <div id="help">Keyboard: press Tab to focus the image, move the crosshair with the arrow keys
  (hold Shift for bigger steps) and press Enter to select a point.</div>
</div>
<div id="live" class="sr" role="status" aria-live="polite"></div>
<script>
(function () {
  "use strict";
  const main = document.getElementById("main"), ov = document.getElementById("ov"),
        lens = document.getElementById("lens"), wrap = document.getElementById("wrap"),
        info = document.getElementById("info"), readout = document.getElementById("readout"),
        live = document.getElementById("live");
  const mctx = main.getContext("2d"), octx = ov.getContext("2d"), lctx = lens.getContext("2d");

  let A = null, img = null, imgSrc = "", cssW = 0, cssH = 0, dpr = 1, k = 1;
  let cur = null, mode = "mouse", inside = false, counter = 0, lastH = 0, lastKey = "";

  /* ---------- Streamlit component protocol ---------- */
  function post(type, data) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, data || {}), "*");
  }
  function setHeight(h) { post("streamlit:setFrameHeight", { height: Math.ceil(h) }); }
  function setValue(v) { post("streamlit:setComponentValue", { value: v, dataType: "json" }); }

  /* ---------- helpers ---------- */
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function fmt(v) {
    if (!isFinite(v)) return "n/a";
    const a = Math.abs(v);
    if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(4);
    return String(Number(v.toPrecision(6)));
  }
  function toData(ox, oy) {
    const c = A.calib, dx = ox - c.P0[0], dy = oy - c.P0[1];
    const a = c.Ainv[0][0] * dx + c.Ainv[0][1] * dy;
    const b = c.Ainv[1][0] * dx + c.Ainv[1][1] * dy;
    let u = c.u0 + a * (c.u1 - c.u0), v = c.v0 + b * (c.v2 - c.v0);
    if (c.xlog) u = Math.pow(10, u);
    if (c.ylog) v = Math.pow(10, v);
    return [u, v];
  }
  function fitHeight() {
    const h = wrap.offsetHeight + info.offsetHeight + 26;
    if (h !== lastH) { lastH = h; setHeight(h); }
  }

  /* ---------- drawing primitives ---------- */
  function shapePath(ctx, kind, x, y, r) {
    ctx.beginPath();
    if (kind === "square") { ctx.rect(x - r, y - r, 2 * r, 2 * r); }
    else if (kind === "triangle") {
      ctx.moveTo(x, y - 1.2 * r); ctx.lineTo(x + 1.1 * r, y + 0.9 * r); ctx.lineTo(x - 1.1 * r, y + 0.9 * r); ctx.closePath();
    } else if (kind === "inverted triangle") {
      ctx.moveTo(x, y + 1.2 * r); ctx.lineTo(x + 1.1 * r, y - 0.9 * r); ctx.lineTo(x - 1.1 * r, y - 0.9 * r); ctx.closePath();
    } else if (kind === "diamond") {
      ctx.moveTo(x, y - 1.3 * r); ctx.lineTo(x + 1.3 * r, y); ctx.lineTo(x, y + 1.3 * r); ctx.lineTo(x - 1.3 * r, y); ctx.closePath();
    } else if (kind === "hexagon") {
      for (let i = 0; i < 6; i++) {
        const ang = Math.PI / 3 * i;
        const px = x + r * Math.cos(ang), py = y + r * Math.sin(ang);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.closePath();
    } else { ctx.arc(x, y, r, 0, 2 * Math.PI); }
  }
  function drawMarker(ctx, kind, x, y, r, color) {
    [[r + 3, "#ffffff"], [r + 1.5, "#000000"], [r, color]].forEach(function (s) {
      shapePath(ctx, kind, x, y, s[0]); ctx.fillStyle = s[1]; ctx.fill();
    });
  }
  function drawLabel(ctx, text, x, y, maxW, maxH, border, up) {
    ctx.font = "bold 12px Arial, sans-serif";
    const w = Math.ceil(ctx.measureText(text).width) + 8, h = 17;
    let bx = x + 9, by = up ? y - 9 - h : y + 9;
    if (bx + w > maxW) bx = x - 9 - w;
    if (by + h > maxH) by = y - 9 - h;
    if (by < 0) by = y + 9;
    if (bx < 0) bx = 0;
    ctx.fillStyle = "#ffffff"; ctx.fillRect(bx, by, w, h);
    ctx.lineWidth = 2; ctx.strokeStyle = border || "#000000"; ctx.strokeRect(bx, by, w, h);
    ctx.fillStyle = "#000000"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    ctx.fillText(text, bx + 4, by + h / 2 + 0.5);
  }
  function drawCal(ctx, x, y, label, maxW, maxH) {
    [[5, "#ffffff"], [2, "#000000"]].forEach(function (s) {
      ctx.lineWidth = s[0]; ctx.strokeStyle = s[1]; ctx.beginPath();
      ctx.moveTo(x - 12, y); ctx.lineTo(x + 12, y); ctx.moveTo(x, y - 12); ctx.lineTo(x, y + 12); ctx.stroke();
    });
    drawLabel(ctx, label, x, y, maxW, maxH, "#000000", false);
  }
  function drawMarkers(ctx, tf, maxW, maxH) {
    (A.markers || []).forEach(function (m) {
      const p = tf(m.x, m.y);
      if (p[0] < -30 || p[1] < -30 || p[0] > maxW + 30 || p[1] > maxH + 30) return;
      drawMarker(ctx, m.shape, p[0], p[1], 6, m.color);
      if (A.show_numbers) drawLabel(ctx, String(m.n), p[0], p[1], maxW, maxH, m.color, true);
    });
    (A.cal || []).forEach(function (c) {
      const p = tf(c.x, c.y);
      if (p[0] < -30 || p[1] < -30 || p[0] > maxW + 30 || p[1] > maxH + 30) return;
      drawCal(ctx, p[0], p[1], c.label, maxW, maxH);
    });
  }

  /* ---------- layers ---------- */
  function layout() {
    if (!img || !A || !img.naturalWidth) return false;
    const avail = Math.max(160, document.documentElement.clientWidth - 14);
    let w = Math.min(avail, A.display_w || img.naturalWidth);
    let h = w * img.naturalHeight / img.naturalWidth;
    if (h > 1100) { w = w * 1100 / h; h = 1100; }
    w = Math.round(w); h = Math.round(h);
    dpr = window.devicePixelRatio || 1;
    const key = [w, h, dpr, A.lens_size].join("/");
    if (key !== lastKey) {
      lastKey = key; cssW = w; cssH = h; cur = null;
      [main, ov].forEach(function (c) {
        c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
        c.style.width = w + "px"; c.style.height = h + "px";
      });
      lens.width = Math.round(A.lens_size * dpr); lens.height = Math.round(A.lens_size * dpr);
      lens.style.width = A.lens_size + "px"; lens.style.height = A.lens_size + "px";
    }
    k = cssW / img.naturalWidth;
    return true;
  }
  function drawMain() {
    if (!img || !A) return;
    mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    mctx.clearRect(0, 0, cssW, cssH);
    mctx.imageSmoothingEnabled = true; mctx.imageSmoothingQuality = "high";
    mctx.drawImage(img, 0, 0, cssW, cssH);
    drawMarkers(mctx, function (x, y) { return [x * k, y * k]; }, cssW, cssH);
    main.setAttribute("aria-label", A.aria || "Graph image");
    main.style.cursor = A.lens_on ? "none" : "crosshair";
    main.style.touchAction = A.lens_on ? "none" : "auto";
  }
  function isVisible() { return cur && (mode !== "mouse" || inside); }
  function drawOverlay() {
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    octx.clearRect(0, 0, cssW, cssH);
    if (!isVisible() || !(A.lens_on || mode === "key")) return;
    const g = 5, len = 14;
    [[5, "#ffffff"], [2, "#000000"]].forEach(function (s) {
      octx.lineWidth = s[0]; octx.strokeStyle = s[1]; octx.beginPath();
      octx.moveTo(cur.x - g - len, cur.y); octx.lineTo(cur.x - g, cur.y);
      octx.moveTo(cur.x + g, cur.y); octx.lineTo(cur.x + g + len, cur.y);
      octx.moveTo(cur.x, cur.y - g - len); octx.lineTo(cur.x, cur.y - g);
      octx.moveTo(cur.x, cur.y + g); octx.lineTo(cur.x, cur.y + g + len);
      octx.stroke();
    });
  }
  function drawLens() {
    if (!A.lens_on || !isVisible()) { lens.style.display = "none"; return; }
    const L = A.lens_size, M = A.mag, c = L / 2;
    lens.style.display = "block";
    lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    lctx.clearRect(0, 0, L, L);
    lctx.save();
    lctx.beginPath(); lctx.arc(c, c, c, 0, 2 * Math.PI); lctx.clip();
    lctx.fillStyle = "#ffffff"; lctx.fillRect(0, 0, L, L);
    const ox = cur.x - L / (2 * M), oy = cur.y - L / (2 * M);
    lctx.imageSmoothingEnabled = (M * k) < 3;   /* crisp pixels when strongly magnified */
    lctx.drawImage(img, ox / k, oy / k, L / (M * k), L / (M * k), 0, 0, L, L);
    drawMarkers(lctx, function (x, y) { return [(x * k - ox) * M, (y * k - oy) * M]; }, L, L);
    const gap = 6;
    [[5, "#ffffff"], [2, "#000000"]].forEach(function (s) {
      lctx.lineWidth = s[0]; lctx.strokeStyle = s[1]; lctx.beginPath();
      lctx.moveTo(0, c); lctx.lineTo(c - gap, c); lctx.moveTo(c + gap, c); lctx.lineTo(L, c);
      lctx.moveTo(c, 0); lctx.lineTo(c, c - gap); lctx.moveTo(c, c + gap); lctx.lineTo(c, L);
      lctx.stroke();
    });
    lctx.restore();
    lctx.beginPath(); lctx.arc(c, c, c - 1.5, 0, 2 * Math.PI);
    lctx.lineWidth = 3; lctx.strokeStyle = "#ffffff"; lctx.stroke();
    lctx.beginPath(); lctx.arc(c, c, c - 3, 0, 2 * Math.PI);
    lctx.lineWidth = 1.5; lctx.strokeStyle = "#000000"; lctx.stroke();
    let lx = cur.x - c, ly = cur.y - c;
    if (mode === "touch") ly -= L * 0.85;          /* keep the finger from covering the lens */
    lx = Math.max(0, Math.min(cssW - L, lx)); ly = Math.max(0, Math.min(cssH - L, ly));
    lens.style.left = lx + "px"; lens.style.top = ly + "px";
  }
  function updateReadout() {
    if (!cur) {
      readout.textContent = "Move the pointer over the image to see its position" +
        (A && A.calib ? " and values." : ".");
      return;
    }
    const col = A.left + (cur.x / k) / A.scale, row = A.top + (cur.y / k) / A.scale;
    let t = "Pointer: column " + Math.round(col) + ", row " + Math.round(row) + " (image pixels)";
    if (A.calib) { const d = toData(col, row); t += "  |  " + A.xlabel + " = " + fmt(d[0]) + ",  " + A.ylabel + " = " + fmt(d[1]); }
    readout.textContent = t;
  }
  function refresh() { updateReadout(); drawOverlay(); drawLens(); fitHeight(); }

  /* ---------- selecting a point ---------- */
  function select(c) {
    counter += 1;
    setValue({ fx: c.x / cssW, fy: c.y / cssH, t: Date.now() + "-" + counter });
  }
  function posFrom(e) {
    const r = main.getBoundingClientRect();
    return { x: clamp(e.clientX - r.left, 0, cssW), y: clamp(e.clientY - r.top, 0, cssH) };
  }

  main.addEventListener("pointermove", function (e) {
    if (!A) return;
    if (e.pointerType === "touch") { if (!A.lens_on) return; mode = "touch"; } else { mode = "mouse"; }
    cur = posFrom(e); inside = true; refresh();
  });
  main.addEventListener("pointerenter", function (e) { if (e.pointerType !== "touch") { mode = "mouse"; inside = true; } });
  main.addEventListener("pointerleave", function (e) {
    if (e.pointerType === "touch") return;
    inside = false; refresh();
  });
  main.addEventListener("pointerdown", function (e) {
    if (!A || !A.lens_on) return;
    mode = e.pointerType === "touch" ? "touch" : "mouse";
    cur = posFrom(e); inside = true;
    try { main.setPointerCapture(e.pointerId); } catch (err) {}
    refresh();
  });
  main.addEventListener("pointerup", function (e) {
    if (!A || !A.lens_on) return;
    if (e.pointerType !== "touch" && e.button !== 0) return;
    cur = posFrom(e);
    select(cur);
    if (e.pointerType === "touch") { cur = null; inside = false; }
    refresh();
  });
  main.addEventListener("click", function (e) {
    if (!A || A.lens_on) return;
    select(posFrom(e));
  });
  main.addEventListener("keydown", function (e) {
    if (!A) return;
    const step = e.shiftKey ? 10 : 1;
    let dx = 0, dy = 0;
    if (e.key === "ArrowLeft") dx = -step;
    else if (e.key === "ArrowRight") dx = step;
    else if (e.key === "ArrowUp") dy = -step;
    else if (e.key === "ArrowDown") dy = step;
    else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (!cur) cur = { x: cssW / 2, y: cssH / 2 };
      mode = "key"; select(cur); refresh();
      live.textContent = "Point selected. " + readout.textContent;
      return;
    } else { return; }
    e.preventDefault();
    mode = "key";
    if (!cur) cur = { x: cssW / 2, y: cssH / 2 };
    cur = { x: clamp(cur.x + dx, 0, cssW), y: clamp(cur.y + dy, 0, cssH) };
    refresh();
    live.textContent = readout.textContent;
  });
  main.addEventListener("focus", function () {
    if (!A || !main.matches(":focus-visible")) return;
    if (!cur) cur = { x: cssW / 2, y: cssH / 2 };
    mode = "key"; refresh();
  });
  main.addEventListener("blur", function () {
    if (mode === "key") { mode = "mouse"; inside = false; refresh(); }
  });

  /* ---------- render from Streamlit ---------- */
  function redrawAll() { if (layout()) { drawMain(); refresh(); } }
  function render(args) {
    A = args;
    if (A.image !== imgSrc) {
      imgSrc = A.image; img = new Image();
      img.onload = redrawAll; img.src = imgSrc;
    } else if (img && img.complete) { redrawAll(); }
  }
  window.addEventListener("message", function (ev) {
    const d = ev.data;
    if (!d || d.type !== "streamlit:render") return;
    if (d.theme && d.theme.textColor) document.body.style.color = d.theme.textColor;
    render(d.args || {});
  });
  let lastW = 0;
  new ResizeObserver(function () {
    const w = document.documentElement.clientWidth;
    if (w !== lastW) { lastW = w; if (img && A && img.complete) redrawAll(); }
  }).observe(document.documentElement);

  post("streamlit:componentReady", { apiVersion: 1 });
  setHeight(60);
})();
</script>
</body>
</html>
"""


@st.cache_resource
def get_lens_component():
    """Write the embedded component to a folder and declare it."""
    folders = [
        pathlib.Path(tempfile.gettempdir()) / "plot_digitizer_lens_v3",
        pathlib.Path(__file__).resolve().parent / "_lens_component",
    ]
    for folder in folders:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / "index.html"
            if not target.exists() or target.read_text(encoding="utf-8") != LENS_HTML:
                target.write_text(LENS_HTML, encoding="utf-8")
            return components.declare_component("plot_digitizer_lens", path=str(folder))
        except Exception:
            continue
    raise RuntimeError("Could not create the image component folder.")


# ----------------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------------
def bump():
    """Changing this counter re-creates the data table widget (clears stale edits)."""
    ss.nclicks += 1


def new_dataset(name=None):
    i = ss.ds_counter
    ss.ds_counter += 1
    ss.datasets.append(
        {
            "id": i,
            "name": name or f"Dataset {i + 1}",
            "color": PALETTE[i % len(PALETTE)],
            "shape": i % len(SHAPES),
            "points": [],  # stored in ORIGINAL image pixel coordinates
        }
    )


def init_state():
    ss.setdefault("datasets", [])
    ss.setdefault("ds_counter", 0)
    ss.setdefault("cal", [])
    ss.setdefault("nclicks", 0)
    ss.setdefault("file_id", None)
    ss.setdefault("file_name", "")
    ss.setdefault("image", None)
    ss.setdefault("active_idx", 0)
    ss.setdefault("new_ds_name", "")
    ss.setdefault("lens_on", False)
    ss.setdefault("last_t", None)
    if not ss.datasets:
        new_dataset()


def reset_all():
    ss.datasets = []
    ss.ds_counter = 0
    ss.cal = []
    ss.active_idx = 0
    new_dataset()
    bump()


def cb_add_dataset():
    name = ss.get("new_ds_name", "").strip() or None
    new_dataset(name)
    ss.active_idx = len(ss.datasets) - 1
    ss.new_ds_name = ""
    bump()


def cb_select_dataset(i):
    ss.active_idx = i
    bump()


def cb_delete_dataset(i):
    ss.datasets.pop(i)
    if not ss.datasets:
        new_dataset()
    if i < ss.active_idx:
        ss.active_idx -= 1
    ss.active_idx = max(0, min(ss.active_idx, len(ss.datasets) - 1))
    bump()


def cb_undo(i):
    pts = ss.datasets[i]["points"]
    if pts:
        pts.pop()
    bump()


def cb_clear_points(i):
    ss.datasets[i]["points"] = []
    bump()


def cb_reset_cal():
    ss.cal = []
    bump()


def cb_undo_cal():
    if ss.cal:
        ss.cal.pop()
    bump()


def cb_toggle_lens():
    ss.lens_on = not ss.lens_on


# ----------------------------------------------------------------------------
# Image handling
# ----------------------------------------------------------------------------
def load_image(file) -> Image.Image:
    img = Image.open(file)
    try:
        img.seek(0)  # first frame of GIF / multi-page TIFF
    except Exception:
        pass
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    # 16-bit / float greyscale -> 8-bit
    if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.array(img).astype(float)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8))

    # Flatten transparency onto white
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, "white")
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return img.convert("RGB")  # greyscale and colour both end up as RGB


def view_data_url(img, box):
    """PNG data-URL of the cropped view (cached) and its native-px / original-px ratio."""
    key = (ss.file_id, box)
    if ss.get("view_key") == key:
        return ss.view_url, ss.view_vs
    left, top, right, bottom = box
    crop = img.crop(box)
    cw, ch = right - left, bottom - top
    vs = 1.0
    if cw > MAX_NATIVE_W:
        vs = MAX_NATIVE_W / cw
        crop = crop.resize((MAX_NATIVE_W, max(1, int(round(ch * vs)))), Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    ss.view_key, ss.view_url, ss.view_vs = key, url, vs
    return url, vs


# ----------------------------------------------------------------------------
# Calibration (3-point affine => handles rotation and skew)
# ----------------------------------------------------------------------------
def fwd(v, is_log):
    return np.log10(v) if is_log else v


def inv(u, is_log):
    return 10.0 ** u if is_log else u


def validate_calibration(x0, y0, x1, y2, xlog, ylog):
    if xlog and (x0 <= 0 or x1 <= 0):
        return "Log x-axis: P1 x and P2 x must both be greater than 0 (sidebar, step 3)."
    if ylog and (y0 <= 0 or y2 <= 0):
        return "Log y-axis: P1 y and P3 y must both be greater than 0 (sidebar, step 3)."
    if x1 == x0:
        return "P2 x must be different from P1 x (sidebar, step 3)."
    if y2 == y0:
        return "P3 y must be different from P1 y (sidebar, step 3)."
    return None


class Calibration:
    """
    Pixel p = P0 + a*(P1-P0) + b*(P2-P0), where
      a = (u - u0)/(u1 - u0),  b = (v - v0)/(v2 - v0)
    and u, v are x, y (or log10 of them on log axes).
    P0, P1, P2 are the pixel positions of calibration points P1, P2, P3.
    Because the basis vectors are arbitrary, rotated scans work automatically.
    """

    def __init__(self, cal_px, x0, y0, x1, y2, xlog, ylog):
        self.P0 = np.array(cal_px[0], dtype=float)
        P1 = np.array(cal_px[1], dtype=float)
        P2 = np.array(cal_px[2], dtype=float)
        self.A = np.column_stack([P1 - self.P0, P2 - self.P0])
        self.ok = abs(np.linalg.det(self.A)) > 1e-9
        self.Ainv = np.linalg.inv(self.A) if self.ok else None
        self.xlog, self.ylog = xlog, ylog
        self.u0, self.u1 = fwd(x0, xlog), fwd(x1, xlog)
        self.v0, self.v2 = fwd(y0, ylog), fwd(y2, ylog)

    def to_data(self, px, py):
        a, b = self.Ainv @ (np.array([px, py], dtype=float) - self.P0)
        u = self.u0 + a * (self.u1 - self.u0)
        v = self.v0 + b * (self.v2 - self.v0)
        return float(inv(u, self.xlog)), float(inv(v, self.ylog))

    def to_pixel(self, x, y):
        a = (fwd(x, self.xlog) - self.u0) / (self.u1 - self.u0)
        b = (fwd(y, self.ylog) - self.v0) / (self.v2 - self.v0)
        p = self.P0 + self.A @ np.array([a, b])
        return float(p[0]), float(p[1])

    def to_json(self):
        return {
            "P0": self.P0.tolist(),
            "Ainv": self.Ainv.tolist(),
            "u0": float(self.u0), "u1": float(self.u1),
            "v0": float(self.v0), "v2": float(self.v2),
            "xlog": bool(self.xlog), "ylog": bool(self.ylog),
        }


# ----------------------------------------------------------------------------
# Start-up
# ----------------------------------------------------------------------------
init_state()

st.title("Plot Digitizer")
st.caption("Turn a picture of a graph into x-y data.")

# ----------------------------------------------------------------------------
# Sidebar: one tier for calibration, one tier per dataset
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Image")
    up = st.file_uploader(
        "Upload a graph (PNG, JPG, GIF, TIFF, BMP)",
        type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp"],
    )
    if up is not None:
        fid = f"{up.name}-{up.size}"
        if fid != ss.file_id:
            try:
                ss.image = load_image(up)
                ss.file_id = fid
                ss.file_name = up.name
                reset_all()
            except Exception as e:
                st.error(f"Could not open that image ({e}). Try saving it as PNG or JPG.")
                ss.image = None

    st.header("2. Axes")
    xlabel = st.text_input("X-axis name", value="x")
    ylabel = st.text_input("Y-axis name", value="y")
    xscale = st.radio("X-axis scale", ["Linear", "Log"], horizontal=True)
    yscale = st.radio("Y-axis scale", ["Linear", "Log"], horizontal=True)
    xlog, ylog = xscale == "Log", yscale == "Log"

    st.header("3. Calibration")
    with st.expander(f"Reference points P1, P2, P3 ({len(ss.cal)} of 3 selected)", expanded=True):
        st.caption(
            "Select P1, P2, P3 on the image in order, then type what each point is worth. "
            "Far-apart gridline crossings work best."
        )
        st.markdown("**P1 – Origin**")
        st.caption("Any point with known x and y. It need not be (0, 0).")
        x0 = st.number_input(
            "P1 Origin – x value", value=1.0 if xlog else 0.0, format="%g", key=f"x0_{xlog}"
        )
        y0 = st.number_input(
            "P1 Origin – y value", value=1.0 if ylog else 0.0, format="%g", key=f"y0_{ylog}"
        )
        st.markdown("**P2 – X-axis point**")
        st.caption("On the same horizontal line as P1, so its y value equals P1's.")
        x1 = st.number_input(
            "P2 X-axis point – x value", value=10.0 if xlog else 1.0, format="%g", key=f"x1_{xlog}"
        )
        st.markdown("**P3 – Y-axis point**")
        st.caption("On the same vertical line as P1, so its x value equals P1's.")
        y2 = st.number_input(
            "P3 Y-axis point – y value", value=10.0 if ylog else 1.0, format="%g", key=f"y2_{ylog}"
        )
        st.button("Undo last calibration point", on_click=cb_undo_cal, disabled=not ss.cal)
        st.button("Restart calibration", on_click=cb_reset_cal, disabled=not ss.cal)

    st.header("4. Datasets")
    ss.active_idx = max(0, min(ss.active_idx, len(ss.datasets) - 1))
    for i, d in enumerate(ss.datasets):
        is_active = i == ss.active_idx
        n = len(d["points"])
        title = (
            f"{SYMBOLS[d['shape']]} {d['name']} – {n} point{'s' if n != 1 else ''}"
            + (" (active)" if is_active else "")
        )
        with st.expander(title, expanded=is_active):
            d["name"] = st.text_input("Dataset name", value=d["name"], key=f"name_{d['id']}")
            st.write(f"Marker: {SHAPES[d['shape']]} {SYMBOLS[d['shape']]}")
            if is_active:
                st.write("This dataset receives new points.")
            else:
                st.button(
                    "Add points to this dataset",
                    key=f"sel_{d['id']}",
                    on_click=cb_select_dataset,
                    args=(i,),
                )
            st.button("Undo last point", key=f"undo_{d['id']}", on_click=cb_undo, args=(i,), disabled=not d["points"])
            st.button("Remove all points", key=f"clr_{d['id']}", on_click=cb_clear_points, args=(i,), disabled=not d["points"])
            st.button("Delete dataset", key=f"del_{d['id']}", on_click=cb_delete_dataset, args=(i,))

    ds = ss.datasets[ss.active_idx]
    st.text_input("Name for a new dataset (optional)", key="new_ds_name")
    st.button("Add new dataset", on_click=cb_add_dataset)


# ----------------------------------------------------------------------------
# Digitizer tab
# ----------------------------------------------------------------------------
def step_tracker(cur_step):
    steps = ["Upload", "Calibrate", "Add points", "Download"]
    parts = []
    for i, s in enumerate(steps):
        if i < cur_step:
            parts.append(f"{i + 1}. {s} (done)")
        elif i == cur_step:
            parts.append(f"**{i + 1}. {s} (now)**")
        else:
            parts.append(f"{i + 1}. {s}")
    st.markdown("  →  ".join(parts))


def legend_markdown():
    lines = []
    for i, d in enumerate(ss.datasets):
        chip = (
            f"<span style='background:#ffffff;color:{d['color']};border:1px solid #767676;"
            f"border-radius:4px;padding:0 6px;font-size:1.1em'>{SYMBOLS[d['shape']]}</span>"
        )
        active = " – active" if i == ss.active_idx else ""
        n = len(d["points"])
        lines.append(
            f"- {chip} **{html.escape(d['name'])}**: {SHAPES[d['shape']]} marker, "
            f"{n} point{'s' if n != 1 else ''}{active}"
        )
    return "\n".join(lines)


def build_csv(calib):
    cols = []
    for d in ss.datasets:
        vals = [calib.to_data(px, py) for px, py in d["points"]] if calib is not None else []
        cols.append((d["name"], vals))
    n = max((len(v) for _, v in cols), default=0)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([c for name, _ in cols for c in (name, "")])
    w.writerow([c for _ in cols for c in (xlabel, ylabel)])
    for i in range(n):
        row = []
        for _, vals in cols:
            if i < len(vals):
                row += [f"{vals[i][0]:.8g}", f"{vals[i][1]:.8g}"]
            else:
                row += ["", ""]
        w.writerow(row)
    return buf.getvalue()


def render_digitizer():
    img = ss.image
    if img is None:
        step_tracker(0)
        st.info("Step 1: upload a graph image using the sidebar.")
        return

    W, H = img.size
    xl, yl = (xlabel or "x"), (ylabel or "y")

    # --- Calibration object (if ready) ---
    cal_error = validate_calibration(x0, y0, x1, y2, xlog, ylog)
    calib = None
    if len(ss.cal) == 3 and cal_error is None:
        c = Calibration(ss.cal, x0, y0, x1, y2, xlog, ylog)
        if c.ok:
            calib = c
        else:
            cal_error = (
                "P1, P2 and P3 lie on one straight line. Choose 'Restart calibration' "
                "in the sidebar and select three points that form a corner (an L shape)."
            )
    total = sum(len(d["points"]) for d in ss.datasets)

    # --- Progress and the one instruction that matters right now ---
    if calib is None:
        step_tracker(1)
    elif total == 0:
        step_tracker(2)
    else:
        step_tracker(3)

    if len(ss.cal) < 3:
        n = len(ss.cal)
        st.info(
            f"Step 2 – Calibrate: select **{CAL_NAME[n]} ({CAL_ROLE[n]})** on the image. "
            f"{n} of 3 selected. On a rotated scan, follow the tilted axis."
        )
    elif cal_error:
        st.error(f"Calibration problem: {cal_error}")
    elif total == 0:
        st.success(
            f"Calibrated. Step 3 – Add points: select points on the curve. "
            f"They go to the active dataset: **{ds['name']}**."
        )
    else:
        st.success(
            f"Adding points to **{ds['name']}**. Change dataset or download when you are done."
        )

    # --- Toolbar: magnifier + numbering ---
    c1, c2, c3 = st.columns([1.1, 1.3, 1.1])
    c1.button(
        "Turn magnifier off" if ss.lens_on else "Turn magnifier on",
        on_click=cb_toggle_lens,
        key="lens_btn",
    )
    mag = c2.select_slider(
        "Magnifier strength",
        options=[2, 3, 4, 5, 6, 8],
        value=4,
        format_func=lambda m: f"{m}×",
        key="lens_mag",
    )
    show_nums = c3.checkbox("Show point numbers", value=True, key="show_nums")
    st.caption(
        "Magnifier is ON: a round lens with a crosshair follows the pointer. The spot under the "
        "crosshair is the spot that gets selected."
        if ss.lens_on
        else "Magnifier is OFF. Turn it on for a round lens that follows the pointer."
    )

    with st.expander("Zoom and pan the whole view"):
        zoom = st.slider("Zoom level (1 = whole image)", 1.0, 10.0, 1.0, 0.5)
        pan_x = pan_y = 50
        if zoom > 1:
            pan_x = st.slider("Move view left / right (%)", 0, 100, 50)
            pan_y = st.slider("Move view up / down (%)", 0, 100, 50)

    # --- View geometry ---
    crop_w, crop_h = W / zoom, H / zoom
    left = int(round((W - crop_w) * pan_x / 100))
    top = int(round((H - crop_h) * pan_y / 100))
    right = min(W, left + int(round(crop_w)))
    bottom = min(H, top + int(round(crop_h)))
    cw, ch = right - left, bottom - top
    data_url, vs = view_data_url(img, (left, top, right, bottom))

    def to_view(px, py):
        return float((px - left) * vs), float((py - top) * vs)

    # --- Markers sent to the canvas ---
    markers = []
    for d in ss.datasets:
        for idx, (px, py) in enumerate(d["points"], start=1):
            vx, vy = to_view(px, py)
            markers.append(
                {"x": vx, "y": vy, "n": idx, "color": d["color"], "shape": SHAPES[d["shape"]]}
            )
    cal_vals = [
        f"({x0:g}, {y0:g})",
        f"({x1:g}, {y0:g})",
        f"({x0:g}, {y2:g})",
    ]
    cal_marks = []
    for i, (px, py) in enumerate(ss.cal):
        vx, vy = to_view(px, py)
        cal_marks.append({"x": vx, "y": vy, "label": f"{CAL_NAME[i]} {cal_vals[i]}"})

    aria = (
        f"Graph image, {W} by {H} pixels, zoom {zoom:g}x. {len(ss.cal)} of 3 calibration points set. "
        + " ".join(f"{d['name']}: {len(d['points'])} points." for d in ss.datasets)
    )

    st.subheader("Image")
    st.caption(f"{ss.file_name or 'Uploaded image'} – {W} × {H} pixels – zoom {zoom:g}×")

    res = get_lens_component()(
        image=data_url,
        display_w=DISPLAY_W,
        lens_on=bool(ss.lens_on),
        mag=float(mag),
        lens_size=LENS_SIZE,
        markers=markers,
        cal=cal_marks,
        show_numbers=bool(show_nums),
        left=float(left),
        top=float(top),
        scale=float(vs),
        calib=calib.to_json() if calib is not None else None,
        xlabel=xl,
        ylabel=yl,
        aria=aria,
        key="digitizer_canvas",
        default=None,
    )

    # --- Handle a selection on the image ---
    if isinstance(res, dict) and res.get("t") != ss.last_t:
        ss.last_t = res.get("t")
        ox = left + float(res["fx"]) * cw
        oy = top + float(res["fy"]) * ch
        if len(ss.cal) < 3:
            ss.cal.append((ox, oy))
            bump()
            st.rerun()
        elif calib is not None:
            ds["points"].append((ox, oy))
            bump()
            st.rerun()
        else:
            st.warning("Fix the calibration problem described above before adding points.")

    # --- Calibration summary (text equivalent of P1-P3) ---
    with st.expander("Calibration summary (P1, P2, P3)"):
        pixel_txt = [
            f"column {ss.cal[i][0]:.0f}, row {ss.cal[i][1]:.0f}" if i < len(ss.cal) else "not selected yet"
            for i in range(3)
        ]
        cal_df = pd.DataFrame(
            {
                "Point": CAL_NAME,
                "Role": CAL_ROLE,
                "Selected at (image pixels)": pixel_txt,
                f"Typed value ({xl}, {yl})": cal_vals,
            }
        )
        st.table(cal_df.set_index("Point"))

    # --- Legend ---
    st.subheader("Legend")
    st.markdown(legend_markdown(), unsafe_allow_html=True)

    # --- Live editable table ---
    st.subheader(f"Data: {ds['name']}")
    if calib is None:
        st.write("Finish calibration to see data values here.")
    else:
        st.caption(
            "Point numbers match the numbers on the image. Edit a value, add a row or delete a row "
            "and the markers update."
        )
        pts = [calib.to_data(px, py) for px, py in ds["points"]]
        arr = np.array(pts, dtype=float).reshape(-1, 2)
        df = pd.DataFrame({"n": np.arange(1, len(arr) + 1, dtype=float), "x": arr[:, 0], "y": arr[:, 1]})
        edited = st.data_editor(
            df,
            num_rows="dynamic",
            disabled=["n"],
            hide_index=True,
            key=f"ed_{ds['id']}_{ss.nclicks}",
            column_config={
                "n": st.column_config.NumberColumn("Point #", format="%d"),
                "x": st.column_config.NumberColumn(xl, format="%.6g"),
                "y": st.column_config.NumberColumn(yl, format="%.6g"),
            },
        )
        base = df[["x", "y"]]
        clean = edited[["x", "y"]].dropna()
        changed = clean.shape != base.shape or (
            len(base) > 0 and not np.allclose(clean.values, base.values, rtol=1e-9, atol=0)
        )
        if changed:
            new_px = []
            for x, y in clean.values:
                if (xlog and x <= 0) or (ylog and y <= 0):
                    continue  # not valid on a log axis
                new_px.append(calib.to_pixel(x, y))
            ds["points"] = new_px
            bump()
            st.rerun()

    # --- Typed alternatives ---
    with st.expander("Enter points by typing numbers (no pointer needed)"):
        st.markdown("#### A. Set a calibration point by pixel position")
        st.caption(
            "Column counts from the left edge of the original image, row from the top edge. "
            "Set P1, then P2, then P3."
        )
        kp = st.selectbox(
            "Calibration point",
            [1, 2, 3],
            format_func=lambda n: f"{CAL_NAME[n - 1]} – {CAL_ROLE[n - 1]}",
            key="kb_cal_pt",
        )
        kx = st.number_input(f"Pixel column (0 to {W - 1})", min_value=0, max_value=W - 1, value=0, step=1, key="kb_px")
        ky = st.number_input(f"Pixel row (0 to {H - 1})", min_value=0, max_value=H - 1, value=0, step=1, key="kb_py")
        if st.button("Set this calibration point", key="kb_set_cal"):
            i = kp - 1
            if i < len(ss.cal):
                ss.cal[i] = (float(kx), float(ky))
                bump()
                st.rerun()
            elif i == len(ss.cal):
                ss.cal.append((float(kx), float(ky)))
                bump()
                st.rerun()
            else:
                st.error(f"Set {CAL_NAME[len(ss.cal)]} first, then continue in order.")

        st.markdown("#### B. Add a data point by its values")
        nx = st.number_input(f"{xl} value", value=0.0, format="%g", key="kb_nx")
        ny = st.number_input(f"{yl} value", value=0.0, format="%g", key="kb_ny")
        if st.button("Add this point to the active dataset", key="kb_add"):
            if calib is None:
                st.error("Finish calibration first.")
            elif (xlog and nx <= 0) or (ylog and ny <= 0):
                st.error("Values must be greater than 0 on a log axis.")
            else:
                ds["points"].append(calib.to_pixel(nx, ny))
                bump()
                st.rerun()

    # --- Download ---
    st.subheader("Download")
    if calib is None or total == 0:
        st.write("Available once calibration is finished and at least one point exists.")
    st.download_button(
        "Download CSV file",
        data=build_csv(calib),
        file_name="digitized_data.csv",
        mime="text/csv",
        disabled=(calib is None or total == 0),
    )


# ----------------------------------------------------------------------------
# Help tab
# ----------------------------------------------------------------------------
def render_help():
    st.header("Help")

    st.subheader("Quick start")
    st.markdown(
        """
1. **Upload** a graph image (sidebar, step 1).
2. **Name the axes** and pick Linear or Log (sidebar, step 2).
3. **Calibrate:** select **P1, P2, P3** on the image, then type their values (sidebar, step 3).
4. **Add points:** select points on the curve. Use *Add new dataset* for more lines.
5. **Download CSV file** at the bottom of the Digitizer tab.
"""
    )

    st.subheader("How the sidebar is organised")
    st.markdown(
        """
- **Step 3 – Calibration** is one tier holding P1, P2 and P3.
- **Step 4 – Datasets** has one tier (expander) per dataset. Open a tier to rename it, make it the
  active dataset, undo points, remove all its points, or delete it.
- The tier marked **(active)** receives every new point you select.
"""
    )

    st.subheader("Calibrating (sets the scale)")
    st.markdown(
        """
| Point | Where to select it | Type in the sidebar |
|---|---|---|
| **P1 – Origin** | Any spot with known x and y, such as a corner of the plot | P1 x value and P1 y value |
| **P2 – X-axis point** | Same horizontal line as P1, far to one side | P2 x value (y equals P1's) |
| **P3 – Y-axis point** | Same vertical line as P1, far above or below | P3 y value (x equals P1's) |

The image shows each point as a crosshair labelled with the same name and the values you typed,
for example **P2 (2018, 30)**. If the label is wrong, fix the number in the sidebar. If the point
is in the wrong place, use *Undo last calibration point* or *Restart calibration*.
"""
    )

    st.subheader("Magnifier")
    st.markdown(
        """
Press **Turn magnifier on** above the image. A round lens with a crosshair then follows your pointer and
shows a magnified view. **The spot under the crosshair is exactly the spot that is selected.**

- **Mouse:** move to aim, then click.
- **Touch screen:** press and drag (the lens sits above your finger), then lift to select.
- **Keyboard:** Tab to the image, move the crosshair with the arrow keys (Shift = bigger steps),
  press Enter to select.
- **Magnifier strength** changes how much the lens magnifies (2× to 8×).
- Under the image, the pointer's pixel position, and its x and y values once calibrated, update live.
- *Zoom and pan the whole view* enlarges the full image if you want a bigger picture.
"""
    )

    st.subheader("Point labels")
    st.markdown(
        """
- Calibration points are labelled **P1, P2, P3** with their typed values.
- Data points are numbered **1, 2, 3…** within their dataset, matching the **Point #** column of the
  data table. Untick *Show point numbers* if the image gets crowded.
- Each dataset has its own colour **and** marker shape, listed in the Legend.
"""
    )

    st.subheader("Worked example")
    st.markdown(
        """
x-axis shows years 2011 to 2018 (one gridline each) and the y-axis shows 30 to 70.

- Axis names *Year* and *Value*, both **Linear**.
- **P1:** where the 2011 gridline crosses the 30 gridline. Type x = 2011, y = 30.
- **P2:** where the 2018 gridline crosses the 30 gridline. Type x = 2018.
- **P3:** where the 2011 gridline crosses the 70 gridline. Type y = 70.

Now one gridline step is one year across and 10 units up.
"""
    )

    st.subheader("Rotated scans and log axes")
    st.markdown(
        """
**Rotated:** select P1–P3 along the tilted axes or gridlines exactly as they appear. The app uses
their direction to correct the tilt. For very large tilts or mirrored images, fix the image in an
editor first.

**Log axes:** pick *Log* for that axis. Calibration values on a log axis, and any value you type
into the table, must be greater than 0. Use gridline crossings such as 1, 10, 100.
"""
    )

    st.subheader("FAQ")
    with st.expander("The Download button is greyed out."):
        st.write(
            "It needs finished calibration (P1–P3 selected, valid values typed) and at least one "
            "data point. A note above the button says which is missing."
        )
    with st.expander("My values look wrong."):
        st.write(
            "Check the Calibration summary: are the typed values what the graph shows at those "
            "points? Check each axis is Linear or Log correctly, and that P2 and P3 really sit on "
            "the same horizontal and vertical lines as P1. Then restart calibration and use the "
            "magnifier to place each point precisely."
        )
    with st.expander("Does the origin have to be (0, 0)?"):
        st.write(
            "No. P1 can be any point with known values, such as two gridlines crossing. This is "
            "required for log axes, which have no zero."
        )
    with st.expander("I selected the wrong spot."):
        st.write(
            "For calibration use *Undo last calibration point*. For data use *Undo last point* in "
            "the dataset's sidebar tier, or edit or delete the row in the data table."
        )
    with st.expander("I changed the calibration values after adding points."):
        st.write(
            "Points are remembered by their position on the image, so data values update to match "
            "the new calibration."
        )
    with st.expander("How do I digitize several lines?"):
        st.write(
            "Press *Add new dataset* in the sidebar, name it, and select its points. Open any dataset's "
            "tier and press *Add points to this dataset* to switch back to it."
        )
    with st.expander("The magnifier does not appear."):
        st.write(
            "Press *Turn magnifier on*, then move the pointer over the image. On a touch screen, "
            "press and hold on the image."
        )
    with st.expander("What does the CSV look like?"):
        st.code(
            "Dataset 1,,Dataset 2,\nYear,Value,Year,Value\n2011,30,2012,41\n2012,40,2013,44",
            language="text",
        )
        st.write("Datasets with fewer points leave blank cells at the bottom of their columns.")
    with st.expander("Is my work saved?"):
        st.write(
            "Only for your current browser session. Refreshing or closing the page clears it, so "
            "download your CSV before you leave."
        )
    with st.expander("Which file types work?"):
        st.write(
            "PNG, JPG, GIF, TIFF and BMP, in colour or greyscale. Multi-page TIFF and animated GIF "
            "files use the first page or frame."
        )

    st.subheader("Accessibility")
    st.markdown(
        """
Designed to meet **WCAG 2.2 level AA** where the app controls it:

- **Not by colour alone:** datasets differ by marker shape and appear in a text legend.
- **Contrast:** dataset colours have at least 3:1 contrast on white; markers have white and black
  outlines so they show on any image; label boxes are black text on white.
- **Labels:** every control has a visible text label; messages say how to fix problems.
- **Keyboard:** the sidebar, tables and buttons work by keyboard. The image can be focused with Tab
  and operated with arrow keys and Enter. There is also a typed-numbers alternative.
- **Text equivalents:** the calibration summary, legend, data table and live pointer readout give
  the same information as the image.

**Known limits:** the app is built on Streamlit, whose built-in widgets control some accessibility
behaviour. The image itself is a picture, so a screen reader hears a summary plus the live readout,
not the graph's visual content. If you find a barrier, please tell the course instructor.
"""
    )


# ----------------------------------------------------------------------------
# Page layout: single page, two tabs
# ----------------------------------------------------------------------------
tab_app, tab_help = st.tabs(["Digitizer", "Help"])
with tab_app:
    render_digitizer()
with tab_help:
    render_help()

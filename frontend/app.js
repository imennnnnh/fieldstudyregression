"use strict";

const byId = (id) => document.getElementById(id);
const siteHeader = document.querySelector(".site-header");
const brand = byId("home-link");
const navigation = byId("site-navigation");
const bottomNavigation = byId("bottom-navigation");
const wideLayout = window.matchMedia("(min-width: 46rem)");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
// Material 3 motion tokens. The CSS variables are the source of truth; these values are
// the fallback if the stylesheet has not been applied when an animation starts.
const motionTokens = {
  exit: ["--motion-exit", "--motion-ease-exit", 90, "cubic-bezier(0.3, 0, 1, 1)"],
  effects: ["--motion-effects-default", "--motion-ease-effects", 200, "cubic-bezier(0.34, 0.8, 0.34, 1)"],
  spatial: ["--motion-spatial-fast", "--motion-ease-spatial", 350, "cubic-bezier(0.27, 1.06, 0.18, 1)"],
};

function motionToken(name) {
  const [durationName, easingName, fallbackDuration, fallbackEasing] = motionTokens[name];
  const styles = getComputedStyle(document.documentElement);
  const duration = parseFloat(styles.getPropertyValue(durationName));
  const easing = styles.getPropertyValue(easingName).trim();
  return {
    duration: Number.isFinite(duration) && duration >= 0 ? duration : fallbackDuration,
    easing: easing || fallbackEasing,
  };
}
const runningAnimations = new Set();
let activeView = null;
let viewExit = null;
const views = [
  {
    id: "training-view", link: byId("training-link"), mobileLink: byId("mobile-training-link"),
    heading: byId("training-heading"),
  },
  {
    id: "prediction-view", link: byId("prediction-link"), mobileLink: byId("mobile-prediction-link"),
    heading: byId("prediction-heading"),
  },
];
const files = byId("files");
const clearTraining = byId("clear-training-files");
const testFile = byId("test-file");
const clearTestFile = byId("clear-test-file");
const measuredStatus = byId("measured-status");
const measuredCoordinates = byId("measured-coordinates");
const measuredX = measuredCoordinates.querySelector('[name="x"]');
const measuredY = measuredCoordinates.querySelector('[name="y"]');
const predictionForm = byId("prediction-form");
const predictionResult = byId("prediction-result");
const predictionHeatmap = byId("prediction-heatmap-grid");
const predictionMarker = byId("prediction-heatmap-marker");
const heatmapCells = [];
const number = new Intl.NumberFormat("zh-TW");
const foldLabels = [..."ABCDE"];
const phases = {
  uploading: "上傳資料",
  reading: "讀取、驗證與展開",
  analyzing: "篩選有效球",
  splitting: "五折切分",
  cross_validation: "五折訓練與驗證",
  evaluating: "選模與整批評估",
  seen_validation: "已實測參數命中率",
  refitting: "正式模型重訓",
  validity: "有效球機率模型",
  publishing: "保存與發布",
};
let trainingActive = false;
let lastJobStatus = null;
let submitting = false;
let clearingTraining = false;
let savedTrainingCount = 0;
let submittedRun = null;
let predicting = false;
let lastPrediction = null;
let predictionRevision = 0;
let testing = false;
let displayedRun = null;
let latestRun = null;
let testedRun = null;
let polling = null;
let pollTimer;

const formatLanding = (x, y) => "(" + x + ", " + y + ")";
const activeJob = (job) => job.status === "uploading" || job.status === "running";

function canAnimate(element) {
  return !reduceMotion.matches && !document.hidden && !element.closest("[hidden]") &&
    typeof element.animate === "function";
}

// Only opacity, translate and scale are animated, so the compositor can run them off the main thread.
// Animation is decoration: if the browser rejects one, skip it and let the page keep working.
function animate(element, keyframes, tokenName, options) {
  let animation;
  try {
    animation = element.animate(keyframes, { ...motionToken(tokenName), ...options });
  } catch (error) {
    console.warn("略過動畫：", error);
    return null;
  }
  runningAnimations.add(animation);
  const forget = () => runningAnimations.delete(animation);
  animation.addEventListener("finish", forget);
  animation.addEventListener("cancel", forget);
  return animation;
}

function reveal(element, { distance = 8, scale = 1 } = {}) {
  if (!canAnimate(element)) return;
  for (const animation of runningAnimations) {
    if (animation.effect.target === element) animation.cancel();
  }
  animate(element, { opacity: [0, 1] }, "effects");
  const movement = {};
  if (distance) movement.translate = [`0 ${distance}px`, "0 0"];
  if (scale !== 1) movement.scale = [scale, 1];
  if (Object.keys(movement).length) animate(element, movement, "spatial");
}

function markCurrentLinks(view) {
  for (const item of views) {
    for (const link of [item.link, item.mobileLink]) {
      if (item === view) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
  }
  for (const state of lensNavs) restLens(state);
}

function showView(view, moveFocus = false) {
  const changed = activeView !== view;
  if (changed && activeView?.id === "prediction-view") {
    byId(activeView.id).style.removeProperty("padding-block-end");
  }
  activeView = view;
  for (const item of views) byId(item.id).hidden = item !== view;
  markCurrentLinks(view);
  if (moveFocus) {
    window.scrollTo(0, 0);
    view.heading.focus({ preventScroll: true });
    if (changed) reveal(byId(view.id), { distance: 0, scale: 0.98 });
  }
}

// Material 3 "fade through" between top-level destinations: the old page fades out
// quickly, then the new page fades in. The navigation indicator moves immediately.
function goToView(view) {
  if (viewExit) {
    clearTimeout(viewExit.timer);
    viewExit.animation?.cancel();
    viewExit = null;
  }
  const outgoing = byId(activeView.id);
  if (view === activeView || !canAnimate(outgoing)) {
    showView(view, true);
    return;
  }
  markCurrentLinks(view);
  const animation = animate(outgoing, { opacity: [1, 0] }, "exit", { fill: "forwards" });
  if (!animation) {
    showView(view, true);
    return;
  }
  // A timer, not the animation's finish event, so the page still switches if frames are throttled.
  const timer = setTimeout(() => {
    viewExit = null;
    animation.cancel();
    showView(view, true);
  }, motionToken("exit").duration);
  viewExit = { animation, timer };
}

function viewFromLocation() {
  return views.find((view) => window.location.hash === "#" + view.id) ?? views[0];
}

function openView(view) {
  const hash = "#" + view.id;
  if (window.location.hash !== hash) window.history.pushState(null, "", hash);
  goToView(view);
}

function navigate(event, view) {
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  openView(view);
}

for (const view of views) {
  view.link.addEventListener("click", (event) => navigate(event, view));
  view.mobileLink.addEventListener("click", (event) => navigate(event, view));
}
brand.addEventListener("click", (event) => navigate(event, views[0]));
window.addEventListener("hashchange", () => goToView(viewFromLocation()));

// Liquid glass selection for both navigation bars. Press anywhere on a bar and the selection lifts
// into a clear lens under the finger or pointer, follows it, and on release snaps to the nearest page,
// which then opens; taps go through the same path. The real labels get a lens-shaped hole and the lens
// shows its own copy of them through an SVG filter that magnifies and frosts them at its rim.
// The technique follows Glisse (MIT, github.com/0kzh/glisse), rewritten
// without React; styles.css animates the shared variables, so lens, hole and copy move as one.
const svgNamespace = "http://www.w3.org/2000/svg";
const lensDefs = document.createElementNS(svgNamespace, "svg");
lensDefs.setAttribute("class", "lens-defs");
lensDefs.setAttribute("aria-hidden", "true");
lensDefs.setAttribute("focusable", "false");
document.body.append(lensDefs);
const lensNavs = [];
// How far a held lens grows, in px, along and across its bar.
// The same on both, so a held lens stands out of its bar by the same amount on every side.
const lensGrow = { x: [24, 24], y: [20, 20] };
const liftProperties = ["--lens-sx", "--lens-sy", "--lens-lift"];
let lensClickGuardUntil = 0;

// The scale a held lens reaches on each axis, before any stretch from moving it.
function liftScale(state, width, height) {
  const [along, across] = lensGrow[state.axis];
  return state.axis === "x" ? [1 + along / width, 1 + across / height] : [1 + across / width, 1 + along / height];
}

// A displacement field for the held lens: zero in the middle and, along a convex rim, pulling inward,
// most at the very edge, so what lies under the rim is magnified toward it. Red holds the x shift and
// green the y shift, around mid-grey; blue holds how far into the rim a point is, which the filter
// uses to frost it. The field covers a margin around the lens for the frosting to reach.
// It is worked out for the pill the held lens makes on screen, then handed back in the lens's own
// units (before its uneven scale), so its rim stays round on screen.
function lensField(width, height, scaleX, scaleY) {
  const w = width * scaleX;
  const h = height * scaleY;
  const r = Math.min(w, h) / 2;
  const short = Math.min(w, h);
  const bezel = short * 0.44;
  const bend = short * 0.26;
  const margin = Math.ceil(bend) + 6;
  const fieldW = Math.ceil(w) + margin * 2;
  const fieldH = Math.ceil(h) + margin * 2;
  const shift = new Float32Array(fieldW * fieldH * 2);
  const rim = new Float32Array(fieldW * fieldH);
  let largest = 0;
  for (let y = 0; y < fieldH; y += 1) {
    for (let x = 0; x < fieldW; x += 1) {
      const px = x + 0.5 - fieldW / 2;
      const py = y + 0.5 - fieldH / 2;
      const qx = Math.abs(px) - (w / 2 - r);
      const qy = Math.abs(py) - (h / 2 - r);
      const depth = r - Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) - Math.min(Math.max(qx, qy), 0);
      if (depth <= 0 || depth >= bezel) continue;
      let nx = 0;
      let ny = 0;
      if (qx > 0 && qy > 0) {
        const length = Math.hypot(qx, qy);
        nx = Math.sign(px) * qx / length;
        ny = Math.sign(py) * qy / length;
      } else if (qx > qy) {
        nx = Math.sign(px);
      } else {
        ny = Math.sign(py);
      }
      const fall = Math.exp(-((depth / (bezel * 0.5)) ** 2));
      const index = y * fieldW + x;
      shift[index * 2] = -nx * bend * fall / scaleX;
      shift[index * 2 + 1] = -ny * bend * fall / scaleY;
      rim[index] = fall;
      largest = Math.max(largest, Math.abs(shift[index * 2]), Math.abs(shift[index * 2 + 1]));
    }
  }
  const scale = Math.max(largest * 2, 1);
  const canvas = document.createElement("canvas");
  canvas.width = fieldW;
  canvas.height = fieldH;
  const context = canvas.getContext("2d");
  const image = context.createImageData(fieldW, fieldH);
  for (let index = 0; index < fieldW * fieldH; index += 1) {
    image.data[index * 4] = Math.round((0.5 + shift[index * 2] / scale) * 255);
    image.data[index * 4 + 1] = Math.round((0.5 + shift[index * 2 + 1] / scale) * 255);
    image.data[index * 4 + 2] = Math.round(rim[index] * 255);
    image.data[index * 4 + 3] = 255;
  }
  context.putImageData(image, 0, 0);
  return {
    href: canvas.toDataURL(),
    scale,
    box: {
      x: width / 2 - fieldW / scaleX / 2, y: height / 2 - fieldH / scaleY / 2,
      width: fieldW / scaleX, height: fieldH / scaleY,
    },
    blur: (1.6 / scaleX).toFixed(3) + " " + (1.6 / scaleY).toFixed(3),
  };
}

function svgElement(name, attributes) {
  const element = document.createElementNS(svgNamespace, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
  return element;
}

// The labels are bent by the field, then the rim is frosted with a blur that fades out inward.
function setLensFilter(filter, field) {
  const { box } = field;
  for (const [key, value] of Object.entries({
    ...box, filterUnits: "userSpaceOnUse", primitiveUnits: "userSpaceOnUse", "color-interpolation-filters": "sRGB",
  })) filter.setAttribute(key, String(value));
  const image = svgElement("feImage", { ...box, preserveAspectRatio: "none", result: "field", href: field.href });
  image.setAttributeNS("http://www.w3.org/1999/xlink", "xlink:href", field.href);
  filter.replaceChildren(
    image,
    svgElement("feDisplacementMap", {
      in: "SourceGraphic", in2: "field", scale: field.scale,
      xChannelSelector: "R", yChannelSelector: "G", result: "bent",
    }),
    svgElement("feColorMatrix", {
      in: "field", type: "matrix", values: "0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 1 0 0", result: "rim",
    }),
    svgElement("feGaussianBlur", { in: "bent", stdDeviation: field.blur, result: "soft" }),
    svgElement("feComposite", { in: "soft", in2: "rim", operator: "in", result: "frosted" }),
    svgElement("feComposite", { in: "bent", in2: "rim", operator: "out", result: "sharp" }),
    svgElement("feComposite", { in: "frosted", in2: "sharp", operator: "arithmetic", k2: 1, k3: 1 }),
  );
}

function measureLens(state) {
  const { nav, links, copies } = state;
  const box = nav.getBoundingClientRect();
  if (!box.width || !box.height) {
    state.rects = null;
    return false;
  }
  const firstLayout = !state.rects;
  // Everything below is in the bar's own pixels, so a scaled or zoomed bar still lines up.
  const scale = box.width / nav.offsetWidth || 1;
  state.scale = scale;
  state.left = box.left + nav.clientLeft * scale;
  state.top = box.top + nav.clientTop * scale;
  state.rects = links.map((link) => {
    const rect = link.getBoundingClientRect();
    return {
      x: (rect.left - state.left) / scale, y: (rect.top - state.top) / scale,
      w: rect.width / scale, h: rect.height / scale,
    };
  });
  const [first, second] = state.rects;
  state.axis = Math.abs(second.y - first.y) > Math.abs(second.x - first.x) ? "y" : "x";
  state.rects.forEach((rect, index) => {
    Object.assign(copies[index].style, {
      left: rect.x + "px", top: rect.y + "px", width: rect.w + "px", height: rect.h + "px",
    });
    links[index].style.setProperty("--link-x", rect.x + "px");
    links[index].style.setProperty("--link-y", rect.y + "px");
  });
  nav.style.setProperty("--lens-w", first.w + "px");
  nav.style.setProperty("--lens-h", first.h + "px");
  const fieldKey = [state.axis, Math.round(first.w), Math.round(first.h)].join();
  if (fieldKey !== state.fieldKey) {
    state.fieldKey = fieldKey;
    const [scaleX, scaleY] = liftScale(state, first.w, first.h);
    setLensFilter(state.filter, lensField(first.w, first.h, scaleX, scaleY));
    // The hole the lens makes in the real labels: the pill it makes on screen when held, stretched
    // along with it.
    const w = first.w * scaleX;
    const h = first.h * scaleY;
    const [width, height, round] = [w, h, Math.min(w, h) / 2].map((value) => value.toFixed(2));
    const hole = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 " + width + " " + height + "' preserveAspectRatio='none'>" +
      "<rect width='" + width + "' height='" + height + "' rx='" + round + "'/></svg>";
    nav.style.setProperty("--lens-hole", "url(\"data:image/svg+xml," + encodeURIComponent(hole) + "\")");
  }
  if (firstLayout) {
    // A bar that has just appeared starts on its page instead of sliding in from the corner.
    nav.classList.add("lens-instant");
    requestAnimationFrame(() => requestAnimationFrame(() => nav.classList.remove("lens-instant")));
  }
  return true;
}

function setLensPosition(state, x, y) {
  state.nav.style.setProperty("--lens-x", x + "px");
  state.nav.style.setProperty("--lens-y", y + "px");
}

function restLens(state) {
  if (state.drag || (!state.rects && !measureLens(state))) return;
  const index = Math.max(0, state.links.findIndex((link) => link.hasAttribute("aria-current")));
  setLensPosition(state, state.rects[index].x, state.rects[index].y);
}

// Lifted, the lens grows and magnifies; stretch pulls it longer along the bar while it moves fast.
function liftLens(state, stretch) {
  state.nav.style.setProperty("--lens-lift", "1");
  if (reduceMotion.matches) return;
  const { w, h } = state.rects[0];
  const [liftX, liftY] = liftScale(state, w, h);
  const thin = Math.sqrt(stretch);
  const [sx, sy] = state.axis === "x" ? [liftX * stretch, liftY / thin] : [liftX / thin, liftY * stretch];
  const { nav } = state;
  nav.style.setProperty("--lens-sx", sx.toFixed(4));
  nav.style.setProperty("--lens-sy", sy.toFixed(4));
}

function followLens(state, event) {
  const { nav, rects, axis, drag } = state;
  const size = axis === "x" ? rects[0].w : rects[0].h;
  const pointerX = (event.clientX - state.left) / state.scale;
  const pointerY = (event.clientY - state.top) / state.scale;
  const pointer = axis === "x" ? pointerX : pointerY;
  const position = Math.min(Math.max(pointer - size / 2, rects[0][axis]), rects.at(-1)[axis]);
  let target = 0;
  rects.forEach((rect, index) => {
    if (Math.abs(rect[axis] - position) < Math.abs(rects[target][axis] - position)) target = index;
  });
  drag.target = target;
  const x = axis === "x" ? position : rects[0].x;
  const y = axis === "x" ? rects[0].y : position;
  setLensPosition(state, x, y);
  nav.style.setProperty("--lens-glare-x", ((pointerX - x) / rects[0].w * 100).toFixed(1) + "%");
  nav.style.setProperty("--lens-glare-y", ((pointerY - y) / rects[0].h * 100).toFixed(1) + "%");
  if (drag.time !== undefined) {
    const speed = (position - drag.position) / Math.max(event.timeStamp - drag.time, 1);
    drag.speed = drag.speed * 0.5 + speed * 0.5;
  }
  drag.time = event.timeStamp;
  drag.position = position;
  liftLens(state, 1 + Math.min(Math.abs(drag.speed) * 0.25, 0.18));
  clearTimeout(state.relax);
  state.relax = setTimeout(() => {
    if (!state.drag) return;
    state.drag.speed = 0;
    liftLens(state, 1);
  }, 100);
}

function endLens(state, commit) {
  const { nav, drag } = state;
  if (!drag) return;
  state.drag = null;
  clearTimeout(state.relax);
  if (nav.hasPointerCapture(drag.pointerId)) nav.releasePointerCapture(drag.pointerId);
  nav.classList.remove("is-pressed", "is-dragging");
  for (const name of liftProperties) nav.style.removeProperty(name);
  // Once the lens has shrunk back into the well, the real labels take over again.
  state.settle = setTimeout(() => nav.classList.remove("is-lensing"), motionToken("spatial").duration + 60);
  const view = views[drag.target];
  if (commit) {
    // The browser may still send a click for this press; it would open a page a second time.
    lensClickGuardUntil = performance.now() + 600;
    // Sliding away and back onto the open page leaves it as it was; a plain tap on it still returns to the top.
    if (!(drag.moved && view === activeView)) {
      openView(view);
      return;
    }
  }
  restLens(state);
}

function createLens(nav, links) {
  const make = (className) => {
    const element = document.createElement("span");
    element.className = className;
    return element;
  };
  const well = make("nav-well");
  well.setAttribute("aria-hidden", "true");
  const lens = make("nav-lens");
  lens.setAttribute("aria-hidden", "true");
  const view = make("nav-lens-view");
  const zoom = make("nav-lens-zoom");
  const row = make("nav-lens-row");
  const copies = links.map((link) => {
    const copy = make("nav-lens-copy");
    copy.textContent = link.textContent;
    return copy;
  });
  row.append(...copies);
  zoom.append(row);
  view.append(zoom);
  lens.append(view);
  nav.prepend(well, lens);
  const filter = svgElement("filter", { id: "nav-lens-" + lensNavs.length });
  lensDefs.append(filter);
  nav.style.setProperty("--lens-filter", "url(#" + filter.id + ")");
  nav.classList.add("has-lens");
  const state = {
    nav, links, lens, copies, filter, rects: null, axis: "x", fieldKey: "", drag: null, relax: 0, settle: 0,
  };

  nav.addEventListener("pointerdown", (event) => {
    if (state.drag || !event.isPrimary || event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (!measureLens(state)) return;
    const start = state.axis === "x" ? event.clientX : event.clientY;
    state.drag = { pointerId: event.pointerId, start, moved: false, target: 0, speed: 0 };
    try {
      nav.setPointerCapture(event.pointerId);
    } catch {
      // A pointer that is already gone can't be captured; the press still has to start and end cleanly.
    }
    clearTimeout(state.settle);
    nav.classList.add("is-pressed", "is-lensing");
    followLens(state, event);
  });
  nav.addEventListener("pointermove", (event) => {
    const { drag } = state;
    if (!drag || event.pointerId !== drag.pointerId) return;
    const coordinate = state.axis === "x" ? event.clientX : event.clientY;
    if (!drag.moved && Math.abs(coordinate - drag.start) > 3) {
      drag.moved = true;
      nav.classList.add("is-dragging");
    }
    followLens(state, event);
  });
  nav.addEventListener("pointerup", (event) => {
    if (state.drag && event.pointerId === state.drag.pointerId) endLens(state, true);
  });
  nav.addEventListener("pointercancel", () => endLens(state, false));
  nav.addEventListener("lostpointercapture", () => endLens(state, false));
  nav.addEventListener("dragstart", (event) => event.preventDefault());
  // A long press would otherwise open the link menu in the middle of a slide.
  nav.addEventListener("contextmenu", (event) => {
    if (state.drag) event.preventDefault();
  });
  // Keyboard activation sends a click with detail 0, which always goes through.
  nav.addEventListener("click", (event) => {
    if (event.detail === 0 || performance.now() > lensClickGuardUntil) return;
    lensClickGuardUntil = 0;
    event.preventDefault();
    event.stopPropagation();
  }, true);
  new ResizeObserver(() => {
    if (measureLens(state)) restLens(state);
  }).observe(nav);
  lensNavs.push(state);
}

createLens(navigation, views.map((view) => view.link));
createLens(bottomNavigation, views.map((view) => view.mobileLink));

wideLayout.addEventListener("change", () => {
  for (const state of lensNavs) endLens(state, false);
  const previousNavigation = wideLayout.matches ? bottomNavigation : navigation;
  if (previousNavigation.contains(document.activeElement)) {
    const link = wideLayout.matches ? activeView.link : activeView.mobileLink;
    link.focus({ preventScroll: true });
  }
});
reduceMotion.addEventListener("change", () => {
  if (!reduceMotion.matches) return;
  for (const animation of runningAnimations) animation.cancel();
});
showView(viewFromLocation());

async function api(path, options) {
  const response = await fetch(path, options);
  const isJson = response.headers.get("content-type")?.includes("application/json");
  const payload = isJson ? await response.json() : null;
  if (!response.ok || !payload) {
    const error = new Error(payload?.error ?? ("請求失敗（HTTP " + response.status + "）"));
    error.status = response.status;
    error.counts = payload?.counts;
    throw error;
  }
  return payload;
}

function excelSelectionError(input, single = false) {
  if (!input.files.length) {
    return single ? "請選擇一份測試用 .xlsx 檔案。" : "請至少選擇一份訓練用 .xlsx 檔案。";
  }
  if (single && input.files.length !== 1) {
    return "每次只能上傳一份測試用 .xlsx 檔案。";
  }
  const invalidFile = Array.from(input.files).find((file) => !/\.xlsx$/i.test(file.name));
  return invalidFile ? "「" + invalidFile.name + "」須為 .xlsx 檔案。" : "";
}

function showModelState(state, message) {
  const indicator = byId("model-state");
  if (indicator.dataset.state !== state) indicator.dataset.state = state;
  setText(byId("model-state-text"), message);
}

function updateButtons() {
  files.disabled = trainingActive || submitting || clearingTraining;
  byId("train-button").disabled = files.disabled || Boolean(excelSelectionError(files));
  clearTraining.disabled = files.disabled || lastJobStatus === null || !(savedTrainingCount || files.files.length);
  byId("predict-button").disabled = predicting || !displayedRun;

  const modelReady = Boolean(latestRun) && latestRun === displayedRun;
  const testHint = byId("test-model-hint");
  if (modelReady) {
    showModelState("ready", "已就緒");
    setText(testHint, "");
  } else if (latestRun) {
    showModelState("checking", "載入中…");
    setText(testHint, "正在載入正式模型報表…");
  } else if (lastJobStatus === "completed") {
    showModelState("unavailable", "尚未就緒");
    setText(testHint, "訓練已完成，但目前無法載入正式模型。請查看後端終端機訊息。");
  } else {
    if (trainingActive || submitting) showModelState("training", "訓練中");
    else if (lastJobStatus === null) showModelState("checking", "確認中…");
    else showModelState("unavailable", lastJobStatus === "idle" ? "等待訓練" : "尚未就緒");
    setText(testHint, lastJobStatus === null ? "正在確認正式模型…" : "等待訓練迴歸模型");
  }

  testFile.disabled = testing;
  byId("evaluate-button").disabled = testing || !modelReady || Boolean(excelSelectionError(testFile, true));
  clearTestFile.disabled = testing || !(testFile.files.length || testedRun);
}

function setText(element, message) {
  if (element.textContent !== message) element.textContent = message;
}

function showStatus(id, message, error = false) {
  const element = byId(id);
  setText(element, message);
  element.classList.toggle("error", error);
}

function renderFileList(list, filenames) {
  if (list.children.length === filenames.length &&
      filenames.every((name, index) => list.children[index].textContent === name)) return;
  const items = document.createDocumentFragment();
  for (const name of filenames) {
    const item = document.createElement("li");
    item.textContent = name;
    items.append(item);
  }
  list.replaceChildren(items);
}

function renderJob(job) {
  lastJobStatus = job.status;
  trainingActive = activeJob(job);
  if (submittedRun && submittedRun === job.run_id && !trainingActive) {
    submittedRun = null;
    if (job.status === "completed") {
      files.value = "";
      renderSelectedTrainingFiles();
    }
  }
  const savedFiles = job.saved_training_files ?? [];
  const missingFiles = job.missing_training_files ?? [];
  savedTrainingCount = savedFiles.length + missingFiles.length;
  const savedList = byId("uploaded-files");
  renderFileList(savedList, savedFiles);
  savedList.hidden = !savedFiles.length;
  byId("saved-files-empty").hidden = Boolean(savedTrainingCount || job.training_files_error);
  const savedError = job.training_files_error || (missingFiles.length
    ? "以下來源檔案缺失，將不納入訓練：" + missingFiles.join("、") : "");
  setText(byId("saved-files-error"), savedError);
  updateButtons();
  const progress = byId("train-progress");
  const progressWasHidden = progress.hidden;
  progress.hidden = !trainingActive || !job.total;
  if (!progress.hidden) {
    if (progress.max !== job.total) progress.max = job.total;
    if (progress.value !== job.completed) progress.value = job.completed;
    if (progressWasHidden) reveal(progress, { distance: 0 });
  }
  const stage = phases[job.phase];
  let message = job.message;
  if (stage) message = stage + " · " + message;
  if (!progress.hidden) message += "（" + job.completed + " / " + job.total + "）";
  if (job.status === "failed") message = "訓練失敗｜" + message;
  showStatus("train-status", message, job.status === "failed");
  const counts = job.status === "completed" ? null : job.counts;
  setText(byId("data-counts"), counts ? formatCounts(counts) : "");
}

function formatCounts(counts) {
  const outcomes = "有效 " + number.format(counts.valid_balls) +
    " 球、無效 " + number.format(counts.invalid_balls) +
    " 球、缺測 " + number.format(counts.missing_balls) + " 球";
  const total = counts.total_balls === undefined ? "" : "共 " + number.format(counts.total_balls) + " 球位，";
  const training = counts.training_balls === undefined ? "" :
    "。納入迴歸 " + number.format(counts.training_balls) + " 球，涵蓋 " +
    number.format(counts.training_groups) + " 組四參數" +
    (counts.outlier_balls ? "，其中 " + number.format(counts.outlier_balls) + " 顆離群球不當教材" : "");
  return total + outcomes + training;
}

function renderTable(id, caption, columns, rows, renderCell = (cell, value) => { cell.textContent = value; }) {
  const wrapper = document.createElement("div");
  wrapper.className = "table-wrap";
  wrapper.tabIndex = 0;
  wrapper.setAttribute("role", "region");
  wrapper.setAttribute("aria-label", caption);
  const table = document.createElement("table");
  table.createCaption().textContent = caption;
  function heading(row, label, scope) {
    const cell = document.createElement("th");
    cell.textContent = label;
    cell.scope = scope;
    row.append(cell);
  }
  const header = table.createTHead().insertRow();
  for (const label of columns) heading(header, label, "col");
  const body = table.createTBody();
  for (const [label, ...values] of rows) {
    const row = body.insertRow();
    heading(row, label, "row");
    for (const value of values) renderCell(row.insertCell(), value);
  }
  wrapper.append(table);
  byId(id).replaceChildren(wrapper);
}

function buildAxisChart(axis, counts, maximum) {
  const chart = document.createElement("figure");
  chart.className = "axis-chart";
  const caption = document.createElement("figcaption");
  caption.textContent = `${axis} 軸有效球分布`;
  chart.append(caption);

  const total = counts.reduce((sum, count) => sum + count, 0);
  if (total === 0) {
    const empty = document.createElement("p");
    empty.className = "report-meta";
    empty.textContent = "無有效球資料";
    chart.append(empty);
    return chart;
  }

  const rows = document.createElement("ul");
  rows.className = "axis-chart-rows";
  rows.setAttribute("role", "list");
  counts.forEach((count, index) => {
    const row = document.createElement("li");
    row.className = "axis-chart-row";
    const label = document.createElement("span");
    label.textContent = `第 ${index + 1} 格`;
    const track = document.createElement("span");
    track.className = "axis-chart-track";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    bar.className = "axis-chart-bar";
    bar.style.inlineSize = `${(count / maximum) * 100}%`;
    track.append(bar);
    const value = document.createElement("span");
    value.className = "axis-chart-value";
    value.textContent = `${number.format(count)} 球（${((count / total) * 100).toFixed(1)}%）`;
    row.append(label, track, value);
    rows.append(row);
  });

  const scale = document.createElement("div");
  scale.className = "axis-chart-scale";
  scale.setAttribute("aria-hidden", "true");
  const ticks = document.createElement("div");
  ticks.className = "axis-chart-ticks";
  for (const tick of [0, maximum]) {
    const label = document.createElement("span");
    label.textContent = number.format(tick);
    ticks.append(label);
  }
  scale.append(ticks);
  chart.append(rows, scale);
  return chart;
}

function shadeHeatmapCell(cell, strength) {
  cell.style.setProperty("--heatmap-strength", strength);
  // The midpoint of the grayscale ramp is where black text becomes more legible.
  cell.classList.toggle("is-light-cell", strength >= 0.5);
}

function renderLandingHeatmap(grid) {
  const maximum = Math.max(0, ...grid.flat().map(({ balls }) => balls));
  const body = byId("landing-grid").tBodies[0];
  body.replaceChildren();

  // 報表的 grid 以 Y 為列、X 為欄；畫成 Player A 視角（X 往下、Y 往右），和預測熱圖及 docs 的落點位置圖一致。
  for (let x = 0; x < 5; x++) {
    const row = body.insertRow();
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = x + 1;
    heading.setAttribute("aria-label", `X 軸第 ${x + 1} 格`);
    row.append(heading);

    for (const { balls, groups } of grid.map((cells) => cells[x])) {
      const cell = row.insertCell();
      shadeHeatmapCell(cell, maximum ? balls / maximum : 0);
      const ballCount = document.createElement("strong");
      ballCount.textContent = `${number.format(balls)} 球`;
      const groupCount = document.createElement("span");
      groupCount.textContent = `${number.format(groups)} 組設定`;
      cell.append(ballCount, groupCount);
    }
  }

  setText(byId("landing-heatmap-maximum"), `${number.format(maximum)} 球`);
  byId("landing-heatmap-scale").classList.toggle("is-empty", maximum === 0);
}

function renderDistribution(summary) {
  const { x_counts: xCounts, y_counts: yCounts } = summary;
  const maximum = Math.max(0, ...xCounts, ...yCounts);
  byId("axis-distribution").replaceChildren(
    buildAxisChart("X", xCounts, maximum),
    buildAxisChart("Y", yCounts, maximum),
  );
  renderLandingHeatmap(summary.grid);
  const totalCells = summary.grid.reduce((total, row) => total + row.length, 0);
  const unobserved = summary.unobserved_cells;
  const observed = totalCells - unobserved.length;
  setText(byId("observed-coverage"), `${number.format(observed)}／${number.format(totalCells)} 格`);
  setText(byId("observed-minimum"), observed ? `${number.format(summary.min_observed_balls)} 球` : "—");
  setText(byId("unobserved-cells"), unobserved.length
    ? "未觀測格 " + unobserved.map(([x, y]) => formatLanding(x, y)).join("、") : "");
  byId("coverage-warning").textContent = summary.sparse_cells.length
    ? "少於五組參數、無法分到五折的格子：" + summary.sparse_cells
      .map(({ x, y, balls, groups }) => formatLanding(x, y) + " " +
        number.format(balls) + " 球／" + number.format(groups) + " 組").join("、")
    : "";
}

function buildPearsonChart(axis, parameters, values) {
  const chart = document.createElement("figure");
  chart.className = "pearson-chart";
  chart.setAttribute("aria-describedby", "pearson-legend");
  const caption = document.createElement("figcaption");
  caption.textContent = `與實測 ${axis} 的相關`;

  const rows = document.createElement("ul");
  rows.className = "pearson-chart-rows";
  rows.setAttribute("role", "list");
  for (const [index, parameter] of parameters.entries()) {
    const value = values[index];
    const row = document.createElement("li");
    row.className = "pearson-chart-row";
    const label = document.createElement("span");
    label.textContent = parameter;
    const track = document.createElement("span");
    track.className = "pearson-track";
    track.setAttribute("aria-hidden", "true");

    const coefficient = document.createElement("span");
    coefficient.className = "pearson-coefficient";
    coefficient.textContent = "—";
    if (value !== null) {
      const sign = value < 0 ? "−" : value > 0 ? "+" : "";
      coefficient.textContent = sign + Math.abs(value).toFixed(3);
      const bar = document.createElement("span");
      bar.className = "pearson-bar";
      bar.classList.toggle("is-negative", value < 0);
      bar.style.inlineSize = `${Math.min(Math.abs(value), 1) * 50}%`;
      track.append(bar);
    }
    row.append(label, track, coefficient);
    rows.append(row);
  }

  const scale = document.createElement("div");
  scale.className = "pearson-scale";
  scale.setAttribute("aria-hidden", "true");
  const ticks = document.createElement("div");
  ticks.className = "pearson-ticks";
  for (const value of ["−1", "0", "+1"]) {
    const tick = document.createElement("span");
    tick.textContent = value;
    ticks.append(tick);
  }
  scale.append(ticks);
  chart.append(caption, rows, scale);
  return chart;
}

function renderPearson({ labels, matrix }) {
  const parameters = labels.slice(0, -2);
  byId("pearson-charts").replaceChildren(
    buildPearsonChart("X", parameters, matrix[parameters.length]),
    buildPearsonChart("Y", parameters, matrix[parameters.length + 1]),
  );
  renderTable("pearson", "Pearson 相關係數（底色越亮，相關程度越強）", ["欄位", ...labels],
    matrix.map((row, index) => [labels[index], ...row]), (cell, value) => {
      cell.className = value === null ? "correlation correlation-missing" : "correlation";
      cell.textContent = value === null ? "無法計算" : value.toFixed(3);
      if (value !== null) shadeHeatmapCell(cell, Math.abs(value));
    },
  );
}

function renderEvaluation(id, caption, batches) {
  const rows = [
    ["X 軸 MAE（格）", "x", "mae"],
    ["X 軸 MSE（格²）", "x", "mse"],
    ["X 軸 RMSE（格）", "x", "rmse"],
    ["Y 軸 MAE（格）", "y", "mae"],
    ["Y 軸 MSE（格²）", "y", "mse"],
    ["Y 軸 RMSE（格）", "y", "rmse"],
    ["雙軸平均歐氏距離（格）", "mean_distance"],
    ["雙軸 RMSE（格）", "rmse_distance"],
  ];
  renderTable(id, caption, ["指標", ...batches.map(([name]) => name)], rows.map(([label, key, metric]) => [
    label, ...batches.map(([, values]) => (metric ? values[key][metric] : values[key]).toFixed(4)),
  ]));
}

function percent(count, total) {
  return (100 * count / total).toFixed(1) + "%";
}

function renderHits(list, hits, balls) {
  list.hidden = !hits || balls === 0;
  if (list.hidden) return;
  for (const [index, count] of [hits.same_cell, hits.within_one].entries()) {
    const row = list.children[index];
    row.querySelector("[data-count]").textContent = `${number.format(count)} / ${number.format(balls)}`;
    row.querySelector("[data-rate]").textContent = percent(count, balls);
  }
}

function renderValidity(validity) {
  const available = Boolean(validity?.available);
  const unavailable = byId("validity-unavailable");
  unavailable.hidden = available;
  byId("validity-content").hidden = !available;
  setText(unavailable, available ? "" : validity?.reason ?? "這版正式模型沒有有效球機率，重新訓練後才會產生。");
  if (!available) {
    setText(byId("validity-count"), "");
    return;
  }

  setText(byId("validity-count"), `五折驗證 · ${number.format(validity.balls)} 顆球（含無效球）`);
  setText(byId("validity-accuracy"), (validity.accuracy * 100).toFixed(1) + "%");
  setText(byId("validity-baseline"), `一律猜有效只猜對 ${(validity.baseline_accuracy * 100).toFixed(1)}%`);

  const bands = validity.bands.map(({ low, high, balls, valid_balls: valid }) => {
    const row = document.createElement("li");
    row.className = "validation-error-series";
    const label = document.createElement("span");
    label.textContent = `機率 ${Math.round(low * 100)}–${Math.round(high * 100)}%`;
    const value = document.createElement("span");
    value.className = "validation-error-value";
    value.textContent = balls
      ? `實際 ${percent(valid, balls)} 有效 · ${number.format(balls)} 球`
      : "無資料";
    const track = document.createElement("span");
    track.className = "axis-chart-track";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    bar.className = "axis-chart-bar";
    bar.style.inlineSize = balls ? `${(valid / balls) * 100}%` : "0%";
    track.append(bar);
    row.append(label, value, track);
    return row;
  });
  byId("validity-bands").replaceChildren(...bands);

  const optional = (value) => (value == null ? "—" : value.toFixed(4));
  renderTable("validity-metrics", "有效球機率模型與基準線", ["指標", "有效球機率模型", "基準線（整體有效率）"], [
    ["正確率（機率 50% 以上算有效）", validity.accuracy.toFixed(4), validity.baseline_accuracy.toFixed(4)],
    ["Brier 分數（越低越好）", validity.brier.toFixed(4), validity.baseline_brier.toFixed(4)],
    ["AUC（越接近 1 越好）", optional(validity.auc), "0.5000"],
  ]);
}

function renderValidationErrors(evaluation, baseline, hits) {
  const modelDistance = evaluation.mean_distance;
  const baselineDistance = baseline.mean_distance;
  // Round the scale up to a half-grid step and give two zero values a visible scale.
  const maximum = Math.max(0.5, Math.ceil(Math.max(modelDistance, baselineDistance) * 2) / 2);
  byId("validation-count").textContent = `五折驗證 · ${number.format(evaluation.balls)} 顆有效球`;
  renderHits(byId("validation-hits"), hits, evaluation.balls);
  byId("validation-mean-distance").textContent = modelDistance.toFixed(2);
  byId("validation-x-mae").textContent = `${evaluation.x.mae.toFixed(2)} 格`;
  byId("validation-y-mae").textContent = `${evaluation.y.mae.toFixed(2)} 格`;
  byId("validation-error-midpoint").textContent = (maximum / 2).toFixed(2);
  byId("validation-error-maximum").textContent = `${maximum.toFixed(2)} 格`;

  for (const [id, distance] of [["validation-model-error", modelDistance], ["validation-baseline-error", baselineDistance]]) {
    const row = byId(id);
    row.querySelector(".validation-error-value").textContent = `${distance.toFixed(2)} 格`;
    row.querySelector(".axis-chart-bar").style.inlineSize = `${(distance / maximum) * 100}%`;
  }

  renderEvaluation("metrics", "迴歸模型與基準線", [
    ["兩軸勝出模型", evaluation], ["基準線", baseline],
  ]);
}

function renderFoldGuide(split) {
  const rows = foldLabels.map((validationFold, index) => {
    const row = document.createElement("li");
    const round = document.createElement("span");
    round.className = "fold-round";
    round.textContent = `第 ${index + 1} 輪`;
    row.append(round);
    for (const fold of foldLabels) {
      const cell = document.createElement("span");
      cell.className = "fold-cell";
      const isValidation = fold === validationFold;
      cell.classList.toggle("is-validation", isValidation);
      const letter = document.createElement("strong");
      letter.textContent = fold;
      const role = document.createElement("span");
      role.textContent = isValidation ? "驗證" : "訓練";
      cell.append(letter, role);
      row.append(cell);
    }
    return row;
  });
  byId("fold-rotation").replaceChildren(...rows);

  byId("split-method").textContent = "切分方法 " + split.method +
    (split.fallback_reason ? "。改用 GroupKFold 的原因為" + split.fallback_reason : "");
  byId("split-warning").textContent = split.warnings.length ? "分層切分警告／" + split.warnings.join("／") : "";
  renderTable("fold-summary", "各折資料量",
    ["折別", "訓練球數", "實際當教材", "訓練組數", "驗證球數", "驗證組數"],
    Object.entries(split.folds).map(([fold, counts]) => [fold, ...[
      counts.training_balls, counts.fitted_balls ?? counts.training_balls, counts.training_groups,
      counts.validation_balls, counts.validation_groups,
    ].map(number.format)]),
  );
}

function renderModelSelection(report) {
  for (const card of byId("model-results").children) {
    const winner = report.winners[card.dataset.axis];
    let winnerName = winner ?? "—";
    for (const row of card.querySelectorAll("[data-model]")) {
      const model = row.dataset.model;
      const isWinner = model === winner;
      row.classList.toggle("is-winner", isWinner);
      row.querySelector("dd").textContent = report.selection[model]?.mean.toFixed(4) ?? "—";
      if (isWinner) winnerName = row.querySelector("dt").textContent;
    }
    card.querySelector(".model-result-winner").textContent = winnerName;
  }

  byId("selection-run").textContent = "訓練批次 " + report.run_id;
  const algorithms = { RF: "Random Forest", ET: "Extra Trees", HGB: "梯度提升樹", MLP: "神經網路 MLP", ENS: "模型平均" };
  const names = { baseline_x: "X 軸基準線（僅供比較）", baseline_y: "Y 軸基準線（僅供比較）" };
  for (const [key, label] of Object.entries(algorithms)) {
    names[key + "x"] = "X 軸 " + label;
    names[key + "y"] = "Y 軸 " + label;
  }
  renderTable("scores", "五折平均 MSE（格²，每折同權）", ["模型", ...foldLabels, "五折平均"],
    Object.entries(report.selection).map(([name, candidate]) => [
      names[name] ?? name, ...foldLabels.map((fold) => candidate.folds[fold].toFixed(4)),
      candidate.mean.toFixed(4),
    ]),
  );
}

function renderReport(report) {
  if (!displayedRun) showStatus("prediction-status", "等待輸入參數");
  displayedRun = report.run_id;
  updateButtons();
  byId("report-status").hidden = true;
  for (const value of byId("report-counts").querySelectorAll("[data-count]")) {
    const count = report.data[value.dataset.count];
    setText(value, count == null ? "—" : number.format(count));
  }
  renderDistribution(report.data_summary);
  renderPearson(report.data_summary.pearson);
  renderFoldGuide(report.split);
  renderModelSelection(report);
  renderValidationErrors(report.evaluation, report.baseline_evaluation, report.validation_hits);
  renderValidity(report.validity);
  const summary = byId("training-data-summary");
  const summaryWasHidden = summary.hidden;
  summary.hidden = false;
  const content = byId("report");
  const firstAppearance = content.hidden;
  content.hidden = false;
  if (summaryWasHidden) reveal(summary);
  if (firstAppearance) reveal(content);
}

function clearTestResult() {
  testedRun = null;
  byId("test-result").hidden = true;
  setText(byId("test-source"), "");
  setText(byId("test-count"), "");
  setText(byId("test-overlap"), "");
  byId("test-metrics").replaceChildren();
}

function renderTestReport(result) {
  byId("test-source").textContent =
    "測試檔案 " + result.filename;
  byId("test-count").textContent = formatCounts(result.counts);
  const balls = result.evaluation.balls;
  renderHits(byId("test-hits"), result.hits, balls);
  renderTestOverlap(result, balls);
  renderEvaluation("test-metrics", "獨立測試誤差", [["正式模型", result.evaluation]]);
  testedRun = result.run_id;
  const report = byId("test-result");
  report.hidden = false;
  reveal(report);
}

function renderTestOverlap(result, balls) {
  const seen = result.seen_balls;
  const unseen = result.unseen;
  let message = "這 " + number.format(balls) + " 顆球的參數都沒訓練過，結果即新資料的準確率";
  if (seen === balls) {
    message = "這些參數全都訓練過，分數會偏高，請改用沒訓練過的新資料";
  } else if (unseen) {
    message = number.format(seen) + " 顆球的參數訓練過，分數偏高。只看沒訓練過的 " +
      number.format(unseen.balls) + " 顆：猜中格子 " + percent(unseen.same_cell, unseen.balls) +
      "、誤差 1 格以內 " + percent(unseen.within_one, unseen.balls);
  }
  const element = byId("test-overlap");
  setText(element, message);
  element.classList.toggle("note", seen > 0);
  element.classList.toggle("report-meta", seen === 0);
}

function observePublishedRun(runId) {
  latestRun = runId;
  if (testedRun && testedRun !== latestRun) {
    clearTestResult();
    showStatus("test-status", "正式模型已更新，請重新執行獨立測試。");
  }
}

function scheduleJobRefresh() {
  clearTimeout(pollTimer);
  if (document.hidden || clearingTraining || submitting) return;
  pollTimer = setTimeout(refreshJob, trainingActive ? 1500 : 8000);
}

async function refreshJob() {
  if (clearingTraining) return;
  if (polling !== null) return polling;
  clearTimeout(pollTimer);
  polling = (async () => {
    try {
      const job = await api("/api/training/status");
      observePublishedRun(job.latest_success_run_id);
      renderJob(job);
      if (latestRun && latestRun !== displayedRun) {
        const report = await api("/api/reports/latest");
        observePublishedRun(report.run_id);
        renderReport(report);
      }
    } catch (error) {
      if (!displayedRun || latestRun !== displayedRun) showModelState("unavailable", "暫時無法確認");
      showStatus("train-status", "無法更新訓練狀態，將重新連線。 " + error.message, true);
    } finally {
      polling = null;
      scheduleJobRefresh();
    }
  })();
  return polling;
}

function renderSelectedTrainingFiles() {
  renderFileList(byId("selected-files"), Array.from(files.files, (file) => file.name));
  const list = byId("selected-training");
  const wasHidden = list.hidden;
  list.hidden = !files.files.length;
  if (wasHidden && !list.hidden) reveal(list);
  const error = excelSelectionError(files);
  files.setCustomValidity(error);
  showStatus("train-file-error", files.files.length ? error : "", Boolean(error));
  updateButtons();
}

files.addEventListener("change", () => {
  submittedRun = null;
  renderSelectedTrainingFiles();
});

byId("training-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (files.disabled || excelSelectionError(files)) return;
  const body = new FormData(event.currentTarget);
  submitting = true;
  updateButtons();
  showStatus("train-file-error", "");
  showStatus("train-status", "正在上傳 Excel…");
  try {
    const job = await api("/api/training", { method: "POST", body });
    submittedRun = job.run_id;
    renderJob(job);
  } catch (error) {
    showStatus("train-file-error", error.message, true);
  } finally {
    submitting = false;
    updateButtons();
  }
  await refreshJob();
});

clearTraining.addEventListener("click", async () => {
  if (clearTraining.disabled || !window.confirm(
    "清除後，下次將只使用新上傳的檔案訓練。上一版訓練完成的模型仍可使用。",
  )) return;
  clearingTraining = true;
  updateButtons();
  try {
    await polling;
    const job = await api("/api/training/files", { method: "DELETE" });
    submittedRun = null;
    files.value = "";
    renderSelectedTrainingFiles();
    renderJob(job);
    showStatus("train-file-error", "已清除全部訓練資料。");
  } catch (error) {
    showStatus("train-file-error", error.message, true);
  } finally {
    clearingTraining = false;
    updateButtons();
    scheduleJobRefresh();
  }
});

function updateTestSelection(message = "") {
  clearTestResult();
  setText(byId("test-filename"), testFile.files[0]?.name ?? "");
  const error = testFile.files.length ? excelSelectionError(testFile, true) : "";
  showStatus("test-status", error || message, Boolean(error));
  updateButtons();
}

testFile.addEventListener("change", () => updateTestSelection());

clearTestFile.addEventListener("click", () => {
  if (clearTestFile.disabled) return;
  testFile.value = "";
  updateTestSelection("已清除測試資料與結果。");
  testFile.focus({ preventScroll: true });
});

byId("test-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (testing || excelSelectionError(testFile, true)) return;
  if (!latestRun) {
    showStatus("test-status", "請先完成訓練", true);
    return;
  }
  if (latestRun !== displayedRun) {
    showStatus("test-status", "正在載入最新正式模型的報表，載入後請重新評估。", true);
    return;
  }

  const requestedRun = latestRun;
  const body = new FormData(event.currentTarget);
  clearTestResult();
  testing = true;
  updateButtons();
  showStatus("test-status", "正在讀取測試 Excel 並評估…");
  try {
    const result = await api("/api/evaluation", { method: "POST", body });
    await refreshJob();
    if (result.run_id !== requestedRun || result.run_id !== latestRun || result.run_id !== displayedRun) {
      throw new Error("正式模型已更新，請重新執行獨立測試。");
    }
    renderTestReport(result);
    showStatus("test-status", "評估完成");
  } catch (error) {
    clearTestResult();
    const counts = error.status === 422 && error.counts ? "（" + formatCounts(error.counts) + "）" : "";
    showStatus("test-status", "評估失敗｜" + error.message + counts, true);
  } finally {
    testing = false;
    updateButtons();
  }
});

function comparisonMessage() {
  if (!lastPrediction) return "預測後即可比對";
  if (measuredStatus.value === "unfilled") return "選擇實測結果後比對";

  if (measuredStatus.value === "invalid") return "無效球沒有座標可比對";
  if (!measuredX.validity.valid || !measuredY.validity.valid) {
    return "請輸入 1–5 的整數座標";
  }
  const x = measuredX.valueAsNumber;
  const y = measuredY.valueAsNumber;
  const dx = lastPrediction.x - x;
  const dy = lastPrediction.y - y;
  return "實測 " + formatLanding(x, y) + " · 差 " + Math.hypot(dx, dy).toFixed(2) +
    " 格（X " + Math.abs(dx).toFixed(2) + "、Y " + Math.abs(dy).toFixed(2) + "）";
}

function renderComparison() {
  const comparison = byId("comparison");
  const message = comparisonMessage();
  if (comparison.textContent !== message) comparison.textContent = message;
}

function updateMeasuredFields() {
  const enabled = measuredStatus.value === "valid";
  const wasHidden = measuredCoordinates.hidden;
  measuredCoordinates.hidden = !enabled;
  measuredCoordinates.disabled = !enabled;
  if (enabled && wasHidden) reveal(measuredCoordinates);
  renderComparison();
}

measuredStatus.addEventListener("change", updateMeasuredFields);
measuredCoordinates.addEventListener("input", renderComparison);

if (CSS.supports("appearance", "base-select") && CSS.supports("selector(::picker(select))")) {
  let pickerFrame = 0;

  function makeRoomForMeasuredPicker(event) {
    if (event.target !== measuredStatus || pickerFrame) return;
    pickerFrame = requestAnimationFrame(() => {
      pickerFrame = 0;
      if (!measuredStatus.matches(":open") || matchMedia("(forced-colors: active)").matches) return;

      const root = document.documentElement;
      const viewportHeight = root.clientHeight;
      const rem = parseFloat(getComputedStyle(root).fontSize);
      // Allow for the picker's capped height and the margins around it.
      const pickerHeight = Math.min(9.5 * rem, 0.58 * viewportHeight) + 0.75 * rem;
      const contentEdge = wideLayout.matches ? viewportHeight : bottomNavigation.getBoundingClientRect().top;
      const needed = Math.ceil(measuredStatus.getBoundingClientRect().bottom + pickerHeight - contentEdge);
      if (needed <= 0) return;

      const available = root.scrollHeight - viewportHeight - window.scrollY;
      if (needed > available) {
        const view = byId("prediction-view");
        const padding = parseFloat(view.style.paddingBlockEnd) || 0;
        view.style.paddingBlockEnd = `${padding + Math.ceil(needed - available)}px`;
      }
      window.scrollBy({ top: needed, behavior: reduceMotion.matches ? "instant" : "smooth" });
    });
  }

  measuredStatus.addEventListener("pointerdown", makeRoomForMeasuredPicker, { passive: true });
  measuredStatus.addEventListener("click", makeRoomForMeasuredPicker);
  measuredStatus.addEventListener("keydown", (event) => {
    if (["Enter", " ", "ArrowDown", "ArrowUp", "F4"].includes(event.key)) makeRoomForMeasuredPicker(event);
  });
}

function buildPredictionHeatmap() {
  // In Player A's view, X increases down the rows and Y increases across the columns.
  const grid = document.createDocumentFragment();
  for (let x = 0; x <= 6; x++) {
    for (let y = 0; y <= 6; y++) {
      const cell = document.createElement("div");
      cell.className = "prediction-heatmap-cell";
      if (x > 0 && x < 6 && y > 0 && y < 6) {
        cell.classList.add("prediction-heatmap-valid");
        const label = document.createElement("span");
        label.textContent = "(" + x + "," + y + ")";
        cell.append(label);
        heatmapCells.push({ x, y, cell });
      }
      grid.append(cell);
    }
  }
  predictionHeatmap.append(grid);
}

function renderPredictionHeatmap(prediction) {
  if (!prediction && predictionMarker.hidden) return;
  for (const { x, y, cell } of heatmapCells) {
    if (prediction) {
      const distance = Math.hypot(x - prediction.x, y - prediction.y);
      shadeHeatmapCell(cell, Math.max(0, 1 - distance / 2));
    } else {
      cell.style.removeProperty("--heatmap-strength");
      cell.classList.remove("is-light-cell");
    }
  }
  predictionMarker.hidden = !prediction;
  if (prediction) {
    predictionMarker.style.left = (prediction.y - 0.5) / 5 * 100 + "%";
    predictionMarker.style.top = (prediction.x - 0.5) / 5 * 100 + "%";
    reveal(predictionMarker, { distance: 0, scale: 0.78 });
  }
}

// 有效球機率低於此值時視為「極可能無效」，落點只當參考；介於兩者之間只提醒。
const UNLIKELY_VALID = 0.2;
const UNCERTAIN_VALID = 0.5;

function validityLevel(probability) {
  if (probability == null) return null;
  if (probability < UNLIKELY_VALID) return "unlikely";
  return probability < UNCERTAIN_VALID ? "uncertain" : "likely";
}

function renderPredictionValidity(probability) {
  const level = validityLevel(probability);
  const line = byId("prediction-validity");
  const rate = level ? `有效機率 ${Math.round(probability * 100)}%` : "";
  const notes = { unlikely: " · 極可能無效", uncertain: " · 可能無效", likely: "" };
  setText(line, level ? rate + notes[level] : "");
  line.hidden = !level;
  if (level) predictionResult.dataset.validity = level;
  else delete predictionResult.dataset.validity;
  setText(byId("prediction-label"), level === "unlikely" ? "落點估計（參考）" : "界內落點估計");
  predictionHeatmap.classList.toggle("is-unlikely", level === "unlikely");
}

// 這組參數實測過就列出實測落點；可信度取同類預測（測過／沒測過）在訓練資料上的命中率。
function renderPredictionEvidence(result) {
  const measured = byId("prediction-measured");
  const reliability = byId("prediction-reliability");
  const cells = result?.measured ?? [];
  const total = cells.reduce((sum, { balls }) => sum + balls, 0);
  setText(measured, total
    ? "已實測 " + total + " 球：" +
      cells.map(({ x, y, balls }) => formatLanding(x, y) + " ×" + balls).join("、")
    : "");
  measured.hidden = !total;

  const rate = result?.reliability;
  // 已實測的命中率量的是同一次連發的重現性；改天重測同一組參數，實測資料顯示會明顯較低。
  setText(reliability, rate
    ? (total ? "準確率（同一次連發）：" : "準確率：") + "同一格命中約 " + Math.round(rate.same_cell * 100) +
      "%、差一格以內約 " + Math.round(rate.within_one * 100) + "%，平均偏差 " +
      rate.mean_distance.toFixed(2) + " 格" + (total ? "；改天重測同一組參數，命中率通常較低" : "")
    : "");
  reliability.hidden = !rate;
}

function clearPrediction() {
  lastPrediction = null;
  renderPredictionHeatmap(null);
  renderPredictionValidity(null);
  renderPredictionEvidence(null);
  renderComparison();
}

predictionForm.addEventListener("input", () => {
  predictionRevision++;
  if (!predictionResult.dataset.state) return;
  delete predictionResult.dataset.state;
  clearPrediction();
  showStatus("prediction-status", "請按「預測落點」更新結果。");
});

// 改了數字就清掉先前的範圍錯誤提示
predictionForm.addEventListener("input", (event) => {
  if (event.target instanceof HTMLInputElement) event.target.setCustomValidity("");
});

// 在參數欄按 Enter 只跳到下一格（Shift+Enter 回上一格），最後一格再按 Enter 才移到「預測落點」按鈕；
// 數字不在範圍內（或空白、非整數）時卡在原格，提示正確範圍，填對才能往下
predictionForm.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.isComposing || !(event.target instanceof HTMLInputElement)) return;
  const inputs = [...predictionForm.querySelectorAll("input")];
  const index = inputs.indexOf(event.target);
  if (index < 0) return;
  event.preventDefault();
  const current = event.target;
  current.setCustomValidity("");
  if (!event.shiftKey && !current.checkValidity()) {
    current.setCustomValidity(`請輸入 ${current.min}–${current.max} 的整數`);
    current.reportValidity();
    current.select();
    return;
  }
  const next = inputs[index + (event.shiftKey ? -1 : 1)];
  if (next) {
    next.focus();
    next.select();
    return;
  }
  if (event.shiftKey) return;
  const button = byId("predict-button");
  if (!button.disabled) button.focus();
  else {
    inputs[0].focus();
    inputs[0].select();
  }
});

predictionForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!displayedRun || predicting) return;
  const payload = Object.fromEntries(new FormData(predictionForm));
  const revision = predictionRevision;
  predicting = true;
  clearPrediction();
  updateButtons();
  predictionResult.dataset.state = "pending";
  showStatus("prediction-status", "正在預測…");
  try {
    const result = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (revision !== predictionRevision) return;
    lastPrediction = result;
    predictionResult.dataset.state = "ready";
    showStatus("prediction-status", formatLanding(result.x.toFixed(2), result.y.toFixed(2)));
    renderPredictionValidity(result.valid_probability);
    renderPredictionEvidence(result);
    renderPredictionHeatmap(result);
    renderComparison();
  } catch (error) {
    if (revision !== predictionRevision) return;
    predictionResult.dataset.state = "error";
    showStatus("prediction-status", error.message, true);
  } finally {
    predicting = false;
    updateButtons();
  }
});

buildPredictionHeatmap();
updateMeasuredFields();
updateButtons();
if (!document.hidden) refreshJob();
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    if (!submitting) refreshJob();
    return;
  }
  clearTimeout(pollTimer);
});

const pageStart = byId("page-start");
const headerCollapseThreshold = byId("header-collapse-threshold");
const pageEnd = byId("page-end");
const pageEdges = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    if (entry.target === pageStart) {
      siteHeader.classList.toggle("is-scrolled", !entry.isIntersecting);
      if (entry.isIntersecting) siteHeader.classList.remove("is-compact");
    } else if (entry.target === headerCollapseThreshold) {
      if (!entry.isIntersecting) siteHeader.classList.add("is-compact");
    } else {
      document.body.classList.toggle("can-scroll-down", !entry.isIntersecting);
    }
  }
});
pageEdges.observe(pageStart);
pageEdges.observe(headerCollapseThreshold);
pageEdges.observe(pageEnd);

const safetyMosaic = document.getElementById("safety-mosaic");
const eventsEl = document.getElementById("events");
const platesEl = document.getElementById("plates");

for (let i = 1; i <= 8; i += 1) {
  const fig = document.createElement("figure");
  fig.innerHTML = `<img id="cam-${i}" alt="Camera ${i}" /><figcaption>CAM ${i}</figcaption>`;
  safetyMosaic.appendChild(fig);
}

function refreshFrames() {
  const stamp = Date.now();
  for (let i = 1; i <= 11; i += 1) {
    const img = document.getElementById(`cam-${i}`);
    if (img) img.src = `/api/cameras/cam_${i}/jpeg?t=${stamp}`;
  }
}

function fmtTime(ts) {
  if (!ts) return "—";
  const d = ts > 1e12 ? new Date(ts) : new Date(ts * 1000);
  if (Number.isNaN(d.getTime())) {
    const s = Math.max(0, ts);
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(Math.floor(s % 60)).padStart(2, "0");
    return `${mm}:${ss}`;
  }
  return d.toLocaleTimeString();
}

async function refreshState() {
  const res = await fetch("/api/state");
  const data = await res.json();
  document.getElementById("bus-id").textContent = data.bus_id;
  const backend = document.getElementById("backend");
  backend.textContent = data.backend.toUpperCase();
  backend.className = `pill ${data.backend}`;
  document.getElementById("clock").textContent = new Date().toLocaleTimeString();

  const sh = data.health.student_safety;
  const rh = data.health.edge_reviewing;
  const ah = data.health.alpr;
  document.getElementById("safety-stat").textContent =
    `${sh.frames} frm · ${sh.infer_ms.toFixed(1)} ms`;
  document.getElementById("review-stat").textContent = data.stop_arm.active
    ? `REVIEWING · ${data.stop_arm.violations} viol`
    : "IDLE / RECORDING";
  document.getElementById("review-stat").style.color = data.stop_arm.active
    ? "#e8a317"
    : "#6d7c8c";
  document.getElementById("alpr-stat").textContent =
    `${ah.frames} frm · ${data.plates.length} reads`;

  const review = document.getElementById("review");
  review.classList.toggle("flash", data.stop_arm.active);

  platesEl.innerHTML = data.plates
    .map(
      (p) =>
        `<li><span class="plate">${p.payload.plate}</span><span>${p.camera_id}</span></li>`
    )
    .join("") || `<li><span class="muted">waiting for a plate…</span></li>`;

  eventsEl.innerHTML = data.events
    .slice(0, 40)
    .map(
      (e) =>
        `<li>
          <span>${e.timestamp.toFixed(1)}s</span>
          <span class="sev-${e.severity}">${e.kind}</span>
          <span>${e.message}</span>
        </li>`
    )
    .join("");
}

async function trigger(scenario) {
  const btns = document.querySelectorAll("button");
  btns.forEach((b) => (b.disabled = true));
  await fetch("/api/stop-arm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario }),
  });
  setTimeout(() => btns.forEach((b) => (b.disabled = false)), 1200);
}

document.getElementById("btn-violation").onclick = () => trigger("violation");
document.getElementById("btn-clean").onclick = () => trigger("clean");

setInterval(refreshFrames, 250);
setInterval(refreshState, 400);
refreshFrames();
refreshState();

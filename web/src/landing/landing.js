/**
 * UI 1 — Luxury-Clinical Landing Page Controller (`web/src/landing/landing.js`).
 * Drives the 60fps HTML5 Canvas acoustic waveform, interactive clinical encounter preview,
 * Medicare vs Commercial divergence studio, and light/dark theme toggle.
 */

const SCENARIOS = {
  knee: {
    clock: "38:04",
    status: "Ambient Listening Active",
    energy: 0.72,
    lines: [
      { role: "Doctor", html: "How has your knee been feeling going down stairs this week?" },
      {
        role: "Patient",
        html: 'My <span class="hl-accept">right knee aches going down stairs</span> after standing all morning.',
      },
    ],
    code: "M25.561",
    label: "Pain in right knee",
    sub: "Linked directly to spoken symptom • Ready for 1-tap approval",
    chip: "91% Match",
    chipClass: "",
  },
  urdu: {
    clock: "14:22",
    status: "Bilingual Context Active",
    energy: 0.9,
    lines: [
      { role: "Doctor", html: "Any numbness or tingling down your leg?" },
      {
        role: "Patient",
        html: '<span class="hl-deny">Nahi, no numbness</span>, bas <span class="hl-accept">right ghutna dard</span>.',
      },
    ],
    code: "M25.561",
    label: "Pain in right knee",
    sub: 'Ruled-out "numbness" logged as pertinent negative • Right knee pain captured',
    chip: "Denial Filtered",
    chipClass: "amber",
  },
  correction: {
    clock: "21:08",
    status: "Self-Correction Resolved",
    energy: 0.84,
    lines: [
      {
        role: "Patient",
        html: 'My <span class="hl-deny">left shoulder</span>—sorry, I mean my <span class="hl-accept">right shoulder pinches overhead</span>.',
      },
    ],
    code: "M25.511",
    label: "Pain in right shoulder",
    sub: "Updated cleanly from left to right before appearing on screen",
    chip: "Left → Right",
    chipClass: "amber",
  },
};

let waveEnergy = 0.72;
let targetWaveEnergy = 0.72;

function startWaveformAnimation() {
  const canvas = document.getElementById("heroWaveformCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  let phase = 0;
  function draw() {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Precision oscilloscope center reticle
    const mid = h / 2;
    ctx.strokeStyle = "rgba(245, 242, 236, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    waveEnergy += (targetWaveEnergy - waveEnergy) * 0.06;
    phase += 0.05;

    // Secondary warm-bone harmonic ribbon
    ctx.strokeStyle = "rgba(245, 242, 236, 0.35)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let x = 0; x <= w; x += 4) {
      const norm = x / w;
      const env = Math.sin(norm * Math.PI);
      const y = mid + Math.sin(phase * 0.8 + norm * 14) * (h * 0.26) * env * waveEnergy;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Primary International Vermilion voice trace
    ctx.strokeStyle = "#E04F26";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let x = 0; x <= w; x += 3) {
      const norm = x / w;
      const env = Math.pow(Math.sin(norm * Math.PI), 1.3);
      const sig = Math.sin(phase * 1.35 + norm * 22) * 0.65 + Math.cos(phase * 2.1 - norm * 11) * 0.35;
      const y = mid + sig * (h * 0.38) * env * waveEnergy;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
}

function renderScenario(key) {
  const s = SCENARIOS[key] || SCENARIOS.knee;
  targetWaveEnergy = s.energy;

  const clk = document.getElementById("stageClock");
  const st = document.getElementById("stageStatusText");
  const tx = document.getElementById("stageTranscript");
  const card = document.getElementById("stageResultCard");

  if (clk) clk.textContent = s.clock;
  if (st) st.textContent = s.status;
  if (tx) {
    tx.innerHTML = s.lines
      .map(
        (l) => `
      <div class="stage-utt">
        <span class="stage-utt-role">${l.role}</span>
        ${l.html}
      </div>`,
      )
      .join("");
  }
  if (card) {
    card.style.opacity = "0.55";
    card.style.transform = "translateY(4px)";
    card.innerHTML = `
      <div>
        <div><span class="stage-result-code">${s.code}</span><strong>${s.label}</strong></div>
        <div class="stage-result-sub">${s.sub}</div>
      </div>
      <span class="stage-status-chip ${s.chipClass}">${s.chip}</span>
    `;
    requestAnimationFrame(() => {
      card.style.opacity = "1";
      card.style.transform = "translateY(0)";
    });
  }
}

function unitsForMinutes(m) {
  if (m < 8) return 0;
  return Math.floor(m / 15) + (m % 15 >= 8 ? 1 : 0);
}

function updateBillingStudio() {
  const m1 = Number(document.getElementById("range97110")?.value || 0);
  const m2 = Number(document.getElementById("range97140")?.value || 0);
  const m3 = Number(document.getElementById("range97116")?.value || 0);

  const v1 = document.getElementById("val97110");
  const v2 = document.getElementById("val97140");
  const v3 = document.getElementById("val97116");
  if (v1) v1.textContent = `${m1} min`;
  if (v2) v2.textContent = `${m2} min`;
  if (v3) v3.textContent = `${m3} min`;

  const entries = [
    { cpt: "97110", name: "Therapeutic Exercise", min: m1 },
    { cpt: "97140", name: "Manual Therapy", min: m2 },
    { cpt: "97116", name: "Gait Training", min: m3 },
  ].filter((e) => e.min > 0);

  const totalMin = entries.reduce((acc, e) => acc + e.min, 0);

  // CMS 8-Minute Rule
  const cmsTotalUnits = unitsForMinutes(totalMin);
  const cmsUnits = {};
  let allocated = 0;
  for (const e of entries) {
    cmsUnits[e.cpt] = Math.floor(e.min / 15);
    allocated += cmsUnits[e.cpt];
  }
  const remNeeded = Math.max(0, cmsTotalUnits - allocated);
  const remSorted = [...entries]
    .filter((e) => e.min % 15 > 0)
    .sort((a, b) => (b.min % 15) - (a.min % 15) || b.min - a.min || a.cpt.localeCompare(b.cpt));
  for (const item of remSorted.slice(0, remNeeded)) {
    cmsUnits[item.cpt] = (cmsUnits[item.cpt] || 0) + 1;
  }

  // AMA Midpoint Rule
  const amaUnits = {};
  let amaTotalUnits = 0;
  for (const e of entries) {
    const u = unitsForMinutes(e.min);
    amaUnits[e.cpt] = u;
    amaTotalUnits += u;
  }

  const cmsTotEl = document.getElementById("cmsTotalMin");
  const cmsBig = document.getElementById("cmsUnitsBig");
  const amaBig = document.getElementById("amaUnitsBig");
  const cmsList = document.getElementById("cmsBreakdown");
  const amaList = document.getElementById("amaBreakdown");

  if (cmsTotEl) cmsTotEl.textContent = `${totalMin}m total`;
  if (cmsBig) cmsBig.textContent = `${cmsTotalUnits} unit${cmsTotalUnits === 1 ? "" : "s"}`;
  if (amaBig) amaBig.textContent = `${amaTotalUnits} unit${amaTotalUnits === 1 ? "" : "s"}`;

  if (cmsList) {
    cmsList.innerHTML = entries
      .map(
        (e) => `
      <div class="payer-line">
        <span><strong class="mono">${e.cpt}</strong> &middot; ${e.min}m</span>
        <strong class="mono">${cmsUnits[e.cpt] || 0}u</strong>
      </div>`,
      )
      .join("");
  }

  if (amaList) {
    amaList.innerHTML = entries
      .map(
        (e) => `
      <div class="payer-line">
        <span><strong class="mono">${e.cpt}</strong> &middot; ${e.min}m</span>
        <strong class="mono">${amaUnits[e.cpt] || 0}u</strong>
      </div>`,
      )
      .join("");
  }
}

function initThemeToggle() {
  const btn = document.getElementById("themeToggleBtn");
  const root = document.documentElement;
  const saved = localStorage.getItem("anamnesis-theme");
  if (saved === "dark" || saved === "light") {
    root.setAttribute("data-theme", saved);
  }
  const sync = () => {
    if (btn) btn.textContent = root.getAttribute("data-theme") === "dark" ? "Light" : "Dark";
  };
  sync();
  btn?.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("anamnesis-theme", next);
    sync();
  });
}

document.querySelectorAll(".scenario-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll(".scenario-pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    renderScenario(pill.getAttribute("data-scenario") || "knee");
  });
});

["range97110", "range97140", "range97116"].forEach((id) => {
  document.getElementById(id)?.addEventListener("input", () => {
    document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
    updateBillingStudio();
  });
});

document.querySelectorAll(".preset-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");
    const r1 = document.getElementById("range97110");
    const r2 = document.getElementById("range97140");
    const r3 = document.getElementById("range97116");
    if (r1) r1.value = chip.getAttribute("data-m1") || "0";
    if (r2) r2.value = chip.getAttribute("data-m2") || "0";
    if (r3) r3.value = chip.getAttribute("data-m3") || "0";
    updateBillingStudio();
  });
});

initThemeToggle();
renderScenario("knee");
updateBillingStudio();
startWaveformAnimation();

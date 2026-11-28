/**
 * UI 1 — Interactive Flagship Landing Page Controller (`web/src/landing/landing.js`).
 * Drives the Live Kymograph Specimen, Medicare (CMS 8-Min) vs Commercial (AMA Midpoint)
 * Divergence Workbench, and Daylight / Obsidian theme switcher.
 */

const SCENARIOS = {
  knee: {
    clock: "38:00.0",
    holdStatus: "SETTLED • 1.24s",
    lines: [
      {
        role: "CLINICIAN",
        html: "How has your knee been feeling going down stairs this week?",
      },
      {
        role: "PATIENT",
        html: 'My <span class="span-affirmed">right knee aches going down stairs</span> after work.',
      },
    ],
    code: "M25.561",
    label: "Pain in right knee",
    badge: "RIGHT • 91% CALIBRATED",
    badgeClass: "tag-skobeloff",
    quote: '"right knee aches going down stairs"',
    metaLeft: "SAPBERT + PGVECTOR HNSW + RRF + INT8 RERANK",
    metaRight: "0 TRIGGER WORDS USED",
  },
  urdu: {
    clock: "14:22.4",
    holdStatus: "CONTRASTIVE SPLIT • 1.18s",
    lines: [
      {
        role: "CLINICIAN",
        html: "Any numbness or tingling down your leg?",
      },
      {
        role: "PATIENT",
        html: '<span class="span-denied">Nahi, no numbness</span>, bas <span class="span-affirmed">right ghutna dard</span>.',
      },
    ],
    code: "M25.561",
    label: "Pain in right knee",
    badge: "R20.2 SUPPRESSED • NEGATED",
    badgeClass: "tag-sarcoline",
    quote: '"bas right ghutna dard" (contrastive marker: bas)',
    metaLeft: "PENDING QUESTIONS + CLAUSE-AWARE CONTEXT",
    metaRight: "ROMAN-URDU HOMOPHONE GUARD",
  },
  correction: {
    clock: "21:08.8",
    holdStatus: "MORPHED IN HOLD • 1.38s",
    lines: [
      {
        role: "PATIENT",
        html: 'My <span class="span-denied">left shoulder</span>—sorry, I mean my <span class="span-affirmed">right shoulder pinches overhead</span>.',
      },
    ],
    code: "M25.511",
    label: "Pain in right shoulder",
    badge: "M25.512 → M25.511 MORPHED",
    badgeClass: "tag-glaucous",
    quote: '"right shoulder pinches overhead"',
    metaLeft: "CANCELLED M25.512 IN O(1) BEFORE DISPLAY",
    metaRight: "0 SCREEN RETRACTIONS",
  },
};

function renderScenario(key) {
  const s = SCENARIOS[key] || SCENARIOS.knee;
  const clockEl = document.getElementById("specClock");
  const holdEl = document.getElementById("specHoldStatus");
  const barEl = document.getElementById("specHoldBar");
  const dlgEl = document.getElementById("specDialogue");
  const cardEl = document.getElementById("specCard");

  if (clockEl) clockEl.textContent = s.clock;
  if (holdEl) holdEl.textContent = s.holdStatus;
  if (barEl) {
    barEl.style.width = "18%";
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        barEl.style.width = "100%";
      });
    });
  }

  if (dlgEl) {
    dlgEl.innerHTML = s.lines
      .map(
        (l) => `
      <div class="dialogue-line">
        <span class="speaker-label">${l.role}</span>
        <span>${l.html}</span>
      </div>`,
      )
      .join("");
  }

  if (cardEl) {
    cardEl.innerHTML = `
      <div class="specimen-card-head">
        <div>
          <span class="specimen-code">${s.code}</span>
          <strong style="margin-left:0.45rem;font-size:0.92rem;">${s.label}</strong>
        </div>
        <span class="tag ${s.badgeClass}">${s.badge}</span>
      </div>
      <div class="specimen-quote">Evidence span: ${s.quote}</div>
      <div class="specimen-footer-meta">
        <span>${s.metaLeft}</span>
        <span>${s.metaRight}</span>
      </div>
    `;
  }
}

function unitsForMinutes(m) {
  if (m < 8) return 0;
  return Math.floor(m / 15) + (m % 15 >= 8 ? 1 : 0);
}

function updateBillingWorkbench() {
  const m1 = Number(document.getElementById("range97110")?.value || 0);
  const m2 = Number(document.getElementById("range97140")?.value || 0);
  const m3 = Number(document.getElementById("range97116")?.value || 0);

  const v1 = document.getElementById("val97110");
  const v2 = document.getElementById("val97140");
  const v3 = document.getElementById("val97116");
  if (v1) v1.textContent = `${m1}m`;
  if (v2) v2.textContent = `${m2}m`;
  if (v3) v3.textContent = `${m3}m`;

  const entries = [
    { cpt: "97110", min: m1 },
    { cpt: "97140", min: m2 },
    { cpt: "97116", min: m3 },
  ].filter((e) => e.min > 0);

  const totalMin = entries.reduce((acc, e) => acc + e.min, 0);

  // CMS 8-Minute Total-Time Rule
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

  // AMA Per-Code Midpoint Rule
  const amaUnits = {};
  let amaTotalUnits = 0;
  for (const e of entries) {
    const u = unitsForMinutes(e.min);
    amaUnits[e.cpt] = u;
    amaTotalUnits += u;
  }

  const cmsTotMinEl = document.getElementById("cmsTotalMin");
  const cmsBigEl = document.getElementById("cmsUnitsBig");
  const amaBigEl = document.getElementById("amaUnitsBig");
  const cmsBody = document.getElementById("cmsTableBody");
  const amaBody = document.getElementById("amaTableBody");

  if (cmsTotMinEl) cmsTotMinEl.textContent = `${totalMin}m total`;
  if (cmsBigEl) cmsBigEl.textContent = `${cmsTotalUnits} unit${cmsTotalUnits === 1 ? "" : "s"}`;
  if (amaBigEl) amaBigEl.textContent = `${amaTotalUnits} unit${amaTotalUnits === 1 ? "" : "s"}`;

  if (cmsBody) {
    cmsBody.innerHTML = entries
      .map(
        (e) => `
      <tr>
        <td><strong>${e.cpt}</strong></td>
        <td>${e.min}m</td>
        <td>${e.min % 15}m</td>
        <td><strong>${cmsUnits[e.cpt] || 0}</strong></td>
      </tr>`,
      )
      .join("");
  }

  if (amaBody) {
    amaBody.innerHTML = entries
      .map(
        (e) => `
      <tr>
        <td><strong>${e.cpt}</strong></td>
        <td>${e.min}m</td>
        <td>${e.min >= 8 ? "YES" : "NO (<8m)"}</td>
        <td><strong>${amaUnits[e.cpt] || 0}</strong></td>
      </tr>`,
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
  const syncLabel = () => {
    if (!btn) return;
    btn.textContent = root.getAttribute("data-theme") === "dark" ? "Daylight Linen" : "Obsidian Mode";
  };
  syncLabel();
  btn?.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("anamnesis-theme", next);
    syncLabel();
  });
}

document.querySelectorAll(".spec-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".spec-tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    renderScenario(tab.getAttribute("data-scenario") || "knee");
  });
});

["range97110", "range97140", "range97116"].forEach((id) => {
  document.getElementById(id)?.addEventListener("input", updateBillingWorkbench);
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const r1 = document.getElementById("range97110");
    const r2 = document.getElementById("range97140");
    const r3 = document.getElementById("range97116");
    if (r1) r1.value = btn.getAttribute("data-m1") || "0";
    if (r2) r2.value = btn.getAttribute("data-m2") || "0";
    if (r3) r3.value = btn.getAttribute("data-m3") || "0";
    updateBillingWorkbench();
  });
});

initThemeToggle();
renderScenario("knee");
updateBillingWorkbench();

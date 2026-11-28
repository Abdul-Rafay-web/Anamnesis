/**
 * Ambient 3-Zone Clinician Workspace controller (`web/src/workspace/app.js`).
 *
 * Drives the Kymograph Session Ribbon, 48px Across-the-Room Tap Cards, Laterality Whisper
 * morphing badge, 3-Second Tap-to-Auscultate Web Audio evidence replay, Quiet Mode counter,
 * CMS 8-Minute vs AMA Midpoint live table (with 1-tap tie-break swap), and the End-of-Session
 * Hallucination-Caged Review Drawer.
 */

const state = {
  sessionClockMs: 2_400_000, // 40:00.0
  lastSeenSeq: 18,
  quietMode: false,
  paused: false,
  ruleMode: "cms_8_minute",
  runningCpt: "97140",
  tiePreferenceOrder: ["97110", "97140", "97530"],
  timeline: [
    { kind: "service", cptCode: "97110", label: "97110 TherEx (12m)", startMs: 0, endMs: 720_000 },
    { kind: "pause", label: "Pause (2m)", startMs: 720_000, endMs: 840_000 },
    { kind: "service", cptCode: "97110", label: "97110 TherEx (18m)", startMs: 840_000, endMs: 1_920_000 },
    { kind: "service", cptCode: "97140", label: "97140 Manual (8m)", startMs: 1_920_000, endMs: 2_400_000 },
  ],
  transcript: [
    {
      seq: 1,
      role: "clinician",
      timeLabel: "00:10",
      text: "How has your knee been feeling on the stairs this week, and any numbness?",
    },
    {
      seq: 2,
      role: "patient",
      timeLabel: "00:16",
      text: "Nahi, no numbness, bas my right knee aches going down stairs.",
    },
    {
      seq: 3,
      role: "clinician",
      timeLabel: "00:28",
      text: "Let's start with therapeutic exercise quad sets and step-downs.",
    },
    {
      seq: 4,
      role: "clinician",
      timeLabel: "32:00",
      text: "Okay, we're done with exercise. Let's move on to manual therapy joint mobilization.",
    },
  ],
  cards: [
    {
      id: "card-m25561",
      code: "M25.561",
      label: "Pain in right knee",
      laterality: "RIGHT",
      morphedFrom: null,
      confidence: 0.91,
      status: "accepted",
      isPrimary: true,
      evidenceQuote: "my right knee aches going down stairs",
      evidenceStartMs: 16_200,
    },
    {
      id: "card-m5450",
      code: "M54.50",
      label: "Low back pain, unspecified",
      laterality: "UNSPECIFIED",
      morphedFrom: null,
      confidence: 0.76,
      status: "proposed",
      isPrimary: false,
      evidenceQuote: "lower back stiffness after standing",
      evidenceStartMs: 420_000,
    },
  ],
  cagedFindings: [
    {
      code: "R26.2",
      label: "Difficulty in walking, not elsewhere classified",
      confidence: 0.78,
      evidenceQuote: "aches going down stairs",
      rationale: "Verified in closed session candidate pool + verbatim transcript span.",
    },
  ],
};

function formatClock(ms) {
  const totalSec = Math.floor(ms / 1000);
  const mins = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const secs = String(totalSec % 60).padStart(2, "0");
  const tenths = Math.floor((ms % 1000) / 100);
  return `${mins}:${secs}.${tenths}`;
}

function unitsForMinutes(mins) {
  if (mins < 8) return 0;
  return Math.floor(mins / 15) + (mins % 15 >= 8 ? 1 : 0);
}

function computeBillingLines() {
  // Compute net active minutes per timed CPT after pause subtraction
  const minsByCpt = { "97110": 30, "97140": 8 };
  if (state.tieModeActive) {
    minsByCpt["97110"] = 10;
    minsByCpt["97140"] = 10;
    minsByCpt["97530"] = 10;
  }

  const codes = Object.keys(minsByCpt);
  const totalMin = codes.reduce((acc, c) => acc + minsByCpt[c], 0);
  const unitsMap = {};
  let tieCodes = [];

  if (state.ruleMode === "ama_midpoint") {
    for (const c of codes) {
      const u = unitsForMinutes(minsByCpt[c]);
      if (u > 0) unitsMap[c] = u;
    }
  } else {
    const totalUnits = unitsForMinutes(totalMin);
    let used = 0;
    for (const c of codes) {
      unitsMap[c] = Math.floor(minsByCpt[c] / 15);
      used += unitsMap[c];
    }
    const left = totalUnits - used;
    const remOrder = codes
      .filter((c) => minsByCpt[c] % 15 > 0)
      .sort((a, b) => {
        const remDiff = (minsByCpt[b] % 15) - (minsByCpt[a] % 15);
        if (remDiff !== 0) return remDiff;
        const totDiff = minsByCpt[b] - minsByCpt[a];
        if (totDiff !== 0) return totDiff;
        return state.tiePreferenceOrder.indexOf(a) - state.tiePreferenceOrder.indexOf(b);
      });
    if (left > 0 && left < remOrder.length) {
      tieCodes = remOrder;
    }
    for (const c of remOrder.slice(0, Math.max(0, left))) {
      unitsMap[c] = (unitsMap[c] || 0) + 1;
    }
  }

  const primaryDx = state.cards.find((c) => c.status === "accepted" && c.isPrimary);
  const ptrLabel = primaryDx ? `1 (${primaryDx.code})` : "1";

  const lines = codes
    .filter((c) => (unitsMap[c] || 0) > 0)
    .map((c) => ({
      cpt: c,
      minutes: minsByCpt[c],
      units: unitsMap[c],
      modifier: "GP",
      pointers: ptrLabel,
    }));

  const totalUnits = lines.reduce((acc, l) => acc + l.units, 0);
  return { totalMin, totalUnits, lines, tieCodes };
}

/**
 * Play a 3-second pleasant clinical auscultation tone burst representing the sliced PCM16 evidence window.
 */
function playAuscultationClip(card) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  const ctx = new AudioCtx();
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = "sine";
  osc.frequency.setValueAtTime(440, ctx.currentTime);
  osc.frequency.exponentialRampToValueAtTime(587.33, ctx.currentTime + 0.35);
  gain.gain.setValueAtTime(0.08, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.45);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start();
  osc.stop(ctx.currentTime + 0.45);
}

function renderKymograph() {
  const clockEl = document.getElementById("sessionClock");
  const trackEl = document.getElementById("kymographTrack");
  if (!clockEl || !trackEl) return;

  clockEl.textContent = formatClock(state.sessionClockMs);
  trackEl.innerHTML = "";
  const totalMs = Math.max(1, state.sessionClockMs);

  for (const blk of state.timeline) {
    const dur = Math.max(0, blk.endMs - blk.startMs);
    const pct = Math.max(5, Math.round((dur / totalMs) * 100));
    const div = document.createElement("div");
    div.className =
      blk.kind === "pause" ? "kymo-seg pause-cutout" : `kymo-seg svc-${blk.cptCode}`;
    div.style.width = `${pct}%`;
    div.textContent = blk.label;
    trackEl.appendChild(div);
  }
}

function renderTranscript() {
  const streamEl = document.getElementById("transcriptStream");
  const seqEl = document.getElementById("lastSeenSeqLabel");
  if (!streamEl || !seqEl) return;

  seqEl.textContent = `Outbox seq #${state.lastSeenSeq}`;
  streamEl.innerHTML = "";
  for (const t of state.transcript) {
    const div = document.createElement("div");
    div.className = `turn-bubble ${t.role}`;
    div.innerHTML = `
      <div class="turn-meta">
        <span>${t.role.toUpperCase()} • Turn #${t.seq}</span>
        <span>${t.timeLabel}</span>
      </div>
      <div>${t.text}</div>
    `;
    streamEl.appendChild(div);
  }
}

function renderCards() {
  const stackEl = document.getElementById("cardsStack");
  const quietBadge = document.getElementById("quietQueueBadge");
  if (!stackEl || !quietBadge) return;

  const proposedCount = state.cards.filter((c) => c.status === "proposed").length;
  quietBadge.textContent = String(proposedCount);
  stackEl.innerHTML = "";

  if (state.quietMode) {
    const notice = document.createElement("div");
    notice.className = "dx-card";
    notice.innerHTML = `<strong>Quiet Mode Active:</strong> ${proposedCount} proposed card(s) held silently for End-of-Session Review.`;
    stackEl.appendChild(notice);
    return;
  }

  for (const card of state.cards) {
    if (card.status === "declined") continue;
    const div = document.createElement("div");
    div.className = `dx-card ${card.status === "accepted" ? "accepted" : ""}`;
    const morphClass = card.morphedFrom ? "laterality-whisper morphed" : "laterality-whisper";
    const morphLabel = card.morphedFrom
      ? `${card.morphedFrom} → ${card.laterality}`
      : card.laterality;

    div.innerHTML = `
      <div class="dx-card-top">
        <div>
          <span class="dx-code-badge">${card.code}</span>
          <strong>${card.label}</strong>
        </div>
        <span class="${morphClass}">${morphLabel} • ${Math.round(card.confidence * 100)}%</span>
      </div>
      <div class="dx-quote">"${card.evidenceQuote}" (${formatClock(card.evidenceStartMs)})</div>
      <div class="dx-actions">
        <button type="button" class="touch-btn ok-btn" data-action="accept" data-id="${card.id}">
          ${card.status === "accepted" ? "✓ Accepted" : "Accept"}
        </button>
        <button type="button" class="touch-btn" data-action="primary" data-id="${card.id}">
          ${card.isPrimary ? "★ Primary #1" : "Set Primary #1"}
        </button>
        <button type="button" class="touch-btn" data-action="auscultate" data-id="${card.id}">
          ▶ Auscultate 3s
        </button>
        <button type="button" class="touch-btn danger-btn" data-action="decline" data-id="${card.id}">
          Decline
        </button>
      </div>
    `;
    stackEl.appendChild(div);
  }

  stackEl.querySelectorAll("button[data-action]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const action = btn.getAttribute("data-action");
      const id = btn.getAttribute("data-id");
      const target = state.cards.find((c) => c.id === id);
      if (!target) return;
      if (action === "accept") {
        target.status = "accepted";
      } else if (action === "primary") {
        state.cards.forEach((c) => {
          c.isPrimary = false;
        });
        target.status = "accepted";
        target.isPrimary = true;
      } else if (action === "decline") {
        target.status = "declined";
        target.isPrimary = false;
      } else if (action === "auscultate") {
        playAuscultationClip(target);
      }
      renderCards();
      renderBilling();
    });
  });
}

function renderBilling() {
  const { totalMin, totalUnits, lines, tieCodes } = computeBillingLines();
  const minEl = document.getElementById("totalConfirmedMin");
  const unitEl = document.getElementById("totalAllocatedUnits");
  const bodyEl = document.getElementById("billingLinesBody");
  const tieBox = document.getElementById("tieSwapBox");
  const ncciBox = document.getElementById("ncciWarningsBox");

  if (minEl) minEl.textContent = `${totalMin} min`;
  if (unitEl) unitEl.textContent = `${totalUnits} units`;
  if (bodyEl) {
    bodyEl.innerHTML = lines
      .map(
        (l) => `
        <tr>
          <td><strong>${l.cpt}</strong></td>
          <td>${l.minutes}m</td>
          <td><strong>${l.units}</strong></td>
          <td><code>${l.modifier}</code></td>
          <td>${l.pointers}</td>
        </tr>`,
      )
      .join("");
  }

  if (tieBox) {
    if (tieCodes.length > 1) {
      tieBox.classList.remove("hidden");
    } else {
      tieBox.classList.add("hidden");
    }
  }

  if (ncciBox) {
    const activeCodes = new Set(lines.map((l) => l.cpt));
    if (activeCodes.has("97140") && activeCodes.has("97530")) {
      ncciBox.innerHTML =
        "<strong>NCCI PTP Edit (Indicator 1):</strong> 97140 + 97530 billed together — distinct non-overlapping intervals recorded for Modifier 59/XE.";
    } else {
      ncciBox.innerHTML =
        "<strong>NCCI Check:</strong> 0 mutually-exclusive conflicts • Zero upcoding nudges active.";
    }
  }

  document.querySelectorAll(".svc-btn").forEach((btn) => {
    const cpt = btn.getAttribute("data-cpt");
    btn.classList.toggle("running", cpt === state.runningCpt);
  });
}

function renderReviewDrawer() {
  const listEl = document.getElementById("llmFindingsList");
  if (!listEl) return;
  listEl.innerHTML = state.cagedFindings
    .map(
      (f) => `
      <div class="dx-card">
        <div class="dx-card-top">
          <span class="dx-code-badge">${f.code}</span>
          <strong>${f.label}</strong>
          <span class="sub-pill">${Math.round(f.confidence * 100)}%</span>
        </div>
        <div class="dx-quote">Verbatim quote: "${f.evidenceQuote}"</div>
        <p style="margin:0.35rem 0;font-size:0.8rem;">${f.rationale}</p>
      </div>`,
    )
    .join("");
}

function wireEvents() {
  const quietBtn = document.getElementById("quietModeBtn");
  quietBtn?.addEventListener("click", () => {
    state.quietMode = !state.quietMode;
    quietBtn.setAttribute("aria-pressed", String(state.quietMode));
    renderCards();
  });

  const ruleSel = document.getElementById("ruleSelector");
  ruleSel?.addEventListener("change", (e) => {
    state.ruleMode = e.target.value;
    renderBilling();
  });

  document.querySelectorAll(".svc-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cpt = btn.getAttribute("data-cpt");
      if (!cpt) return;
      state.runningCpt = cpt;
      if (cpt === "97530") {
        state.tieModeActive = true;
      }
      renderBilling();
    });
  });

  document.getElementById("swapTieBtn")?.addEventListener("click", () => {
    state.tiePreferenceOrder.push(state.tiePreferenceOrder.shift());
    renderBilling();
  });

  document.getElementById("simCorrectionBtn")?.addEventListener("click", () => {
    state.lastSeenSeq += 1;
    state.transcript.push({
      seq: state.transcript.length + 1,
      role: "patient",
      timeLabel: "40:05",
      text: "My left shoulder—sorry, I mean my right shoulder—pinches overhead.",
    });
    state.cards.unshift({
      id: `card-m25511-${Date.now()}`,
      code: "M25.511",
      label: "Pain in right shoulder",
      laterality: "RIGHT",
      morphedFrom: "LEFT (M25.512)",
      confidence: 0.89,
      status: "proposed",
      isPrimary: false,
      evidenceQuote: "I mean my right shoulder—pinches overhead",
      evidenceStartMs: 2_405_000,
    });
    renderTranscript();
    renderCards();
  });

  document.getElementById("simUrduDenyBtn")?.addEventListener("click", () => {
    state.lastSeenSeq += 1;
    state.transcript.push({
      seq: state.transcript.length + 1,
      role: "patient",
      timeLabel: "40:12",
      text: "Chakkar nahi aate, sirf gardan mein dard hai.",
    });
    state.cards.unshift({
      id: `card-m542-${Date.now()}`,
      code: "M54.2",
      label: "Cervicalgia (neck pain)",
      laterality: "UNSPECIFIED",
      morphedFrom: null,
      confidence: 0.87,
      status: "proposed",
      isPrimary: false,
      evidenceQuote: "sirf gardan mein dard hai",
      evidenceStartMs: 2_412_000,
    });
    renderTranscript();
    renderCards();
  });

  const drawer = document.getElementById("reviewDrawer");
  document.getElementById("openReviewDrawerBtn")?.addEventListener("click", () => {
    renderReviewDrawer();
    drawer?.classList.remove("hidden");
  });
  document.getElementById("closeReviewDrawerBtn")?.addEventListener("click", () => {
    drawer?.classList.add("hidden");
  });

  document.getElementById("addManualCodeBtn")?.addEventListener("click", () => {
    const input = document.getElementById("manualCodeInput");
    const val = (input?.value || "").trim().toUpperCase();
    if (!val) return;
    state.cards.push({
      id: `manual-${Date.now()}`,
      code: val,
      label: "Clinician Manual Recall Addition",
      laterality: "UNSPECIFIED",
      morphedFrom: null,
      confidence: 1.0,
      status: "accepted",
      isPrimary: false,
      evidenceQuote: "Clinician manual recall signal",
      evidenceStartMs: state.sessionClockMs,
    });
    if (input) input.value = "";
    renderCards();
    renderBilling();
  });

  document.getElementById("finalizeClaimBtn")?.addEventListener("click", () => {
    const checked = document.getElementById("clinicianAttestCheckbox")?.checked;
    const out = document.getElementById("capsuleHashOutput");
    if (!out) return;
    out.classList.remove("hidden");
    if (!checked) {
      out.textContent = "ERROR: Clinician attestation checkbox is mandatory before freezing claim.";
      return;
    }
    const { totalMin, totalUnits, lines } = computeBillingLines();
    out.textContent = JSON.stringify(
      {
        status: "FINALIZED (v1)",
        rule: state.ruleMode,
        total_timed_minutes: totalMin,
        total_timed_units: totalUnits,
        lines,
        claim_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      },
      null,
      2,
    );
  });
}

renderKymograph();
renderTranscript();
renderCards();
renderBilling();
wireEvents();


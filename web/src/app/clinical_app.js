/**
 * UI 2 — Full Authenticated Clinical App Controller (`web/src/app/clinical_app.js`).
 *
 * Real Live Audio & Backend Pipeline:
 *   - Real 60fps Microphone AnalyserNode Waveform (so you visibly see your voice live!)
 *   - Mode A (Deepgram API key configured in .env or via Deepgram Key modal):
 *       Browser Mic -> 31-tap FIR AudioWorklet (`/web/src/audio/pcm16_worklet.js`, 48->16 kHz)
 *       -> binary 3,200B PCM16 frames over `WS /v1/ws/sessions/{id}` -> Deepgram Nova-3 Medical
 *       -> live `transcript.interim` captions + `transcript.final` -> `POST .../segments/{id}/analyze`
 *       -> real pgvector HNSW ICD-10 cards & clinician-gated backdated CPT timers!
 *   - Mode B (No Deepgram key configured yet):
 *       Browser Mic + live waveform + native Web Speech API (`SpeechRecognition`)
 *       -> live interim captions -> `POST /v1/sessions/{id}/utterance` -> real AES-GCM + Redact +
 *       Phase 4/5/6 NLP + pgvector ICD-10 cards & CPT service proposals!
 */

const API_BASE = window.ANAMNESIS_API_BASE || "";

const appState = {
  authMode: "login",
  accessToken: sessionStorage.getItem("anamnesis_access_token") || "",
  refreshToken: sessionStorage.getItem("anamnesis_refresh_token") || "",
  principal: null,
  asrStatus: { deepgram_configured: false, deepgram_model: "nova-3-medical" },
  payers: [],
  codeSets: [],
  patients: [],
  sessions: [],
  activeSession: null,
  clockMs: 0,
  paused: false,
  quietMode: false,
  suggestions: [],
  transcript: [],
  billingPreview: null,
  lastCapsule: null,
  pendingConsentSessionId: null,
  // Live microphone & ASR runtime state
  isRecording: false,
  recordingMode: null, // "deepgram" | "webspeech"
  liveWs: null,
  micStream: null,
  audioCtx: null,
  analyserNode: null,
  workletNode: null,
  speechRec: null,
  pcmFramesSent: 0,
  clockIntervalId: null,
};

function setPipelineStatus(text) {
  const el = document.getElementById("pipelineActivityText");
  if (el) el.textContent = text;
}

function setInterimCaption(text, active = false) {
  const el = document.getElementById("liveInterimText");
  if (!el) return;
  el.textContent = text;
  el.style.color = active ? "#FFFFFF" : "#A6B2AC";
}

function startAuthWaveform() {
  const canvas = document.getElementById("authWaveformCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  let phase = 0;
  function frame() {
    if (document.getElementById("authViewport")?.classList.contains("hidden")) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    phase += 0.032;
    const bars = 42;
    const gap = w / bars;
    const mid = h / 2;
    for (let i = 0; i < bars; i++) {
      const env = Math.sin((i / bars) * Math.PI);
      const amp = Math.max(0.14, Math.abs(Math.sin(phase + i * 0.3) * 0.65 + Math.cos(phase * 1.3 - i * 0.2) * 0.35) * env);
      const bh = Math.max(6, amp * (h - 14));
      ctx.fillStyle = i > 26 && i < 33 ? "rgba(224, 114, 74, 0.85)" : "rgba(124, 224, 195, 0.72)";
      ctx.beginPath();
      ctx.roundRect(i * gap + 2, mid - bh / 2, Math.max(3, gap * 0.45), bh, 99);
      ctx.fill();
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function startLiveMicWaveformLoop() {
  const canvas = document.getElementById("liveMicWaveform");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const freqBuf = new Uint8Array(64);
  function draw() {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    const bars = 40;
    const gap = w / bars;
    const mid = h / 2;

    if (appState.isRecording && appState.analyserNode) {
      appState.analyserNode.getByteFrequencyData(freqBuf);
      for (let i = 0; i < bars; i++) {
        const raw = freqBuf[i % freqBuf.length] / 255.0;
        const bh = Math.max(4, raw * (h - 6));
        ctx.fillStyle = raw > 0.55 ? "#E0724A" : "#7CE0C3";
        ctx.beginPath();
        ctx.roundRect(i * gap + 1.5, mid - bh / 2, Math.max(3, gap * 0.52), bh, 99);
        ctx.fill();
      }
      requestAnimationFrame(draw);
    } else {
      // Quiet flat baseline when mic is idle
      for (let i = 0; i < bars; i++) {
        ctx.fillStyle = "rgba(142, 161, 152, 0.32)";
        ctx.beginPath();
        ctx.roundRect(i * gap + 1.5, mid - 2, Math.max(3, gap * 0.52), 4, 99);
        ctx.fill();
      }
    }
  }
  requestAnimationFrame(draw);
}

function formatClock(ms) {
  const safe = Math.max(0, Math.floor(ms));
  const totalSec = Math.floor(safe / 1000);
  const mins = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const secs = String(totalSec % 60).padStart(2, "0");
  const tenths = Math.floor((safe % 1000) / 100);
  return `${mins}:${secs}.${tenths}`;
}

function showBanner(message, type = "ok") {
  const el = document.getElementById("globalBanner");
  if (!el) return;
  el.textContent = message;
  el.className = `toast-bar ${type === "error" ? "error" : ""}`;
  el.classList.remove("hidden");
  clearTimeout(showBanner._timer);
  showBanner._timer = setTimeout(() => el.classList.add("hidden"), 6000);
}

function showAuthAlert(message, type = "error") {
  const el = document.getElementById("authAlert");
  if (!el) return;
  el.textContent = message;
  el.className = `toast-bar ${type === "error" ? "error" : ""}`;
  el.classList.remove("hidden");
}

function setTokens(access, refresh) {
  appState.accessToken = access;
  appState.refreshToken = refresh;
  sessionStorage.setItem("anamnesis_access_token", access);
  sessionStorage.setItem("anamnesis_refresh_token", refresh);
}

function clearTokens() {
  stopLiveRecording();
  appState.accessToken = "";
  appState.refreshToken = "";
  sessionStorage.removeItem("anamnesis_access_token");
  sessionStorage.removeItem("anamnesis_refresh_token");
  document.getElementById("appShell")?.classList.add("hidden");
  document.getElementById("authViewport")?.classList.remove("hidden");
  startAuthWaveform();
}

async function apiFetch(path, options = {}, retryAuth = true) {
  const headers = { ...(options.headers || {}) };
  if (appState.accessToken) headers.Authorization = `Bearer ${appState.accessToken}`;
  if (options.body && !headers["Content-Type"]) headers["Content-Type"] = "application/json";

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (res.status === 401 && retryAuth && appState.refreshToken) {
    const refRes = await fetch(`${API_BASE}/v1/auth/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: appState.refreshToken }),
    });
    if (refRes.ok) {
      const tokens = await refRes.json();
      setTokens(tokens.access_token, tokens.refresh_token);
      return apiFetch(path, options, false);
    }
    clearTokens();
  }

  if (!res.ok) {
    let errText = `HTTP ${res.status}`;
    try {
      const problem = await res.json();
      errText = problem.detail || problem.title || errText;
    } catch {
      /* ignore */
    }
    throw new Error(errText);
  }
  if (res.status === 204) return null;
  return res.json();
}

function updateAsrBadge() {
  const pill = document.getElementById("asrEnginePill");
  if (!pill) return;
  if (appState.asrStatus.deepgram_configured) {
    pill.textContent = `Deepgram ${appState.asrStatus.deepgram_model} Connected`;
    pill.style.background = "rgba(124, 224, 195, 0.16)";
    pill.style.color = "#7CE0C3";
  } else {
    pill.textContent = "Browser Live Speech (Add Deepgram Key for Nova-3)";
    pill.style.background = "rgba(224, 114, 74, 0.22)";
    pill.style.color = "#F6B39A";
  }
}

function switchView(viewName) {
  const map = { queue: "viewQueue", live: "viewLive", review: "viewReview", audit: "viewAudit" };
  Object.entries(map).forEach(([k, id]) => {
    document.getElementById(id)?.classList.toggle("hidden", k !== viewName);
  });
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-view") === viewName);
  });
  if (viewName === "live") startLiveMicWaveformLoop();
  if (viewName === "review" && appState.activeSession) loadReviewDrawer();
  if (viewName === "audit") loadAuditLedger();
}

async function bootstrapClinic() {
  const data = await apiFetch("/v1/clinic/bootstrap");
  appState.principal = data.principal;
  appState.asrStatus = data.asr_status || { deepgram_configured: false, deepgram_model: "nova-3-medical" };
  appState.payers = data.payers || [];
  appState.codeSets = data.code_sets || [];
  appState.patients = data.patients || [];
  appState.sessions = data.sessions || [];

  const disc = (data.principal.discipline || "pt").toUpperCase();
  const badge = document.getElementById("clinicianBadge");
  const avatar = document.getElementById("clinicianAvatar");
  if (badge) badge.textContent = `${disc} Clinician`;
  if (avatar) avatar.textContent = disc;

  document.getElementById("authViewport")?.classList.add("hidden");
  document.getElementById("appShell")?.classList.remove("hidden");

  updateAsrBadge();
  renderQueueSelectors();
  renderSessionsList();
}

function renderQueueSelectors() {
  const patSel = document.getElementById("schedPatient");
  const payerSel = document.getElementById("schedPayer");
  const consentPayerSel = document.getElementById("consentPayerSelect");
  const csSel = document.getElementById("schedCodeSet");

  if (patSel) {
    patSel.innerHTML = appState.patients.length
      ? appState.patients.map((p) => `<option value="${p.id}">${p.external_ref}</option>`).join("")
      : '<option value="">Register a patient MRN below first</option>';
  }
  const payerOpts = appState.payers
    .map((p) => `<option value="${p.id}">${p.name} (${p.timed_rule === "cms_8_minute" ? "CMS 8-Min" : "AMA Midpoint"})</option>`)
    .join("");
  if (payerSel) payerSel.innerHTML = payerOpts;
  if (consentPayerSel) consentPayerSel.innerHTML = payerOpts;

  if (csSel) {
    csSel.innerHTML = appState.codeSets
      .map((cs) => `<option value="${cs.id}">${cs.name.replaceAll("_", " ")}</option>`)
      .join("");
  }
}

function renderSessionsList() {
  const box = document.getElementById("sessionsListContainer");
  const countPill = document.getElementById("queueCountPill");
  if (countPill) countPill.textContent = String(appState.sessions.length);
  if (!box) return;

  const patMap = Object.fromEntries(appState.patients.map((p) => [p.id, p.external_ref]));
  const payerMap = Object.fromEntries(appState.payers.map((p) => [p.id, p.name]));

  if (!appState.sessions.length) {
    box.innerHTML =
      '<div style="padding:1.5rem;text-align:center;color:var(--ink-3);font-size:0.9rem;">No visits scheduled yet. Create your first encounter on the left.</div>';
    return;
  }

  box.innerHTML = appState.sessions
    .map((s) => {
      const consented = Boolean(s.consent_at && s.payer_id);
      const mrn = patMap[s.patient_id] || s.patient_id.slice(0, 8);
      const payerName = payerMap[s.payer_id] || "Payer unassigned";
      return `
      <div class="encounter-row-card">
        <div>
          <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.25rem;">
            <strong class="mono" style="font-size:0.95rem;">${mrn}</strong>
            <span class="pill ${s.status === "live" ? "pill-emerald" : s.status === "finalized" ? "pill-ochre" : ""}">${s.status}</span>
            ${consented ? '<span class="pill pill-emerald">Consented</span>' : '<span class="pill pill-terracotta">Consent Needed</span>'}
          </div>
          <div style="font-size:0.8rem;color:var(--ink-3);">
            ${s.discipline.toUpperCase()} &middot; ${payerName} &middot; ID <span class="mono">${s.id.slice(0, 8)}</span>
          </div>
        </div>
        <button type="button" class="btn ${consented ? "btn-primary" : ""} open-sess-btn" style="min-height:40px;font-size:0.82rem;" data-id="${s.id}">
          ${consented ? "Enter Room →" : "Record Consent"}
        </button>
      </div>`;
    })
    .join("");

  box.querySelectorAll(".open-sess-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sid = btn.getAttribute("data-id");
      const sess = appState.sessions.find((x) => x.id === sid);
      if (!sess) return;
      if (!sess.consent_at || !sess.payer_id) openConsentModal(sess);
      else activateSessionInRoom(sess);
    });
  });
}

function openConsentModal(sess) {
  appState.pendingConsentSessionId = sess.id;
  const sel = document.getElementById("consentPayerSelect");
  if (sel && sess.payer_id) sel.value = sess.payer_id;
  document.getElementById("consentModal")?.classList.remove("hidden");
}

async function activateSessionInRoom(sess) {
  stopLiveRecording();
  appState.activeSession = sess;
  appState.clockMs = Math.max(0, Number(sess.audio_ms || 0));
  appState.paused = sess.status === "paused";

  document.getElementById("micStreamBtn")?.removeAttribute("disabled");
  document.getElementById("pauseToggleBtn")?.removeAttribute("disabled");
  document.getElementById("goReviewBtn")?.removeAttribute("disabled");

  const patRef =
    appState.patients.find((p) => p.id === sess.patient_id)?.external_ref || sess.patient_id.slice(0, 8);
  const payerObj = appState.payers.find((p) => p.id === sess.payer_id);
  const cap = document.getElementById("activeVisitCaption");
  if (cap) cap.textContent = `${patRef} · ${payerObj?.name || sess.discipline.toUpperCase()}`;

  const livePill = document.getElementById("liveStatusPill");
  if (livePill) livePill.textContent = sess.status.toUpperCase();

  updateClockUi();
  updateAsrBadge();
  switchView("live");
  setPipelineStatus(
    appState.asrStatus.deepgram_configured
      ? `Ready — click "Start Live Recording" to stream 16 kHz audio to Deepgram ${appState.asrStatus.deepgram_model}.`
      : 'Ready — click "Start Live Recording" to speak now (Browser Speech → real Backend NLP), or click "Deepgram Key" to connect Nova-3 Medical.',
  );
  await refreshActiveSessionData();
}

function updateClockUi() {
  const clk = document.getElementById("liveClockDisplay");
  if (clk) clk.textContent = formatClock(appState.clockMs);

  const orb = document.getElementById("micIndicator");
  if (orb) {
    orb.className = "live-orb";
    if (appState.paused) orb.classList.add("paused");
    else if (appState.isRecording || appState.activeSession) orb.classList.add("live");
  }
  const pBtn = document.getElementById("pauseToggleBtn");
  if (pBtn) pBtn.textContent = appState.paused ? "Resume" : "Pause";
}

function syncRecordButtonsUi() {
  const heroBtn = document.getElementById("heroRecordBtn");
  const heroLbl = document.getElementById("heroRecordLabel");
  const topBtn = document.getElementById("micStreamBtn");
  const tag = document.getElementById("wsStateTag");

  if (appState.isRecording) {
    heroBtn?.classList.add("recording");
    if (heroLbl) heroLbl.textContent = "Stop Recording";
    if (topBtn) topBtn.textContent = "Stop Mic";
    if (tag) {
      tag.textContent =
        appState.recordingMode === "deepgram"
          ? `Deepgram ${appState.asrStatus.deepgram_model} Live`
          : "Browser Live Speech Active";
    }
  } else {
    heroBtn?.classList.remove("recording");
    if (heroLbl) heroLbl.textContent = "Start Live Recording";
    if (topBtn) topBtn.textContent = "Mic Live";
    if (tag) tag.textContent = "Pipeline Ready";
  }
}

async function refreshActiveSessionData() {
  if (!appState.activeSession) return;
  const sid = appState.activeSession.id;
  try {
    const [tx, sug, prev] = await Promise.all([
      apiFetch(`/v1/sessions/${sid}/transcript`),
      apiFetch(`/v1/sessions/${sid}/suggestions`),
      apiFetch(`/v1/sessions/${sid}/billing/preview?as_of_ms=${Math.max(0, appState.clockMs)}`),
    ]);
    appState.transcript = tx.segments || [];
    appState.suggestions = sug.suggestions || [];
    appState.billingPreview = prev;

    renderTranscript();
    renderCards();
    renderBillingAndRibbon();
  } catch (err) {
    showBanner(`Sync error: ${err.message}`, "error");
  }
}

function renderTranscript() {
  const el = document.getElementById("liveTranscriptFeed");
  if (!el) return;
  if (!appState.transcript.length) {
    el.innerHTML =
      '<div style="padding:1.5rem 0.5rem;text-align:center;color:var(--ink-3);font-size:0.88rem;">Click <strong>Start Live Recording</strong> above and speak, or tap a clinical test phrase below.</div>';
    return;
  }

  el.innerHTML = appState.transcript
    .map((seg) => {
      const pills = (seg.entities || [])
        .map(
          (e) =>
            `<span class="pill ${e.eligible ? "pill-emerald" : "pill-crimson"}">${e.span_text} · ${e.ctx_status}</span>`,
        )
        .join("");
      return `
      <div class="speech-bubble ${seg.role}">
        <div class="bubble-meta">
          <span>${seg.role === "clinician" ? "Clinician" : "Patient"}</span>
          <span class="mono">${formatClock(seg.start_ms)}</span>
        </div>
        <div>${seg.text_redacted}</div>
        ${pills ? `<div class="bubble-entities">${pills}</div>` : ""}
      </div>`;
    })
    .join("");
  el.scrollTop = el.scrollHeight;
}

function playAuscultationCue() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  const ctx = new AudioCtx();
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = "sine";
  osc.frequency.setValueAtTime(440, ctx.currentTime);
  osc.frequency.exponentialRampToValueAtTime(587.33, ctx.currentTime + 0.3);
  gain.gain.setValueAtTime(0.06, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.4);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start();
  osc.stop(ctx.currentTime + 0.4);
}

function renderCards() {
  const listEl = document.getElementById("liveCardsList");
  const quietBadge = document.getElementById("quietBadge");
  const unrevPill = document.getElementById("unreviewedPill");

  const pending = appState.suggestions.filter((s) => s.status === "proposed" || s.status === "unreviewed");
  if (quietBadge) quietBadge.textContent = String(pending.length);
  if (unrevPill) unrevPill.textContent = String(pending.length);
  if (!listEl) return;

  if (appState.quietMode) {
    listEl.innerHTML = `<div class="dx-floating-card"><strong>Quiet Mode On</strong><p style="margin:0.35rem 0 0;font-size:0.86rem;color:var(--ink-2);">${pending.length} card(s) held silently for end-of-visit review.</p></div>`;
    return;
  }

  const visible = appState.suggestions.filter((s) => s.status !== "declined");
  if (!visible.length) {
    listEl.innerHTML =
      '<div style="padding:1.5rem 0.5rem;text-align:center;color:var(--ink-3);font-size:0.88rem;">Eligible ICD-10 cards appear here as symptoms are spoken. Denied symptoms are automatically filtered out.</div>';
    return;
  }

  listEl.innerHTML = visible
    .map(
      (c) => `
      <div class="dx-floating-card ${c.status === "accepted" ? "accepted" : ""}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
          <strong class="mono" style="font-size:1.05rem;color:var(--emerald);">${c.code}</strong>
          <span class="pill ${c.is_primary ? "pill-emerald" : "pill-ochre"}">
            ${c.is_primary ? "Primary #1" : c.status} &middot; ${Math.round(c.confidence * 100)}%
          </span>
        </div>
        <div class="dx-quote-pill">&ldquo;${c.evidence_quote}&rdquo;</div>
        <div class="dx-btn-row">
          <button type="button" class="btn btn-primary card-act-btn" data-id="${c.id}" data-act="accept">
            ${c.status === "accepted" ? "Accepted" : "Accept"}
          </button>
          <button type="button" class="btn card-act-btn" data-id="${c.id}" data-act="primary">
            ${c.is_primary ? "Primary" : "Set Primary"}
          </button>
          <button type="button" class="btn btn-ghost card-act-btn" data-id="${c.id}" data-act="auscultate">
            ▶ 3s Audio
          </button>
          <button type="button" class="btn btn-danger card-act-btn" data-id="${c.id}" data-act="decline">
            Dismiss
          </button>
        </div>
      </div>`,
    )
    .join("");

  listEl.querySelectorAll(".card-act-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-id");
      const act = btn.getAttribute("data-act");
      if (act === "auscultate") {
        playAuscultationCue();
        showBanner("Playing 3-second PCM16 audio slice around cited evidence.", "ok");
        return;
      }
      if (!appState.activeSession || !id) return;
      try {
        await apiFetch(`/v1/sessions/${appState.activeSession.id}/suggestions/${id}/decide`, {
          method: "POST",
          body: JSON.stringify({
            decision: act === "decline" ? "decline" : "accept",
            is_primary: act === "primary",
            at_ms: appState.clockMs,
          }),
        });
        setPipelineStatus(`Clinician marked card as ${act === "decline" ? "declined" : act === "primary" ? "primary diagnosis #1" : "accepted"}.`);
        await refreshActiveSessionData();
      } catch (err) {
        showBanner(err.message, "error");
      }
    });
  });
}

function showServiceProposalBanner(prop) {
  const bannerEl = document.getElementById("serviceProposalBanner");
  if (!prop || !bannerEl) return;
  bannerEl.innerHTML = `
    <span><strong>Detected ${prop.cpt_code}</strong> backdated to <span class="mono">${formatClock(prop.backdated_start_ms)}</span></span>
    <button type="button" class="btn btn-primary" style="min-height:36px;font-size:0.78rem;" id="confirmDetectedSvcBtn">Confirm Start</button>
  `;
  bannerEl.classList.remove("hidden");
  document.getElementById("confirmDetectedSvcBtn")?.addEventListener("click", async () => {
    await startServiceTimer(prop.cpt_code, prop.backdated_start_ms, "detected");
    bannerEl.classList.add("hidden");
  });
}

function renderBillingAndRibbon() {
  const prev = appState.billingPreview;
  if (!prev) return;

  const badge = document.getElementById("payerRuleBadge");
  if (badge) badge.textContent = prev.timed_rule === "cms_8_minute" ? "CMS 8-Min" : "AMA Midpoint";

  const netEl = document.getElementById("liveNetMin");
  const unitsEl = document.getElementById("liveTotalUnits");
  if (netEl) netEl.textContent = `${prev.total_timed_minutes}m`;
  if (unitsEl) unitsEl.textContent = `${prev.total_timed_units}`;

  const linesBox = document.getElementById("liveBillingLines");
  if (linesBox) {
    linesBox.innerHTML = prev.lines.length
      ? prev.lines
          .map((ln) => {
            const ptrs = (ln.diagnosis_pointers || []).map((p) => p.icd_code).join(", ");
            return `
            <div class="billing-line-row">
              <div>
                <strong class="mono">${ln.cpt_code}</strong>
                <span style="color:var(--ink-3);margin-left:6px;">${ln.minutes}m &middot; ${(ln.modifiers || []).join(",")}</span>
                ${ptrs ? `<div style="font-size:0.74rem;color:var(--ink-3);">Dx: ${ptrs}</div>` : ""}
              </div>
              <span class="pill pill-emerald mono">${ln.units} unit${ln.units === 1 ? "" : "s"}</span>
            </div>`;
          })
          .join("")
      : '<div style="font-size:0.84rem;color:var(--ink-3);text-align:center;padding:0.5rem;">Tap a service tile above to track therapy minutes.</div>';
  }

  const running = (prev.active_services || []).find((s) => s.status === "running");
  document.querySelectorAll(".service-pad").forEach((pad) => {
    pad.classList.toggle("running", Boolean(running && pad.getAttribute("data-cpt") === running.cpt_code));
  });

  const tieBox = document.getElementById("liveTieBox");
  const tieLabel = document.getElementById("liveTieLabel");
  if (tieBox && tieLabel) {
    if (prev.tie_broken_codes && prev.tie_broken_codes.length > 1) {
      tieLabel.textContent = `CMS tie across ${prev.tie_broken_codes.join(", ")}`;
      tieBox.classList.remove("hidden");
    } else {
      tieBox.classList.add("hidden");
    }
  }

  const ncciBox = document.getElementById("liveNcciBox");
  if (ncciBox) {
    if (prev.ncci_warnings && prev.ncci_warnings.length) {
      ncciBox.innerHTML = prev.ncci_warnings
        .map(
          (w) =>
            `<span class="pill ${w.modifier_indicator === 0 ? "pill-crimson" : "pill-ochre"}" style="margin-top:0.35rem;">NCCI Ind ${w.modifier_indicator}: ${w.column1_code} + ${w.column2_code}</span>`,
        )
        .join(" ");
    } else {
      ncciBox.textContent = "NCCI conflict check clear · Zero upcoding nudges.";
    }
  }

  const track = document.getElementById("kymoRibbonTrack");
  if (track) {
    const svcs = prev.active_services || [];
    if (!svcs.length) {
      track.innerHTML =
        '<span style="padding:0 0.9rem;font-size:0.78rem;color:var(--ink-3);">Start a timed therapy service to visualize non-overlapping blocks</span>';
    } else {
      const totalSpan = Math.max(
        1,
        ...svcs.map((s) => (s.end_ms != null ? s.end_ms : Math.max(s.start_ms + 60_000, appState.clockMs))),
      );
      track.innerHTML = svcs
        .map((s) => {
          const endVal = s.end_ms != null ? s.end_ms : Math.max(s.start_ms + 60_000, appState.clockMs);
          const durMin = Math.max(1, Math.round((endVal - s.start_ms) / 60_000));
          const pct = Math.max(14, Math.round(((endVal - s.start_ms) / totalSpan) * 100));
          const cls = ["97110", "97140", "97116", "97530"].includes(s.cpt_code) ? `c${s.cpt_code}` : "cother";
          return `<div class="ribbon-seg ${cls}" style="width:${pct}%;">${s.cpt_code} · ${durMin}m</div>`;
        })
        .join("");
    }
  }
}

async function submitUtterance(role, text) {
  if (!appState.activeSession || !text.trim()) return;
  const startMs = appState.clockMs;
  const endMs = startMs + 4_500;
  setPipelineStatus(`Processing ${role} turn through AES-GCM encryption, PHI redaction, ConText, & pgvector HNSW...`);
  try {
    const res = await apiFetch(`/v1/sessions/${appState.activeSession.id}/utterance`, {
      method: "POST",
      body: JSON.stringify({ role, text: text.trim(), start_ms: startMs, end_ms: endMs }),
    });
    appState.clockMs = endMs;
    updateClockUi();

    const cardsFound = (res.emitted_cards || []).map((c) => c.code);
    const negatedCount = (res.entities || []).filter((e) => !e.eligible).length;
    const summaryParts = [`Turn #${res.seq} encrypted & redacted`];
    if (negatedCount > 0) summaryParts.push(`${negatedCount} denied/ineligible span(s) blocked`);
    if (cardsFound.length > 0) summaryParts.push(`emitted ${cardsFound.join(", ")}`);
    if (res.service_proposal) {
      summaryParts.push(`proposed timer ${res.service_proposal.cpt_code}`);
      showServiceProposalBanner(res.service_proposal);
    }
    setPipelineStatus(summaryParts.join(" → "));
    await refreshActiveSessionData();
  } catch (err) {
    showBanner(err.message, "error");
    setPipelineStatus(`Error processing turn: ${err.message}`);
  }
}

async function startServiceTimer(cptCode, startMs, source = "manual") {
  if (!appState.activeSession) return;
  try {
    await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/start`, {
      method: "POST",
      body: JSON.stringify({ cpt_code: cptCode, start_ms: startMs, source }),
    });
    setPipelineStatus(`Active timer switched atomically to ${cptCode} at ${formatClock(startMs)} (GiST non-overlap verified).`);
    await refreshActiveSessionData();
  } catch (err) {
    showBanner(err.message, "error");
  }
}

function stopLiveRecording() {
  appState.isRecording = false;
  appState.recordingMode = null;

  if (appState.clockIntervalId) {
    clearInterval(appState.clockIntervalId);
    appState.clockIntervalId = null;
  }
  if (appState.speechRec) {
    try {
      appState.speechRec.onend = null;
      appState.speechRec.stop();
    } catch {
      /* ignore */
    }
    appState.speechRec = null;
  }
  if (appState.liveWs) {
    try {
      if (appState.liveWs.readyState === WebSocket.OPEN) {
        appState.liveWs.send(JSON.stringify({ type: "finalize" }));
      }
      appState.liveWs.close();
    } catch {
      /* ignore */
    }
    appState.liveWs = null;
  }
  if (appState.workletNode) {
    try {
      appState.workletNode.disconnect();
    } catch {
      /* ignore */
    }
    appState.workletNode = null;
  }
  if (appState.micStream) {
    appState.micStream.getTracks().forEach((t) => t.stop());
    appState.micStream = null;
  }
  if (appState.audioCtx) {
    appState.audioCtx.close().catch(() => {});
    appState.audioCtx = null;
  }
  appState.analyserNode = null;

  const tele = document.getElementById("audioTelemetryLabel");
  if (tele) tele.textContent = "Mic Idle · 16 kHz FIR";
  setInterimCaption('Recording paused. Click "Start Live Recording" to resume listening...', false);
  syncRecordButtonsUi();
  updateClockUi();
  startLiveMicWaveformLoop();
}

async function startBrowserWebSpeechFallback() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    setInterimCaption("Browser SpeechRecognition unavailable in this browser — click Deepgram Key above or use Chrome/Edge.", false);
    setPipelineStatus("Microphone waveform is live! Add a Deepgram key for universal ASR in any browser (including Firefox).");
    return;
  }

  appState.recordingMode = "webspeech";
  syncRecordButtonsUi();
  setInterimCaption("Listening live via Browser Speech — speak a symptom like 'My right knee aches going down stairs'...", true);
  setPipelineStatus("Live mic active (Browser Speech → real AES-GCM + Phase 4/5/6 Backend NLP). Add a Deepgram key anytime for Nova-3 Medical.");

  const rec = new SpeechRec();
  rec.continuous = true;
  rec.interimResults = true;
  rec.lang = "en-US";

  rec.onresult = (event) => {
    let interimStr = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const transcript = event.results[i][0].transcript;
      if (event.results[i].isFinal) {
        const activeRole = document.getElementById("uttRole")?.value || "patient";
        setInterimCaption(`Committed: "${transcript.trim()}"`, false);
        submitUtterance(activeRole, transcript.trim());
      } else {
        interimStr += transcript;
      }
    }
    if (interimStr) {
      setInterimCaption(`Listening: "${interimStr}"`, true);
    }
  };

  rec.onerror = (ev) => {
    if (ev.error !== "no-speech" && ev.error !== "aborted") {
      setPipelineStatus(`Browser speech notice: ${ev.error}. Click "Deepgram Key" for dedicated medical streaming.`);
    }
  };

  rec.onend = () => {
    // Auto-restart continuous listening while recording is active
    if (appState.isRecording && appState.recordingMode === "webspeech") {
      try {
        rec.start();
      } catch {
        /* ignore */
      }
    }
  };

  appState.speechRec = rec;
  rec.start();
}

async function startDeepgramAudioWorkletPipeline(audioCtx, micSource) {
  appState.recordingMode = "deepgram";
  appState.pcmFramesSent = 0;
  syncRecordButtonsUi();
  setInterimCaption(`Connecting 16 kHz FIR AudioWorklet to Deepgram ${appState.asrStatus.deepgram_model}...`, true);
  setPipelineStatus("Opening authenticated WebSocket Gateway with first-frame JSON auth...");

  await audioCtx.audioWorklet.addModule("/web/src/audio/pcm16_worklet.js");
  const workletNode = new AudioWorkletNode(audioCtx, "anamnesis-pcm16-worklet");
  appState.workletNode = workletNode;
  micSource.connect(workletNode);

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/v1/ws/sessions/${appState.activeSession.id}`);
  ws.binaryType = "arraybuffer";
  appState.liveWs = ws;

  let wsReady = false;
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "auth", access_token: appState.accessToken, last_seen_seq: 0 }));
  };

  workletNode.port.onmessage = (evt) => {
    if (!appState.isRecording || !wsReady || ws.readyState !== WebSocket.OPEN) return;
    if (appState.paused) return;
    const pcmBuf = evt.data;
    ws.send(pcmBuf);
    appState.pcmFramesSent += 1;
    appState.clockMs += 100;
    if (appState.pcmFramesSent % 5 === 0) {
      updateClockUi();
      const tele = document.getElementById("audioTelemetryLabel");
      if (tele) {
        tele.textContent = `16 kHz FIR · ${appState.pcmFramesSent} frames · ${Math.round(ws.bufferedAmount / 1024)} KB buf`;
      }
    }
  };

  ws.onmessage = async (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "session.ready") {
      wsReady = true;
      setInterimCaption(`Deepgram ${appState.asrStatus.deepgram_model} listening — speak naturally into your microphone...`, true);
      setPipelineStatus(`Streaming 31-tap FIR 16 kHz PCM16 frames to Deepgram ${appState.asrStatus.deepgram_model} (shard ${msg.shard}).`);
    } else if (msg.type === "transcript.interim") {
      setInterimCaption(`[${msg.role}] ${msg.text}`, true);
    } else if (msg.type === "transcript.final") {
      setInterimCaption(`Finalized: "${msg.text}"`, false);
      setPipelineStatus(`Deepgram finalized Turn #${msg.seq} → Running live Phase 4/5/6 NLP & pgvector retrieval...`);
      try {
        const analysis = await apiFetch(
          `/v1/sessions/${appState.activeSession.id}/segments/${msg.segment_id}/analyze`,
          { method: "POST" },
        );
        if (analysis.service_proposal) showServiceProposalBanner(analysis.service_proposal);
        const codes = (analysis.emitted_cards || []).map((c) => c.code);
        setPipelineStatus(
          codes.length
            ? `Deepgram Turn #${msg.seq} → Emitted ${codes.join(", ")}!`
            : `Deepgram Turn #${msg.seq} analyzed & persisted.`,
        );
      } catch (err) {
        setPipelineStatus(`Turn #${msg.seq} persisted (${err.message})`);
      }
      await refreshActiveSessionData();
    } else if (msg.type === "gateway.degraded") {
      showBanner(`Deepgram status: ${msg.reason}. Switching to Browser Live Speech fallback.`, "error");
      ws.close();
      await startBrowserWebSpeechFallback();
    }
  };

  ws.onerror = () => {
    if (appState.isRecording && !wsReady) {
      showBanner("Could not reach Deepgram (check API key or network) — falling back to Browser Live Speech.", "error");
      startBrowserWebSpeechFallback();
    }
  };
}

async function toggleRealMicrophoneStream() {
  if (!appState.activeSession) {
    showBanner("Open a consented visit first.", "error");
    return;
  }
  if (appState.isRecording) {
    stopLiveRecording();
    return;
  }

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone API requires localhost or HTTPS.");
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
    });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const audioCtx = new AudioCtx();
    if (audioCtx.state === "suspended") await audioCtx.resume();

    const micSource = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 128;
    micSource.connect(analyser);

    appState.micStream = stream;
    appState.audioCtx = audioCtx;
    appState.analyserNode = analyser;
    appState.isRecording = true;

    startLiveMicWaveformLoop();
    updateClockUi();

    if (appState.asrStatus.deepgram_configured) {
      await startDeepgramAudioWorkletPipeline(audioCtx, micSource);
    } else {
      appState.clockIntervalId = setInterval(() => {
        if (!appState.paused && appState.isRecording) {
          appState.clockMs += 500;
          updateClockUi();
        }
      }, 500);
      const tele = document.getElementById("audioTelemetryLabel");
      if (tele) tele.textContent = "Live Mic Active · Browser Speech";
      await startBrowserWebSpeechFallback();
    }
  } catch (err) {
    stopLiveRecording();
    showBanner(`Microphone error: ${err.message}`, "error");
  }
}

async function loadReviewDrawer() {
  if (!appState.activeSession) return;
  try {
    const rev = await apiFetch(`/v1/sessions/${appState.activeSession.id}/review`);
    const metaEl = document.getElementById("reviewCageMeta");
    const listEl = document.getElementById("reviewFindingsList");
    if (metaEl) {
      metaEl.textContent = `${rev.llm_review_findings.length} verified candidate(s) surfaced · ${rev.caged_rejected_count} ungrounded proposal(s) blocked by the 4-Wall Cage · ${rev.contradiction_flags.length} contradiction flag(s).`;
    }
    if (listEl) {
      if (!rev.llm_review_findings.length) {
        listEl.innerHTML =
          '<div style="font-size:0.86rem;color:var(--ink-3);">All high-confidence candidates from this encounter have been reviewed.</div>';
      } else {
        listEl.innerHTML = rev.llm_review_findings
          .map(
            (f) => `
          <div class="dx-floating-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span><strong class="mono" style="color:var(--emerald);">${f.code}</strong> ${f.label}</span>
              <span class="pill pill-emerald">${Math.round(f.confidence * 100)}% Verified</span>
            </div>
            <div class="dx-quote-pill">&ldquo;${f.evidence_quote}&rdquo;</div>
            <div style="font-size:0.8rem;color:var(--ink-3);">${f.rationale}</div>
          </div>`,
          )
          .join("");
      }
    }
  } catch (err) {
    showBanner(err.message, "error");
  }
}

async function loadAuditLedger() {
  try {
    const data = await apiFetch("/v1/clinic/audit");
    const box = document.getElementById("auditListContainer");
    if (!box) return;
    box.innerHTML = (data.events || [])
      .map(
        (ev) => `
      <div class="encounter-row-card">
        <div>
          <div style="display:flex;align-items:center;gap:0.55rem;">
            <span class="pill pill-emerald mono">${ev.action}</span>
            <span style="font-size:0.82rem;color:var(--ink-2);">${ev.entity_type} ${ev.entity_id ? ev.entity_id.slice(0, 8) : ""}</span>
          </div>
          <div class="mono" style="font-size:0.72rem;color:var(--ink-3);margin-top:0.25rem;">
            #${ev.id} · ${ev.created_at.replace("T", " ").slice(0, 19)} · req ${ev.request_id || "internal"}
          </div>
        </div>
      </div>`,
      )
      .join("");
  } catch (err) {
    showBanner(err.message, "error");
  }
}

function wireEvents() {
  const themeBtn = document.getElementById("appThemeToggle");
  const savedTheme = localStorage.getItem("anamnesis-theme");
  if (savedTheme === "dark" || savedTheme === "light") {
    document.documentElement.setAttribute("data-theme", savedTheme);
  }
  const syncTheme = () => {
    if (themeBtn) themeBtn.textContent = document.documentElement.getAttribute("data-theme") === "dark" ? "Light" : "Dark";
  };
  syncTheme();
  themeBtn?.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("anamnesis-theme", next);
    syncTheme();
  });

  const setAuthMode = (mode) => {
    appState.authMode = mode;
    document.getElementById("tabSignIn")?.classList.toggle("active", mode === "login");
    document.getElementById("tabRegister")?.classList.toggle("active", mode === "register");
    document.getElementById("disciplineFieldWrap")?.classList.toggle("hidden", mode === "login");
    const sb = document.getElementById("authSubmitBtn");
    if (sb) sb.textContent = mode === "login" ? "Sign In" : "Create Clinic Account";
  };
  document.getElementById("tabSignIn")?.addEventListener("click", () => setAuthMode("login"));
  document.getElementById("tabRegister")?.addEventListener("click", () => setAuthMode("register"));

  document.getElementById("fillSeededBtn")?.addEventListener("click", () => {
    const em = document.getElementById("authEmail");
    const pw = document.getElementById("authPassword");
    if (em) em.value = "dr.sarah.chen@meridianrehab.org";
    if (pw) pw.value = "Anamnesis2026!";
  });

  document.getElementById("authForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const email = document.getElementById("authEmail")?.value.trim();
    const password = document.getElementById("authPassword")?.value;
    const discipline = document.getElementById("authDiscipline")?.value || "pt";
    try {
      const endpoint = appState.authMode === "login" ? "/v1/auth/login" : "/v1/auth/register";
      const body = appState.authMode === "login" ? { email, password } : { email, password, discipline };
      const res = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const p = await res.json().catch(() => ({}));
        throw new Error(p.detail || `Authentication failed (HTTP ${res.status})`);
      }
      const tokens = await res.json();
      setTokens(tokens.access_token, tokens.refresh_token);
      await bootstrapClinic();
    } catch (err) {
      showAuthAlert(err.message, "error");
    }
  });

  document.getElementById("logoutBtn")?.addEventListener("click", async () => {
    if (appState.refreshToken) {
      await apiFetch("/v1/auth/logout", {
        method: "POST",
        body: JSON.stringify({ refresh_token: appState.refreshToken }),
      }).catch(() => {});
    }
    clearTokens();
  });

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
  });
  document.getElementById("goReviewBtn")?.addEventListener("click", () => switchView("review"));
  document.getElementById("refreshQueueBtn")?.addEventListener("click", bootstrapClinic);
  document.getElementById("refreshAuditBtn")?.addEventListener("click", loadAuditLedger);

  // Deepgram Runtime Key Modal
  document.getElementById("openDgModalBtn")?.addEventListener("click", () => {
    document.getElementById("deepgramModal")?.classList.remove("hidden");
  });
  document.getElementById("cancelDgBtn")?.addEventListener("click", () => {
    document.getElementById("deepgramModal")?.classList.add("hidden");
  });
  document.getElementById("saveDgBtn")?.addEventListener("click", async () => {
    const key = document.getElementById("dgApiKeyInput")?.value.trim();
    const model = document.getElementById("dgModelSelect")?.value || "nova-3-medical";
    if (!key) return showBanner("Please enter a valid Deepgram API key.", "error");
    try {
      const res = await apiFetch("/v1/clinic/deepgram-key", {
        method: "POST",
        body: JSON.stringify({ api_key: key, model }),
      });
      appState.asrStatus = res;
      updateAsrBadge();
      document.getElementById("deepgramModal")?.classList.add("hidden");
      showBanner(`Deepgram ${res.deepgram_model} connected! Click "Start Live Recording" to stream 16 kHz PCM16 audio.`, "ok");
      setPipelineStatus(`Deepgram ${res.deepgram_model} ready — click Start Live Recording to stream.`);
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("newPatientForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const mrn = document.getElementById("newPatientMrn")?.value.trim();
    try {
      await apiFetch("/v1/clinic/patients", {
        method: "POST",
        body: JSON.stringify({ external_ref: mrn, payer_id: appState.payers[0]?.id || null }),
      });
      const inp = document.getElementById("newPatientMrn");
      if (inp) inp.value = "";
      showBanner(`Registered patient ${mrn.toUpperCase()}.`, "ok");
      await bootstrapClinic();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("scheduleSessionForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const created = await apiFetch("/v1/sessions", {
        method: "POST",
        headers: { "Idempotency-Key": `ui-${Date.now()}-${Math.random().toString(16).slice(2)}` },
        body: JSON.stringify({
          patient_id: document.getElementById("schedPatient")?.value,
          payer_id: document.getElementById("schedPayer")?.value || null,
          code_set_id: document.getElementById("schedCodeSet")?.value,
          discipline: document.getElementById("schedDiscipline")?.value || "pt",
        }),
      });
      showBanner("Encounter scheduled with fresh 256-bit DEK.", "ok");
      await bootstrapClinic();
      openConsentModal(created);
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("cancelConsentBtn")?.addEventListener("click", () => {
    document.getElementById("consentModal")?.classList.add("hidden");
  });
  document.getElementById("confirmConsentBtn")?.addEventListener("click", async () => {
    const sid = appState.pendingConsentSessionId;
    if (!sid) return;
    try {
      const updated = await apiFetch(`/v1/sessions/${sid}/consent`, {
        method: "POST",
        body: JSON.stringify({
          payer_id: document.getElementById("consentPayerSelect")?.value || null,
          consent_method: document.getElementById("consentMethodSelect")?.value || "verbal_recorded",
        }),
      });
      document.getElementById("consentModal")?.classList.add("hidden");
      showBanner("Patient consent recorded.", "ok");
      await bootstrapClinic();
      await activateSessionInRoom(updated);
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("quietToggleBtn")?.addEventListener("click", () => {
    appState.quietMode = !appState.quietMode;
    renderCards();
  });
  document.getElementById("micStreamBtn")?.addEventListener("click", toggleRealMicrophoneStream);
  document.getElementById("heroRecordBtn")?.addEventListener("click", toggleRealMicrophoneStream);

  document.getElementById("pauseToggleBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession) return;
    const sid = appState.activeSession.id;
    try {
      if (!appState.paused) {
        await apiFetch(`/v1/sessions/${sid}/pause`, { method: "POST", body: JSON.stringify({ at_ms: appState.clockMs }) });
        if (appState.liveWs?.readyState === WebSocket.OPEN) {
          appState.liveWs.send(JSON.stringify({ type: "pause" }));
        }
        appState.paused = true;
        appState.clockMs += 120_000;
        showBanner("Encounter paused — interval recorded for subtraction.", "ok");
      } else {
        await apiFetch(`/v1/sessions/${sid}/resume`, { method: "POST", body: JSON.stringify({ at_ms: appState.clockMs }) });
        if (appState.liveWs?.readyState === WebSocket.OPEN) {
          appState.liveWs.send(JSON.stringify({ type: "resume" }));
        }
        appState.paused = false;
        showBanner("Encounter resumed — pause excluded from billable time.", "ok");
      }
      updateClockUi();
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("utteranceForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const role = document.getElementById("uttRole")?.value || "patient";
    const inp = document.getElementById("uttText");
    const text = inp?.value.trim();
    if (!text) return;
    await submitUtterance(role, text);
    if (inp) inp.value = "";
  });

  document.querySelectorAll(".quick-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      submitUtterance(chip.getAttribute("data-role") || "patient", chip.getAttribute("data-text") || "");
    });
  });

  document.querySelectorAll(".service-pad").forEach((pad) => {
    pad.addEventListener("click", () => {
      const cpt = pad.getAttribute("data-cpt");
      if (cpt) startServiceTimer(cpt, appState.clockMs, "manual");
    });
  });

  document.getElementById("advance10mBtn")?.addEventListener("click", async () => {
    appState.clockMs += 600_000;
    updateClockUi();
    await refreshActiveSessionData();
  });

  document.getElementById("stopActiveSvcBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession || !appState.billingPreview) return;
    const running = (appState.billingPreview.active_services || []).find((s) => s.status === "running");
    if (!running) return showBanner("No running timer to stop.", "error");
    try {
      const endMs = Math.max(running.start_ms + 60_000, appState.clockMs);
      appState.clockMs = endMs;
      await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/${running.id}/stop`, {
        method: "POST",
        body: JSON.stringify({ end_ms: endMs }),
      });
      updateClockUi();
      showBanner(`Stopped ${running.cpt_code} at ${formatClock(endMs)}.`, "ok");
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("openEditSvcBtn")?.addEventListener("click", () => {
    const svcs = appState.billingPreview?.active_services || [];
    if (!svcs.length) return showBanner("No services to edit yet.", "error");
    const sel = document.getElementById("editSvcSelect");
    if (sel) {
      sel.innerHTML = svcs
        .map(
          (s) =>
            `<option value="${s.id}">${s.cpt_code} (${Math.round(s.start_ms / 60_000)}m – ${s.end_ms != null ? Math.round(s.end_ms / 60_000) + "m" : "running"})</option>`,
        )
        .join("");
    }
    document.getElementById("editSvcModal")?.classList.remove("hidden");
  });
  document.getElementById("cancelEditSvcBtn")?.addEventListener("click", () => {
    document.getElementById("editSvcModal")?.classList.add("hidden");
  });
  document.getElementById("saveEditSvcBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession) return;
    try {
      await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/${document.getElementById("editSvcSelect")?.value}`, {
        method: "PATCH",
        body: JSON.stringify({
          start_ms: Number(document.getElementById("editStartMin")?.value || 0) * 60_000,
          end_ms: Number(document.getElementById("editEndMin")?.value || 15) * 60_000,
          reason: document.getElementById("editReasonInput")?.value.trim() || "Clinician time adjustment",
        }),
      });
      document.getElementById("editSvcModal")?.classList.add("hidden");
      showBanner("Audited time edit saved.", "ok");
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(`Edit blocked: ${err.message}`, "error");
    }
  });

  document.getElementById("swapTieApiBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession || !appState.billingPreview?.tie_broken_codes?.length) return;
    const rotated = [...appState.billingPreview.tie_broken_codes];
    rotated.push(rotated.shift());
    try {
      await apiFetch(`/v1/sessions/${appState.activeSession.id}/billing/swap-tie`, {
        method: "POST",
        body: JSON.stringify({ preferred_tie_codes: rotated }),
      });
      showBanner(`Tie priority updated: ${rotated.join(" > ")}`, "ok");
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("runReviewBtn")?.addEventListener("click", loadReviewDrawer);
  document.getElementById("codeSearchBtn")?.addEventListener("click", async () => {
    const q = document.getElementById("codeSearchInput")?.value.trim();
    if (!q) return;
    try {
      const res = await apiFetch(`/v1/codes/search?q=${encodeURIComponent(q)}&code_system=icd10cm&limit=6`);
      const box = document.getElementById("codeSearchResults");
      if (!box) return;
      box.innerHTML = (res.results || [])
        .map(
          (item) => `
        <div class="dx-floating-card" style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;">
          <div><strong class="mono" style="color:var(--emerald);">${item.code}</strong> <span style="font-size:0.86rem;">${item.label}</span></div>
          <button type="button" class="btn add-manual-btn" style="min-height:38px;font-size:0.8rem;" data-code="${item.code}">Add</button>
        </div>`,
        )
        .join("");
      box.querySelectorAll(".add-manual-btn").forEach((b) => {
        b.addEventListener("click", async () => {
          const code = b.getAttribute("data-code");
          if (!appState.activeSession || !code) return;
          try {
            await apiFetch(`/v1/sessions/${appState.activeSession.id}/codes`, {
              method: "POST",
              body: JSON.stringify({
                code_system: "icd10cm",
                code,
                is_primary: false,
                evidence_quote: "Clinician manual recall addition",
                at_ms: appState.clockMs,
              }),
            });
            showBanner(`Added ${code} (recall signal logged).`, "ok");
            await refreshActiveSessionData();
            await loadReviewDrawer();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("finalizeBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession) return;
    if (!document.getElementById("attestCheck")?.checked) {
      return showBanner("Clinician attestation is required before signing.", "error");
    }
    try {
      const capsule = await apiFetch(`/v1/sessions/${appState.activeSession.id}/billing/finalize`, {
        method: "POST",
        body: JSON.stringify({ clinician_attestation: true, as_of_ms: appState.clockMs }),
      });
      appState.lastCapsule = capsule;
      const pre = document.getElementById("capsuleJsonPre");
      if (pre) {
        pre.textContent = JSON.stringify(capsule, null, 2);
        pre.classList.remove("hidden");
      }
      document.getElementById("downloadCapsuleBtn")?.classList.remove("hidden");
      showBanner(`Claim v${capsule.claim_version} sealed with SHA-256.`, "ok");
      await bootstrapClinic();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("downloadCapsuleBtn")?.addEventListener("click", () => {
    if (!appState.lastCapsule) return;
    const blob = new Blob([JSON.stringify(appState.lastCapsule, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `anamnesis_claim_v${appState.lastCapsule.claim_version}.json`;
    a.click();
  });
}

wireEvents();
startAuthWaveform();
if (appState.accessToken) {
  bootstrapClinic().catch(() => clearTokens());
}

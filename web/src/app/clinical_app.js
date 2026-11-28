/**
 * UI 2 — Full Authenticated Clinical App Controller (`web/src/app/clinical_app.js`).
 *
 * Doctor + Patient Clear Encounter Room Architecture:
 *   1. Server-side Deepgram Nova-3 Medical (no doctor API key prompts):
 *      Mic -> AnalyserNode (60fps voice meter) + 31-tap FIR AudioWorklet (`pcm16_worklet.js`)
 *      -> muted GainNode sink (guarantees Chromium/Firefox pull audio quanta continuously!)
 *      -> 3,200B 16 kHz PCM16 binary frames -> WS /v1/ws/sessions/{id} -> Deepgram Nova-3 Medical.
 *   2. Two completely separate monotonic stopwatches:
 *      - Visit Recording Clock (`#visitRecordingClock`): ticks live the instant recording starts.
 *      - Specific Treatment Activity Clock (`#activeActivityClock` + per-pad timers): ticks ONLY
 *        for the active hands-on CPT therapy service, cleanly separated from intake conversation.
 *   3. Zero-lag Live Conversation Feed:
 *      - `transcript.interim` renders a live pulsing bubble directly inside `#liveTranscriptFeed`.
 *      - `transcript.final` appends immediately, then runs `/segments/{id}/analyze` for PHI redaction,
 *        ICD-10 diagnosis cards, and clinician-gated therapy activity detection.
 */

const API_BASE = window.ANAMNESIS_API_BASE || "";

const CPT_LABELS = {
  "97110": "Therapeutic Exercise",
  "97140": "Manual Therapy",
  "97116": "Gait Training",
  "97530": "Therapeutic Activities",
};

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
  // Monotonic visit recording clock (in ms)
  visitRecordingMs: 0,
  lastTickPerfMs: 0,
  paused: false,
  quietMode: false,
  suggestions: [],
  transcript: [],
  liveInterim: null, // { role, speaker, text }
  billingPreview: null,
  lastCapsule: null,
  pendingConsentSessionId: null,
  // Live microphone & Deepgram WebSocket state
  isRecording: false,
  recordingMode: null, // "deepgram" | "webspeech"
  liveWs: null,
  micStream: null,
  audioCtx: null,
  analyserNode: null,
  workletNode: null,
  muteGainNode: null,
  speechRec: null,
  pcmFramesSent: 0,
  tickTimerId: null,
  billingSyncCounter: 0,
};

function formatMmSs(ms) {
  const safe = Math.max(0, Math.floor(ms / 1000));
  const mins = String(Math.floor(safe / 60)).padStart(2, "0");
  const secs = String(safe % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function setPipelineStatus(text) {
  const el = document.getElementById("pipelineActivityText");
  if (el) el.textContent = text;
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
      const amp = Math.max(
        0.14,
        Math.abs(Math.sin(phase + i * 0.3) * 0.65 + Math.cos(phase * 1.3 - i * 0.2) * 0.35) * env,
      );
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
    const bars = 32;
    const gap = w / bars;
    const mid = h / 2;

    if (appState.isRecording && appState.analyserNode && !appState.paused) {
      appState.analyserNode.getByteFrequencyData(freqBuf);
      let energy = 0;
      for (let i = 0; i < bars; i++) {
        const raw = freqBuf[i % freqBuf.length] / 255.0;
        energy += raw;
        const bh = Math.max(4, raw * (h - 6));
        ctx.fillStyle = raw > 0.55 ? "#E0724A" : "#7CE0C3";
        ctx.beginPath();
        ctx.roundRect(i * gap + 1.5, mid - bh / 2, Math.max(3, gap * 0.52), bh, 99);
        ctx.fill();
      }
      const lvl = document.getElementById("micLevelLabel");
      if (lvl) lvl.textContent = energy / bars > 0.06 ? "Hearing Voice" : "Listening...";
      requestAnimationFrame(draw);
    } else {
      for (let i = 0; i < bars; i++) {
        ctx.fillStyle = "rgba(142, 161, 152, 0.3)";
        ctx.beginPath();
        ctx.roundRect(i * gap + 1.5, mid - 2, Math.max(3, gap * 0.52), 4, 99);
        ctx.fill();
      }
      const lvl = document.getElementById("micLevelLabel");
      if (lvl) lvl.textContent = appState.paused ? "Paused" : "Mic Idle";
    }
  }
  requestAnimationFrame(draw);
}

function setTokens(access, refresh) {
  appState.accessToken = access;
  appState.refreshToken = refresh;
  sessionStorage.setItem("anamnesis_access_token", access);
  sessionStorage.setItem("anamnesis_refresh_token", refresh);
}

function clearTokens() {
  stopLiveRecording(false);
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

function updateJourneySteps() {
  const s1 = document.getElementById("step1Record");
  const s2 = document.getElementById("step2Diagnose");
  const s3 = document.getElementById("step3Activity");
  const s4 = document.getElementById("step4Sign");
  if (!s1 || !s2 || !s3 || !s4) return;

  const hasTranscript = appState.transcript.length > 0;
  const hasAcceptedDx = appState.suggestions.some((s) => s.status === "accepted");
  const hasServices = (appState.billingPreview?.active_services || []).length > 0;
  const isFinalized = appState.activeSession?.status === "finalized";

  const setStep = (el, done, active) => {
    el.classList.toggle("done", done);
    el.classList.toggle("active", !done && active);
  };
  setStep(s1, hasTranscript && !appState.isRecording, !hasTranscript || appState.isRecording);
  setStep(s2, hasAcceptedDx, hasTranscript && !hasAcceptedDx);
  setStep(s3, hasServices && isFinalized, hasAcceptedDx || hasServices);
  setStep(s4, isFinalized, hasAcceptedDx && hasServices && !isFinalized);
}

function updateDualTimersUi() {
  // 1. VISIT RECORDING CLOCK (always independent!)
  const visitClk = document.getElementById("visitRecordingClock");
  if (visitClk) visitClk.textContent = formatMmSs(appState.visitRecordingMs);

  const recCap = document.getElementById("recordingStateCaption");
  if (recCap) {
    if (appState.paused) recCap.textContent = "Paused (excluded from billing)";
    else if (appState.isRecording) recCap.textContent = "Recording live conversation";
    else if (appState.visitRecordingMs > 0) recCap.textContent = "Recording stopped (resume anytime)";
    else recCap.textContent = "Press Start Recording to begin";
  }

  const orb = document.getElementById("micIndicator");
  if (orb) {
    orb.className = "live-orb";
    if (appState.paused) orb.classList.add("paused");
    else if (appState.isRecording) orb.classList.add("live");
  }

  const pBtn = document.getElementById("pauseToggleBtn");
  if (pBtn) pBtn.textContent = appState.paused ? "Resume Visit" : "Pause Break";

  // 2. SEPARATE TREATMENT ACTIVITY CLOCK & PER-ACTIVITY PAD COUNTERS
  const svcs = appState.billingPreview?.active_services || [];
  const running = svcs.find((s) => s.status === "running") || null;

  const actCard = document.getElementById("activityTimerCard");
  const actName = document.getElementById("activeActivityName");
  const actMeta = document.getElementById("activeActivityMeta");
  const actClk = document.getElementById("activeActivityClock");
  const actState = document.getElementById("activeActivityState");
  const stopBtn = document.getElementById("stopActiveSvcBtn");

  if (running) {
    const elapsedMs = Math.max(0, appState.visitRecordingMs - Number(running.start_ms || 0));
    const label = CPT_LABELS[running.cpt_code] || "Therapy Activity";
    actCard?.classList.add("activity-running");
    if (actName) actName.textContent = `${label} (${running.cpt_code})`;
    if (actMeta) actMeta.textContent = `Started at ${formatMmSs(running.start_ms)} · Running independently from visit talk time`;
    if (actClk) actClk.textContent = formatMmSs(elapsedMs);
    if (actState) actState.textContent = appState.paused ? "Activity Paused (Break)" : "Activity Timer Running";
    stopBtn?.classList.remove("hidden");
  } else {
    actCard?.classList.remove("activity-running");
    if (actName) actName.textContent = "No activity running";
    if (actMeta) actMeta.textContent = "Conversation / intake only — tap an activity below when hands-on treatment starts";
    if (actClk) actClk.textContent = "00:00";
    if (actState) actState.textContent = "Activity Timer Idle";
    stopBtn?.classList.add("hidden");
  }

  // Update individual cumulative clock displayed on each of the 4 activity pads
  const totalsByCpt = {};
  for (const s of svcs) {
    const endMs = s.end_ms != null ? Number(s.end_ms) : Math.max(Number(s.start_ms), appState.visitRecordingMs);
    const dur = Math.max(0, endMs - Number(s.start_ms));
    totalsByCpt[s.cpt_code] = (totalsByCpt[s.cpt_code] || 0) + dur;
  }
  document.querySelectorAll("[data-pad-clock]").forEach((el) => {
    const code = el.getAttribute("data-pad-clock");
    el.textContent = formatMmSs(totalsByCpt[code] || 0);
  });
}

function ensureClockTickerRunning() {
  if (appState.tickTimerId) return;
  appState.lastTickPerfMs = performance.now();
  appState.tickTimerId = setInterval(() => {
    const now = performance.now();
    const delta = Math.max(0, Math.round(now - appState.lastTickPerfMs));
    appState.lastTickPerfMs = now;

    const hasRunningActivity = (appState.billingPreview?.active_services || []).some((s) => s.status === "running");
    // Tick visit clock whenever recording OR when a therapy activity timer is actively running (and not paused)
    if (!appState.paused && (appState.isRecording || hasRunningActivity)) {
      appState.visitRecordingMs += delta;
      updateDualTimersUi();

      // Refresh backend billing preview every 15 seconds while a therapy activity is running
      appState.billingSyncCounter += delta;
      if (hasRunningActivity && appState.billingSyncCounter >= 15_000) {
        appState.billingSyncCounter = 0;
        refreshBillingPreviewOnly();
      }
    }
  }, 200);
}

function stopClockTickerIfIdle() {
  const hasRunningActivity = (appState.billingPreview?.active_services || []).some((s) => s.status === "running");
  if (!appState.isRecording && !hasRunningActivity && appState.tickTimerId) {
    clearInterval(appState.tickTimerId);
    appState.tickTimerId = null;
  }
}

function syncRecordButtonsUi() {
  const heroBtn = document.getElementById("heroRecordBtn");
  const heroLbl = document.getElementById("heroRecordLabel");
  const tag = document.getElementById("wsStateTag");
  const asrPill = document.getElementById("asrStatusPill");

  if (appState.isRecording) {
    heroBtn?.classList.add("recording");
    if (heroLbl) heroLbl.textContent = "Stop Recording";
    if (tag) {
      tag.textContent = "Live";
      tag.className = "pill pill-terracotta";
    }
    if (asrPill) {
      asrPill.textContent =
        appState.recordingMode === "deepgram"
          ? `● Deepgram ${appState.asrStatus.deepgram_model} Live`
          : "● Live Browser Speech";
      asrPill.style.background = "rgba(224, 114, 74, 0.25)";
      asrPill.style.color = "#FFD3C2";
    }
  } else {
    heroBtn?.classList.remove("recording");
    if (heroLbl) heroLbl.textContent = appState.visitRecordingMs > 0 ? "Resume Recording" : "Start Recording";
    if (tag) {
      tag.textContent = "Ready";
      tag.className = "pill";
    }
    if (asrPill) {
      asrPill.textContent = appState.asrStatus.deepgram_configured
        ? `Deepgram ${appState.asrStatus.deepgram_model} Ready`
        : "Speech Recognition Ready";
      asrPill.style.background = "rgba(124, 224, 195, 0.16)";
      asrPill.style.color = "#7CE0C3";
    }
  }
  updateDualTimersUi();
  updateJourneySteps();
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

  syncRecordButtonsUi();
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
      : '<option value="">Add a patient MRN below first</option>';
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
      '<div style="padding:1.5rem;text-align:center;color:var(--ink-3);font-size:0.9rem;">No visits scheduled yet. Start your first visit on the left.</div>';
    return;
  }

  box.innerHTML = appState.sessions
    .map((s) => {
      const consented = Boolean(s.consent_at && s.payer_id);
      const mrn = patMap[s.patient_id] || s.patient_id.slice(0, 8);
      const payerName = payerMap[s.payer_id] || "Insurance unassigned";
      return `
      <div class="encounter-row-card">
        <div>
          <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.25rem;">
            <strong class="mono" style="font-size:0.95rem;">${mrn}</strong>
            <span class="pill ${s.status === "live" ? "pill-emerald" : s.status === "finalized" ? "pill-ochre" : ""}">${s.status}</span>
            ${consented ? '<span class="pill pill-emerald">Consented</span>' : '<span class="pill pill-terracotta">Consent Needed</span>'}
          </div>
          <div style="font-size:0.8rem;color:var(--ink-3);">
            ${s.discipline.toUpperCase()} &middot; ${payerName} &middot; Recorded ${formatMmSs(s.audio_ms || 0)}
          </div>
        </div>
        <button type="button" class="btn ${consented ? "btn-primary" : ""} open-sess-btn" style="min-height:40px;font-size:0.82rem;" data-id="${s.id}">
          ${consented ? "Open Room →" : "Record Consent"}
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
  stopLiveRecording(false);
  appState.activeSession = sess;
  appState.visitRecordingMs = Math.max(0, Number(sess.audio_ms || 0));
  appState.paused = sess.status === "paused";
  appState.liveInterim = null;

  document.getElementById("pauseToggleBtn")?.removeAttribute("disabled");
  document.getElementById("goReviewBtn")?.removeAttribute("disabled");
  document.getElementById("speakerPromptBanner")?.classList.add("hidden");
  document.getElementById("serviceProposalBanner")?.classList.add("hidden");

  const patRef =
    appState.patients.find((p) => p.id === sess.patient_id)?.external_ref || sess.patient_id.slice(0, 8);
  const payerObj = appState.payers.find((p) => p.id === sess.payer_id);
  const titleEl = document.getElementById("activeVisitTitle");
  const capEl = document.getElementById("activeVisitCaption");
  if (titleEl) titleEl.textContent = patRef;
  if (capEl) {
    capEl.textContent = `${payerObj?.name || "Insurance"} · ${sess.discipline.toUpperCase()} Visit`;
  }

  const livePill = document.getElementById("liveStatusPill");
  if (livePill) livePill.textContent = sess.status.toUpperCase();

  syncRecordButtonsUi();
  switchView("live");
  setPipelineStatus(
    'Press "Start Recording" and speak naturally — live transcription appears directly in the conversation below.',
  );
  await refreshActiveSessionData();
  if ((appState.billingPreview?.active_services || []).some((s) => s.status === "running")) {
    ensureClockTickerRunning();
  }
}

async function refreshBillingPreviewOnly() {
  if (!appState.activeSession) return;
  try {
    const prev = await apiFetch(
      `/v1/sessions/${appState.activeSession.id}/billing/preview?as_of_ms=${Math.max(0, appState.visitRecordingMs)}`,
    );
    appState.billingPreview = prev;
    renderBillingAndRibbon();
    updateDualTimersUi();
  } catch {
    /* ignore transient poll error */
  }
}

async function refreshActiveSessionData() {
  if (!appState.activeSession) return;
  const sid = appState.activeSession.id;
  try {
    const [tx, sug, prev] = await Promise.all([
      apiFetch(`/v1/sessions/${sid}/transcript`),
      apiFetch(`/v1/sessions/${sid}/suggestions`),
      apiFetch(`/v1/sessions/${sid}/billing/preview?as_of_ms=${Math.max(0, appState.visitRecordingMs)}`),
    ]);
    appState.transcript = tx.segments || [];
    appState.suggestions = sug.suggestions || [];
    appState.billingPreview = prev;

    renderTranscript();
    renderCards();
    renderBillingAndRibbon();
    updateDualTimersUi();
    updateJourneySteps();
  } catch (err) {
    showBanner(`Sync error: ${err.message}`, "error");
  }
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatSpeakerDisplay(role) {
  if (role === "clinician") return "Doctor";
  if (role === "patient") return "Patient";
  return "Speaker";
}

function renderTranscript() {
  const el = document.getElementById("liveTranscriptFeed");
  if (!el) return;

  const hasItems = appState.transcript.length > 0 || Boolean(appState.liveInterim?.text);
  if (!hasItems) {
    el.innerHTML =
      '<div style="padding:1.8rem 0.75rem;text-align:center;color:var(--ink-3);font-size:0.88rem;">Press <strong>Start Recording</strong> above and begin talking with your patient. Spoken words appear here live.</div>';
    return;
  }

  const parts = appState.transcript.map((seg) => {
    const pills = (seg.entities || [])
      .map((e) => {
        const label = e.eligible ? `✓ ${escapeHtml(e.span_text)}` : `✕ ${escapeHtml(e.span_text)} (denied)`;
        return `<span class="pill ${e.eligible ? "pill-emerald" : "pill-crimson"}">${label}</span>`;
      })
      .join("");
    const roleCls = seg.role === "clinician" ? "clinician" : "patient";
    const nextRole = seg.role === "clinician" ? "patient" : "clinician";
    return `
      <div class="speech-bubble ${roleCls}">
        <div class="bubble-meta">
          <button type="button" class="role-toggle-pill" data-seg-id="${seg.id}" data-next-role="${nextRole}" title="Click to switch between Doctor and Patient">
            ${formatSpeakerDisplay(seg.role)} ⇄
          </button>
          <span class="mono">${formatMmSs(seg.start_ms)}</span>
        </div>
        <div>${escapeHtml(seg.text_redacted)}</div>
        ${pills ? `<div class="bubble-entities">${pills}</div>` : ""}
      </div>`;
  });

  if (appState.liveInterim && appState.liveInterim.text) {
    parts.push(`
      <div class="speech-bubble live-interim" id="liveSpeakingBubble">
        <div class="bubble-meta">
          <span style="color:var(--emerald);font-weight:700;">● Speaking (${formatSpeakerDisplay(appState.liveInterim.role)})...</span>
          <span class="mono">${formatMmSs(appState.visitRecordingMs)}</span>
        </div>
        <div>${escapeHtml(appState.liveInterim.text)}</div>
      </div>`);
  }

  el.innerHTML = parts.join("");
  el.scrollTop = el.scrollHeight;

  el.querySelectorAll(".role-toggle-pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const segId = btn.getAttribute("data-seg-id");
      const nextRole = btn.getAttribute("data-next-role");
      if (!appState.activeSession || !segId || !nextRole) return;
      try {
        await apiFetch(`/v1/sessions/${appState.activeSession.id}/segments/${segId}/role`, {
          method: "PATCH",
          body: JSON.stringify({ role: nextRole }),
        });
        await refreshActiveSessionData();
      } catch (err) {
        showBanner(err.message, "error");
      }
    });
  });
}

function showSpeakerConfirmBanner(msg) {
  const banner = document.getElementById("speakerPromptBanner");
  if (!banner) return;
  const speakers = Object.keys(msg.samples || {});
  if (speakers.length < 2) return;
  banner.innerHTML = `
    <div style="display:flex;flex-direction:column;gap:0.45rem;width:100%;">
      <strong style="font-size:0.84rem;">Two voices detected — Who is the Doctor?</strong>
      <div style="display:flex;gap:0.45rem;flex-wrap:wrap;">
        ${speakers
          .map(
            (sp) => `
          <button type="button" class="btn btn-primary confirm-sp-btn" style="min-height:36px;font-size:0.78rem;" data-sp="${sp}">
            Doctor said: &ldquo;${escapeHtml((msg.samples[sp] || "").slice(0, 36))}&hellip;&rdquo;
          </button>`,
          )
          .join("")}
      </div>
    </div>`;
  banner.classList.remove("hidden");

  banner.querySelectorAll(".confirm-sp-btn").forEach((b) => {
    b.addEventListener("click", () => {
      const sp = Number(b.getAttribute("data-sp"));
      if (appState.liveWs?.readyState === WebSocket.OPEN) {
        appState.liveWs.send(JSON.stringify({ type: "speaker.confirm", clinician_speaker: sp }));
      }
      banner.classList.add("hidden");
      showBanner("Speaker roles confirmed — Doctor & Patient bubbles updated.", "ok");
    });
  });
}

function renderCards() {
  const listEl = document.getElementById("liveCardsList");
  const quietBadge = document.getElementById("quietBadge");
  const unrevPill = document.getElementById("unreviewedPill");
  const dxCountPill = document.getElementById("dxCountPill");

  const pending = appState.suggestions.filter((s) => s.status === "proposed" || s.status === "unreviewed");
  const visible = appState.suggestions.filter((s) => s.status !== "declined");
  if (quietBadge) quietBadge.textContent = String(pending.length);
  if (unrevPill) unrevPill.textContent = String(pending.length);
  if (dxCountPill) dxCountPill.textContent = `${visible.length} detected`;
  if (!listEl) return;

  if (appState.quietMode) {
    listEl.innerHTML = `<div class="dx-floating-card"><strong>Quiet Mode On</strong><p style="margin:0.35rem 0 0;font-size:0.86rem;color:var(--ink-2);">${pending.length} suggested diagnosis card(s) held quietly for end-of-visit review.</p></div>`;
    return;
  }

  if (!visible.length) {
    listEl.innerHTML =
      '<div style="padding:1.8rem 0.75rem;text-align:center;color:var(--ink-3);font-size:0.88rem;">Suggested ICD-10 diagnoses appear here automatically as symptoms are discussed.</div>';
    return;
  }

  listEl.innerHTML = visible
    .map(
      (c) => `
      <div class="dx-floating-card ${c.status === "accepted" ? "accepted" : ""}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
          <strong class="mono" style="font-size:1.05rem;color:var(--emerald);">${escapeHtml(c.code)}</strong>
          <span class="pill ${c.is_primary ? "pill-emerald" : "pill-ochre"}">
            ${c.is_primary ? "Primary Diagnosis" : c.status === "accepted" ? "Accepted" : "Needs Review"} &middot; ${Math.round(c.confidence * 100)}%
          </span>
        </div>
        <div class="dx-quote-pill">&ldquo;${escapeHtml(c.evidence_quote)}&rdquo;</div>
        <div class="dx-btn-row">
          <button type="button" class="btn btn-primary card-act-btn" data-id="${c.id}" data-act="accept">
            ${c.status === "accepted" ? "✓ Accepted" : "Accept"}
          </button>
          <button type="button" class="btn card-act-btn" data-id="${c.id}" data-act="primary">
            ${c.is_primary ? "Primary #1" : "Make Primary"}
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
      if (!appState.activeSession || !id) return;
      try {
        await apiFetch(`/v1/sessions/${appState.activeSession.id}/suggestions/${id}/decide`, {
          method: "POST",
          body: JSON.stringify({
            decision: act === "decline" ? "decline" : "accept",
            is_primary: act === "primary",
            at_ms: appState.visitRecordingMs,
          }),
        });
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
  const label = CPT_LABELS[prop.cpt_code] || prop.label || "Therapy Activity";
  bannerEl.innerHTML = `
    <span><strong>Heard ${escapeHtml(label)} (${escapeHtml(prop.cpt_code)})</strong> &mdash; start separate timer?</span>
    <button type="button" class="btn btn-primary" style="min-height:36px;font-size:0.78rem;" id="confirmDetectedSvcBtn">Start Timer</button>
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

  const running = (prev.active_services || []).find((s) => s.status === "running");
  document.querySelectorAll(".service-pad").forEach((pad) => {
    pad.classList.toggle("running", Boolean(running && pad.getAttribute("data-cpt") === running.cpt_code));
  });

  const linesBox = document.getElementById("liveBillingLines");
  if (linesBox) {
    const svcs = prev.active_services || [];
    if (prev.lines && prev.lines.length) {
      linesBox.innerHTML = prev.lines
        .map((ln) => {
          const ptrs = (ln.diagnosis_pointers || []).map((p) => p.icd_code).join(", ");
          const title = CPT_LABELS[ln.cpt_code] || "Therapy Service";
          return `
            <div class="billing-line-row">
              <div>
                <strong>${escapeHtml(title)}</strong> <span class="mono" style="color:var(--emerald);font-size:0.78rem;">${escapeHtml(ln.cpt_code)}</span>
                <div style="font-size:0.76rem;color:var(--ink-3);">
                  ${ln.minutes}m billed &middot; Modifiers: ${(ln.modifiers || []).join(", ") || "None"}${ptrs ? ` &middot; Dx: ${escapeHtml(ptrs)}` : ""}
                </div>
              </div>
              <span class="pill pill-emerald mono">${ln.units} unit${ln.units === 1 ? "" : "s"}</span>
            </div>`;
        })
        .join("");
    } else if (svcs.length) {
      linesBox.innerHTML = svcs
        .map((s) => {
          const durMs = (s.end_ms != null ? s.end_ms : appState.visitRecordingMs) - s.start_ms;
          return `
            <div class="billing-line-row">
              <div>
                <strong>${escapeHtml(CPT_LABELS[s.cpt_code] || s.cpt_code)}</strong>
                <div style="font-size:0.76rem;color:var(--ink-3);">
                  ${formatMmSs(s.start_ms)} &rarr; ${s.end_ms != null ? formatMmSs(s.end_ms) : "running"} (${formatMmSs(durMs)})
                </div>
              </div>
              <span class="pill">${s.status === "running" ? "Running" : "Logged"}</span>
            </div>`;
        })
        .join("");
    } else {
      linesBox.innerHTML =
        '<div style="font-size:0.84rem;color:var(--ink-3);text-align:center;padding:0.75rem;">No hands-on therapy activities timed yet. Tap an activity pad above to start its timer.</div>';
    }
  }

  const tieBox = document.getElementById("liveTieBox");
  const tieLabel = document.getElementById("liveTieLabel");
  if (tieBox && tieLabel) {
    if (prev.tie_broken_codes && prev.tie_broken_codes.length > 1) {
      tieLabel.textContent = `Equal remainder tie across ${prev.tie_broken_codes.join(", ")}`;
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
            `<span class="pill ${w.modifier_indicator === 0 ? "pill-crimson" : "pill-ochre"}" style="margin-top:0.35rem;">Pairing Check: ${w.column1_code} + ${w.column2_code}</span>`,
        )
        .join(" ");
    } else {
      ncciBox.textContent = "Compliance check clear · No overlapping therapy timers.";
    }
  }

  const track = document.getElementById("kymoRibbonTrack");
  if (track) {
    const svcs = prev.active_services || [];
    if (!svcs.length) {
      track.innerHTML =
        '<span style="padding:0 0.9rem;font-size:0.78rem;color:var(--ink-3);">Separate treatment activity blocks appear here once therapy starts</span>';
    } else {
      const totalSpan = Math.max(
        1,
        ...svcs.map((s) => (s.end_ms != null ? s.end_ms : Math.max(s.start_ms + 30_000, appState.visitRecordingMs))),
      );
      track.innerHTML = svcs
        .map((s) => {
          const endVal = s.end_ms != null ? s.end_ms : Math.max(s.start_ms + 30_000, appState.visitRecordingMs);
          const durStr = formatMmSs(endVal - s.start_ms);
          const pct = Math.max(16, Math.round(((endVal - s.start_ms) / totalSpan) * 100));
          const cls = ["97110", "97140", "97116", "97530"].includes(s.cpt_code) ? `c${s.cpt_code}` : "cother";
          return `<div class="ribbon-seg ${cls}" style="width:${pct}%;">${s.cpt_code} · ${durStr}</div>`;
        })
        .join("");
    }
  }
}

async function submitUtterance(role, text) {
  if (!appState.activeSession || !text.trim()) return;
  const startMs = appState.visitRecordingMs;
  const endMs = startMs + 4_500;
  setPipelineStatus("Analyzing spoken turn for clinical findings and therapy cues...");
  try {
    const res = await apiFetch(`/v1/sessions/${appState.activeSession.id}/utterance`, {
      method: "POST",
      body: JSON.stringify({ role, text: text.trim(), start_ms: startMs, end_ms: endMs }),
    });
    appState.visitRecordingMs = Math.max(appState.visitRecordingMs, endMs);
    if (res.service_proposal) showServiceProposalBanner(res.service_proposal);
    const cardsFound = (res.emitted_cards || []).map((c) => c.code);
    setPipelineStatus(
      cardsFound.length
        ? `Added to conversation — suggested diagnosis: ${cardsFound.join(", ")}.`
        : "Added to conversation and saved securely.",
    );
    await refreshActiveSessionData();
  } catch (err) {
    showBanner(err.message, "error");
    setPipelineStatus(`Could not save turn: ${err.message}`);
  }
}

async function startServiceTimer(cptCode, startMs, source = "manual") {
  if (!appState.activeSession) return;
  const effectiveStart = Math.max(0, Math.round(startMs));
  try {
    await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/start`, {
      method: "POST",
      body: JSON.stringify({ cpt_code: cptCode, start_ms: effectiveStart, source }),
    });
    const label = CPT_LABELS[cptCode] || cptCode;
    showBanner(`Started ${label} (${cptCode}) timer.`, "ok");
    setPipelineStatus(`${label} (${cptCode}) timer running separately from visit recording.`);
    await refreshActiveSessionData();
    ensureClockTickerRunning();
  } catch (err) {
    showBanner(err.message, "error");
  }
}

function stopLiveRecording(finalizeSession = false) {
  appState.isRecording = false;
  appState.recordingMode = null;
  appState.liveInterim = null;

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
      // Only send `finalize` when actually finishing the visit — NOT when temporarily stopping the mic!
      if (finalizeSession && appState.liveWs.readyState === WebSocket.OPEN) {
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
  if (appState.muteGainNode) {
    try {
      appState.muteGainNode.disconnect();
    } catch {
      /* ignore */
    }
    appState.muteGainNode = null;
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

  stopClockTickerIfIdle();
  renderTranscript();
  syncRecordButtonsUi();
  startLiveMicWaveformLoop();
}

async function startBrowserWebSpeechFallback() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    setPipelineStatus("Microphone active — Deepgram is required in this browser for automatic speech-to-text.");
    return;
  }

  appState.recordingMode = "webspeech";
  syncRecordButtonsUi();
  setPipelineStatus("Listening via browser speech recognition — speak clearly into your microphone.");

  const rec = new SpeechRec();
  rec.continuous = true;
  rec.interimResults = true;
  rec.lang = "en-US";

  rec.onresult = (event) => {
    let interimStr = "";
    const activeRole = document.getElementById("uttRole")?.value || "patient";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const transcript = event.results[i][0].transcript;
      if (event.results[i].isFinal) {
        appState.liveInterim = null;
        renderTranscript();
        submitUtterance(activeRole, transcript.trim());
      } else {
        interimStr += transcript;
      }
    }
    if (interimStr) {
      appState.liveInterim = { role: activeRole, speaker: 0, text: interimStr };
      renderTranscript();
    }
  };

  rec.onerror = (ev) => {
    if (ev.error !== "no-speech" && ev.error !== "aborted") {
      setPipelineStatus(`Browser speech notice (${ev.error}).`);
    }
  };

  rec.onend = () => {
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
  setPipelineStatus(`Connecting encrypted audio stream to Deepgram ${appState.asrStatus.deepgram_model}...`);

  await audioCtx.audioWorklet.addModule("/web/src/audio/pcm16_worklet.js");
  const workletNode = new AudioWorkletNode(audioCtx, "anamnesis-pcm16-worklet");
  // CRITICAL: Connect through a 0-gain node to audioCtx.destination so Chromium/Firefox
  // ALWAYS pulls the AudioWorklet render quantum without producing any speaker feedback!
  const muteGain = audioCtx.createGain();
  muteGain.gain.value = 0.0;
  micSource.connect(workletNode);
  workletNode.connect(muteGain);
  muteGain.connect(audioCtx.destination);

  appState.workletNode = workletNode;
  appState.muteGainNode = muteGain;

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/v1/ws/sessions/${appState.activeSession.id}`);
  ws.binaryType = "arraybuffer";
  appState.liveWs = ws;

  let wsReady = false;
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "auth", access_token: appState.accessToken, last_seen_seq: 0 }));
  };

  workletNode.port.onmessage = (evt) => {
    if (!appState.isRecording || !wsReady || ws.readyState !== WebSocket.OPEN || appState.paused) return;
    ws.send(evt.data);
    appState.pcmFramesSent += 1;
  };

  ws.onmessage = async (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "session.ready") {
      wsReady = true;
      setPipelineStatus(`Live with Deepgram ${appState.asrStatus.deepgram_model} — speak normally, words appear below in real time.`);
    } else if (msg.type === "transcript.interim") {
      appState.liveInterim = {
        role: msg.role || "patient",
        speaker: msg.speaker ?? 0,
        text: msg.text || "",
      };
      renderTranscript();
    } else if (msg.type === "transcript.final") {
      // Immediately lock the spoken bubble into the conversation feed (0ms perceived delay!)
      appState.liveInterim = null;
      appState.transcript.push({
        id: msg.segment_id,
        seq: msg.seq,
        speaker: msg.speaker,
        role: msg.role,
        start_ms: msg.start_ms,
        end_ms: msg.end_ms,
        text_redacted: msg.text,
        entities: [],
      });
      renderTranscript();
      setPipelineStatus("Checking conversation for symptoms and therapy cues...");

      try {
        const analysis = await apiFetch(
          `/v1/sessions/${appState.activeSession.id}/segments/${msg.segment_id}/analyze`,
          { method: "POST" },
        );
        if (analysis.service_proposal) showServiceProposalBanner(analysis.service_proposal);
        const codes = (analysis.emitted_cards || []).map((c) => c.code);
        setPipelineStatus(
          codes.length
            ? `Suggested diagnosis detected: ${codes.join(", ")}.`
            : `Live with Deepgram ${appState.asrStatus.deepgram_model} — listening...`,
        );
      } catch (err) {
        setPipelineStatus(`Saved speech turn (${err.message})`);
      }
      await refreshActiveSessionData();
    } else if (msg.type === "speaker.role_prompt") {
      showSpeakerConfirmBanner(msg);
    } else if (msg.type === "speaker.roles_updated") {
      await refreshActiveSessionData();
    } else if (msg.type === "gateway.degraded") {
      showBanner(`Deepgram stream interrupted (${msg.reason}) — switching to fallback speech mode.`, "error");
      ws.close();
      await startBrowserWebSpeechFallback();
    }
  };

  ws.onclose = (ev) => {
    if (appState.isRecording && !wsReady) {
      const reason = ev.reason || `code ${ev.code}`;
      showBanner(`Live transcription disconnected (${reason}). Falling back to browser speech.`, "error");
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
    stopLiveRecording(false);
    setPipelineStatus("Recording stopped. Press Resume Recording anytime, or proceed to Finish & Sign.");
    return;
  }

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone access requires http://localhost or HTTPS.");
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
    appState.paused = false;

    // Immediately start the Visit Recording Stopwatch & 60fps mic waveform!
    ensureClockTickerRunning();
    startLiveMicWaveformLoop();
    syncRecordButtonsUi();

    if (appState.asrStatus.deepgram_configured) {
      await startDeepgramAudioWorkletPipeline(audioCtx, micSource);
    } else {
      await startBrowserWebSpeechFallback();
    }
  } catch (err) {
    stopLiveRecording(false);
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
      metaEl.textContent = `${rev.llm_review_findings.length} verified finding(s) surfaced · ${rev.caged_rejected_count} ungrounded proposal(s) blocked · ${rev.contradiction_flags.length} contradiction flag(s).`;
    }
    if (listEl) {
      if (!rev.llm_review_findings.length) {
        listEl.innerHTML =
          '<div style="font-size:0.86rem;color:var(--ink-3);">All high-confidence findings from this visit have been reviewed.</div>';
      } else {
        listEl.innerHTML = rev.llm_review_findings
          .map(
            (f) => `
          <div class="dx-floating-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span><strong class="mono" style="color:var(--emerald);">${escapeHtml(f.code)}</strong> ${escapeHtml(f.label)}</span>
              <span class="pill pill-emerald">${Math.round(f.confidence * 100)}% Verified</span>
            </div>
            <div class="dx-quote-pill">&ldquo;${escapeHtml(f.evidence_quote)}&rdquo;</div>
            <div style="font-size:0.8rem;color:var(--ink-3);">${escapeHtml(f.rationale)}</div>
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
            <span class="pill pill-emerald mono">${escapeHtml(ev.action)}</span>
            <span style="font-size:0.82rem;color:var(--ink-2);">${escapeHtml(ev.entity_type)} ${ev.entity_id ? ev.entity_id.slice(0, 8) : ""}</span>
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
        throw new Error(p.detail || `Sign-in failed (HTTP ${res.status})`);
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
  document.getElementById("goReviewBtn")?.addEventListener("click", () => {
    if (appState.isRecording) stopLiveRecording(true);
    switchView("review");
  });
  document.getElementById("refreshQueueBtn")?.addEventListener("click", bootstrapClinic);
  document.getElementById("refreshAuditBtn")?.addEventListener("click", loadAuditLedger);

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
      showBanner(`Added patient ${mrn.toUpperCase()}.`, "ok");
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
  document.getElementById("heroRecordBtn")?.addEventListener("click", toggleRealMicrophoneStream);

  document.getElementById("pauseToggleBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession) return;
    const sid = appState.activeSession.id;
    try {
      if (!appState.paused) {
        await apiFetch(`/v1/sessions/${sid}/pause`, {
          method: "POST",
          body: JSON.stringify({ at_ms: appState.visitRecordingMs }),
        });
        if (appState.liveWs?.readyState === WebSocket.OPEN) {
          appState.liveWs.send(JSON.stringify({ type: "pause" }));
        }
        appState.paused = true;
        showBanner("Visit paused — break time will be subtracted from billable minutes.", "ok");
      } else {
        await apiFetch(`/v1/sessions/${sid}/resume`, {
          method: "POST",
          body: JSON.stringify({ at_ms: appState.visitRecordingMs + 1000 }),
        });
        if (appState.liveWs?.readyState === WebSocket.OPEN) {
          appState.liveWs.send(JSON.stringify({ type: "resume" }));
        }
        appState.paused = false;
        appState.lastTickPerfMs = performance.now();
        showBanner("Visit resumed.", "ok");
      }
      updateDualTimersUi();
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
      if (cpt) startServiceTimer(cpt, appState.visitRecordingMs, "manual");
    });
  });

  document.getElementById("advance10mBtn")?.addEventListener("click", async () => {
    appState.visitRecordingMs += 600_000;
    updateDualTimersUi();
    await refreshActiveSessionData();
  });

  document.getElementById("stopActiveSvcBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession || !appState.billingPreview) return;
    const running = (appState.billingPreview.active_services || []).find((s) => s.status === "running");
    if (!running) return showBanner("No activity timer is currently running.", "error");
    try {
      const endMs = Math.max(Number(running.start_ms) + 1_000, appState.visitRecordingMs);
      appState.visitRecordingMs = endMs;
      await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/${running.id}/stop`, {
        method: "POST",
        body: JSON.stringify({ end_ms: endMs }),
      });
      showBanner(`Stopped ${CPT_LABELS[running.cpt_code] || running.cpt_code} timer.`, "ok");
      await refreshActiveSessionData();
      stopClockTickerIfIdle();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("openEditSvcBtn")?.addEventListener("click", () => {
    const svcs = appState.billingPreview?.active_services || [];
    if (!svcs.length) return showBanner("No therapy activities timed yet.", "error");
    const sel = document.getElementById("editSvcSelect");
    if (sel) {
      sel.innerHTML = svcs
        .map(
          (s) =>
            `<option value="${s.id}">${CPT_LABELS[s.cpt_code] || s.cpt_code} (${s.cpt_code}) · ${formatMmSs(s.start_ms)} – ${s.end_ms != null ? formatMmSs(s.end_ms) : "running"}</option>`,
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
      showBanner("Activity time updated.", "ok");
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
      showBanner(`Priority updated: ${rotated.join(" > ")}`, "ok");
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
          <div><strong class="mono" style="color:var(--emerald);">${escapeHtml(item.code)}</strong> <span style="font-size:0.86rem;">${escapeHtml(item.label)}</span></div>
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
                evidence_quote: "Clinician manual addition",
                at_ms: appState.visitRecordingMs,
              }),
            });
            showBanner(`Added ${code}.`, "ok");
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
      return showBanner("Please check the attestation box before signing.", "error");
    }
    try {
      const capsule = await apiFetch(`/v1/sessions/${appState.activeSession.id}/billing/finalize`, {
        method: "POST",
        body: JSON.stringify({ clinician_attestation: true, as_of_ms: appState.visitRecordingMs }),
      });
      appState.lastCapsule = capsule;
      const pre = document.getElementById("capsuleJsonPre");
      if (pre) {
        pre.textContent = JSON.stringify(capsule, null, 2);
        pre.classList.remove("hidden");
      }
      document.getElementById("downloadCapsuleBtn")?.classList.remove("hidden");
      showBanner(`Claim v${capsule.claim_version} signed & sealed.`, "ok");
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

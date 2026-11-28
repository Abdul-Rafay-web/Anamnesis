/**
 * Clinical Workspace Controller (`web/src/app/clinical_app.js`).
 *
 * Clean, clinician-first workflow:
 *   1. Schedule -> Confirm Patient Consent -> Encounter Room.
 *   2. Live Encounter Room:
 *      - Visit Recording (`#visitRecordingClock`): captures live voice continuously while
 *        diagnoses & voice-detected activity transitions run in parallel.
 *      - Separate Treatment Activity Timer (`#activeActivityClock`): counts hands-on therapy
 *        independently; selecting a new activity automatically stops the previous one cleanly.
 *      - Ending/Stopping Recording stops any open activity timer and transitions directly to
 *        the interactive SOAP Note, Confirmed Findings & Itemized Insurance Bill Sign-Off studio.
 *   3. Interactive Sign-Off Studio:
 *      - Editable S / O / A / P clinical note cards + Confirmed Diagnoses + Itemized Bill +
 *        Digital Sign-Off receipt (zero raw JSON or technical vendor labels exposed).
 */

const API_BASE = window.ANAMNESIS_API_BASE || "";

const CPT_LABELS = {
  "97110": "Therapeutic Exercise",
  "97140": "Manual Therapy",
  "97116": "Gait Training",
  "97530": "Therapeutic Activities",
  "97112": "Neuromuscular Re-education",
  "97535": "Self-Care Training",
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
  visitRecordingMs: 0,
  lastTickPerfMs: 0,
  paused: false,
  quietMode: false,
  suggestions: [],
  transcript: [],
  liveInterim: null,
  billingPreview: null,
  signoffData: null,
  lastCapsule: null,
  pendingConsentSessionId: null,
  // Live microphone & stream state
  isRecording: false,
  recordingMode: null,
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

function formatUsd(amount) {
  return `$${Number(amount || 0).toFixed(2)}`;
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
  showBanner._timer = setTimeout(() => el.classList.add("hidden"), 5500);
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
    phase += 0.045;
    const mid = h / 2;

    ctx.strokeStyle = "rgba(245, 242, 236, 0.28)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let x = 0; x <= w; x += 4) {
      const norm = x / w;
      const env = Math.sin(norm * Math.PI);
      const y = mid + Math.sin(phase * 0.9 + norm * 12) * (h * 0.24) * env;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.strokeStyle = "#E04F26";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let x = 0; x <= w; x += 3) {
      const norm = x / w;
      const env = Math.pow(Math.sin(norm * Math.PI), 1.25);
      const y = mid + (Math.sin(phase * 1.4 + norm * 20) * 0.65 + Math.cos(phase * 2.0 - norm * 9) * 0.35) * (h * 0.36) * env;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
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
    const bars = 12;
    const gap = w / bars;
    const mid = h / 2;

    if (appState.isRecording && appState.analyserNode && !appState.paused) {
      appState.analyserNode.getByteFrequencyData(freqBuf);
      for (let i = 0; i < bars; i++) {
        const raw = freqBuf[(i * 2) % freqBuf.length] / 255.0;
        const bh = Math.max(3, raw * (h - 4));
        ctx.fillStyle = raw > 0.45 ? "#E04F26" : "#E3B363";
        ctx.beginPath();
        ctx.roundRect(i * gap + 1.5, mid - bh / 2, Math.max(2.5, gap * 0.5), bh, 99);
        ctx.fill();
      }
      requestAnimationFrame(draw);
    } else {
      for (let i = 0; i < bars; i++) {
        ctx.fillStyle = "rgba(245, 242, 236, 0.22)";
        ctx.beginPath();
        ctx.roundRect(i * gap + 1.5, mid - 1.5, Math.max(2.5, gap * 0.5), 3, 99);
        ctx.fill();
      }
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
  const visitClk = document.getElementById("visitRecordingClock");
  if (visitClk) visitClk.textContent = formatMmSs(appState.visitRecordingMs);

  const recCap = document.getElementById("recordingStateCaption");
  if (recCap) {
    if (appState.paused) recCap.textContent = "Paused (excluded)";
    else if (appState.isRecording) recCap.textContent = "Listening live";
    else if (appState.visitRecordingMs > 0) recCap.textContent = "Paused / ended";
    else recCap.textContent = "Ready";
  }

  const orb = document.getElementById("micIndicator");
  if (orb) {
    orb.className = "live-orb";
    if (appState.paused) orb.classList.add("paused");
    else if (appState.isRecording) orb.classList.add("live");
  }

  const pBtn = document.getElementById("pauseToggleBtn");
  if (pBtn) pBtn.textContent = appState.paused ? "Resume Visit" : "Pause Visit";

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
    if (actMeta) actMeta.textContent = `Started at ${formatMmSs(running.start_ms)} · Tap another activity to switch automatically`;
    if (actClk) actClk.textContent = formatMmSs(elapsedMs);
    if (actState) actState.textContent = appState.paused ? "Paused" : "Active";
    stopBtn?.classList.remove("hidden");
  } else {
    actCard?.classList.remove("activity-running");
    if (actName) actName.textContent = "No activity running";
    if (actMeta) actMeta.textContent = "Select a therapy activity below when hands-on care begins";
    if (actClk) actClk.textContent = "00:00";
    if (actState) actState.textContent = "Idle";
    stopBtn?.classList.add("hidden");
  }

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
    if (!appState.paused && (appState.isRecording || hasRunningActivity)) {
      appState.visitRecordingMs += delta;
      updateDualTimersUi();

      appState.billingSyncCounter += delta;
      if (hasRunningActivity && appState.billingSyncCounter >= 12_000) {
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
    if (heroLbl) heroLbl.textContent = "End Visit";
    if (tag) {
      tag.textContent = "Listening";
      tag.className = "pill pill-danger";
    }
  } else {
    heroBtn?.classList.remove("recording");
    if (heroLbl) heroLbl.textContent = appState.visitRecordingMs > 0 ? "Resume" : "Start Recording";
    if (tag) {
      tag.textContent = "Ready";
      tag.className = "pill";
    }
  }
  updateDualTimersUi();
  updateJourneySteps();
}

function switchView(viewName) {
  const map = { queue: "viewQueue", live: "viewLive", review: "viewReview" };
  Object.entries(map).forEach(([k, id]) => {
    document.getElementById(id)?.classList.toggle("hidden", k !== viewName);
  });
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-view") === viewName);
  });
  if (viewName === "live") startLiveMicWaveformLoop();
  if (viewName === "review" && appState.activeSession) loadSignoffAndSoapStudio();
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
      ? appState.patients.map((p) => `<option value="${p.id}">${escapeHtml(p.external_ref)}</option>`).join("")
      : '<option value="">Add a patient Chart ID below first</option>';
  }
  const payerOpts = appState.payers
    .map((p) => `<option value="${p.id}">${escapeHtml(p.name)} (${p.timed_rule === "cms_8_minute" ? "Medicare 8-Min" : "Commercial Rule"})</option>`)
    .join("");
  if (payerSel) payerSel.innerHTML = payerOpts;
  if (consentPayerSel) consentPayerSel.innerHTML = payerOpts;

  if (csSel) {
    csSel.innerHTML = appState.codeSets
      .map((cs) => `<option value="${cs.id}">${escapeHtml(cs.name.replaceAll("_", " "))}</option>`)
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
      '<div style="padding:1.5rem;text-align:center;color:var(--ink-3);font-size:0.9rem;">No visits scheduled today. Start a new visit on the left.</div>';
    return;
  }

  box.innerHTML = appState.sessions
    .map((s) => {
      const consented = Boolean(s.consent_at && s.payer_id);
      const mrn = patMap[s.patient_id] || s.patient_id.slice(0, 8);
      const payerName = payerMap[s.payer_id] || "Insurance unassigned";
      const statusLabel = s.status === "finalized" ? "Signed" : s.status === "ended" ? "Ready to Sign" : s.status;
      return `
      <div class="encounter-row-card">
        <div>
          <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.25rem;flex-wrap:wrap;">
            <strong class="mono" style="font-size:0.95rem;">${escapeHtml(mrn)}</strong>
            <span class="pill ${s.status === "live" ? "pill-brand" : s.status === "finalized" ? "pill-amber" : ""}">${escapeHtml(statusLabel)}</span>
            ${consented ? '<span class="pill pill-brand">Consented</span>' : '<span class="pill pill-danger">Consent Needed</span>'}
          </div>
          <div style="font-size:0.8rem;color:var(--ink-3);">
            ${s.discipline.toUpperCase()} &middot; ${escapeHtml(payerName)} &middot; Duration ${formatMmSs(s.audio_ms || 0)}
          </div>
        </div>
        <button type="button" class="btn ${consented ? "btn-primary" : ""} open-sess-btn" style="min-height:40px;font-size:0.82rem;" data-id="${s.id}">
          ${s.status === "finalized" ? "View Chart" : consented ? "Open Room →" : "Confirm Consent"}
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
  appState.signoffData = null;

  document.getElementById("pauseToggleBtn")?.removeAttribute("disabled");
  document.getElementById("goReviewBtn")?.removeAttribute("disabled");
  document.getElementById("speakerPromptBanner")?.classList.add("hidden");
  document.getElementById("serviceProposalBanner")?.classList.add("hidden");
  document.getElementById("signedReceiptCard")?.classList.add("hidden");
  document.getElementById("signoffActionCard")?.classList.remove("hidden");

  const patRef =
    appState.patients.find((p) => p.id === sess.patient_id)?.external_ref || sess.patient_id.slice(0, 8);
  const payerObj = appState.payers.find((p) => p.id === sess.payer_id);
  const titleEl = document.getElementById("activeVisitTitle");
  const capEl = document.getElementById("activeVisitCaption");
  if (titleEl) titleEl.textContent = patRef;
  if (capEl) capEl.textContent = `${payerObj?.name || "Insurance"} · ${sess.discipline.toUpperCase()} Visit`;

  const livePill = document.getElementById("liveStatusPill");
  if (livePill) livePill.textContent = sess.status === "finalized" ? "SIGNED" : sess.status.toUpperCase();

  syncRecordButtonsUi();
  if (sess.status === "finalized") {
    await refreshActiveSessionData();
    switchView("review");
    return;
  }

  switchView("live");
  setPipelineStatus("Press Start Recording to listen. Stopping recording ends the visit and drafts your SOAP note & bill.");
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
    showBanner(`Could not refresh visit: ${err.message}`, "error");
  }
}

function renderTranscript() {
  const el = document.getElementById("liveTranscriptFeed");
  if (!el) return;

  const hasItems = appState.transcript.length > 0 || Boolean(appState.liveInterim?.text);
  if (!hasItems) {
    el.innerHTML =
      '<div style="padding:1.8rem 0.75rem;text-align:center;color:var(--ink-3);font-size:0.88rem;">Press <strong>Start Recording</strong> above and speak naturally with your patient. Conversation appears here live.</div>';
    return;
  }

  const parts = appState.transcript.map((seg) => {
    const pills = (seg.entities || [])
      .map((e) => {
        const label = e.eligible ? `✓ ${escapeHtml(e.span_text)}` : `✕ ${escapeHtml(e.span_text)} (ruled out)`;
        return `<span class="pill ${e.eligible ? "pill-brand" : "pill-danger"}">${label}</span>`;
      })
      .join("");
    const roleCls = seg.role === "clinician" ? "clinician" : "patient";
    const nextRole = seg.role === "clinician" ? "patient" : "clinician";
    return `
      <div class="speech-bubble ${roleCls}">
        <div class="bubble-meta">
          <button type="button" class="role-toggle-pill" data-seg-id="${seg.id}" data-next-role="${nextRole}" title="Tap to switch between Doctor and Patient">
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
          <span style="color:var(--brand);font-weight:700;">● Speaking (${formatSpeakerDisplay(appState.liveInterim.role)})...</span>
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
      <strong style="font-size:0.84rem;">Two voices detected &mdash; Who is the Doctor?</strong>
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
      showBanner("Speaker roles saved.", "ok");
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
    listEl.innerHTML = `<div class="dx-floating-card"><strong>Privacy Screen Active</strong><p style="margin:0.35rem 0 0;font-size:0.86rem;color:var(--ink-2);">${pending.length} diagnosis suggestion(s) hidden until sign-off.</p></div>`;
    return;
  }

  if (!visible.length) {
    listEl.innerHTML =
      '<div style="padding:1.6rem 0.75rem;text-align:center;color:var(--ink-3);font-size:0.88rem;">Detected diagnoses appear here in real time as symptoms are discussed.</div>';
    return;
  }

  listEl.innerHTML = visible
    .map(
      (c) => `
      <div class="dx-floating-card ${c.status === "accepted" ? "accepted" : ""}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
          <strong class="mono" style="font-size:1.05rem;color:var(--brand);">${escapeHtml(c.code)}</strong>
          <span class="pill ${c.is_primary ? "pill-brand" : "pill-amber"}">
            ${c.is_primary ? "Primary" : c.status === "accepted" ? "Confirmed" : "Suggested"} &middot; ${Math.round(c.confidence * 100)}%
          </span>
        </div>
        <div class="dx-quote-pill">&ldquo;${escapeHtml(c.evidence_quote)}&rdquo;</div>
        <div class="dx-btn-row">
          <button type="button" class="btn btn-primary card-act-btn" data-id="${c.id}" data-act="accept">
            ${c.status === "accepted" ? "✓ Confirmed" : "Confirm"}
          </button>
          <button type="button" class="btn card-act-btn" data-id="${c.id}" data-act="primary">
            ${c.is_primary ? "Primary #1" : "Set Primary"}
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
  const running = (appState.billingPreview?.active_services || []).find((s) => s.status === "running");
  const actionWord = running && running.cpt_code !== prop.cpt_code ? "Switch Timer" : "Start Timer";
  bannerEl.innerHTML = `
    <span><strong>Detected ${escapeHtml(label)} (${escapeHtml(prop.cpt_code)})</strong> &mdash; ${running && running.cpt_code !== prop.cpt_code ? `stop ${escapeHtml(running.cpt_code)} &amp; start?` : "start separate timer?"}</span>
    <button type="button" class="btn btn-primary" style="min-height:36px;font-size:0.78rem;" id="confirmDetectedSvcBtn">${actionWord}</button>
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
  if (badge) badge.textContent = prev.timed_rule === "cms_8_minute" ? "Medicare 8-Min" : "Commercial Rule";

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
          const title = CPT_LABELS[ln.cpt_code] || "Therapy Procedure";
          return `
            <div class="billing-line-row">
              <div>
                <strong>${escapeHtml(title)}</strong> <span class="mono" style="color:var(--brand);font-size:0.78rem;">${escapeHtml(ln.cpt_code)}</span>
                <div style="font-size:0.76rem;color:var(--ink-3);">${ln.minutes} min billed &middot; Modifiers: ${(ln.modifiers || []).join(", ") || "None"}</div>
              </div>
              <span class="pill pill-brand mono">${ln.units} unit${ln.units === 1 ? "" : "s"}</span>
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
                  ${formatMmSs(s.start_ms)} &rarr; ${s.end_ms != null ? formatMmSs(s.end_ms) : "active"} (${formatMmSs(durMs)})
                </div>
              </div>
              <span class="pill">${s.status === "running" ? "Running" : "Logged"}</span>
            </div>`;
        })
        .join("");
    } else {
      linesBox.innerHTML =
        '<div style="font-size:0.84rem;color:var(--ink-3);text-align:center;padding:0.65rem;">No hands-on therapy timed yet. Select an activity above when treatment starts.</div>';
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

  const track = document.getElementById("kymoRibbonTrack");
  if (track) {
    const svcs = prev.active_services || [];
    if (!svcs.length) {
      track.innerHTML =
        '<span style="padding:0 0.9rem;font-size:0.78rem;color:var(--ink-3);">Hands-on treatment blocks appear here once therapy begins</span>';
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
  setPipelineStatus("Updating conversation and checking clinical findings...");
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
        ? `Added note — detected diagnosis: ${cardsFound.join(", ")}.`
        : "Added to visit conversation.",
    );
    await refreshActiveSessionData();
  } catch (err) {
    showBanner(err.message, "error");
  }
}

async function stopAnyRunningServiceTimer() {
  if (!appState.activeSession || !appState.billingPreview) return false;
  const running = (appState.billingPreview.active_services || []).find((s) => s.status === "running");
  if (!running) return false;
  const endMs = Math.max(Number(running.start_ms) + 1_000, appState.visitRecordingMs);
  appState.visitRecordingMs = endMs;
  await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/${running.id}/stop`, {
    method: "POST",
    body: JSON.stringify({ end_ms: endMs }),
  });
  return true;
}

async function startServiceTimer(cptCode, requestedStartMs, source = "manual") {
  if (!appState.activeSession) return;
  const svcs = appState.billingPreview?.active_services || [];
  const running = svcs.find((s) => s.status === "running");

  // If clicking the exact same already-running activity pill -> toggle/stop it cleanly!
  if (running && running.cpt_code === cptCode && source === "manual") {
    try {
      await stopAnyRunningServiceTimer();
      showBanner(`Stopped ${CPT_LABELS[cptCode] || cptCode}.`, "ok");
      await refreshActiveSessionData();
      stopClockTickerIfIdle();
    } catch (err) {
      showBanner(err.message, "error");
    }
    return;
  }

  // Guarantee start_ms is strictly greater than any running start_ms or previously closed end_ms
  // so switching to a new activity ALWAYS atomically stops the previous one with zero conflict!
  let minAllowedMs = 0;
  for (const s of svcs) {
    if (s.status === "running") minAllowedMs = Math.max(minAllowedMs, Number(s.start_ms) + 1_000);
    if (s.end_ms != null) minAllowedMs = Math.max(minAllowedMs, Number(s.end_ms));
  }
  const effectiveStart = Math.max(Math.round(requestedStartMs), appState.visitRecordingMs, minAllowedMs);
  appState.visitRecordingMs = effectiveStart;

  try {
    await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/start`, {
      method: "POST",
      body: JSON.stringify({ cpt_code: cptCode, start_ms: effectiveStart, source }),
    });
    const label = CPT_LABELS[cptCode] || cptCode;
    const switchedMsg = running
      ? `Stopped ${CPT_LABELS[running.cpt_code] || running.cpt_code} and started ${label}.`
      : `Started ${label} timer.`;
    showBanner(switchedMsg, "ok");
    setPipelineStatus(`${label} timer active while ambient listening continues in parallel.`);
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

async function endVisitAndGoToSignOff() {
  if (!appState.activeSession) return;
  stopLiveRecording(true);
  try {
    await stopAnyRunningServiceTimer();
  } catch {
    /* ignore if no running timer */
  }
  stopClockTickerIfIdle();
  await refreshActiveSessionData();
  switchView("review");
}

async function startBrowserWebSpeechFallback() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    setPipelineStatus("Microphone is active — listening...");
    return;
  }

  appState.recordingMode = "webspeech";
  syncRecordButtonsUi();
  setPipelineStatus("Listening live — speak naturally with your patient.");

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

function startServerlessChunkPipeline(workletNode) {
  appState.recordingMode = "serverless-chunk";
  syncRecordButtonsUi();
  setPipelineStatus("Listening live — conversation, diagnoses & therapy cues update automatically.");

  let chunkBuffers = [];
  let chunkSamples = 0;
  let maxPeak = 0;
  let chunkStartMs = appState.visitRecordingMs;

  workletNode.port.onmessage = async (evt) => {
    if (!appState.isRecording || appState.paused) return;
    const pcmBuf = evt.data;
    const view = new Int16Array(pcmBuf);
    for (let i = 0; i < view.length; i += 8) {
      const a = Math.abs(view[i]);
      if (a > maxPeak) maxPeak = a;
    }
    chunkBuffers.push(new Uint8Array(pcmBuf));
    chunkSamples += view.length;

    // Every ~2.2 seconds (35,200 samples @ 16 kHz), flush spoken audio to serverless backend
    if (chunkSamples >= 35200) {
      const totalBytes = chunkBuffers.reduce((acc, b) => acc + b.byteLength, 0);
      const merged = new Uint8Array(totalBytes);
      let offset = 0;
      for (const b of chunkBuffers) {
        merged.set(b, offset);
        offset += b.byteLength;
      }
      const peakSnap = maxPeak;
      const startSnap = chunkStartMs;
      const endSnap = appState.visitRecordingMs;
      chunkBuffers = [];
      chunkSamples = 0;
      maxPeak = 0;
      chunkStartMs = endSnap;

      // Skip pure silence frames (< ~1.2% full-scale peak)
      if (peakSnap < 400 || !appState.activeSession) return;

      try {
        const res = await fetch(
          `${API_BASE}/v1/sessions/${appState.activeSession.id}/audio-chunk?start_ms=${Math.round(startSnap)}&end_ms=${Math.max(Math.round(startSnap) + 500, Math.round(endSnap))}`,
          {
            method: "POST",
            headers: {
              Authorization: `Bearer ${appState.accessToken}`,
              "Content-Type": "application/octet-stream",
            },
            body: merged.buffer,
          },
        );
        if (res.ok) {
          const out = await res.json();
          if (out.transcribed) {
            if (out.service_proposal) showServiceProposalBanner(out.service_proposal);
            await refreshActiveSessionData();
          }
        }
      } catch {
        /* ignore transient network hiccup */
      }
    }
  };
}

async function startAmbientAudioPipeline(audioCtx, micSource) {
  appState.recordingMode = "ambient";
  appState.pcmFramesSent = 0;
  syncRecordButtonsUi();
  setPipelineStatus("Connecting live clinical transcription...");

  await audioCtx.audioWorklet.addModule("/web/src/audio/pcm16_worklet.js");
  const workletNode = new AudioWorkletNode(audioCtx, "anamnesis-pcm16-worklet");
  const muteGain = audioCtx.createGain();
  muteGain.gain.value = 0.0;
  micSource.connect(workletNode);
  workletNode.connect(muteGain);
  muteGain.connect(audioCtx.destination);

  appState.workletNode = workletNode;
  appState.muteGainNode = muteGain;

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsBase = API_BASE ? API_BASE.replace(/^http/i, "ws") : `${proto}//${window.location.host}`;
  const ws = new WebSocket(`${wsBase}/v1/ws/sessions/${appState.activeSession.id}`);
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
      setPipelineStatus("Listening live — conversation, diagnoses & therapy cues update automatically in parallel.");
    } else if (msg.type === "transcript.interim") {
      appState.liveInterim = {
        role: msg.role || "patient",
        speaker: msg.speaker ?? 0,
        text: msg.text || "",
      };
      renderTranscript();
    } else if (msg.type === "transcript.final") {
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

      try {
        const analysis = await apiFetch(
          `/v1/sessions/${appState.activeSession.id}/segments/${msg.segment_id}/analyze`,
          { method: "POST" },
        );
        if (analysis.service_proposal) showServiceProposalBanner(analysis.service_proposal);
        const codes = (analysis.emitted_cards || []).map((c) => c.code);
        if (codes.length) {
          setPipelineStatus(`Detected diagnosis: ${codes.join(", ")} — listening continues...`);
        }
      } catch {
        /* non-fatal analysis notice */
      }
      await refreshActiveSessionData();
    } else if (msg.type === "speaker.role_prompt") {
      showSpeakerConfirmBanner(msg);
    } else if (msg.type === "speaker.roles_updated") {
      await refreshActiveSessionData();
    } else if (msg.type === "gateway.degraded") {
      ws.close();
      await startBrowserWebSpeechFallback();
    }
  };

  ws.onclose = () => {
    if (appState.isRecording && !wsReady) {
      if (appState.asrStatus.deepgram_configured) {
        startServerlessChunkPipeline(workletNode);
      } else {
        startBrowserWebSpeechFallback();
      }
    }
  };
}

async function handleRecordHeroClick() {
  if (!appState.activeSession) {
    showBanner("Open a consented visit first.", "error");
    return;
  }
  // Clicking stop ends the live visit cleanly and transitions straight to SOAP Note & Sign-Off!
  if (appState.isRecording) {
    await endVisitAndGoToSignOff();
    return;
  }

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone access requires localhost or HTTPS.");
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

    ensureClockTickerRunning();
    startLiveMicWaveformLoop();
    syncRecordButtonsUi();

    if (appState.asrStatus.deepgram_configured) {
      await startAmbientAudioPipeline(audioCtx, micSource);
    } else {
      await startBrowserWebSpeechFallback();
    }
  } catch (err) {
    stopLiveRecording(false);
    showBanner(`Microphone error: ${err.message}`, "error");
  }
}

/* =========================================================================
 * INTERACTIVE SOAP NOTE, DETECTED FINDINGS & ITEMIZED BILL SIGN-OFF STUDIO
 * ========================================================================= */

function renderSignoffStudio(data) {
  appState.signoffData = data;
  const { visit_summary: vs, soap, diagnoses, denied_findings: denied, billing } = data;

  const patRef =
    appState.patients.find((p) => p.id === appState.activeSession?.patient_id)?.external_ref || "Patient Visit";

  const headline = document.getElementById("signoffChiefHeadline");
  const meta = document.getElementById("signoffVisitMeta");
  const statusPill = document.getElementById("signoffStatusPill");
  if (headline) headline.textContent = soap.chief_complaint || `${patRef} — Visit Summary`;
  if (meta) {
    meta.textContent = `${patRef} · ${billing.payer_name} · ${vs.discipline.toUpperCase()} · ${vs.turns_count} conversation turn(s)`;
  }
  if (statusPill) {
    statusPill.textContent =
      vs.status === "finalized"
        ? "✓ Signed & Finalized"
        : soap.generated_by_ai
          ? "AI SOAP Note Drafted · Ready to Review"
          : "Draft Ready for Review";
  }

  // Top KPI tiles
  const elDur = document.getElementById("soVisitDur");
  const elMin = document.getElementById("soBilledMin");
  const elUnits = document.getElementById("soTotalUnits");
  const elTotal = document.getElementById("soEstTotal");
  if (elDur) elDur.textContent = formatMmSs(vs.duration_ms || appState.visitRecordingMs);
  if (elMin) elMin.textContent = `${billing.total_timed_minutes}m`;
  if (elUnits) elUnits.textContent = String(billing.total_timed_units);
  if (elTotal) elTotal.textContent = formatUsd(billing.estimated_total_usd);

  // Editable SOAP Note cards
  const sEl = document.getElementById("soapSubjective");
  const oEl = document.getElementById("soapObjective");
  const aEl = document.getElementById("soapAssessment");
  const pEl = document.getElementById("soapPlan");
  if (sEl) sEl.value = soap.subjective || "";
  if (oEl) oEl.value = soap.objective || "";
  if (aEl) aEl.value = soap.assessment || "";
  if (pEl) pEl.value = soap.plan || "";

  // Interactive Confirmed & Detected Diagnoses
  const activeDx = diagnoses.filter((d) => d.status !== "declined");
  const dxCount = document.getElementById("soDxCountPill");
  if (dxCount) dxCount.textContent = `${activeDx.length} active`;

  const dxBox = document.getElementById("signoffDiagnosesList");
  if (dxBox) {
    if (!diagnoses.length) {
      dxBox.innerHTML =
        '<div style="font-size:0.86rem;color:var(--ink-3);padding:0.75rem 0;">No diagnoses detected from dialogue yet. Use the search box below to add one if needed.</div>';
    } else {
      dxBox.innerHTML = diagnoses
        .map(
          (d) => `
          <div class="dx-floating-card ${d.status === "accepted" ? "accepted" : ""}" style="${d.status === "declined" ? "opacity:0.55;" : ""}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
              <div>
                <strong class="mono" style="color:var(--brand);font-size:0.98rem;">${escapeHtml(d.code)}</strong>
                <span style="font-size:0.9rem;font-weight:600;margin-left:6px;">${escapeHtml(d.label)}</span>
              </div>
              <span class="pill ${d.is_primary ? "pill-brand" : d.status === "declined" ? "pill-danger" : "pill-amber"}">
                ${d.is_primary ? "Primary #1" : d.status === "accepted" ? "Included" : d.status === "declined" ? "Excluded" : "Suggested"}
              </span>
            </div>
            <div class="dx-quote-pill">&ldquo;${escapeHtml(d.evidence_quote)}&rdquo;</div>
            <div style="display:flex;gap:0.45rem;flex-wrap:wrap;">
              <button type="button" class="btn btn-primary so-dx-btn" style="min-height:38px;font-size:0.8rem;" data-id="${d.id}" data-act="accept">
                ${d.status === "accepted" ? "✓ Included" : "Include"}
              </button>
              <button type="button" class="btn so-dx-btn" style="min-height:38px;font-size:0.8rem;" data-id="${d.id}" data-act="primary">
                ${d.is_primary ? "★ Primary" : "Set Primary"}
              </button>
              <button type="button" class="btn btn-danger so-dx-btn" style="min-height:38px;font-size:0.8rem;" data-id="${d.id}" data-act="decline">
                ${d.status === "declined" ? "Excluded" : "Exclude"}
              </button>
            </div>
          </div>`,
        )
        .join("");

      dxBox.querySelectorAll(".so-dx-btn").forEach((btn) => {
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
            await loadSignoffAndSoapStudio();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });
    }
  }

  // Ruled-Out Symptoms Strip
  const deniedWrap = document.getElementById("signoffDeniedWrap");
  const deniedChips = document.getElementById("signoffDeniedChips");
  if (deniedWrap && deniedChips) {
    if (denied && denied.length) {
      deniedChips.innerHTML = denied
        .map((span) => `<span class="pill pill-danger">✕ ${escapeHtml(span)}</span>`)
        .join("");
      deniedWrap.classList.remove("hidden");
    } else {
      deniedWrap.classList.add("hidden");
    }
  }

  // Interactive Itemized Insurance Bill Card
  const ruleBadge = document.getElementById("soBillRuleBadge");
  const payerSub = document.getElementById("soBillPayerSubtitle");
  const unitSum = document.getElementById("soBillUnitSummary");
  const grandEl = document.getElementById("soBillGrandTotal");
  if (ruleBadge) ruleBadge.textContent = billing.timed_rule === "cms_8_minute" ? "Medicare 8-Min" : "Commercial Rule";
  if (payerSub) payerSub.textContent = `${billing.payer_name} · Verified one-on-one therapy time`;
  if (unitSum) {
    unitSum.textContent = `${billing.total_timed_units} billable unit${billing.total_timed_units === 1 ? "" : "s"} across ${billing.total_timed_minutes} confirmed minute${billing.total_timed_minutes === 1 ? "" : "s"}`;
  }
  if (grandEl) grandEl.textContent = formatUsd(billing.estimated_total_usd);

  const billBox = document.getElementById("signoffBillLines");
  if (billBox) {
    if (!billing.lines.length) {
      billBox.innerHTML =
        '<div style="padding:1rem;border-radius:14px;background:var(--bg-canvas);color:var(--ink-3);font-size:0.86rem;text-align:center;">Consultation / evaluation visit &mdash; no timed therapy procedures billed yet.</div>';
    } else {
      billBox.innerHTML = billing.lines
        .map((ln) => {
          const dxTags = (ln.diagnosis_pointers || []).map((p) => p.icd_code).join(", ");
          return `
          <div class="invoice-line-card">
            <div style="min-width:0;">
              <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">
                <strong style="font-size:0.94rem;">${escapeHtml(ln.procedure_name)}</strong>
                <span class="pill pill-brand mono">${escapeHtml(ln.cpt_code)}</span>
              </div>
              <div style="font-size:0.78rem;color:var(--ink-3);margin-top:0.25rem;">
                ${ln.minutes} min &middot; ${ln.units} unit${ln.units === 1 ? "" : "s"} @ ${formatUsd(ln.unit_rate_usd)}/unit &middot; Modifiers: ${(ln.modifiers || []).join(", ") || "None"}${dxTags ? ` &middot; Linked Dx: ${escapeHtml(dxTags)}` : ""}
              </div>
            </div>
            <div class="invoice-line-amount">
              <strong>${formatUsd(ln.estimated_amount_usd)}</strong>
              <span>${ln.units} unit${ln.units === 1 ? "" : "s"}</span>
            </div>
          </div>`;
        })
        .join("");
    }
  }
}

async function loadSignoffAndSoapStudio() {
  if (!appState.activeSession) return;
  const loader = document.getElementById("soapLoadingBar");
  loader?.classList.remove("hidden");
  try {
    const data = await apiFetch(`/v1/sessions/${appState.activeSession.id}/soap-note`, {
      method: "POST",
      body: JSON.stringify({ as_of_ms: Math.max(0, appState.visitRecordingMs) }),
    });
    renderSignoffStudio(data);
  } catch (err) {
    showBanner(`Could not draft SOAP note: ${err.message}`, "error");
  } finally {
    loader?.classList.add("hidden");
  }
}

function showSignedReceiptCard(capsule) {
  appState.lastCapsule = capsule;
  document.getElementById("signoffActionCard")?.classList.add("hidden");
  const card = document.getElementById("signedReceiptCard");
  if (!card) return;
  card.classList.remove("hidden");

  const refEl = document.getElementById("receiptRefId");
  const sumEl = document.getElementById("receiptSummaryText");
  const grid = document.getElementById("receiptMetaGrid");
  const estTotal = appState.signoffData?.billing?.estimated_total_usd ?? 0;
  const activeDxCodes = (appState.signoffData?.diagnoses || [])
    .filter((d) => d.status === "accepted")
    .map((d) => d.code)
    .join(", ");

  if (refEl) refEl.textContent = `Claim Version #${capsule.claim_version}`;
  if (sumEl) {
    sumEl.textContent = `Signed on ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} · Ready for payer billing submission.`;
  }
  if (grid) {
    grid.innerHTML = `
      <div class="receipt-meta-cell">
        <span>Total Billable Units</span>
        <strong>${capsule.total_timed_units} unit${capsule.total_timed_units === 1 ? "" : "s"} (${capsule.total_timed_minutes} min)</strong>
      </div>
      <div class="receipt-meta-cell">
        <span>Estimated Claim Total</span>
        <strong>${formatUsd(estTotal)}</strong>
      </div>
      <div class="receipt-meta-cell">
        <span>Diagnoses Linked</span>
        <strong class="mono">${escapeHtml(activeDxCodes || "None")}</strong>
      </div>
      <div class="receipt-meta-cell">
        <span>Verification Seal</span>
        <strong class="mono">${escapeHtml((capsule.payload_sha256 || "").slice(0, 12).toUpperCase())}</strong>
      </div>
    `;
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
  document.getElementById("goReviewBtn")?.addEventListener("click", endVisitAndGoToSignOff);
  document.getElementById("refreshQueueBtn")?.addEventListener("click", bootstrapClinic);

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
      showBanner("Patient consent confirmed.", "ok");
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
  document.getElementById("heroRecordBtn")?.addEventListener("click", handleRecordHeroClick);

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
        showBanner("Visit paused — break time will be excluded from billing.", "ok");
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

  document.querySelectorAll(".service-pad").forEach((pad) => {
    pad.addEventListener("click", () => {
      const cpt = pad.getAttribute("data-cpt");
      if (cpt) startServiceTimer(cpt, appState.visitRecordingMs, "manual");
    });
  });

  document.getElementById("stopActiveSvcBtn")?.addEventListener("click", async () => {
    try {
      const stopped = await stopAnyRunningServiceTimer();
      if (!stopped) return showBanner("No activity timer is currently running.", "error");
      showBanner("Stopped active therapy timer.", "ok");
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
      showBanner(`Could not save time: ${err.message}`, "error");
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
      showBanner(`Billing priority updated.`, "ok");
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  // SOAP Note Studio Actions
  document.getElementById("regenerateSoapBtn")?.addEventListener("click", loadSignoffAndSoapStudio);
  document.getElementById("copySoapBtn")?.addEventListener("click", async () => {
    const text = [
      `SUBJECTIVE:\n${document.getElementById("soapSubjective")?.value || ""}`,
      `OBJECTIVE:\n${document.getElementById("soapObjective")?.value || ""}`,
      `ASSESSMENT:\n${document.getElementById("soapAssessment")?.value || ""}`,
      `PLAN:\n${document.getElementById("soapPlan")?.value || ""}`,
    ].join("\n\n");
    try {
      await navigator.clipboard.writeText(text);
      showBanner("SOAP note copied to clipboard.", "ok");
    } catch {
      showBanner("Select and copy the SOAP note text.", "ok");
    }
  });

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
        <div class="dx-floating-card" style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;padding:0.8rem 1rem;">
          <div><strong class="mono" style="color:var(--brand);">${escapeHtml(item.code)}</strong> <span style="font-size:0.86rem;">${escapeHtml(item.label)}</span></div>
          <button type="button" class="btn add-manual-btn" style="min-height:36px;font-size:0.8rem;" data-code="${item.code}">Add</button>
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
                evidence_quote: "Added by treating clinician",
                at_ms: appState.visitRecordingMs,
              }),
            });
            showBanner(`Added diagnosis ${code}.`, "ok");
            box.innerHTML = "";
            await loadSignoffAndSoapStudio();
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
      return showBanner("Please confirm the clinician attestation checkbox before signing.", "error");
    }
    try {
      const capsule = await apiFetch(`/v1/sessions/${appState.activeSession.id}/billing/finalize`, {
        method: "POST",
        body: JSON.stringify({ clinician_attestation: true, as_of_ms: appState.visitRecordingMs }),
      });
      showSignedReceiptCard(capsule);
      showBanner("Visit chart signed and claim finalized.", "ok");
      await bootstrapClinic();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("printChartBtn")?.addEventListener("click", () => window.print());
  document.getElementById("backToScheduleBtn")?.addEventListener("click", () => switchView("queue"));
  document.getElementById("downloadCapsuleBtn")?.addEventListener("click", () => {
    if (!appState.lastCapsule) return;
    const exportObj = {
      soap_note: {
        subjective: document.getElementById("soapSubjective")?.value || "",
        objective: document.getElementById("soapObjective")?.value || "",
        assessment: document.getElementById("soapAssessment")?.value || "",
        plan: document.getElementById("soapPlan")?.value || "",
      },
      claim: appState.lastCapsule,
    };
    const blob = new Blob([JSON.stringify(exportObj, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `anamnesis_visit_chart_v${appState.lastCapsule.claim_version}.json`;
    a.click();
  });
}

wireEvents();
startAuthWaveform();
if (appState.accessToken) {
  bootstrapClinic().catch(() => clearTokens());
}

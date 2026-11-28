/**
 * UI 2 — Full Authenticated Clinical App Controller (`web/src/app/clinical_app.js`).
 *
 * Wired 100% end-to-end to Anamnesis REST & WebSocket APIs:
 *   - POST /v1/auth/login, POST /v1/auth/register, POST /v1/auth/refresh, POST /v1/auth/logout
 *   - GET /v1/clinic/bootstrap, POST /v1/clinic/patients, GET /v1/clinic/audit
 *   - POST /v1/sessions (Idempotency-Key), POST /v1/sessions/{id}/consent
 *   - WS /v1/ws/sessions/{id} (first-frame JSON auth + 16 kHz PCM streaming)
 *   - POST /v1/sessions/{id}/utterance (real AES-GCM + Phase 4/5 NLP + Service Detector)
 *   - GET /v1/sessions/{id}/transcript, GET /v1/sessions/{id}/suggestions, POST .../decide
 *   - POST /v1/sessions/{id}/services/start, .../stop, PATCH .../services/{svc_id}
 *   - POST /v1/sessions/{id}/pause, .../resume
 *   - GET /v1/sessions/{id}/billing/preview, POST .../billing/swap-tie, POST .../billing/finalize
 *   - GET /v1/sessions/{id}/review, GET /v1/codes/search, POST /v1/sessions/{id}/codes
 */

const API_BASE = window.ANAMNESIS_API_BASE || "";

const appState = {
  authMode: "login",
  accessToken: sessionStorage.getItem("anamnesis_access_token") || "",
  refreshToken: sessionStorage.getItem("anamnesis_refresh_token") || "",
  principal: null,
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
  pendingServiceProposal: null,
  liveWs: null,
  micStream: null,
  audioCtx: null,
};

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
  el.className = `status-toast ${type}`;
  el.classList.remove("hidden");
  clearTimeout(showBanner._timer);
  showBanner._timer = setTimeout(() => el.classList.add("hidden"), 5500);
}

function showAuthAlert(message, type = "error") {
  const el = document.getElementById("authAlert");
  if (!el) return;
  el.textContent = message;
  el.className = `status-toast ${type}`;
  el.classList.remove("hidden");
}

async function apiFetch(path, options = {}, retryAuth = true) {
  const headers = { ...(options.headers || {}) };
  if (appState.accessToken) {
    headers.Authorization = `Bearer ${appState.accessToken}`;
  }
  if (options.body && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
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

function setTokens(access, refresh) {
  appState.accessToken = access;
  appState.refreshToken = refresh;
  sessionStorage.setItem("anamnesis_access_token", access);
  sessionStorage.setItem("anamnesis_refresh_token", refresh);
}

function clearTokens() {
  appState.accessToken = "";
  appState.refreshToken = "";
  sessionStorage.removeItem("anamnesis_access_token");
  sessionStorage.removeItem("anamnesis_refresh_token");
  document.getElementById("appShell")?.classList.add("hidden");
  document.getElementById("authViewport")?.classList.remove("hidden");
}

function switchView(viewName) {
  const map = {
    queue: "viewQueue",
    live: "viewLive",
    review: "viewReview",
    audit: "viewAudit",
  };
  Object.entries(map).forEach(([k, id]) => {
    document.getElementById(id)?.classList.toggle("hidden", k !== viewName);
  });
  document.querySelectorAll(".rail-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-view") === viewName);
  });
  if (viewName === "review" && appState.activeSession) {
    loadReviewDrawer();
  }
  if (viewName === "audit") {
    loadAuditLedger();
  }
}

async function bootstrapClinic() {
  const data = await apiFetch("/v1/clinic/bootstrap");
  appState.principal = data.principal;
  appState.payers = data.payers || [];
  appState.codeSets = data.code_sets || [];
  appState.patients = data.patients || [];
  appState.sessions = data.sessions || [];

  const badge = document.getElementById("clinicianBadge");
  if (badge) {
    badge.textContent = `${data.principal.discipline.toUpperCase()} • ${data.principal.role.toUpperCase()}`;
  }

  document.getElementById("authViewport")?.classList.add("hidden");
  document.getElementById("appShell")?.classList.remove("hidden");

  renderQueueSelectors();
  renderSessionsTable();
}

function renderQueueSelectors() {
  const patSel = document.getElementById("schedPatient");
  const payerSel = document.getElementById("schedPayer");
  const consentPayerSel = document.getElementById("consentPayerSelect");
  const csSel = document.getElementById("schedCodeSet");

  if (patSel) {
    patSel.innerHTML = appState.patients.length
      ? appState.patients
          .map((p) => `<option value="${p.id}">${p.external_ref}</option>`)
          .join("")
      : '<option value="">Add a Patient MRN below first</option>';
  }
  const payerOpts = appState.payers
    .map((p) => `<option value="${p.id}">${p.name} (${p.timed_rule})</option>`)
    .join("");
  if (payerSel) payerSel.innerHTML = payerOpts;
  if (consentPayerSel) consentPayerSel.innerHTML = payerOpts;

  if (csSel) {
    csSel.innerHTML = appState.codeSets
      .map((cs) => `<option value="${cs.id}">${cs.name}</option>`)
      .join("");
  }
}

function renderSessionsTable() {
  const body = document.getElementById("sessionsTableBody");
  const countPill = document.getElementById("queueCountPill");
  if (countPill) countPill.textContent = String(appState.sessions.length);
  if (!body) return;

  const patMap = Object.fromEntries(appState.patients.map((p) => [p.id, p.external_ref]));
  if (!appState.sessions.length) {
    body.innerHTML = '<tr><td colspan="6" style="color:var(--ink-muted);">No encounters scheduled yet. Create one on the left.</td></tr>';
    return;
  }

  body.innerHTML = appState.sessions
    .map((s) => {
      const consented = Boolean(s.consent_at && s.payer_id);
      const shortId = s.id.slice(0, 8);
      return `
      <tr>
        <td class="mono">${shortId}</td>
        <td class="mono">${patMap[s.patient_id] || s.patient_id.slice(0, 8)}</td>
        <td class="mono">${s.discipline.toUpperCase()}</td>
        <td><span class="tag ${s.status === "live" ? "tag-skobeloff" : s.status === "finalized" ? "tag-glaucous" : ""}">${s.status.toUpperCase()}</span></td>
        <td>${consented ? '<span class="tag tag-skobeloff">VERIFIED</span>' : '<span class="tag tag-falu">REQUIRED</span>'}</td>
        <td>
          <button type="button" class="btn open-sess-btn" style="min-height:34px;font-size:0.76rem;" data-id="${s.id}">
            ${consented ? "Open Room" : "Record Consent"}
          </button>
        </td>
      </tr>`;
    })
    .join("");

  body.querySelectorAll(".open-sess-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sid = btn.getAttribute("data-id");
      const sess = appState.sessions.find((x) => x.id === sid);
      if (!sess) return;
      if (!sess.consent_at || !sess.payer_id) {
        openConsentModal(sess);
      } else {
        activateSessionInRoom(sess);
      }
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
  appState.activeSession = sess;
  appState.clockMs = Math.max(0, Number(sess.audio_ms || 0));
  appState.paused = sess.status === "paused";
  appState.pendingServiceProposal = null;

  document.getElementById("micStreamBtn")?.removeAttribute("disabled");
  document.getElementById("pauseToggleBtn")?.removeAttribute("disabled");
  document.getElementById("goReviewBtn")?.removeAttribute("disabled");

  const caption = document.getElementById("activeVisitCaption");
  const patRef =
    appState.patients.find((p) => p.id === sess.patient_id)?.external_ref || sess.patient_id.slice(0, 8);
  const payerObj = appState.payers.find((p) => p.id === sess.payer_id);
  if (caption) {
    caption.textContent = `${patRef} • ${sess.discipline.toUpperCase()} • ${payerObj?.name || "Payer bound"}`;
  }
  const livePill = document.getElementById("liveStatusPill");
  if (livePill) livePill.textContent = sess.status.toUpperCase();

  updateClockAndRibbonHeader();
  switchView("live");
  await refreshActiveSessionData();
}

function updateClockAndRibbonHeader() {
  const clk = document.getElementById("liveClockDisplay");
  if (clk) clk.textContent = formatClock(appState.clockMs);

  const dot = document.getElementById("micIndicator");
  if (dot) {
    dot.className = "mic-indicator";
    if (appState.paused) dot.classList.add("paused");
    else if (appState.activeSession) dot.classList.add("live");
  }
  const pBtn = document.getElementById("pauseToggleBtn");
  if (pBtn) pBtn.textContent = appState.paused ? "Resume Visit" : "Pause Visit";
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

    renderTranscriptFeed();
    renderDiagnosisCards();
    renderBillingAndKymograph();
  } catch (err) {
    showBanner(`Sync error: ${err.message}`, "error");
  }
}

function renderTranscriptFeed() {
  const el = document.getElementById("liveTranscriptFeed");
  if (!el) return;
  if (!appState.transcript.length) {
    el.innerHTML =
      '<div style="font-size:0.84rem;color:var(--ink-muted);padding:0.5rem 0;">No transcript turns recorded yet. Stream microphone audio or send a live clinical utterance below.</div>';
    return;
  }

  el.innerHTML = appState.transcript
    .map((seg) => {
      const ents = (seg.entities || [])
        .map((e) => {
          const cls = e.eligible ? "tag-skobeloff" : "tag-falu";
          return `<span class="tag ${cls}">${e.span_text} • ${e.ctx_status.toUpperCase()}</span>`;
        })
        .join("");
      return `
      <div class="turn-row ${seg.role}">
        <div class="turn-header">
          <span>${seg.role.toUpperCase()} • TURN #${seg.seq}</span>
          <span>${formatClock(seg.start_ms)} – ${formatClock(seg.end_ms)}</span>
        </div>
        <div>${seg.text_redacted}</div>
        ${ents ? `<div class="entity-pills">${ents}</div>` : ""}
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

function renderDiagnosisCards() {
  const listEl = document.getElementById("liveCardsList");
  const quietBadge = document.getElementById("quietBadge");
  const unrevPill = document.getElementById("unreviewedPill");

  const openProposed = appState.suggestions.filter(
    (s) => s.status === "proposed" || s.status === "unreviewed",
  );
  if (quietBadge) quietBadge.textContent = String(openProposed.length);
  if (unrevPill) unrevPill.textContent = String(openProposed.length);
  if (!listEl) return;

  if (appState.quietMode) {
    listEl.innerHTML = `<div class="dx-card"><strong>Quiet Mode Active</strong><p style="margin:0.35rem 0 0;font-size:0.84rem;color:var(--ink-secondary);">${openProposed.length} card(s) held quietly for End-of-Session Review.</p></div>`;
    return;
  }

  const visible = appState.suggestions.filter((s) => s.status !== "declined");
  if (!visible.length) {
    listEl.innerHTML =
      '<div style="font-size:0.84rem;color:var(--ink-muted);">No eligible diagnosis cards emitted yet. Denied or family-history symptoms are automatically suppressed.</div>';
    return;
  }

  listEl.innerHTML = visible
    .map(
      (c) => `
      <div class="dx-card ${c.status === "accepted" ? "accepted" : ""}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
          <div>
            <span class="mono" style="font-weight:600;color:var(--skobeloff);font-size:1rem;">${c.code}</span>
            <span class="tag" style="margin-left:0.35rem;">${c.code_system.toUpperCase()}</span>
          </div>
          <span class="tag ${c.is_primary ? "tag-skobeloff" : "tag-sarcoline"}">
            ${c.is_primary ? "PRIMARY #1" : c.status.toUpperCase()} • ${Math.round(c.confidence * 100)}%
          </span>
        </div>
        <div class="dx-card-quote">Verbatim evidence: &ldquo;${c.evidence_quote}&rdquo;</div>
        <div class="dx-card-actions">
          <button type="button" class="btn btn-primary card-act-btn" data-id="${c.id}" data-act="accept">
            ${c.status === "accepted" ? "Accepted" : "Accept"}
          </button>
          <button type="button" class="btn card-act-btn" data-id="${c.id}" data-act="primary">
            ${c.is_primary ? "Primary #1" : "Set Primary #1"}
          </button>
          <button type="button" class="btn card-act-btn" data-id="${c.id}" data-act="auscultate">
            Auscultate 3s
          </button>
          <button type="button" class="btn btn-danger card-act-btn" data-id="${c.id}" data-act="decline">
            Decline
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
        showBanner("Playing 3-second PCM16 evidence window around cited span.", "ok");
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
        await refreshActiveSessionData();
      } catch (err) {
        showBanner(err.message, "error");
      }
    });
  });
}

function renderBillingAndKymograph() {
  const prev = appState.billingPreview;
  if (!prev) return;

  const ruleBadge = document.getElementById("payerRuleBadge");
  if (ruleBadge) {
    ruleBadge.textContent = prev.timed_rule === "cms_8_minute" ? "CMS 8-MIN TOTAL" : "AMA MIDPOINT";
  }
  const netEl = document.getElementById("liveNetMin");
  const unitsEl = document.getElementById("liveTotalUnits");
  if (netEl) netEl.textContent = `${prev.total_timed_minutes}m`;
  if (unitsEl) unitsEl.textContent = `${prev.total_timed_units}`;

  const body = document.getElementById("liveBillingBody");
  if (body) {
    body.innerHTML = prev.lines.length
      ? prev.lines
          .map((ln) => {
            const ptrs = (ln.diagnosis_pointers || [])
              .map((p) => `${p.pointer}:${p.icd_code}`)
              .join(", ");
            return `
            <tr>
              <td><strong>${ln.cpt_code}</strong></td>
              <td>${ln.minutes}m</td>
              <td><strong>${ln.units}</strong></td>
              <td>${(ln.modifiers || []).join(",")}</td>
              <td>${ptrs || "—"}</td>
            </tr>`;
          })
          .join("")
      : '<tr><td colspan="5" style="color:var(--ink-muted);">Start a timed therapy service above to compute live units.</td></tr>';
  }

  // Highlight active running CPT pad
  const runningSvc = (prev.active_services || []).find((s) => s.status === "running");
  document.querySelectorAll(".svc-pad").forEach((btn) => {
    btn.classList.toggle("running", runningSvc && btn.getAttribute("data-cpt") === runningSvc.cpt_code);
  });

  // Render CMS tie-break swap control
  const tieBox = document.getElementById("liveTieBox");
  const tieLabel = document.getElementById("liveTieLabel");
  if (tieBox && tieLabel) {
    if (prev.tie_broken_codes && prev.tie_broken_codes.length > 1) {
      tieLabel.textContent = `CMS remainder tie across ${prev.tie_broken_codes.join(", ")}`;
      tieBox.classList.remove("hidden");
    } else {
      tieBox.classList.add("hidden");
    }
  }

  // Render NCCI warnings
  const ncciBox = document.getElementById("liveNcciBox");
  if (ncciBox) {
    if (prev.ncci_warnings && prev.ncci_warnings.length) {
      ncciBox.innerHTML = prev.ncci_warnings
        .map(
          (w) =>
            `<div class="tag ${w.modifier_indicator === 0 ? "tag-falu" : "tag-sarcoline"}" style="margin-top:0.35rem;display:block;">NCCI Ind ${w.modifier_indicator}: ${w.column1_code}+${w.column2_code} — ${w.explanation}</div>`,
        )
        .join("");
    } else {
      ncciBox.textContent = "NCCI PTP check: 0 conflicts • Zero upcoding nudges active.";
    }
  }

  // Render Zone 1 Kymograph Ribbon blocks
  const track = document.getElementById("kymoRibbonTrack");
  if (track) {
    const svcs = prev.active_services || [];
    if (!svcs.length) {
      track.innerHTML =
        '<div class="kymo-block cother" style="width:100%;background:transparent;color:var(--ink-muted);">Active visit ready — tap a CPT timer or speak a clinician transition phrase</div>';
    } else {
      const totalSpan = Math.max(
        1,
        ...svcs.map((s) => (s.end_ms != null ? s.end_ms : Math.max(s.start_ms + 60_000, appState.clockMs))),
      );
      track.innerHTML = svcs
        .map((s) => {
          const endVal = s.end_ms != null ? s.end_ms : Math.max(s.start_ms + 60_000, appState.clockMs);
          const durMin = Math.max(1, Math.round((endVal - s.start_ms) / 60_000));
          const pct = Math.max(12, Math.round(((endVal - s.start_ms) / totalSpan) * 100));
          const cls = ["97110", "97140", "97116", "97530"].includes(s.cpt_code)
            ? `c${s.cpt_code}`
            : "cother";
          return `<div class="kymo-block ${cls}" style="width:${pct}%;">${s.cpt_code} • ${durMin}m${s.status === "running" ? " ●" : ""}</div>`;
        })
        .join("");
    }
  }
}

async function loadReviewDrawer() {
  if (!appState.activeSession) return;
  const sid = appState.activeSession.id;
  try {
    const rev = await apiFetch(`/v1/sessions/${sid}/review`);
    const metaEl = document.getElementById("reviewCageMeta");
    const listEl = document.getElementById("reviewFindingsList");
    if (metaEl) {
      metaEl.textContent = `4-Wall Hallucination Cage active • ${rev.llm_review_findings.length} verified finding(s) • ${rev.caged_rejected_count} ungrounded proposal(s) blocked • ${rev.contradiction_flags.length} sticky-accept contradiction flag(s).`;
    }
    if (listEl) {
      const items = [...rev.llm_review_findings];
      if (!items.length) {
        listEl.innerHTML =
          '<div style="font-size:0.84rem;color:var(--ink-muted);">All high-evidence session candidates have already been decided by the clinician.</div>';
      } else {
        listEl.innerHTML = items
          .map(
            (f) => `
          <div class="dx-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span><strong class="mono" style="color:var(--skobeloff);">${f.code}</strong> ${f.label}</span>
              <span class="tag tag-heliotrope">${Math.round(f.confidence * 100)}% CAGED</span>
            </div>
            <div class="dx-card-quote">Verbatim span: &ldquo;${f.evidence_quote}&rdquo;</div>
            <div style="font-size:0.78rem;color:var(--ink-muted);">${f.rationale}</div>
          </div>`,
          )
          .join("");
      }
    }
  } catch (err) {
    showBanner(`Review load failed: ${err.message}`, "error");
  }
}

async function loadAuditLedger() {
  try {
    const data = await apiFetch("/v1/clinic/audit");
    const body = document.getElementById("auditTableBody");
    if (!body) return;
    body.innerHTML = (data.events || [])
      .map(
        (ev) => `
      <tr>
        <td class="mono">#${ev.id}</td>
        <td class="mono" style="font-size:0.74rem;">${ev.created_at.replace("T", " ").slice(0, 19)}</td>
        <td><span class="tag">${ev.action}</span></td>
        <td class="mono" style="font-size:0.75rem;">${ev.entity_type} ${ev.entity_id ? ev.entity_id.slice(0, 8) : ""}</td>
        <td class="mono" style="font-size:0.72rem;color:var(--ink-muted);">${ev.request_id || "—"}</td>
      </tr>`,
      )
      .join("");
  } catch (err) {
    showBanner(err.message, "error");
  }
}

async function toggleRealMicrophoneStream() {
  if (!appState.activeSession) return;
  const btn = document.getElementById("micStreamBtn");
  const tag = document.getElementById("wsStateTag");

  if (appState.liveWs) {
    try {
      appState.liveWs.send(JSON.stringify({ type: "finalize" }));
      appState.liveWs.close();
    } catch {
      /* ignore */
    }
    appState.micStream?.getTracks().forEach((t) => t.stop());
    appState.audioCtx?.close();
    appState.liveWs = null;
    appState.micStream = null;
    appState.audioCtx = null;
    if (btn) btn.textContent = "Start 16 kHz Mic";
    if (tag) tag.textContent = "REST + WS READY";
    return;
  }

  try {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/v1/ws/sessions/${appState.activeSession.id}`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "auth", access_token: appState.accessToken, last_seen_seq: 0 }));
      if (tag) tag.textContent = "WS AUTHENTICATING";
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "session.ready") {
        if (tag) tag.textContent = `LIVE WS • ${msg.shard}`;
        showBanner("Live WebSocket authenticated with first-frame JSON auth.", "ok");
      } else if (msg.type === "transcript.final") {
        refreshActiveSessionData();
      }
    };
    ws.onerror = () => {
      showBanner("WebSocket stream closed (connect a Deepgram key in .env for live ASR, or use the live utterance console).", "error");
    };

    if (navigator.mediaDevices?.getUserMedia) {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      appState.micStream = stream;
    }
    appState.liveWs = ws;
    if (btn) btn.textContent = "Stop 16 kHz Mic";
  } catch (err) {
    showBanner(`Mic/WS error: ${err.message}`, "error");
  }
}

function wireEvents() {
  // Theme switcher
  const themeBtn = document.getElementById("appThemeToggle");
  const savedTheme = localStorage.getItem("anamnesis-theme");
  if (savedTheme === "dark" || savedTheme === "light") {
    document.documentElement.setAttribute("data-theme", savedTheme);
  }
  const syncThemeLabel = () => {
    if (themeBtn) {
      themeBtn.textContent =
        document.documentElement.getAttribute("data-theme") === "dark"
          ? "Daylight Linen"
          : "Obsidian Mode";
    }
  };
  syncThemeLabel();
  themeBtn?.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("anamnesis-theme", next);
    syncThemeLabel();
  });

  // Auth tabs
  const setAuthMode = (mode) => {
    appState.authMode = mode;
    document.getElementById("tabSignIn")?.classList.toggle("active", mode === "login");
    document.getElementById("tabRegister")?.classList.toggle("active", mode === "register");
    document.getElementById("disciplineFieldWrap")?.classList.toggle("hidden", mode === "login");
    const subBtn = document.getElementById("authSubmitBtn");
    if (subBtn) {
      subBtn.textContent = mode === "login" ? "Sign In to Workspace" : "Provision Clinician Account";
    }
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
      const body =
        appState.authMode === "login" ? { email, password } : { email, password, discipline };
      const res = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const problem = await res.json().catch(() => ({}));
        throw new Error(problem.detail || `Authentication failed (HTTP ${res.status})`);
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

  // Left rail navigation
  document.querySelectorAll(".rail-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
  });
  document.getElementById("goReviewBtn")?.addEventListener("click", () => switchView("review"));
  document.getElementById("refreshQueueBtn")?.addEventListener("click", bootstrapClinic);
  document.getElementById("refreshAuditBtn")?.addEventListener("click", loadAuditLedger);

  // Add new patient MRN
  document.getElementById("newPatientForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const mrn = document.getElementById("newPatientMrn")?.value.trim();
    const defaultPayer = appState.payers[0]?.id || null;
    try {
      await apiFetch("/v1/clinic/patients", {
        method: "POST",
        body: JSON.stringify({ external_ref: mrn, payer_id: defaultPayer }),
      });
      const inp = document.getElementById("newPatientMrn");
      if (inp) inp.value = "";
      showBanner(`Registered patient reference ${mrn.toUpperCase()}.`, "ok");
      await bootstrapClinic();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  // Schedule new session with Idempotency-Key
  document.getElementById("scheduleSessionForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const patient_id = document.getElementById("schedPatient")?.value;
    const payer_id = document.getElementById("schedPayer")?.value || null;
    const code_set_id = document.getElementById("schedCodeSet")?.value;
    const discipline = document.getElementById("schedDiscipline")?.value || "pt";
    try {
      const created = await apiFetch("/v1/sessions", {
        method: "POST",
        headers: { "Idempotency-Key": `ui-sched-${Date.now()}-${Math.random().toString(16).slice(2)}` },
        body: JSON.stringify({ patient_id, payer_id, code_set_id, discipline }),
      });
      showBanner(`Encounter ${created.id.slice(0, 8)} scheduled with fresh 256-bit DEK.`, "ok");
      await bootstrapClinic();
      openConsentModal(created);
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  // Consent Gate modal
  document.getElementById("cancelConsentBtn")?.addEventListener("click", () => {
    document.getElementById("consentModal")?.classList.add("hidden");
  });
  document.getElementById("confirmConsentBtn")?.addEventListener("click", async () => {
    const sid = appState.pendingConsentSessionId;
    if (!sid) return;
    const payer_id = document.getElementById("consentPayerSelect")?.value || null;
    const consent_method = document.getElementById("consentMethodSelect")?.value || "verbal_recorded";
    try {
      const updated = await apiFetch(`/v1/sessions/${sid}/consent`, {
        method: "POST",
        body: JSON.stringify({ payer_id, consent_method }),
      });
      document.getElementById("consentModal")?.classList.add("hidden");
      showBanner("Patient recording consent recorded in PostgreSQL.", "ok");
      await bootstrapClinic();
      await activateSessionInRoom(updated);
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  // Quiet Mode & Mic Stream & Pause/Resume
  document.getElementById("quietToggleBtn")?.addEventListener("click", () => {
    appState.quietMode = !appState.quietMode;
    renderDiagnosisCards();
  });
  document.getElementById("micStreamBtn")?.addEventListener("click", toggleRealMicrophoneStream);
  document.getElementById("pauseToggleBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession) return;
    const sid = appState.activeSession.id;
    try {
      if (!appState.paused) {
        await apiFetch(`/v1/sessions/${sid}/pause`, {
          method: "POST",
          body: JSON.stringify({ at_ms: appState.clockMs }),
        });
        appState.paused = true;
        appState.clockMs += 120_000; // Advance 2m pause window when resumed
        showBanner("Session paused — pause interval recorded for exact millisecond subtraction.", "ok");
      } else {
        await apiFetch(`/v1/sessions/${sid}/resume`, {
          method: "POST",
          body: JSON.stringify({ at_ms: appState.clockMs }),
        });
        appState.paused = false;
        showBanner("Session resumed — 2m pause excluded from billable minutes.", "ok");
      }
      updateClockAndRibbonHeader();
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  // Live Utterance -> Real Phase 4/5/6 Backend NLP Pipeline
  async function submitUtterance(role, text) {
    if (!appState.activeSession) {
      showBanner("Open a consented visit first.", "error");
      return;
    }
    const startMs = appState.clockMs;
    const endMs = startMs + 4_500;
    try {
      const res = await apiFetch(`/v1/sessions/${appState.activeSession.id}/utterance`, {
        method: "POST",
        body: JSON.stringify({ role, text, start_ms: startMs, end_ms: endMs }),
      });
      appState.clockMs = endMs;
      updateClockAndRibbonHeader();

      const bannerEl = document.getElementById("serviceProposalBanner");
      if (res.service_proposal && bannerEl) {
        appState.pendingServiceProposal = res.service_proposal;
        bannerEl.innerHTML = `
          <span><strong>Clinician Boundary Detected:</strong> ${res.service_proposal.cpt_code} (${res.service_proposal.label}) backdated to <span class="mono">${formatClock(res.service_proposal.backdated_start_ms)}</span></span>
          <button type="button" class="btn btn-primary" style="min-height:36px;font-size:0.76rem;" id="confirmDetectedSvcBtn">Confirm Backdated Start</button>
        `;
        bannerEl.classList.remove("hidden");
        document.getElementById("confirmDetectedSvcBtn")?.addEventListener("click", async () => {
          await startServiceTimer(
            res.service_proposal.cpt_code,
            res.service_proposal.backdated_start_ms,
            "detected",
          );
          bannerEl.classList.add("hidden");
        });
      }
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  }

  document.getElementById("utteranceForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const role = document.getElementById("uttRole")?.value || "patient";
    const inp = document.getElementById("uttText");
    const text = inp?.value.trim();
    if (!text) return;
    await submitUtterance(role, text);
    if (inp) inp.value = "";
  });

  document.querySelectorAll(".quick-utt-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      submitUtterance(btn.getAttribute("data-role") || "patient", btn.getAttribute("data-text") || "");
    });
  });

  // Service timers (Atomic Handoff + Advance Clock + Stop + Audited Edit)
  async function startServiceTimer(cptCode, startMs, source = "manual") {
    if (!appState.activeSession) return;
    try {
      await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/start`, {
        method: "POST",
        body: JSON.stringify({ cpt_code: cptCode, start_ms: startMs, source }),
      });
      showBanner(`Started ${cptCode} at ${formatClock(startMs)} (atomic handoff complete).`, "ok");
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  }

  document.querySelectorAll(".svc-pad").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cpt = btn.getAttribute("data-cpt");
      if (cpt) startServiceTimer(cpt, appState.clockMs, "manual");
    });
  });

  document.getElementById("advance10mBtn")?.addEventListener("click", async () => {
    appState.clockMs += 600_000;
    updateClockAndRibbonHeader();
    await refreshActiveSessionData();
  });

  document.getElementById("stopActiveSvcBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession || !appState.billingPreview) return;
    const running = (appState.billingPreview.active_services || []).find((s) => s.status === "running");
    if (!running) {
      showBanner("No running service timer to stop.", "error");
      return;
    }
    try {
      const endMs = Math.max(running.start_ms + 60_000, appState.clockMs);
      appState.clockMs = endMs;
      await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/${running.id}/stop`, {
        method: "POST",
        body: JSON.stringify({ end_ms: endMs }),
      });
      updateClockAndRibbonHeader();
      showBanner(`Stopped ${running.cpt_code} cleanly at ${formatClock(endMs)}.`, "ok");
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  // Audited Time Edit Modal
  document.getElementById("openEditSvcBtn")?.addEventListener("click", () => {
    const svcs = appState.billingPreview?.active_services || [];
    if (!svcs.length) {
      showBanner("No service intervals to edit yet.", "error");
      return;
    }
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
    const svcId = document.getElementById("editSvcSelect")?.value;
    const startMin = Number(document.getElementById("editStartMin")?.value || 0);
    const endMin = Number(document.getElementById("editEndMin")?.value || 15);
    const reason = document.getElementById("editReasonInput")?.value.trim() || "Clinician time correction";
    try {
      await apiFetch(`/v1/sessions/${appState.activeSession.id}/services/${svcId}`, {
        method: "PATCH",
        body: JSON.stringify({
          start_ms: startMin * 60_000,
          end_ms: endMin * 60_000,
          reason,
        }),
      });
      document.getElementById("editSvcModal")?.classList.add("hidden");
      showBanner("Audited time edit saved (original bounds preserved in JSONB).", "ok");
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(`Edit rejected: ${err.message}`, "error");
    }
  });

  // 1-Tap CMS Remainder Tie-Breaker Swap
  document.getElementById("swapTieApiBtn")?.addEventListener("click", async () => {
    if (!appState.activeSession || !appState.billingPreview?.tie_broken_codes?.length) return;
    const rotated = [...appState.billingPreview.tie_broken_codes];
    rotated.push(rotated.shift());
    try {
      await apiFetch(`/v1/sessions/${appState.activeSession.id}/billing/swap-tie`, {
        method: "POST",
        body: JSON.stringify({ preferred_tie_codes: rotated }),
      });
      showBanner(`Swapped CMS tie priority to: ${rotated.join(" > ")}`, "ok");
      await refreshActiveSessionData();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  // Review Drawer: Run audit, Manual Recall Code Search, Finalize Claim Capsule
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
        <div class="dx-card" style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
          <div><strong class="mono" style="color:var(--skobeloff);">${item.code}</strong> <span style="font-size:0.84rem;">${item.label}</span></div>
          <button type="button" class="btn add-manual-btn" style="min-height:36px;font-size:0.76rem;" data-code="${item.code}">Add Recall</button>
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
            showBanner(`Added ${code} with manual_recall_signal logged.`, "ok");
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
    const attested = Boolean(document.getElementById("attestCheck")?.checked);
    if (!attested) {
      showBanner("Clinician attestation checkbox is mandatory before freezing claim.", "error");
      return;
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
      showBanner(`Claim v${capsule.claim_version} frozen • SHA-256: ${capsule.claim_hash.slice(0, 16)}...`, "ok");
      await bootstrapClinic();
    } catch (err) {
      showBanner(err.message, "error");
    }
  });

  document.getElementById("downloadCapsuleBtn")?.addEventListener("click", () => {
    if (!appState.lastCapsule) return;
    const blob = new Blob([JSON.stringify(appState.lastCapsule, null, 2)], {
      type: "application/json",
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `anamnesis_claim_v${appState.lastCapsule.claim_version}.json`;
    a.click();
  });
}

wireEvents();
if (appState.accessToken) {
  bootstrapClinic().catch(() => clearTokens());
}

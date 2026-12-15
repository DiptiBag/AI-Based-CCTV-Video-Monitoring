"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const TYPE = {
  STANDING_LONG: "Standing alone > 10 min",
  MOVEMENT: "Walking / repeated movement > 2 min",
  WORKSTATION_DEPARTURE: "Workstation departure > 2 min",
  INTERACTION: "One-to-one interaction > 10 min",
  GROUP_DISCUSSION: "Group Discussion (GD) > 10 min",
  STANDING_PHONE_USAGE: "Standing phone usage > 2 min",
  PERSON_DETECTED: "Person detected",
  LEFT_SEAT: "Workstation departure (historical)",
  PHONE_USAGE: "Phone usage (historical)",
  PHONE_WHILE_STANDING: "Phone activity (historical; informational)",
  EXCESS_BREAK: "Excess break (historical)",
};
const QUALIFYING_TYPES = ["STANDING_LONG", "INTERACTION", "GROUP_DISCUSSION"];
const DETECTION_PAGE_TYPES = ["PERSON_DETECTED", ...QUALIFYING_TYPES];
const dur = s => { if (s == null || !Number.isFinite(Number(s))) return "N/A"; const n = Number(s); if (n > 0 && n < 1) return "<1s"; s = Math.round(n); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60; return h ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m ${String(x).padStart(2, "0")}s`; };
const fdt = t => t ? t.replace("T", " ").slice(0, 19) : "-";
const ftm = t => t ? t.slice(11, 19) : "-";
const eventDur = a => {
  const formatted = seconds => `${Number(seconds).toFixed(2)} s (${dur(seconds)})`;
  const start = Date.parse(a.start_time || a.start || "");
  if (Number.isFinite(start)) {
    for (const endpoint of [a.end_time || a.end, a.detection_time]) {
      const end = Date.parse(endpoint || "");
      if (Number.isFinite(end) && end > start) return formatted((end - start) / 1000);
    }
  }
  const stored = Number(a.duration_s);
  return Number.isFinite(stored) && stored > 0 ? formatted(stored) : "N/A";
};
const timestampSource = source => ({ overlay: "CCTV overlay OCR", metadata: "embedded metadata", inferred: "adjacent verified CCTV chunk", video_relative: "video-relative time", filename: "filename (unverified)", override: "manual override (unverified)", missing: "unavailable" }[source] || "source not recorded");
const timestampVerificationLabel = (report, source, verified) => {
  if (source === "inferred") return "Inferred from adjacent verified CCTV time (not directly OCR-verified)";
  if (verified && source === "overlay") {
    const samples = Number(report?.samples_verified || 0);
    return `Verified by CCTV overlay OCR${samples ? ` · ${samples} consistent samples` : ""}`;
  }
  if (verified) return `Verified from ${timestampSource(source)}`;
  if (source === "video_relative") {
    return `Video-relative fallback: ${report?.fallback_reason || "camera timestamp unavailable"}`;
  }
  return `Not verified: ${report?.reason || "camera timestamp has not been validated throughout the video"}`;
};
const timestampModeParams = (mode, params) => {
  if (mode === "verified_camera" || mode === "video_relative") params.set("timestamp_mode", mode);
  return params;
};
// 32-char hex id. crypto.randomUUID() is missing on non-secure origins (e.g. http://192.168.x.x).
const preparationHexId = () => {
  if (globalThis.crypto?.randomUUID) return crypto.randomUUID().replace(/-/g, "");
  if (globalThis.crypto?.getRandomValues) {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
  }
  return Array.from({ length: 32 }, () => Math.floor(Math.random() * 16).toString(16)).join("");
};
const timestampUnverified = source => !["overlay", "metadata"].includes(source);
const activityTimestamp = (a, kind) => a.timestamp_mode === "video_relative"
  ? (a[`${kind}_video_time`] || "Video Time unavailable")
  : fdt(a[kind === "detection" ? "detection_time" : `${kind}_time`]);
const etaText = seconds => Number.isFinite(seconds) ? `~${dur(seconds)} remaining` : "Estimating…";
const selectedDayKey = "cctv.selected-recording-day";
const selectedJobKey = "cctv.selected-recording-job";
const readSelectedDay = () => {
  try { return localStorage.getItem(selectedDayKey); }
  catch (e) { console.warn("Could not read the saved CCTV date selection.", e); return null; }
};
const readSelectedJob = () => {
  try { return localStorage.getItem(selectedJobKey); }
  catch (e) { console.warn("Could not read the saved CCTV job selection.", e); return null; }
};
let poll = null, state = { day: readSelectedDay(), jobId: readSelectedJob(), floor: "", logTimeMode: "all" };
let jobFloorOptions = [];
async function loadJobFloors() {
  try {
    const response = await api("/job-floors");
    jobFloorOptions = response.floors || response.required || [];
  } catch (e) {
    jobFloorOptions = [];
    console.warn("Could not load floor options.", e);
  }
  return jobFloorOptions;
}
function floorSelectOptions(selected = "", { includeAll = false } = {}) {
  const head = includeAll
    ? `<option value="" ${!selected ? "selected" : ""}>All floors</option>`
    : `<option value="">Select floor</option>`;
  return head + jobFloorOptions.map(floor =>
    `<option value="${esc(floor)}" ${floor === selected ? "selected" : ""}>${esc(floor)}</option>`
  ).join("");
}
function jobMetaFieldsHtml(prefix) {
  return `<div class="row" style="margin-top:8px">
      <label>Recording date<input id="${prefix}-video-date" type="date" required></label>
      <label>Floor<select id="${prefix}-floor" required>${floorSelectOptions()}</select></label>
    </div>
    <label style="display:block;margin-top:8px">Video remarks
      <textarea id="${prefix}-remarks" rows="2" placeholder="Optional remarks about this CCTV footage" style="width:100%"></textarea>
    </label>`;
}
function readJobMeta(prefix) {
  const video_date = $(`#${prefix}-video-date`)?.value || "";
  const floor = $(`#${prefix}-floor`)?.value || "";
  const video_remarks = ($(`#${prefix}-remarks`)?.value || "").trim() || null;
  if (!video_date) throw new Error("Select the CCTV recording date");
  if (!floor) throw new Error("Select the floor (5th, 8th, or 12th)");
  return { video_date, floor, video_remarks };
}
function selectDay(day) {
  const selected = day || null;
  if (state.day !== selected) selectJob(null);
  state.day = selected;
  try {
    if (state.day) localStorage.setItem(selectedDayKey, state.day);
    else localStorage.removeItem(selectedDayKey);
  } catch (e) { console.warn("Could not save the CCTV date selection.", e); }
}
function selectJob(jobId) {
  state.jobId = jobId || null;
  try {
    if (state.jobId) localStorage.setItem(selectedJobKey, state.jobId);
    else localStorage.removeItem(selectedJobKey);
  } catch (e) { console.warn("Could not save the CCTV job selection.", e); }
}
function selectFloor(floor) {
  state.floor = floor || "";
  selectJob(null);
}

function speedDetails(j) {
  const sample = Number(j.sample_fps);
  const target = sample >= 2
    ? '<span class="badge blue" title="Samples video at 2 FPS to improve temporal coverage of brief interactions.">Higher-coverage sampling</span>'
    : sample > 0 && sample <= 0.5
    ? '<span class="badge blue" title="Uses at most half the inference sampling rate of a 1 FPS analysis profile; measured throughput is shown below.">2× Processing Speed target</span>'
    : '<span class="badge amber">2× Processing Speed target unavailable at this sampling rate</span>';
  const measured = Number.isFinite(j.fps_actual) ? `${j.fps_actual.toFixed(2)} sampled frames/s` : "Throughput pending";
  const realtime = Number.isFinite(j.source_time_rate) ? `${j.source_time_rate.toFixed(2)}× real-time` : "real-time rate pending";
  return `${target}<div class="muted small">${measured} · ${realtime}</div>`;
}

function processingCard(j) {
  const percent = (Number(j.progress || 0) * 100).toFixed(1);
  const completed = String(j.status || "").startsWith("completed");
  const timestampLabel = j.timestamp_mode === "video_relative"
    ? (j.current_video_time || "Video-relative time pending")
    : (j.current_camera_time
      ? fdt(j.current_camera_time)
      : (completed ? "Verified CCTV time recorded for segments" : "Camera timestamp unavailable"));
  const timestampTitle = j.timestamp_mode === "video_relative"
    ? "Video-relative fallback"
    : j.timestamp_verified || (completed && j.current_camera_time)
      ? "Verified CCTV time"
      : "CCTV timestamp verification";
  const processedDuration = Number.isFinite(j.current_position_s)
    ? `${dur(j.current_position_s)} / ${dur(j.current_duration_s)}`
    : (completed ? `${j.done_videos}/${j.total_videos} segment(s) done` : "Pending");
  const verification = timestampVerificationLabel(j.timestamp_verification, j.timestamp_source, j.timestamp_verified);
  const warning = `<div class="muted small">${esc(verification)}</div>${j.timestamp_warning ? `<div class="timestamp-warning">${esc(j.timestamp_warning)}</div>` : ""}`;
  return `<div class="processing-card">
    <div class="processing-card-head"><strong>Job #${j.id} · ${esc(j.status.replace(/_/g, " "))}</strong><span>${percent}%</span></div>
    <div class="bar" role="progressbar" aria-valuenow="${percent}" aria-valuemin="0" aria-valuemax="100"><i style="width:${percent}%"></i></div>
    <div class="processing-metrics"><div><b>Processing mode</b>${speedDetails(j)}</div>
      <div><b>${timestampTitle}</b><span class="mono">${esc(timestampLabel)}</span>${warning}</div>
      <div><b>Processed duration / ETA</b><span>${processedDuration} · ${j.done_videos}/${j.total_videos} segment(s)${completed ? "" : ` · ${etaText(j.estimated_remaining_s)}`}</span></div></div>
    ${j.current_video ? `<div class="muted small mono">${esc(j.current_video.split(/[\\/]/).pop())}</div>` : ""}
  </div>`;
}

async function api(path, opt = {}) {
  const r = await fetch("/api" + path, { credentials: "same-origin", headers: opt.body && !(opt.body instanceof FormData) ? { "Content-Type": "application/json" } : {}, ...opt, body: opt.body && !(opt.body instanceof FormData) ? JSON.stringify(opt.body) : opt.body });
  if (r.status === 401 && path !== "/auth/login") { showLogin(); throw new Error("signed out"); }
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { } throw new Error(m); }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
function uploadPart(path, form, onProgress, handle = null) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    if (handle) handle.xhr = request;
    request.open("PUT", "/api" + path);
    request.withCredentials = true;
    request.upload.onprogress = event => {
      // Some browsers omit lengthComputable for multipart FormData; still advance the bar.
      if (typeof onProgress === "function" && Number(event.loaded) > 0) onProgress(event.loaded);
    };
    request.onload = () => {
      if (handle) handle.xhr = null;
      let payload;
      try {
        payload = JSON.parse(request.responseText);
      } catch {
        const message = request.status >= 200 && request.status < 300
          ? "Upload server returned an invalid response."
          : request.statusText || "Upload request failed.";
        const error = new Error(message);
        error.status = request.status;
        return reject(error);
      }
      if (request.status >= 200 && request.status < 300) return resolve(payload);
      const detail = payload.detail;
      const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail || request.statusText));
      error.status = request.status;
      reject(error);
    };
    request.onerror = () => {
      if (handle) handle.xhr = null;
      reject(new Error("Upload connection interrupted; checking saved progress before retrying."));
    };
    request.onabort = () => {
      if (handle) handle.xhr = null;
      const error = new Error("Upload cancelled");
      error.aborted = true;
      error.status = 0;
      reject(error);
    };
    request.send(form);
  });
}
function toast(msg, opts = {}) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.toggle("error", !!opts.error);
  t.classList.remove("hidden");
  clearTimeout(toast.t);
  toast.t = setTimeout(() => { t.classList.add("hidden"); t.classList.remove("error"); }, 3500);
}
function toastError(msg) { toast(msg, { error: true }); }
function showLogin() { $("#app").classList.add("hidden"); $("#login").classList.remove("hidden"); }
$("#login-form").onsubmit = async e => {
  e.preventDefault(); const f = new FormData(e.target);
  try { await api("/auth/login", { method: "POST", body: { username: f.get("username"), password: f.get("password") } }); $("#login").classList.add("hidden"); boot(); }
  catch (err) { $("#login-err").textContent = err.message; }
};
$("#logout").onclick = async () => { await api("/auth/logout", { method: "POST" }); showLogin(); };

// ------------------------------------------------------------------ shared pieces
function personTile(a) {
  const label = a.person_id || (a.employee_id ? `Employee ${a.employee_id}` : "No tracking ID");
  const detail = a.person_id ? "Temporary tracking ID" : (a.employee_id ? "Employee record" : "Tracking unavailable");
  return `<div class="tracktile"><strong>${esc(label)}</strong><small>${detail}</small></div>`;
}
function who(a) {
  if (a.employee_id) return `<span class="mono">${esc(a.employee_id)}</span> · ${esc(a.employee_name || "")}`;
  if (a.person_id) return `<span class="badge amber">Unknown</span> <span class="muted small">${esc(a.person_id)}</span>`;
  return `<span class="badge amber">Untracked${a.candidate ? " (maybe " + esc(a.candidate) + ")" : ""}</span>`;
}
function evidenceUrl(a, kind) {
  return a.evidence_urls?.[kind] || (a.has?.[kind] ? `/api/evidence/${a.id}/${kind}` : null);
}
function faceStatusLabel(a) {
  const status = a.face_status || "unavailable";
  if (status === "available") return '<span class="badge green">Clear face</span>';
  if (status === "low_quality") return '<span class="badge amber">Unclear face</span>';
  return '<span class="badge">Face image unavailable</span>';
}
function evidencePairHtml(a, opts = {}) {
  const cls = opts.className || "";
  const bodyUrl = evidenceUrl(a, "annotated") || evidenceUrl(a, "original");
  const faceUrl = evidenceUrl(a, "face");
  const track = a.person_id || (a.track_id != null ? `Person ${a.track_id}` : "");
  return `<div class="evidence-pair ${cls}">
    <div class="evidence-pane">
      <div class="evidence-label"><span>Full-body evidence</span><span class="mono">${esc(track || "")}</span></div>
      ${bodyUrl
        ? `<img loading="lazy" src="${esc(bodyUrl)}" alt="Full-body CCTV evidence with red bounding box">`
        : `<div class="evidence-missing">No full-body evidence image</div>`}
    </div>
    ${participantFacesHtml(a) || `<div class="evidence-pane face-pane">
      <div class="evidence-label"><span>Face evidence</span>${faceStatusLabel(a)}</div>
      ${faceUrl
        ? `<img loading="lazy" src="${esc(faceUrl)}" alt="Face crop matched to tracking ID ${esc(String(a.track_id ?? ""))}">`
        : `<div class="face-missing">Face image unavailable</div>`}
    </div>`}
  </div>`;
}
function isConversation(a) {
  return a.type === "INTERACTION" || a.type === "GROUP_DISCUSSION";
}
function participantLabel(p) {
  return p.label ? p.label.replace(" | ", " · ") : p.employee_id || `Person ${p.track_id}`;
}
function participantFacesHtml(a) {
  const people = a.participants || [];
  if (!isConversation(a) || !people.length) return "";
  return `<div class="evidence-pane face-pane participant-faces">
    <div class="evidence-label"><span>Face evidence per participant</span><span class="muted small">${people.length} in frame</span></div>
    <div class="pf-grid">${people.map(p => `<figure class="pf">
      ${p.face_url
        ? `<img loading="lazy" src="${esc(p.face_url)}" alt="Face crop for tracking ID ${esc(String(p.track_id))}">`
        : `<div class="face-missing">Face image unavailable</div>`}
      <figcaption class="small">${esc(participantLabel(p))}<br><span class="mono muted">Track ${esc(String(p.track_id))}${p.face_view ? " · " + esc(p.face_view.replace("_", " ")) : ""}</span></figcaption>
    </figure>`).join("")}</div>
  </div>`;
}
function participantsLine(a) {
  if (!isConversation(a)) return "";
  const people = a.participants || [];
  const count = Math.max(a.participant_count || 0, people.length);
  if (!count) return "";
  return `<div class="small"><b>Participants (${count}):</b> ${people.map(p => esc(participantLabel(p))).join(", ")}</div>`;
}
function activityVideoRef(a) {
  const file = a.video_reference || a.video_path?.split(/[\\/]/).pop() || "";
  return [a.job_id ? `Job #${a.job_id}` : "", a.video_id ? `Video #${a.video_id}` : "", file]
    .filter(Boolean).join(" · ");
}
function card(a) {
  const src = a.identity_source === "seat" ? '<span class="badge blue" title="Identified by seat assignment, no face match">seat-assigned</span>' : "";
  const recordingDateInfo = a.recording_date
    ? `<div class="timestamp-warning">Recording date ${esc(a.recording_date)} (${esc(a.recording_date_source || "source unavailable")}); this is a grouping date, not verified camera time.</div>`
    : "";
  const timeWarning = a.timestamp_mode === "video_relative"
    ? `<div class="timestamp-warning">${esc(a.timestamp_warning || "Camera date/time unavailable; this event uses video-relative time.")}</div>`
    : timestampUnverified(a.timestamp_source)
    ? `<div class="timestamp-warning">Camera time source: ${esc(timestampSource(a.timestamp_source))}. Verify before using activity times.</div>`
    : `<div class="muted small">Camera timestamp: ${esc(timestampSource(a.timestamp_source))}</div>`;
  return `<article class="ev" data-id="${a.id}" tabindex="0">
    <div class="shot pair-shot">${evidencePairHtml(a)}
      <div class="stamp mono"><span>${esc(a.camera || "")}</span><span>${activityTimestamp(a, "start")}</span></div>${personTile(a)}</div>
    <div class="info"><div class="who">${who(a)} ${src}</div>
      <div class="what ${a.is_violation ? "" : "info-only"}">${TYPE[a.type] || a.type}${a.is_violation ? "" : " (not a violation)"}</div>
      <div class="muted small mono">${activityTimestamp(a, "start")} – ${activityTimestamp(a, "end")} · ${eventDur(a)} · ${a.evidence_ref}</div>
      ${participantsLine(a)}
      ${activityVideoRef(a) ? `<div class="muted small mono">${esc(activityVideoRef(a))}</div>` : ""}
      ${recordingDateInfo}
      <div class="muted small">${a.confidence == null ? "Detection confidence unavailable" : `Detection confidence ${(Number(a.confidence) * 100).toFixed(0)}%`}</div>${timeWarning}</div></article>`;
}
function bindCards(root, items) {
  root.querySelectorAll(".ev").forEach(el => { const open = () => openModal(items.find(x => x.id == el.dataset.id)); el.onclick = open; el.onkeydown = e => e.key === "Enter" && open(); });
  root.querySelectorAll(".evidence-pane img").forEach(img => {
    img.onerror = () => {
      const pane = img.closest(".evidence-pane");
      if (!pane) return;
      img.remove();
      if (!pane.querySelector(".evidence-missing, .face-missing")) {
        const missing = document.createElement("div");
        missing.className = pane.classList.contains("face-pane") ? "face-missing" : "evidence-missing";
        missing.textContent = pane.classList.contains("face-pane")
          ? "Face image could not be loaded"
          : "Full-body evidence could not be loaded";
        pane.appendChild(missing);
      }
    };
  });
}
function openModal(a) {
  const q = a.face_quality_detail || {}, kinds = ["annotated", "original", "face"].filter(k => evidenceUrl(a, k));
  const lab = { annotated: "Full-body (red box)", original: "Original CCTV frame", face: "Clear face crop" };
  $("#modal-body").innerHTML = `<div class="head"><div><h2>${TYPE[a.type] || a.type} <span class="muted mono small">${a.evidence_ref}</span></h2><div>${who(a)}</div></div><button class="btn" id="mclose">Close</button></div>
    ${evidencePairHtml(a, { className: "modal-evidence-pair" })}
    <div class="grid g2"><div><div class="tabs" id="tabs">${kinds.map((k, i) => `<button data-k="${k}" class="${i ? "" : "on"}">${lab[k]}</button>`).join("")}</div>
      <div id="mimg">${kinds.length ? `<img class="big" src="${esc(evidenceUrl(a, kinds[0]))}" alt="Full-size CCTV evidence">` : '<p class="muted">No images stored.</p>'}</div>
      <p class="note" id="mnote"></p></div>
      <dl class="kv"><dt>Department</dt><dd>${esc(a.department || "-")} ${a.group ? `<span class="badge">${a.group}</span>` : ""}</dd>
        <dt>Team leader</dt><dd>${esc(a.team_leader || "-")}</dd><dt>Camera</dt><dd>${esc(a.camera || "-")}</dd>
        <dt>Camera time source</dt><dd>${esc(timestampSource(a.timestamp_source))}${timestampUnverified(a.timestamp_source) ? " — unverified" : ""}</dd>
        ${a.recording_date ? `<dt>Recording-date grouping</dt><dd>${esc(a.recording_date)} (${esc(a.recording_date_source || "unknown source")}; not verified CCTV time)</dd>` : ""}
        <dt>Start</dt><dd class="mono">${activityTimestamp(a, "start")}</dd><dt>End</dt><dd class="mono">${activityTimestamp(a, "end")}</dd><dt>Duration</dt><dd>${eventDur(a)}${a.excess_s ? ` (excess ${dur(a.excess_s)})` : ""}</dd>
        ${isConversation(a) ? `<dt>Participants</dt><dd>${Math.max(a.participant_count || 0, (a.participants || []).length)} · ${(a.participants || []).map(p => esc(participantLabel(p))).join(", ") || "-"}</dd>` : ""}
        <dt>Session</dt><dd>${a.session || "-"}</dd>        <dt>Temporary tracking ID</dt><dd>${esc(a.person_id || "-")}</dd>
        <dt>Identity</dt><dd>${a.person_id ? `Temporary tracking ID (not an employee identity)${a.identity_source ? " via " + a.identity_source : ""}` : `${a.identity_status}${a.identity_source ? " via " + a.identity_source : ""}${a.identity_confidence ? " (" + a.identity_confidence.toFixed(2) + ")" : ""}`}</dd>
        <dt>Face image</dt><dd>${a.face_status || "unavailable"}${a.face_quality != null ? " · quality " + a.face_quality.toFixed(2) : ""}</dd>
        ${q.size_px ? `<dt>Face crop details</dt><dd class="small">${q.size_px}px wide · sharpness ${q.sharpness} · brightness ${q.brightness} · yaw ${q.yaw_ratio}</dd>` : ""}
        ${(q.reasons || []).length ? `<dt>Face quality notes</dt><dd class="small">${esc(q.reasons.join(", "))}</dd>` : ""}
        ${a.notes ? `<dt>Notes</dt><dd class="small">${esc(a.notes)}</dd>` : ""}</dl></div>`;
  const note = k => { const n = $("#mnote"); const t = { face: "Native CCTV face crop for this tracking ID only. Eyes levelled; no AI rewrite of appearance.", annotated: "Full-body annotated evidence with red bounding box.", original: "Untouched frame as decoded from the recording." }[k] || ""; n.textContent = t; n.classList.toggle("hidden", !t); };
  const bindModalImageError = () => {
    const img = $("#mimg img");
    if (img) img.onerror = () => { $("#mimg").innerHTML = '<p class="muted">Saved evidence could not be loaded.</p>'; };
  };
  bindModalImageError();
  note(kinds[0]);
  $("#tabs")?.addEventListener("click", e => { const k = e.target.dataset.k; if (!k) return; $("#tabs .on").classList.remove("on"); e.target.classList.add("on"); $("#mimg img").src = evidenceUrl(a, k); bindModalImageError(); note(k); });
  $("#mclose").onclick = closeModal; $("#modal").classList.remove("hidden"); $("#modal").onclick = e => e.target.id === "modal" && closeModal();
}
const closeModal = () => $("#modal").classList.add("hidden");
document.addEventListener("keydown", e => e.key === "Escape" && closeModal());

// ------------------------------------------------------------------ pages
const isCalendarDate = day => {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day || "")) return false;
  const parsed = new Date(`${day}T00:00:00Z`);
  return Number.isFinite(parsed.getTime()) && parsed.toISOString().slice(0, 10) === day;
};
let calendarDays = [];
async function availableDates() {
  const query = state.floor ? `?floor=${encodeURIComponent(state.floor)}` : "";
  const days = await api("/reports/dates" + query);
  // A saved selection that no longer has CCTV footage falls back to the newest recording date.
  if (!isCalendarDate(state.day) || (days.length && !days.includes(state.day))) selectDay(days[0] || "");
  calendarDays = days;
  return days;
}
async function dateOptions() {
  const days = await availableDates();
  const options = state.day && !days.includes(state.day) ? [state.day, ...days] : days;
  return options.length
    ? options.map(day => `<option value="${esc(day)}" ${day === state.day ? "selected" : ""}>${esc(day)}</option>`).join("")
    : '<option value="">No recording dates available</option>';
}
// CCTV recording dates read from the footage itself (camera overlay / embedded metadata) or manual video_date.
const datePicker = () => `<label>CCTV recording date<select id="day" aria-label="Select CCTV recording date">${
  calendarDays.length
    ? calendarDays.map(day => `<option value="${esc(day)}" ${day === state.day ? "selected" : ""}>${esc(day)}</option>`).join("")
    : '<option value="">No CCTV recording dates yet</option>'
}</select></label>`;
const floorFilter = () => `<label>Floor<select id="floor-filter" aria-label="Filter by floor">${
  floorSelectOptions(state.floor, { includeAll: true })
}</select></label>`;

async function initializeCalendarPage() {
  await loadJobFloors();
  await availableDates();
}

async function recordingOptions(day, floor = state.floor) {
  const params = new URLSearchParams();
  if (floor) params.set("floor", floor);
  const sources = day ? await api(`/reports/${encodeURIComponent(day)}/sources${params.toString() ? "?" + params : ""}`) : [];
  const usable = sources.filter(source =>
    ["completed", "completed_with_errors", "running", "queued"].includes(source.job_status));
  const preferred = usable.find(source => String(source.job_id) === state.jobId);
  const selected = preferred ? String(preferred.job_id) : null;
  selectJob(selected);
  return sources.length ? `<option value="" ${selected ? "" : "selected"}>All videos / jobs for this date</option>${sources.map(source =>
    `<option value="${source.job_id}" ${String(source.job_id) === selected ? "selected" : ""}>Job #${source.job_id}${source.floor ? " · " + esc(source.floor) : ""} · ${esc(source.label)} · ${source.chunk_count} segment(s) · ${esc(source.job_status)}</option>`
  ).join("")}` : '<option value="">No videos for this date</option>';
}

async function activityLogOptions(day, timestampMode = "all", jobId = state.jobId) {
  if (!day) return { people: [], types: [], cameras: [] };
  const items = [];
  let offset = 0, total = 0;
  do {
    // The existing API exposes historical person observations through this legacy flag.
    const p = timestampModeParams(timestampMode, new URLSearchParams({
      include_detections: "true", limit: 200, offset,
    }));
    p.set("day", day);
    if (jobId) p.set("job_id", jobId);
    const page = await api("/activities?" + p);
    if (!page.items.length) break;
    items.push(...page.items);
    total = page.total;
    offset += page.items.length;
  } while (offset < total && offset > 0);

  const people = new Map();
  for (const activity of items) {
    let key, person;
    if (activity.employee_id) {
      key = `employee:${activity.employee_id}`;
      person = { employee_id: activity.employee_id, track_id: null, camera: null,
        person_id: `${activity.employee_id}${activity.employee_name ? " · " + activity.employee_name : ""}` };
    } else if (activity.track_id != null) {
      key = `track:${activity.camera || ""}:${activity.track_id}`;
      person = { employee_id: null, track_id: activity.track_id, camera: activity.camera,
        person_id: activity.person_id || `Person ${activity.track_id}` };
    } else {
      key = "unknown";
      person = { employee_id: null, track_id: null, camera: null, person_id: "Unknown" };
    }
    people.set(key, person);
  }
  return {
    people: [...people.values()].sort((a, b) => a.person_id.localeCompare(b.person_id)),
    types: [...new Set(items.map(item => item.type))].sort(),
    cameras: await api(`/activity-cameras?${timestampModeParams(
      timestampMode, new URLSearchParams({ day, ...(jobId ? { job_id: jobId } : {}) }),
    )}`),
  };
}

async function pageDetections(v) {
  await initializeCalendarPage();
  v.innerHTML = `<div class="head"><div><h1>Detections</h1><div class="muted">Detected people (any posture) and standing conversations with saved CCTV evidence</div></div>
    <div class="row">
      ${datePicker()}
      ${floorFilter()}
      <a class="btn primary" id="detections-pdf" style="text-decoration:none" title="PDF of exactly the detections listed below">Download PDF</a></div></div>
    <div id="detection-summary" class="kpis"></div>
    <p class="note">Person Detection shows every tracked person with a bounding box and Tracking ID. Standing Interaction records still require stationary standing participants and more than 600 continuous seconds (10 minutes) of CCTV footage time; people walking or passing through are excluded. PDF groups detections by footage and includes the manual Video date, Floor, and Remarks from the job.</p>
    <div class="cards" id="cards"></div>
    <div class="row" style="margin-top:14px"><button class="btn" id="more">Load more</button><span class="muted small" id="count"></span></div>`;
  let offset = 0, total = 0, items = [], summaryDay = "";
  const load = async reset => {
    if (reset) {
      offset = 0;
      total = 0;
      items = [];
      $("#cards").innerHTML = "";
    }
    const day = $("#day").value;
    if (!day) {
      $("#detection-summary").innerHTML = '<p class="muted">No recording dates are available.</p>';
      $("#cards").innerHTML = "";
      $("#count").textContent = "No recording dates";
      $("#more").classList.add("hidden");
      return;
    }
    const pdfParams = new URLSearchParams({ timestamp_mode: "verified_camera" });
    if (state.jobId) pdfParams.set("job_id", state.jobId);
    $("#detections-pdf").href = `/api/reports/${encodeURIComponent(day)}/pdf?${pdfParams}`;
    if (summaryDay !== day) {
      const params = new URLSearchParams({
        day, include_detections: "true", limit: 200, timestamp_mode: "verified_camera",
      });
      if (state.jobId) params.set("job_id", state.jobId);
      const listed = await api("/activities?" + params);
      const personRows = listed.items.filter(a => a.type === "PERSON_DETECTED");
      const conversationRows = listed.items.filter(a => QUALIFYING_TYPES.includes(a.type));
      const uniqueTracks = new Set(personRows.map(a => `${a.camera || ""}:${a.track_id}`).filter(k => !k.endsWith(":")));
      $("#detection-summary").innerHTML = `<div class="kpi"><b>${uniqueTracks.size || personRows.length}</b>People detected</div>
        <div class="kpi"><b>${personRows.length}</b>Person detection records</div>
        <div class="kpi red"><b>${conversationRows.length}</b>Qualifying conversations</div>`;
      summaryDay = day;
    }
    const p = new URLSearchParams({
      include_detections: "true", limit: 24, offset, timestamp_mode: "verified_camera",
    });
    p.set("day", day);
    if (state.jobId) p.set("job_id", state.jobId);
    const result = await api("/activities?" + p);
    total = result.total;
    offset += result.items.length;
    const incoming = result.items;
    items = items.concat(incoming);
    $("#cards").insertAdjacentHTML("beforeend", incoming.map(card).join(""));
    bindCards($("#cards"), items);
    $("#count").textContent = `${items.length} loaded of ${total} saved evidence records`;
    $("#more").classList.toggle("hidden", offset >= total);
    if (!items.length) $("#cards").innerHTML = '<p class="muted">No saved evidence records match this selection.</p>';
  };
  $("#day").onchange = async e => {
    selectDay(e.target.value);
    summaryDay = "";
    load(true);
  };
  $("#floor-filter").onchange = async e => {
    selectFloor(e.target.value);
    await availableDates();
    $("#day").innerHTML = calendarDays.length
      ? calendarDays.map(day => `<option value="${esc(day)}" ${day === state.day ? "selected" : ""}>${esc(day)}</option>`).join("")
      : '<option value="">No CCTV recording dates yet</option>';
    summaryDay = "";
    load(true);
  };
  $("#more").onclick = () => load(false); load(true);
}

async function pageLog(v) {
  await initializeCalendarPage();
  v.innerHTML = `<div class="head"><div><h1>Activity log</h1></div><div class="row">${datePicker()}
    ${floorFilter()}</div></div>
    <div class="panel tablewrap"><table class="activity-log"><thead><tr><th>Full-body + Face</th><th>Person / Employee</th><th>Activity</th><th>Start</th><th>End</th><th>Duration</th><th>Confidence</th><th>Camera</th><th>Identity</th><th>Ref</th></tr></thead><tbody id="rows"></tbody></table></div>
    <div class="row" style="margin-top:10px"><button class="btn" id="more-log">Load more</button><span class="muted small" id="log-count"></span></div>`;
  let offset = 0, items = [];
  const load = async reset => {
    if (reset) { offset = 0; items = []; $("#rows").innerHTML = ""; }
    if (!$("#day").value) {
      $("#rows").innerHTML = '<tr><td colspan="10" class="muted">No recording dates are available.</td></tr>';
      $("#log-count").textContent = "No recording dates";
      $("#more-log").classList.add("hidden");
      return;
    }
    const p = new URLSearchParams({
      include_detections: "true", limit: 200, offset,
    });
    p.set("day", $("#day").value);
    try {
      const r = await api("/activities?" + p);
      items = items.concat(r.items); offset += r.items.length;
      const html = r.items.map(a => { return `<tr class="click" data-id="${a.id}"><td>${evidencePairHtml(a, { className: "log-evidence-pair" })}</td>
        <td>${esc(a.employee_id ? `${a.employee_id} · ${a.employee_name || ""}` : `Unknown${a.person_id ? ` · ${a.person_id}` : ""}`)}</td>
        <td>${esc(TYPE[a.type] || a.type)}${a.is_violation ? "" : '<div class="muted small">Not a violation</div>'}</td>
        <td class="mono">${activityTimestamp(a, "start")}</td><td class="mono">${activityTimestamp(a, "end")}</td><td>${eventDur(a)}</td>
        <td>${a.confidence == null ? "N/A" : `${(Number(a.confidence) * 100).toFixed(0)}%`}</td>
        <td>${esc(a.camera || "")}<div class="muted small">${esc(timestampSource(a.timestamp_source))}</div>
          ${a.recording_date ? `<div class="muted small">Recording date ${esc(a.recording_date)} (${esc(a.recording_date_source || "unknown")})</div>` : ""}</td>
        <td>${esc(a.identity_status || "Unknown")}<div class="muted small">${esc(a.identity_source || "")}</div></td>
        <td class="mono small">${esc(a.evidence_ref)}${activityVideoRef(a) ? `<div class="muted">${esc(activityVideoRef(a))}</div>` : ""}</td></tr>`; }).join("");
      if (reset && !r.total) $("#rows").innerHTML = '<tr><td colspan="10" class="muted">No activity for this selection.</td></tr>';
      else $("#rows").insertAdjacentHTML("beforeend", html);
      $("#log-count").textContent = `${items.length} of ${r.total}`;
      $("#more-log").classList.toggle("hidden", items.length >= r.total);
      $("#rows").querySelectorAll("tr.click").forEach(tr => tr.onclick = () => openModal(items.find(x => x.id == tr.dataset.id)));
    } catch (e) {
      if (e.message !== "signed out") {
        $("#rows").innerHTML = `<tr><td colspan="10" class="note">${esc(e.message)}</td></tr>`;
        $("#log-count").textContent = "Could not load activities";
      }
    }
  };
  $("#day").onchange = async e => {
    selectDay(e.target.value);
    load(true);
  };
  $("#floor-filter").onchange = async e => {
    selectFloor(e.target.value);
    await availableDates();
    $("#day").innerHTML = calendarDays.length
      ? calendarDays.map(day => `<option value="${esc(day)}" ${day === state.day ? "selected" : ""}>${esc(day)}</option>`).join("")
      : '<option value="">No CCTV recording dates yet</option>';
    load(true);
  };
  $("#more-log").onclick = () => load(false);
  load(true);
}

// ------------------------------------------------------------------ live report (common read-only view)
const LIVE_TYPE = {
  INTERACTION: "Long one-to-one talk",
  GROUP_DISCUSSION: "Group discussion",
  STANDING_LONG: "Standing alone",
};
function liveEventLabel(a) {
  return LIVE_TYPE[a.type] || TYPE[a.type] || a.type;
}
function liveWho(a) {
  if (a.employee_id) return `${a.employee_name || "Employee"} (${a.employee_id})`;
  if (a.person_id) return `Unknown person · ${a.person_id}`;
  if (a.track_id != null) return `Unknown person · Track ${a.track_id}`;
  return "Untracked person";
}
function liveEventTime(a, kind) {
  return activityTimestamp(a, kind === "detection" ? "detection" : kind);
}
async function fetchQualifyingActivities(day, jobId) {
  if (!day) return [];
  const items = [];
  let offset = 0, total = 0;
  do {
    const p = new URLSearchParams({ day, limit: "200", offset: String(offset) });
    if (jobId) p.set("job_id", jobId);
    const page = await api("/activities?" + p);
    if (!page.items?.length) break;
    items.push(...page.items);
    total = page.total || items.length;
    offset += page.items.length;
  } while (offset < total);
  return items.filter(a => a.is_violation === true && QUALIFYING_TYPES.includes(a.type));
}
function livePeopleBuckets(events) {
  const known = new Map();
  const unknown = new Map();
  for (const a of events) {
    if (a.employee_id) {
      const key = a.employee_id;
      const row = known.get(key) || { key, name: a.employee_name || a.employee_id, employee_id: a.employee_id, count: 0, total_s: 0 };
      row.count += 1;
      row.total_s += Number(a.duration_s) || 0;
      known.set(key, row);
    } else {
      const key = a.person_id || (a.track_id != null ? `track:${a.track_id}` : `event:${a.id}`);
      const row = unknown.get(key) || { key, name: liveWho(a), person_id: a.person_id || "", count: 0, total_s: 0 };
      row.count += 1;
      row.total_s += Number(a.duration_s) || 0;
      unknown.set(key, row);
    }
  }
  const sortRows = rows => [...rows].sort((a, b) => b.count - a.count || b.total_s - a.total_s);
  return { known: sortRows(known.values()), unknown: sortRows(unknown.values()) };
}
function liveStatusBadge(status) {
  if (!status) return '<span class="badge">No job selected</span>';
  if (status === "running") return '<span class="badge amber">Live · analysing</span>';
  if (status === "queued") return '<span class="badge amber">Queued</span>';
  if (status === "completed") return '<span class="badge green">Completed</span>';
  if (status === "completed_with_errors") return '<span class="badge amber">Completed with errors</span>';
  if (status === "failed" || status === "cancelled") return `<span class="badge red">${esc(status.replace(/_/g, " "))}</span>`;
  return `<span class="badge">${esc(status.replace(/_/g, " "))}</span>`;
}
async function pageLiveReport(v) {
  await initializeCalendarPage();
  const sources = await recordingOptions(state.day);
  v.innerHTML = `<div class="live-report" id="live-report">
    <div class="head">
      <div>
        <h1>Live Report</h1>
        <div class="muted">Plain-language view of qualifying standing conversations and long standing — updates while a job is analysing.</div>
      </div>
      <div class="row between">
        <div class="row filters">
          ${datePicker()}
          ${floorFilter()}
          <label>Video / job<select id="job-id">${sources}</select></label>
        </div>
        <label class="tech-toggle"><input type="checkbox" id="live-tech"> Show technical details</label>
      </div>
    </div>
    <div class="panel job-context" id="live-context"><p class="muted">Loading…</p></div>
    <div class="panel live-progress" id="live-progress" hidden></div>
    <div class="kpis" id="live-kpis"></div>
    <div class="panel timeline" id="live-timeline"></div>
    <div class="event-list" id="live-events"></div>
    <div class="panel people" id="live-people"></div>
    <div class="panel tech-panel tech-only" id="live-tech-panel" hidden></div>
    <div class="row actions" id="live-actions"></div>
  </div>`;

  const root = $("#live-report");
  let peopleTab = "known";
  let lastJob = null;
  let lastEvents = [];

  const applyTech = () => {
    const on = $("#live-tech").checked;
    root.classList.toggle("show-tech", on);
    $("#live-tech-panel").hidden = !on || !lastJob;
  };

  const renderPeople = () => {
    const { known, unknown } = livePeopleBuckets(lastEvents);
    const rows = peopleTab === "known" ? known : unknown;
    const list = rows.length
      ? `<div class="tablewrap"><table><thead><tr><th>Person</th><th>Events</th><th>Total duration</th></tr></thead><tbody>${
        rows.map(r => `<tr><td>${esc(r.name)}${r.employee_id ? ` <span class="mono muted small">${esc(r.employee_id)}</span>` : ""}${r.person_id ? ` <span class="mono muted small">${esc(r.person_id)}</span>` : ""}</td><td>${r.count}</td><td>${dur(r.total_s)}</td></tr>`).join("")
      }</tbody></table></div>`
      : `<p class="muted">${peopleTab === "known" ? "No known employees in qualifying events yet." : "No unknown tracking IDs in qualifying events yet."}</p>`;
    $("#live-people").innerHTML = `<div class="row between"><h2 style="margin:0">People</h2>
      <div class="tabs" id="live-people-tabs">
        <button type="button" data-tab="known" class="${peopleTab === "known" ? "on" : ""}">Known employees (${known.length})</button>
        <button type="button" data-tab="unknown" class="${peopleTab === "unknown" ? "on" : ""}">Unknown (${unknown.length})</button>
      </div></div>${list}`;
    $("#live-people-tabs")?.querySelectorAll("button").forEach(btn => {
      btn.onclick = () => { peopleTab = btn.dataset.tab; renderPeople(); };
    });
  };

  const renderEvents = (events) => {
    lastEvents = events;
    const sorted = [...events].sort((a, b) => String(a.start_time || a.start || "").localeCompare(String(b.start_time || b.start || "")));
    const hasVerified = sorted.some(a => a.timestamp_mode !== "video_relative");
    const markers = sorted.map(a => {
      const t = liveEventTime(a, "start");
      const short = String(t).includes(" ") ? String(t).slice(11, 16) : String(t).slice(0, 5);
      return `<button type="button" class="timeline-marker" data-jump="${a.id}" title="${esc(liveEventLabel(a))}">${esc(short || "—")}</button>`;
    }).join("");
    $("#live-timeline").innerHTML = `<h2>Timeline</h2>
      <div class="timeline-track">
        ${hasVerified ? '<span class="timeline-lunch" title="Lunch is excluded only when CCTV time is verified">Lunch 13:00–14:00 (excluded when verified)</span>' : '<span class="muted small">Lunch exclusion applies only with verified CCTV clock time.</span>'}
        ${markers || '<span class="muted small">No qualifying events on the timeline yet.</span>'}
      </div>`;
    $("#live-timeline").querySelectorAll("[data-jump]").forEach(btn => {
      btn.onclick = () => document.getElementById(`live-event-${btn.dataset.jump}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });

    if (!sorted.length) {
      $("#live-events").innerHTML = `<div class="panel"><p class="muted">No qualifying events yet${lastJob && ["running", "queued"].includes(lastJob.status) ? " — analysis is still running." : "."}</p></div>`;
    } else {
      $("#live-events").innerHTML = sorted.map(a => {
        const people = (a.participants || []).map(participantLabel).filter(Boolean);
        const whoLine = people.length ? people.join(", ") : liveWho(a);
        return `<article class="panel event-card" id="live-event-${a.id}">
          <div class="event-head">
            <h4>${esc(liveEventLabel(a))}</h4>
            <span class="badge">${esc(eventDur(a))}</span>
          </div>
          <div class="grid g2 event-body">
            <div class="event-facts">
              <p><span class="muted">Who:</span> ${esc(whoLine)}</p>
              <p><span class="muted">When:</span> <span class="mono">${esc(liveEventTime(a, "start"))}</span> → <span class="mono">${esc(liveEventTime(a, "end"))}</span></p>
              <p><span class="muted">Where:</span> ${esc(a.camera || "Camera n/a")}${lastJob?.floor ? ` · Floor ${esc(lastJob.floor)}` : ""}</p>
              ${a.timestamp_mode === "video_relative" ? `<p class="timestamp-warning">${esc(a.timestamp_warning || "Camera date/time unavailable; video-relative time.")}</p>` : ""}
              <div class="event-tech tech-only">
                <dl class="kv">
                  <dt>Type code</dt><dd class="mono">${esc(a.type)}</dd>
                  <dt>Track / person</dt><dd class="mono">${esc(a.person_id || a.track_id || "—")}</dd>
                  <dt>Job · video</dt><dd class="mono">${esc(activityVideoRef(a) || "—")}</dd>
                  <dt>Confidence</dt><dd>${a.confidence == null ? "N/A" : `${(Number(a.confidence) * 100).toFixed(0)}%`}</dd>
                  <dt>Evidence ref</dt><dd class="mono">${esc(a.evidence_ref || "—")}</dd>
                </dl>
              </div>
            </div>
            <div class="event-evidence">${evidencePairHtml(a, { className: "report-evidence-pair" })}</div>
          </div>
        </article>`;
      }).join("");
      $("#live-events").querySelectorAll(".event-card").forEach(cardEl => {
        cardEl.style.cursor = "pointer";
        const id = Number(cardEl.id.replace("live-event-", ""));
        cardEl.onclick = e => {
          if (e.target.closest("a,button,img")) return;
          const item = sorted.find(x => x.id === id);
          if (item) openModal(item);
        };
      });
    }
    renderPeople();
  };

  const renderKpis = (events, job) => {
    const oneToOne = events.filter(a => a.type === "INTERACTION").length;
    const group = events.filter(a => a.type === "GROUP_DISCUSSION").length;
    const standing = events.filter(a => a.type === "STANDING_LONG").length;
    const people = new Set(events.map(a => a.employee_id || a.person_id || (a.track_id != null ? `t${a.track_id}` : `e${a.id}`)));
    const longest = events.reduce((m, a) => Math.max(m, Number(a.duration_s) || 0), 0);
    $("#live-kpis").innerHTML = `
      <div class="kpi"><b>${events.length}</b>Qualifying events</div>
      <div class="kpi"><b>${oneToOne}</b>Long one-to-one talks</div>
      <div class="kpi"><b>${group}</b>Group discussions</div>
      <div class="kpi"><b>${standing}</b>Standing alone</div>
      <div class="kpi"><b>${people.size}</b>People involved</div>
      <div class="kpi amber"><b>${longest ? dur(longest) : "—"}</b>Longest event</div>
      <div class="kpi tech-only"><b>${job?.person_detections ?? "—"}</b>Person detections (tech)</div>
      <div class="kpi tech-only"><b>${job ? `${job.done_videos ?? 0}/${job.total_videos ?? 0}` : "—"}</b>Segments done (tech)</div>`;
  };

  const renderContext = (job, day) => {
    if (!day) {
      $("#live-context").innerHTML = `<p class="muted">No recording dates available yet. Process a video first.</p>`;
      return;
    }
    if (!job) {
      $("#live-context").innerHTML = `<div class="status-badges">${liveStatusBadge("")}<span class="muted">Date <strong>${esc(day)}</strong>${state.floor ? ` · Floor <strong>${esc(state.floor)}</strong>` : ""} · all jobs for this date</span></div>
        <p class="muted small">Select a specific job for live progress and job remarks.</p>`;
      return;
    }
    $("#live-context").innerHTML = `<div class="status-badges">${liveStatusBadge(job.status)}
        <span>Job <strong>#${job.id}</strong></span>
        <span class="muted">Date <strong>${esc(job.video_date || day)}</strong></span>
        ${job.floor ? `<span class="muted">Floor <strong>${esc(job.floor)}</strong></span>` : ""}
      </div>
      ${job.video_remarks ? `<p class="remarks">${esc(job.video_remarks)}</p>` : '<p class="muted small remarks">No remarks saved for this job.</p>'}`;
  };

  const renderProgress = (job) => {
    const el = $("#live-progress");
    if (!job || !["running", "queued"].includes(job.status)) {
      el.hidden = true;
      el.innerHTML = "";
      return;
    }
    el.hidden = false;
    el.innerHTML = `<h2>Live progress</h2>${processingCard(job)}`;
  };

  const renderTechPanel = (job) => {
    if (!job) {
      $("#live-tech-panel").innerHTML = "";
      return;
    }
    const videos = (job.videos || []).map(x => `<tr>
      <td class="small mono">${esc((x.path || "").split(/[\\/]/).pop())}</td>
      <td>${esc(x.camera || "—")}</td>
      <td>${esc(x.status)}${x.status === "running" ? ` ${(Number(x.progress || 0) * 100).toFixed(0)}%` : ""}</td>
      <td class="small">${esc(timestampVerificationLabel(x.timestamp_verification, x.time_source, x.timestamp_verified))}</td>
    </tr>`).join("");
    $("#live-tech-panel").innerHTML = `<h2>Technical details</h2>
      <dl class="kv">
        <dt>Job status</dt><dd>${esc(job.status)}</dd>
        <dt>Progress</dt><dd>${(Number(job.progress || 0) * 100).toFixed(1)}% · ${job.done_videos || 0}/${job.total_videos || 0} segments</dd>
        <dt>Mode</dt><dd>${esc(job.timestamp_mode || "—")}</dd>
        <dt>Events saved</dt><dd>${job.events ?? 0} qualifying · ${job.person_detections ?? 0} person detections</dd>
      </dl>
      ${videos ? `<div class="tablewrap" style="margin-top:10px"><table><thead><tr><th>File</th><th>Camera</th><th>Status</th><th>Timestamp</th></tr></thead><tbody>${videos}</tbody></table></div>` : ""}
      <p class="muted small" style="margin-top:8px"><a href="#/process">Open Process videos</a> for full job log and annotated playback.</p>`;
  };

  const renderActions = (day, jobId) => {
    if (!day) {
      $("#live-actions").innerHTML = "";
      return;
    }
    const jobParam = jobId ? `?job_id=${encodeURIComponent(jobId)}` : "";
    $("#live-actions").innerHTML = `
      <a class="btn primary" style="text-decoration:none" href="/api/reports/${encodeURIComponent(day)}/pdf${jobParam}">Download PDF</a>
      <a class="btn primary" style="text-decoration:none" href="/api/reports/${encodeURIComponent(day)}/xlsx${jobParam}">Download Excel</a>
      <a class="btn" style="text-decoration:none" href="#/reports">Open Daily reports</a>
      <a class="btn ghost" style="text-decoration:none" href="#/detections">Open Detections</a>`;
  };

  let loading = false;
  const refresh = async () => {
    if (loading || !$("#live-report")) return;
    loading = true;
    try {
      const day = $("#day")?.value || state.day;
      const jobId = $("#job-id")?.value || "";
      selectDay(day);
      selectJob(jobId || null);
      renderActions(day, jobId);

      let job = null;
      if (jobId) {
        try { job = await api("/jobs/" + jobId); }
        catch (e) { toast(e.message); }
      }
      lastJob = job;
      renderContext(job, day);
      renderProgress(job);
      renderTechPanel(job);
      applyTech();

      let events = [];
      try { events = day ? await fetchQualifyingActivities(day, jobId || null) : []; }
      catch (e) {
        $("#live-events").innerHTML = `<div class="panel"><p class="note">${esc(e.message)}</p></div>`;
        return;
      }
      renderKpis(events, job);
      renderEvents(events);

      const live = job && ["running", "queued"].includes(job.status);
      if (live && !poll) poll = setInterval(() => { refresh().catch(() => { }); }, 4000);
      if (!live && poll) { clearInterval(poll); poll = null; }
    } finally {
      loading = false;
    }
  };

  $("#live-tech").onchange = applyTech;
  $("#day").onchange = async e => {
    selectDay(e.target.value);
    $("#job-id").innerHTML = await recordingOptions(state.day);
    clearInterval(poll); poll = null;
    await refresh();
  };
  $("#floor-filter").onchange = async e => {
    selectFloor(e.target.value);
    await availableDates();
    $("#day").innerHTML = calendarDays.length
      ? calendarDays.map(day => `<option value="${esc(day)}" ${day === state.day ? "selected" : ""}>${esc(day)}</option>`).join("")
      : '<option value="">No CCTV recording dates yet</option>';
    $("#job-id").innerHTML = await recordingOptions(state.day);
    clearInterval(poll); poll = null;
    await refresh();
  };
  $("#job-id").onchange = async e => {
    selectJob(e.target.value);
    clearInterval(poll); poll = null;
    await refresh();
  };
  applyTech();
  await refresh();
}

// ------------------------------------------------------------------ process videos
let uploadedChunks = new Set(), openJob = null;
async function pageProcess(v) {
  const sys = await api("/system/status"); const employees = await api("/employees");
  await loadJobFloors();
  const seatCameras = [...new Set(employees.filter(e => e.has_seat && e.seat_camera).map(e => e.seat_camera))].sort();
  v.innerHTML = `<div class="head"><div><h1>Process videos</h1><div class="muted">YOLO11 person detection and ByteTrack IDs with registered employee face matching. Hard-disk recordings are read in place.</div></div></div>
    <div class="panel" style="margin-bottom:14px"><h3>Upload a CCTV recording</h3><div class="row"><label>Video file<input id="upload-files" type="file" multiple></label><button class="btn primary" id="upload">Upload and process</button></div>
    ${jobMetaFieldsHtml("upload")}
    <p class="muted small">Select videos from any drive or folder available in the system file picker; no hard-coded paths or manual copy are needed. Keep the drive connected until upload finishes. Transfers resume in streamed 64 MB parts, with upload and chunking progress. There is no application-level total-size limit; available storage and server/proxy limits apply. FFmpeg probes the file contents, so any extension is accepted when the video stream is decodable. Each recording is processed as one continuous timeline: its CCTV date and time are read from the footage, and any internal segmentation is handled automatically. If interrupted, reconnect the drive and reselect the same files to resume. Recording date, floor, and remarks are saved on the analysis job.</p><div id="upload-status" class="muted small"></div></div>
    ${!sys.models.yolo_pose ? `<p class="note">YOLO pose model is missing — see models/README.md.</p>` : ""}
    ${!sys.models.insightface ? `<p class="note">Employee face recognition is unavailable: install the InsightFace dependency from requirements.txt.</p>` : ""}
    <p class="note">Workstation departures require the video camera ID to match a configured workstation map${seatCameras.length ? ` (${seatCameras.map(esc).join(", ")})` : ""}. If there is no matching map, departure events cannot be attributed.</p>
    <div class="panel processing-live"><h3>Sampling coverage and CCTV clock</h3>
      <p class="muted small"><span class="badge blue">2 FPS conversation sampling</span> Higher-frequency sampling improves temporal coverage; measured sampled-frame and real-time source rates below show actual throughput. Activity durations use source video timestamps.</p>
      <div id="active-processing"><p class="muted">Loading job status…</p></div></div>
    <h2 style="margin-top:20px">Jobs</h2><div class="panel tablewrap"><table><thead><tr><th>Job</th><th>Status</th><th style="width:30%">Progress</th><th>Videos</th><th>Measured speed / mode</th><th></th></tr></thead><tbody id="jobs"></tbody></table></div><div id="jobdetail"></div>`;
  $("#upload").onclick = async e => {
    const files = [...$("#upload-files").files];
    if (!files.length) return toast("Choose at least one source video to upload");
    let meta;
    try { meta = readJobMeta("upload"); }
    catch (err) { return toastError(err.message); }
    const button = e.currentTarget;
    const status = $("#upload-status");
    const buttonLabel = button.textContent;
    button.disabled = true;
    button.textContent = "Uploading and chunking…";
    status.textContent = "Creating a resumable upload session…";
    try {
      const sessionKey = "cctv.active-upload-session";
      const requestFiles = files.map(file => ({
        name: file.name, size: file.size, last_modified: file.lastModified,
      }));
      let session = null;
      try {
        const previousId = localStorage.getItem(sessionKey);
        if (previousId) {
          const previous = await api(`/videos/upload-sessions/${encodeURIComponent(previousId)}`);
          const sameFiles = previous.files.length === requestFiles.length
            && previous.files.every((item, index) =>
              item.name === requestFiles[index].name && Number(item.size_bytes) === requestFiles[index].size
              && Number(item.last_modified) === requestFiles[index].last_modified);
          if (sameFiles && ["uploading", "chunking", "failed", "completed", "completed_with_errors"].includes(previous.phase)) {
            session = previous;
          }
        }
      } catch { }
      if (!session) {
        session = await api("/videos/upload-sessions", { method: "POST", body: {
          files: requestFiles, camera_id: null,
        } });
        try { localStorage.setItem(sessionKey, session.session_id); } catch { }
      }

      const refreshSession = () => api(`/videos/upload-sessions/${encodeURIComponent(session.session_id)}`);
      if (session.phase === "uploading") {
        for (let index = 0; index < files.length; index++) {
          let remoteFile = session.files[index];
          let attempts = 0;
          while (Number(remoteFile.uploaded_bytes) < files[index].size) {
            const offset = Number(remoteFile.uploaded_bytes);
            const end = Math.min(files[index].size, offset + Number(session.part_size_bytes));
            const part = files[index].slice(offset, end);
            const form = new FormData();
            form.append("offset", String(offset));
            form.append("chunk_bytes", String(part.size));
            form.append("chunk", part, "upload.part");
            try {
              session = await uploadPart(
                `/videos/upload-sessions/${session.session_id}/files/${remoteFile.id}/chunk`,
                form,
                loaded => {
                  const totalPercent = Math.min(100, Math.round(
                    (Number(session.uploaded_bytes) + loaded) / Math.max(Number(session.total_bytes), 1) * 100
                  ));
                  status.textContent = `Uploading video ${index + 1}/${files.length} · ${files[index].name} · ${totalPercent}%`;
                },
              );
              remoteFile = session.files[index];
              attempts = 0;
            } catch (error) {
              if (error.status && error.status !== 409 && (error.status < 500 || error.status === 507)) throw error;
              if (++attempts > 5) {
                throw new Error(`${error.message} Check the network, keep the source drive connected, and free server storage if needed. Reselect the same files to resume.`);
              }
              status.textContent = `${error.message} Retrying part ${index + 1}/${files.length}…`;
              await delay(Math.min(8000, 500 * (2 ** (attempts - 1))));
              session = await refreshSession();
              remoteFile = session.files[index];
            }
          }
        }
      }

      if (session.phase !== "completed") {
        status.textContent = "All source bytes are saved. Reading the CCTV date/time from the footage, then preparing it for processing…";
        const finishRequest = api(`/videos/upload-sessions/${session.session_id}/complete`, { method: "POST" })
          .then(value => ({ value }), error => ({ error }));
        let outcome = null;
        while (!outcome) {
          try {
            session = await refreshSession();
            const p = session.chunk_progress;
            if (p) {
              const percent = Math.round(Number(p.overall_progress || 0) * 100);
              if (p.phase === "verifying_timestamp" || Number(p.chunk_index) === 0) {
                status.textContent = `Verifying CCTV timestamps for video ${p.file_index}/${p.file_count}: ${p.file_name} · ${percent}%`;
              } else {
                status.textContent = `Preparing video ${p.file_index}/${p.file_count}: ${p.file_name} · ${percent}%`;
              }
            } else if (session.phase === "chunking") {
              status.textContent = "Verifying CCTV timestamps (this can take several minutes on long videos)…";
            } else if (session.phase === "failed") {
              status.textContent = session.error || "Video validation failed.";
            }
          } catch { }
          outcome = await Promise.race([finishRequest, delay(700).then(() => null)]);
        }
        if (outcome.error) {
          session = await refreshSession();
          if (!["completed", "completed_with_errors"].includes(session.phase)) throw outcome.error;
        } else {
          session = outcome.value;
        }
      }
      if (!session.chunks.length) throw new Error(session.error || "No readable video could be prepared.");
      const failedFiles = session.files.filter(file => file.status === "failed");
      status.textContent = `${session.files.length} recording(s) ready. Queueing…`;
      const queued = await api("/jobs", { method: "POST", body: {
        paths: session.chunks, recursive: false, camera_id: null,
        render_annotated_video: true,
        preparation_id: session.session_id, ...meta,
      } });
      $("#upload-files").value = "";
      session.chunks.forEach(path => {
        uploadedChunks.add(path);
      });
      openJob = queued.id;
      const failures = failedFiles.slice(0, 5).map(file => `${file.name}: ${file.error}`).join("; ");
      status.textContent = `Job #${queued.id} queued (${meta.floor}${meta.video_date ? " · " + meta.video_date : ""}); each recording is processed as one continuous timeline.${failures ? ` Skipped: ${failures}` : ""}`;
      try { localStorage.removeItem(sessionKey); } catch { }
      toast(failedFiles.length
        ? `Job ${queued.id} queued; ${failedFiles.length} source file(s) could not be prepared. See details below.`
        : `Job ${queued.id} queued.`);
      refreshJobs();
    } catch (err) {
      toast(err.message);
      status.textContent = `Upload or preparation failed: ${err.message}. Re-select the same files to resume when possible.`;
    } finally {
      button.disabled = false;
      button.textContent = buttonLabel;
    }
  };
  const refreshJobs = async () => {
    const js = await api("/jobs");
    $("#jobs").innerHTML = js.map(j => { const cls = j.status.startsWith("completed") ? "done" : (j.status === "failed" ? "bad" : ""); const b = { running: "blue", queued: "", completed: "green", completed_with_errors: "amber", failed: "red", cancelled: "" }[j.status];
      return `<tr class="click" data-j="${j.id}"><td class="mono">#${j.id}</td><td><span class="badge ${b}">${j.status.replace(/_/g, " ")}</span></td><td><div class="bar ${cls}"><i style="width:${(j.progress * 100).toFixed(1)}%"></i></div><div class="muted small">${(j.progress * 100).toFixed(1)}%${j.current_video ? " · " + esc(j.current_video.split(/[\\/]/).pop()) : ""}</div></td><td>${j.done_videos}/${j.total_videos}${j.failed_videos ? ` <span class="badge red">${j.failed_videos} failed</span>` : ""}</td><td class="small">${speedDetails(j)}</td>
      <td><div class="job-actions">${["queued", "running"].includes(j.status) ? `<button class="btn small danger" data-c="${j.id}">Cancel</button>` : (["failed", "cancelled", "completed_with_errors"].includes(j.status) ? `<button class="btn small" data-r="${j.id}">Retry / resume</button>` : "")}<button class="btn small danger" data-d="${j.id}">Delete</button></div></td></tr>`; }).join("") || '<tr><td colspan="6" class="muted">No jobs yet.</td></tr>';
    $("#jobs").querySelectorAll("tr.click").forEach(tr => tr.onclick = e => { if (e.target.tagName !== "BUTTON") { openJob = +tr.dataset.j; showJob(); } });
    $("#jobs").querySelectorAll("[data-c]").forEach(b => b.onclick = async () => { await api(`/jobs/${b.dataset.c}/cancel`, { method: "POST" }); refreshJobs(); });
    $("#jobs").querySelectorAll("[data-r]").forEach(b => b.onclick = async () => { try { await api(`/jobs/${b.dataset.r}/retry`, { method: "POST" }); } catch (e) { toast(e.message); } refreshJobs(); });
    $("#jobs").querySelectorAll("[data-d]").forEach(b => b.onclick = async () => {
      const id = Number(b.dataset.d);
      if (!window.confirm(`Delete Job #${id}? Its job and activity records will be removed. Source video and saved evidence files will not be deleted.`)) return;
      try {
        await api(`/jobs/${id}`, { method: "DELETE" });
        if (openJob === id) { openJob = null; $("#jobdetail").innerHTML = ""; }
        toast(`Job #${id} deleted`);
        await refreshJobs();
      } catch (e) { toast(e.message); }
    });
    if (openJob) showJob();
    const active = js.filter(j => ["running", "queued"].includes(j.status));
    $("#active-processing").innerHTML = active.map(processingCard).join("") || '<p class="muted">No active jobs.</p>';
  };
  const showJob = async () => {
    const j = await api("/jobs/" + openJob), lg = await api(`/jobs/${openJob}/log?lines=40`);
    const recognitions = (j.employee_recognitions || []).map(r => `<article class="recognition-result">
      <div class="recognition-details"><h3>EMPLOYEE ${esc(r.employee_id)} · ${esc(r.employee_name)}</h3>
        <p>${esc(r.designation)} · ${esc(r.department)}</p>
        <dl><dt>First visible</dt><dd class="mono">${r.timestamp_mode === "video_relative" ? esc(r.first_seen_video_time || "-") : fdt(r.first_seen)}</dd>
          <dt>First recognized</dt><dd class="mono">${r.timestamp_mode === "video_relative" ? esc(r.recognized_video_time || "-") : fdt(r.recognized_at)}</dd>
          <dt>2-minute target</dt><dd><span class="badge ${r.within_two_minutes ? "green" : "amber"}">${r.within_two_minutes ? "Achieved" : "Not achieved"}</span></dd>
          <dt>Tracking ID</dt><dd>${esc(r.tracking_id)}</dd>
          <dt>Recognition confidence</dt><dd>${(Number(r.recognition_confidence) * 100).toFixed(1)}%</dd>
          <dt>Activity</dt><dd>${esc(r.activity)}</dd>
          <dt>Visible / moving</dt><dd>${dur(r.visible_duration_s)} / ${dur(r.movement_duration_s)}</dd>
          <dt>Last visible</dt><dd class="mono">${r.timestamp_mode === "video_relative" ? esc(r.last_seen_video_time || "-") : fdt(r.last_seen)}</dd></dl>
      </div>
      ${r.evidence_url ? `<a class="recognition-evidence" href="${esc(r.evidence_url)}" target="_blank" rel="noopener"><img src="${esc(r.evidence_url)}" alt="Recognized employee evidence with red bounding box"><span>Open evidence image</span></a>` : '<div class="muted">Evidence image unavailable</div>'}
    </article>`).join("");
    const processedVideos = (j.videos || []).filter(x => x.processed_video_url);
    const processedOutput = processedVideos.length ? `<section class="processed-video-section"><h3>Annotated processed video</h3><p class="muted small">Video is streamed at the analysis sampling rate with camera timestamps; audio is not included.</p>${processedVideos.map(x => `<article class="processed-video"><h4>${esc(x.path.split(/[\\/]/).pop())}</h4><video controls preload="metadata" src="${esc(x.processed_video_url)}"></video></article>`).join("")}</section>` : "";
    const jobMetaLine = [j.video_date && `Video date ${esc(j.video_date)}`, j.floor && `Floor ${esc(j.floor)}`, j.video_remarks && `Remarks: ${esc(j.video_remarks)}`]
      .filter(Boolean).join(" · ");
    $("#jobdetail").innerHTML = `<div class="panel" style="margin-top:12px"><h3>Job #${j.id} · ${j.person_detections} people detected · ${j.events} qualifying conversation records${j.error ? ` · <span style="color:var(--red)">${esc(j.error)}</span>` : ""}</h3>${jobMetaLine ? `<p class="muted small">${jobMetaLine}</p>` : ""}${["running", "queued"].includes(j.status) ? processingCard(j) : ""}${recognitions ? `<section class="recognition-section"><h3>Employee recognition</h3>${recognitions}</section>` : j.status.startsWith("completed") ? '<p class="muted small">No sufficiently confident FI-0901 face recognition was recorded for this job.</p>' : ""}${processedOutput}<div class="tablewrap" style="max-height:260px"><table><thead><tr><th>File</th><th>Camera</th><th>CCTV timestamp / verification</th><th>Recording date / source</th><th>Format</th><th>Status</th></tr></thead><tbody>${j.videos.map(x => `<tr><td class="small mono" title="${esc(x.path)}">${esc(x.path.split(/[\\/]/).pop())}</td><td>${esc(x.camera || "")}</td><td class="small mono">${x.timestamp_mode === "video_relative" ? esc(x.start_video_time || "Video Time 00:00:00") : x.start_time ? fdt(x.start_time) : "Camera time unavailable"}<div class="muted small">${esc(timestampVerificationLabel(x.timestamp_verification, x.time_source, x.timestamp_verified))}</div>${x.timestamp_warning ? `<div class="timestamp-warning">${esc(x.timestamp_warning)}</div>` : ""}</td><td><input type="date" id="recording-date-${x.id}" value="${esc(x.recording_date || "")}" aria-label="Recording date for video ${x.id}"><div class="muted small">${esc(x.recording_date_source || "not assigned")}</div><button class="btn small" data-save-recording-date="${x.id}">Save date</button></td><td class="small">${x.size[0] ? x.size[0] + "×" + x.size[1] + " " + (x.fps ? x.fps.toFixed(0) + "fps " : "") + (x.backend || "") : "-"}</td><td>${x.status}${x.status === "running" ? " " + (x.progress * 100).toFixed(0) + "%" : ""}${x.error ? `<div class="small" style="color:var(--red)">${esc(x.error)}</div>` : ""}</td></tr>`).join("")}</tbody></table></div><pre class="log">${esc(lg.lines.join("\n"))}</pre></div>`;
    $("#jobdetail").querySelectorAll("[data-save-recording-date]").forEach(button => {
      button.onclick = async () => {
        const videoId = Number(button.dataset.saveRecordingDate);
        const recordingDate = $(`#recording-date-${videoId}`).value || null;
        try {
          const result = await api(`/jobs/${j.id}/videos/${videoId}/recording-date`, {
            method: "PATCH", body: { recording_date: recordingDate },
          });
          toast(result.recording_date
            ? `Recording date set to ${result.recording_date} (${result.recording_date_source})`
            : "Recording date cleared");
          await showJob();
        } catch (e) { toast(e.message); }
      };
    });
  };
  refreshJobs(); poll = setInterval(refreshJobs, 2500);
}

// ------------------------------------------------------------------ large CCTV upload (manual upload + manual Start Analysis)
function formatBytes(n) {
  const bytes = Number(n) || 0;
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${bytes} B`;
}
function largeUploadStatusLabel(phase, analysisState) {
  if (analysisState === "processing") return "Processing";
  if (analysisState === "completed") return "Processing completed";
  if (analysisState === "failed") return "Processing failed";
  return ({
    idle: "Waiting for upload",
    uploading: "Uploading",
    interrupted: "Upload paused or interrupted",
    chunking: "Preparing video",
    verifying_timestamp: "Verifying CCTV timestamps",
    completed: "Ready for analysis",
    completed_with_errors: "Ready for analysis",
    failed: "Upload failed",
  })[phase] || phase || "Waiting for upload";
}
async function pageLargeUpload(v) {
  const sessionKey = "cctv.large-upload-session";
  await loadJobFloors();
  v.innerHTML = `<div class="head"><div><h1>Large CCTV video upload</h1>
    <div class="muted">Upload → verify CCTV date/time from footage → chunk → Start Analysis. Behaviour times come only from the camera clock on the video.</div></div></div>
    <div class="panel" style="margin-bottom:14px">
      <h3>1. Select and upload</h3>
      <div class="row">
        <label>CCTV video file<input id="lu-files" type="file" accept="video/*,.dav,.mp4,.avi,.mkv,.mov,.mpg,.mpeg"></label>
      </div>
      ${jobMetaFieldsHtml("lu")}
      <div class="row" style="margin-top:10px">
        <button class="btn primary" id="lu-upload">Upload</button>
        <button class="btn" id="lu-resume" disabled>Resume upload</button>
        <button class="btn danger" id="lu-cancel">Cancel</button>
      </div>
      <p class="muted small" style="margin-top:8px">Uses streamed resumable parts (default 64 MB). After upload, prep reads the on-screen CCTV date/time (or embedded metadata) then builds chunks. Manual Recording date / Floor / Remarks are job labels for reports — not the analysis clock. Footage without a readable CCTV clock cannot be analysed.</p>
      <div id="lu-file-meta" class="muted small" style="margin-top:8px">No file selected.</div>
      <div id="lu-upload-status" class="muted small" style="margin-top:6px">Status: Waiting for upload</div>
      <div class="bar" style="margin-top:8px"><i id="lu-upload-bar" style="width:0%"></i></div>
      <div id="lu-upload-pct" class="muted small">Upload progress: 0%</div>
    </div>
    <div class="panel" style="margin-bottom:14px">
      <h3>2. Start analysis</h3>
      <div id="lu-ready" class="muted small">Upload a complete video before analysis can start.</div>
      <div class="row" style="margin-top:10px">
        <button class="btn primary" id="lu-analyse" disabled>Start Analysis</button>
      </div>
      <div id="lu-process-status" class="muted small" style="margin-top:8px">Processing status: idle</div>
      <div class="bar" style="margin-top:8px"><i id="lu-process-bar" style="width:0%"></i></div>
      <div id="lu-process-pct" class="muted small">Processing progress: 0%</div>
    </div>
    <div class="panel"><h3>Job</h3><div id="lu-job">No analysis job yet. Results appear in Detections after processing completes.</div></div>`;

  let selectedFiles = [];
  let session = null;
  let analysisJobId = null;
  let analysisState = null;
  let uploadCancelled = false;
  let uploadRunId = 0;
  const uploadHandle = { xhr: null };

  const sessionReady = () =>
    !!(session && ["completed", "completed_with_errors"].includes(session.phase) && (session.chunks || []).length);

  const syncAnalyseButton = () => {
    $("#lu-analyse").disabled = !sessionReady() || analysisState === "processing";
    if (sessionReady()) {
      const names = (session.files || []).map(f => `${f.name} (${formatBytes(f.size_bytes)})`).join(", ");
      $("#lu-ready").innerHTML = `<strong>Ready for analysis</strong><div class="muted small">${esc(names)}</div>
        <div class="muted small">${(session.chunks || []).length} chunk(s) prepared with verified CCTV time from footage</div>
        <div class="muted small">Start Analysis tracks employee behaviour using only that CCTV clock.</div>`;
    }
  };

  const setUploadUi = (phase, percent, detail) => {
    $("#lu-upload-status").textContent = `Status: ${largeUploadStatusLabel(phase, null)}${detail ? ` · ${detail}` : ""}`;
    const pct = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
    $("#lu-upload-bar").style.width = `${pct}%`;
    const progressLabel = ["chunking", "verifying_timestamp"].includes(phase)
      ? "Preparation progress"
      : "Upload progress";
    $("#lu-upload-pct").textContent = `${progressLabel}: ${pct}%`;
    $("#lu-resume").disabled = !(session && ["uploading", "failed", "interrupted"].includes(session.phase || phase));
    syncAnalyseButton();
  };

  const setProcessUi = (state, percent, detail) => {
    analysisState = state;
    if (state == null) {
      $("#lu-process-status").textContent = "Processing status: Idle";
    } else {
      $("#lu-process-status").textContent = `Processing status: ${largeUploadStatusLabel(session?.phase || "idle", state)}${detail ? ` · ${detail}` : ""}`;
    }
    const pct = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
    $("#lu-process-bar").style.width = `${pct}%`;
    $("#lu-process-pct").textContent = `Processing progress: ${pct}%`;
    syncAnalyseButton();
  };

  $("#lu-files").onchange = () => {
    selectedFiles = [...$("#lu-files").files];
    if (!selectedFiles.length) {
      $("#lu-file-meta").textContent = "No file selected.";
      return;
    }
    const f = selectedFiles[0];
    $("#lu-file-meta").textContent = `Selected: ${f.name} · ${formatBytes(f.size)} · last modified ${new Date(f.lastModified).toLocaleString()}`;
    if (!sessionReady()) {
      setUploadUi("idle", 0, "Click Upload to begin. Analysis will not start until you click Start Analysis.");
    }
  };

  const refreshSession = () => api(`/videos/upload-sessions/${encodeURIComponent(session.session_id)}`);

  const requireLuDateAndFloor = () => {
    const videoDate = ($("#lu-video-date")?.value || "").trim();
    const floor = ($("#lu-floor")?.value || "").trim();
    if (!videoDate || !floor) throw new Error("Recording date and Floor are required");
  };

  const markReady = () => {
    setUploadUi(session.phase, 100, "Upload verified. Click Start Analysis when ready.");
    syncAnalyseButton();
    toast("Upload completed. Start Analysis is now available.");
  };

  const abandonSession = async (sessionId) => {
    if (!sessionId) return;
    try {
      await api(`/videos/upload-sessions/${encodeURIComponent(sessionId)}/cancel`, { method: "POST" });
    } catch (err) {
      if (!String(err.message || "").toLowerCase().includes("not found")) {
        try {
          await api(`/videos/upload-sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
        } catch { }
      }
    }
  };

  const finishPreparation = async (runId) => {
    if (["completed", "completed_with_errors"].includes(session.phase)) return session;
    if (uploadCancelled || runId !== uploadRunId) throw Object.assign(new Error("Upload cancelled"), { aborted: true });
    setUploadUi("chunking", Math.max(1, Math.round((Number(session.uploaded_bytes) / Math.max(Number(session.total_bytes), 1)) * 100) || 100),
      "Upload 100%. Splitting video into chunks…");
    const finishRequest = api(`/videos/upload-sessions/${session.session_id}/complete`, { method: "POST" })
      .then(value => ({ value }), error => ({ error }));
    let outcome = null;
    while (!outcome) {
      if (uploadCancelled || runId !== uploadRunId) throw Object.assign(new Error("Upload cancelled"), { aborted: true });
      try {
        session = await refreshSession();
        const p = session.chunk_progress;
        if (p) {
          const prepPct = Math.max(1, Math.round(Number(p.overall_progress || 0) * 100));
          const phase = p.phase === "verifying_timestamp" ? "verifying_timestamp" : "chunking";
          setUploadUi(phase, prepPct,
            p.file_name ? `${p.file_name} · ${p.phase || "preparing"}` : "Preparing…");
        }
      } catch { }
      outcome = await Promise.race([finishRequest, delay(700).then(() => null)]);
    }
    if (outcome.error) {
      try { session = await refreshSession(); } catch { }
      if (!["completed", "completed_with_errors"].includes(session?.phase)) throw outcome.error;
    } else {
      session = outcome.value;
    }
    return session;
  };

  const runUpload = async ({ resumeOnly = false } = {}) => {
    if (!selectedFiles.length) return toastError("Choose a CCTV video file first");
    try { requireLuDateAndFloor(); }
    catch (err) { return toastError(err.message); }
    const runId = ++uploadRunId;
    uploadCancelled = false;
    const uploadBtn = $("#lu-upload");
    const resumeBtn = $("#lu-resume");
    uploadBtn.disabled = true;
    resumeBtn.disabled = true;
    try {
      const requestFiles = selectedFiles.map(file => ({
        name: file.name, size: file.size, last_modified: file.lastModified,
      }));
      let previousId = null;
      try { previousId = localStorage.getItem(sessionKey); } catch { }
      if (!resumeOnly || !session) {
        try {
          if (previousId) {
            const previous = await api(`/videos/upload-sessions/${encodeURIComponent(previousId)}`);
            const sameFiles = previous.files.length === requestFiles.length
              && previous.files.every((item, index) =>
                item.name === requestFiles[index].name
                && Number(item.size_bytes) === requestFiles[index].size
                && Number(item.last_modified) === requestFiles[index].last_modified);
            // Reuse same-file sessions including in-progress chunking so Upload can finish prep.
            if (sameFiles && ["uploading", "chunking", "failed", "completed", "completed_with_errors"].includes(previous.phase)) {
              session = previous;
            } else {
              if (previousId) await abandonSession(previousId);
              session = null;
              try { localStorage.removeItem(sessionKey); } catch { }
            }
          }
        } catch {
          if (previousId) await abandonSession(previousId);
          session = null;
          try { localStorage.removeItem(sessionKey); } catch { }
        }
      }
      if (uploadCancelled || runId !== uploadRunId) throw Object.assign(new Error("Upload cancelled"), { aborted: true });
      if (!session) {
        if (resumeOnly) throw new Error("No interrupted upload session found for this file.");
        session = await api("/videos/upload-sessions", {
          method: "POST",
          body: { files: requestFiles, camera_id: null },
        });
        try { localStorage.setItem(sessionKey, session.session_id); } catch { }
      } else {
        try { localStorage.setItem(sessionKey, session.session_id); } catch { }
      }

      if (sessionReady()) {
        markReady();
        return;
      }

      setUploadUi("uploading", (Number(session.uploaded_bytes) / Math.max(Number(session.total_bytes), 1)) * 100,
        session.files?.[0]?.name || selectedFiles[0].name);

      if (["uploading", "failed", "interrupted"].includes(session.phase)) {
        if (session.phase === "failed") {
          session = await refreshSession();
        }
        for (let index = 0; index < selectedFiles.length; index++) {
          if (uploadCancelled || runId !== uploadRunId) throw Object.assign(new Error("Upload cancelled"), { aborted: true });
          let remoteFile = session.files[index];
          if (!remoteFile) throw new Error("Upload session file list is incomplete; cancel and try again.");
          let attempts = 0;
          while (Number(remoteFile.uploaded_bytes) < selectedFiles[index].size) {
            if (uploadCancelled || runId !== uploadRunId) throw Object.assign(new Error("Upload cancelled"), { aborted: true });
            if (session.phase !== "uploading") session = await refreshSession();
            const offset = Number(remoteFile.uploaded_bytes);
            const end = Math.min(selectedFiles[index].size, offset + Number(session.part_size_bytes));
            const part = selectedFiles[index].slice(offset, end);
            const form = new FormData();
            form.append("offset", String(offset));
            form.append("chunk_bytes", String(part.size));
            form.append("chunk", part, "upload.part");
            try {
              const baseUploaded = Number(session.uploaded_bytes);
              const totalBytes = Math.max(Number(session.total_bytes), 1);
              session = await uploadPart(
                `/videos/upload-sessions/${session.session_id}/files/${remoteFile.id}/chunk`,
                form,
                loaded => {
                  const totalPercent = Math.min(100, ((baseUploaded + loaded) / totalBytes) * 100);
                  setUploadUi("uploading", totalPercent, selectedFiles[index].name);
                },
                uploadHandle,
              );
              remoteFile = session.files[index];
              setUploadUi("uploading",
                Math.min(100, (Number(session.uploaded_bytes) / Math.max(Number(session.total_bytes), 1)) * 100),
                selectedFiles[index].name);
              attempts = 0;
            } catch (error) {
              if (error.aborted || uploadCancelled || runId !== uploadRunId) throw error;
              setUploadUi("interrupted", (Number(remoteFile.uploaded_bytes) / Math.max(selectedFiles[index].size, 1)) * 100, error.message);
              if (error.status && error.status !== 409 && (error.status < 500 || error.status === 507)) throw error;
              if (++attempts > 5) {
                throw new Error(`${error.message} Use Resume upload after fixing the network or storage issue.`);
              }
              await delay(Math.min(8000, 500 * (2 ** (attempts - 1))));
              if (uploadCancelled || runId !== uploadRunId) throw Object.assign(new Error("Upload cancelled"), { aborted: true });
              session = await refreshSession();
              remoteFile = session.files[index];
            }
          }
        }
        setUploadUi("uploading", 100, session.files?.[0]?.name || selectedFiles[0].name);
      }

      if (!["completed", "completed_with_errors"].includes(session.phase)) {
        setUploadUi("chunking", 100, "Upload 100%. Splitting video into chunks…");
      }
      await finishPreparation(runId);
      if (uploadCancelled || runId !== uploadRunId) throw Object.assign(new Error("Upload cancelled"), { aborted: true });
      session = await refreshSession();
      if (!(session.chunks || []).length) {
        throw new Error(session.error || "Upload incomplete or unreadable; analysis is blocked.");
      }
      markReady();
    } catch (err) {
      if (err.aborted || uploadCancelled || runId !== uploadRunId) return;
      setUploadUi(session?.phase === "uploading" ? "interrupted" : "failed",
        session ? (Number(session.uploaded_bytes) / Math.max(Number(session.total_bytes), 1)) * 100 : 0,
        err.message);
      toastError(err.message);
    } finally {
      uploadHandle.xhr = null;
      if (runId === uploadRunId && !uploadCancelled) {
        uploadBtn.disabled = false;
        $("#lu-resume").disabled = !(session && ["uploading", "failed", "interrupted"].includes(session.phase));
        syncAnalyseButton();
      }
    }
  };

  $("#lu-upload").onclick = () => runUpload({ resumeOnly: false });
  $("#lu-resume").onclick = () => runUpload({ resumeOnly: true });

  $("#lu-cancel").onclick = async () => {
    const cancelBtn = $("#lu-cancel");
    const sessionId = session?.session_id || (() => {
      try { return localStorage.getItem(sessionKey); } catch { return null; }
    })();
    uploadCancelled = true;
    uploadRunId += 1;
    if (uploadHandle.xhr) {
      try { uploadHandle.xhr.abort(); } catch { }
      uploadHandle.xhr = null;
    }
    cancelBtn.disabled = true;
    $("#lu-upload").disabled = true;
    $("#lu-resume").disabled = true;
    // Always clear UI first so Cancel feels immediate.
    selectedFiles = [];
    session = null;
    $("#lu-files").value = "";
    $("#lu-file-meta").textContent = "No file selected.";
    $("#lu-ready").textContent = "Upload a complete video before analysis can start.";
    try { localStorage.removeItem(sessionKey); } catch { }
    setUploadUi("idle", 0, "Waiting for upload");
    $("#lu-analyse").disabled = true;
    try {
      await abandonSession(sessionId);
      toast("Upload cancelled; staged video files were deleted.");
    } catch (err) {
      toastError(err.message || "Cancel requested; clear the page and try Upload again if needed.");
    } finally {
      cancelBtn.disabled = false;
      $("#lu-upload").disabled = false;
      $("#lu-resume").disabled = true;
    }
  };

  // Restore an in-progress / completed upload session after refresh.
  (async () => {
    try {
      const previousId = localStorage.getItem(sessionKey);
      if (!previousId) return;
      session = await api(`/videos/upload-sessions/${encodeURIComponent(previousId)}`);
      const uploadedPct = Math.round((Number(session.uploaded_bytes) / Math.max(Number(session.total_bytes), 1)) * 100);
      if (sessionReady()) {
        setUploadUi(session.phase, 100, "Upload verified. Click Start Analysis when ready.");
        syncAnalyseButton();
      } else if (session.phase === "chunking") {
        setUploadUi("chunking", Math.max(uploadedPct, 1), "Preparation in progress… click Upload to finish chunking.");
        $("#lu-upload").disabled = false;
      } else if (["uploading", "failed", "interrupted"].includes(session.phase)) {
        setUploadUi(session.phase === "uploading" ? "interrupted" : session.phase, uploadedPct,
          "Click Resume upload to continue.");
        $("#lu-resume").disabled = false;
      }
    } catch {
      try { localStorage.removeItem(sessionKey); } catch { }
      session = null;
    }
  })();

  $("#lu-analyse").onclick = async () => {
    let meta;
    try {
      requireLuDateAndFloor();
      meta = readJobMeta("lu");
    } catch (err) { return toastError(err.message); }
    try {
      if (session?.session_id) session = await refreshSession();
    } catch (err) {
      return toastError(err.message || "Could not refresh the upload session before analysis.");
    }
    if (!sessionReady()) {
      return toastError("Finish a complete upload before starting analysis");
    }
    $("#lu-analyse").disabled = true;
    setProcessUi("processing", 0, "Queueing job…");
    try {
      // Use a fresh preparation id so Start Analysis does not contend with the upload-session lock.
      const preparationId = preparationHexId();
      const queued = await api("/jobs", {
        method: "POST",
        body: {
          paths: session.chunks,
          recursive: false,
          camera_id: null,
          render_annotated_video: true,
          preparation_id: preparationId,
          ...meta,
        },
      });
      analysisJobId = queued.id;
      try { localStorage.removeItem(sessionKey); } catch { }
      toast(`Job ${queued.id} queued. Processing starts now.`);
      setProcessUi("processing", 0, `Job #${queued.id} · ${meta.floor}`);
      $("#lu-job").innerHTML = `<div class="muted small">Job <a href="#/process">#${queued.id}</a> · ${esc(meta.floor)} · ${esc(meta.video_date)}${meta.video_remarks ? ` · ${esc(meta.video_remarks)}` : ""} · open Process videos for live details. Detections appear when the job completes.</div>`;
    } catch (err) {
      setProcessUi("failed", 0, err.message);
      toastError(err.message);
      $("#lu-analyse").disabled = false;
    }
  };

  const refreshJob = async () => {
    if (!analysisJobId) return;
    try {
      const j = await api(`/jobs/${analysisJobId}`);
      const pct = Math.round(Number(j.progress || 0) * 100);
      if (["queued", "running"].includes(j.status)) {
        setProcessUi("processing", pct, `Job #${j.id} · ${j.status} · ${j.done_videos}/${j.total_videos} chunk(s)`);
        $("#lu-job").innerHTML = processingCard(j);
      } else if (j.status.startsWith("completed")) {
        setProcessUi("completed", 100, `Job #${j.id} · ${j.status}`);
        $("#lu-job").innerHTML = `<p><strong>Processing completed</strong> for job #${j.id}. Review results in <a href="#/detections">Detections</a>.</p>${processingCard(j)}`;
      } else {
        setProcessUi("failed", pct, `Job #${j.id} · ${j.status}${j.error ? ` · ${j.error}` : ""}`);
        $("#lu-job").innerHTML = `<p class="note">Processing failed for job #${j.id}. ${esc(j.error || "")}</p>`;
      }
    } catch (e) {
      setProcessUi("failed", 0, e.message);
    }
  };

  setUploadUi("idle", 0);
  setProcessUi(null, 0);
  $("#lu-ready").textContent = "Upload a complete video before analysis can start.";
  poll = setInterval(refreshJob, 2500);
}

// ------------------------------------------------------------------ router
const pages = { process: pageProcess, "large-upload": pageLargeUpload, "live-report": pageLiveReport, detections: pageDetections, log: pageLog };
async function route() {
  clearInterval(poll); poll = null; closeModal();
  const r = (location.hash.replace("#/", "") || "process"); const page = pages[r] || pageProcess;
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("on", a.dataset.r === r));
  try { await page($("#view")); } catch (e) { if (e.message !== "signed out") $("#view").innerHTML = `<p class="note">${esc(e.message)}</p>`; }
}
window.addEventListener("hashchange", route);
async function boot() {
  try { await api("/auth/me"); } catch { return; }
  $("#login").classList.add("hidden"); $("#app").classList.remove("hidden");
  api("/system/status").then(s => { $("#sys").textContent = `${s.disk_free_gb} GB free · ${s.workers?.active_workers ?? 0} worker(s) · ${s.ffmpeg ? "ffmpeg ok" : "no ffmpeg"}`; }).catch(() => { });
  route();
}
boot();

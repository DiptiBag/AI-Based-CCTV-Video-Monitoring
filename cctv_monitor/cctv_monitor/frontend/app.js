"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const TYPE = {
  STANDING_LONG: "Continuous standing > 2 min",
  MOVEMENT: "Walking / repeated movement > 2 min",
  WORKSTATION_DEPARTURE: "Workstation departure > 2 min",
  INTERACTION: "Conversation (2 people)",
  GROUP_DISCUSSION: "Group conversation",
  STANDING_PHONE_USAGE: "Standing phone usage > 2 min",
  PERSON_DETECTED: "Person detected",
  STANDING_LONG: "Standing / wandering (historical)",
  LEFT_SEAT: "Workstation departure (historical)",
  PHONE_USAGE: "Phone usage (historical)",
  PHONE_WHILE_STANDING: "Phone activity (historical; informational)",
  EXCESS_BREAK: "Excess break (historical)",
};
const QUALIFYING_TYPES = ["INTERACTION", "GROUP_DISCUSSION"];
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
let poll = null, state = { day: readSelectedDay(), jobId: readSelectedJob(), logTimeMode: "all" };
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
  const timestampLabel = j.timestamp_mode === "video_relative"
    ? (j.current_video_time || "Video-relative time pending")
    : (j.current_camera_time ? fdt(j.current_camera_time) : "Camera timestamp unavailable");
  const timestampTitle = j.timestamp_mode === "video_relative"
    ? "Video-relative fallback"
    : j.timestamp_verified ? "Verified CCTV time" : "CCTV timestamp verification";
  const processedDuration = Number.isFinite(j.current_position_s)
    ? `${dur(j.current_position_s)} / ${dur(j.current_duration_s)}`
    : "Pending";
  const verification = timestampVerificationLabel(j.timestamp_verification, j.timestamp_source, j.timestamp_verified);
  const warning = `<div class="muted small">${esc(verification)}</div>${j.timestamp_warning ? `<div class="timestamp-warning">${esc(j.timestamp_warning)}</div>` : ""}`;
  return `<div class="processing-card">
    <div class="processing-card-head"><strong>Job #${j.id} · ${esc(j.status.replace(/_/g, " "))}</strong><span>${percent}%</span></div>
    <div class="bar" role="progressbar" aria-valuenow="${percent}" aria-valuemin="0" aria-valuemax="100"><i style="width:${percent}%"></i></div>
    <div class="processing-metrics"><div><b>Processing mode</b>${speedDetails(j)}</div>
      <div><b>${timestampTitle}</b><span class="mono">${esc(timestampLabel)}</span>${warning}</div>
      <div><b>Processed duration / ETA</b><span>${processedDuration} · ${j.done_videos}/${j.total_videos} chunk(s) · ${etaText(j.estimated_remaining_s)}</span></div></div>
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
function uploadPart(path, form, onProgress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("PUT", "/api" + path);
    request.withCredentials = true;
    request.upload.onprogress = event => {
      if (event.lengthComputable) onProgress(event.loaded);
    };
    request.onload = () => {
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
    request.onerror = () => reject(new Error("Upload connection interrupted; checking saved progress before retrying."));
    request.send(form);
  });
}
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.add("hidden"), 3500); }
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
  return '<span class="badge">Face unavailable</span>';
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
    <div class="evidence-pane face-pane">
      <div class="evidence-label"><span>Clear face image</span>${faceStatusLabel(a)}</div>
      ${faceUrl
        ? `<img loading="lazy" src="${esc(faceUrl)}" alt="Face crop matched to tracking ID ${esc(String(a.track_id ?? ""))}">`
        : `<div class="face-missing">No clear face available for this tracking ID</div>`}
    </div>
  </div>`;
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
async function availableDates() {
  const days = await api("/reports/dates");
  if (!isCalendarDate(state.day)) selectDay(days[0] || "");
  return days;
}
async function dateOptions() {
  const days = await availableDates();
  const options = state.day && !days.includes(state.day) ? [state.day, ...days] : days;
  return options.length
    ? options.map(day => `<option value="${esc(day)}" ${day === state.day ? "selected" : ""}>${esc(day)}</option>`).join("")
    : '<option value="">No recording dates available</option>';
}
const datePicker = () => `<label>Day<input id="day" type="date" value="${esc(state.day || "")}" aria-label="Select date"></label>`;

async function initializeCalendarPage() {
  await availableDates();
}

async function recordingOptions(day) {
  const sources = day ? await api(`/reports/${encodeURIComponent(day)}/sources`) : [];
  const usable = sources.filter(source =>
    ["completed", "completed_with_errors", "running", "queued"].includes(source.job_status));
  const preferred = usable.find(source => String(source.job_id) === state.jobId);
  const selected = preferred ? String(preferred.job_id) : null;
  selectJob(selected);
  return sources.length ? `<option value="" ${selected ? "" : "selected"}>All videos / jobs for this date</option>${sources.map(source =>
    `<option value="${source.job_id}" ${String(source.job_id) === selected ? "selected" : ""}>Job #${source.job_id} · ${esc(source.label)} · ${source.chunk_count} chunk(s) · ${esc(source.job_status)}</option>`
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

async function pageDashboard(v) {
  const opts = await dateOptions();
  const o = await api(state.day ? "/dashboard/overview?day=" + encodeURIComponent(state.day) : "/dashboard/overview");
  const tot = Math.max(1, Object.values(o.violations_by_type).reduce((a, b) => a + b, 0));
  const peopleDetected = o.persons_detected ?? o.persons_with_activity ?? 0;
  const qualifyingPeople = o.violations ? o.persons_with_activity : 0;
  const qualifyingPersonSummaries = o.violations ? o.person_summaries : [];
  v.innerHTML = `<div class="head"><div><h1>Dashboard</h1><div class="muted">Qualifying activities and actual CCTV evidence for the selected day</div></div>
    <label>Day<select id="day">${opts}</select></label></div>
    <div class="kpis"><div class="kpi"><b>${peopleDetected}</b>People detected</div><div class="kpi"><b>${qualifyingPeople}</b>People with qualifying activity</div><div class="kpi"><b>${o.employees_detected}</b>Employees identified</div><div class="kpi"><b>${o.active_employees}</b>Active employees</div><div class="kpi red"><b>${o.violations}</b>Qualifying activities</div><div class="kpi"><b>${o.detection_records}</b>Person detection records</div>
    <div class="kpi amber"><b>${o.unidentified}</b>Events without tracking ID</div><div class="kpi"><b>${o.active_jobs}</b>Jobs queued / running</div></div>
    <div class="grid g2"><div class="panel"><h3>Flagged activities by type</h3>${Object.entries(o.violations_by_type).map(([k, n]) => `<div class="pbar"><span class="small">${TYPE[k] || k}</span><div class="bar bad"><i style="width:${n / tot * 100}%"></i></div><b>${n}</b></div>`).join("") || '<p class="muted">None for this day.</p>'}</div>
    <div class="panel"><h3>Live processing</h3><div id="processing-status"><p class="muted">Loading processing status…</p></div>
      <p class="muted small">Measured sampled-frame and source-time rates are shown separately; activity durations always use original CCTV time.</p></div></div>
    <div class="panel" style="margin-top:14px"><h3>People in qualifying activities</h3><div class="row">${qualifyingPersonSummaries.map(p => `<span class="badge blue"><span class="mono">${esc(p.person_id)}</span> · ${esc(p.camera || "")} · ${p.records} qualifying event${p.records === 1 ? "" : "s"} · ${fdt(p.first_seen)}–${fdt(p.last_seen)}</span>`).join("") || '<span class="muted">No qualifying person activity recorded for this day.</span>'}</div>
      ${o.employee_summaries.length ? `<h3 style="margin-top:12px">Employees involved</h3><div class="row">${o.employee_summaries.map(e => `<span class="badge"><span class="mono">${esc(e.employee_id)}</span> · ${esc(e.name)} · ${e.activities} event${e.activities === 1 ? "" : "s"}</span>`).join("")}</div>` : ""}
      <p class="muted small">Person IDs are temporary tracking labels, not employee identities. Only the four configured qualifying activity types are shown.</p></div>
    <h2 style="margin-top:18px">Latest qualifying evidence</h2><div class="cards" id="cards">${o.recent.map(card).join("") || '<p class="muted">No qualifying activity evidence for this day.</p>'}</div>`;
  $("#day").onchange = e => { selectDay(e.target.value); route(); };
  bindCards($("#cards"), o.recent);
  const refreshProcessing = async () => {
    const jobs = await api("/jobs?limit=30");
    const active = jobs.filter(j => ["running", "queued"].includes(j.status));
    $("#processing-status").innerHTML = active.map(processingCard).join("") || '<p class="muted">No active processing. Use Process videos to start a job.</p>';
  };
  await refreshProcessing();
  poll = setInterval(() => refreshProcessing().catch(err => toast(err.message)), 3000);
}

async function pageDetections(v) {
  const [, employees] = await Promise.all([initializeCalendarPage(), api("/employees")]);
  const sources = await recordingOptions(state.day);
  let timeMode = "all";
  v.innerHTML = `<div class="head"><div><h1>Detections</h1><div class="muted">Standing one-to-one and group conversations, with saved CCTV evidence</div></div>
    <div class="row"><label>Time mode<select id="time-mode"><option value="all">All records for selected date</option><option value="verified_camera">Verified CCTV time only</option><option value="video_relative">Video-relative only</option></select></label>
      ${datePicker()}
      <label>Video / job<select id="job-id">${sources}</select></label>
      <label>Employee<select id="employee"><option value="">All employees / Unknown</option>${employees.map(e => `<option value="${esc(e.employee_id)}">${esc(e.employee_id)} · ${esc(e.name)}</option>`).join("")}</select></label>
      <label>Camera<select id="camera"><option value="">All cameras</option></select></label>
      <label>Activity type<select id="type">
      <option value="">All conversations</option>
      ${QUALIFYING_TYPES.map(k => `<option value="${k}">${TYPE[k]}</option>`).join("")}</select></label></div></div>
    <div id="detection-summary" class="kpis"></div>
    <p class="note">Only standing, stationary participants in one-to-one or group conversations are shown. A filename/manual recording date groups records only; video-relative event times remain unverified.</p>
    <div class="cards" id="cards"></div>
    <div class="row" style="margin-top:14px"><button class="btn" id="more">Load more</button><span class="muted small" id="count"></span></div>`;
  let offset = 0, total = 0, items = [], summaryDay = "", cameraDay = "";
  const loadCameras = async day => {
    const selected = day === cameraDay ? $("#camera").value : "";
    const params = timestampModeParams(timeMode, new URLSearchParams({ day }));
    if (state.jobId) params.set("job_id", state.jobId);
    const cameras = await api(`/activity-cameras?${params}`);
    $("#camera").innerHTML = `<option value="">All cameras</option>${cameras.map(camera => `<option value="${esc(camera)}">${esc(camera)}</option>`).join("")}`;
    if (cameras.includes(selected)) $("#camera").value = selected;
    cameraDay = day;
  };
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
    if (reset) await loadCameras(day);
    const summaryKey = `${day}:${timeMode}:${state.jobId || ""}`;
    if (summaryDay !== summaryKey) {
      const params = new URLSearchParams({ day });
      if (state.jobId) params.set("job_id", state.jobId);
      const overview = await api("/dashboard/overview?" + params);
      const peopleInConversations = overview.persons_detected ?? overview.persons_with_activity ?? 0;
      $("#detection-summary").innerHTML = `<div class="kpi"><b>${peopleInConversations}</b>People in conversations</div>
        <div class="kpi"><b>${overview.detection_records || 0}</b>Conversation event records</div>
        <div class="kpi red"><b>${overview.violations || 0}</b>Qualifying conversations</div>`;
      summaryDay = summaryKey;
    }
    const selectedType = $("#type").value;
    const p = timestampModeParams(timeMode, new URLSearchParams({
      qualifying_only: "true", limit: 24, offset,
    }));
    p.set("day", day);
    if (state.jobId) p.set("job_id", state.jobId);
    if ($("#employee").value) p.set("employee_id", $("#employee").value);
    if ($("#camera").value) p.set("camera_id", $("#camera").value);
    if (selectedType) p.set("type", selectedType);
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
  $("#time-mode").onchange = e => {
    timeMode = e.target.value;
    summaryDay = "";
    load(true);
  };
  $("#day").onchange = async e => {
    selectDay(e.target.value);
    $("#job-id").innerHTML = await recordingOptions(state.day);
    summaryDay = "";
    load(true);
  };
  $("#job-id").onchange = e => { selectJob(e.target.value); summaryDay = ""; load(true); };
  ["type", "employee", "camera"].forEach(i => $("#" + i).onchange = () => load(true));
  $("#more").onclick = () => load(false); load(true);
}

async function pageLog(v) {
  await initializeCalendarPage();
  const sources = await recordingOptions(state.day);
  let timeMode = state.logTimeMode || "all";
  let { people: persons, types, cameras } = await activityLogOptions(state.day, timeMode, state.jobId);
  const personOptions = selected => `<option value="">All people</option>${persons.map(p => {
    const value = encodeURIComponent(JSON.stringify([p.employee_id, p.camera, p.track_id]));
    return `<option value="${value}" ${value === selected ? "selected" : ""}>${esc(p.person_id)}${p.camera ? ` · ${esc(p.camera)}` : ""}</option>`;
  }).join("")}`;
  v.innerHTML = `<div class="head"><div><h1>Activity log</h1></div><div class="row"><label>Time mode<select id="time-mode"><option value="all" ${timeMode === "all" ? "selected" : ""}>All records for selected date</option><option value="verified_camera" ${timeMode === "verified_camera" ? "selected" : ""}>Verified CCTV time only</option><option value="video_relative" ${timeMode === "video_relative" ? "selected" : ""}>Video-relative only</option></select></label>${datePicker()}
    <label>Video / job<select id="job-id">${sources}</select></label>
    <label>Employee<select id="person">${personOptions("")}</select></label>
    <label>Activity type<select id="type"><option value="">All activity records</option>${types.map(t => `<option value="${esc(t)}">${esc(TYPE[t] || t)}</option>`).join("")}</select></label>
    <label>Camera<select id="camera"><option value="">All cameras</option>${cameras.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("")}</select></label></div></div>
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
    const p = timestampModeParams(timeMode, new URLSearchParams({
      include_detections: "true", limit: 200, offset,
    }));
    p.set("day", $("#day").value);
    if (state.jobId) p.set("job_id", state.jobId);
    if ($("#person").value) {
      const [employeeId, camera, trackId] = JSON.parse(decodeURIComponent($("#person").value));
      if (employeeId) p.set("employee_id", employeeId);
      else if (trackId != null) {
        if (camera) p.set("camera_id", camera);
        p.set("track_id", trackId);
      } else p.set("unidentified", "true");
    }
    if ($("#type").value) p.set("type", $("#type").value);
    if ($("#camera").value) p.set("camera_id", $("#camera").value);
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
  $("#time-mode").onchange = async e => {
    timeMode = state.logTimeMode = e.target.value;
    ({ people: persons, types, cameras } = await activityLogOptions(state.day, timeMode, state.jobId));
    $("#person").innerHTML = personOptions("");
    $("#type").innerHTML = `<option value="">All activity records</option>${types.map(t => `<option value="${esc(t)}">${esc(TYPE[t] || t)}</option>`).join("")}`;
    $("#camera").innerHTML = `<option value="">All cameras</option>${cameras.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("")}`;
    load(true);
  };
  $("#day").onchange = async e => {
    selectDay(e.target.value);
    $("#job-id").innerHTML = await recordingOptions(state.day);
    ({ people: persons, types, cameras } = await activityLogOptions(state.day, timeMode, state.jobId));
    $("#person").innerHTML = personOptions("");
    $("#type").innerHTML = `<option value="">All activity records</option>${types.map(t => `<option value="${esc(t)}">${esc(TYPE[t] || t)}</option>`).join("")}`;
    $("#camera").innerHTML = `<option value="">All cameras</option>${cameras.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("")}`;
    load(true);
  };
  $("#job-id").onchange = async e => {
    selectJob(e.target.value);
    ({ people: persons, types, cameras } = await activityLogOptions(state.day, timeMode, state.jobId));
    $("#person").innerHTML = personOptions("");
    $("#type").innerHTML = `<option value="">All activity records</option>${types.map(t => `<option value="${esc(t)}">${esc(TYPE[t] || t)}</option>`).join("")}`;
    $("#camera").innerHTML = `<option value="">All cameras</option>${cameras.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("")}`;
    load(true);
  };
  ["person", "type", "camera"].forEach(i => $("#" + i).onchange = () => load(true));
  $("#more-log").onclick = () => load(false);
  load(true);
}

async function pageReports(v) {
  await initializeCalendarPage();
  const sources = await recordingOptions(state.day);
  v.innerHTML = `<div class="head"><div><h1>Daily reports</h1><div class="muted">Database-backed employee-wise and person-wise activity records, with evidence</div></div>
    <div class="row">${datePicker()}<label>Video / job<select id="job-id">${sources}</select></label><button class="btn" id="gen">Regenerate</button>
    <a class="btn primary" id="pdf" style="text-decoration:none">Download PDF</a><a class="btn primary" id="xlsx" style="text-decoration:none">Download Excel</a></div></div><div id="rep"><p class="muted">Loading…</p></div>`;
  const reportTime = (a, kind) => a.timestamp_mode === "video_relative"
    ? (a[{ start: "start_video_time", end: "end_video_time", detection_time: "detection_video_time" }[kind]]
      || "Video Time unavailable")
    : fdt(a[kind]);
  const reportEvidence = a => {
    const available = new Set(a.image_types || []);
    const url = kind => available.has(kind) ? `/api/evidence/${a.id}/${kind}` : null;
    return {
      ...a,
      person_id: a.person_id || (a.track_id != null ? `Person ${a.track_id}` : ""),
      has: {
        annotated: available.has("annotated"),
        original: available.has("original"),
        face: available.has("face"),
      },
      evidence_urls: {
        annotated: url("annotated"),
        original: url("original"),
        face: url("face"),
      },
    };
  };
  const activityTable = activities => `<div class="tablewrap"><table><thead><tr><th>Full-body + Face</th><th>Activity Type</th><th>Event Start</th><th>Threshold Time</th><th>Event End</th><th>Duration</th><th>Detection Confidence</th><th>Camera ID</th><th>Evidence Reference</th></tr></thead><tbody>${activities.map(a => `<tr>
    <td>${evidencePairHtml(reportEvidence(a), { className: "report-evidence-pair" })}</td>
    <td>${esc(a.label)}${a.recording_date ? `<div class="muted small">Recording date ${esc(a.recording_date)} (${esc(a.recording_date_source || "unknown")})</div>` : ""}</td>
    <td class="mono">${reportTime(a, "start")}</td><td class="mono">${reportTime(a, "detection_time")}</td>
    <td class="mono">${reportTime(a, "end")}</td><td>${eventDur(a)}</td><td>${a.confidence == null ? "N/A" : `${(Number(a.confidence) * 100).toFixed(0)}%`}</td><td>${esc(a.camera || "N/A")}</td>
    <td class="mono">${esc(a.evidence_ref)}${activityVideoRef(a) ? `<div class="muted small">${esc(activityVideoRef(a))}</div>` : ""}</td></tr>`).join("") || '<tr><td colspan="9" class="muted">No qualifying activities for this person.</td></tr>'}</tbody></table></div>`;
  const load = async () => {
    const d = $("#day").value;
    if (!d) {
      $("#pdf").href = "#"; $("#xlsx").href = "#";
      $("#rep").innerHTML = '<p class="muted">No recording dates are available for a daily report.</p>';
      return;
    }
    const jobParam = state.jobId ? `?job_id=${encodeURIComponent(state.jobId)}` : "";
    $("#pdf").href = `/api/reports/${d}/pdf${jobParam}`;
    $("#xlsx").href = `/api/reports/${d}/xlsx${jobParam}`;
    const r = await api(`/reports/${d}${jobParam}`), s = r.summary;
    const counts = s.violations_by_type || {};
    const qualifying = a => a.is_violation === true && QUALIFYING_TYPES.includes(a.type);
    const activitySummary = activities => `One-to-one conversations ${activities.filter(a => a.type === "INTERACTION").length} · Group conversations ${activities.filter(a => a.type === "GROUP_DISCUSSION").length}`;
    const trackedPeople = (r.tracked_people || []).map(p => ({ ...p, activities: (p.activities || []).filter(qualifying) }))
      .filter(p => p.activities.length);
    const tracked = trackedPeople.map(p => `<div class="panel" style="margin-bottom:12px">
      <h2>${esc(p.person_id)} <span class="badge">${esc(p.camera || "camera n/a")}</span> <span class="badge">${p.activities.length} qualifying activities</span></h2>
      <p class="muted small">${activitySummary(p.activities)}</p>
      <p class="muted small">Job #${p.job_id} · Temporary tracking ID; not an employee identity.</p>${activityTable(p.activities)}</div>`).join("");
    const employees = r.team_leaders.map(tl => {
      const activeEmployees = tl.employees.map(p => ({ ...p, activities: (p.activities || []).filter(qualifying) }))
        .filter(p => p.activities.length);
      return activeEmployees.length ? `<div class="panel" style="margin-bottom:12px">
      <h2>Team leader: ${esc(tl.team_leader)}</h2>${activeEmployees.map(p => `<div style="margin-top:10px">
        <h3>${esc(p.employee_id)} · ${esc(p.name)} <span class="badge">${p.totals.violations} qualifying activities</span></h3>
        <p class="muted small">${esc(p.department)} · ${esc(p.designation)}</p>
        <p class="muted small">${activitySummary(p.activities)}</p>
        ${activityTable(p.activities)}</div>`).join("")}</div>` : "";
    }).join("");
    const qualifyingPeople = trackedPeople.length + r.team_leaders.reduce((total, tl) =>
        total + tl.employees.filter(p => (p.activities || []).some(qualifying)).length, 0);
    const peopleDetected = s.persons_detected ?? 0;
    const unidentified = (r.unidentified || []).filter(qualifying);
    const videoRows = (r.videos || []).map(video => `<tr>
      <td class="mono" title="${esc(video.path || video.chunk)}">Job #${video.job_id} · Video #${video.video_id} · ${esc(video.chunk)}</td>
      <td>${esc(video.camera || "N/A")}</td><td>${esc(video.status || "unknown")} · ${esc(video.job_status || "unknown")}</td>
      <td class="mono">${esc(video.recording_date || "N/A")} (${esc(video.recording_date_source || "unknown")})<div class="muted small">${esc(video.timestamp_source || "time source unknown")}</div></td><td class="mono">${["overlay", "metadata"].includes(video.timestamp_source) ? fdt(video.start_time) : "Unavailable"}</td>
      <td>${video.progress == null ? "N/A" : `${(Number(video.progress) * 100).toFixed(0)}%`}</td>
      <td>${video.frames_processed || 0}</td><td class="small">${esc(video.error || "")}</td></tr>`).join("");
    const processingDetails = videoRows ? `<div class="panel" style="margin-bottom:12px">
      <h2>Video/chunk processing</h2><p class="muted small">${s.videos_processed || 0}/${s.videos_total || 0} chunks completed · ${s.videos_failed || 0} failed · ${s.videos_pending || 0} pending · ${s.videos_running || 0} running${s.sample_fps ? ` · sampled at ${s.sample_fps} fps` : ""}</p>
      <div class="tablewrap"><table><thead><tr><th>Job · Video/chunk</th><th>Camera</th><th>Chunk · Job status</th><th>Recording date / source</th><th>Verified CCTV start</th><th>Progress</th><th>Frames</th><th>Error</th></tr></thead><tbody>${videoRows}</tbody></table></div></div>` : "";
    $("#rep").innerHTML = `<div class="note">${esc(s.timestamp_warning || "Calendar-based daily reports require verified CCTV timestamps.")} Person IDs are temporary tracking labels, not employee identities. Event durations use source timestamps.</div>
        <div class="kpis"><div class="kpi"><b>${peopleDetected}</b>People in conversations</div><div class="kpi"><b>${s.detection_records || 0}</b>Conversation event records</div><div class="kpi"><b>${s.employees_monitored}</b>Employees monitored</div><div class="kpi red"><b>${s.total_violations}</b>Qualifying conversations</div>
        <div class="kpi"><b>${qualifyingPeople}</b>People with qualifying activity</div>
      <div class="kpi"><b>${counts.INTERACTION || 0}</b>One-to-one conversations</div>
      <div class="kpi"><b>${counts.GROUP_DISCUSSION || 0}</b>Group conversations</div>
      <div class="kpi amber"><b>${s.unidentified_events}</b>Events without tracking ID</div></div>
        ${processingDetails}
        ${tracked || employees || (s.videos_processed ? '<p class="muted">Videos were processed, but no standing conversation events qualified.</p>' : '<p class="muted">No qualifying conversations for this day.</p>')}
        ${unidentified.length ? `<div class="panel"><h2>Untracked events</h2><p class="muted small">${unidentified.length} qualifying event(s) have no ByteTrack ID.</p></div>` : ""}`;
  };
  $("#day").onchange = async e => {
    selectDay(e.target.value);
    $("#job-id").innerHTML = await recordingOptions(state.day);
    load();
  };
  $("#job-id").onchange = e => { selectJob(e.target.value); load(); };
  $("#gen").onclick = async () => {
    try {
      const jobParam = state.jobId ? `?job_id=${encodeURIComponent(state.jobId)}` : "";
      await api(`/reports/${$("#day").value}/generate${jobParam}`, { method: "POST" });
      toast("Report regenerated");
      load();
    } catch (e) { toast(e.message); }
  };
  load();
}

// ------------------------------------------------------------------ process videos
let sel = new Set(), uploadedChunks = new Set(), cur = null, openJob = null;
async function pageProcess(v) {
  const sys = await api("/system/status"); const roots = await api("/videos/roots"); const employees = await api("/employees");
  const seatCameras = [...new Set(employees.filter(e => e.has_seat && e.seat_camera).map(e => e.seat_camera))].sort();
  v.innerHTML = `<div class="head"><div><h1>Process videos</h1><div class="muted">YOLO11 person detection and ByteTrack IDs with registered employee face matching. Hard-disk recordings are read in place.</div></div></div>
    <div class="panel" style="margin-bottom:14px"><h3>Upload a CCTV recording</h3><div class="row"><label>Video file<input id="upload-files" type="file" multiple></label><label>Camera id (optional)<input id="upload-camera" placeholder="e.g. CAM-01"></label><button class="btn primary" id="upload">Upload and process</button></div><p class="muted small">Select videos from any drive or folder available in the system file picker; no hard-coded paths or manual copy are needed. Keep the drive connected until upload finishes. Transfers resume in streamed 64 MB parts, with upload and chunking progress. There is no application-level total-size limit; available storage and server/proxy limits apply. FFmpeg probes the file contents, so any extension is accepted when the video stream is decodable. Readable videos are split into five-minute chunks and queued for detection. If interrupted, reconnect the drive and reselect the same files to resume.</p><div id="upload-status" class="muted small"></div></div>
    ${!sys.models.yolo_pose ? `<p class="note">YOLO pose model is missing — see models/README.md.</p>` : ""}
    ${!sys.models.insightface ? `<p class="note">Employee face recognition is unavailable: install the InsightFace dependency from requirements.txt.</p>` : ""}
    <p class="note">Workstation departures require the video camera ID to match a configured workstation map${seatCameras.length ? ` (${seatCameras.map(esc).join(", ")})` : ""}. If there is no matching map, departure events cannot be attributed.</p>
    <div class="panel processing-live"><h3>Sampling coverage and CCTV clock</h3>
      <p class="muted small"><span class="badge blue">2 FPS conversation sampling</span> Higher-frequency sampling improves temporal coverage; measured sampled-frame and real-time source rates below show actual throughput. Activity durations use source video timestamps.</p>
      <div id="active-processing"><p class="muted">Loading job status…</p></div></div>
    ${!roots.length ? '<p class="note">No VIDEO_ROOTS configured in .env.</p>' : ""}
    <div class="browser"><div class="panel"><h3>Choose recordings</h3><div class="row" id="roots">${roots.map(r => `<button class="btn small" data-p="${esc(r.path)}">${esc(r.path)}</button>`).join("")}</div>
      <div class="muted small mono" id="here" style="margin:8px 0"></div><div class="list" id="files"></div>
      <div class="row" style="margin-top:8px"><button class="btn small" id="addfolder">Add this folder (all subfolders)</button><button class="btn small" id="addall">Add listed files</button></div></div>
      <div class="panel"><h3>Selected <span class="badge" id="nsel">0</span></h3><div class="list" id="sel" style="max-height:200px"></div>
      <div class="row" style="margin-top:10px"><label>Camera id (optional)<input id="cam" placeholder="from file/folder name"></label></div>
      <div class="row" style="margin-top:10px"><button class="btn primary" id="start">Start processing</button><button class="btn ghost" id="clear">Clear</button></div>
      <div id="process-status" class="muted small" style="margin-top:8px"></div>
      <p class="muted small">Verified overlay/embedded timestamps are preferred. If unavailable, video-relative time may be used. Filename-derived or manually corrected dates are used only for date grouping, remain visibly unverified, and do not alter video-relative event times.</p></div></div>
    <h2 style="margin-top:20px">Jobs</h2><div class="panel tablewrap"><table><thead><tr><th>Job</th><th>Status</th><th style="width:30%">Progress</th><th>Videos</th><th>Measured speed / mode</th><th></th></tr></thead><tbody id="jobs"></tbody></table></div><div id="jobdetail"></div>`;
  const renderSel = () => { $("#nsel").textContent = sel.size; $("#sel").innerHTML = [...sel].map(p => `<div><span class="name mono small" title="${esc(p)}">${esc(p)}</span><button class="btn small ghost" data-rm="${esc(p)}">×</button></div>`).join("") || '<div class="muted">Nothing selected</div>'; $("#sel").querySelectorAll("[data-rm]").forEach(b => b.onclick = () => { sel.delete(b.dataset.rm); renderSel(); }); };
  const browse = async p => {
    try { cur = await api("/videos/browse?path=" + encodeURIComponent(p)); } catch (e) { toast(e.message); return; }
    $("#here").textContent = cur.path + (cur.truncated ? "  (list truncated)" : "");
    $("#files").innerHTML = (cur.parent ? `<div><span class="name">↑ ..</span><button class="btn small" data-go="${esc(cur.parent)}">Open</button></div>` : "") + cur.dirs.map(d => `<div><span class="name">📁 ${esc(d.name)}</span><button class="btn small" data-go="${esc(d.path)}">Open</button><button class="btn small" data-add="${esc(d.path)}">Add</button></div>`).join("") +
      cur.files.map(f => `<div><input type="checkbox" data-add="${esc(f.path)}" ${sel.has(f.path) ? "checked" : ""}><span class="name" title="${esc(f.name)}">${esc(f.name)}</span><span class="muted small">${(f.size / 1e6).toFixed(0)} MB</span></div>`).join("") || '<div class="muted">No video files here</div>';
    $("#files").querySelectorAll("[data-go]").forEach(b => b.onclick = () => browse(b.dataset.go));
    $("#files").querySelectorAll("button[data-add]").forEach(b => b.onclick = () => { sel.add(b.dataset.add); renderSel(); });
    $("#files").querySelectorAll("input[data-add]").forEach(c => c.onchange = () => { c.checked ? sel.add(c.dataset.add) : sel.delete(c.dataset.add); renderSel(); });
  };
  $("#roots").querySelectorAll("button").forEach(b => b.onclick = () => browse(b.dataset.p));
  $("#addfolder").onclick = () => { if (cur) { sel.add(cur.path); renderSel(); } };
  $("#addall").onclick = () => { cur?.files.forEach(f => sel.add(f.path)); renderSel(); browse(cur.path); };
  $("#clear").onclick = () => { sel.clear(); renderSel(); };
  $("#start").onclick = async () => {
    if (!sel.size) return toast("Select at least one file or folder");
    const button = $("#start");
    const status = $("#process-status");
    const buttonLabel = button.textContent;
    try {
      const selected = [...sel];
      const render = selected.length > 0 && selected.every(path => uploadedChunks.has(path));
      const preparationId = crypto.randomUUID().replace(/-/g, "");
      button.disabled = true;
      button.textContent = "Preparing chunks…";
      status.textContent = "FFmpeg is validating and splitting original recordings into 5-minute chunks. Large files may take several minutes.";
      const request = api("/jobs", { method: "POST", body: {
        paths: selected, camera_id: $("#cam").value || null, render_annotated_video: render,
        preparation_id: preparationId,
      } }).then(value => ({ value }), error => ({ error }));
      let outcome = null;
      while (!outcome) {
        try {
          const progress = await api(`/jobs/preparations/${preparationId}`);
          if (progress.phase === "chunking" && progress.file_name) {
            const percent = Math.round(Number(progress.progress || 0) * 100);
            button.textContent = `Preparing ${percent}%`;
            status.textContent = `Video ${progress.file_index}/${progress.file_count}: ${progress.file_name} · chunk ${progress.chunk_index}/${progress.chunk_count} · ${percent}%`;
          } else {
            status.textContent = progress.message || "Preparing video chunks…";
          }
        } catch { }
        outcome = await Promise.race([request, delay(400).then(() => null)]);
      }
      if (outcome.error) throw outcome.error;
      const r = outcome.value;
      toast(`Job ${r.id} queued with ${r.total_videos} video file${r.total_videos === 1 ? "" : "s"}`);
      status.textContent = `Job #${r.id} queued with ${r.total_videos} validated chunk${r.total_videos === 1 ? "" : "s"}.`;
      sel.clear();
      renderSel();
      openJob = r.id;
      refreshJobs();
    } catch (e) {
      toast(e.message);
      status.textContent = `Video preparation failed: ${e.message}`;
    } finally {
      button.disabled = false;
      button.textContent = buttonLabel;
    }
  };
  $("#upload").onclick = async e => {
    const files = [...$("#upload-files").files];
    if (!files.length) return toast("Choose at least one source video to upload");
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
          files: requestFiles, camera_id: $("#upload-camera").value.trim() || null,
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
        status.textContent = "All source bytes are saved. FFmpeg is validating and creating five-minute chunks…";
        const finishRequest = api(`/videos/upload-sessions/${session.session_id}/complete`, { method: "POST" })
          .then(value => ({ value }), error => ({ error }));
        let outcome = null;
        while (!outcome) {
          try {
            session = await refreshSession();
            const p = session.chunk_progress;
            if (p) {
              const percent = Math.round(Number(p.overall_progress || 0) * 100);
              status.textContent = `Chunking video ${p.file_index}/${p.file_count}: ${p.file_name} · chunk ${p.chunk_index}/${p.chunks_estimated_for_file} · ${percent}%`;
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
      if (!session.chunks.length) throw new Error(session.error || "No readable video chunks were generated.");
      const failedFiles = session.files.filter(file => file.status === "failed");
      status.textContent = `${session.files.length} source file(s), ${session.chunks.length} validated chunk(s) ready. Queueing…`;
      const queued = await api("/jobs", { method: "POST", body: {
        paths: session.chunks, recursive: false, camera_id: $("#upload-camera").value.trim() || null,
        render_annotated_video: true,
        preparation_id: session.session_id,
      } });
      sel.clear();
      $("#upload-files").value = "";
      session.chunks.forEach(path => {
        uploadedChunks.add(path);
      });
      renderSel();
      openJob = queued.id;
      const failures = failedFiles.slice(0, 5).map(file => `${file.name}: ${file.error}`).join("; ");
      status.textContent = `Job #${queued.id} queued with ${queued.total_videos} validated chunk(s).${failures ? ` Skipped: ${failures}` : ""}`;
      try { localStorage.removeItem(sessionKey); } catch { }
      toast(failedFiles.length
        ? `Job ${queued.id} queued; ${failedFiles.length} source file(s) could not be prepared. See details below.`
        : `Job ${queued.id} queued with ${queued.total_videos} chunk${queued.total_videos === 1 ? "" : "s"}.`);
      refreshJobs();
    } catch (err) {
      toast(err.message);
      status.textContent = `Upload or preparation failed: ${err.message}. Re-select the same files to resume when possible.`;
    } finally {
      button.disabled = false;
      button.textContent = buttonLabel;
    }
  };
  renderSel(); if (roots[0]) browse(roots[0].path);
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
    $("#jobdetail").innerHTML = `<div class="panel" style="margin-top:12px"><h3>Job #${j.id} · ${j.person_detections} conversation participants · ${j.events} qualifying conversation records${j.error ? ` · <span style="color:var(--red)">${esc(j.error)}</span>` : ""}</h3>${["running", "queued"].includes(j.status) ? processingCard(j) : ""}${recognitions ? `<section class="recognition-section"><h3>Employee recognition</h3>${recognitions}</section>` : j.status.startsWith("completed") ? '<p class="muted small">No sufficiently confident FI-0901 face recognition was recorded for this job.</p>' : ""}${processedOutput}<div class="tablewrap" style="max-height:260px"><table><thead><tr><th>File</th><th>Camera</th><th>CCTV timestamp / verification</th><th>Recording date / source</th><th>Format</th><th>Status</th></tr></thead><tbody>${j.videos.map(x => `<tr><td class="small mono" title="${esc(x.path)}">${esc(x.path.split(/[\\/]/).pop())}</td><td>${esc(x.camera || "")}</td><td class="small mono">${x.timestamp_mode === "video_relative" ? esc(x.start_video_time || "Video Time 00:00:00") : x.start_time ? fdt(x.start_time) : "Camera time unavailable"}<div class="muted small">${esc(timestampVerificationLabel(x.timestamp_verification, x.time_source, x.timestamp_verified))}</div>${x.timestamp_warning ? `<div class="timestamp-warning">${esc(x.timestamp_warning)}</div>` : ""}</td><td><input type="date" id="recording-date-${x.id}" value="${esc(x.recording_date || "")}" aria-label="Recording date for video ${x.id}"><div class="muted small">${esc(x.recording_date_source || "not assigned")}</div><button class="btn small" data-save-recording-date="${x.id}">Save date</button></td><td class="small">${x.size[0] ? x.size[0] + "×" + x.size[1] + " " + (x.fps ? x.fps.toFixed(0) + "fps " : "") + (x.backend || "") : "-"}</td><td>${x.status}${x.status === "running" ? " " + (x.progress * 100).toFixed(0) + "%" : ""}${x.error ? `<div class="small" style="color:var(--red)">${esc(x.error)}</div>` : ""}</td></tr>`).join("")}</tbody></table></div><pre class="log">${esc(lg.lines.join("\n"))}</pre></div>`;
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

// ------------------------------------------------------------------ router
const pages = { dashboard: pageDashboard, process: pageProcess, detections: pageDetections, log: pageLog, reports: pageReports };
async function route() {
  clearInterval(poll); poll = null; closeModal();
  const r = (location.hash.replace("#/", "") || "dashboard"); const page = pages[r] || pageDashboard;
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

/* Full JMB Review Dashboard & Web Database Manager controller (V3) */
(function () {
  "use strict";

  const {
    showToast,
    escapeHtml,
    formatTimestamp,
    formatBytes,
    setButtonLoading,
    createSseClient,
  } = window.LWShared;

  let activeTab = "queue";
  let currentFilter = "all";
  let searchQuery = "";
  let pipelineRunning = false;
  let loadedIncidents = [];
  let pendingQueueDeleteId = null;
  const mediaModeById = {};

  // Database Manager state
  let activeDbTable = "incidents";
  let dbIncidents = [];
  let dbOutboxRows = [];
  let dbSearchQuery = "";
  let dbStatusFilter = "all";
  let pendingDbRowDeleteId = null;
  const dbSelectedIds = new Set();
  const dbDirtyEdits = {};

  const feedImg = document.getElementById("dashFeedImg");
  const editFrameBtn = document.getElementById("dashEditFrameBtn");
  const zoneEditBar = document.getElementById("dashZoneEditBar");
  const standbyOverlay = document.getElementById("dashStandbyOverlay");
  const startBtn = document.getElementById("btnStartMonitor");
  const recalBtn = document.getElementById("btnRecalibrate");
  const stopBtn = document.getElementById("btnStopMonitor");

  function setStreamSrc(hideZone) {
    if (!feedImg || activeTab !== "live") return;
    feedImg.src = `/api/stream/mjpeg?hide_zone=${hideZone ? 1 : 0}&t=${Date.now()}`;
  }

  function syncViewportState() {
    const editing = Boolean(zoneEditor && zoneEditor.isEditing);
    if (standbyOverlay) {
      standbyOverlay.hidden = pipelineRunning || editing;
    }
    if (startBtn) startBtn.disabled = pipelineRunning;
    if (recalBtn) recalBtn.disabled = !pipelineRunning;
    if (stopBtn) stopBtn.disabled = !pipelineRunning;

    const sel = document.getElementById("cameraSelect");
    const customInput = document.getElementById("sourceInput");
    const standbySource = document.getElementById("dashStandbySource");
    if (standbySource && sel) {
      const opt = sel.options[sel.selectedIndex];
      const name = sel.value === "__custom__"
        ? (customInput?.value.trim() || "Custom file path")
        : (opt ? opt.textContent : "Camera source");
      standbySource.textContent = `${name} — start monitoring or click Edit sensing frame.`;
    }
  }

  const zoneEditor = new window.InlineZoneEditor({
    stageEl: document.getElementById("dashVideoStage"),
    frameWrapEl: document.getElementById("dashFrameWrap"),
    imgEl: feedImg,
    svgEl: document.getElementById("dashZoneSvg"),
    defaultPolygon: window.LW_CONFIG.defaultPolygon,
    onEditModeChange: (editing) => {
      if (editFrameBtn) editFrameBtn.hidden = editing;
      if (zoneEditBar) zoneEditBar.hidden = !editing;
      setStreamSrc(editing);
      syncViewportState();
    },
    onPolygonChange: (count) => {
      const badge = document.getElementById("dashPointCount");
      if (badge) badge.textContent = `${count} corners`;
    },
    onSaved: () => {
      showToast("Sensing frame applied & synced across views", "success");
    },
    onNotice: showToast,
  });

  function switchTab(tabName) {
    activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const isMatch = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", isMatch);
      btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("is-active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "live") {
      setStreamSrc(zoneEditor.isEditing);
      loadCameras();
      syncViewportState();
      setTimeout(() => zoneEditor.syncBoxSize(), 60);
    } else {
      if (zoneEditor.isEditing) zoneEditor.cancelEditMode();
      if (feedImg) feedImg.removeAttribute("src");
    }
    if (tabName === "database") {
      loadDatabaseTab();
    }
    if (tabName === "stats") {
      loadStats();
      loadOutbox();
    }
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("btnJumpToDb")?.addEventListener("click", () => {
    switchTab("database");
  });

  document.getElementById("hdrStatusPill")?.addEventListener("click", () => {
    switchTab("live");
  });

  document.querySelectorAll("#tab-queue .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#tab-queue .seg-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      currentFilter = btn.dataset.status;
      loadIncidents();
    });
  });

  document.getElementById("queueSearchInput")?.addEventListener("input", (e) => {
    searchQuery = (e.target.value || "").trim().toLowerCase();
    renderIncidentList();
  });

  function applyStatusToHeader(p, dryRun, dbBackend) {
    pipelineRunning = Boolean(p && p.running);
    const isInitializing = pipelineRunning && Boolean(p && p.initializing);
    const dot = document.getElementById("hdrDot");
    const statusText = document.getElementById("hdrPipelineText");
    const fpsText = document.getElementById("hdrFpsText");
    if (dot) dot.dataset.state = isInitializing ? "reconnecting" : (pipelineRunning ? "live" : "idle");
    if (statusText) statusText.textContent = isInitializing ? "Loading..." : (pipelineRunning ? "Running" : "Standby");
    if (fpsText) fpsText.textContent = `${Number((p && p.fps) || 0).toFixed(1)} FPS`;

    const modelSum = document.getElementById("liveModelSummary");
    if (modelSum && p) {
      const profileName = p.detector_profile === "open_vocab" ? "Open Vocab" : "Edge Lite";
      modelSum.textContent = `Pose + ${profileName} · ${p.device || "cpu"}`;
    }

    if (typeof dryRun === "boolean") {
      const aBadge = document.getElementById("alertModeBadge");
      if (aBadge) {
        aBadge.textContent = dryRun ? "Alerts: Dry-run" : "Alerts: Live SMTP";
        aBadge.className = dryRun ? "badge badge-neutral" : "badge badge-confirmed";
      }
    }

    if (dbBackend) {
      const dbEl = document.getElementById("statsDbBackend");
      if (dbEl) dbEl.textContent = dbBackend;
    }

    const errEl = document.getElementById("liveErrorBanner");
    if (errEl) {
      if (p && p.last_error) {
        errEl.textContent = `Pipeline error: ${p.last_error}`;
        errEl.hidden = false;
      } else {
        errEl.hidden = true;
      }
    }
    syncViewportState();
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      applyStatusToHeader(data.pipeline || {}, Boolean(data.dry_run), data.database_backend);
      if (data.polygon && !zoneEditor.isEditing) {
        zoneEditor.setPolygon(data.polygon);
      }
    } catch (_) {}
  }

  function formatReason(reason) {
    if (reason === "held_and_dropped") return "Held & dropped";
    if (reason === "person_footprint_drop") return "Dropped near person";
    return escapeHtml(reason);
  }

  function formatStatusBadge(st) {
    if (st === "false_alarm") return "False alarm";
    if (st === "confirmed") return "Confirmed";
    return "Pending";
  }

  function resolveMediaMode(inc) {
    const chosen = mediaModeById[inc.id];
    if (chosen === "clip" && inc.clip_url) return "clip";
    if (chosen === "raw" && inc.raw_snapshot_url) return "raw";
    if (chosen === "annotated" && inc.snapshot_url) return "annotated";
    if (inc.clip_url) return "clip";
    if (inc.snapshot_url) return "annotated";
    if (inc.raw_snapshot_url) return "raw";
    return "none";
  }

  function renderIncidentList() {
    const container = document.getElementById("incidentList");
    if (!container) return;

    const filtered = loadedIncidents.filter((inc) => {
      if (!searchQuery) return true;
      const hay = `#${inc.id} ${inc.item_label} ${inc.location_name} ${inc.reviewer_note || ""} ${inc.owner_track_id || ""}`.toLowerCase();
      return hay.includes(searchQuery);
    });

    if (!filtered.length) {
      const hasCriteria = searchQuery || currentFilter !== "all";
      container.innerHTML = `
        <div class="empty-state">
          <span class="empty-emblem" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <path d="M5 9V6.5C5 5.67 5.67 5 6.5 5H9M15 5H17.5C18.33 5 19 5.67 19 6.5V9M19 15V17.5C19 18.33 18.33 19 17.5 19H15M9 19H6.5C5.67 19 5 18.33 5 17.5V15" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/>
              <path d="M9 12l2 2 4-4" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </span>
          <h3>${hasCriteria ? "No matching incidents" : "Review queue is clear"}</h3>
          <p>${hasCriteria ? "No alerts match your active status filter or search query." : "Start the live monitor or upload a test clip to capture person-originated littering events."}</p>
          <div class="empty-actions">
            ${hasCriteria
              ? '<button type="button" class="btn btn-secondary btn-sm" id="btnResetFilters">Clear filter &amp; search</button>'
              : '<button type="button" class="btn btn-primary btn-sm" id="btnEmptyOpenLive">Open live monitor</button>'}
          </div>
        </div>`;
      return;
    }

    const hashId = window.location.hash;
    container.innerHTML = filtered.map((inc) => {
      const isHighlight = hashId === `#incident-${inc.id}` ? " is-highlighted" : "";
      const mode = resolveMediaMode(inc);
      let mediaHtml = "";

      if (inc.media_purged) {
        const retDays = Number(window.LW_CONFIG.retentionDays || 14);
        mediaHtml = `<div class="media-frame"><span class="muted">Media purged per ${retDays}-day PDPA rule</span></div>`;
      } else {
        let frameBody = '<span class="muted">No media attached</span>';
        let openHref = "";
        if (mode === "clip" && inc.clip_url) {
          frameBody = `<video controls preload="metadata" poster="${escapeHtml(inc.snapshot_url || "")}" src="${escapeHtml(inc.clip_url)}"></video>`;
          openHref = inc.clip_url;
        } else if (mode === "raw" && inc.raw_snapshot_url) {
          frameBody = `<img src="${escapeHtml(inc.raw_snapshot_url)}" alt="Incident #${inc.id} raw camera frame" />`;
          openHref = inc.raw_snapshot_url;
        } else if (inc.snapshot_url) {
          frameBody = `<img src="${escapeHtml(inc.snapshot_url)}" alt="Incident #${inc.id} annotated snapshot" />`;
          openHref = inc.snapshot_url;
        }

        const tabs = [];
        if (inc.clip_url) {
          tabs.push(`<button type="button" class="media-tab-btn${mode === "clip" ? " is-active" : ""}" data-media-id="${inc.id}" data-media-mode="clip">10s clip</button>`);
        }
        if (inc.snapshot_url) {
          tabs.push(`<button type="button" class="media-tab-btn${mode === "annotated" ? " is-active" : ""}" data-media-id="${inc.id}" data-media-mode="annotated">Annotated</button>`);
        }
        if (inc.raw_snapshot_url) {
          tabs.push(`<button type="button" class="media-tab-btn${mode === "raw" ? " is-active" : ""}" data-media-id="${inc.id}" data-media-mode="raw">Raw</button>`);
        }

        mediaHtml = `
          <div class="media-frame">${frameBody}</div>
          <div class="media-switch-row">
            <div class="media-tabs">${tabs.join("") || '<span class="muted mono">Encoding clip...</span>'}</div>
            ${openHref ? `<a class="btn btn-secondary btn-xs" href="${escapeHtml(openHref)}" target="_blank" rel="noopener">Open file</a>` : ""}
          </div>`;
      }

      const confPct = Math.round(inc.confidence * 100);
      const alertLabel = inc.alert_status === "dry_run" ? "Dry-run logged" : inc.alert_status;
      const isConfirmingDel = pendingQueueDeleteId === inc.id;
      const delHtml = isConfirmingDel
        ? `<span class="inline-confirm-group">
             <span class="confirm-prompt">Delete #${inc.id}?</span>
             <button type="button" class="btn btn-danger btn-xs" data-queue-del-confirm="${inc.id}">Confirm</button>
             <button type="button" class="btn btn-ghost btn-xs" data-queue-del-cancel="${inc.id}">Cancel</button>
           </span>`
        : `<button type="button" class="btn btn-ghost btn-sm" data-queue-del="${inc.id}" title="Delete incident and media files">Delete</button>`;

      return `
        <article class="incident-row${isHighlight}" id="incident-${inc.id}">
          <div class="incident-media">${mediaHtml}</div>
          <div class="incident-body">
            <div>
              <div class="incident-head">
                <span class="incident-id mono">#${inc.id}</span>
                <span class="badge badge-${escapeHtml(inc.status)}">${formatStatusBadge(inc.status)}</span>
                <span class="badge badge-info">${escapeHtml(inc.item_label)} · <span class="mono">${confPct}%</span></span>
                <span class="badge badge-neutral">${formatReason(inc.trigger_reason)}</span>
              </div>
              <div class="incident-meta-grid">
                <div class="meta-cell">
                  <span class="meta-k">Location</span>
                  <span class="meta-v">${escapeHtml(inc.location_name)}</span>
                </div>
                <div class="meta-cell">
                  <span class="meta-k">Captured</span>
                  <span class="meta-v mono" title="${escapeHtml(inc.created_at || "")}">${escapeHtml(formatTimestamp(inc.created_at))}</span>
                </div>
                <div class="meta-cell">
                  <span class="meta-k">Alert status</span>
                  <span class="meta-v">${escapeHtml(alertLabel)}</span>
                </div>
                <div class="meta-cell">
                  <span class="meta-k">Tracked person</span>
                  <span class="meta-v mono">${escapeHtml(inc.owner_track_id || "—")}</span>
                </div>
              </div>
              ${inc.reviewed_at ? `<div class="review-stamp mono">Reviewed ${escapeHtml(formatTimestamp(inc.reviewed_at))}</div>` : ""}
            </div>
            <div class="review-actions">
              <input type="text" class="input-control" id="note-${inc.id}" value="${escapeHtml(inc.reviewer_note)}" placeholder="JMB note (unit, warning issued, etc.)" aria-label="Reviewer note for incident ${inc.id}" />
              <button type="button" class="btn btn-primary btn-sm" data-review-id="${inc.id}" data-review-status="confirmed">${inc.status === "confirmed" ? "Confirmed (RM200)" : "Confirm (RM200)"}</button>
              <button type="button" class="btn ${inc.status === "false_alarm" ? "btn-danger" : "btn-danger-soft"} btn-sm" data-review-id="${inc.id}" data-review-status="false_alarm">False alarm</button>
              ${delHtml}
            </div>
          </div>
        </article>`;
    }).join("");
  }

  async function loadIncidents() {
    try {
      const res = await fetch(`/api/incidents?status=${encodeURIComponent(currentFilter)}`);
      loadedIncidents = await res.json();
      renderIncidentList();
    } catch (_) {
      showToast("Failed to load incident queue", "error");
    }
  }

  document.getElementById("incidentList")?.addEventListener("click", async (e) => {
    const resetBtn = e.target.closest("#btnResetFilters");
    if (resetBtn) {
      currentFilter = "all";
      searchQuery = "";
      const qInput = document.getElementById("queueSearchInput");
      if (qInput) qInput.value = "";
      document.querySelectorAll("#tab-queue .seg-btn").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.status === "all");
      });
      loadIncidents();
      return;
    }

    const emptyLiveBtn = e.target.closest("#btnEmptyOpenLive");
    if (emptyLiveBtn) {
      switchTab("live");
      return;
    }

    const mediaBtn = e.target.closest("[data-media-mode]");
    if (mediaBtn) {
      const id = Number(mediaBtn.dataset.mediaId);
      mediaModeById[id] = mediaBtn.dataset.mediaMode;
      renderIncidentList();
      return;
    }

    const delStartBtn = e.target.closest("[data-queue-del]");
    if (delStartBtn) {
      pendingQueueDeleteId = Number(delStartBtn.dataset.queueDel);
      renderIncidentList();
      return;
    }

    const delCancelBtn = e.target.closest("[data-queue-del-cancel]");
    if (delCancelBtn) {
      pendingQueueDeleteId = null;
      renderIncidentList();
      return;
    }

    const delConfirmBtn = e.target.closest("[data-queue-del-confirm]");
    if (delConfirmBtn) {
      const id = Number(delConfirmBtn.dataset.queueDelConfirm);
      setButtonLoading(delConfirmBtn, true, "Deleting...");
      try {
        const res = await fetch(`/api/incidents/${id}?delete_media=true`, { method: "DELETE" });
        if (res.ok) {
          pendingQueueDeleteId = null;
          showToast(`Deleted incident #${id} and media files`, "success");
          await Promise.all([loadIncidents(), loadStats()]);
        } else {
          showToast("Failed to delete incident", "error");
        }
      } catch (_) {
        showToast("Network error deleting incident", "error");
      } finally {
        setButtonLoading(delConfirmBtn, false);
      }
      return;
    }

    const btn = e.target.closest("[data-review-id]");
    if (!btn) return;
    const id = Number(btn.dataset.reviewId);
    const status = btn.dataset.reviewStatus;
    const note = document.getElementById(`note-${id}`)?.value || "";
    setButtonLoading(btn, true, "Saving...");
    try {
      const res = await fetch(`/api/incidents/${id}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status, reviewer_note: note }),
      });
      if (res.ok) {
        showToast(`Incident #${id} marked ${status === "confirmed" ? "confirmed (RM200)" : "false alarm"}`, "success");
        await Promise.all([loadIncidents(), loadStats()]);
      } else {
        showToast("Failed to save incident review", "error");
      }
    } catch (_) {
      showToast("Network error saving review", "error");
    } finally {
      setButtonLoading(btn, false);
    }
  });

  /* ======================== DATABASE MANAGER ======================== */

  function shouldDeleteMedia() {
    const el = document.getElementById("dbDeleteMediaToggle");
    return el ? Boolean(el.checked) : true;
  }

  function syncBulkSelectionUi() {
    const bulkBar = document.getElementById("dbBulkBar");
    const countBadge = document.getElementById("dbSelectedCount");
    const n = dbSelectedIds.size;
    if (countBadge) countBadge.textContent = `${n} selected`;
    if (bulkBar) {
      bulkBar.hidden = activeDbTable !== "incidents" || n === 0;
    }
    if (n === 0) {
      const wrap = document.getElementById("dbBulkConfirmWrap");
      const btn = document.getElementById("btnBulkDelete");
      if (wrap) wrap.hidden = true;
      if (btn) btn.hidden = false;
    }
  }

  function getFilteredDbIncidents() {
    return dbIncidents.filter((inc) => {
      if (dbStatusFilter !== "all" && inc.status !== dbStatusFilter) return false;
      if (!dbSearchQuery) return true;
      const hay = `#${inc.id} ${inc.item_label} ${inc.location_name} ${inc.status} ${inc.reviewer_note || ""} ${inc.trigger_reason}`.toLowerCase();
      return hay.includes(dbSearchQuery);
    });
  }

  function renderDbIncidentsTable() {
    const tbody = document.getElementById("dbIncidentsBody");
    const selectAllEl = document.getElementById("dbSelectAll");
    if (!tbody) return;

    const rows = getFilteredDbIncidents();
    if (selectAllEl) {
      selectAllEl.checked = rows.length > 0 && rows.every((r) => dbSelectedIds.has(r.id));
    }

    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="11" class="muted" style="text-align:center;padding:28px;">No incident records match this filter.</td></tr>';
      syncBulkSelectionUi();
      return;
    }

    tbody.innerHTML = rows.map((inc) => {
      const draft = dbDirtyEdits[inc.id] || {};
      const isDirty = Object.keys(draft).length > 0;
      const checked = dbSelectedIds.has(inc.id) ? "checked" : "";
      const valItem = draft.item_label !== undefined ? draft.item_label : inc.item_label;
      const valLoc = draft.location_name !== undefined ? draft.location_name : inc.location_name;
      const valStatus = draft.status !== undefined ? draft.status : inc.status;
      const valNote = draft.reviewer_note !== undefined ? draft.reviewer_note : (inc.reviewer_note || "");
      const confPct = `${Math.round(inc.confidence * 100)}%`;

      let previewCell = '<span class="muted">—</span>';
      if (inc.snapshot_url) {
        const href = inc.clip_url || inc.snapshot_url;
        previewCell = `<a href="${escapeHtml(href)}" target="_blank" rel="noopener" title="Open media"><img class="db-thumb" src="${escapeHtml(inc.snapshot_url)}" alt="Incident #${inc.id} preview" /></a>`;
      }

      let mediaBadge = '<span class="badge badge-neutral">None</span>';
      if (inc.media_purged) {
        mediaBadge = '<span class="badge badge-neutral">Purged</span>';
      } else if (inc.clip_url) {
        mediaBadge = `<a class="badge badge-confirmed" href="${escapeHtml(inc.clip_url)}" target="_blank" rel="noopener">Clip + Snap</a>`;
      } else if (inc.snapshot_url) {
        mediaBadge = `<a class="badge badge-info" href="${escapeHtml(inc.snapshot_url)}" target="_blank" rel="noopener">Snapshot</a>`;
      }

      const isConfirmingRowDel = pendingDbRowDeleteId === inc.id;
      const delControls = isConfirmingRowDel
        ? `<button type="button" class="btn btn-danger btn-xs" data-db-del-confirm="${inc.id}">Confirm</button>
           <button type="button" class="btn btn-ghost btn-xs" data-db-del-cancel="${inc.id}">Cancel</button>`
        : `<button type="button" class="btn btn-danger-soft btn-xs" data-db-del="${inc.id}">Delete</button>`;

      return `<tr class="${isDirty ? "is-dirty" : ""}" data-row-id="${inc.id}">
        <td class="col-check">
          <input type="checkbox" class="db-row-check" data-check-id="${inc.id}" ${checked} aria-label="Select incident #${inc.id}" />
        </td>
        <td class="mono"><strong>#${inc.id}</strong></td>
        <td>${previewCell}</td>
        <td class="mono" title="${escapeHtml(inc.created_at || "")}">${escapeHtml(formatTimestamp(inc.created_at))}</td>
        <td>
          <input type="text" class="db-cell-input" data-edit-id="${inc.id}" data-field="item_label" value="${escapeHtml(valItem)}" aria-label="Item label for incident ${inc.id}" />
        </td>
        <td class="mono">${confPct}</td>
        <td>
          <input type="text" class="db-cell-input" data-edit-id="${inc.id}" data-field="location_name" value="${escapeHtml(valLoc)}" aria-label="Location for incident ${inc.id}" />
        </td>
        <td>
          <select class="db-cell-select" data-edit-id="${inc.id}" data-field="status" aria-label="Status for incident ${inc.id}">
            <option value="pending" ${valStatus === "pending" ? "selected" : ""}>Pending</option>
            <option value="confirmed" ${valStatus === "confirmed" ? "selected" : ""}>Confirmed</option>
            <option value="false_alarm" ${valStatus === "false_alarm" ? "selected" : ""}>False alarm</option>
          </select>
        </td>
        <td>
          <input type="text" class="db-cell-input db-note-input" data-edit-id="${inc.id}" data-field="reviewer_note" value="${escapeHtml(valNote)}" placeholder="Add note..." aria-label="Reviewer note for incident ${inc.id}" />
        </td>
        <td>${mediaBadge}</td>
        <td>
          <div class="db-row-actions">
            <button type="button" class="btn ${isDirty ? "btn-primary" : "btn-secondary"} btn-xs" data-db-save="${inc.id}" ${isDirty ? "" : "disabled"}>Save</button>
            ${delControls}
          </div>
        </td>
      </tr>`;
    }).join("");

    syncBulkSelectionUi();
  }

  function renderDbOutboxTable() {
    const tbody = document.getElementById("dbOutboxBody");
    if (!tbody) return;
    const rows = dbOutboxRows.filter((r) => {
      if (!dbSearchQuery) return true;
      const hay = `#${r.id} #${r.incident_id} ${r.recipient} ${r.subject} ${r.status}`.toLowerCase();
      return hay.includes(dbSearchQuery);
    });
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="muted" style="text-align:center;padding:28px;">Alert outbox table is empty.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map((r) => {
      const stClass = r.status === "sent"
        ? "badge-confirmed"
        : (r.status === "failed" ? "badge-false_alarm" : (r.status === "dry_run" ? "badge-neutral" : "badge-pending"));
      return `<tr>
        <td class="mono">#${r.id}</td>
        <td class="mono">#${r.incident_id}</td>
        <td>${escapeHtml(r.recipient)}</td>
        <td>${escapeHtml(r.subject)}</td>
        <td><span class="badge ${stClass}">${escapeHtml(r.status)}</span></td>
        <td class="mono">${r.attempts}</td>
        <td class="mono">${escapeHtml(formatTimestamp(r.created_at))}</td>
        <td>
          <button type="button" class="btn btn-danger-soft btn-xs" data-outbox-del="${r.id}">Delete</button>
        </td>
      </tr>`;
    }).join("");
  }

  async function loadDatabaseTab() {
    try {
      const [infoRes, incRes, outRes] = await Promise.all([
        fetch("/api/database/info"),
        fetch("/api/incidents?status=all&limit=1000"),
        fetch("/api/outbox?limit=1000"),
      ]);
      if (!infoRes.ok || !incRes.ok || !outRes.ok) {
        throw new Error("Database API request failed");
      }
      const info = await infoRes.json();
      dbIncidents = await incRes.json();
      dbOutboxRows = await outRes.json();

      // Prune stale selected IDs & dirty edits
      const existingIds = new Set(dbIncidents.map((r) => r.id));
      Array.from(dbSelectedIds).forEach((id) => {
        if (!existingIds.has(id)) dbSelectedIds.delete(id);
      });
      Object.keys(dbDirtyEdits).forEach((idKey) => {
        if (!existingIds.has(Number(idKey))) delete dbDirtyEdits[idKey];
      });

      const pathEl = document.getElementById("dbFilePath");
      if (pathEl) {
        pathEl.textContent = info.db_file_path || `PostgreSQL (${info.backend})`;
      }
      const sizeEl = document.getElementById("dbSizeBadge");
      if (sizeEl) {
        const engineLabel = info.backend === "sqlite" ? "SQLite WAL" : "PostgreSQL";
        sizeEl.textContent = `${engineLabel} · ${formatBytes(info.db_size_bytes)}`;
      }
      const mediaEl = document.getElementById("dbMediaCountBadge");
      if (mediaEl && info.media_files) {
        mediaEl.textContent = `${info.media_files.clips} clips · ${info.media_files.snapshots} snapshots`;
      }
      const backupBtn = document.getElementById("btnDownloadBackup");
      if (backupBtn) {
        backupBtn.hidden = info.backend !== "sqlite";
      }

      document.getElementById("dbTabIncCount").textContent = String((info.counts && info.counts.incidents) || dbIncidents.length);
      document.getElementById("dbTabOutboxCount").textContent = String((info.counts && info.counts.outbox) || dbOutboxRows.length);

      renderDbIncidentsTable();
      renderDbOutboxTable();
    } catch (_) {
      showToast("Failed to load database inspector", "error");
    }
  }

  function switchDbTable(tableName) {
    activeDbTable = tableName;
    document.querySelectorAll("[data-db-table]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.dbTable === tableName);
    });
    const incPanel = document.getElementById("dbIncidentsPanel");
    const outPanel = document.getElementById("dbOutboxPanel");
    const statusSel = document.getElementById("dbStatusFilter");
    if (incPanel) incPanel.hidden = tableName !== "incidents";
    if (outPanel) outPanel.hidden = tableName !== "outbox";
    if (statusSel) statusSel.hidden = tableName !== "incidents";
    syncBulkSelectionUi();
  }

  document.querySelectorAll("[data-db-table]").forEach((btn) => {
    btn.addEventListener("click", () => switchDbTable(btn.dataset.dbTable));
  });

  document.getElementById("btnCopyDbPath")?.addEventListener("click", async () => {
    const txt = document.getElementById("dbFilePath")?.textContent || "";
    if (!txt) return;
    try {
      await navigator.clipboard.writeText(txt);
      showToast("Database file path copied to clipboard", "success");
    } catch (_) {
      showToast(txt);
    }
  });

  document.getElementById("dbSearchInput")?.addEventListener("input", (e) => {
    dbSearchQuery = (e.target.value || "").trim().toLowerCase();
    renderDbIncidentsTable();
    renderDbOutboxTable();
  });

  document.getElementById("dbStatusFilter")?.addEventListener("change", (e) => {
    dbStatusFilter = e.target.value;
    renderDbIncidentsTable();
  });

  document.getElementById("btnRefreshDb")?.addEventListener("click", () => {
    loadDatabaseTab();
    loadStats();
  });

  document.getElementById("dbSelectAll")?.addEventListener("change", (e) => {
    const visible = getFilteredDbIncidents();
    if (e.target.checked) {
      visible.forEach((r) => dbSelectedIds.add(r.id));
    } else {
      visible.forEach((r) => dbSelectedIds.delete(r.id));
    }
    renderDbIncidentsTable();
  });

  async function saveDbRow(id, btnEl) {
    const patch = dbDirtyEdits[id];
    if (!patch || !Object.keys(patch).length) return;
    if (btnEl) setButtonLoading(btnEl, true, "Saving...");
    try {
      const res = await fetch(`/api/incidents/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (res.ok) {
        delete dbDirtyEdits[id];
        showToast(`Saved changes to incident #${id}`, "success");
        await Promise.all([loadDatabaseTab(), loadIncidents(), loadStats()]);
      } else {
        showToast(`Failed to update incident #${id}`, "error");
      }
    } catch (_) {
      showToast(`Network error updating incident #${id}`, "error");
    } finally {
      if (btnEl) setButtonLoading(btnEl, false);
    }
  }

  const dbIncBody = document.getElementById("dbIncidentsBody");
  dbIncBody?.addEventListener("input", (e) => {
    const el = e.target.closest("[data-edit-id]");
    if (!el) return;
    const id = Number(el.dataset.editId);
    const field = el.dataset.field;
    const orig = dbIncidents.find((r) => r.id === id);
    if (!orig) return;

    if (!dbDirtyEdits[id]) dbDirtyEdits[id] = {};
    const origVal = String(orig[field] ?? "");
    if (el.value === origVal) {
      delete dbDirtyEdits[id][field];
      if (!Object.keys(dbDirtyEdits[id]).length) delete dbDirtyEdits[id];
    } else {
      dbDirtyEdits[id][field] = el.value;
    }

    const tr = el.closest("tr");
    const saveBtn = tr?.querySelector(`[data-db-save="${id}"]`);
    const isDirty = Boolean(dbDirtyEdits[id] && Object.keys(dbDirtyEdits[id]).length);
    tr?.classList.toggle("is-dirty", isDirty);
    if (saveBtn) {
      saveBtn.disabled = !isDirty;
      saveBtn.className = `btn ${isDirty ? "btn-primary" : "btn-secondary"} btn-xs`;
    }
  });

  dbIncBody?.addEventListener("change", (e) => {
    const chk = e.target.closest("[data-check-id]");
    if (chk) {
      const id = Number(chk.dataset.checkId);
      if (chk.checked) dbSelectedIds.add(id);
      else dbSelectedIds.delete(id);
      syncBulkSelectionUi();
      return;
    }
    const sel = e.target.closest("select[data-edit-id]");
    if (sel) {
      sel.dispatchEvent(new Event("input", { bubbles: true }));
    }
  });

  dbIncBody?.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const el = e.target.closest("input[data-edit-id]");
    if (!el) return;
    e.preventDefault();
    const id = Number(el.dataset.editId);
    const saveBtn = el.closest("tr")?.querySelector(`[data-db-save="${id}"]`);
    saveDbRow(id, saveBtn);
  });

  dbIncBody?.addEventListener("click", async (e) => {
    const saveBtn = e.target.closest("[data-db-save]");
    if (saveBtn) {
      await saveDbRow(Number(saveBtn.dataset.dbSave), saveBtn);
      return;
    }
    const delBtn = e.target.closest("[data-db-del]");
    if (delBtn) {
      pendingDbRowDeleteId = Number(delBtn.dataset.dbDel);
      renderDbIncidentsTable();
      return;
    }
    const cancelBtn = e.target.closest("[data-db-del-cancel]");
    if (cancelBtn) {
      pendingDbRowDeleteId = null;
      renderDbIncidentsTable();
      return;
    }
    const confirmBtn = e.target.closest("[data-db-del-confirm]");
    if (confirmBtn) {
      const id = Number(confirmBtn.dataset.dbDelConfirm);
      setButtonLoading(confirmBtn, true, "Deleting...");
      try {
        const res = await fetch(`/api/incidents/${id}?delete_media=${shouldDeleteMedia()}`, {
          method: "DELETE",
        });
        if (res.ok) {
          pendingDbRowDeleteId = null;
          dbSelectedIds.delete(id);
          delete dbDirtyEdits[id];
          showToast(`Deleted incident #${id}`, "success");
          await Promise.all([loadDatabaseTab(), loadIncidents(), loadStats()]);
        } else {
          showToast("Failed to delete incident", "error");
        }
      } catch (_) {
        showToast("Network error deleting incident", "error");
      } finally {
        setButtonLoading(confirmBtn, false);
      }
    }
  });

  document.getElementById("dbOutboxBody")?.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-outbox-del]");
    if (!btn) return;
    const id = Number(btn.dataset.outboxDel);
    setButtonLoading(btn, true, "...");
    try {
      const res = await fetch(`/api/outbox/${id}`, { method: "DELETE" });
      if (res.ok) {
        showToast(`Deleted outbox entry #${id}`, "success");
        await Promise.all([loadDatabaseTab(), loadOutbox()]);
      } else {
        showToast("Failed to delete outbox entry", "error");
      }
    } catch (_) {
      showToast("Network error deleting outbox entry", "error");
    } finally {
      setButtonLoading(btn, false);
    }
  });

  // Bulk status update & bulk delete
  document.querySelectorAll("[data-bulk-status]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const ids = Array.from(dbSelectedIds);
      if (!ids.length) return;
      const status = btn.dataset.bulkStatus;
      setButtonLoading(btn, true, "Updating...");
      try {
        const res = await fetch("/api/incidents/bulk-update", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ids, status }),
        });
        if (res.ok) {
          const data = await res.json();
          showToast(`Updated ${data.updated_incidents} incident(s) to ${formatStatusBadge(status)}`, "success");
          await Promise.all([loadDatabaseTab(), loadIncidents(), loadStats()]);
        } else {
          showToast("Bulk status update failed", "error");
        }
      } catch (_) {
        showToast("Network error updating incidents", "error");
      } finally {
        setButtonLoading(btn, false);
      }
    });
  });

  document.getElementById("btnBulkDelete")?.addEventListener("click", () => {
    document.getElementById("btnBulkDelete").hidden = true;
    document.getElementById("dbBulkConfirmWrap").hidden = false;
  });

  document.getElementById("btnCancelBulkDelete")?.addEventListener("click", () => {
    document.getElementById("dbBulkConfirmWrap").hidden = true;
    document.getElementById("btnBulkDelete").hidden = false;
  });

  document.getElementById("btnConfirmBulkDelete")?.addEventListener("click", async () => {
    const ids = Array.from(dbSelectedIds);
    if (!ids.length) return;
    const btn = document.getElementById("btnConfirmBulkDelete");
    setButtonLoading(btn, true, "Deleting...");
    try {
      const res = await fetch("/api/incidents/bulk-delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids, delete_media: shouldDeleteMedia() }),
      });
      if (res.ok) {
        const data = await res.json();
        ids.forEach((id) => delete dbDirtyEdits[id]);
        dbSelectedIds.clear();
        showToast(`Deleted ${data.deleted_incidents} incident(s) and ${data.deleted_files} file(s)`, "success");
        await Promise.all([loadDatabaseTab(), loadIncidents(), loadStats()]);
      } else {
        showToast("Bulk delete failed", "error");
      }
    } catch (_) {
      showToast("Network error during bulk delete", "error");
    } finally {
      setButtonLoading(btn, false);
      document.getElementById("dbBulkConfirmWrap").hidden = true;
      document.getElementById("btnBulkDelete").hidden = false;
    }
  });

  document.getElementById("btnClearSelection")?.addEventListener("click", () => {
    dbSelectedIds.clear();
    renderDbIncidentsTable();
  });

  // Clear table confirmation bar
  document.getElementById("btnOpenClearBar")?.addEventListener("click", () => {
    const bar = document.getElementById("dbClearBar");
    const scopeSel = document.getElementById("dbClearScope");
    if (scopeSel && activeDbTable === "outbox") {
      scopeSel.value = "outbox";
    }
    if (bar) bar.hidden = false;
  });

  document.getElementById("btnCancelClearDb")?.addEventListener("click", () => {
    const bar = document.getElementById("dbClearBar");
    if (bar) bar.hidden = true;
  });

  document.getElementById("btnConfirmClearDb")?.addEventListener("click", async () => {
    const scope = document.getElementById("dbClearScope")?.value || "all";
    const btn = document.getElementById("btnConfirmClearDb");
    const payload = scope === "outbox"
      ? { target: "outbox", status_filter: "all", delete_media: shouldDeleteMedia() }
      : { target: "incidents", status_filter: scope, delete_media: shouldDeleteMedia() };

    setButtonLoading(btn, true, "Clearing...");
    try {
      const res = await fetch("/api/database/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const data = await res.json();
        dbSelectedIds.clear();
        if (payload.target === "incidents") {
          Object.keys(dbDirtyEdits).forEach((k) => delete dbDirtyEdits[k]);
        }
        document.getElementById("dbClearBar").hidden = true;
        const count = data.deleted_incidents !== undefined ? data.deleted_incidents : data.deleted_outbox;
        showToast(`Cleared ${count} record(s) from database`, "success");
        await Promise.all([loadDatabaseTab(), loadIncidents(), loadStats(), loadOutbox()]);
      } else {
        showToast("Failed to clear database records", "error");
      }
    } catch (_) {
      showToast("Network error clearing database records", "error");
    } finally {
      setButtonLoading(btn, false);
    }
  });

  /* ======================== STATS & OUTBOX ======================== */

  async function loadStats() {
    let data;
    try {
      const res = await fetch("/api/stats/weekly");
      if (!res.ok) return;
      data = await res.json();
    } catch (_) {
      return;
    }
    const s = data.summary || {};
    const total = s.total || 0;
    const pending = s.pending || 0;
    const confirmed = s.confirmed || 0;
    const falseAlarm = s.false_alarm || 0;
    const reviewed = confirmed + falseAlarm;

    document.getElementById("statTotal").textContent = total;
    document.getElementById("statPending").textContent = pending;
    document.getElementById("statConfirmed").textContent = confirmed;
    document.getElementById("statFalse").textContent = falseAlarm;

    document.getElementById("statConfirmedSub").textContent = `RM ${(confirmed * 200).toLocaleString()} enforcement logged`;
    document.getElementById("statFalseSub").textContent = reviewed > 0
      ? `${Math.round((confirmed / reviewed) * 100)}% verification precision`
      : "No reviewed alerts yet";

    document.getElementById("cntAll").textContent = total;
    document.getElementById("cntPending").textContent = pending;
    document.getElementById("cntConfirmed").textContent = confirmed;
    document.getElementById("cntFalse").textContent = falseAlarm;

    const navBadge = document.getElementById("navPendingCount");
    if (navBadge) {
      navBadge.textContent = String(pending);
      navBadge.hidden = pending <= 0;
    }
    const navDbBadge = document.getElementById("navDbCount");
    if (navDbBadge) {
      navDbBadge.textContent = String(total);
    }

    const revEl = document.getElementById("statsReviewedCount");
    const precEl = document.getElementById("statsPrecisionRate");
    if (revEl) revEl.textContent = reviewed;
    if (precEl) precEl.textContent = reviewed > 0 ? `${Math.round((confirmed / reviewed) * 100)}%` : "—";

    const tbody = document.getElementById("weeklyTableBody");
    if (!tbody) return;
    const weeks = data.weeks || [];
    if (!weeks.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="muted">No incidents recorded yet.</td></tr>';
      return;
    }
    tbody.innerHTML = weeks.map((w) => {
      const tot = Math.max(1, w.total);
      const pConf = (w.confirmed / tot) * 100;
      const pFalse = (w.false_alarm / tot) * 100;
      const pPend = (w.pending / tot) * 100;
      return `<tr>
        <td class="mono"><strong>${escapeHtml(w.week)}</strong></td>
        <td class="mono">${w.total}</td>
        <td class="mono">${w.confirmed}</td>
        <td class="mono">${w.false_alarm}</td>
        <td class="mono">${w.pending}</td>
        <td>
          <div class="bar-track" title="Confirmed ${w.confirmed}, False alarm ${w.false_alarm}, Pending ${w.pending}">
            <div class="bar-confirmed" style="width:${pConf}%"></div>
            <div class="bar-false" style="width:${pFalse}%"></div>
            <div class="bar-pending" style="width:${pPend}%"></div>
          </div>
        </td>
      </tr>`;
    }).join("");
  }

  async function loadOutbox() {
    let rows;
    try {
      const res = await fetch("/api/outbox");
      if (!res.ok) return;
      rows = await res.json();
    } catch (_) {
      return;
    }
    const tbody = document.getElementById("outboxBody");
    if (!tbody) return;
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="muted">No alerts dispatched yet.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map((r) => {
      const stClass = r.status === "sent"
        ? "badge-confirmed"
        : (r.status === "failed" ? "badge-false_alarm" : (r.status === "dry_run" ? "badge-neutral" : "badge-pending"));
      return `<tr>
        <td class="mono">#${r.incident_id}</td>
        <td>${escapeHtml(r.recipient)}</td>
        <td><span class="badge ${stClass}">${escapeHtml(r.status)}</span>${r.last_error ? ` <span class="muted">(${escapeHtml(r.last_error)})</span>` : ""}</td>
        <td class="mono">${r.attempts}</td>
      </tr>`;
    }).join("");
  }

  /* ======================== CAMERAS & LIVE MONITOR ======================== */

  async function loadCameras(showNotice = false) {
    try {
      const [camRes, sampleRes] = await Promise.all([
        fetch("/api/cameras"),
        fetch("/api/clips/samples"),
      ]);
      const data = await camRes.json();
      const sampleData = sampleRes.ok ? await sampleRes.json() : { samples: [] };
      const cameras = data.cameras || [];
      const samples = sampleData.samples || [];

      const sel = document.getElementById("cameraSelect");
      const customInput = document.getElementById("sourceInput");
      if (!sel || !customInput) return;
      const prevSelected = sel.value;

      sel.innerHTML = "";
      if (cameras.length) {
        const camGroup = document.createElement("optgroup");
        camGroup.label = "Connected Cameras";
        cameras.forEach((cam) => {
          const opt = document.createElement("option");
          opt.value = cam.id;
          let suffix = "";
          if (cam.is_virtual) suffix = " (Virtual)";
          else if (cam.id === data.recommended_source) suffix = " (Recommended)";
          opt.textContent = (cam.label || `Camera ${cam.id}`) + suffix;
          camGroup.appendChild(opt);
        });
        sel.appendChild(camGroup);
      }

      if (samples.length) {
        const byGroup = {};
        samples.forEach((s) => {
          if (!byGroup[s.group]) byGroup[s.group] = [];
          byGroup[s.group].push(s);
        });
        Object.entries(byGroup).forEach(([grpName, list]) => {
          const og = document.createElement("optgroup");
          og.label = grpName;
          list.forEach((s) => {
            const opt = document.createElement("option");
            opt.value = s.source;
            opt.textContent = s.label;
            og.appendChild(opt);
          });
          sel.appendChild(og);
        });
      }

      const customOpt = document.createElement("option");
      customOpt.value = "__custom__";
      customOpt.textContent = "Local video file path...";
      sel.appendChild(customOpt);

      const hasVal = (v) => Array.from(sel.options).some((o) => o.value === v);
      if (prevSelected && hasVal(prevSelected)) {
        sel.value = prevSelected;
      } else if (data.current_source && hasVal(data.current_source)) {
        sel.value = data.current_source;
      } else if (data.current_source && isNaN(Number(data.current_source))) {
        sel.value = "__custom__";
        customInput.value = data.current_source;
      } else if (data.recommended_source && hasVal(data.recommended_source)) {
        sel.value = data.recommended_source;
      } else if (cameras.length > 0) {
        sel.value = cameras[0].id;
      } else if (samples.length > 0) {
        sel.value = samples[0].source;
      } else {
        sel.value = "__custom__";
      }
      customInput.hidden = sel.value !== "__custom__";
      syncViewportState();
      if (showNotice) showToast(`Detected ${cameras.length} camera(s)`, "success");
    } catch (_) {
      if (showNotice) showToast("Camera scan failed", "error");
    }
  }

  document.getElementById("cameraSelect")?.addEventListener("change", (e) => {
    const customInput = document.getElementById("sourceInput");
    if (customInput) customInput.hidden = e.target.value !== "__custom__";
    syncViewportState();
  });

  document.getElementById("sourceInput")?.addEventListener("input", syncViewportState);

  document.getElementById("dashVideoUpload")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    showToast(`Uploading ${file.name}...`);
    try {
      const res = await fetch("/api/video/upload", { method: "POST", body: fd });
      if (!res.ok) {
        showToast("Video upload failed", "error");
        return;
      }
      const data = await res.json();
      await loadCameras(false);
      const sel = document.getElementById("cameraSelect");
      const customInput = document.getElementById("sourceInput");
      if (sel) {
        const hasVal = Array.from(sel.options).some((o) => o.value === data.source);
        if (hasVal) {
          sel.value = data.source;
          if (customInput) customInput.hidden = true;
        } else if (customInput) {
          sel.value = "__custom__";
          customInput.hidden = false;
          customInput.value = data.source;
        }
      }
      syncViewportState();
      showToast(`Ready: ${data.filename} — click Start monitor`, "success");
    } catch (_) {
      showToast("Network error uploading video", "error");
    } finally {
      e.target.value = "";
    }
  });

  async function startMonitor() {
    const sel = document.getElementById("cameraSelect");
    const customInput = document.getElementById("sourceInput");
    let source = sel ? sel.value : "0";
    if (source === "__custom__") {
      source = customInput?.value.trim() || "";
      if (!source) {
        showToast("Enter a video clip path or upload a file first", "error");
        return;
      }
    }
    const clahe = Boolean(document.getElementById("claheToggle")?.checked);
    const loop = Boolean(document.getElementById("loopToggle")?.checked);
    setButtonLoading(startBtn, true, "Starting...");
    try {
      const res = await fetch("/api/pipeline/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source, clahe_low_light: clahe, loop_video: loop }),
      });
      if (!res.ok) {
        showToast("Failed to start monitor", "error");
        return;
      }
      const st = await res.json();
      setStreamSrc(zoneEditor.isEditing);
      applyStatusToHeader(st);
      showToast(st.initializing ? "Starting monitor & warming up models..." : "Monitor started", "success");
    } catch (_) {
      showToast("Network error starting monitor", "error");
    } finally {
      setButtonLoading(startBtn, false);
      syncViewportState();
    }
  }

  document.getElementById("btnRefreshQueue")?.addEventListener("click", () => {
    loadIncidents();
    loadStats();
  });
  document.getElementById("btnRefreshCameras")?.addEventListener("click", () => loadCameras(true));
  startBtn?.addEventListener("click", startMonitor);
  document.getElementById("dashStandbyStartBtn")?.addEventListener("click", startMonitor);

  stopBtn?.addEventListener("click", async () => {
    setButtonLoading(stopBtn, true, "Stopping...");
    try {
      const res = await fetch("/api/pipeline/stop", { method: "POST" });
      if (!res.ok) {
        showToast("Failed to stop monitor", "error");
        return;
      }
      pipelineRunning = false;
      showToast("Monitor stopped");
    } catch (_) {
      showToast("Network error stopping monitor", "error");
    } finally {
      setButtonLoading(stopBtn, false);
      syncViewportState();
    }
  });
  recalBtn?.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/pipeline/recalibrate", { method: "POST" });
      if (!res.ok) {
        showToast("Failed to recalibrate background", "error");
        return;
      }
      const data = await res.json();
      showToast(data.message || "Recalibrating background");
    } catch (_) {
      showToast("Network error recalibrating background", "error");
    }
  });
  document.getElementById("btnRunPurge")?.addEventListener("click", async () => {
    const btn = document.getElementById("btnRunPurge");
    setButtonLoading(btn, true, "Purging...");
    try {
      const res = await fetch("/api/maintenance/purge-pdpa", { method: "POST" });
      if (!res.ok) {
        showToast("PDPA media purge failed", "error");
        return;
      }
      const data = await res.json();
      const el = document.getElementById("purgeResult");
      if (el) {
        el.textContent = `Purged ${data.purged_incidents} expired incident(s) and deleted ${data.deleted_files} media file(s).`;
        el.hidden = false;
      }
      showToast("PDPA media purge complete", "success");
      loadIncidents();
      if (activeTab === "database") loadDatabaseTab();
    } catch (_) {
      showToast("Network error running PDPA purge", "error");
    } finally {
      setButtonLoading(btn, false);
    }
  });
  document.getElementById("btnRefreshOutbox")?.addEventListener("click", loadOutbox);

  // Inline Sensing Frame Controls
  editFrameBtn?.addEventListener("click", () => zoneEditor.enterEditMode());
  document.getElementById("dashRedrawBtn")?.addEventListener("click", () => zoneEditor.startRedraw());
  document.getElementById("dashUndoBtn")?.addEventListener("click", () => zoneEditor.undoVertex());
  document.getElementById("dashResetBtn")?.addEventListener("click", () => zoneEditor.resetDefault());
  document.getElementById("dashCancelZoneBtn")?.addEventListener("click", () => zoneEditor.cancelEditMode());
  document.getElementById("dashApplyZoneBtn")?.addEventListener("click", () => zoneEditor.apply());

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && zoneEditor.isEditing) {
      zoneEditor.cancelEditMode();
    }
  });

  // Support deep hash routing (/#database, /#live, /#stats, /#incident-12)
  function applyUrlHash() {
    const h = (window.location.hash || "").toLowerCase();
    if (h === "#database") switchTab("database");
    else if (h === "#live") switchTab("live");
    else if (h === "#stats") switchTab("stats");
    else if (h.startsWith("#incident-")) switchTab("queue");
  }
  window.addEventListener("hashchange", applyUrlHash);

  // Real-time SSE sync with /camera and backend pipeline
  createSseClient(
    {
      connected: (d) => {
        if (d.pipeline) applyStatusToHeader(d.pipeline);
        if (d.polygon && !zoneEditor.isEditing) zoneEditor.setPolygon(d.polygon);
      },
      pipeline_status: (p) => applyStatusToHeader(p),
      zone_updated: (d) => {
        if (d.polygon && !zoneEditor.isEditing) {
          zoneEditor.setPolygon(d.polygon);
          showToast("Sensing frame updated");
        }
      },
      incident_created: (inc) => {
        showToast(`New incident #${inc.id}: ${inc.item_label}`, "info");
        loadIncidents();
        loadStats();
        if (activeTab === "database") loadDatabaseTab();
      },
      incident_updated: () => {
        loadIncidents();
        loadStats();
        if (activeTab === "database") loadDatabaseTab();
      },
      incident_deleted: () => {
        loadIncidents();
        loadStats();
        if (activeTab === "database") loadDatabaseTab();
      },
      outbox_updated: () => {
        loadOutbox();
        if (activeTab === "database") loadDatabaseTab();
      },
      pdpa_purged: () => {
        loadIncidents();
        if (activeTab === "database") loadDatabaseTab();
      },
    },
    {
      onConnectionChange: (state) => {
        const dot = document.getElementById("hdrDot");
        if (dot) {
          dot.dataset.state = state === "reconnecting" ? "reconnecting" : (pipelineRunning ? "live" : "idle");
        }
      },
    }
  );

  // Initial load
  loadHealth().then(() => loadCameras(false));
  loadStats();
  loadIncidents();
  applyUrlHash();
})();

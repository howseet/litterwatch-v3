/* Camera Studio (/camera) controller: inline sensing frame, pinned dock, inspector tabs & presentation mode */
(function () {
  "use strict";

  const {
    showToast,
    escapeHtml,
    formatShortTime,
    setButtonLoading,
    syncRangeFill,
    createSseClient,
  } = window.LWShared;

  const feedImg = document.getElementById("camFeedImg");
  const editFrameBtn = document.getElementById("camEditFrameBtn");
  const editBtnLabel = document.getElementById("camEditBtnLabel");
  const zoneEditBar = document.getElementById("camZoneEditBar");
  const drawerEl = document.getElementById("testingDrawer");
  const toggleDrawerBtn = document.getElementById("camToggleDrawerBtn");
  const presentationBtn = document.getElementById("camPresentationBtn");
  const exitPresBtn = document.getElementById("camExitPresentationBtn");
  const alertBanner = document.getElementById("studioAlertBanner");
  const standbyOverlay = document.getElementById("camStandbyOverlay");
  const startBtn = document.getElementById("camStartBtn");
  const recalBtn = document.getElementById("camRecalBtn");
  const stopBtn = document.getElementById("camStopBtn");
  const eventCountBadge = document.getElementById("camEventCount");

  let pipelineRunning = false;
  let activeInspectorTab = "calibration";
  let sessionEventCount = 0;
  let lastProfileErrorShown = null;

  function setStreamSrc(hideZone) {
    if (!feedImg) return;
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

    const sel = document.getElementById("camCameraSelect");
    const customInput = document.getElementById("camSourceInput");
    const standbySource = document.getElementById("camStandbySource");
    if (standbySource && sel) {
      const opt = sel.options[sel.selectedIndex];
      const name = sel.value === "__custom__"
        ? (customInput?.value.trim() || "Custom video path")
        : (opt ? opt.textContent : "Select a source");
      standbySource.textContent = `${name} — ready to start monitor or edit the floor sensing frame.`;
    }
  }

  const zoneEditor = new window.InlineZoneEditor({
    stageEl: document.getElementById("camVideoStage"),
    frameWrapEl: document.getElementById("camFrameWrap"),
    imgEl: feedImg,
    svgEl: document.getElementById("camZoneSvg"),
    defaultPolygon: window.LW_CONFIG.defaultPolygon,
    onEditModeChange: (editing) => {
      if (editFrameBtn) {
        editFrameBtn.setAttribute("aria-pressed", editing ? "true" : "false");
        editFrameBtn.classList.toggle("is-active", editing);
      }
      if (editBtnLabel) editBtnLabel.textContent = editing ? "Editing frame" : "Edit frame";
      if (zoneEditBar) zoneEditBar.hidden = !editing;
      setStreamSrc(editing);
      syncViewportState();
      setTimeout(() => zoneEditor.syncBoxSize(), 40);
    },
    onPolygonChange: (count) => {
      const badge = document.getElementById("camPointCount");
      if (badge) badge.textContent = `${count} corners`;
    },
    onSaved: () => {
      showToast("Sensing frame applied & synced", "success");
    },
    onNotice: showToast,
  });

  function switchInspectorTab(tabName) {
    activeInspectorTab = tabName;
    const isCal = tabName === "calibration";
    document.getElementById("tabBtnCalibration")?.classList.toggle("is-active", isCal);
    document.getElementById("tabBtnCalibration")?.setAttribute("aria-selected", isCal ? "true" : "false");
    document.getElementById("tabBtnEvents")?.classList.toggle("is-active", !isCal);
    document.getElementById("tabBtnEvents")?.setAttribute("aria-selected", !isCal ? "true" : "false");

    const calPanel = document.getElementById("inspectorPanelCalibration");
    const evPanel = document.getElementById("inspectorPanelEvents");
    if (calPanel) calPanel.hidden = !isCal;
    if (evPanel) evPanel.hidden = isCal;
    if (!isCal && eventCountBadge) {
      eventCountBadge.classList.remove("has-new");
    }
  }

  document.querySelectorAll("[data-inspector-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchInspectorTab(btn.dataset.inspectorTab));
  });

  function applyPipelineStatus(p) {
    if (!p) return;
    pipelineRunning = Boolean(p.running);
    const isInitializing = pipelineRunning && Boolean(p.initializing);
    const dot = document.getElementById("studioDot");
    const st = document.getElementById("studioStatusText");
    const fps = document.getElementById("studioFpsText");
    const inf = document.getElementById("studioInfText");
    const dev = document.getElementById("studioDeviceText");
    if (dot) dot.dataset.state = isInitializing ? "reconnecting" : (pipelineRunning ? "live" : "idle");
    if (st) st.textContent = isInitializing ? "Loading..." : (pipelineRunning ? "Live" : "Standby");
    if (fps) fps.textContent = `${Number(p.fps || 0).toFixed(1)} FPS`;
    if (inf) inf.textContent = `${Math.round(p.inference_ms || 0)} ms`;
    if (dev && p.device) dev.textContent = String(p.device).toUpperCase();

    const errEl = document.getElementById("camErrorBanner");
    if (errEl) {
      if (p.last_error) {
        errEl.textContent = `Source error: ${p.last_error}`;
        errEl.hidden = false;
      } else {
        errEl.hidden = true;
      }
    }
    syncViewportState();
  }

  function applyVisionToControls(v) {
    if (!v) return;
    const setVal = (id, val) => {
      const el = document.getElementById(id);
      if (el && val !== undefined && val !== null) {
        el.value = String(val);
        if (el.type === "range") syncRangeFill(el);
      }
    };
    const setCheck = (id, val) => {
      const el = document.getElementById(id);
      if (el && typeof val === "boolean") el.checked = val;
    };
    setVal("visionProfile", v.detector_profile);
    setVal("sliderConf", v.conf_threshold);
    setVal("sliderStationary", v.stationary_seconds);
    setVal("sliderHandLink", v.hand_link_ratio);
    setVal("sliderRelease", v.release_dist_ratio);
    setVal("sliderWalkAway", v.walk_away_ratio);

    document.getElementById("valConf").textContent = Number(v.conf_threshold).toFixed(2);
    document.getElementById("valStationary").textContent = `${Number(v.stationary_seconds).toFixed(1)} s`;
    document.getElementById("valHandLink").textContent = Number(v.hand_link_ratio).toFixed(2);
    document.getElementById("valRelease").textContent = Number(v.release_dist_ratio).toFixed(2);
    document.getElementById("valWalkAway").textContent = Number(v.walk_away_ratio).toFixed(2);

    setCheck("toggleWalkAway", v.require_walk_away);
    document.getElementById("walkAwayGroup").hidden = !v.require_walk_away;
    setCheck("toggleDropPatch", v.enable_small_drop_patch);
    setCheck("togglePoseSkeleton", v.show_pose_skeleton);
    setCheck("toggleDebugZones", v.show_debug_zones);
    setCheck("camClaheToggle", v.clahe_low_light);

    if (v.profile_error && v.profile_error !== lastProfileErrorShown) {
      lastProfileErrorShown = v.profile_error;
      showToast(v.profile_error, "error");
    } else if (!v.profile_error) {
      lastProfileErrorShown = null;
    }
  }

  let visionTimer = null;
  let pendingVisionPatch = {};
  function pushVisionPatch(patch) {
    Object.assign(pendingVisionPatch, patch);
    const tag = document.getElementById("visionSyncTag");
    if (tag) {
      tag.textContent = pendingVisionPatch.detector_profile === "open_vocab" ? "Loading model..." : "Saving...";
      tag.className = "badge badge-pending mono";
    }
    clearTimeout(visionTimer);
    visionTimer = setTimeout(async () => {
      const payload = pendingVisionPatch;
      pendingVisionPatch = {};
      try {
        const res = await fetch("/api/config/vision", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (res.ok) {
          const updated = await res.json();
          applyVisionToControls(updated);
          if (tag) {
            tag.textContent = "Synced";
            tag.className = "badge badge-confirmed mono";
          }
          if (payload.detector_profile) {
            const name = updated.detector_profile === "open_vocab" ? "Open Vocab (YOLOE)" : "Edge Lite (YOLO11n)";
            showToast(`Detector switched to ${name}`, "success");
          }
        } else if (tag) {
          tag.textContent = "Error";
          tag.className = "badge badge-false_alarm mono";
          showToast("Failed to update detector configuration", "error");
        }
      } catch (_) {
        if (tag) {
          tag.textContent = "Offline";
          tag.className = "badge badge-false_alarm mono";
        }
      }
    }, 140);
  }

  const sliderBindings = [
    ["sliderConf", "valConf", "conf_threshold", (v) => Number(v).toFixed(2)],
    ["sliderStationary", "valStationary", "stationary_seconds", (v) => `${Number(v).toFixed(1)} s`],
    ["sliderHandLink", "valHandLink", "hand_link_ratio", (v) => Number(v).toFixed(2)],
    ["sliderRelease", "valRelease", "release_dist_ratio", (v) => Number(v).toFixed(2)],
    ["sliderWalkAway", "valWalkAway", "walk_away_ratio", (v) => Number(v).toFixed(2)],
  ];
  sliderBindings.forEach(([inputId, labelId, cfgKey, fmt]) => {
    const el = document.getElementById(inputId);
    if (el) syncRangeFill(el);
    el?.addEventListener("input", () => {
      const val = Number(el.value);
      syncRangeFill(el);
      document.getElementById(labelId).textContent = fmt(val);
      pushVisionPatch({ [cfgKey]: val });
    });
  });

  document.getElementById("visionProfile")?.addEventListener("change", (e) => {
    pushVisionPatch({ detector_profile: e.target.value });
  });
  document.getElementById("toggleWalkAway")?.addEventListener("change", (e) => {
    document.getElementById("walkAwayGroup").hidden = !e.target.checked;
    pushVisionPatch({ require_walk_away: e.target.checked });
  });
  document.getElementById("toggleDropPatch")?.addEventListener("change", (e) => {
    pushVisionPatch({ enable_small_drop_patch: e.target.checked });
  });
  document.getElementById("togglePoseSkeleton")?.addEventListener("change", (e) => {
    pushVisionPatch({ show_pose_skeleton: e.target.checked });
  });
  document.getElementById("toggleDebugZones")?.addEventListener("change", (e) => {
    pushVisionPatch({ show_debug_zones: e.target.checked });
  });
  document.getElementById("camClaheToggle")?.addEventListener("change", (e) => {
    pushVisionPatch({ clahe_low_light: e.target.checked });
  });

  function renderQuickSamples(samples) {
    const row = document.getElementById("camQuickSamples");
    if (!row) return;
    if (!samples || !samples.length) {
      row.innerHTML = "";
      return;
    }
    const preferred = [
      "gen_pos_cloth_drop.mp4",
      "gen_pos_dumbbell_drop.mp4",
      "real_cctv_1.mp4",
    ];
    const picked = [];
    preferred.forEach((fname) => {
      const hit = samples.find((s) => s.filename === fname);
      if (hit) picked.push(hit);
    });
    samples.forEach((s) => {
      if (picked.length < 3 && !picked.includes(s)) picked.push(s);
    });

    row.innerHTML = picked.slice(0, 3).map((s) => {
      const shortName = s.label.replace(/\s*\(Positive\)|\s*\(Negative\)/gi, "");
      return `<button type="button" class="standby-chip" data-quick-source="${escapeHtml(s.source)}">${escapeHtml(shortName)}</button>`;
    }).join("");
  }

  document.getElementById("camQuickSamples")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-quick-source]");
    if (!btn) return;
    const src = btn.dataset.quickSource;
    const sel = document.getElementById("camCameraSelect");
    const customInput = document.getElementById("camSourceInput");
    if (sel) {
      const hasVal = Array.from(sel.options).some((o) => o.value === src);
      if (hasVal) {
        sel.value = src;
        if (customInput) customInput.hidden = true;
      } else if (customInput) {
        sel.value = "__custom__";
        customInput.hidden = false;
        customInput.value = src;
      }
    }
    syncViewportState();
    startStream();
  });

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

      renderQuickSamples(samples);

      const sel = document.getElementById("camCameraSelect");
      const customInput = document.getElementById("camSourceInput");
      if (!sel || !customInput) return;
      const prev = sel.value;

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
      if (prev && hasVal(prev)) sel.value = prev;
      else if (data.current_source && hasVal(data.current_source)) sel.value = data.current_source;
      else if (data.current_source && isNaN(Number(data.current_source))) {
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
      if (showNotice) showToast(`Found ${cameras.length} camera(s)`, "success");
    } catch (_) {
      if (showNotice) showToast("Camera scan failed", "error");
    }
  }

  document.getElementById("camCameraSelect")?.addEventListener("change", (e) => {
    const customInput = document.getElementById("camSourceInput");
    if (customInput) customInput.hidden = e.target.value !== "__custom__";
    syncViewportState();
  });
  document.getElementById("camSourceInput")?.addEventListener("input", syncViewportState);
  document.getElementById("camRescanBtn")?.addEventListener("click", () => loadCameras(true));

  document.getElementById("camVideoUpload")?.addEventListener("change", async (e) => {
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
      const lbl = document.getElementById("camUploadLabel");
      if (lbl) lbl.textContent = `Uploaded: ${data.filename}`;
      await loadCameras(false);
      const sel = document.getElementById("camCameraSelect");
      const customInput = document.getElementById("camSourceInput");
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
      showToast(`Uploaded ${data.filename} — click Start`, "success");
    } catch (_) {
      showToast("Network error uploading video", "error");
    } finally {
      e.target.value = "";
    }
  });

  async function startStream() {
    const sel = document.getElementById("camCameraSelect");
    const customInput = document.getElementById("camSourceInput");
    let source = sel ? sel.value : "0";
    if (source === "__custom__") {
      source = customInput?.value.trim() || "";
      if (!source) {
        showToast("Enter or upload a video clip path first", "error");
        return;
      }
    }
    const clahe = Boolean(document.getElementById("camClaheToggle")?.checked);
    const loop = Boolean(document.getElementById("camLoopToggle")?.checked);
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
      applyPipelineStatus(st);
      showToast(st.initializing ? "Starting monitor & warming up models..." : "Monitor started", "success");
    } catch (_) {
      showToast("Network error starting monitor", "error");
    } finally {
      setButtonLoading(startBtn, false);
      syncViewportState();
    }
  }

  startBtn?.addEventListener("click", startStream);
  document.getElementById("camStandbyStartBtn")?.addEventListener("click", startStream);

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
      showToast(data.message || "Background recalibration started");
    } catch (_) {
      showToast("Network error recalibrating background", "error");
    }
  });

  // Inline Sensing Frame Actions
  editFrameBtn?.addEventListener("click", () => {
    if (zoneEditor.isEditing) zoneEditor.cancelEditMode();
    else zoneEditor.enterEditMode();
  });
  document.getElementById("camRedrawBtn")?.addEventListener("click", () => zoneEditor.startRedraw());
  document.getElementById("camUndoBtn")?.addEventListener("click", () => zoneEditor.undoVertex());
  document.getElementById("camResetBtn")?.addEventListener("click", () => zoneEditor.resetDefault());
  document.getElementById("camCancelZoneBtn")?.addEventListener("click", () => zoneEditor.cancelEditMode());
  document.getElementById("camApplyZoneBtn")?.addEventListener("click", () => zoneEditor.apply());

  // Drawer & Clean Presentation Mode
  function setDrawerOpen(open) {
    if (!drawerEl || !toggleDrawerBtn) return;
    drawerEl.classList.toggle("is-collapsed", !open);
    toggleDrawerBtn.setAttribute("aria-expanded", open ? "true" : "false");
    toggleDrawerBtn.classList.toggle("is-active", open);
    setTimeout(() => zoneEditor.syncBoxSize(), 30);
  }

  function setPresentationMode(active) {
    document.body.classList.toggle("presentation-mode", active);
    if (active && zoneEditor.isEditing) {
      zoneEditor.cancelEditMode();
    }
    setTimeout(() => zoneEditor.syncBoxSize(), 30);
  }

  toggleDrawerBtn?.addEventListener("click", () => {
    const isCollapsed = drawerEl?.classList.contains("is-collapsed");
    setDrawerOpen(Boolean(isCollapsed));
  });
  presentationBtn?.addEventListener("click", () => setPresentationMode(true));
  exitPresBtn?.addEventListener("click", () => setPresentationMode(false));
  document.getElementById("camAlertDismissBtn")?.addEventListener("click", () => {
    if (alertBanner) alertBanner.hidden = true;
  });

  window.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Escape") {
      if (document.body.classList.contains("presentation-mode")) {
        setPresentationMode(false);
      } else if (zoneEditor.isEditing) {
        zoneEditor.cancelEditMode();
      }
    } else if (e.key === "p" || e.key === "P") {
      setPresentationMode(!document.body.classList.contains("presentation-mode"));
    } else if (e.key === "d" || e.key === "D") {
      if (!document.body.classList.contains("presentation-mode")) {
        setDrawerOpen(Boolean(drawerEl?.classList.contains("is-collapsed")));
      }
    } else if (e.key === "e" || e.key === "E") {
      if (!document.body.classList.contains("presentation-mode")) {
        if (zoneEditor.isEditing) zoneEditor.cancelEditMode();
        else zoneEditor.enterEditMode();
      }
    }
  });

  function pushTickerIncident(inc, markUnread = false) {
    const list = document.getElementById("camTickerList");
    if (!list) return;
    const emptyEl = list.querySelector(".ticker-empty");
    if (emptyEl) emptyEl.remove();

    const existing = list.querySelector(`.ticker-item[data-inc-id="${CSS.escape(String(inc.id))}"]`);
    if (existing) existing.remove();

    const reasonText = inc.trigger_reason === "person_footprint_drop" ? "Dropped near person" : "Held & dropped";
    const timeLabel = formatShortTime(inc.created_at) || "";
    const row = document.createElement("a");
    row.className = "ticker-item";
    row.dataset.incId = String(inc.id);
    row.href = `/#incident-${inc.id}`;
    row.innerHTML = `
      ${inc.snapshot_url ? `<img class="ticker-thumb" src="${escapeHtml(inc.snapshot_url)}" alt="Incident #${inc.id}" />` : ""}
      <div class="ticker-meta">
        <div class="ticker-title">#${inc.id} · ${escapeHtml(inc.item_label)} (${Math.round(inc.confidence * 100)}%)</div>
        <div class="ticker-sub">
          <span>${escapeHtml(reasonText)}</span>
          <span class="mono">${escapeHtml(timeLabel)}</span>
        </div>
      </div>
    `;
    list.prepend(row);
    while (list.children.length > 12) {
      list.lastElementChild?.remove();
    }
    sessionEventCount = list.querySelectorAll(".ticker-item").length;
    if (eventCountBadge) {
      eventCountBadge.textContent = String(sessionEventCount);
      if (markUnread && activeInspectorTab !== "events") {
        eventCountBadge.classList.add("has-new");
      }
    }
  }

  function showStudioAlert(inc) {
    if (!alertBanner) return;
    document.getElementById("studioAlertTitle").textContent = `Littering detected: ${inc.item_label}`;
    document.getElementById("studioAlertMeta").textContent = `#${inc.id} · ${Math.round(inc.confidence * 100)}% · Saved to queue`;
    const thumb = document.getElementById("studioAlertThumb");
    if (thumb) {
      if (inc.snapshot_url) {
        thumb.src = inc.snapshot_url;
        thumb.hidden = false;
      } else {
        thumb.hidden = true;
      }
    }
    alertBanner.hidden = false;
    clearTimeout(alertBanner._timer);
    alertBanner._timer = setTimeout(() => {
      alertBanner.hidden = true;
    }, 6500);
  }

  async function loadInitialState() {
    setStreamSrc(false);
    try {
      const [hRes, incRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/incidents?limit=6"),
      ]);
      const hData = await hRes.json();
      applyPipelineStatus(hData.pipeline);
      applyVisionToControls(hData.vision);
      if (hData.polygon && !zoneEditor.isEditing) {
        zoneEditor.setPolygon(hData.polygon);
      }
      const incList = await incRes.json();
      if (Array.isArray(incList) && incList.length > 0) {
        incList.slice(0, 6).reverse().forEach((item) => pushTickerIncident(item, false));
      }
    } catch (_) {}
    loadCameras(false);
  }

  createSseClient(
    {
      connected: (d) => {
        if (d.pipeline) applyPipelineStatus(d.pipeline);
        if (d.vision) applyVisionToControls(d.vision);
        if (d.polygon && !zoneEditor.isEditing) zoneEditor.setPolygon(d.polygon);
      },
      pipeline_status: (p) => applyPipelineStatus(p),
      zone_updated: (d) => {
        if (d.polygon && !zoneEditor.isEditing) {
          zoneEditor.setPolygon(d.polygon);
          showToast("Sensing frame synced");
        }
      },
      vision_config_updated: (v) => applyVisionToControls(v),
      incident_created: (inc) => {
        pushTickerIncident(inc, true);
        showStudioAlert(inc);
      },
      incident_deleted: (d) => {
        const list = document.getElementById("camTickerList");
        if (!list) return;
        const ids = new Set((d.ids || []).map(String));
        if (d.cleared) {
          list.innerHTML = '<div class="ticker-empty"><p class="muted">No littering alerts logged in this session yet.</p></div>';
        } else {
          list.querySelectorAll(".ticker-item").forEach((el) => {
            if (ids.has(el.dataset.incId)) el.remove();
          });
          if (!list.querySelector(".ticker-item")) {
            list.innerHTML = '<div class="ticker-empty"><p class="muted">No littering alerts logged in this session yet.</p></div>';
          }
        }
        sessionEventCount = list.querySelectorAll(".ticker-item").length;
        if (eventCountBadge) eventCountBadge.textContent = String(sessionEventCount);
      },
    },
    {
      onConnectionChange: (state) => {
        const dot = document.getElementById("studioDot");
        if (dot) {
          dot.dataset.state = state === "reconnecting" ? "reconnecting" : (pipelineRunning ? "live" : "idle");
        }
      },
    }
  );

  loadInitialState();
})();

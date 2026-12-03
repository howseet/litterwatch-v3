/* Shared SSE client, time/size formatting, range fill, & toast utilities */
(function () {
  "use strict";

  const _dtFull = new Intl.DateTimeFormat(undefined, {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });

  const _dtShortTime = new Intl.DateTimeFormat(undefined, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

  function showToast(msg, variant = "info") {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.className = `toast toast-${variant}`;
    el.hidden = false;
    clearTimeout(el._hideTimer);
    el._hideTimer = setTimeout(() => {
      el.hidden = true;
    }, 3200);
  }

  function escapeHtml(str) {
    return String(str || "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[ch]));
  }

  function formatTimestamp(iso) {
    if (!iso) return "";
    try {
      const normalized = /[zZ]|[+-]\d{2}:?\d{2}$/.test(iso) ? iso : `${iso}Z`;
      const d = new Date(normalized);
      if (Number.isNaN(d.getTime())) return iso;
      return _dtFull.format(d);
    } catch (_) {
      return iso;
    }
  }

  function formatShortTime(iso) {
    if (!iso) return "";
    try {
      const normalized = /[zZ]|[+-]\d{2}:?\d{2}$/.test(iso) ? iso : `${iso}Z`;
      const d = new Date(normalized);
      if (Number.isNaN(d.getTime())) return iso;
      return _dtShortTime.format(d);
    } catch (_) {
      return iso;
    }
  }

  function formatBytes(bytes) {
    const n = Number(bytes || 0);
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setButtonLoading(btn, loading, busyText) {
    if (!btn) return;
    if (loading) {
      if (btn.dataset.origHtml === undefined) {
        btn.dataset.origHtml = btn.innerHTML;
      }
      btn.disabled = true;
      btn.classList.add("is-loading");
      if (busyText) btn.textContent = busyText;
    } else {
      btn.classList.remove("is-loading");
      btn.disabled = false;
      if (btn.dataset.origHtml !== undefined) {
        btn.innerHTML = btn.dataset.origHtml;
        delete btn.dataset.origHtml;
      }
    }
  }

  function syncRangeFill(inputEl) {
    if (!inputEl) return;
    const min = Number(inputEl.min || 0);
    const max = Number(inputEl.max || 100);
    const val = Number(inputEl.value || 0);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    inputEl.style.setProperty("--range-pct", `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`);
  }

  function createSseClient(handlers, opts = {}) {
    let source = null;
    let closed = false;
    let lastSeq = null;
    let reconnectTimer = null;
    const onConn = typeof opts.onConnectionChange === "function" ? opts.onConnectionChange : null;

    function connect() {
      if (closed) return;
      const url = lastSeq !== null ? `/api/events?last_seq=${encodeURIComponent(lastSeq)}` : "/api/events";
      source = new EventSource(url);

      source.addEventListener("open", () => {
        if (onConn) onConn("live");
      });

      const bind = (eventName) => {
        source.addEventListener(eventName, (ev) => {
          if (ev.lastEventId) {
            const parsedSeq = Number(ev.lastEventId);
            if (Number.isFinite(parsedSeq)) lastSeq = parsedSeq;
          }
          if (eventName === "connected" && onConn) onConn("live");
          const fn = handlers[eventName];
          try {
            const payload = JSON.parse(ev.data || "{}");
            if (eventName === "connected" && typeof payload.seq === "number") {
              lastSeq = payload.seq;
            }
            if (fn) fn(payload);
          } catch (err) {
            console.warn("Failed to parse SSE payload for", eventName, err);
          }
        });
      };

      [
        "connected",
        "pipeline_status",
        "zone_updated",
        "vision_config_updated",
        "incident_created",
        "incident_updated",
        "incident_deleted",
        "outbox_updated",
        "pdpa_purged",
      ].forEach(bind);

      source.onerror = () => {
        if (onConn) onConn("reconnecting");
        if (source) {
          source.close();
          source = null;
        }
        if (!closed) {
          clearTimeout(reconnectTimer);
          reconnectTimer = setTimeout(connect, 2500);
        }
      };
    }

    connect();
    return {
      close() {
        closed = true;
        clearTimeout(reconnectTimer);
        if (source) source.close();
      },
    };
  }

  window.LWShared = {
    showToast,
    escapeHtml,
    formatTimestamp,
    formatShortTime,
    formatBytes,
    setButtonLoading,
    syncRangeFill,
    createSseClient,
  };
})();

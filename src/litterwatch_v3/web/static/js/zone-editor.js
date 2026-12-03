/* Reusable direct-on-video SVG sensing frame editor (hardened pointer lifecycle) */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  class InlineZoneEditor {
    constructor(opts) {
      this.stageEl = opts.stageEl;
      this.frameWrapEl = opts.frameWrapEl;
      this.imgEl = opts.imgEl;
      this.svgEl = opts.svgEl;
      this.defaultPolygon = opts.defaultPolygon || [[0.15, 0.45], [0.85, 0.45], [0.85, 0.92], [0.15, 0.92]];
      this.onEditModeChange = opts.onEditModeChange || function () {};
      this.onPolygonChange = opts.onPolygonChange || function () {};
      this.onSaved = opts.onSaved || function () {};
      this.onNotice = opts.onNotice || function () {};

      this.polygon = this.defaultPolygon.map((p) => [...p]);
      this.backupPolygon = null;
      this.isEditing = false;
      this.isRedrawing = false;
      this.dragIndex = -1;
      this.activePointerId = null;
      this.cursorNorm = null;
      this._viewW = 960;
      this._viewH = 540;

      this._bindResize();
      this._bindPointer();
      this.syncBoxSize();
    }

    _notifyCount() {
      this.onPolygonChange(this.polygon.length);
    }

    _bindResize() {
      const update = () => this.syncBoxSize();
      if (typeof ResizeObserver !== "undefined" && this.stageEl) {
        this._ro = new ResizeObserver(update);
        this._ro.observe(this.stageEl);
      }
      window.addEventListener("resize", update);
      if (this.imgEl) {
        this.imgEl.addEventListener("load", update);
      }
      this._aspectInterval = setInterval(() => {
        if (this.imgEl && this.imgEl.naturalWidth > 0) {
          const ratio = this.imgEl.naturalWidth / this.imgEl.naturalHeight;
          if (Math.abs((this._lastRatio || 0) - ratio) > 0.01) {
            this.syncBoxSize();
          }
        }
      }, 600);
    }

    syncBoxSize() {
      if (!this.stageEl || !this.frameWrapEl) return;
      const styles = getComputedStyle(this.stageEl);
      const padX = parseFloat(styles.paddingLeft || "0") + parseFloat(styles.paddingRight || "0");
      const padY = parseFloat(styles.paddingTop || "0") + parseFloat(styles.paddingBottom || "0");
      const availW = Math.max(240, this.stageEl.clientWidth - padX);
      const availH = Math.max(180, this.stageEl.clientHeight - padY);

      let ratio = 16 / 9;
      if (this.imgEl && this.imgEl.naturalWidth > 0 && this.imgEl.naturalHeight > 0) {
        ratio = this.imgEl.naturalWidth / this.imgEl.naturalHeight;
      }
      this._lastRatio = ratio;

      let fitW = availW;
      let fitH = fitW / ratio;
      if (fitH > availH) {
        fitH = availH;
        fitW = fitH * ratio;
      }
      const wPx = Math.max(240, Math.floor(fitW));
      const hPx = Math.max(135, Math.floor(fitH));
      this.frameWrapEl.style.width = `${wPx}px`;
      this.frameWrapEl.style.height = `${hPx}px`;

      this._viewW = wPx;
      this._viewH = hPx;
      if (this.svgEl) {
        this.svgEl.setAttribute("viewBox", `0 0 ${wPx} ${hPx}`);
        if (this.isEditing) {
          this.render();
        }
      }
    }

    _normPointFromEvent(e) {
      const rect = this.svgEl.getBoundingClientRect();
      if (!rect.width || !rect.height) return [0.5, 0.5];
      const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      return [Number(x.toFixed(4)), Number(y.toFixed(4))];
    }

    _clearDrag() {
      if (this.activePointerId !== null) {
        try {
          if (this.svgEl.hasPointerCapture(this.activePointerId)) {
            this.svgEl.releasePointerCapture(this.activePointerId);
          }
        } catch (_) {}
      }
      const hadDrag = this.dragIndex >= 0;
      this.dragIndex = -1;
      this.activePointerId = null;
      if (hadDrag && this.isEditing) {
        this.render();
      }
    }

    _bindPointer() {
      this.svgEl.addEventListener("pointerdown", (e) => {
        if (!this.isEditing) return;
        if (this.activePointerId !== null) return;
        const target = e.target;

        if (this.isRedrawing) {
          if (e.button !== 0) return;
          const pt = this._normPointFromEvent(e);
          if (this.polygon.length >= 3) {
            const first = this.polygon[0];
            const dist = Math.hypot(pt[0] - first[0], pt[1] - first[1]);
            if (dist < 0.035) {
              this.isRedrawing = false;
              this.cursorNorm = null;
              this.render();
              this._notifyCount();
              return;
            }
          }
          this.polygon.push(pt);
          this.render();
          this._notifyCount();
          return;
        }

        if (target && target.dataset && target.dataset.handleIdx !== undefined) {
          const idx = Number(target.dataset.handleIdx);
          if (e.button === 2 || e.shiftKey) {
            e.preventDefault();
            this.removeVertex(idx);
            return;
          }
          this.dragIndex = idx;
          this.activePointerId = e.pointerId;
          try {
            this.svgEl.setPointerCapture(e.pointerId);
          } catch (_) {}
          this.render();
          return;
        }

        if (target && target.dataset && target.dataset.edgeIdx !== undefined) {
          if (e.button !== 0) return;
          const edgeIdx = Number(target.dataset.edgeIdx);
          const pt = this._normPointFromEvent(e);
          this.polygon.splice(edgeIdx + 1, 0, pt);
          this.dragIndex = edgeIdx + 1;
          this.activePointerId = e.pointerId;
          try {
            this.svgEl.setPointerCapture(e.pointerId);
          } catch (_) {}
          this.render();
          this._notifyCount();
        }
      });

      this.svgEl.addEventListener("pointermove", (e) => {
        if (!this.isEditing) return;
        const pt = this._normPointFromEvent(e);
        if (this.isRedrawing) {
          this.cursorNorm = pt;
          this.render();
          return;
        }
        if (this.activePointerId !== null && e.pointerId !== this.activePointerId) return;
        if (this.dragIndex >= 0 && this.dragIndex < this.polygon.length) {
          this.polygon[this.dragIndex] = pt;
          this.render();
        }
      });

      const onEndPointer = (e) => {
        if (this.activePointerId !== null && e.pointerId !== undefined && e.pointerId !== this.activePointerId) {
          return;
        }
        this._clearDrag();
      };

      this.svgEl.addEventListener("pointerup", onEndPointer);
      this.svgEl.addEventListener("pointercancel", onEndPointer);
      this.svgEl.addEventListener("lostpointercapture", onEndPointer);
      window.addEventListener("blur", () => this._clearDrag());
      this.svgEl.addEventListener("contextmenu", (e) => {
        if (this.isEditing) e.preventDefault();
      });
    }

    setPolygon(poly) {
      if (!Array.isArray(poly) || poly.length < 3) return;
      this.polygon = poly.map((p) => [Number(p[0]), Number(p[1])]);
      this._notifyCount();
      if (this.isEditing) {
        this.render();
      }
    }

    enterEditMode() {
      if (this.isEditing) return;
      this.backupPolygon = this.polygon.map((p) => [...p]);
      this.isEditing = true;
      this.isRedrawing = false;
      this._clearDrag();
      this.svgEl.classList.add("is-editing");
      this.onEditModeChange(true);
      this.syncBoxSize();
      this.render();
      this._notifyCount();
    }

    cancelEditMode() {
      if (!this.isEditing) return;
      if (this.backupPolygon) {
        this.polygon = this.backupPolygon.map((p) => [...p]);
      }
      this.backupPolygon = null;
      this.isEditing = false;
      this.isRedrawing = false;
      this._clearDrag();
      this.cursorNorm = null;
      this.svgEl.classList.remove("is-editing");
      this.svgEl.innerHTML = "";
      this.onEditModeChange(false);
      this._notifyCount();
    }

    startRedraw() {
      if (!this.isEditing) this.enterEditMode();
      this.polygon = [];
      this.isRedrawing = true;
      this._clearDrag();
      this.cursorNorm = null;
      this.render();
      this._notifyCount();
      this.onNotice("Click floor corners directly on video, then click the first point or Apply frame");
    }

    undoVertex() {
      if (!this.isEditing) return;
      if (this.isRedrawing && this.polygon.length > 0) {
        this.polygon.pop();
        this.render();
        this._notifyCount();
      } else if (this.polygon.length > 3) {
        this.polygon.pop();
        this.render();
        this._notifyCount();
      } else {
        this.onNotice("A sensing frame requires at least 3 corners", "error");
      }
    }

    removeVertex(idx) {
      if (this.polygon.length <= 3) {
        this.onNotice("A sensing frame requires at least 3 corners", "error");
        return;
      }
      this.polygon.splice(idx, 1);
      this._clearDrag();
      this.render();
      this._notifyCount();
    }

    resetDefault() {
      if (!this.isEditing) this.enterEditMode();
      this.isRedrawing = false;
      this.cursorNorm = null;
      this._clearDrag();
      this.polygon = this.defaultPolygon.map((p) => [...p]);
      this.render();
      this._notifyCount();
    }

    async apply() {
      if (this.polygon.length < 3) {
        this.onNotice("Place at least 3 corners before applying the sensing frame", "error");
        return false;
      }
      let res;
      try {
        res = await fetch("/api/config/zone", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ polygon: this.polygon }),
        });
      } catch (_) {
        this.onNotice("Network error saving sensing frame coordinates", "error");
        return false;
      }
      if (!res.ok) {
        this.onNotice("Failed to save sensing frame coordinates", "error");
        return false;
      }
      const data = await res.json();
      this.polygon = (data.polygon || this.polygon).map((p) => [...p]);
      this.backupPolygon = null;
      this.isEditing = false;
      this.isRedrawing = false;
      this._clearDrag();
      this.cursorNorm = null;
      this.svgEl.classList.remove("is-editing");
      this.svgEl.innerHTML = "";
      this.onEditModeChange(false);
      this._notifyCount();
      this.onSaved(this.polygon);
      return true;
    }

    render() {
      if (!this.isEditing) {
        this.svgEl.innerHTML = "";
        return;
      }
      const vw = Math.max(240, this._viewW || 960);
      const vh = Math.max(135, this._viewH || 540);
      this.svgEl.innerHTML = "";
      const pts = this.polygon.map((p) => [p[0] * vw, p[1] * vh]);

      if (pts.length >= 2) {
        if (!this.isRedrawing && pts.length >= 3) {
          const poly = document.createElementNS(SVG_NS, "polygon");
          poly.setAttribute("class", "zone-poly");
          poly.setAttribute("points", pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "));
          this.svgEl.appendChild(poly);
        } else {
          const pl = document.createElementNS(SVG_NS, "polyline");
          pl.setAttribute("class", "zone-poly");
          pl.setAttribute("fill", "none");
          pl.setAttribute("points", pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "));
          this.svgEl.appendChild(pl);
        }
      }

      if (this.isRedrawing && pts.length >= 1 && this.cursorNorm) {
        const last = pts[pts.length - 1];
        const rub = document.createElementNS(SVG_NS, "line");
        rub.setAttribute("class", "zone-rubber");
        rub.setAttribute("x1", last[0].toFixed(1));
        rub.setAttribute("y1", last[1].toFixed(1));
        rub.setAttribute("x2", (this.cursorNorm[0] * vw).toFixed(1));
        rub.setAttribute("y2", (this.cursorNorm[1] * vh).toFixed(1));
        this.svgEl.appendChild(rub);
      }

      if (!this.isRedrawing && pts.length >= 3) {
        for (let i = 0; i < pts.length; i += 1) {
          const a = pts[i];
          const b = pts[(i + 1) % pts.length];
          const mx = (a[0] + b[0]) * 0.5;
          const my = (a[1] + b[1]) * 0.5;

          const hit = document.createElementNS(SVG_NS, "line");
          hit.setAttribute("class", "zone-edge-hit");
          hit.setAttribute("x1", a[0].toFixed(1));
          hit.setAttribute("y1", a[1].toFixed(1));
          hit.setAttribute("x2", b[0].toFixed(1));
          hit.setAttribute("y2", b[1].toFixed(1));
          hit.dataset.edgeIdx = String(i);
          this.svgEl.appendChild(hit);

          const mid = document.createElementNS(SVG_NS, "circle");
          mid.setAttribute("class", "zone-midpoint");
          mid.setAttribute("cx", mx.toFixed(1));
          mid.setAttribute("cy", my.toFixed(1));
          mid.setAttribute("r", "9");
          mid.dataset.edgeIdx = String(i);
          this.svgEl.appendChild(mid);

          const plus = document.createElementNS(SVG_NS, "text");
          plus.setAttribute("class", "zone-midpoint-plus");
          plus.setAttribute("x", mx.toFixed(1));
          plus.setAttribute("y", my.toFixed(1));
          plus.textContent = "+";
          this.svgEl.appendChild(plus);
        }
      }

      pts.forEach(([x, y], idx) => {
        const isDragging = idx === this.dragIndex;
        const c = document.createElementNS(SVG_NS, "circle");
        c.setAttribute("class", isDragging ? "zone-handle is-dragging" : "zone-handle");
        c.setAttribute("cx", x.toFixed(1));
        c.setAttribute("cy", y.toFixed(1));
        c.setAttribute("r", isDragging ? "10" : "9");
        c.dataset.handleIdx = String(idx);
        this.svgEl.appendChild(c);

        const lbl = document.createElementNS(SVG_NS, "text");
        lbl.setAttribute("class", "zone-handle-label");
        lbl.setAttribute("x", Math.min(vw - 18, x + 12).toFixed(1));
        lbl.setAttribute("y", Math.max(18, y - 9).toFixed(1));
        lbl.textContent = String(idx + 1);
        this.svgEl.appendChild(lbl);

        if (isDragging && this.polygon[idx]) {
          const np = this.polygon[idx];
          const pillW = 92;
          const pillH = 22;
          const px = Math.min(vw - pillW - 8, Math.max(8, x - pillW * 0.5));
          const py = y > 44 ? y - 34 : y + 14;
          const rect = document.createElementNS(SVG_NS, "rect");
          rect.setAttribute("class", "zone-coord-pill");
          rect.setAttribute("x", px.toFixed(1));
          rect.setAttribute("y", py.toFixed(1));
          rect.setAttribute("width", String(pillW));
          rect.setAttribute("height", String(pillH));
          rect.setAttribute("rx", "4");
          this.svgEl.appendChild(rect);

          const coord = document.createElementNS(SVG_NS, "text");
          coord.setAttribute("class", "zone-coord-text");
          coord.setAttribute("x", (px + 8).toFixed(1));
          coord.setAttribute("y", (py + 14.5).toFixed(1));
          coord.textContent = `#${idx + 1} ${Math.round(np[0] * 100)}%,${Math.round(np[1] * 100)}%`;
          this.svgEl.appendChild(coord);
        }
      });
    }
  }

  window.InlineZoneEditor = InlineZoneEditor;
})();

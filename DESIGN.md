# LitterWatch V3 — Design System (`DESIGN.md`)

## Visual Mode & Architecture
- **Mode:** Impeccable **Operate Mode** (precision, clarity, zero decorative slop).
- **Stack:** Zero-build modular HTML/CSS/JS served directly by FastAPI (`/static/css/*.css`, `/static/js/*.js`) so the interface deploys identically on laptops and Raspberry Pi without Node.js.
- **Adaptive Dual-Tone System:**
  - **Full JMB Dashboard & Database Manager (`/`) — `data-theme="daylight"`:** Warm stone ground (`#F6F6F3`), secondary chrome (`#ECECE7`), crisp white panels (`#FFFFFF`), `1px` hairlines (`#E0E0DA`), near-black ink (`#131614`), muted label ink (`#4D544F`).
  - **Camera Studio (`/camera`) — `data-theme="studio"`:** Optical dark ground (`#0B0E12`), matte chrome (`#10151C`), surface (`#141A22`), elevated surface (`#202936`), `1px` hairlines (`#252F3D`), crisp light ink (`#EEF2F6`), muted slate (`#98A5B8`).

## Semantic Status Tokens
- **Confirmed / Active Monitor:** Forest Emerald (`#166534` button fill / `#16A34A` & `#22C55E` live dots).
- **Litter Alert / False Alarm / Delete:** Signal Crimson (`#B91C1C` fill / soft crimson `--danger-soft` destructive actions / `#EF4444` alert HUD).
- **Pending / Dirty Row / Stationary Countdown:** Ochre Amber (`#854D0E` on `#FEF6DB` in daylight; `#FBBF24` on `#291F0F` in studio).
- **Zero violet/lavender** anywhere in the system.

## Typography
- **UI & Headings:** `system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif` on a fixed `rem` scale (`13px` minimum floor, `14px` dense UI, `15px` body, `18px` section heads, `24px` page headings).
- **Telemetry, Paths & Identifiers:** `ui-monospace, "Cascadia Mono", "SFMono-Regular", Consolas, monospace` with `font-variant-numeric: tabular-nums` for FPS, inference latency, confidence percentages, database paths, timestamps, shortcut keycaps, and ISO weeks.
- **Sentence case** across all headings, tabs, buttons, and table headers.

## Component Conventions
- **Web Database Manager (`#tab-database`):** Copyable monospace path strip, segmented table switcher (`incidents` / `alert_outbox`), inline spreadsheet cell inputs (`.db-cell-input`, `.db-cell-select`) with amber dirty-row highlight (`tr.is-dirty`), contextual multi-row batch action bar (`.db-bulk-bar`), and modal-free inline 2-step delete confirmations.
- **Direct-on-Video SVG Sensing Frame (`zone-editor.js`):** `<svg class="zone-overlay">` synchronized 1:1 to `.live-feed-img` pixels via `ResizeObserver`, pointer-locked per `pointerId`.
- **Studio Inspector Drawer (`/camera`):** Pinned Source & Transport dock above segmented `Calibration` and `Events` tabs, using custom pill toggle switches (`.switch-input`), filled range tracks (`.range-slider`), and collapsible advanced geometry controls.

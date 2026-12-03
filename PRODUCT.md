# LitterWatch V3 — Product Brief

## Purpose
LitterWatch V3 is an edge-portable, privacy-preserving littering monitoring, database management, and JMB review system built for the Desa Mentari Community Service project (Sunway University MPU, FET Tutorial 6 Group 2). It runs on standard laptops for classroom/community demos and exports cleanly to lightweight edge computers such as Raspberry Pi 4/5.

## Surfaces & Modes
All surfaces run on one unified FastAPI backend and stay synchronized in real time over Server-Sent Events (`/api/events`).

1. **Full JMB Operations Dashboard & Web Database Manager (`/`) — Operate Mode (Swiss Daylight)**
   - **Audience:** JMB facility staff and project evaluators reviewing incidents and managing database records.
   - **Jobs:** Inspect 10-second pre/post-roll evidence clips, mark incidents Confirmed (RM200 JMB) or False alarm, delete individual test alerts, inspect/edit/bulk-delete/export/backup the full SQLite database in `/#database` (with optional disk media cleanup), configure the live sensing frame directly over the camera feed, track weekly statistics, and trigger PDPA 14-day media purges.
2. **Camera Studio (`/camera`) — Operate / Demo Mode (Matte Dark Optical Studio)**
   - **Audience:** Project team testing webcam/video clips and presenting live demos.
   - **Jobs:** Full-bleed live camera feed with direct-on-video sensing-frame editing, a collapsible Inspector Drawer (pinned source/transport dock, clip upload, live hold-to-drop vision sliders, pose/debug overlay toggles, instant session event ticker), and a 1-click Clean Presentation Mode that hides controls during live demonstrations.

## Core Vision Principle
Strict **person-originated hold-to-drop** detection: an item can only trigger a littering alert if it was first held or located directly within a tracked person's hand/wrist or body footprint, then released inside the sensing frame and left stationary. Distant background objects (e.g., wall-mounted fire extinguishers) and unassociated lighting shifts are permanently ignored.

## Constraints
- Zero Node.js/build-step runtime dependency; served directly by FastAPI static assets.
- PDPA 2010 privacy by design: RAM-only pre/post-roll ring buffer, 14-day automatic media expiry, and media-synced record deletion.
- Self-contained V3 repository with zero runtime dependency on earlier LitterWatch V1/V2 prototypes.

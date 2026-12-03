"""Email alert service with cooldown, offline SQLite retry queue, and dry-run outbox."""

from __future__ import annotations

import json
import smtplib
import time
from email.message import EmailMessage
from html import escape
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from litterwatch_v3.config import AlertConfig
from litterwatch_v3.models import AlertOutbox, Incident, utc_now


def format_trigger_reason(reason: str) -> str:
    """Return human-readable trigger reason label."""
    if reason == "held_and_dropped":
        return "Held & dropped"
    if reason == "person_footprint_drop":
        return "Dropped near person"
    return reason.replace("_", " ").capitalize()


class AlertService:
    """Sends SMTP alerts to management or writes dry-run artifacts offline."""

    def __init__(self, config: AlertConfig, project_root: Path) -> None:
        self.config = config
        self.project_root = project_root
        self.outbox_dir = self._resolve(config.outbox_dir)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self._last_sent_monotonic: Optional[float] = None

    def _resolve(self, raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (self.project_root / p).resolve()

    def reset_cooldown(self) -> None:
        self._last_sent_monotonic = None

    def _is_in_cooldown(self) -> bool:
        if self._last_sent_monotonic is None or self.config.cooldown_seconds <= 0:
            return False
        return (time.monotonic() - self._last_sent_monotonic) < self.config.cooldown_seconds

    def _build_email_content(self, incident: Incident) -> tuple[str, str, str]:
        ts_str = incident.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")
        review_link = f"{self.config.dashboard_base_url.rstrip('/')}/#incident-{incident.id}"
        subject = (
            f"[LitterWatch V3] Suspected Littering at {incident.location_name}: "
            f"{incident.item_label}"
        )
        reason_label = format_trigger_reason(incident.trigger_reason)
        html_body = f"""<!DOCTYPE html>
<html>
<body style="font-family: Arial, sans-serif; color: #141615; line-height: 1.5;">
  <h2 style="color: #b91c1c;">LitterWatch Incident Alert #{incident.id}</h2>
  <p>A person-originated littering event has been flagged for human review before any JMB RM200 enforcement action.</p>
  <table style="border-collapse: collapse; margin: 12px 0;">
    <tr><td style="padding: 4px 12px 4px 0;"><strong>Location:</strong></td><td>{escape(incident.location_name)}</td></tr>
    <tr><td style="padding: 4px 12px 4px 0;"><strong>Detected Item:</strong></td><td>{escape(incident.item_label)} ({incident.confidence:.0%} confidence)</td></tr>
    <tr><td style="padding: 4px 12px 4px 0;"><strong>Trigger Rule:</strong></td><td>{escape(reason_label)}</td></tr>
    <tr><td style="padding: 4px 12px 4px 0;"><strong>Timestamp:</strong></td><td>{escape(ts_str)}</td></tr>
  </table>
  <p>
    <a href="{escape(review_link)}"
       style="display:inline-block;padding:10px 16px;background:#166534;color:#ffffff;text-decoration:none;border-radius:6px;font-weight:bold;">
       Open Incident in Review Dashboard
    </a>
  </p>
  <p style="font-size: 12px; color: #535a55;">
    PDPA Notice: Evidence clips are retained for 14 days and auto-deleted unless archived by JMB management.
  </p>
</body>
</html>"""
        text_body = (
            f"LitterWatch V3 Incident Alert #{incident.id}\n"
            f"Location: {incident.location_name}\n"
            f"Item: {incident.item_label} ({incident.confidence:.0%})\n"
            f"Rule: {reason_label}\n"
            f"Time: {ts_str}\n"
            f"Review link: {review_link}\n"
        )
        return subject, html_body, text_body

    def _deliver_smtp(
        self,
        recipient: str,
        subject: str,
        html_body: str,
        text_body: str,
        snapshot_abs_path: Optional[Path],
    ) -> None:
        if not self.config.smtp_user or not self.config.smtp_password:
            raise ValueError("SMTP credentials (smtp_user / smtp_password) are not configured")
        if not recipient:
            raise ValueError("Recipient email (smtp_to) is not configured")

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.config.smtp_from or self.config.smtp_user
        msg["To"] = recipient
        msg.set_content(text_body)
        msg.add_alternative(html_body, subtype="html")

        if snapshot_abs_path is not None and snapshot_abs_path.exists():
            img_bytes = snapshot_abs_path.read_bytes()
            msg.add_attachment(
                img_bytes,
                maintype="image",
                subtype="jpeg",
                filename=snapshot_abs_path.name,
            )

        with smtplib.SMTP(self.config.smtp_host, self.config.smtp_port, timeout=15) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(self.config.smtp_user, self.config.smtp_password)
            server.send_message(msg)

    def _write_dry_run_files(
        self,
        incident_id: int,
        recipient: str,
        subject: str,
        html_body: str,
        snapshot_path: Optional[str],
    ) -> Path:
        stamp = utc_now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{stamp}_incident_{incident_id}"
        html_path = self.outbox_dir / f"{base_name}.html"
        meta_path = self.outbox_dir / f"{base_name}.json"

        html_path.write_text(html_body, encoding="utf-8")
        meta = {
            "incident_id": incident_id,
            "recipient": recipient or "(dry-run-no-recipient)",
            "subject": subject,
            "snapshot_path": snapshot_path,
            "dashboard_base_url": self.config.dashboard_base_url,
            "written_at": utc_now().isoformat(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return html_path

    def send_incident_alert(
        self,
        incident: Incident,
        session: Session,
        enforce_cooldown: bool = True,
    ) -> str:
        """Dispatch alert (or save to dry-run outbox / retry queue on failure)."""
        if enforce_cooldown and self._is_in_cooldown():
            incident.alert_status = "cooldown_skipped"
            session.commit()
            return "cooldown_skipped"

        recipient = self.config.smtp_to or self.config.smtp_user or ""
        subject, html_body, text_body = self._build_email_content(incident)
        snapshot_abs = self._resolve(incident.snapshot_path) if incident.snapshot_path else None

        if self.config.dry_run:
            self._write_dry_run_files(
                incident.id,
                recipient,
                subject,
                html_body,
                incident.snapshot_path,
            )
            entry = AlertOutbox(
                incident_id=incident.id,
                recipient=recipient or "dry-run@local",
                subject=subject,
                body_html=html_body,
                snapshot_path=incident.snapshot_path,
                status="dry_run",
                attempts=1,
                sent_at=utc_now(),
            )
            session.add(entry)
            incident.alert_status = "dry_run"
            session.commit()
            self._last_sent_monotonic = time.monotonic()
            return "dry_run"

        entry = AlertOutbox(
            incident_id=incident.id,
            recipient=recipient,
            subject=subject,
            body_html=html_body,
            snapshot_path=incident.snapshot_path,
            status="queued",
            attempts=0,
        )
        session.add(entry)
        session.commit()

        try:
            entry.attempts += 1
            self._deliver_smtp(recipient, subject, html_body, text_body, snapshot_abs)
            entry.status = "sent"
            entry.sent_at = utc_now()
            entry.last_error = None
            incident.alert_status = "sent"
            session.commit()
            self._last_sent_monotonic = time.monotonic()
            return "sent"
        except Exception as exc:
            entry.status = "queued"
            entry.last_error = str(exc)
            incident.alert_status = "failed"
            session.commit()
            return "queued"

    def retry_queued_alerts(self, session: Session) -> dict[str, int]:
        """Retry any queued alerts after network/SMTP recovery."""
        queued = (
            session.query(AlertOutbox)
            .filter(AlertOutbox.status == "queued")
            .order_by(AlertOutbox.created_at.asc())
            .all()
        )
        attempted = 0
        sent = 0
        still_queued = 0

        for entry in queued:
            attempted += 1
            inc = session.get(Incident, entry.incident_id)
            if self.config.dry_run:
                self._write_dry_run_files(
                    entry.incident_id,
                    entry.recipient,
                    entry.subject,
                    entry.body_html,
                    entry.snapshot_path,
                )
                entry.status = "dry_run"
                entry.attempts += 1
                entry.sent_at = utc_now()
                entry.last_error = None
                if inc is not None:
                    inc.alert_status = "dry_run"
                sent += 1
                continue

            snapshot_abs = self._resolve(entry.snapshot_path) if entry.snapshot_path else None
            text_body = f"{entry.subject}\nReview at: {self.config.dashboard_base_url}"
            try:
                entry.attempts += 1
                self._deliver_smtp(
                    entry.recipient,
                    entry.subject,
                    entry.body_html,
                    text_body,
                    snapshot_abs,
                )
                entry.status = "sent"
                entry.sent_at = utc_now()
                entry.last_error = None
                if inc is not None:
                    inc.alert_status = "sent"
                sent += 1
            except Exception as exc:
                entry.last_error = str(exc)
                still_queued += 1

        if attempted:
            session.commit()
        return {"attempted": attempted, "sent": sent, "still_queued": still_queued}

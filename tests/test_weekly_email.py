"""Regression coverage for observed signals, date boundaries and repeat mail delivery."""

import json
import smtplib
import sys
import unittest
from contextlib import redirect_stdout
from datetime import date, datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import email_sender
import weekly_report as weekly
from dashboard_history import archive


class WeeklyEmailTests(unittest.TestCase):
    def test_import_and_weekly_preview(self):
        # Historical observations and a current forecast coexist in the same Plotly chart.
        template = """<div>1 activos · 7 días · 1 anclas históricas · generado @STAMP</div>
<div class="notice"><ul><li>MISS: no model</li></ul></div><section class="grid">
<article class="card"><h2>TEST</h2><span class="negative">-3.00%</span>
<div class="signal venta"><strong>@SIGNAL</strong><span>0 compra / 3 venta</span>
<small>Triggers: Precio &lt;= SMA20</small></div>
<script>Plotly.newPlot("id", [{"name":"Histórico","x":["2026-12-04","2026-12-11"],
"y":{"dtype":"f8","bdata":"AAAAAAAAWUAAAAAAAIBbQA=="}},{"name":"Desde hoy",
"x":["2026-12-11","2026-12-14"],"y":[110,90]}], {})</script></article>"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "dashboard.html"
            history = root / "history"
            for stamp, signal in [("2026-12-09 08:00", "ESPERA"), ("2026-12-11 08:00", "VENTA")]:
                page.write_text(template.replace("@STAMP", stamp).replace("@SIGNAL", signal))
                archive(page, history)
            snapshots = weekly.weekly_observations(date(2026, 12, 5), date(2026, 12, 11), history, page)
            _, body = weekly.build_report(date(2026, 12, 11), snapshots)
            self.assertIn("1 SELL · 0 WAIT · 1 UNAVAILABLE", body)
            self.assertIn("TEST  SELL  |  +10.00% since 2026-12-04", body)
            self.assertIn("12-09 WAIT | 12-11 SELL", body)
            self.assertIn("MISS  UNAVAILABLE", body)
            self.assertNotIn("12-14", body)
            _, newer = weekly.build_report(date(2026, 12, 12), snapshots)
            self.assertIn("TEST  UNAVAILABLE", newer)

    def test_timer_catchup_before_friday_morning(self):
        for stamp, expected in [("2026-12-11T08:59:59", "2026-12-04"), ("2026-12-11T09:00", "2026-12-11"),
                                ("2026-12-14T07:00", "2026-12-11")]:
            self.assertEqual(weekly.last_scheduled_friday(datetime.fromisoformat(stamp)), date.fromisoformat(expected))

    def test_preview_with_codex_failure_never_sends(self):
        with patch.object(sys, "argv", ["weekly_report.py", "--codex"]), \
                patch.object(weekly, "weekly_observations"), \
                patch.object(weekly, "build_report", return_value=("Subject", "Asset history")), \
                patch.object(weekly, "current_profile"), \
                patch.object(weekly, "codex_overview", side_effect=FileNotFoundError), \
                patch.object(weekly, "send_to_self") as send, redirect_stdout(StringIO()) as preview:
            weekly.main()
            self.assertIn("Codex overview unavailable", preview.getvalue())
            self.assertIn("Asset history", preview.getvalue())
            send.assert_not_called()

    def test_smtp_acceptance_rejection_and_ambiguous_disconnect(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            conf = root / "gmail.json"
            conf.write_text(json.dumps(dict(address="test@example.invalid", app_password="test")))
            conf.chmod(0o600)
            with patch.object(email_sender, "CONFIG", conf), patch.object(smtplib, "SMTP_SSL") as connection:
                smtp = connection.return_value.__enter__.return_value

                def send(day):
                    return email_sender.send_to_self("Weekly", "Body", delivery_key=day, receipt_dir=root)

                smtp.send_message.side_effect = smtplib.SMTPDataError(451, b"Temporary rejection")
                with self.assertRaises(smtplib.SMTPDataError):
                    send("2026-12-11")
                smtp.send_message.side_effect = None
                send("2026-12-11")
                self.assertIn("already accepted", send("2026-12-11"))
                msg, = smtp.send_message.call_args.args
                self.assertEqual(str(msg["To"]), str(msg["From"]))
                smtp.send_message.side_effect = smtplib.SMTPServerDisconnected("connection lost")
                with self.assertRaises(smtplib.SMTPServerDisconnected):
                    send("2026-12-18")
                with self.assertRaisesRegex(RuntimeError, "Delivery unconfirmed"):
                    send("2026-12-18")
                self.assertEqual(smtp.send_message.call_count, 3)


if __name__ == "__main__":
    unittest.main()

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

    def test_timer_catchup_and_morning_cutoffs(self):
        cases = [
            ("2026-12-11T08:59:59", "2026-12-08"),
            ("2026-12-11T09:00", "2026-12-11"),
            ("2026-12-14T07:00", "2026-12-11"),
            ("2026-12-15T08:59:59", "2026-12-11"),
            ("2026-12-15T09:00", "2026-12-15"),
            ("2026-12-17T16:30", "2026-12-15"),
            ("2027-01-01T08:59", "2026-12-29"),
        ]
        for stamp, expected in cases:
            with self.subTest(stamp=stamp):
                cutoff = weekly.last_scheduled_date(datetime.fromisoformat(stamp))
                self.assertEqual(cutoff, date.fromisoformat(expected))

    def test_preview_with_codex_failure_never_sends(self):
        report = weekly.WeeklyReport("Subject", ["Coverage", "1 asset"], "Scanner", {})
        with TemporaryDirectory() as tmp, \
                patch.object(sys, "argv", ["weekly_report.py", "--codex"]), \
                patch.object(weekly, "HISTORY", Path(tmp) / "history"), \
                patch.object(weekly, "weekly_observations"), \
                patch.object(weekly, "prepare_report", return_value=report), \
                patch.object(weekly, "current_profile"), \
                patch.object(weekly, "codex_overview", side_effect=FileNotFoundError), \
                patch.object(weekly, "send_to_self") as send, redirect_stdout(StringIO()) as preview:
            weekly.main()
            self.assertIn("Codex overview unavailable", preview.getvalue())
            self.assertIn("1 asset", preview.getvalue())
            send.assert_not_called()

    def test_trial_uses_own_receipt_and_attaches_full_html(self):
        end = date(2026, 12, 11)
        data = {"generated": "2026-12-11T08:34", "assets": {}, "failed": ["X<Y"]}
        with TemporaryDirectory() as tmp, \
                patch.object(weekly, "HISTORY", Path(tmp) / "history"), \
                patch.object(weekly, "weekly_observations", return_value={end: data}), \
                patch.object(weekly, "send_to_self", return_value="accepted") as send:
            for flag, key in [("--test-send", "test-2026-12-11"), ("--send", "2026-12-11")]:
                with patch.object(sys, "argv", ["weekly_report.py", flag, "--end", str(end)]):
                    weekly.main()
                subject, body = send.call_args.args
                self.assertEqual(subject.startswith("[PRUEBA]"), flag == "--test-send")
                self.assertIn("X<Y", body)
                self.assertEqual(send.call_args.kwargs["delivery_key"], key)
                filename, html = send.call_args.kwargs["html_attachment"]
                self.assertEqual(filename, "weekly-dashboard-2026-12-11.html")
                self.assertIn("X&lt;Y", html)
                self.assertNotIn("X<Y", html)
                self.assertIn("Published signals", html)

    def test_smtp_acceptance_rejection_and_ambiguous_disconnect(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            conf = root / "gmail.json"
            conf.write_text(json.dumps(dict(address="test@example.invalid", app_password="test")))
            conf.chmod(0o600)
            with patch.object(email_sender, "CONFIG", conf), patch.object(smtplib, "SMTP_SSL") as connection, \
                    patch.object(smtplib, "SMTP") as alternate:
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
                alternate.assert_not_called()

    def test_dropped_connection_before_submission_uses_tls_before_login(self):
        with patch.object(smtplib, "SMTP_SSL") as primary, patch.object(smtplib, "SMTP") as alternate:
            primary.return_value.__enter__.return_value.login.side_effect = (
                smtplib.SMTPServerDisconnected("Connection unexpectedly closed"))
            alternate.return_value.__enter__.return_value.esmtp_features = {"auth": "PLAIN LOGIN"}
            with email_sender.gmail_session("test@example.invalid", "test") as client:
                client.send_message("test")
            self.assertEqual(alternate.call_args.args, ("smtp.gmail.com", 587))
            self.assertEqual([call[0] for call in client.method_calls],
                             ["starttls", "ehlo_or_helo_if_needed", "auth", "send_message"])
            client.auth.assert_called_once_with("PLAIN", client.auth_plain, initial_response_ok=False)

    def test_authentication_failure_does_not_retry_credentials(self):
        with patch.object(smtplib, "SMTP_SSL") as primary, patch.object(smtplib, "SMTP") as alternate:
            smtp = primary.return_value.__enter__.return_value
            smtp.esmtp_features = {"auth": "PLAIN LOGIN"}
            smtp.auth.side_effect = smtplib.SMTPAuthenticationError(535, b"Authentication failed")
            with self.assertRaises(smtplib.SMTPAuthenticationError):
                with email_sender.gmail_session("test@example.invalid", "test"):
                    self.fail("Login failed")
            alternate.assert_not_called()
            smtp.login.assert_not_called()


if __name__ == "__main__":
    unittest.main()

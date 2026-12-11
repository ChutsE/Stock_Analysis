"""Send a plain-text email to the configured personal Gmail inbox."""

import argparse
import hashlib
import json
import os
import smtplib
import ssl
import sys
from email.message import EmailMessage
from email.headerregistry import Address
from email.utils import formatdate, make_msgid
from getpass import getpass
from pathlib import Path
from tempfile import NamedTemporaryFile

CONFIG = Path.home() / ".config/stock-analysis/gmail.json"


def configure():
    address = Address(addr_spec=input("Personal Gmail address: ").strip()).addr_spec
    if address.rpartition("@")[2].lower() not in {"gmail.com", "googlemail.com"}:
        raise ValueError("Enter your personal Gmail address")
    password = getpass("Google app password (hidden): ").replace(" ", "")
    if not password:
        raise ValueError("An app password is required")
    CONFIG.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=CONFIG.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(dict(address=address, app_password=password), stream)
            stream.flush()
            temp.replace(CONFIG)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Saved Gmail settings to {CONFIG} (mode 0600)")


def send_to_self(subject, body, *, delivery_key=None, receipt_dir=None):
    if not CONFIG.is_file():
        raise ValueError("Configure the inbox first with python email_sender.py --setup")
    if CONFIG.stat().st_mode & 0o077:
        raise ValueError(f"Restrict access with chmod 600 {CONFIG}")
    account = json.loads(CONFIG.read_text())
    address = account["address"]
    message = EmailMessage()
    message["From"] = message["To"] = address
    message["Subject"] = subject
    message["Date"] = formatdate(localtime=True)
    message.set_content(body)
    receipt = None
    if delivery_key:
        digest = hashlib.sha256(f"{address}\n{delivery_key}".encode()).hexdigest()[:24]
        message["Message-ID"] = f"<stock-analysis-{digest}@gmail.com>"
        receipt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        receipt = receipt_dir / f"{delivery_key}-{digest}.status"
    else:
        message["Message-ID"] = make_msgid()

    def existing_result():
        if receipt.read_text().strip() == "accepted":
            return "Gmail already accepted this report."
        raise RuntimeError(f"Delivery unconfirmed. Check Gmail Sent for {message['Message-ID']} and reconcile {receipt}")

    if receipt and receipt.exists():
        return existing_result()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=30) as smtp:
        smtp.login(address, account["app_password"])
        if receipt:
            # Reserve this recipient/week before sending, including across overlapping runs.
            try:
                with receipt.open("x") as stream:
                    stream.write("pending\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            except FileExistsError:
                return existing_result()
        try:
            smtp.send_message(message)
        except (smtplib.SMTPRecipientsRefused, smtplib.SMTPResponseException):
            # Explicit rejection, so a later attempt is safe. A lost connection is ambiguous.
            if receipt:
                receipt.unlink()
            raise
        if receipt:
            receipt.write_text("accepted\n")
    return "Gmail accepted the message."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--setup", action="store_true", help="save the address and app password locally")
    action.add_argument("--subject", help="send the plain-text body from standard input")
    args = parser.parse_args()
    try:
        if args.setup:
            configure()
        else:
            body = sys.stdin.read().strip()
            if not body:
                parser.error("provide a message body on stdin")
            print(send_to_self(args.subject, body))
    except (OSError, ValueError, RuntimeError, smtplib.SMTPException) as exc:
        parser.exit(1, f"Email error: {exc}\n")

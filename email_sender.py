"""Send a plain-text email with an optional HTML report to the personal Gmail inbox."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
import smtplib
import ssl
import sys
import warnings
from email.message import EmailMessage
from email.headerregistry import Address
from email.utils import formatdate, make_msgid
from getpass import GetPassWarning, getpass
from pathlib import Path
from tempfile import NamedTemporaryFile

CONFIG = Path.home() / ".config/stock-analysis/gmail.json"


@contextmanager
def gmail_session(address, password):
    """Try both Gmail TLS transports before starting a message transaction."""
    context = ssl.create_default_context()
    for port in (465, 587):
        with ExitStack() as stack:
            stage = "conexión y saludo inicial"
            try:
                if port == 465:
                    smtp = stack.enter_context(
                        smtplib.SMTP_SSL("smtp.gmail.com", port, context=context, timeout=20))
                else:
                    smtp = stack.enter_context(smtplib.SMTP("smtp.gmail.com", port, timeout=20))
                    stage = "negociación STARTTLS"
                    smtp.starttls(context=context)
                stage = "saludo dentro de TLS"
                smtp.ehlo_or_helo_if_needed()
                stage = "autenticación"
                # Capture the first rejection instead of letting login() obscure it
                # with a second authentication mechanism on a closed connection.
                methods = smtp.esmtp_features.get("auth", "").upper().split()
                if "PLAIN" in methods:
                    smtp.user, smtp.password = address, password
                    smtp.auth("PLAIN", smtp.auth_plain, initial_response_ok=False)
                else:
                    smtp.login(address, password)
            except smtplib.SMTPAuthenticationError as exc:
                print(f"Gmail rechazó la autenticación (SMTP {exc.smtp_code}).", file=sys.stderr)
                raise
            except ssl.SSLCertVerificationError:
                raise
            except OSError as exc:
                print(f"Gmail, puerto {port}, {stage}: {type(exc).__name__}.", file=sys.stderr)
                if port == 587:
                    raise
                continue
            # A disconnect after this point may mean Gmail already received the message.
            yield smtp
            return


def _save_account(address, password):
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


def _read_account():
    if not CONFIG.is_file():
        raise ValueError("Configure the inbox first with python email_sender.py --setup")
    if CONFIG.stat().st_mode & 0o077:
        raise ValueError(f"Restrict access with chmod 600 {CONFIG}")
    return json.loads(CONFIG.read_text())


def configure(*, renew_password=False):
    """For a renewal, keep the same address and verify the new password before saving."""
    if renew_password:
        address = _read_account()["address"]
        print("Usa la misma cuenta de Gmail que en Stock Analysis. "
              "Genera la clave en https://myaccount.google.com/apppasswords", file=sys.stderr)
    else:
        address = Address(addr_spec=input("Personal Gmail address: ").strip()).addr_spec
    if address.rpartition("@")[2].lower() not in {"gmail.com", "googlemail.com"}:
        raise ValueError("Enter your personal Gmail address")
    with warnings.catch_warnings():
        # Never fall back to an echoed prompt, including when output goes to a log.
        warnings.simplefilter("error", GetPassWarning)
        try:
            password = "".join(getpass("Contraseña de aplicación de Google (oculta) > ").split())
        except (GetPassWarning, EOFError) as exc:
            raise ValueError("Ejecuta la configuración en una terminal interactiva.") from exc
    if not password:
        raise ValueError("An app password is required")
    if renew_password:
        if len(password) != 16 or not password.isascii():
            raise ValueError("La contraseña de aplicación de Google debe tener 16 caracteres.")
        with gmail_session(address, password):
            pass
    _save_account(address, password)


def send_to_self(subject, body, *, delivery_key=None, receipt_dir=None, html_attachment=None):
    """Optionally attach a (filename, UTF-8 HTML) pair to the message."""
    account = _read_account()
    address = account["address"]
    message = EmailMessage()
    message["From"] = message["To"] = address
    message["Subject"] = subject
    message["Date"] = formatdate(localtime=True)
    message.set_content(body)
    if html_attachment is not None:
        filename, html = html_attachment
        if isinstance(html, str):
            html = html.encode("utf-8")
        # Preserve the published file byte for byte, including long inline Plotly scripts.
        message.add_attachment(html, maintype="text", subtype="html",
                               params={"charset": "utf-8"}, filename=filename)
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
    with gmail_session(address, account["app_password"]) as smtp:
        if receipt:
            # Reserve this recipient and delivery key even across overlapping runs.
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

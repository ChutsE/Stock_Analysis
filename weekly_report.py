"""Preview or email the last seven days of published dashboard observations."""

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
import smtplib
import socket
import subprocess
import sys
from zoneinfo import ZoneInfo

from codex_review import codex_overview, current_profile
from dashboard_history import DASHBOARD, HISTORY, read_dashboard
from email_sender import send_to_self
from weekly_scanner import scanner_section
from weekly_html import render_html

ZONE = ZoneInfo("America/Mexico_City")
LABEL = {"COMPRA": "BUY", "VENTA": "SELL", "ESPERA": "WAIT"}


def last_scheduled_date(now):
    """Return the latest Monday, Wednesday or Friday whose 09:00 local cutoff has passed."""
    day = now.date()
    if now.hour < 9:
        day -= timedelta(days=1)
    while day.weekday() not in (0, 2, 4):
        day -= timedelta(days=1)
    return day


def weekly_observations(start, end, directory=HISTORY, dashboard=DASHBOARD):
    """Keep the last published dashboard on each local calendar day."""
    snapshots = []
    for path in sorted(directory.glob("*.json")):
        if start.isoformat() <= path.name[:10] <= end.isoformat():
            snapshots.append(json.loads(path.read_text(encoding="utf-8")))
    if dashboard.is_file():
        snapshots.append(read_dashboard(dashboard))
    by_day = {}
    for snap in sorted(snapshots, key=lambda s: s["generated"]):
        day = date.fromisoformat(snap["generated"][:10])
        if start <= day <= end:
            by_day[day] = snap
    if not by_day:
        raise ValueError(f"No dashboard observations for {start} through {end}")
    return by_day


@dataclass
class Asset:
    symbol: str
    signal: str
    move: str
    pct: float | None
    quote_date: str | None
    price: float | None
    forecast: float | None
    details: str


def describe_asset(symbol, snapshots, start, end):
    prices = {}
    history = []
    current = None
    for day, snap in snapshots.items():
        asset = snap["assets"].get(symbol)
        if asset:
            prices.update({d: p for d, p in asset["prices"].items() if d <= day.isoformat()})
            label = LABEL[asset["decision"]]
            if day == end:
                current = asset
        else:
            label = "unavailable" if symbol in snap["failed"] else "off dashboard"
        history.append(f"{day:%m-%d} {label}")

    bars = sorted(d for d in prices if start.isoformat() <= d <= end.isoformat())
    prior = sorted(d for d in prices if (start - timedelta(days=7)).isoformat() <= d < start.isoformat())
    pct = None
    move = "weekly change unavailable"
    if bars and prior:
        pct = (prices[bars[-1]] / prices[prior[-1]] - 1) * 100
        move = f"{pct:+.2f}% since {prior[-1]}"
    signal = "UNAVAILABLE"
    details = [f"  Published signals: {' | '.join(history)}"]
    if bars:
        details.append("  Observed prices: " + " | ".join(f"{d[5:]} {prices[d]:,.2f}" for d in bars))
    if current:
        quote = max(current["prices"])
        if start.isoformat() <= quote <= end.isoformat():
            signal = LABEL[current["decision"]]
        if quote != end.isoformat():
            details.append(f"  Latest dashboard price is dated {quote}.")
        triggers = (current["triggers"].replace("Precio", "Price").replace("Pronóstico", "Forecast")
                    .replace("Sin triggers dominantes", "No dominant triggers").replace("; ", ", "))
        details.append(f"  {current['buy']}/4 buy, {current['sell']}/4 sell. {triggers}.")
        details.append(f"  LSTM at {snapshots[end]['horizon']} weekday steps: {current['forecast_pct']:+.2f}% vs observed price.")
    last = bars[-1] if bars else None
    forecast = current["forecast_pct"] if current and signal != "UNAVAILABLE" else None
    return Asset(symbol, signal, move, pct, last, prices.get(last), forecast, "\n".join(details))


@dataclass
class WeeklyReport:
    subject: str
    intro: list[str]
    scanner: str
    groups: dict[str, list[Asset]]

    def text(self):
        sections = ["\n".join(self.intro), self.scanner]
        for label, assets in self.groups.items():
            if assets:
                sections.append(f"{label} ({len(assets)})")
                sections.extend(f"{a.symbol}  {label}  |  {a.move}\n{a.details}" for a in assets)
        return "\n\n".join(sections)

    def email_summary(self, overview, *, has_dashboard=True):
        lines = self.intro[1:-2]
        for label in ("BUY", "SELL", "UNAVAILABLE"):
            if self.groups[label]:
                lines.append(label + " · " + ", ".join(a.symbol for a in self.groups[label]))
        if overview:
            lines.extend(["", overview])
        if has_dashboard:
            lines.extend(["", f"Stock Analysis Dashboard (local network) · http://{socket.gethostname()}.local:8000/",
                          "Open the attached HTML in a browser for a copy of the dashboard at send time.",
                          "The latest prices may be intraday."])
        else:
            lines.extend(["", "The published dashboard was unavailable to attach."])
        return "\n".join(lines)


def prepare_report(end, snapshots):
    start = end - timedelta(days=6)
    symbols = dict.fromkeys(symbol for snap in snapshots.values()
                            for symbol in [*snap["assets"], *snap["failed"]])
    groups = {label: [] for label in [*LABEL.values(), "UNAVAILABLE"]}
    for symbol in symbols:
        asset = describe_asset(symbol, snapshots, start, end)
        groups[asset.signal].append(asset)
    subject = f"Stock Analysis | {end}"
    summary = " · ".join(f"{len(items)} {label}" for label, items in groups.items())
    missing = [start + timedelta(days=i) for i in range(7) if start + timedelta(days=i) not in snapshots]
    latest = max(snapshots.values(), key=lambda snap: snap["generated"])
    intro = ["DASHBOARD COVERAGE", f"{len(symbols)} assets   {summary}",
             f"Last dashboard in this period: {latest['generated'].replace('T', ' ')} Mexico City."]
    first = snapshots[min(snapshots)]["assets"]
    changes = []
    for symbol, asset in latest["assets"].items():
        if symbol in first and first[symbol]["decision"] != asset["decision"]:
            changes.append(f"{symbol} {LABEL[first[symbol]['decision']]} → {LABEL[asset['decision']]}")
    if changes:
        intro.append(f"Changes from {min(snapshots):%b %d} to {max(snapshots):%b %d}: " + ", ".join(changes) + ".")
    if missing:
        intro.append("No saved dashboard: " + ", ".join(d.strftime("%b %d") for d in missing) + ".")
    intro.extend([
        "Prices are in each asset's quoted currency. The newest daily bar can still be trading. "
        "Weekly change compares the last observed bar with the last available bar before the week.",
        "BUY or SELL requires at least three of four dashboard triggers. WAIT means neither side qualified. "
        "Signals are model-based research. Counts measure triggered rules, not probabilities.",
    ])
    return WeeklyReport(subject, intro, scanner_section(snapshots, end), groups)


def build_report(end, snapshots):
    report = prepare_report(end, snapshots)
    return report.subject, report.text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=date.fromisoformat, help="last date, YYYY-MM-DD (preview: today, send: most recent scheduled Monday, Wednesday or Friday)")
    parser.add_argument("--codex", action="store_true", help="include the project agent's overview")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test-send", action="store_true", help="send a test for today with its own receipt")
    mode.add_argument("--send", action="store_true", help="deliver to the configured inbox (default: print)")
    args = parser.parse_args()
    now = datetime.now(ZONE)
    end = args.end or (last_scheduled_date(now) if args.send else now.date())
    if end > now.date():
        parser.error("end date is in the future")
    start = end - timedelta(days=6)
    snapshots = weekly_observations(start, end)
    report = prepare_report(end, snapshots)
    # Keep the full date range in the review prompt and local weekly archive.
    title = f"Weekly dashboard | {start} to {end}"
    body = report.text()
    overview = ""
    if args.codex:
        profile = current_profile()
        print(f"Weekly Codex review: {profile.describe()}", file=sys.stderr)
        try:
            overview = codex_overview(title, body, profile)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"Codex overview unavailable ({type(exc).__name__}). Check codex login status and connectivity.",
                  file=sys.stderr)
            overview = "Codex overview unavailable for this run."
        overview = f"CODEX OVERVIEW\nSelected {profile.describe()}\n" + overview
    subject = ("[PRUEBA] " if args.test_send else "") + report.subject
    html = render_html(title, overview, report.intro, report.scanner, report.groups)
    filename = f"weekly-dashboard-{end}.html"
    output = HISTORY.parent / ("test" if args.test_send else "reports") / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"HTML: {output}", file=sys.stderr)
    if args.send or args.test_send:
        key = f"test-{end}" if args.test_send else end.isoformat()
        attachment = (DASHBOARD.name, DASHBOARD.read_bytes()) if DASHBOARD.is_file() else None
        summary = report.email_summary(overview, has_dashboard=attachment is not None)
        print(send_to_self(subject, summary, delivery_key=key,
                           receipt_dir=HISTORY.parent / "delivery", html_attachment=attachment))
    else:
        print("\n\n".join(part for part in (subject, overview, body) if part))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, smtplib.SMTPException) as exc:
        sys.exit(f"Weekly report error: {exc}")

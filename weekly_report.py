"""Preview or email the last seven days of published dashboard observations."""

import argparse
from datetime import date, datetime, timedelta
import json
import smtplib
import subprocess
import sys
from zoneinfo import ZoneInfo

from codex_review import codex_overview, current_profile
from dashboard_history import DASHBOARD, HISTORY, read_dashboard
from email_sender import send_to_self
from weekly_scanner import scanner_section

ZONE = ZoneInfo("America/Mexico_City")
LABEL = {"COMPRA": "BUY", "VENTA": "SELL", "ESPERA": "WAIT"}


def last_scheduled_friday(now):
    friday = now.date() - timedelta(days=(now.weekday() - 4) % 7)
    if now.date() == friday and now.hour < 9:
        return friday - timedelta(days=7)
    return friday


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
    return signal, "\n".join([f"{symbol}  {signal}  |  {move}", *details])


def build_report(end, snapshots):
    start = end - timedelta(days=6)
    symbols = dict.fromkeys(symbol for snap in snapshots.values()
                            for symbol in [*snap["assets"], *snap["failed"]])
    groups = {label: [] for label in [*LABEL.values(), "UNAVAILABLE"]}
    for symbol in symbols:
        signal, section = describe_asset(symbol, snapshots, start, end)
        groups[signal].append(section)
    subject = f"Weekly dashboard | {start} to {end}"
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
    sections = ["\n".join(intro), scanner_section(snapshots, end)]
    for label, items in groups.items():
        if items:
            sections.append(f"{label} ({len(items)})\n\n" + "\n\n".join(items))
    return subject, "\n\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=date.fromisoformat, help="last date, YYYY-MM-DD (preview: today, send: most recent scheduled Friday)")
    parser.add_argument("--codex", action="store_true", help="include the project agent's overview")
    parser.add_argument("--send", action="store_true", help="deliver to the configured inbox (default: print)")
    args = parser.parse_args()
    now = datetime.now(ZONE)
    end = args.end or (last_scheduled_friday(now) if args.send else now.date())
    if end > now.date():
        parser.error("end date is in the future")
    snapshots = weekly_observations(end - timedelta(days=6), end)
    subject, body = build_report(end, snapshots)
    if args.codex:
        profile = current_profile()
        print(f"Weekly Codex review: {profile.describe()}", file=sys.stderr)
        try:
            overview = codex_overview(subject, body, profile)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"Codex overview unavailable ({type(exc).__name__}). Check codex login status and connectivity.",
                  file=sys.stderr)
            overview = "Codex overview unavailable for this run."
        body = f"CODEX OVERVIEW\nSelected {profile.describe()}\n" + overview + "\n\n" + body
    if args.send:
        print(send_to_self(subject, body, delivery_key=end.isoformat(), receipt_dir=HISTORY.parent / "delivery"))
    else:
        print(subject + "\n\n" + body)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, smtplib.SMTPException) as exc:
        sys.exit(f"Weekly report error: {exc}")

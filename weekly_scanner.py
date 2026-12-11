"""Apply the repository trader-scanner's price-pattern rules to archived US closes."""

from datetime import date, datetime, timedelta
import re
import runpy
from zoneinfo import ZoneInfo

from dashboard_history import ROOT

SCANNER = ROOT / ".agents/skills/trader-scanner/scan.py"
MEXICO = ZoneInfo("America/Mexico_City")
NEW_YORK = ZoneInfo("America/New_York")


def scanner_section(snapshots, end):
    scanner = runpy.run_path(str(SCANNER))
    start = end - timedelta(days=6)
    closes = {}
    for day, snap in sorted(snapshots.items()):
        if day > end:
            continue
        published = datetime.fromisoformat(snap["generated"]).replace(tzinfo=MEXICO).astimezone(NEW_YORK)
        for symbol, asset in snap["assets"].items():
            # The dashboard's foreign tickers and crypto pairs have different calendars.
            if not re.fullmatch(r"[A-Z]{1,5}(?:-[AB])?", symbol):
                continue
            prices = closes.setdefault(symbol, {})
            for stamp, price in asset["prices"].items():
                bar = date.fromisoformat(stamp)
                hours = scanner["session"](bar)
                if hours and (bar < published.date() or
                              (bar == published.date() and published.time() >= hours[1])):
                    prices[bar] = price

    lines = ["TRADER-SCANNER · US PRICE PATTERNS",
             "Price patterns use completed US sessions. Dashboard bars contain prices only, "
             "so the scanner's volume and liquidity screen is omitted."]
    if not closes:
        lines.append("No eligible US tickers in the saved dashboards.")
    for symbol, prices in closes.items():
        days = sorted(prices)
        if len(days) < scanner["MIN_DAILY_BARS"] or days[-1] < start:
            lines.append(f"{symbol}: insufficient recent closing history.")
            continue
        tags, metrics = scanner["find_setups"]([prices[day] for day in days])
        patterns = ", ".join(tag.replace("_", " ") for tag in tags) or "no price pattern"
        lines.append(f"{symbol} ({days[-1]}): {patterns}. RSI(14) {metrics['rsi']:.1f}.")
    return "\n".join(lines)

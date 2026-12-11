"""Archive the prices and signals the published Stock Analysis dashboard actually showed."""

import argparse
import base64
import json
import math
import re
import struct
from datetime import date, datetime
from html import unescape
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "data/dashboard/stock_dashboard.html"
HISTORY = ROOT / "data/weekly/history"


def match(pattern, text):
    found = re.search(pattern, text)
    if not found:
        raise ValueError(f"Unrecognized dashboard layout (expected {pattern!r})")
    return found.groups()


def plot_prices(trace):
    values = trace["y"]
    if isinstance(values, dict):
        # Plotly 6 stores numeric series as little-endian, base64-encoded arrays.
        formats = {"f8": "d", "f4": "f", "i4": "i", "i2": "h", "i1": "b",
                   "u4": "I", "u2": "H", "u1": "B"}
        fmt = "<" + formats[values["dtype"]]
        raw = base64.b64decode(values["bdata"], validate=True)
        values = [number for number, in struct.iter_unpack(fmt, raw)]
    prices = {}
    for stamp, price in zip(trace["x"], values, strict=True):
        if price is not None and math.isfinite(price) and price > 0:
            prices[date.fromisoformat(stamp[:10]).isoformat()] = price
    if not prices:
        raise ValueError("Dashboard chart has no observed prices")
    return prices


def read_dashboard(path=DASHBOARD):
    html = path.read_text(encoding="utf-8")
    count, horizon, generated = match(
        r'(\d+) activos · (\d+) días · \d+ anclas históricas · generado ([\d-]+ [\d:]+)', html
    )
    generated = datetime.fromisoformat(generated).isoformat(timespec="minutes")
    assets = {}
    for card in html.split('<article class="card">')[1:]:
        title, = match(r"<h2>([^<]+)</h2>", card)
        ticker = unescape(title)
        decision, = match(r'<div class="signal \w+">\s*<strong>(COMPRA|VENTA|ESPERA)</strong>', card)
        buy, sell = match(r"(\d+) compra / (\d+) venta", card)
        triggers, = match(r"<small>Triggers: ([^<]*)</small>", card)
        pct, = match(r'<span class="(?:positive|negative)">([+\-\d.]+)%</span>', card)
        # Only decode the figure data. The first card also embeds the Plotly JS library.
        plot_call = card.rsplit("Plotly.newPlot(", 1)[-1]
        _, traces_json = plot_call.split(",", 1)
        traces, _ = json.JSONDecoder().raw_decode(traces_json.lstrip())
        history = next((trace for trace in traces if trace.get("name") == "Histórico"), None)
        if history is None:
            raise ValueError(f"No historical price series for {ticker}")
        assets[ticker] = dict(prices=plot_prices(history), decision=decision, buy=int(buy),
                              sell=int(sell), triggers=unescape(triggers), forecast_pct=float(pct))
    if len(assets) != int(count) or not assets:
        raise ValueError("Dashboard card count does not match its header")
    before_cards = html.split('<section class="grid">', 1)[0]
    failed = [unescape(item).split(":", 1)[0] for item in re.findall(r"<li>([^<]+)</li>", before_cards)]
    return dict(generated=generated, horizon=int(horizon), assets=assets, failed=failed)


def archive(path=DASHBOARD, directory=HISTORY):
    snapshot = read_dashboard(path)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (snapshot["generated"].replace(":", "-") + ".json")
    with NamedTemporaryFile("w", dir=directory, delete=False, encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            json.dump(snapshot, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dashboard", type=Path, nargs="?", default=DASHBOARD)
    print(archive(parser.parse_args().dashboard))

"""Apply trader-scanner's daily rules to Stock_Analysis end-of-day CSV files."""

import argparse
import calendar
import csv
import json
import math
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import scan


def quarter_start(day):
    month_index = day.year * 12 + day.month - 1 - 3
    year, month = divmod(month_index, 12)
    month += 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def analyze_file(path, day, min_price, min_volume):
    symbol, separator, _ = path.stem.partition("_historical_")
    if not separator or symbol.endswith((".MX", "-USD")):
        raise ValueError("se requiere un CSV diario de acciones estadounidenses de Stock_Analysis")
    start = quarter_start(day)
    bars = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"Date", "Close", "Volume"}.issubset(reader.fieldnames or []):
            raise ValueError("faltan las columnas Date, Close o Volume")
        for row in reader:
            stamp = datetime.fromisoformat(row["Date"])
            session = stamp.date()
            if start <= session <= day:
                if stamp.time() != datetime.min.time() or session in bars:
                    raise ValueError("se requiere una observación diaria por sesión")
                close, volume = float(row["Close"]), float(row["Volume"])
                if not math.isfinite(close) or close <= 0 or not volume.is_integer() or volume < 0:
                    raise ValueError(f"cierre o volumen no válido el {session}")
                bars[session] = close, int(volume)
    result = {"symbol": symbol, "source_file": path.name}
    if day not in bars:
        return dict(result, status="sin_cierre_en_la_fecha")
    close, volume = bars[day]
    result.update(close=close, volume=volume, bars=len(bars))
    if close < min_price or volume < min_volume:
        return dict(result, status="fuera_de_filtros")
    if len(bars) < scan.MIN_DAILY_BARS:
        return dict(result, status="historial_insuficiente")
    closes = [bars[d][0] for d in sorted(bars)]
    tags, metrics = scan.find_setups(closes)
    return dict(result, status="con_patron" if tags else "sin_patron",
                setups=tags, rsi=round(metrics["rsi"], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, required=True, help="sesión cerrada, AAAA-MM-DD")
    parser.add_argument("--min-price", type=float, default=5.0, help="precio mínimo en USD")
    parser.add_argument("--min-volume", type=int, default=1_000_000, help="volumen diario mínimo")
    parser.add_argument("csv", nargs="+", type=Path)
    args = parser.parse_args()
    now = datetime.now(ZoneInfo("America/New_York"))
    market_hours = scan.session(args.date)
    if not market_hours or args.date > now.date() or (args.date == now.date() and now.time() < market_hours[1]):
        parser.error("elige una sesión estadounidense que ya haya cerrado")
    if not math.isfinite(args.min_price) or min(args.min_price, args.min_volume) < 0:
        parser.error("los filtros deben ser valores finitos no negativos")
    results = []
    seen = set()
    for path in args.csv:
        try:
            result = analyze_file(path, args.date, args.min_price, args.min_volume)
        except (OSError, ValueError, TypeError, csv.Error) as exc:
            parser.error(f"{path}: {exc}")
        if result["symbol"] in seen:
            parser.error(f"elige un solo histórico para {result['symbol']}")
        seen.add(result["symbol"])
        results.append(result)
    print(json.dumps({"session": args.date.isoformat(), "currency": "USD",
                      "min_price": args.min_price, "min_volume": args.min_volume,
                      "results": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

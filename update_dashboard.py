"""Regenerate the LAN dashboard with the locally installed Linux dependencies."""

import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / ".dashboard-deps"))
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".dashboard-cache")
    from curl_cffi import requests

    original_init = requests.Session.__init__

    def compatible_init(self, *args, **kwargs):
        kwargs["impersonate"] = "chrome131"
        original_init(self, *args, **kwargs)

    requests.Session.__init__ = compatible_init
    sys.argv = [
        "monitor_stocks.py", "--tickers", "BBAI", "CX", "DASH-USD", "ETH-USD",
        "INTC", "IVVPESO.MX", "LABB.MX", "NAFTRACISHRS.MX", "OXY", "PAXG-USD",
        "QCOM", "RENDER-USD", "SOL-USD", "AMD", "NVDA", "TSM", "XRP-USD",
        "PANW", "SHOP", "DIS", "IBM", "RTX",
        "--view", "dashboard",
        "--days", "7", "--past-days", "7",
    ]
    runpy.run_path(str(ROOT / "monitor_stocks.py"), run_name="__main__")
    from dashboard_history import archive

    print(f"Dashboard history saved to: {archive()}")

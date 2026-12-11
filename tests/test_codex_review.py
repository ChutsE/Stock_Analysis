"""Exercise the quota handshake and both review profiles without using account credits."""

from contextlib import redirect_stderr
from datetime import date, timedelta
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from codex_review import codex_overview, current_profile, select_profile
from weekly_scanner import scanner_section


class ReviewTests(unittest.TestCase):
    def test_threshold_and_missing_windows(self):
        for used, model, effort in [(49, "gpt-6.2-astra", "xhigh"), (50, "gpt-6-luna", "high"),
                                   (51, "gpt-6-luna", "high"), (100, "gpt-6-luna", "high")]:
            with self.subTest(used=used):
                bucket = {"primary": {"usedPercent": 0}, "secondary": {"usedPercent": used}}
                route = select_profile({"rateLimitsByLimitId": {"codex": bucket}})
                self.assertEqual((route.model, route.effort), (model, effort))
        for limits in [{}, {"rateLimits": {"primary": {"usedPercent": -1}}},
                       {"rateLimits": {"limitId": "other", "primary": {"usedPercent": 0}}}]:
            self.assertEqual(select_profile(limits).effort, "high")
        self.assertEqual(select_profile({"rateLimits": {"primary": {"usedPercent": 1}}}).effort, "xhigh")

    def test_purchased_balance_is_compared_to_budget(self):
        bucket = {"credits": {"balance": "25.01"}, "primary": {"usedPercent": 95}}
        limits = {"rateLimits": bucket}
        self.assertEqual(select_profile(limits, "50").effort, "xhigh")
        bucket["credits"]["balance"] = "25"
        self.assertEqual(select_profile(limits, "50").effort, "high")
        for invalid in ["NaN", "", "-2", "0"]:
            self.assertIn("unavailable", select_profile(limits, invalid).balance)
        self.assertIn("unavailable", select_profile({}, "50").balance)

    def test_stdio_handshake_and_exec_arguments(self):
        with TemporaryDirectory() as tmp:
            cli = Path(tmp) / "codex"
            cli.write_text("""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
if sys.argv[1] == 'app-server':
    init = json.loads(input())
    assert init['method'] == 'initialize'
    print(json.dumps({'id': init['id'], 'result': {}}), flush=True)
    assert json.loads(input())['method'] == 'initialized'
    read = json.loads(input())
    assert read['method'] == 'account/rateLimits/read'
    print(json.dumps({'method':'some/notification'}), flush=True)
    print(json.dumps({'id': read['id'], 'result': {'rateLimits': {'primary':
          {'usedPercent': int(os.environ['FAKE_USED'])}}}}), flush=True)
elif sys.argv[1] == 'exec':
    args = sys.argv
    prompt = sys.stdin.read()
    assert '$trader-dashboard' in prompt and '$trader-scanner' in prompt
    assert (Path.cwd() / '.agents/skills/trader-scanner/scan.py').is_file()
    result = [args[args.index('--model') + 1], next(v for v in args if v.startswith('model_reasoning_effort='))]
    Path(args[args.index('-o') + 1]).write_text(json.dumps(result))
    print(json.dumps({'type':'turn.completed','usage':{'input_tokens':123,'output_tokens':10}}))
""")
            cli.chmod(0o700)
            for used, model, effort in [(12, "gpt-6.2-astra", "xhigh"), (70, "gpt-6-luna", "high")]:
                with self.subTest(used=used), patch.dict(os.environ, {"PATH": f"{tmp}:{os.environ['PATH']}",
                                                                      "FAKE_USED": str(used)}):
                    os.environ.pop("STOCK_REPORT_CREDIT_BUDGET", None)
                    route = current_profile()
                    with redirect_stderr(StringIO()) as log:
                        result = json.loads(codex_overview("Test week", "Dashboard and scanner evidence", route))
                    self.assertEqual(result, [model, f'model_reasoning_effort="{effort}"'])
                    self.assertIn("input_tokens=123", log.getvalue())

    def test_price_scanner_excludes_unfinished_bar_and_other_calendars(self):
        end = date(2026, 12, 11)
        prices = {}
        for i in range(64):
            d = end - timedelta(days=63-i)
            if d.weekday() < 5:
                prices[d.isoformat()] = 100-i
        prices[end.isoformat()] = 10000
        asset = {"prices": prices}
        snap = {"generated": "2026-12-11T08:34", "assets": {"OXY": asset, "ETH-USD": asset, "LABB.MX": asset}}
        lines = scanner_section({end: snap}, end)
        self.assertIn("OXY (2026-12-10): oversold", lines)
        self.assertNotIn("2026-12-11", lines)
        self.assertNotIn("ETH-USD", lines)
        self.assertNotIn("LABB.MX", lines)


if __name__ == "__main__":
    unittest.main()

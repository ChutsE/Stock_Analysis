"""Select a model from live Codex usage, then review the weekly report."""

import asyncio
from dataclasses import dataclass
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from dashboard_history import ROOT


@dataclass(frozen=True)
class ReviewProfile:
    model: str
    effort: str
    balance: str

    def describe(self):
        return f"{self.model} / {self.effort} · {self.balance}"


async def account_limits():
    """Read the signed-in account via Codex's stdio protocol. This starts no model turn."""
    proc = await asyncio.create_subprocess_exec(
        "codex", "app-server", "--listen", "stdio://", cwd=ROOT,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )

    async def send(message):
        proc.stdin.write((json.dumps(message) + "\n").encode())
        await proc.stdin.drain()

    async def request(request_id, method, params):
        await send(dict(id=request_id, method=method, params=params))
        while line := await proc.stdout.readline():
            reply = json.loads(line)
            if reply.get("id") == request_id:
                if not isinstance(reply.get("result"), dict):
                    raise ValueError(f"Codex rejected {method}")
                return reply["result"]
        raise ConnectionError(f"Codex closed before replying to {method}")

    try:
        await request(1, "initialize", {"clientInfo": {"name": "stock_weekly_report", "version": "1"}})
        await send({"method": "initialized", "params": {}})
        return await request(2, "account/rateLimits/read", {})
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()


def select_profile(limits, credit_budget=None):
    """Compare like units: either Codex plan windows or a purchased-credit budget."""
    bucket = (limits.get("rateLimitsByLimitId") or {}).get("codex") or limits.get("rateLimits") or {}
    if bucket.get("limitId") not in (None, "codex"):
        bucket = {}
    percent = None
    if credit_budget is not None:
        basis = "purchased-credit budget"
        try:
            budget = Decimal(str(credit_budget))
            balance = Decimal(str((bucket.get("credits") or {}).get("balance")))
            if budget.is_finite() and budget > 0 and balance.is_finite() and balance >= 0:
                percent = balance * 100 / budget
        except ArithmeticError:
            pass
    else:
        basis = "Codex plan allowance (lowest available window)"
        windows = [bucket[k] for k in ("primary", "secondary") if bucket.get(k) is not None]
        usage = [w.get("usedPercent") if isinstance(w, dict) else None for w in windows]
        if usage and all(type(v) is int and 0 <= v <= 100 for v in usage):
            percent = 100 - max(usage)
        if limits.get("ordinaryUsageAllowed") is False:
            return ReviewProfile("gpt-6-luna", "high", "Codex reports included usage unavailable")
    label = f"{percent:g}% of {basis} remaining" if percent is not None else f"{basis} unavailable"
    if percent is not None and percent > 50:
        return ReviewProfile("gpt-6.2-astra", "xhigh", label)
    return ReviewProfile("gpt-6-luna", "high", label)


def current_profile():
    try:
        limits = asyncio.run(asyncio.wait_for(account_limits(), timeout=12))
    except (OSError, ValueError, asyncio.TimeoutError) as exc:
        print(f"Codex allowance lookup unavailable ({type(exc).__name__}).", file=sys.stderr)
        limits = {}
    return select_profile(limits, os.getenv("STOCK_REPORT_CREDIT_BUDGET"))


def codex_overview(subject, body, profile):
    agent = (ROOT / ".github/agents/stock-analysis.agent.md").read_text(encoding="utf-8")
    skills = ["trader-dashboard", "trader-scanner"]
    references = "\n\n".join((ROOT / ".agents/skills" / name / "SKILL.md").read_text(encoding="utf-8")
                              for name in skills)
    prompt = f"""Use $trader-dashboard and $trader-scanner to review this weekly report in English.
The dashboard and the scanner's closing-price pattern rules have already run locally.
Compare the reported signals with the dated scanner evidence, especially signal changes,
conflicting evidence, and coverage gaps. Distinguish observed prices from forecasts.
Use up to three short paragraphs. Preserve published signals. Use only evidence provided.
Return only the email overview. Do not run a refresh, retrieve live prices, or send email.

Stock Analysis Operator and skill references:
{agent}
{references}

{subject}
{body}
"""
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "overview.txt"
        result = subprocess.run(
            ["codex", "exec", "--ignore-user-config", "--ephemeral", "--model", profile.model,
             "-c", f'model_reasoning_effort="{profile.effort}"', "--sandbox", "read-only",
             "--disable", "shell_tool", "--disable", "apps", "-c", 'web_search="disabled"',
             "--json", "-o", str(output), "-"],
            cwd=ROOT, input=prompt, text=True, capture_output=True, check=True, timeout=600,
        )
        overview = output.read_text(encoding="utf-8").strip()
        if not overview or len(overview) > 3200:
            raise ValueError("Codex returned an empty or oversized overview")
        for line in result.stdout.splitlines():
            event = json.loads(line)
            if event.get("type") == "turn.completed":
                usage = event.get("usage") or {}
                tokens = [f"{k}={usage[k]}" for k in ("input_tokens", "cached_input_tokens", "output_tokens")
                          if type(usage.get(k)) is int]
                if tokens:
                    print("Codex usage: " + ", ".join(tokens), file=sys.stderr)
        return overview


if __name__ == "__main__":
    print(current_profile().describe())

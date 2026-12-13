"""Render the weekly dashboard as a standalone, offline email attachment."""

from html import escape
from pathlib import Path


def paragraphs(text):
    return "".join(f"<p>{escape(line)}</p>" for line in text.splitlines() if line)


def render_html(subject, overview, intro, scanner, groups):
    rows = []
    cards = []
    for label, assets in groups.items():
        for asset in assets:
            symbol = escape(asset.symbol)
            price = f"{asset.price:,.2f}" if asset.price is not None else "—"
            move = f"{asset.pct:+.2f}%" if asset.pct is not None else "—"
            forecast = f"{asset.forecast:+.2f}%" if asset.forecast is not None else "—"
            target = f"asset-{len(cards)}"
            rows.append(f'<tr><th><a href="#{target}">{symbol}</a></th>'
                        f'<td class="{label}">{label}</td><td>{asset.quote_date or "—"}</td>'
                        f'<td>{price}</td><td>{move}</td><td>{forecast}</td></tr>')
            cards.append(f'<article id="{target}"><header><h3>{symbol}</h3>'
                         f'<strong class="{label}">{label}</strong></header>'
                         f'<p>Weekly change · {escape(asset.move)}</p>'
                         f'{paragraphs(asset.details)}</article>')
    template = Path(__file__).with_name("weekly_template.html").read_text(encoding="utf-8")
    return template.format(title=escape(subject), summary=escape(intro[1]),
                           context=paragraphs("\n".join(intro[2:])), review=paragraphs(overview),
                           table="".join(rows), scanner=paragraphs(scanner.partition("\n")[2]),
                           cards="".join(cards))

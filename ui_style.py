"""CSS and small HTML builders for the UI. Every piece of model or user text is HTML-escaped."""

import html
from urllib.parse import urlparse

from core.factcheck import VERDICTS

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 980px;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(139,92,246,.18);}
.hero {padding: 1.1rem 1.4rem; border-radius: 18px; margin-bottom: .8rem;
  background: radial-gradient(1200px 200px at 0% 0%, rgba(139,92,246,.28), transparent 60%),
              radial-gradient(800px 200px at 100% 0%, rgba(34,211,238,.18), transparent 60%),
              rgba(255,255,255,.02);
  border: 1px solid rgba(139,92,246,.25);}
.hero h1 {font-size: 2.0rem; margin: 0; line-height: 1.2;
  background: linear-gradient(90deg,#c4b5fd,#8b5cf6 40%,#22d3ee); -webkit-background-clip: text;
  background-clip: text; color: transparent; font-weight: 800; letter-spacing: -.02em;}
.hero p {margin: .35rem 0 0; opacity: .8;}
.chip {display:inline-block; padding: 2px 10px; margin: 2px 4px 2px 0; border-radius: 999px; font-size: .74rem;
  background: rgba(139,92,246,.14); border: 1px solid rgba(139,92,246,.35); color: #ddd6fe;}
.chip.ok {background: rgba(34,197,94,.12); border-color: rgba(34,197,94,.4); color:#bbf7d0;}
.chip.warn {background: rgba(234,179,8,.12); border-color: rgba(234,179,8,.4); color:#fef08a;}
.chip.cache {background: rgba(34,211,238,.12); border-color: rgba(34,211,238,.4); color:#a5f3fc;}
.meta {font-size: .76rem; opacity: .65; margin-top: .3rem;}
.card {border-radius: 14px; padding: .9rem 1.1rem; margin: .4rem 0; border: 1px solid rgba(255,255,255,.08);
  background: rgba(255,255,255,.025);}
.err {border-color: rgba(239,68,68,.45); background: rgba(239,68,68,.07);}
.err b {color: #fca5a5;}
.verdict {border-left: 6px solid var(--c); padding-left: 1rem;}
.verdict .label {font-size: 1.35rem; font-weight: 800; color: var(--c);}
.bar {height: 8px; border-radius: 8px; background: rgba(255,255,255,.08); overflow: hidden; margin: .4rem 0 .6rem;}
.bar > div {height: 100%; background: var(--c);}
.src {display:block; padding:.45rem .7rem; margin:.3rem 0; border-radius:10px; text-decoration:none !important;
  border:1px solid rgba(255,255,255,.08); background: rgba(255,255,255,.02); color: inherit !important;}
.src:hover {border-color: rgba(139,92,246,.6);}
.src small {opacity: .6;}
.step-card {border-radius: 14px; padding: 1rem; height: 100%; border: 1px solid rgba(255,255,255,.08);
  background: rgba(255,255,255,.025);}
.step-card .n {font-size: .8rem; color: #a78bfa; font-weight: 700;}
div[data-testid="stMetric"] {background: rgba(255,255,255,.025); border: 1px solid rgba(255,255,255,.07);
  border-radius: 12px; padding: .5rem .8rem;}
div[data-testid="stMetricValue"] {font-size: 1.25rem;}
</style>
"""

e = html.escape


def hero(name: str | None, app_name: str) -> str:
    greet = f"Hi, {e(name)} 👋 " if name else ""
    return (f'<div class="hero"><h1>{e(app_name)}</h1><p>{greet}Ask questions, summarize text, '
            f'write paragraphs and fact-check claims against trusted sources.</p></div>')


def chips(items: list[tuple[str, str]]) -> str:
    return "".join(f'<span class="chip {cls}">{e(text)}</span>' for text, cls in items)


def error_card(err: dict) -> str:
    hint = f"<br><span style='opacity:.8'>💡 {e(err.get('hint', ''))}</span>" if err.get("hint") else ""
    return (f'<div class="card err">{e(err.get("icon", "⚠️"))} <b>{e(err.get("title", "Error"))}</b><br>'
            f'{e(err.get("message", ""))}{hint}<div class="meta">Code: {e(err.get("code", ""))}</div></div>')


def safe_url(url: str) -> str:
    return url if urlparse(url or "").scheme in ("http", "https") else "#"


def source_link(src: dict, extra: str = "") -> str:
    host = urlparse(src.get("url", "")).netloc.replace("www.", "")
    badge = '<span class="chip ok">trusted</span>' if src.get("trusted") else '<span class="chip warn">unverified site</span>'
    return (f'<a class="src" href="{e(safe_url(src.get("url", "")))}" target="_blank" rel="noopener">'
            f'{badge} {e(src.get("title", host))}<br><small>{e(host)}{extra}</small></a>')


def verdict_card(fc: dict) -> str:
    icon, label, color = VERDICTS.get(fc.get("verdict"), VERDICTS["UNVERIFIABLE"])
    conf = int(fc.get("confidence", 0))
    correction = (f"<p><b>More accurate:</b> {e(fc['correction'])}</p>" if fc.get("correction") else "")
    return (f'<div class="card verdict" style="--c:{color}">'
            f'<div style="opacity:.7;font-size:.8rem">CLAIM</div><div style="margin-bottom:.5rem">“{e(fc.get("claim", ""))}”</div>'
            f'<div class="label">{icon} {e(label)}</div>'
            f'<div class="bar"><div style="width:{conf}%"></div></div>'
            f'<div style="font-size:.8rem;opacity:.7;margin-top:-.3rem">Confidence {conf}%</div>'
            f'<p style="margin-top:.6rem"><b>{e(fc.get("summary", ""))}</b></p>'
            f'<p style="opacity:.9">{e(fc.get("explanation", ""))}</p>{correction}</div>')

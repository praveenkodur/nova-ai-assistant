"""Rich output helpers (no Streamlit here, so they can be unit-tested):
- split an answer into Markdown and Mermaid parts
- repair common Mermaid mistakes made by LLMs, or reject the diagram (shown as code instead of an error)
- find Markdown tables and turn them into chart-ready DataFrames
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

# ---------------------------------------------------------------------- Mermaid
MERMAID_BLOCK = re.compile(r"```[ \t]*mermaid[ \t]*\n(.*?)(?:```|\Z)", re.S | re.I)
DIAGRAM_TYPES = (
    "flowchart", "graph", "sequenceDiagram", "classDiagram", "stateDiagram-v2", "stateDiagram", "erDiagram",
    "gantt", "pie", "mindmap", "timeline", "journey", "quadrantChart", "xychart-beta", "gitGraph",
    "requirementDiagram", "sankey-beta", "block-beta", "C4Context", "architecture-beta", "kanban", "packet-beta",
)
EDGE = re.compile(r"(-->|---|-\.->|==>|--[^-\n]+-->)")


@dataclass
class Segment:
    kind: str      # "markdown" or "mermaid"
    text: str
    valid: bool = True


def split_segments(content: str) -> list[Segment]:
    """Split an answer into Markdown text and Mermaid diagrams."""
    segments, pos = [], 0
    for m in MERMAID_BLOCK.finditer(content or ""):
        before = content[pos:m.start()]
        if before.strip():
            segments.append(Segment("markdown", before))
        code, ok = repair_mermaid(m.group(1))
        segments.append(Segment("mermaid", code, ok))
        pos = m.end()
    rest = (content or "")[pos:]
    if rest.strip():
        segments.append(Segment("markdown", rest))
    return segments


def repair_mermaid(code: str) -> tuple[str, bool]:
    """Fix frequent LLM Mermaid errors. Returns (code, is_valid)."""
    lines = [ln.rstrip() for ln in (code or "").replace("\t", "    ").splitlines()]
    lines = [ln for ln in lines if ln.strip() and not ln.strip().startswith("%%{")]   # drop blank + init lines
    while lines and lines[0].strip().lower() in ("mermaid", "```mermaid", "```"):
        lines.pop(0)
    while lines and lines[-1].strip() == "```":
        lines.pop()
    if not lines:
        return "", False

    first = lines[0].strip()
    if not first.startswith(DIAGRAM_TYPES):
        # "No diagram type detected": add one if the body clearly looks like a flowchart
        if any(EDGE.search(ln) for ln in lines):
            lines.insert(0, "flowchart TD")
            first = "flowchart TD"
        else:
            return "\n".join(lines), False

    if first.startswith(("flowchart", "graph")):
        lines = [lines[0]] + [_quote_flowchart_labels(ln) for ln in lines[1:]]
    code = "\n".join(lines)
    if code.count('"') % 2:                       # unbalanced quotes would break the parser
        return code, False
    return code, len(lines) >= 2


_SQUARE = re.compile(r'(\b[\w-]+)\[(?!")([^\]\n]*?)\](?!\])')
_CURLY = re.compile(r'(\b[\w-]+)\{(?!")([^}\n]*?)\}')
_ROUND = re.compile(r'(\b[\w-]+)\((?![("])([^()\n]*?)\)(?!\))')
_EDGE_LABEL = re.compile(r'\|([^|"\n]*[()\[\]{}<>:;#&][^|"\n]*)\|')


def _quote_flowchart_labels(line: str) -> str:
    """A[Start (v2)] -> A["Start (v2)"]  — unquoted brackets inside labels are the #1 cause of errors."""
    def q(open_, close):
        return lambda m: f'{m.group(1)}{open_}"{m.group(2).replace(chr(34), chr(39))}"{close}'
    line = _SQUARE.sub(q("[", "]"), line)
    line = _CURLY.sub(q("{", "}"), line)
    line = _ROUND.sub(q("(", ")"), line)
    line = _EDGE_LABEL.sub(lambda m: f'|"{m.group(1)}"|', line)
    return line.rstrip(";")


def stream_safe(text: str) -> str:
    """While streaming, show Mermaid as plain code so a half-written diagram never triggers a render error."""
    return re.sub(r"```[ \t]*mermaid", "```text", text, flags=re.I)


# ---------------------------------------------------------------------- tables -> charts
TABLE = re.compile(r"((?:^[ \t]*\|.*\|[ \t]*\n?){3,})", re.M)
SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
NUMBER = re.compile(r"^[~≈<>]?\s*[₹$€£¥]?\s*(-?\d[\d,]*(?:\.\d+)?|-?\.\d+)\s*(%|(?:k|m|bn|b|cr|crore|l|lakh|lakhs|"
                    r"million|billion|thousand|x)(?![a-z]))?\s*[a-zA-Z/°%³²]*\s*$", re.I)
MULTIPLIER = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9,
              "l": 1e5, "lakh": 1e5, "lakhs": 1e5, "cr": 1e7, "crore": 1e7}
TIME_HEADER = re.compile(r"\b(year|yr|date|month|quarter|qtr|period|week|day|time|fy)\b", re.I)
TIME_VALUE = re.compile(r"^((19|20)\d{2}(-\d{2})?|q[1-4].*|fy\s?\d{2,4}.*|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|"
                        r"nov|dec)[a-z]*\.?(\s+\d{2,4})?|\d{4}-\d{2}(-\d{2})?|h[12]\s?\d{2,4}|week\s?\d+)$", re.I)


@dataclass
class ChartData:
    frame: pd.DataFrame        # index = labels, columns = numeric series
    label: str                 # name of the label column
    time_like: bool            # labels are years/months/quarters -> line chart
    share_like: bool           # one series that adds up to ~100% -> donut chart
    title: str = ""

    @property
    def default_kind(self) -> str:
        if self.share_like:
            return "Donut"
        return "Line" if self.time_like and len(self.frame) >= 3 else "Bar"


def parse_number(cell: str) -> float | None:
    cell = (cell or "").strip().replace("**", "").replace("−", "-")
    m = NUMBER.match(cell)
    if not m:
        return None
    value = float(m.group(1).replace(",", ""))
    unit = (m.group(2) or "").lower()
    return value * MULTIPLIER.get(unit, 1)


def _cells(row: str) -> list[str]:
    row = row.strip()
    row = row[1:] if row.startswith("|") else row
    row = row[:-1] if row.endswith("|") else row
    return [c.strip().replace("**", "") for c in row.split("|")]


def extract_tables(markdown: str) -> list[pd.DataFrame]:
    tables = []
    for block in TABLE.findall(markdown or ""):
        rows = [r for r in block.strip().splitlines() if r.strip()]
        if len(rows) < 3 or not SEPARATOR.match(rows[1]):
            continue
        header = _cells(rows[0])
        body = [_cells(r) for r in rows[2:]]
        body = [r + [""] * (len(header) - len(r)) if len(r) < len(header) else r[:len(header)] for r in body]
        if header and body:
            names = _unique([h or f"Col{i + 1}" for i, h in enumerate(header)])
            tables.append(pd.DataFrame(body, columns=names))
    return tables


def _unique(names):
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return out


def chart_data(df: pd.DataFrame) -> ChartData | None:
    """Return chart-ready data if the table has labels + at least one numeric column, else None."""
    if df is None or len(df) < 2 or len(df.columns) < 2 or len(df) > 60:
        return None
    numeric = {}
    for col in df.columns:
        values = [parse_number(v) for v in df[col]]
        ok = sum(v is not None for v in values)
        if ok >= max(2, int(0.7 * len(values))):
            numeric[col] = values

    label = next((c for c in df.columns if c not in numeric), None)
    if label is None:                               # all numeric: use a time-like column as labels
        label = next((c for c in df.columns if TIME_HEADER.search(c)), df.columns[0])
        numeric.pop(label, None)
    elif TIME_HEADER.search(label) is None and df.columns[0] in numeric and TIME_HEADER.search(df.columns[0]):
        label = df.columns[0]
        numeric.pop(label, None)
    if not numeric:
        return None

    labels = [str(v).strip() or f"Row {i + 1}" for i, v in enumerate(df[label])]
    frame = pd.DataFrame({c: v for c, v in numeric.items()}, index=pd.Index(_unique(labels), name=label))
    frame = frame.dropna(how="all")
    if len(frame) < 2:
        return None
    # Skip "total" rows: they dwarf the rest of the chart
    frame = frame[~frame.index.str.fullmatch(r"(?i)\s*(grand\s+)?total\s*")]

    time_like = bool(TIME_HEADER.search(label)) or sum(bool(TIME_VALUE.match(x)) for x in frame.index) >= 0.7 * len(frame)
    share_like = False
    if len(frame.columns) == 1:
        col = frame.columns[0]
        total = frame[col].sum(skipna=True)
        is_percent = "%" in col or "share" in col.lower() or all("%" in str(v) for v in df[col])
        share_like = is_percent and 95 <= total <= 105 and (frame[col] >= 0).all() and 2 <= len(frame) <= 12
    return ChartData(frame=frame, label=label, time_like=time_like, share_like=share_like,
                     title=", ".join(map(str, frame.columns[:3])) + f" by {label}")


def charts_for(markdown: str) -> list[ChartData]:
    out = []
    for df in extract_tables(markdown):
        cd = chart_data(df)
        if cd is not None:
            out.append(cd)
    return out


# ---------------------------------------------------------------------- formatting fallback
STRUCTURE = re.compile(r"^\s*(#{1,6}\s|[-*•]\s|\d+[.)]\s|\|)", re.M)
STEP_WORDS = re.compile(r"\b(first|firstly|second|secondly|then|next|after that|finally|lastly|step)\b", re.I)


def ensure_structure(text: str, title: str = "Answer") -> str:
    """If the model replied with one plain block of text, turn it into a heading + summary + list.
    Already-formatted answers (headings, bullets, numbered lists, tables) are returned unchanged."""
    text = (text or "").strip()
    if not text or STRUCTURE.search(text) or "```" in text:
        return text
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", " ".join(text.split())) if s.strip()]
    if len(sentences) < 3:
        return text                                     # short answers read fine as they are
    lead, rest = sentences[0], sentences[1:]
    numbered = len(STEP_WORDS.findall(text)) >= 2
    if numbered:
        items = "\n".join(f"{i}. {s}" for i, s in enumerate(rest, 1))
        section = "### Steps"
    else:
        items = "\n".join(f"- {s}" for s in rest)
        section = "### Key points"
    return f"### {title}\n\n**{lead}**\n\n{section}\n\n{items}"

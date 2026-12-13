"""Draws an AI answer: Markdown, Mermaid diagrams (validated) and auto-charts from tables."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core.rich import ChartData, charts_for, split_segments

PALETTE = ["#8b5cf6", "#22d3ee", "#f59e0b", "#10b981", "#f43f5e", "#60a5fa", "#a3e635", "#e879f9"]
CHART_KINDS = ["Bar", "Line", "Area", "Donut"]


def render_answer(content: str, key: str, charts: bool = True, diagrams: bool = True):
    chart_no = 0
    for i, seg in enumerate(split_segments(content)):
        if seg.kind == "mermaid":
            if diagrams:
                render_mermaid(seg.text, seg.valid, f"{key}_m{i}")
            else:
                st.code(seg.text, language="text")
            continue
        st.markdown(seg.text)
        if charts:
            for cd in charts_for(seg.text):
                render_chart(cd, f"{key}_c{chart_no}")
                chart_no += 1


# ---------------------------------------------------------------------- Mermaid
def render_mermaid(code: str, valid: bool, key: str):
    if not valid:
        # Never show a raw mermaid.js error: show the source as code instead
        st.caption("🧩 The model's diagram had invalid syntax, so its source is shown instead.")
        st.code(code, language="text")
        return
    with st.container(border=True):
        st.caption("🧩 Diagram")
        try:
            if hasattr(st, "mermaid_chart"):
                st.mermaid_chart(code)
            else:
                _mermaid_html(code)
        except Exception:
            st.code(code, language="text")
        with st.expander("Diagram source"):
            st.code(code, language="text")


def _mermaid_html(code: str):
    """Fallback for older Streamlit versions: render with mermaid.js and show source if it fails."""
    height = min(900, 160 + 48 * code.count("\n"))
    safe = code.replace("</", "<\\/")
    components.html(f"""
    <div id="d" style="font-family:sans-serif;color:#e5e7eb"></div>
    <script type="module">
      import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
      mermaid.initialize({{startOnLoad:false, theme:"dark", securityLevel:"strict"}});
      const src = {safe!r};
      try {{ await mermaid.parse(src);
             const {{svg}} = await mermaid.render("g", src); document.getElementById("d").innerHTML = svg; }}
      catch (e) {{ const pre = document.createElement("pre"); pre.textContent = src;
                   document.getElementById("d").appendChild(pre); }}
    </script>""", height=height, scrolling=True)


# ---------------------------------------------------------------------- charts
def _similar_scale(frame: pd.DataFrame) -> list[str]:
    """Series whose values are on a similar scale to the first one (so none of them looks flat)."""
    cols = list(frame.columns)
    ref = frame[cols[0]].abs().max() or 1
    picked = [c for c in cols if 1 / 20 <= ((frame[c].abs().max() or 1) / ref) <= 20]
    return picked[:4] or cols[:1]


def render_chart(cd: ChartData, key: str):
    with st.container(border=True):
        top = st.columns([3, 2])
        top[0].markdown(f"**📊 {cd.title}**")
        kinds = CHART_KINDS if len(cd.frame.columns) == 1 and (cd.frame.iloc[:, 0] >= 0).all() else CHART_KINDS[:3]
        kind = top[1].segmented_control("Chart type", kinds, default=cd.default_kind if cd.default_kind in kinds else "Bar",
                                        key=f"{key}_kind", label_visibility="collapsed") or cd.default_kind
        series = list(cd.frame.columns)
        if len(series) > 1:
            series = st.pills("Series", series, selection_mode="multi", default=_similar_scale(cd.frame),
                              key=f"{key}_series", label_visibility="collapsed") or series[:1]
        _draw(cd, kind, series, key)
        st.caption("Auto-generated from the table above · hover for values")


def _draw(cd: ChartData, kind: str, series: list[str], key: str):
    df = cd.frame[series].reset_index()
    label = cd.label
    long = df.melt(id_vars=label, var_name="Series", value_name="Value").dropna()
    order = list(cd.frame.index)
    color = alt.Color("Series:N", scale=alt.Scale(range=PALETTE), legend=alt.Legend(orient="bottom", title=None))
    tooltip = [alt.Tooltip(f"{label}:N"), "Series:N", alt.Tooltip("Value:Q", format=",.2f")]
    x = alt.X(f"{label}:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30 if len(order) > 6 else 0))
    y = alt.Y("Value:Q", title=series[0] if len(series) == 1 else None)
    base = alt.Chart(long)

    if kind == "Donut":
        one = long[long["Series"] == series[0]]
        chart = alt.Chart(one).mark_arc(innerRadius=70, cornerRadius=4).encode(
            theta="Value:Q", color=alt.Color(f"{label}:N", sort=order, scale=alt.Scale(range=PALETTE),
                                             legend=alt.Legend(orient="right", title=None)),
            tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip("Value:Q", format=",.2f")])
    elif kind == "Line":
        chart = base.mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=3).encode(x=x, y=y, color=color, tooltip=tooltip)
    elif kind == "Area":
        chart = base.mark_area(opacity=0.45, line=True).encode(x=x, y=y, color=color, tooltip=tooltip)
    else:
        enc = dict(x=x, y=y, color=color, tooltip=tooltip)
        if len(series) > 1:
            enc["xOffset"] = "Series:N"
        chart = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(**enc)

    chart = chart.properties(height=320).configure_view(strokeWidth=0)
    try:
        st.altair_chart(chart, width="stretch", key=f"{key}_chart")
    except TypeError:                                   # older Streamlit
        st.altair_chart(chart, use_container_width=True)

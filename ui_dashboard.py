"""📈 Analytics view: KPIs and charts for this session's usage."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from core import analytics as A

FEATURE_COLORS = alt.Scale(domain=list(A.FEATURE_NAMES.values()),
                           range=["#8b5cf6", "#22d3ee", "#f59e0b", "#10b981"])
SOURCE_COLORS = alt.Scale(domain=["Model", "Cache", "Error"], range=["#8b5cf6", "#22d3ee", "#f43f5e"])


def _show(chart, key):
    chart = chart.configure_view(strokeWidth=0).configure_axis(gridOpacity=0.15)
    try:
        st.altair_chart(chart, width="stretch", key=key)
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def render(events: list[dict], llm_stats: dict, cache_tokens_saved: int):
    s = A.summary(events)
    st.markdown("### 📈 Session analytics")
    st.caption("Live usage for this browser session. Data is cleared when the session ends.")

    # ---------------- KPI cards
    r1 = st.columns(4)
    r1[0].metric("User requests", s["requests"], help="Questions/tasks you sent")
    r1[1].metric("API calls", s["api_calls"], help="Calls to Groq, incl. prompt fixing, web search, retries")
    r1[2].metric("Tokens consumed", f"{s['tokens']:,}", help=f"Avg {s['avg_tokens']:,.0f} per model answer")
    r1[3].metric("Avg latency", f"{s['avg_latency']:.2f}s", help=f"95th percentile: {s['p95_latency']:.2f}s")
    r2 = st.columns(4)
    r2[0].metric("Cache hits", s["cache_hits"], help=f"{s['cache_rate']}% of requests · ≈{cache_tokens_saved:,} tokens saved")
    r2[1].metric("Summarizations", s["by_feature"]["summarize"])
    r2[2].metric("Fact-checks", s["by_feature"]["factcheck"])
    r2[3].metric("Paragraphs created", s["by_feature"]["create"])

    if not events:
        st.info("No requests yet. Go back to **Chat**, ask something, and the charts will appear here.", icon="📭")
        return

    tl = A.timeline(events)
    fc = A.feature_counts(events)
    tooltip = ["n:O", "time:N", "feature_name:N", "source:N", alt.Tooltip("tokens:Q", format=","),
               alt.Tooltip("latency:Q", format=".2f"), "model:N"]

    # ---------------- requests by feature + cache
    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True):
        st.markdown("**Requests by feature**")
        bars = alt.Chart(fc).mark_bar(cornerRadiusEnd=5, height=26).encode(
            y=alt.Y("Feature:N", sort=list(A.FEATURE_NAMES.values()), title=None),
            x=alt.X("Requests:Q", title=None, axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Feature:N", scale=FEATURE_COLORS, legend=None),
            tooltip=["Feature", "Requests", alt.Tooltip("Tokens:Q", format=","), "Cached"])
        labels = bars.mark_text(align="left", dx=6, color="#e5e7eb").encode(text="Requests:Q")
        _show((bars + labels).properties(height=200), "dash_features")
    with c2, st.container(border=True):
        st.markdown("**Cache hits vs model calls**")
        src = tl["source"].value_counts().rename_axis("Source").reset_index(name="Requests")
        donut = alt.Chart(src).mark_arc(innerRadius=55, cornerRadius=4).encode(
            theta="Requests:Q", color=alt.Color("Source:N", scale=SOURCE_COLORS, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Source", "Requests"])
        center = alt.Chart(pd.DataFrame({"t": [f"{s['cache_rate']:.0f}%"]})).mark_text(
            fontSize=22, fontWeight="bold", color="#22d3ee").encode(text="t:N")
        _show((donut + center).properties(height=200), "dash_cache")

    # ---------------- tokens
    with st.container(border=True):
        st.markdown("**Tokens consumed per request**  ·  bars = each request, line = running total")
        base = alt.Chart(tl).encode(x=alt.X("n:O", title="Request #", axis=alt.Axis(labelAngle=0)))
        per = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, opacity=0.9).encode(
            y=alt.Y("tokens:Q", title="Tokens per request"),
            color=alt.Color("feature_name:N", scale=FEATURE_COLORS, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=tooltip)
        cum = base.mark_line(color="#f8fafc", strokeDash=[4, 3], point=True).encode(
            y=alt.Y("cumulative_tokens:Q", title="Running total"), tooltip=tooltip)
        _show(alt.layer(per, cum).resolve_scale(y="independent").properties(height=280), "dash_tokens")

    # ---------------- latency
    with st.container(border=True):
        st.markdown(f"**Latency per request**  ·  dashed line = average ({s['avg_latency']:.2f}s, cache hits excluded)")
        live = tl[tl["source"] == "Model"]
        pts = alt.Chart(tl).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), color="#8b5cf6").encode(
            x=alt.X("n:O", title="Request #", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("latency:Q", title="Seconds", axis=alt.Axis(format=".1f"), scale=alt.Scale(zero=True)),
            tooltip=tooltip)
        dots = alt.Chart(tl).mark_point(size=90, filled=True).encode(
            x="n:O", y="latency:Q", color=alt.Color("source:N", scale=SOURCE_COLORS, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=tooltip)
        layers = [pts, dots]
        if len(live):
            layers.append(alt.Chart(pd.DataFrame({"avg": [s["avg_latency"]]})).mark_rule(
                color="#f59e0b", strokeDash=[6, 4], size=2).encode(y="avg:Q"))
        _show(alt.layer(*layers).properties(height=260), "dash_latency")

    # ---------------- requests over time + tokens by feature
    c3, c4 = st.columns(2)
    with c3, st.container(border=True):
        st.markdown("**Requests over the session**")
        area = alt.Chart(tl).mark_area(line={"color": "#22d3ee"}, color=alt.Gradient(
            gradient="linear", stops=[alt.GradientStop(color="rgba(34,211,238,0.05)", offset=0),
                                      alt.GradientStop(color="rgba(34,211,238,0.45)", offset=1)],
            x1=1, x2=1, y1=1, y2=0), interpolate="step-after").encode(
            x=alt.X("time:N", sort=None, title="Time"), y=alt.Y("cumulative_requests:Q", title="Requests"),
            tooltip=["time:N", "cumulative_requests:Q", "feature_name:N"])
        _show(area.properties(height=220), "dash_over_time")
    with c4, st.container(border=True):
        st.markdown("**Tokens by feature**")
        tok = fc[fc["Tokens"] > 0]
        if tok.empty:
            st.caption("No tokens used yet (all answers came from cache).")
        else:
            pie = alt.Chart(tok).mark_arc(innerRadius=55, cornerRadius=4).encode(
                theta="Tokens:Q", color=alt.Color("Feature:N", scale=FEATURE_COLORS,
                                                  legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Feature", alt.Tooltip("Tokens:Q", format=",")])
            _show(pie.properties(height=220), "dash_tok_feature")

    # ---------------- errors + raw log
    errs = tl[tl["status"] == "error"]
    if len(errs):
        with st.container(border=True):
            st.markdown("**Errors by type**")
            ec = errs["error_code"].value_counts().rename_axis("Error").reset_index(name="Count")
            _show(alt.Chart(ec).mark_bar(color="#f43f5e", cornerRadiusEnd=4).encode(
                y=alt.Y("Error:N", sort="-x", title=None), x=alt.X("Count:Q", axis=alt.Axis(tickMinStep=1)),
                tooltip=["Error", "Count"]).properties(height=max(80, 32 * len(ec))), "dash_errors")

    with st.expander(f"Request log ({len(tl)})"):
        view = tl[["n", "time", "feature_name", "source", "model", "tokens", "api_calls", "latency", "error_code"]]
        view = view.rename(columns={"n": "#", "feature_name": "Feature", "source": "Answered by", "model": "Model",
                                    "tokens": "Tokens", "api_calls": "API calls", "latency": "Latency (s)",
                                    "error_code": "Error", "time": "Time"})
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button("Download CSV", view.to_csv(index=False), "nova-usage.csv", icon="⬇️")
    st.caption(f"Groq totals this session: {llm_stats.get('requests', 0)} calls · "
               f"{llm_stats.get('retries', 0)} retries · {llm_stats.get('fallbacks', 0)} model fallbacks")

"""Session analytics: one event per user request, plus summaries for the dashboard.
No Streamlit here, so it can be unit-tested."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

FEATURE_NAMES = {"qa": "Ask (Q&A)", "summarize": "Summarize", "create": "Create paragraph",
                 "factcheck": "Fact-check"}
COLUMNS = ["n", "time", "feature", "feature_name", "auto", "status", "error_code", "cached", "model",
           "tokens", "api_calls", "latency"]


def make_event(n: int, feature: str, auto: bool, status: str, cached: bool, model: str,
               tokens: int, api_calls: int, latency: float, error_code: str = "") -> dict:
    return {"n": n, "time": datetime.now().strftime("%H:%M:%S"), "feature": feature,
            "feature_name": FEATURE_NAMES.get(feature, feature), "auto": auto, "status": status,
            "error_code": error_code, "cached": cached, "model": model or "–", "tokens": int(tokens or 0),
            "api_calls": int(api_calls or 0), "latency": round(float(latency or 0), 2)}


def to_frame(events: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(events, columns=COLUMNS) if events else pd.DataFrame(columns=COLUMNS)


def summary(events: list[dict]) -> dict:
    df = to_frame(events)
    ok = df[df["status"] == "ok"]
    live = ok[~ok["cached"].astype(bool)]                  # answered by the model (not cache)
    counts = {k: int((df["feature"] == k).sum()) for k in FEATURE_NAMES}
    total = len(df)
    hits = int(df["cached"].astype(bool).sum())
    return {
        "requests": total,
        "api_calls": int(df["api_calls"].sum()) if total else 0,
        "tokens": int(df["tokens"].sum()) if total else 0,
        "avg_tokens": round(float(live["tokens"].mean()), 0) if len(live) else 0,
        "avg_latency": round(float(live["latency"].mean()), 2) if len(live) else 0.0,
        "p95_latency": round(float(live["latency"].quantile(0.95)), 2) if len(live) else 0.0,
        "cache_hits": hits,
        "cache_rate": round(100 * hits / total, 1) if total else 0.0,
        "errors": int((df["status"] == "error").sum()),
        "by_feature": counts,
    }


def feature_counts(events: list[dict]) -> pd.DataFrame:
    """Every feature is listed, even with 0 requests, so the chart always shows all four."""
    df = to_frame(events)
    rows = []
    for key, name in FEATURE_NAMES.items():
        part = df[df["feature"] == key]
        rows.append({"Feature": name, "Requests": len(part), "Tokens": int(part["tokens"].sum()) if len(part) else 0,
                     "Cached": int(part["cached"].astype(bool).sum()) if len(part) else 0})
    return pd.DataFrame(rows)


def timeline(events: list[dict]) -> pd.DataFrame:
    df = to_frame(events).copy()
    if df.empty:
        return df
    df["cumulative_tokens"] = df["tokens"].cumsum()
    df["cumulative_requests"] = range(1, len(df) + 1)
    df["source"] = df.apply(lambda r: "Error" if r["status"] == "error" else ("Cache" if r["cached"] else "Model"),
                            axis=1)
    return df

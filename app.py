"""Nova AI Assistant — Streamlit front end.
Run locally:   streamlit run app.py
All the AI logic lives in core/ ; this file only draws the UI."""

from __future__ import annotations

import time
import uuid
from datetime import datetime

import streamlit as st

import ui_dashboard
import ui_render
import ui_style as ui
from core import analytics, prompts
from core.assistant import Assistant, fact_check_markdown
from core.cache import ResponseCache
from core.config import (APP_NAME, APP_VERSION, LENGTHS, PREFERRED_MODELS, REQUEST_TIMEOUT, SUMMARY_STYLES, TONES,
                         WEB_SEARCH_MODELS, Settings)
from core.errors import AppError, classify, make_error
from core.factcheck import wikipedia_reachable
from core.llm import LLMClient, LLMResult
from core.logger import MemoryHandler, get_logger
from core.memory import SessionMemory
from core.rich import ensure_structure, stream_safe

st.set_page_config(page_title=APP_NAME, page_icon="✨", layout="centered", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)


# ====================================================================== session state
def init_state():
    ss = st.session_state
    if "sid" in ss:
        return
    ss.sid = uuid.uuid4().hex[:8]                 # per-tab session id (for logs)
    ss.log_handler = MemoryHandler()
    ss.memory = SessionMemory()                   # name + conversation, this session only
    ss.cache = ResponseCache()                    # this session only, never shared between users
    ss.messages = []                              # what is drawn in the chat
    ss.llm = None
    ss.connected_key = None
    ss.health = {}
    ss.pending = None                             # (text, feature) waiting to run
    ss.last_request = None
    ss.events = []                                # one entry per request, for the Analytics view


init_state()
ss = st.session_state
log = get_logger(ss.sid, ss.log_handler)


# ====================================================================== sidebar
def connect(api_key: str):
    api_key = (api_key or "").strip()
    if not api_key:
        ss.health = {"error": make_error("MISSING_KEY").__dict__}
        return
    if not api_key.startswith("gsk_"):
        ss.health = {"error": make_error("KEY_FORMAT").__dict__}
        return
    start = time.time()
    try:
        llm = LLMClient(api_key, log, timeout=REQUEST_TIMEOUT)
        models = llm.verify()
        if not models:
            raise make_error("MODEL_NOT_FOUND", "Key works but no chat models are available")
        ss.llm, ss.connected_key = llm, api_key
        ss.health = {"groq": True, "latency": round(time.time() - start, 2), "models": len(models),
                     "wikipedia": wikipedia_reachable(), "checked": datetime.now().strftime("%H:%M:%S")}
        st.toast(f"Connected · {len(models)} models available", icon="✅")
        log.info("Connected (%d models)", len(models))
    except Exception as e:
        err = classify(e)
        ss.llm, ss.connected_key = None, None
        ss.health = {"error": err.__dict__}
        log.error("Connect failed: %s", err)


with st.sidebar:
    st.markdown(f"### ✨ {APP_NAME}")
    st.caption(f"v{APP_VERSION} · powered by Groq")

    st.markdown("##### 🔐 Connection")
    key_input = st.text_input("Groq API key", type="password", placeholder="gsk_...", key="api_key",
                              help="Free key at console.groq.com/keys. Kept only in this browser session.")
    if st.button("Connect", type="primary", use_container_width=True, icon="🔌"):
        with st.spinner("Checking key and services…"):
            connect(key_input)

    h = ss.health
    if ss.llm:
        if key_input.strip() and key_input.strip() != ss.connected_key:
            st.warning("Key changed — click Connect to use the new key.", icon="🔁")
        st.markdown(ui.chips([("Groq ✓", "ok"), (f"{h.get('models', 0)} models", ""),
                              ("Wikipedia ✓" if h.get("wikipedia") else "Wikipedia ✗",
                               "ok" if h.get("wikipedia") else "warn")]), unsafe_allow_html=True)
        st.caption(f"Checked {h.get('checked')} · {h.get('latency')}s")
    elif h.get("error"):
        st.markdown(ui.error_card(h["error"]), unsafe_allow_html=True)
    else:
        st.caption("Not connected")

    st.markdown("##### ⚙️ Settings")
    models = ss.llm.available if ss.llm else PREFERRED_MODELS
    model = st.selectbox("Model", models, index=0, key="model",
                         help="If this model fails, the app automatically switches to the next one.")
    length = st.segmented_control("Answer length", list(LENGTHS), default="Long", key="length") or "Long"
    structured = st.toggle("Structured output", True, key="structured",
                           help="Professional layout: headings, sub-headings, bullet points, tables.")
    auto_charts = st.toggle("Auto-charts from tables", True, key="auto_charts",
                            help="Any table with numbers in an answer is also drawn as a chart.")
    diagrams = st.toggle("Diagrams (Mermaid)", True, key="diagrams",
                         help="Lets the AI add a flow diagram when a process is easier to see as a picture.")
    tone = st.selectbox("Writing tone (Create)", TONES, key="tone")
    summary_style = st.selectbox("Summary style", SUMMARY_STYLES, key="summary_style")

    with st.expander("Advanced"):
        reasoning = st.select_slider("Reasoning depth", ["low", "medium", "high"], value="low", key="reasoning",
                                     help="Low = fastest and fewest tokens. Applies to GPT-OSS models.")
        temperature = st.slider("Creativity", 0.0, 1.0, 0.5, 0.1, key="temperature")
        auto_fix = st.toggle("Auto-fix typos & vague prompts", True, key="auto_fix")
        use_cache = st.toggle("Cache answers (saves tokens)", True, key="use_cache")
        web_search = st.toggle("Live web search for fact-checks", True, key="web_search",
                               help="Uses Groq browser search (GPT-OSS models only). Wikipedia is always used.")
        stream = st.toggle("Stream answers", True, key="stream")
        debug = st.toggle("Debug mode", False, key="debug")
        timeout = st.slider("Request timeout (s)", 10, 90, REQUEST_TIMEOUT, 5, key="timeout")

    st.markdown("##### 🧠 Session memory")
    mem: SessionMemory = ss.memory
    st.caption(f"Name: **{mem.user_name or 'not told yet'}** · {len(mem.turns) // 2} turns remembered"
               + (" · older turns summarized" if mem.summary else ""))
    c1, c2 = st.columns(2)
    if c1.button("New chat", use_container_width=True, icon="🧹"):
        ss.messages, ss.pending = [], None
        mem.clear()
        log.info("New chat")
        st.rerun()
    if c2.button("Clear cache", use_container_width=True, icon="🗑️"):
        ss.cache.clear()
        st.toast("Cache cleared")
    if ss.messages:
        export = "\n\n".join(f"**{'You' if m['role'] == 'user' else 'Nova'}:** {m.get('content', '')}"
                             for m in ss.messages)
        st.download_button("Export chat (.md)", export, file_name="nova-chat.md", use_container_width=True, icon="⬇️")
    st.caption("🔒 Your key, name and chat stay in this browser session and are erased when it ends.")

settings = Settings(model=model, reasoning=reasoning, length=length, temperature=temperature, tone=tone,
                    summary_style=summary_style, auto_fix=auto_fix, use_cache=use_cache, web_search=web_search,
                    stream=stream, debug=debug, request_timeout=timeout, structured=structured,
                    auto_charts=auto_charts, diagrams=diagrams)
if ss.llm:
    ss.llm.timeout = timeout


# ====================================================================== header + metrics
st.markdown(ui.hero(mem.user_name, APP_NAME), unsafe_allow_html=True)

view = "chat"
if ss.llm:
    summ = analytics.summary(ss.events)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Requests", summ["requests"], help=f"{summ['api_calls']} Groq API calls")
    c2.metric("Tokens used", f"{summ['tokens']:,}")
    c3.metric("Cache hits", summ["cache_hits"], help=f"≈{ss.cache.tokens_saved:,} tokens saved")
    c4.metric("Avg latency", f"{summ['avg_latency']:.1f}s" if summ["requests"] else "–")
    view = st.segmented_control("View", ["chat", "analytics"], default="chat", key="view",
                                format_func=lambda v: {"chat": "💬 Chat", "analytics": "📈 Analytics"}[v],
                                label_visibility="collapsed") or "chat"
    if view == "analytics":
        ui_dashboard.render(ss.events, ss.llm.stats, ss.cache.tokens_saved)
        st.stop()

feature_keys = list(prompts.FEATURES)
feature = st.segmented_control("Feature", feature_keys, format_func=lambda k: prompts.FEATURES[k]["label"],
                               default="auto", key="feature", label_visibility="collapsed") or "auto"
st.caption(prompts.FEATURES[feature]["help"])

if not ss.llm:
    cols = st.columns(3)
    for col, (n, title, body) in zip(cols, [
            ("STEP 1", "Get a key", "Create a free API key at console.groq.com/keys"),
            ("STEP 2", "Connect", "Paste it in the sidebar and click Connect"),
            ("STEP 3", "Start", "Pick a feature and type. Tell me your name if you like!")]):
        col.markdown(f'<div class="step-card"><div class="n">{n}</div><b>{title}</b><br>'
                     f'<span style="opacity:.75">{body}</span></div>', unsafe_allow_html=True)
    st.stop()

assistant = Assistant(ss.llm, mem, ss.cache, log)


# ====================================================================== rendering
def render_assistant(msg: dict, idx: int):
    routed = msg.get("feature")
    if msg.get("auto_routed") and routed:
        st.markdown(ui.chips([(f"Auto → {prompts.FEATURES[routed]['label']}", "")]), unsafe_allow_html=True)
    for note in msg.get("notices", []):
        st.caption(note)

    if msg.get("factcheck") or msg.get("content"):
        with st.container(border=True):            # every answer sits in its own formatted card
            try:
                if msg.get("factcheck"):
                    render_factcheck(msg["factcheck"])
                else:
                    content = msg["content"]
                    if settings.structured and msg.get("feature") in ("qa", "create", "summarize") and not msg.get("error"):
                        content = ensure_structure(content)    # plain text -> heading + bullets / numbered list
                    ui_render.render_answer(content, key=msg["id"], charts=settings.auto_charts,
                                            diagrams=settings.diagrams)
            except Exception as exc:               # a display problem must never crash the app
                log.error("Render failed for message %s: %s", msg.get("id"), exc)
                st.markdown(msg.get("content", ""))
                st.caption("⚠️ Some formatting (chart or diagram) couldn't be shown for this answer.")

    if msg.get("truncated"):
        st.caption("✂️ The answer hit the length limit. Choose a longer answer length for more.")
    if msg.get("error"):
        st.markdown(ui.error_card(msg["error"]), unsafe_allow_html=True)
        if settings.debug and msg["error"].get("details"):
            with st.expander("Technical details"):
                st.code(msg["error"]["details"])
        if msg.get("retry") and st.button("Retry", key=f"retry_{msg['id']}", icon="🔄"):
            ss.messages = ss.messages[:idx - 1]       # remove the failed question + answer
            ss.pending = tuple(msg["retry"])
            st.rerun()

    meta = msg.get("meta")
    if meta:
        items = [(meta.get("model", ""), "")]
        if meta.get("cached"):
            items.append(("⚡ from cache · 0 tokens", "cache"))
        else:
            est = "~" if meta.get("estimated") else ""
            items += [(f"{est}{meta.get('tokens', 0):,} tokens", ""), (f"{meta.get('latency', 0)}s", "")]
        st.markdown(ui.chips(items), unsafe_allow_html=True)
        fb = st.feedback("thumbs", key=f"fb_{msg['id']}")
        if fb is not None and not msg.get("feedback_logged"):
            msg["feedback_logged"] = True
            log.info("Feedback on message %d: %s", idx, "👍" if fb == 1 else "👎")
    if settings.debug and msg.get("debug"):
        with st.expander("🐞 Debug"):
            st.json(msg["debug"])


def render_factcheck(fc: dict):
    st.markdown(ui.verdict_card(fc), unsafe_allow_html=True)
    stance_icon = {"supports": "👍 supports", "refutes": "👎 refutes", "context": "ℹ️ context"}
    if fc.get("evidence"):
        st.markdown("**Evidence used**")
        for ev in fc["evidence"]:
            extra = f" · {stance_icon.get(ev['stance'], ev['stance'])}" + (f" — {ev['point']}" if ev.get("point") else "")
            st.markdown(ui.source_link(ev, ui.e(extra)), unsafe_allow_html=True)
    cited = {ev["url"] for ev in fc.get("evidence", [])}
    others = [s for s in fc.get("sources", []) if s["url"] not in cited]
    if others:
        with st.expander(f"Other sources checked ({len(others)})"):
            for src in others:
                st.markdown(ui.source_link(src), unsafe_allow_html=True)
    for note in fc.get("notes", []):
        st.caption(f"ℹ️ {note}")
    st.caption("Fact-checks are AI-assisted. Open the sources to confirm important facts.")


for i, m in enumerate(ss.messages):
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "✨"):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_assistant(m, i)


# ====================================================================== request handling
def handle(text: str, feat: str):
    ss.messages.append({"role": "user", "content": text, "feature": feat, "id": uuid.uuid4().hex[:8]})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(text)

    reply = {"role": "assistant", "feature": feat, "id": uuid.uuid4().hex[:8]}
    with st.chat_message("assistant", avatar="✨"):
        status = st.status("Thinking…", expanded=False)
        t0 = time.time()

        def step(label: str):
            status.update(label=f"{label}…")
            status.write(f"• {label}")

        answer_box = st.empty()
        result = LLMResult()
        tokens_before, calls_before = ss.llm.stats["total_tokens"], ss.llm.stats["requests"]
        try:
            p = assistant.prepare(text, feat, settings, step)
            reply.update(feature=p.feature, auto_routed=p.auto_routed, notices=list(p.notices))
            if p.name_event:
                st.toast(f"Nice to meet you, {mem.user_name}!" if p.name_event.startswith("set:")
                         else "Okay, I've forgotten your name.", icon="👋")
            for note in p.notices:
                st.caption(note)

            key = assistant.cache_key(p, settings)
            hit = ss.cache.get(key) if settings.use_cache else None
            if hit:
                step("Found in cache")
                reply.update({k: v for k, v in hit.items() if k in ("content", "factcheck", "truncated")})
                reply["meta"] = {**hit.get("meta", {}), "cached": True, "latency": 0}
                assistant.remember_cached(p, reply.get("content", ""))
                log.info("Cache hit (%s)", p.feature)
            elif p.feature == "factcheck":
                fc = assistant.fact_check(p, settings, step)
                reply["factcheck"], reply["content"] = fc, fact_check_markdown(fc)
                reply["meta"] = {"model": fc.get("model", settings.model), "tokens": fc["usage"]["total_tokens"],
                                 "latency": round(time.time() - t0, 2)}
                assistant.finish(p, reply["content"], settings, key, {**reply, "usage": fc["usage"]})
            else:
                stream = assistant.answer_stream(p, settings, result, step)
                text_out = ""
                if settings.stream:
                    last_draw = 0.0
                    for piece in stream:                 # live preview; diagrams shown as code until finished
                        text_out += piece
                        if time.time() - last_draw > 0.08:
                            answer_box.markdown(stream_safe(text_out) + " ▌")
                            last_draw = time.time()
                    answer_box.markdown(stream_safe(text_out))
                else:
                    text_out = "".join(stream)
                answer = result.text or text_out
                reply.update(content=answer, truncated=result.truncated,
                             meta={"model": result.model, "tokens": result.usage["total_tokens"],
                                   "estimated": result.usage.get("estimated", False), "latency": result.latency})
                assistant.finish(p, answer, settings, key, {**reply, "usage": result.usage})
            reply["notices"] = list(p.notices)          # includes notes added while generating
            reply["debug"] = {"feature": p.feature, "final_prompt": p.text, "fix": p.fix_note,
                              "messages_sent": assistant.build_messages(p, settings) if p.feature != "factcheck" else "n/a",
                              "attempts": result.attempts}
            status.update(label=f"Done in {time.time() - t0:.1f}s", state="complete")
        except Exception as exc:
            err = classify(exc)
            partial = err.extra.get("partial", "")
            log.error("Request failed: %s | %s", err.code, err.details[:300])
            status.update(label=err.title, state="error")
            reply.update(content=partial, error=err.__dict__ | {"extra": {}},
                         retry=None if err.code.startswith("INPUT_") else (text, feat))
        answer_box.empty()
    ss.messages.append(reply)
    meta = reply.get("meta") or {}
    ss.events.append(analytics.make_event(
        n=len(ss.events) + 1, feature=reply.get("feature", feat) if feat != "auto" or reply.get("auto_routed") else "qa",
        auto=feat == "auto", status="error" if reply.get("error") else "ok", cached=bool(meta.get("cached")),
        model=meta.get("model", ""), tokens=ss.llm.stats["total_tokens"] - tokens_before,
        api_calls=ss.llm.stats["requests"] - calls_before,
        latency=0 if meta.get("cached") else (meta.get("latency") or round(time.time() - t0, 2)),
        error_code=(reply.get("error") or {}).get("code", "")))
    log.info("Event: %s", ss.events[-1])
    ss.last_request = {"feature": feat, "time": datetime.now().isoformat(timespec="seconds")}
    st.rerun()


# Clear Chat button (main area, visible whenever there is a conversation)
if ss.messages:
    left, right = st.columns([4, 1])
    n_q = sum(m["role"] == "user" for m in ss.messages)
    left.caption(f"{n_q} question{'s' if n_q != 1 else ''} in this chat")
    if right.button("Clear Chat", icon="🗑️", use_container_width=True, key="clear_chat_main"):
        ss.messages, ss.pending = [], None
        mem.turns, mem.summary = [], ""                 # forget the conversation, keep your name
        log.info("Chat cleared")
        st.toast("Chat cleared", icon="🗑️")
        st.rerun()

# Example prompts on an empty chat
if not ss.messages and not ss.pending:
    examples = prompts.EXAMPLES.get(feature if feature != "auto" else "qa", [])
    if feature == "auto":
        examples = [prompts.EXAMPLES["qa"][0], prompts.EXAMPLES["create"][0], prompts.EXAMPLES["factcheck"][0]]
    if feature != "summarize":
        st.markdown("###### Try one of these")
        for j, ex in enumerate(examples):
            if st.button(ex, key=f"ex_{feature}_{j}", use_container_width=True):
                ss.pending = (ex, feature)
                st.rerun()
    else:
        st.info("Paste any paragraph, article or notes below. Long documents are summarized in parts automatically.",
                icon="📝")

placeholder = {"qa": "Ask me anything…", "summarize": "Paste the text to summarize…",
               "create": "What should I write about?", "factcheck": "Type a claim to check…",
               "auto": "Ask, paste text, request a paragraph or a fact-check…"}[feature]
typed = st.chat_input(placeholder)

if ss.pending:
    text_in, feat_in = ss.pending
    ss.pending = None
    handle(text_in, feat_in)
elif typed is not None:
    if not typed.strip():                             # empty question: warn, send nothing, no crash
        st.warning("Please type a question before sending — the message was empty.", icon="✏️")
        log.info("Empty input ignored")
    else:
        handle(typed, feature)

# ====================================================================== debug console
if settings.debug:
    with st.expander("🐞 Debug console", expanded=False):
        t1, t2, t3 = st.tabs(["Logs", "Stats", "Memory"])
        with t1:
            st.code("\n".join(list(ss.log_handler.records)[-80:]) or "(no logs yet)", language="log")
        with t2:
            st.json({"llm": ss.llm.stats, "cache": {"items": len(ss.cache), "hits": ss.cache.hits,
                                                     "misses": ss.cache.misses, "tokens_saved": ss.cache.tokens_saved},
                     "dropped_params": {k: list(v) for k, v in ss.llm.dropped_params.items()},
                     "web_search_models": list(WEB_SEARCH_MODELS), "health": ss.health})
        with t3:
            st.json({"user_name": mem.user_name, "summary": mem.summary, "turns": mem.turns})

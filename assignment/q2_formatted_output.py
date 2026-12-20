"""
Question 2 — Readable, formatted AI answers in Streamlit
=======================================================
Problem: answers were shown as one block of unformatted text.

Task 1  Generate an AI response                          -> ask_ai()
Task 2  Display the response using Streamlit             -> chat area at the bottom of the file
Task 3  Use headings, bullet points and numbered lists   -> FORMAT_PROMPT (+ format_fallback() as a safety net)
Task 4  Show the answer inside a formatted container     -> st.container(border=True)
Task 5  Add a Clear Chat button                           -> sidebar "Clear Chat"
(Errors from Question 1 are also handled, so the app never crashes.)

Run:   pip install streamlit groq
       streamlit run q2_formatted_output.py
"""

import re

import streamlit as st
from groq import APIConnectionError, APITimeoutError, AuthenticationError, Groq, RateLimitError

MODEL = "openai/gpt-oss-20b"

# Task 3: tell the model exactly how to format its answer
FORMAT_PROMPT = """You are a helpful assistant. Always format your answer in Markdown like this:
## <Title>
**<One-sentence summary>**
### Key points
- bullet point
- bullet point
### Steps            (only if the question involves a process; use a numbered list)
1. first step
2. second step
### Summary
<one or two short sentences>"""


def ask_ai(api_key, question):
    """Task 1: get the answer. Returns (answer, error_message)."""
    try:
        client = Groq(api_key=api_key, timeout=30, max_retries=2)
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": FORMAT_PROMPT}, {"role": "user", "content": question}],
            max_completion_tokens=1200,
        )
        return response.choices[0].message.content or "", None
    except AuthenticationError:
        return None, "🔑 Your API key is incorrect. Please check it in the sidebar."
    except APITimeoutError:
        return None, "⌛ The request timed out. Please try again."
    except APIConnectionError:
        return None, "🌐 Can't reach the AI service. Please check your internet connection."
    except RateLimitError:
        return None, "⏳ Too many requests. Please wait a moment and try again."
    except Exception as e:
        return None, f"❗ Something went wrong ({type(e).__name__}). Please try again."


def format_fallback(text):
    """Task 3 safety net: if the model still replied with plain text, add a heading and bullets."""
    if re.search(r"^\s*(#|-|\*|\d+\.)\s", text, re.M):
        return text                                            # already formatted
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    if len(sentences) < 3:
        return text
    bullets = "\n".join(f"- {s}" for s in sentences[1:])
    return f"## Answer\n**{sentences[0]}**\n### Key points\n{bullets}"


# ---------------- page ----------------
st.set_page_config(page_title="Formatted AI Chat", page_icon="🤖")
st.title("🤖 AI Chat — formatted answers")

if "chat" not in st.session_state:
    st.session_state.chat = []          # list of {"question", "answer"}

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    # Task 5: Clear Chat button
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

# Task 2 + Task 4: show every answer in its own bordered container
for item in st.session_state.chat:
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant"):
        with st.container(border=True):
            st.markdown(format_fallback(item["answer"]))

question = st.chat_input("Ask a question...")

if question is not None:
    if not question.strip():
        st.warning("Please type a question first.")
    elif not api_key.strip():
        st.error("Please enter your Groq API key in the sidebar.")
    else:
        with st.spinner("Thinking..."):
            answer, error = ask_ai(api_key.strip(), question.strip())
        if error:
            st.error(error)                                    # meaningful message, no crash
        else:
            st.session_state.chat.append({"question": question.strip(), "answer": answer})
            st.rerun()

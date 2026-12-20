"""Prompts for every feature, kept short to save tokens."""

import re

FEATURES = {
    "auto": {"label": "✨ Auto", "help": "Picks the best feature for what you type"},
    "qa": {"label": "💬 Ask", "help": "Questions & answers, with conversation memory"},
    "summarize": {"label": "📝 Summarize", "help": "Summarize a paragraph, article or notes"},
    "create": {"label": "✍️ Create", "help": "Write a new paragraph on any topic"},
    "factcheck": {"label": "🔎 Fact-check", "help": "Check a claim against trusted sources"},
}

EXAMPLES = {
    "qa": ["What is retrieval-augmented generation, in simple terms?",
           "How do transformers handle long documents?",
           "My name is Praveen. What can you help me with?"],
    "summarize": ["Paste an article, email or report here and I'll summarize it."],
    "create": ["Write a paragraph on how AI improves safety on construction sites",
               "A LinkedIn intro about moving into AI for engineering projects"],
    "factcheck": ["The Great Wall of China is visible from space with the naked eye.",
                  "Water boils at 100 °C at the top of Mount Everest."],
}

BASE = ("You are Nova, a precise and friendly AI assistant. {persona} "
        "Be accurate; if you are not sure, say so instead of guessing. Use Markdown when it helps. "
        "Reply in the user's language.")

TASK = {
    "qa": "Answer the question directly in the first sentence, then add only the most useful detail. "
          "Stay under about {words} words.",
    "create": "Write original, well-structured content on the user's topic in a {tone} tone, about {words} words. "
              "Return only the content, no preamble.",
    "summarize": "Summarize the user's text as {style}. Use only facts in the text; keep names, numbers and "
                 "dates exactly. Stay under about {words} words. Do not add an introduction.",
}

SUMMARY_STYLE_TEXT = {
    "Bullet points": "3-7 concise bullet points",
    "One paragraph": "one clear paragraph",
    "TL;DR (1 line)": "a single-sentence TL;DR",
    "Key takeaways + action items": "'Key takeaways' bullets followed by 'Action items' bullets (or 'None')",
}

PROMPT_FIXER = (
    "You fix user prompts before they go to an assistant. Correct spelling and grammar. If the prompt is vague, "
    "rewrite it into a clear, specific request using the recent context (if any). Keep the user's meaning, "
    "language and any names. Do NOT answer the prompt.\n"
    'Return JSON only: {"fixed": "<improved prompt>", "changed": true/false, "clear": true/false, '
    '"note": "<5-12 word description of what you changed, or empty>"}'
)

MEMORY_COMPRESSOR = ("Summarize this conversation in at most 120 words for the assistant's memory. Keep facts the "
                     "user shared about themselves (name, role, goals, preferences) and key conclusions.")

CHUNK_SUMMARY = "Summarize this part of a longer document in 4-8 dense bullet points. Keep key numbers and names."

FACT_SEARCH = (
    "Fact-check this claim using trusted sources (official/government sites, encyclopedias, scientific bodies, "
    "major news agencies, professional fact-checkers). Prefer primary sources. Report briefly what each source "
    "says about the claim, with its URL.\n\nClaim: {claim}"
)

FACT_VERDICT = (
    "You are a careful fact-checker. Judge the claim ONLY from the numbered evidence below. "
    "Cite sources by their number. If the evidence is missing or weak, use UNVERIFIABLE.\n"
    "Return JSON only:\n"
    '{{"claim": "<claim restated neutrally>", '
    '"verdict": "TRUE|MOSTLY_TRUE|PARTLY_TRUE|MISLEADING|FALSE|UNVERIFIABLE", '
    '"confidence": <0-100>, "summary": "<one sentence verdict explanation>", '
    '"explanation": "<2-4 sentences>", '
    '"evidence": [{{"source": <number>, "stance": "supports|refutes|context", "point": "<what it says>"}}], '
    '"correction": "<the accurate version of the claim, or empty>"}}\n\n'
    "Claim: {claim}\n\nEvidence:\n{evidence}"
)


STRUCTURED_FORMAT = (
    "FORMAT (professional report style, Markdown):\n"
    "- Open with a one-sentence **bold** summary.\n"
    "- Organise the body with `## ` headings and `### ` sub-headings.\n"
    "- Use bullet points, and a numbered list for any steps, sequence or ranking. Bold the key terms. "
    "Keep paragraphs short.\n"
    "- When the answer has numbers, comparisons, rankings, trends or statistics, include a Markdown table: "
    "first column = labels, other columns = plain numbers only (units go in the header, e.g. 'Cost (₹ Cr)', "
    "'Share (%)'). Do not mix text into numeric cells.\n"
    "{diagram_rule}"
    "- Finish with `### Key takeaways` (2-4 bullets)."
)
DIAGRAM_RULE = (
    "- Only if a process, workflow or architecture is clearer as a picture, add ONE Mermaid diagram in a "
    "```mermaid block. Strict syntax: first line `flowchart TD` (or `sequenceDiagram`); every node label in "
    "double quotes, e.g. A[\"Collect data\"] --> B{\"Valid?\"}; edge labels like -->|\"yes\"|; no HTML, no "
    "styles, no %%{init}, no parentheses outside quotes.\n"
)
NO_DIAGRAM_RULE = "- Do not include Mermaid or other diagram code.\n"


def system_prompt(feature: str, persona: str, words: int, tone: str = "", style: str = "",
                  structured: bool = True, diagrams: bool = True) -> str:
    task = TASK.get(feature, TASK["qa"]).format(words=words, tone=tone.lower(),
                                                style=SUMMARY_STYLE_TEXT.get(style, "bullet points"))
    prompt = BASE.format(persona=persona) + "\n" + task
    # Structured layout makes no sense for very short answers or one-line TL;DRs
    if structured and words >= 200 and not (feature == "summarize" and style.startswith("TL;DR")):
        prompt += "\n\n" + STRUCTURED_FORMAT.format(diagram_rule=DIAGRAM_RULE if diagrams else NO_DIAGRAM_RULE)
    elif not diagrams:
        prompt += "\n" + NO_DIAGRAM_RULE
    return prompt


# ---------- Auto mode: pick the feature from the text itself ----------
FACT_HINTS = re.compile(r"\b(fact[- ]?check|is it true|true or false|is this true|verify|debunk|myth|hoax|really true)\b", re.I)
CREATE_HINTS = re.compile(r"^\s*(please\s+)?(write|create|compose|draft|generate|make)\b", re.I)
SUMMARY_HINTS = re.compile(r"^\s*(please\s+)?(summari[sz]e|tl;?dr|give me (a|the) summary)\b", re.I)


def route(text: str) -> str:
    words = len(text.split())
    if FACT_HINTS.search(text):
        return "factcheck"
    if SUMMARY_HINTS.search(text):
        return "summarize"
    if CREATE_HINTS.search(text):
        return "create"
    sentences = len(re.findall(r"[.!?](\s|$)", text))
    if words > 80 or (sentences >= 3 and not text.strip().endswith("?")):
        return "summarize"
    return "qa"


def strip_command(text: str, feature: str) -> str:
    """'Summarize: <text>' -> '<text>', 'Is it true that X?' -> 'X'."""
    if feature == "summarize":
        return re.sub(r"^\s*(please\s+)?(summari[sz]e|tl;?dr)(\s+this)?\s*[:\-]?\s*", "", text, flags=re.I) or text
    if feature == "factcheck":
        t = re.sub(r"^\s*(please\s+)?(fact[- ]?check|verify|is it true that|is it true|true or false)\s*[:\-,]?\s*",
                   "", text, flags=re.I)
        return t.strip() or text
    return text

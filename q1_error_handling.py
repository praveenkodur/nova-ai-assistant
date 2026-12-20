"""
Question 1 — A chatbot that never crashes
=========================================
Problem: the app crashed when the API key was wrong, the internet was down, or the question was empty.

Task 1  Take input from the user                      -> get_question()
Task 2  Check whether the input is empty              -> get_question()
Task 3  Handle API connection errors with try-except  -> ask_ai()
Task 4  Display a meaningful error message            -> ask_ai() returns a friendly message for each error
Task 5  Prevent the application from crashing         -> every error is caught; the loop keeps running

Run:   pip install groq python-dotenv
       python q1_error_handling.py          (put GROQ_API_KEY=gsk_... in a .env file)
"""

import os

from dotenv import load_dotenv
from groq import (APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError, Groq,
                  NotFoundError, RateLimitError)

MODEL = "openai/gpt-oss-20b"


def create_client():
    """Returns a Groq client, or None (with a message) if the key is missing."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        print("❌ No API key found. Add GROQ_API_KEY=your_key to a .env file.")
        return None
    # timeout: don't wait forever when the internet is slow; max_retries: retry short network blips
    return Groq(api_key=api_key, timeout=30, max_retries=2)


def get_question():
    """Task 1 + Task 2: read the question and reject empty input."""
    question = input("\nYou: ")
    if not question.strip():
        print("⚠️  Your question is empty. Please type something.")
        return None
    return question.strip()


def ask_ai(client, question):
    """Task 3 + Task 4: call the API inside try-except and turn every error into a clear message.
    Returns (ok, text)."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": "You are a helpful assistant. Answer clearly."},
                      {"role": "user", "content": question}],
            max_completion_tokens=800,
        )
        answer = response.choices[0].message.content
        if not answer:
            return False, "⚠️  The AI returned an empty answer. Please try again."
        return True, answer

    except AuthenticationError:
        return False, "🔑 Your API key is incorrect. Check GROQ_API_KEY in your .env file."
    except APITimeoutError:                       # must come before APIConnectionError (it is a subclass)
        return False, "⌛ The request timed out. Please try again."
    except APIConnectionError:
        return False, "🌐 Can't connect to the AI service. Please check your internet connection."
    except RateLimitError:
        return False, "⏳ Too many requests. Please wait a few seconds and try again."
    except NotFoundError:
        return False, f"🧩 The model '{MODEL}' is not available. Please choose another model."
    except APIStatusError as e:                   # any other error returned by the API (400, 500, 503 ...)
        return False, f"🛠️ The AI service returned an error (code {e.status_code}). Please try again later."
    except Exception as e:                        # anything unexpected: report it, don't crash
        return False, f"❗ Something unexpected went wrong: {type(e).__name__}. Please try again."


def main():
    """Task 5: the loop catches everything, so the program only ends when the user types 'exit'."""
    print("🤖 AI Chatbot  (type 'exit' to quit)")
    client = create_client()
    if client is None:
        return

    while True:
        try:
            question = get_question()
            if question is None:
                continue                                    # empty input: ask again
            if question.lower() in ("exit", "quit", "bye"):
                print("👋 Goodbye!")
                break
            ok, text = ask_ai(client, question)
            print(f"\nAI: {text}" if ok else f"\n{text}")
        except (KeyboardInterrupt, EOFError):               # Ctrl+C / Ctrl+D
            print("\n👋 Goodbye!")
            break


if __name__ == "__main__":
    main()

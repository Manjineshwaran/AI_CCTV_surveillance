import sys
import time
import subprocess
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage
try:
    from ask_llm import llm
except Exception:
    llm = None

BASE_DIR = Path(__file__).parent
MAIN_SCRIPT = str(BASE_DIR / "main.py")
EVENT_FILE = str(BASE_DIR / "event")

if "proc" not in st.session_state:
    st.session_state.proc = None
if "messages" not in st.session_state:
    st.session_state.messages = []


def is_running():
    p = st.session_state.proc
    return p is not None and p.poll() is None


def start_app():
    if is_running():
        return
    st.session_state.proc = subprocess.Popen(
        [sys.executable, "-u", MAIN_SCRIPT],
        cwd=str(BASE_DIR),
        stdout=None,
        stderr=None,
        text=True,
        creationflags=0,
    )


def stop_app():
    p = st.session_state.proc
    if p is None:
        return
    if p.poll() is None:
        try:
            p.terminate()
        except Exception:
            pass
        for _ in range(20):
            if p.poll() is not None:
                break
            time.sleep(0.1)
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
    st.session_state.proc = None

def ask_with_context(question: str) -> str:
    try:
        with open(EVENT_FILE, "r", encoding="utf-8") as f:
            context = f.read()
    except Exception:
        context = ""

    prompt = f"""
You are analyzing a CCTV video. Use the following info:

{context}

Now answer this question: {question}
"""

    if llm is None:
        return "LLM not available in this environment."

    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        return getattr(resp, "content", "(no response)")
    except Exception as e:
        return f"Error querying LLM: {e}"

st.set_page_config(page_title="CCTV Monitor", page_icon="📹", layout="centered")
st.title("AI CCTV Monitor")

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("Start", use_container_width=True, disabled=is_running()):
        start_app()
        st.toast("Started main.py", icon="✅")
with col2:
    if st.button("Stop", use_container_width=True, disabled=not is_running()):
        stop_app()
        st.toast("Stopped main.py", icon="🛑")
with col3:
    st.metric("Status", "Running" if is_running() else "Stopped")

st.divider()
st.subheader("Chat")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask about the CCTV events..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask_with_context(user_input)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})


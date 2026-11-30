import time
import streamlit as st
from rag import (
    chat,
    answer_with_trace,
    agent_with_trace,
    transcribe_audio,
    text_to_speech,
    make_spoken_summary,
)
from chunker import extract_text
from search import add_document, reset_db

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="🤖", layout="centered")
st.title("Agentic RAG Assistant")
st.caption("Attach PDF/TXT files with +, type your question, or speak using the mic.")

# Sidebar navigation & controls
view = st.sidebar.radio("View", ["💬 Chat", "📊 Evaluation Dashboard"])
mode = st.sidebar.radio("Mode", ["Auto (Agent)", "Strict Document RAG", "General chat"])
voice_reply = st.sidebar.toggle("Speak replies (TTS)", value=True)

LANG_OPTIONS = {"English": "en", "Telugu": "te", "Hindi": "hi", "Auto-detect": "auto"}
voice_lang = LANG_OPTIONS[st.sidebar.selectbox("Voice Language", list(LANG_OPTIONS.keys()))]

st.sidebar.divider()
if st.sidebar.button("Clear Chat", use_container_width=True):
    st.session_state.history = []
    st.session_state.metrics = []
    st.rerun()

if st.sidebar.button("Reset Knowledge Base", use_container_width=True):
    reset_db()
    st.sidebar.success("Reset to notes.txt only!")

if "history" not in st.session_state:
    st.session_state.history = []
if "metrics" not in st.session_state:
    st.session_state.metrics = []


def render_details(sources: list[dict], trace: list[str]):
    if sources:
        with st.expander(f"📚 Source Citations ({len(sources)} chunks)"):
            for i, s in enumerate(sources, 1):
                st.markdown(f"**[{i}] {s['source']}** *(similarity: `{s['score']}`)*")
                st.caption(s["text"])
    if trace:
        with st.expander("🔍 Agent Execution Trace"):
            st.markdown("  \n".join(trace))


# --- VIEW 1: EVALUATION DASHBOARD ---
if view == "📊 Evaluation Dashboard":
    st.subheader("Live Session Metrics")
    m = st.session_state.metrics
    if not m:
        st.info("Ask a few questions in Chat (or run the benchmark below) to see live metrics.")
    else:
        rag_runs = [x for x in m if x["avg_score"] is not None]
        avg_lat = round(sum(x["latency"] for x in m) / len(m), 2)
        abst_rate = round(100 * sum(1 for x in rag_runs if x["abstained"]) / len(rag_runs), 1) if rag_runs else 0.0
        avg_rel = round(sum(x["avg_score"] for x in rag_runs) / len(rag_runs), 3) if rag_runs else 0.0
        precision = round(100 * sum(1 for x in rag_runs if not x["abstained"]) / len(rag_runs), 1) if rag_runs else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Retrieval Precision", f"{precision}%")
        c2.metric("Avg Relevance Score", f"{avg_rel}")
        c3.metric("Avg Response Time", f"{avg_lat}s")
        c4.metric("Abstention Rate", f"{abst_rate}%")
        st.dataframe(m, use_container_width=True)

    st.divider()
    st.subheader("Quick Benchmark Suite")
    if st.button("Run 4-Query Benchmark"):
        bench_queries = [
            ("What is an AI agent?", True),
            ("What are Thota Gopi Sai's technical skills?", True),
            ("Who won the 2024 FIFA World Cup?", False),
            ("What is Apple's stock price today?", False),
        ]
        results = []
        with st.spinner("Running evaluation queries..."):
            for q, expect_answer in bench_queries:
                res = answer_with_trace(q)
                passed = (not res["abstained"]) == expect_answer
                results.append({
                    "Query": q,
                    "Expected": "Answer" if expect_answer else "Abstain",
                    "Actual": "Abstained" if res["abstained"] else "Answered",
                    "Avg Score": res["avg_score"],
                    "Latency (s)": res["latency"],
                    "Pass": "✅" if passed else "❌",
                })
        st.dataframe(results, use_container_width=True)

# --- VIEW 2: CHAT ---
else:
    sample_question = None
    if not st.session_state.history:
        st.markdown("**Try a quick prompt:**")
        col1, col2, col3 = st.columns(3)
        if col1.button("What is an AI agent?", use_container_width=True):
            sample_question = "What is an AI agent according to my documents?"
        if col2.button("Gopi's skills & projects", use_container_width=True):
            sample_question = "What are Thota Gopi Sai's technical skills and projects?"
        if col3.button("Test guardrail", use_container_width=True):
            sample_question = "Who won the 2024 World Cup? (Answer only from my docs)"

    for item in st.session_state.history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item["role"] == "assistant":
                render_details(item.get("sources", []), item.get("trace", []))

    submission = st.chat_input(
        "Ask anything, attach PDF/TXT, or speak...",
        accept_file="multiple",
        file_type=["pdf", "txt", "md"],
        accept_audio=True,
    )

    question = sample_question
    uploaded_names = []
    active_files = None

    if submission:
        if submission.files:
            active_files = []
            with st.spinner("Indexing attached file(s)..."):
                for f in submission.files:
                    raw_text = extract_text(f)
                    count = add_document(raw_text, f.name)
                    uploaded_names.append(f"{f.name} ({count} chunks)")
                    active_files.append(f.name)
        if submission.audio:
            with st.spinner("Transcribing voice..."):
                question = transcribe_audio(submission.audio, language=voice_lang)
        elif submission.text:
            question = submission.text.strip()

    if question or uploaded_names:
        display_user = question or f"Uploaded: {', '.join(uploaded_names)}"
        if question and uploaded_names:
            display_user = f"📎 {', '.join(uploaded_names)}\n\n{question}"

        st.session_state.history.append({"role": "user", "content": display_user})
        with st.chat_message("user"):
            st.markdown(display_user)

        with st.chat_message("assistant"):
            sources, trace = [], []
            if not question:
                reply = f"Indexed {', '.join(uploaded_names)}. Ask me anything about it!"
            else:
                try:
                    msgs = [{"role": x["role"], "content": x["content"]} for x in st.session_state.history[:-1]]
                    if mode == "Auto (Agent)":
                        res = agent_with_trace(question, msgs, active_files=active_files)
                    elif mode == "Strict Document RAG":
                        res = answer_with_trace(question)
                    else:
                        t0 = time.perf_counter()
                        res = {
                            "reply": chat(msgs + [{"role": "user", "content": question}]),
                            "sources": [],
                            "trace": [f"1. User Query: {question}", "2. Mode: General Chat", f"3. Final Response ({round(time.perf_counter()-t0, 2)}s)"],
                            "abstained": False,
                            "latency": round(time.perf_counter() - t0, 2),
                            "avg_score": None,
                        }
                    reply, sources, trace = res["reply"], res["sources"], res["trace"]
                    st.session_state.metrics.append({
                        "query": question[:40],
                        "mode": mode,
                        "latency": res["latency"],
                        "avg_score": res["avg_score"],
                        "abstained": res["abstained"],
                    })
                except Exception as e:
                    reply = f"Error: {e}"

            st.markdown(reply)
            render_details(sources, trace)
            if voice_reply and not reply.startswith("Error:"):
                try:
                    with st.spinner("Generating voice..."):
                        spoken_text = make_spoken_summary(reply, language=voice_lang)
                        st.audio(text_to_speech(spoken_text, language=voice_lang), format="audio/mp3", autoplay=False)
                except Exception as tts_err:
                    st.caption(f"Voice unavailable right now: {tts_err}")

        st.session_state.history.append({"role": "assistant", "content": reply, "sources": sources, "trace": trace})
        
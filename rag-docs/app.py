import streamlit as st
from rag import (
    answer,
    chat,
    agent_reply,
    transcribe_audio,
    text_to_speech,
    make_spoken_summary,
)
from chunker import extract_text
from search import add_document

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="🤖", layout="centered")

st.title("Agentic RAG Assistant")
st.caption("Attach PDF/TXT files with +, type your question, or speak using the mic.")

# Sidebar controls
mode = st.sidebar.radio("Mode", ["Auto (Agent)", "Strict Document RAG", "General chat"])
voice_reply = st.sidebar.toggle("Speak replies (TTS)", value=True)
LANG_OPTIONS = {"English": "en", "Telugu": "te", "Hindi": "hi", "Auto-detect": "auto"}
voice_lang_label = st.sidebar.selectbox("Voice Language", list(LANG_OPTIONS.keys()))
voice_lang = LANG_OPTIONS[voice_lang_label]

st.sidebar.divider()
if st.sidebar.button("Clear Chat", use_container_width=True):
    st.session_state.history = []
    st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []

# Show 1-click sample prompts when chat is empty
sample_question = None
if not st.session_state.history:
    st.markdown("**Try a quick prompt:**")
    col1, col2, col3 = st.columns(3)
    if col1.button("Summarize my docs", use_container_width=True):
        sample_question = "Summarize the key points in my documents."
    if col2.button("List key topics", use_container_width=True):
        sample_question = "What are the main topics covered in my knowledge base?"
    if col3.button("Test guardrail", use_container_width=True):
        sample_question = "Who won the 2024 World Cup? (Answer only from my docs)"

# Render chat history
for role, text in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)

# Unified ChatGPT / Gemini-style input bar (+ file upload, mic, text, enter)
submission = st.chat_input(
    "Ask anything, attach PDF/TXT, or speak...",
    accept_file="multiple",
    file_type=["pdf", "txt", "md"],
    accept_audio=True,
)

question = sample_question
uploaded_names = []

if submission:
    if submission.files:
        with st.spinner("Indexing attached file(s)..."):
            for f in submission.files:
                raw_text = extract_text(f)
                count = add_document(raw_text, f.name)
                uploaded_names.append(f"{f.name} ({count} chunks)")

    if submission.audio:
        with st.spinner("Transcribing voice..."):
            question = transcribe_audio(submission.audio, language=voice_lang)
    elif submission.text:
        question = submission.text.strip()

if question or uploaded_names:
    display_user = question or f"Uploaded: {', '.join(uploaded_names)}"
    if question and uploaded_names:
        display_user = f"📎 {', '.join(uploaded_names)}\n\n{question}"

    st.session_state.history.append(("user", display_user))
    with st.chat_message("user"):
        st.markdown(display_user)

    with st.chat_message("assistant"):
        if not question:
            reply = f"Indexed {', '.join(uploaded_names)}. Ask me anything about it!"
        else:
            try:
                msgs = [{"role": r, "content": t} for r, t in st.session_state.history[:-1]]
                if mode == "Auto (Agent)":
                    reply = agent_reply(question, msgs)
                elif mode == "Strict Document RAG":
                    reply = answer(question)
                else:
                    reply = chat(msgs + [{"role": "user", "content": question}])
            except Exception as e:
                reply = f"Error: {e}"

        st.markdown(reply)
        if voice_reply and not reply.startswith("Error:"):
            try:
                with st.spinner("Generating voice..."):
                    spoken_text = make_spoken_summary(reply, language=voice_lang)
                    st.audio(text_to_speech(spoken_text, language=voice_lang), format="audio/mp3", autoplay=True)
            except Exception as tts_err:
                st.caption(f"Voice unavailable right now: {tts_err}")
    st.session_state.history.append(("assistant", reply))
    if sample_question:
        st.rerun()
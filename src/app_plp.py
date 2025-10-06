import streamlit as st
import os
import json
from datetime import datetime
from RAG import NaiveRAG

# -------------------- Setup --------------------
st.set_page_config(page_title="Personal Learning Portal (PLP)", layout="wide")

@st.cache_resource
def load_rag():
    rag = NaiveRAG(config_path="config.json")
    rag.load_embedding_model()
    rag.load_llm_model()
    rag.load_index("./chroma_db")
    return rag

rag = load_rag()
os.makedirs("logs", exist_ok=True)


st.markdown(
    """
    <div style="text-align: center; margin-top: -30px; margin-bottom: 25px;">
        <h1 style="color:#2E86C1;">Personal Learning Portal for Quantitative Investing</h1>
        <h4 style="color:#555;">A Modular, RAG-Enabled System for Deep Learning in Factor Investing</h4>
        <p style="font-size:16px; color:#777; max-width:800px; margin:auto;">
            This interactive platform helps you explore, understand, and reflect on the principles of factor investing 
            using Retrieval-Augmented Generation (RAG). Each module guides you from foundational knowledge to advanced insights, 
            while tracking your learning progress and allowing free exploration.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# -------------------- Learning Topics --------------------
TOPICS = {
    "Overview": [
        "What is factor investing?",
        "Why do investors use factor investing?",
        "How is it different from traditional index investing?"
    ],
    "Core Factors": [
        "What are the main factors in factor investing?",
        "Explain the value and momentum factors.",
        "How does the quality factor differ from low volatility?"
    ],
    "Advanced Topics": [
        "How are factor portfolios optimized?",
        "What are the challenges of multi-factor strategies?",
        "How do risk models use factor exposures?"
    ]
}

TOTAL_OBJECTIVES = sum(len(v) for v in TOPICS.values())

# -------------------- Progress Tracking --------------------
def load_progress():
    if os.path.exists("logs/learning_progress.json"):
        with open("logs/learning_progress.json", "r") as f:
            return json.load(f)
    return {"completed": []}

def save_progress(progress):
    with open("logs/learning_progress.json", "w") as f:
        json.dump(progress, f, indent=2)

progress = load_progress()
completed = set(progress["completed"])
progress_ratio = len(completed) / TOTAL_OBJECTIVES

st.sidebar.header("Learning Progress")
st.sidebar.progress(progress_ratio)
st.sidebar.write(f"{len(completed)} / {TOTAL_OBJECTIVES} objectives completed")

# -------------------- Tabs Layout --------------------
tabs = st.tabs(list(TOPICS.keys()) + ["💬 Ask Freely", "📘 Learning Journal"])

# === Structured Learning Tabs ===
for i, (topic, questions) in enumerate(TOPICS.items()):
    with tabs[i]:
        st.header(f"📖 {topic}")

        # Select question
        selected_question = st.selectbox(
            f"Select a question under **{topic}**:",
            questions,
            key=f"q_{topic}"
        )

        if st.button(f"Generate Answer for {topic}", key=f"btn_{topic}"):
            with st.spinner("Retrieving relevant documents..."):
                result = rag.query(selected_question)

            st.markdown("### 🧠 Answer")
            st.markdown(result["answer"])

            st.markdown("### 📄 Retrieved Documents")
            for j, doc in enumerate(result["retrieved_documents"]):
                with st.expander(f"Document {j+1} (Score: {doc['similarity_score']:.3f})"):
                    st.markdown(doc["text"])

            # Save to learning log
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "topic": topic,
                "question": selected_question,
                "answer": result["answer"]
            }
            with open("logs/learning_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

            # Update progress
            if selected_question not in completed:
                completed.add(selected_question)
                save_progress({"completed": list(completed)})
                st.success("✅ Progress updated!")

# === Free Question Tab ===
with tabs[-2]:
    st.header("💬 Ask Freely")
    user_query = st.text_area(
        "Ask any question related to quantitative investing or finance:",
        placeholder="e.g., How does factor timing work in portfolio management?",
        height=100
    )

    if st.button("Get Answer", key="btn_free"):
        if not user_query.strip():
            st.warning("Please enter a question first.")
        else:
            with st.spinner("Retrieving documents and generating response..."):
                result = rag.query(user_query)

            st.markdown("### 🧠 Answer")
            st.markdown(result["answer"])

            st.markdown("### 📄 Retrieved Documents")
            for j, doc in enumerate(result["retrieved_documents"]):
                with st.expander(f"Document {j+1} (Score: {doc['similarity_score']:.3f})"):
                    st.markdown(doc["text"])

            # Save free-form Q&A to log
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "topic": "Free Exploration",
                "question": user_query,
                "answer": result["answer"]
            }
            with open("logs/learning_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

            st.success("✅ Question and answer saved to your learning journal.")

# === Learning Journal Tab ===
with tabs[-1]:
    st.header("📘 Learning Journal")
    if os.path.exists("logs/learning_log.jsonl"):
        with open("logs/learning_log.jsonl", "r", encoding="utf-8") as f:
            logs = [json.loads(line) for line in f]
        for i, entry in enumerate(reversed(logs[-10:]), 1):
            topic = entry.get("topic", "General")
            st.markdown(f"**{i}. [{topic}]** {entry['question']}")
            st.markdown(entry["answer"])
            st.caption(f"🕓 {entry['timestamp']}")
            st.markdown("---")
    else:
        st.info("No learning history yet. Complete a question to begin.")


# === System Self-Reflection ===
st.markdown("## 🤖 System Self-Reflection")

if os.path.exists("logs/learning_log.jsonl"):
    with open("logs/learning_log.jsonl", "r", encoding="utf-8") as f:
        logs = [json.loads(line) for line in f]
    if st.button("Generate Reflection Summary"):
        with st.spinner("Analyzing past learning logs..."):
            # 构造上下文（最近10条）
            last_logs = logs[-10:]
            history = "\n\n".join(
                [f"Q: {e['question']}\nA: {e['answer']}" for e in last_logs]
            )
            reflection_prompt = (
                "You are an AI learning assistant reflecting on what has been learned so far.\n"
                "Based on the following recent Q&A logs, summarize the main financial concepts covered, "
                "insights gained, and remaining open questions or gaps in understanding. You should give a long answer.\n\n"
                f"{history}\n\nReflection:"
            )
            reflection = rag.llm_pipeline(
                reflection_prompt,
                max_length=600,
                temperature=0.5,
                do_sample=False,
                pad_token_id=rag.llm_tokenizer.eos_token_id,
            )[0]["generated_text"]
            st.markdown("### 🪞 Reflection Result")
            st.markdown(reflection)

            # 保存反思日志
            os.makedirs("logs", exist_ok=True)
            with open("logs/reflection_log.jsonl", "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "timestamp": datetime.now().isoformat(),
                            "reflection": reflection,
                            "num_sessions": len(last_logs),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            st.success("✅ Reflection saved to logs/reflection_log.jsonl")
else:
    st.info("No Q&A logs found. Complete some learning sessions first.")
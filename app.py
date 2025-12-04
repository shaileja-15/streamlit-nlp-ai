import streamlit as st
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util

# --------------------- PAGE SETTINGS ---------------------
st.set_page_config(page_title="🚀 NLP AI Text Toolkit", layout="wide")
st.title("🚀 NLP AI Text Toolkit (Transformers)")

# --------------------- LOAD MODELS ---------------------
@st.cache_resource
def load_models():
    return {
        "generator": pipeline("text-generation", model="gpt2"),
        "summarizer": pipeline("summarization", model="facebook/bart-large-cnn"),
        "sentiment": pipeline("sentiment-analysis"),
        "ner": pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple"),
        "qa": pipeline("question-answering"),
        "translate": pipeline("translation", model="Helsinki-NLP/opus-mt-en-fr"),
        "paraphrase": pipeline("text2text-generation", model="t5-small"),
        "grammar": pipeline("text2text-generation", model="prithivida/grammar_error_correcter_v1"),
        "similarity_model": SentenceTransformer("all-MiniLM-L6-v2"),
    }

models = load_models()

# ---------------------- TABS ----------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "✍️ Generate Text", "📌 Summarize", "😊 Sentiment", "🔍 NER / Keywords",
    "❓ Q&A", "🌍 Translate", "🔁 Paraphrase", "✏️ Grammar Correction",
    "🔗 Similarity"
])

# ---------------------- TAB 1: TEXT GENERATION ----------------------
with tab1:
    st.header("✍️ Text Generation (GPT2)")
    topic = st.text_input("Enter a topic:")
    if st.button("Generate", key="generate_btn"):
        if topic.strip():
            result = models["generator"](topic, max_length=200, num_return_sequences=1)
            st.write(result[0]["generated_text"])
        else:
            st.warning("Enter a topic!")

# ---------------------- TAB 2: SUMMARIZATION ----------------------
with tab2:
    st.header("📌 Text Summarization")
    text = st.text_area("Paste text to summarize:")
    if st.button("Summarize", key="sum_btn"):
        if text.strip():
            summary = models["summarizer"](text, max_length=100, min_length=20, do_sample=False)
            st.success(summary[0]["summary_text"])
        else:
            st.warning("Enter text!")

# ---------------------- TAB 3: SENTIMENT ----------------------
with tab3:
    st.header("😊 Sentiment Analysis")
    text = st.text_area("Write any sentence:")
    if st.button("Analyze Sentiment", key="sentiment_btn"):
        if text.strip():
            result = models["sentiment"](text)
            st.json(result)
        else:
            st.warning("Enter text!")

# ---------------------- TAB 4: NER ----------------------
with tab4:
    st.header("🔍 Named Entity Recognition (Keywords)")
    text = st.text_area("Enter text for NER:")
    if st.button("Extract Entities", key="ner_btn"):
        if text.strip():
            st.json(models["ner"](text))
        else:
            st.warning("Enter text!")

# ---------------------- TAB 5: QUESTION ANSWERING ----------------------
with tab5:
    st.header("❓ Question Answering")
    question = st.text_input("Enter your question:")
    context = st.text_area("Enter reference context:")
    if st.button("Get Answer", key="qa_btn"):
        if question.strip() and context.strip():
            result = models["qa"](question=question, context=context)
            st.success(result["answer"])
        else:
            st.warning("Enter both question & context!")

# ---------------------- TAB 6: TRANSLATION ----------------------
with tab6:
    st.header("🌍 Translate EN → FR")
    text = st.text_area("Enter text to translate (English):")
    if st.button("Translate", key="translate_btn"):
        if text.strip():
            result = models["translate"](text)[0]["translation_text"]
            st.success(result)
        else:
            st.warning("Enter text!")

# ---------------------- TAB 7: PARAPHRASING ----------------------
with tab7:
    st.header("🔁 Paraphrase Text")
    text = st.text_area("Enter text to paraphrase:")
    if st.button("Paraphrase", key="para_btn"):
        if text.strip():
            result = models["paraphrase"](f"paraphrase: {text}")[0]["generated_text"]
            st.write(result)
        else:
            st.warning("Enter text!")

# ---------------------- TAB 8: GRAMMAR CORRECTION ----------------------
with tab8:
    st.header("✏️ Grammar Correction")
    text = st.text_area("Enter sentence to correct:")
    if st.button("Correct Grammar", key="grammar_btn"):
        if text.strip():
            result = models["grammar"](text)[0]["generated_text"]
            st.success(result)
        else:
            st.warning("Enter text!")

# ---------------------- TAB 9: SIMILARITY ----------------------
with tab9:
    st.header("🔗 Text Similarity")
    text1 = st.text_input("Sentence 1")
    text2 = st.text_input("Sentence 2")
    if st.button("Check Similarity", key="sim_btn"):
        if text1.strip() and text2.strip():
            a = models["similarity_model"].encode(text1, convert_to_tensor=True)
            b = models["similarity_model"].encode(text2, convert_to_tensor=True)
            st.success(util.pytorch_cos_sim(a, b).item())
        else:
            st.warning("Enter two sentences!")

import streamlit as st
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sentence_transformers import SentenceTransformer, util
import torch

st.set_page_config(page_title="TravelBrief AI", page_icon="🌍", layout="wide")

@st.cache_resource
def load_models():
    t5_tokenizer = T5Tokenizer.from_pretrained("t5-small")
    t5_model = T5ForConditionalGeneration.from_pretrained("t5-small")
    bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    return t5_tokenizer, t5_model, bert_model

tokenizer, model, bert_model = load_models()

st.title("🌍 TravelBrief AI")
st.markdown("### Smart NLP Assistant for Travel Blogs & Tourism Content")
st.write("Summarize travel articles, translate them into different languages, and compare text similarity using BERT embeddings.")

tab1, tab2, tab3 = st.tabs(["📝 Summarizer", "🌐 Translator", "🤖 Similarity Checker"])

with tab1:
    st.subheader("Travel Article Summarizer")
    text = st.text_area("Paste travel blog/article text", height=250)

    if st.button("Generate Summary"):
        if text.strip():
            input_text = "summarize: " + text
            inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)

            summary_ids = model.generate(
                inputs,
                max_length=80,
                min_length=25,
                length_penalty=2.0,
                num_beams=4,
                early_stopping=True
            )

            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

            st.success("Summary Generated")
            st.write(summary)
        else:
            st.warning("Please enter some text.")

with tab2:
    st.subheader("Multi-language Translator")
    sentence = st.text_area("Enter sentence or paragraph")

    language = st.selectbox(
        "Select language",
        ["French", "German", "Spanish", "Urdu"]
    )

    lang_map = {
        "French": "French",
        "German": "German",
        "Spanish": "Spanish",
        "Urdu": "Urdu"
    }

    if st.button("Translate Text"):
        if sentence.strip():
            task = f"translate English to {lang_map[language]}: {sentence}"

            inputs = tokenizer.encode(task, return_tensors="pt", max_length=512, truncation=True)

            outputs = model.generate(
                inputs,
                max_length=100,
                num_beams=4,
                early_stopping=True
            )

            translated = tokenizer.decode(outputs[0], skip_special_tokens=True)

            st.success(f"Translated to {language}")
            st.write(translated)
        else:
            st.warning("Please enter text.")

with tab3:
    st.subheader("BERT Similarity Checker")

    text1 = st.text_area("Text 1")
    text2 = st.text_area("Text 2")

    if st.button("Check Similarity"):
        if text1.strip() and text2.strip():
            emb1 = bert_model.encode(text1, convert_to_tensor=True)
            emb2 = bert_model.encode(text2, convert_to_tensor=True)

            score = util.cos_sim(emb1, emb2).item()

            st.metric("Similarity Score", f"{score:.2f}")

            if score > 0.75:
                st.success("These texts are highly similar.")
            elif score > 0.45:
                st.info("These texts are moderately similar.")
            else:
                st.warning("These texts are different.")
        else:
            st.warning("Please enter both texts.")

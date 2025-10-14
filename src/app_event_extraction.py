import streamlit as st
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import pandas as pd
from io import StringIO

# ========== CONFIG ==========
MODEL_PATH = "outputs/maven_t5_base_mini_mini"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========== LOAD MODEL ==========
@st.cache_resource
def load_model():
    tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
    return tokenizer, model

tokenizer, model = load_model()

# ========== PAGE CONFIG ==========
st.set_page_config(
    page_title="MAVEN Event Extraction",
    layout="wide",
    page_icon="🧠"
)

# ========== SIDEBAR ==========
st.sidebar.title("Event Extraction")
page = st.sidebar.radio(
    "Menu",
    ["Single Sentence", "Upload Text File", "About Model"],
    label_visibility="collapsed"
)

st.markdown(
    """
    <style>
    body {
        background-color: #f8f9fb;
    }
    .stApp {
        background-color: #f8f9fb;
    }
    h1, h2, h3 {
        color: #1f2937;
    }
    .stButton>button {
        background-color: #3b82f6;
        color: white;
        border-radius: 8px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #2563eb;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ========== PAGE 1 ==========
if page == "Single Sentence":
    st.title("Event Extraction (Single Sentence)")
    st.caption("Enter a sentence below to identify event triggers.")

    text = st.text_area("Input Sentence", height=100, placeholder="Type your sentence here...")
    if st.button("Run Extraction"):
        if text.strip():
            input_ids = tokenizer.encode(text, return_tensors="pt").to(DEVICE)
            output = model.generate(input_ids, max_length=64)
            result = tokenizer.decode(output[0], skip_special_tokens=True)
            st.subheader("Extracted Event:")
            st.success(result)
        else:
            st.warning("Please enter a sentence.")

# ========== PAGE 2 ==========
elif page == "Upload Text File":
    st.title("Batch Event Extraction")
    st.caption("Upload a text file (.txt), each line will be processed as a separate input.")

    uploaded_file = st.file_uploader("Choose a text file", type=["txt"])

    if uploaded_file is not None:
        content = uploaded_file.read().decode("utf-8")
        lines = [line.strip() for line in content.split("\n") if line.strip()]

        st.info(f"Loaded {len(lines)} sentences.")
        results = []

        progress = st.progress(0)
        for i, line in enumerate(lines, 1):
            input_ids = tokenizer.encode(line, return_tensors="pt").to(DEVICE)
            output = model.generate(input_ids, max_length=64)
            event = tokenizer.decode(output[0], skip_special_tokens=True)
            results.append({"No.": i, "Sentence": line, "Extracted Event": event})
            progress.progress(i / len(lines))

        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)

        csv_buffer = StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            "Download Results (CSV)",
            csv_buffer.getvalue(),
            "event_extraction_results.csv",
            "text/csv"
        )

# ========== PAGE 3 ==========
elif page == "About Model":
    st.title("About the Model")
    st.markdown("""
    This tool performs **event extraction** using a fine-tuned `T5-base` model  
    trained on the **MAVEN dataset**.

    **Purpose:** Identify event triggers and types from input sentences.

    **Example:**
    - Input: `A fire broke out in the building.`
    - Output: `fire_event`

    **Dataset:** MAVEN (Massive Event Detection Dataset)  
    **Model Architecture:** T5 Encoder–Decoder  
    **Framework:** PyTorch + Transformers  
    """)

    st.markdown("---")
    st.caption("Event Extraction Web Application — minimal, clean, and reliable.")

import json, os
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from preprocessing import preprocess

st.set_page_config(page_title="Analisis Sentimen Indodana", page_icon="💬")

with open("settings.json", encoding="utf-8") as f:
    CFG = json.load(f)

@st.cache_resource(show_spinner="Memuat model IndoBERT...", max_entries=1)
def load_model():
    # folder lokal "model" dipakai jika ada, selain itu diunduh dari Hugging Face Hub
    src = "model" if os.path.isdir("model") else CFG["model_id"]
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src)
    return tok, model.eval()

def predict(text):
    clean = preprocess(text)
    if not any(c.isalpha() for c in clean):
        return None
    tok, model = load_model()
    enc = tok(clean, truncation=True, max_length=CFG["max_len"], return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits / CFG["temperature"]
    return torch.softmax(logits, dim=1)[0, 1].item()      # probabilitas positif

st.title("💬 Analisis Sentimen Ulasan Indodana")
st.write("Masukkan kata atau kalimat ulasan tentang aplikasi pinjaman online Indodana. Model: **IndoBERT**.")

with st.form("cek"):
    text = st.text_area("Kata / kalimat", placeholder="contoh: pengajuan ditolak terus, kecewa")
    submitted = st.form_submit_button("Periksa Sentimen", type="primary")

if submitted:
    p = predict(text)
    if p is None:
        st.warning("Masukkan teks yang mengandung huruf.")
    else:
        if max(p, 1 - p) < CFG["threshold"]:
            st.info("😐 **NETRAL**: model tidak cukup yakin ke positif maupun negatif.")
        elif p >= 0.5:
            st.success("😊 **POSITIF**")
        else:
            st.error("😠 **NEGATIF**")
        a, b = st.columns(2)
        a.metric("Peluang positif", f"{p:.1%}")
        b.metric("Peluang negatif", f"{1 - p:.1%}")
        st.progress(float(p), text="Negatif ⟵ ⟶ Positif")

st.divider()
st.subheader("Performa model (data uji)")
m = CFG["metrics"]
a, b = st.columns(2)
a.metric("Akurasi", f'{m["accuracy"]:.2%}')
b.metric("Macro F1", f'{m["macro_f1"]:.2%}')
st.caption(f'Diukur pada {m["n_test"]} ulasan uji berlabel positif/negatif. '
           f'Netral = keyakinan di bawah {CFG["threshold"]:.0%}; akurasi di atas tidak mengukur kelas netral.')

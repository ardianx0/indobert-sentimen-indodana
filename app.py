import json, os
import streamlit as st
import torch
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from preprocessing import preprocess
from wordcloud import WordCloud

st.set_page_config(page_title="Analisis Sentimen Indodana", page_icon="💬", layout="wide")

with open("settings.json", encoding="utf-8") as f:
    CFG = json.load(f)

@st.cache_resource(show_spinner="Memuat model IndoBERT...", max_entries=1)
def load_model():
    src = "model" if os.path.isdir("model") else CFG["model_id"]
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src)
    return tok, model.eval()

def predict(text):
    clean = preprocess(text)
    if not any(c.isalpha() for c in clean):
        return None, None
    tok, model = load_model()
    enc = tok(clean, truncation=True, max_length=CFG["max_len"], return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits / CFG["temperature"]
    p = torch.softmax(logits, dim=1)[0, 1].item()      # probabilitas positif
    p_neg = 1.0 - p

    if p >= 0.5:
        label = "POSITIF"
    else:
        label = "NEGATIF"
    return label, p

st.title("Analisis Sentimen Ulasan Indodana")
st.write("Aplikasi analisis sentimen berbasis **IndoBERT** untuk mengklasifikasi ulasan Indodana menjadi **Positif** atau **Negatif**.")

tab1, tab2 = st.tabs(["Prediksi Tunggal", "Batch Prediction & Dashboard"])

with tab1:
    st.header("Analisis Satu Ulasan")
    with st.form("cek_tunggal"):
        text = st.text_area("Masukkan ulasan", placeholder="Contoh: aplikasinya sangat membantu saat butuh dana cepat")
        submitted = st.form_submit_button("Periksa Sentimen", type="primary")

    if submitted:
        label, p = predict(text)
        if label is None:
            st.warning("Masukkan teks yang mengandung huruf.")
        else:
            p_neg = 1 - p
            if label == "POSITIF":
                st.success("**SENTIMEN: POSITIF**")
            else:
                st.error("**SENTIMEN: NEGATIF**")

            st.subheader("Confidence Score (Tingkat Keyakinan Prediksi)")
            col1, col2 = st.columns(2)
            col1.metric("Peluang Positif", f"{p:.1%}")
            col2.metric("Peluang Negatif", f"{p_neg:.1%}")

            st.progress(float(p), text=f"Negatif ({p_neg:.1%}) ⟵ ⟶ Positif ({p:.1%})")

with tab2:
    st.header("Analisis Massal (Batch Prediction) & Dashboard")
    st.write("Unggah file CSV atau Excel yang berisi kolom ulasan Anda.")

    uploaded_file = st.file_uploader("Pilih file (CSV / XLSX)", type=["csv", "xlsx"])

    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                batch_df = pd.read_csv(uploaded_file)
            else:
                batch_df = pd.read_excel(uploaded_file)

            text_cols = [col for col in batch_df.columns if batch_df[col].astype(str).str.len().mean() > 5]
            if not text_cols:
                st.error("Kolom teks tidak ditemukan atau isinya terlalu pendek. Pastikan file Anda memiliki kolom berisi ulasan.")
            else:
                target_col = st.selectbox("Pilih kolom ulasan:", text_cols)

                if st.button("Mulai Analisis Batch", type="primary"):
                    with st.spinner("Sedang menganalisis semua ulasan..."):
                        results = []
                        conf_pos = []

                        for text_val in batch_df[target_col]:
                            label, p = predict(str(text_val))
                            if label is None:
                                results.append("NEGATIF")
                                conf_pos.append(0.0)
                            else:
                                results.append(label)
                                conf_pos.append(p)

                        batch_df["Prediksi Sentimen"] = results
                        batch_df["Probabilitas Positif"] = conf_pos

                        st.success(f"Selesai menganalisis {len(batch_df)} baris data!")

                        st.subheader("Pratinjau Hasil Analisis")
                        st.dataframe(batch_df.head(20))

                        csv_data = batch_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Hasil Lengkap (CSV)",
                            data=csv_data,
                            file_name="hasil_analisis_sentimen.csv",
                            mime="text/csv"
                        )

                        st.divider()
                        st.header("Dashboard Visualisasi Otomatis")

                        c1, c2 = st.columns([1, 1])

                        with c1:
                            st.subheader("Proporsi Sentimen")
                            counts = batch_df["Prediksi Sentimen"].value_counts()
                            fig, ax = plt.subplots(figsize=(5, 5))
                            label_colors = {"POSITIF": "#2ecc71", "NEGATIF": "#e74c3c"}
                            current_colors = [label_colors[lbl] for lbl in counts.index]

                            ax.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90, colors=current_colors)
                            ax.axis('equal')
                            st.pyplot(fig)

                        with c2:
                            st.subheader("Jumlah Sentimen")
                            st.bar_chart(counts)

                        st.subheader("WordCloud Berdasarkan Sentimen")
                        positive_texts = " ".join(batch_df[batch_df["Prediksi Sentimen"] == "POSITIF"][target_col].astype(str).tolist())
                        negative_texts = " ".join(batch_df[batch_df["Prediksi Sentimen"] == "NEGATIF"][target_col].astype(str).tolist())

                        wc_col1, wc_col2 = st.columns(2)

                        with wc_col1:
                            st.write("**Kata Populer pada Ulasan POSITIF**")
                            if positive_texts.strip():
                                wordcloud_pos = WordCloud(width=400, height=300, background_color="white", colormap="Greens").generate(positive_texts)
                                fig_pos, ax_pos = plt.subplots()
                                ax_pos.imshow(wordcloud_pos, interpolation="bilinear")
                                ax_pos.axis("off")
                                st.pyplot(fig_pos)
                            else:
                                st.write("Tidak ada data ulasan positif.")

                        with wc_col2:
                            st.write("**Kata Populer pada Ulasan NEGATIF**")
                            if negative_texts.strip():
                                wordcloud_neg = WordCloud(width=400, height=300, background_color="white", colormap="Reds").generate(negative_texts)
                                fig_neg, ax_neg = plt.subplots()
                                ax_neg.imshow(wordcloud_neg, interpolation="bilinear")
                                ax_neg.axis("off")
                                st.pyplot(fig_neg)
                            else:
                                st.write("Tidak ada data ulasan negatif.")
        except Exception as e:
            st.error(f"Gagal memproses file: {e}")

st.divider()
st.subheader("Performa Model Terpilih (Data Test)")
m = CFG["metrics"]
a, b = st.columns(2)
a.metric("Akurasi Model", f'{m["accuracy"]:.2%}')
b.metric("Macro F1-Score", f'{m["macro_f1"]:.2%}')
st.caption(f'Evaluasi diuji pada {m["n_test"]} ulasan testing.')

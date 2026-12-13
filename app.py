"""Aplikasi demo: klasifikasi grade sarang burung walet + rekomendasi (Forward Chaining + CF).

Jalankan:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

from rules import DEFAULT_PARAMS, buat_aturan, jalankan

st.set_page_config(page_title="Grade Sarang Walet Sultra", page_icon="🪺", layout="wide")


@st.cache_resource
def muat_model(nama):
    return joblib.load(f"models/{nama}.joblib")


st.title("Klasifikasi Grade Sarang Burung Walet Sulawesi Tenggara")
st.caption("Gaussian Process / AdaBoost untuk menebak grade, lalu Forward Chaining + Certainty Factor "
           "untuk rekomendasi penanganan. Alat bantu keputusan, bukan pengganti penyortir.")

# ---------------- sidebar: model dan ambang aturan (bisa diubah saat demo) ----------------
with st.sidebar:
    st.header("Pengaturan")
    nama_model = st.selectbox("Model", ["GaussianProcess", "AdaBoost"])
    st.subheader("Ambang aturan")
    params = {
        "kebersihan_baik": st.slider("Kebersihan dianggap baik (≥ %)", 70, 100,
                                     DEFAULT_PARAMS["kebersihan_baik"]),
        "kebersihan_rendah": st.slider("Kebersihan dianggap rendah (< %)", 50, 90,
                                       DEFAULT_PARAMS["kebersihan_rendah"]),
        "kadar_air_tinggi": st.slider("Kadar air dianggap tinggi (> %)", 2.0, 3.0,
                                      DEFAULT_PARAMS["kadar_air_tinggi"], 0.05),
        "keyakinan_minimum": st.slider("Keyakinan model minimum", 0.3, 0.95,
                                       DEFAULT_PARAMS["keyakinan_minimum"], 0.05),
        "berat_patahan": st.slider("Batas berat patahan kecil (gram)", 2.0, 6.0,
                                   DEFAULT_PARAMS["berat_patahan"], 0.1),
    }
NAMA_BENTUK = {1: "Mangkok Utuh", 2: "Sudut/Segitiga", 3: "Patahan Besar"}
NAMA_WARNA = {1: "Putih Bersih", 2: "Putih Kekuningan", 3: "Kuning Kecoklatan"}

# ---------------- input ----------------
st.subheader("1. Masukkan data sarang")
c1, c2, c3 = st.columns(3)
bentuk = c1.selectbox("Bentuk", list(NAMA_BENTUK), format_func=NAMA_BENTUK.get)
berat = c1.number_input("Berat (gram)", 1.0, 20.0, 8.0, 0.1)
warna = c2.selectbox("Warna", list(NAMA_WARNA), format_func=NAMA_WARNA.get)
bersih = c2.number_input("Kebersihan (%)", 0, 100, 80, 1)
air = c3.number_input("Kadar air (%)", 0.0, 10.0, 2.5, 0.1)

if st.button("Prediksi dan beri rekomendasi", type="primary"):
    masukan = {"bentuk": bentuk, "berat_gram": berat, "warna": warna,
               "kebersihan_persen": bersih, "kadar_air_persen": air}
    hasil = jalankan(muat_model(nama_model), masukan, params)

    st.subheader("2. Hasil model machine learning")
    st.metric("Grade prediksi", hasil["grade"], f"keyakinan {max(hasil['proba'].values()):.0%}")
    st.bar_chart(pd.Series(hasil["proba"], name="Probabilitas"))

    st.subheader("3. Rekomendasi (Forward Chaining + Certainty Factor)")
    if hasil["rekomendasi"]:
        for teks, cf in hasil["rekomendasi"]:
            st.write(f"**{teks}**")
            st.progress(min(cf, 1.0), text=f"CF = {cf:.2f}")
    else:
        st.info("Tidak ada aturan yang aktif untuk masukan ini.")

    with st.expander("Jejak aturan yang aktif"):
        if hasil["jejak"]:
            st.dataframe(pd.DataFrame(hasil["jejak"]), hide_index=True, width="stretch")
        else:
            st.write("Tidak ada.")

with st.expander("Daftar aturan IF–THEN yang berlaku"):
    for r in buat_aturan(params):
        premis = " DAN ".join(f"{a} {o} {v}" for a, o, v in r["if"])
        st.write(f"**{r['id']}**: JIKA {premis} MAKA {r['then'][0]} (CF aturan {r['cf']}). {r['ket']}")

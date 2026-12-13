"""Forward Chaining + Certainty Factor untuk rekomendasi penanganan sarang walet.

Fakta awal berasal dari DUA sumber, sehingga komponen ini benar-benar bekerja bersama model ML:
  - keluaran model  : fakta `grade` (nilai = grade prediksi, CF = probabilitas model)
                      dan `keyakinan_model` (nilai = probabilitas tertinggi)
  - input pengguna  : bentuk, berat_gram, kebersihan_persen, kadar_air_persen

Aturan lanjutan memakai kesimpulan aturan lain sebagai premis (rantai maju), misalnya
R7 (kadar air tinggi) -> `perlu_pengeringan` -> dipakai R8.

PENTING: nilai CF dan ambang di bawah adalah NILAI AWAL. Ganti dengan hasil wawancara
pakar (keluarga) lalu tulis di paper: "nilai CF ditetapkan berdasarkan pakar".
Skala CF dari wawancara yang disarankan: selalu = 0.9 | biasanya = 0.7 | kadang-kadang = 0.4.
"""
import operator

OPS = {"==": operator.eq, "<=": operator.le, ">": operator.gt,
       ">=": operator.ge, "<": operator.lt}

# Ambang yang bisa diubah dari antarmuka (sidebar Streamlit) saat demo.
DEFAULT_PARAMS = {
    "kebersihan_baik": 85,      # % kebersihan: >= ini dianggap bersih
    "kebersihan_rendah": 70,    # % kebersihan: < ini dianggap perlu dibersihkan
    "kadar_air_tinggi": 2.8,    # kadar air (%) di atas ini dianggap perlu dikeringkan
    "keyakinan_minimum": 0.6,   # probabilitas model di bawah ini -> verifikasi manual
    "berat_patahan": 4.0,       # gram, untuk bentuk 3
}


def buat_aturan(p=None):
    """Mengembalikan daftar aturan. Tiap aturan: id, premis [(fakta, operator, nilai)],
    kesimpulan (fakta, nilai), cf, penjelasan."""
    p = {**DEFAULT_PARAMS, **(p or {})}
    return [
        # --- aturan yang membentuk fakta antara ---
        {"id": "R1", "if": [("kebersihan_persen", "<", p["kebersihan_rendah"])],
         "then": ("perlu_pembersihan", True), "cf": 0.90,
         "ket": "Kebersihan rendah -> perlu pembersihan ulang."},
        {"id": "R2", "if": [("kadar_air_persen", ">", p["kadar_air_tinggi"])],
         "then": ("perlu_pengeringan", True), "cf": 0.80,
         "ket": "Kadar air tinggi -> perlu pengeringan."},
        {"id": "R3", "if": [("keyakinan_model", "<", p["keyakinan_minimum"])],
         "then": ("rek_verifikasi_manual", True), "cf": 0.90,
         "ket": "Model kurang yakin -> grade perlu dicek penyortir."},
        # --- rekomendasi berdasarkan grade (premis memakai keluaran model) ---
        {"id": "R4", "if": [("grade", "==", "Grade A"), ("kebersihan_persen", ">=", p["kebersihan_baik"])],
         "then": ("rek_jual_premium", True), "cf": 0.90,
         "ket": "Grade A dan bersih -> layak dijual sebagai mutu terbaik."},
        {"id": "R5", "if": [("grade", "==", "Grade B"), ("kebersihan_persen", ">=", p["kebersihan_rendah"])],
         "then": ("rek_jual_mutu_menengah", True), "cf": 0.85,
         "ket": "Grade B dengan kebersihan cukup -> jual sebagai mutu menengah."},
        {"id": "R6", "if": [("grade", "==", "Grade C")],
         "then": ("rek_jual_mutu_dasar", True), "cf": 0.80,
         "ket": "Grade C -> jual sebagai mutu dasar atau bahan olahan."},
        # --- rantai maju: memakai kesimpulan aturan lain sebagai premis ---
        {"id": "R7", "if": [("perlu_pembersihan", "==", True)],
         "then": ("rek_bersihkan_dulu", True), "cf": 0.85,
         "ket": "Perlu pembersihan -> bersihkan dulu sebelum dijual."},
        {"id": "R8", "if": [("perlu_pengeringan", "==", True)],
         "then": ("rek_keringkan_dulu", True), "cf": 0.85,
         "ket": "Perlu pengeringan -> keringkan ulang sebelum disimpan atau dijual."},
        {"id": "R9", "if": [("grade", "==", "Grade A"), ("perlu_pengeringan", "==", True)],
         "then": ("rek_tunda_jual_premium", True), "cf": 0.80,
         "ket": "Grade A tetapi masih lembap -> tunda penjualan agar mutu tidak turun."},
        {"id": "R10", "if": [("bentuk", "==", 3), ("berat_gram", "<", p["berat_patahan"])],
         "then": ("rek_jual_sebagai_patahan", True), "cf": 0.70,
         "ket": "Bentuk patahan dengan berat sangat ringan -> kemungkinan patahan kecil."},
    ]


NAMA_REKOMENDASI = {
    "rek_jual_premium": "Jual sebagai mutu terbaik (Grade A)",
    "rek_jual_mutu_menengah": "Jual sebagai mutu menengah (Grade B)",
    "rek_jual_mutu_dasar": "Jual sebagai mutu dasar / bahan olahan (Grade C)",
    "rek_bersihkan_dulu": "Bersihkan ulang sebelum dijual",
    "rek_keringkan_dulu": "Keringkan ulang sebelum disimpan/dijual",
    "rek_tunda_jual_premium": "Tunda penjualan sampai kadar air turun",
    "rek_jual_sebagai_patahan": "Pertimbangkan dijual sebagai patahan",
    "rek_verifikasi_manual": "Verifikasi grade secara manual oleh penyortir",
}


def gabung_cf(cf_lama, cf_baru):
    """Kombinasi CF dua aturan yang menyimpulkan hal yang sama (keduanya positif)."""
    return cf_lama + cf_baru * (1 - cf_lama)


def forward_chain(fakta, aturan):
    """fakta: {nama: (nilai, cf)}. Mengembalikan (fakta akhir, jejak aturan yang aktif).

    CF kesimpulan = CF aturan x min(CF premis)  (min untuk premis AND).
    Bila beberapa aturan menyimpulkan hal yang sama, CF digabung dengan gabung_cf.
    Perulangan berhenti ketika tidak ada aturan baru yang aktif (rantai maju).
    """
    fakta = dict(fakta)
    aktif, jejak, berubah = set(), [], True
    while berubah:
        berubah = False
        for r in aturan:
            if r["id"] in aktif:
                continue
            cfs, ok = [], True
            for nama, op, nilai in r["if"]:
                if nama not in fakta or not OPS[op](fakta[nama][0], nilai):
                    ok = False
                    break
                cfs.append(fakta[nama][1])
            if not ok:
                continue
            aktif.add(r["id"])
            berubah = True
            kunci, nilai = r["then"]
            cf_baru = r["cf"] * min(cfs)
            if kunci in fakta and fakta[kunci][0] == nilai:
                cf_baru = gabung_cf(fakta[kunci][1], cf_baru)
            fakta[kunci] = (nilai, cf_baru)
            jejak.append({"aturan": r["id"], "keterangan": r["ket"],
                          "kesimpulan": kunci, "cf": round(cf_baru, 3)})
    return fakta, jejak


def rekomendasi(fakta):
    """Daftar rekomendasi (teks, CF) diurutkan dari CF tertinggi."""
    hasil = [(NAMA_REKOMENDASI[k], v[1]) for k, v in fakta.items() if k in NAMA_REKOMENDASI]
    return sorted(hasil, key=lambda t: t[1], reverse=True)


def jalankan(model, masukan, params=None):
    """Gabungan ML + aturan. masukan: dict bentuk, berat_gram, warna, kebersihan_persen, kadar_air_persen."""
    import pandas as pd
    baris = pd.DataFrame([masukan])[["berat_gram", "warna", "kebersihan_persen", "kadar_air_persen", "bentuk"]]
    proba = model.predict_proba(baris)[0]
    kelas = list(model.classes_)
    grade = kelas[int(proba.argmax())]
    fakta = {
        "grade": (grade, float(proba.max())),
        "keyakinan_model": (float(proba.max()), 1.0),
        "bentuk": (masukan["bentuk"], 1.0),
        "berat_gram": (masukan["berat_gram"], 1.0),
        "kebersihan_persen": (masukan["kebersihan_persen"], 1.0),
        "kadar_air_persen": (masukan["kadar_air_persen"], 1.0),
    }
    fakta, jejak = forward_chain(fakta, buat_aturan(params))
    return {"grade": grade, "proba": dict(zip(kelas, map(float, proba))),
            "jejak": jejak, "rekomendasi": rekomendasi(fakta)}

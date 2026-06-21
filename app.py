import streamlit as st
import numpy as np
import cv2
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
import os, zipfile, urllib.request, io

# ── Konfigurasi ───────────────────────────────────────────────────────────────
IMG_SIZE     = (100, 100)
N_COMP       = 50
THRESHOLD    = 0.72
DATASET_DIR  = "att_faces"
DATASET_URLS = [
    "https://github.com/eigenfaces/eigenfaces/raw/master/data/att_faces.zip",
    "https://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip",
]

st.set_page_config(page_title="Aplikasi Wajah – PCA/SVD",
                   page_icon="🧑‍🤝‍🧑", layout="centered")

st.markdown("""
<style>
.title { text-align:center; font-size:2rem; font-weight:700; }
.sub   { text-align:center; color:#888; margin-bottom:1rem; }
.result-mirip { background:#d4edda; border:1px solid #28a745;
                border-radius:10px; padding:1.2rem; text-align:center; }
.result-tidak { background:#f8d7da; border:1px solid #dc3545;
                border-radius:10px; padding:1.2rem; text-align:center; }
.metric-box   { background:#fff; border:1px solid #dee2e6;
                border-radius:8px; padding:.8rem; text-align:center; }
.step-box     { background:#f0f4ff; border-left:4px solid #4361ee;
                border-radius:6px; padding:.7rem 1rem; margin:.4rem 0;
                font-size:.9rem; color:#1a1a2e; font-weight:500; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🧑‍🤝‍🧑 Aplikasi Pengolahan Wajah</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Pilih fitur yang ingin digunakan</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PILIH FITUR
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
fitur = st.radio(
    "Mau pakai fitur apa?",
    ["🔍 Deteksi Kemiripan Wajah (PCA/SVD)", "🗜️ Kompres Foto"],
    horizontal=True,
)
st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# FITUR 1 — KOMPRES FOTO
# ═══════════════════════════════════════════════════════════════════════════════

def compress_image(pil_img, max_size_kb=200, max_dimension=1280):
    img = pil_img.convert("RGB")

    orig_buf = io.BytesIO()
    img.save(orig_buf, format="JPEG", quality=95)
    orig_kb = len(orig_buf.getvalue()) / 1024

    w, h = img.size
    if max(w, h) > max_dimension:
        scale = max_dimension / max(w, h)
        img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)

    quality = 90
    buf = io.BytesIO()
    while quality >= 10:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        size_kb = len(buf.getvalue()) / 1024
        if size_kb <= max_size_kb:
            break
        quality -= 10

    new_kb = len(buf.getvalue()) / 1024
    return buf.getvalue(), orig_kb, new_kb


if fitur == "🗜️ Kompres Foto":
    st.markdown("### 🗜️ Kompres Foto")
    st.caption("Upload foto, atur target ukuran, lalu download hasil kompresnya.")

    target_kb = st.slider("Target ukuran (KB)", 50, 500, 200, 50)

    f = st.file_uploader("Upload foto", type=["jpg", "jpeg", "png"], key="compress_upload")

    if f:
        img = Image.open(f)
        comp_bytes, orig_kb, new_kb = compress_image(img, target_kb)

        c1, c2 = st.columns(2)
        with c1:
            st.image(img, caption=f"Asli · {orig_kb:.0f} KB", use_container_width=True)
        with c2:
            st.image(comp_bytes, caption=f"Hasil Kompres · {new_kb:.0f} KB", use_container_width=True)

        hemat = (1 - new_kb/orig_kb) * 100 if orig_kb > 0 else 0
        st.success(f"✅ Ukuran berkurang {hemat:.0f}% ({orig_kb:.0f} KB → {new_kb:.0f} KB)")

        st.download_button("⬇️ Download Foto Hasil Kompres", comp_bytes,
                           file_name="foto_compressed.jpg", mime="image/jpeg")
    else:
        st.info("⬆️ Upload foto untuk mulai kompres.")

    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
# FITUR 2 — DETEKSI KEMIRIPAN WAJAH (PCA/SVD)
# ═══════════════════════════════════════════════════════════════════════════════

def detect_and_crop(gray_np):
    """Langkah 2: Deteksi dan crop area wajah."""
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray_np, scaleFactor=1.1,
                                     minNeighbors=5, minSize=(30, 30))
    if len(faces):
        faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
        x, y, w, h = faces[0]
        return gray_np[y:y+h, x:x+w], (x, y, w, h)
    return gray_np, None

def preprocess_vector(gray_crop):
    """Langkah 3-5: grayscale → resize → normalisasi → flatten."""
    resized = cv2.resize(gray_crop, IMG_SIZE)
    return (resized / 255.0).flatten()

def pil_to_gray(pil_img):
    arr = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

def draw_bbox(pil_img, bbox):
    arr = np.array(pil_img.convert("RGB"))
    if bbox:
        x, y, w, h = bbox
        cv2.rectangle(arr, (x,y), (x+w,y+h), (220,53,69), 3)
    return Image.fromarray(arr)


def load_att_dataset():
    """Langkah 1: Kumpulkan gambar wajah (download otomatis jika perlu)."""
    if not os.path.isdir(DATASET_DIR):
        downloaded = False
        for url in DATASET_URLS:
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    data = r.read()
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    z.extractall(".")
                downloaded = True
                break
            except Exception:
                continue
        if not downloaded:
            return None, None, "Gagal download dataset. Cek koneksi internet."

    X, labels = [], []
    base = DATASET_DIR if os.path.isdir(DATASET_DIR) else "."
    person_dirs = sorted(
        [d for d in os.listdir(base)
         if d.startswith("s") and os.path.isdir(os.path.join(base, d))],
        key=lambda x: int(x[1:]))

    if not person_dirs:
        return None, None, "Struktur dataset tidak dikenali."

    for person in person_dirs:
        folder = os.path.join(base, person)
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(".pgm"):
                img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    crop, _ = detect_and_crop(img)
                    X.append(preprocess_vector(crop))
                    labels.append(person)

    if not X:
        return None, None, "Tidak ada gambar berhasil diproses."

    return np.array(X), np.array(labels), None


@st.cache_resource(show_spinner=False)
def train_model(n_components):
    """
    Langkah 6-8 Data Latih:
    6. Bentuk matriks data X
    7. PCA menggunakan SVD
    8. Simpan model PCA dan representasi database
    """
    X, labels, err = load_att_dataset()
    if err:
        return None, None, None, None, err

    pca = PCA(n_components=n_components, svd_solver='full')
    pca.fit(X)

    X_pca     = pca.transform(X)
    explained = float(np.sum(pca.explained_variance_ratio_)) * 100

    return pca, X_pca, labels, explained, None


def process_and_compare(pil1, pil2, pca_model, X_pca, db_labels, threshold):
    gray1 = pil_to_gray(pil1)
    gray2 = pil_to_gray(pil2)
    crop1, bbox1 = detect_and_crop(gray1)
    crop2, bbox2 = detect_and_crop(gray2)
    vec1 = preprocess_vector(crop1)
    vec2 = preprocess_vector(crop2)

    z1 = pca_model.transform(vec1.reshape(1, -1))
    z2 = pca_model.transform(vec2.reshape(1, -1))

    sim  = float(cosine_similarity(z1, z2)[0][0])
    dist = float(np.linalg.norm(z1 - z2))

    sims1 = cosine_similarity(z1, X_pca)[0]
    sims2 = cosine_similarity(z2, X_pca)[0]
    nn1   = db_labels[int(np.argmax(sims1))]
    nn2   = db_labels[int(np.argmax(sims2))]
    nn1_sim = float(np.max(sims1))
    nn2_sim = float(np.max(sims2))

    is_mirip = sim >= threshold

    return dict(bbox1=bbox1, bbox2=bbox2, z1=z1, z2=z2,
                sim=sim, dist=dist, nn1=nn1, nn2=nn2,
                nn1_sim=nn1_sim, nn2_sim=nn2_sim,
                is_mirip=is_mirip)


# ── UI Deteksi Wajah ──────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Pengaturan")
    threshold = st.slider("Threshold Similarity", 0.50, 0.99, THRESHOLD, 0.01)
    n_comp    = st.slider("Komponen PCA (k)", 10, 50, N_COMP)
    st.markdown("---")
    st.markdown("""
**Panduan threshold:**
- `0.55–0.65` → toleran (beda usia)
- `0.65–0.75` → standar
- `> 0.75` → ketat
""")

st.markdown("### 📚 Data Latih — Training PCA/SVD")

with st.expander("Lihat 8 langkah Data Latih"):
    for s in [
        "1. Kumpulkan gambar wajah dari dataset",
        "2. Deteksi dan crop area wajah (Haar Cascade)",
        "3. Ubah ke grayscale",
        "4. Resize ke ukuran sama (100×100)",
        "5. Flatten menjadi vektor (10.000 elemen)",
        "6. Bentuk matriks data X",
        "7. Lakukan PCA menggunakan SVD → eigenfaces",
        "8. Simpan model PCA dan representasi wajah database",
    ]:
        st.markdown(f'<div class="step-box">{s}</div>', unsafe_allow_html=True)

with st.spinner("Memuat dataset & melatih PCA/SVD..."):
    pca_model, X_pca, db_labels, explained, err = train_model(n_comp)

if err:
    st.error(f"❌ {err}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("👥 Orang",          len(set(db_labels)))
c2.metric("🖼️ Foto Latih",     len(db_labels))
c3.metric("📐 Eigenfaces (k)", n_comp)
c4.metric("📊 Var. Explained", f"{explained:.1f}%")
st.success(f"✅ Model siap! Dilatih dari {len(db_labels)} wajah.")

st.markdown("---")
st.markdown("### 🔍 Data Uji — Bandingkan Dua Wajah")

with st.expander("Lihat 8 langkah Data Uji"):
    for s in [
        "1. Masukkan gambar wajah baru",
        "2. Deteksi dan crop area wajah",
        "3. Ubah ke grayscale",
        "4. Resize ke ukuran sama (100×100)",
        "5. Flatten menjadi vektor (10.000 elemen)",
        "6. Proyeksikan ke ruang PCA  →  z = (foto − mean_face) · Vₖ",
        "7. Hitung cosine similarity dengan data wajah database",
        "8. Tentukan apakah wajah mirip atau tidak",
    ]:
        st.markdown(f'<div class="step-box">{s}</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    st.markdown("#### 📷 Foto 1")
    f1 = st.file_uploader("Upload foto pertama", type=["jpg","jpeg","png"], key="f1")
with col2:
    st.markdown("#### 📷 Foto 2")
    f2 = st.file_uploader("Upload foto kedua",   type=["jpg","jpeg","png"], key="f2")

if f1 and f2:
    img1 = Image.open(f1)
    img2 = Image.open(f2)

    with st.spinner("Memproses (langkah 1-8 Data Uji)..."):
        R = process_and_compare(img1, img2, pca_model, X_pca, db_labels, threshold)

    ca, cb = st.columns(2)
    with ca:
        st.image(draw_bbox(img1, R["bbox1"]),
                 caption="Foto 1 · " + ("wajah terdeteksi ✅" if R["bbox1"] else "fallback ⚠️"),
                 use_container_width=True)
    with cb:
        st.image(draw_bbox(img2, R["bbox2"]),
                 caption="Foto 2 · " + ("wajah terdeteksi ✅" if R["bbox2"] else "fallback ⚠️"),
                 use_container_width=True)

    st.markdown("---")
    sim     = R["sim"]
    label   = "✅ WAJAH MIRIP" if R["is_mirip"] else "❌ WAJAH TIDAK MIRIP"
    css_cls = "result-mirip"   if R["is_mirip"] else "result-tidak"

    st.markdown(f"""
<div class="{css_cls}">
  <h2 style="margin:0">{label}</h2>
  <p style="margin:.4rem 0 0">
    Cosine similarity = <strong>{sim:.4f}</strong> &nbsp;|&nbsp;
    Threshold = <strong>{threshold:.2f}</strong>
  </p>
</div>""", unsafe_allow_html=True)

    st.markdown("#### 📊 Metrik Detail")
    m1, m2, m3 = st.columns(3)
    color = "#28a745" if R["is_mirip"] else "#dc3545"
    with m1:
        st.markdown(f"""<div class="metric-box">
            <div style="font-size:.8rem;color:#666">Cosine Similarity</div>
            <div style="font-size:1.6rem;font-weight:700;color:{color}">{sim:.4f}</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class="metric-box">
            <div style="font-size:.8rem;color:#666">Euclidean Distance</div>
            <div style="font-size:1.6rem;font-weight:700">{R['dist']:.2f}</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""<div class="metric-box">
            <div style="font-size:.8rem;color:#666">Eigenfaces (k)</div>
            <div style="font-size:1.6rem;font-weight:700">{n_comp}</div>
        </div>""", unsafe_allow_html=True)

    with st.expander("🔬 Detail Proses PCA/SVD (Langkah 6-8)"):
        st.markdown(f"""
**Langkah 6 — Proyeksi ke ruang PCA:**
- `z₁` = `{R['z1'][0][:5].round(3).tolist()} ...`
- `z₂` = `{R['z2'][0][:5].round(3).tolist()} ...`

**Langkah 7 — Cosine Similarity:**
- Formula: `sim = (z₁ · z₂) / (‖z₁‖ · ‖z₂‖)` = **{sim:.6f}**

**Langkah 8 — Keputusan:**
- {sim:.4f} {'≥' if R['is_mirip'] else '<'} {threshold} → **{label}**

**Nearest neighbor di database:**
- Foto 1 paling mirip: `{R['nn1']}` (sim={R['nn1_sim']:.4f})
- Foto 2 paling mirip: `{R['nn2']}` (sim={R['nn2_sim']:.4f})
""")

    with st.expander("🖼️ Mean Face (Wajah Rata-rata Dataset)"):
        mf = (pca_model.mean_.reshape(IMG_SIZE) * 255).clip(0,255).astype(np.uint8)
        st.image(mf, caption="Mean face dari dataset", width=200)

else:
    st.info("⬆️ Upload kedua foto di atas untuk memulai analisis.")

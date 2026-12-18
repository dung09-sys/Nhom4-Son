"""
AI PHA MÀU SƠN TỰ ĐỘNG – giao diện demo
Mô hình thuận : công thức KS -> màu Lab   (Ensemble SVR + CatBoost)
Mô hình nghịch: màu Lab (hoặc vùng ảnh) -> công thức KS (Gaussian Process)
Chạy: streamlit run app.py
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from catboost import CatBoostRegressor
from skimage.color import deltaE_ciede2000 as de00, lab2rgb, rgb2lab
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

st.set_page_config(page_title="AI Pha màu sơn tự động", page_icon="🎨", layout="wide")

KS = ["KS01", "KS03", "KS04", "KS05", "KS06", "KS07", "KS08", "KS10", "KS12", "KS14", "KS15"]
W_SVR, W_CAT = 0.672, 0.328            # trọng số ensemble (kết quả trong báo cáo)
INDIGO, TEAL, AMBER = "#4f46e5", "#0d9488", "#f59e0b"

# ----------------------------------------------------------------------------- CSS
st.markdown("""
<style>
html, body, [class*="css"] {font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu {display:none !important;}
[data-testid="stHeader"] {background: transparent;}
.stApp {background:
    radial-gradient(1100px 520px at 8% -8%, #e9e5ff 0%, rgba(233,229,255,0) 60%),
    radial-gradient(900px 480px at 100% 2%, #ffe4f1 0%, rgba(255,228,241,0) 58%), #f7f8fc;}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1260px;}

/* ---- hero ---- */
.hero {position:relative; overflow:hidden; border-radius:26px; padding:34px 40px; color:#fff; margin-bottom:22px;
       background: linear-gradient(115deg,#3730a3 0%,#6d28d9 52%,#db2777 100%);
       box-shadow: 0 18px 44px rgba(79,70,229,.30);}
.hero:before {content:""; position:absolute; right:-70px; top:-90px; width:300px; height:300px; border-radius:50%;
       background: radial-gradient(circle at 30% 30%, rgba(255,255,255,.35), rgba(255,255,255,0) 70%);}
.hero:after {content:""; position:absolute; right:160px; bottom:-120px; width:260px; height:260px; border-radius:50%;
       background: radial-gradient(circle at 40% 40%, rgba(255,255,255,.20), rgba(255,255,255,0) 70%);}
.hero .dots {position:absolute; right:38px; top:30px; display:flex; gap:10px;}
.hero .dots i {width:26px; height:26px; border-radius:50%; display:block; box-shadow:0 4px 12px rgba(0,0,0,.25), inset 0 0 0 2px rgba(255,255,255,.55);}
.hero h1 {position:relative; margin:0; font-size:2.25rem; font-weight:800; letter-spacing:.2px; line-height:1.15;}
.hero p {position:relative; margin:10px 0 0 0; font-size:1.04rem; opacity:.93; max-width:720px;}
.hero .chips {position:relative; margin-top:16px;}
.hero .chips span {display:inline-block; background:rgba(255,255,255,.17); border:1px solid rgba(255,255,255,.28);
       backdrop-filter: blur(4px); border-radius:999px; padding:5px 14px; margin:0 8px 8px 0; font-size:.82rem; font-weight:500;}

/* ---- thẻ (card) ---- */
[class*="st-key-card"] {background: rgba(255,255,255,.94); border-radius:22px; padding:22px 26px 18px 26px;
       box-shadow: 0 10px 30px rgba(79,70,229,.08), 0 1px 3px rgba(30,34,53,.05); border:1px solid #ecebf8;
       margin-bottom: 18px;}
.ctitle {display:flex; align-items:center; gap:12px; margin:0 0 14px 0; font-size:1.08rem; font-weight:700; color:#1e2235;}
.ctitle .bd {width:32px; height:32px; border-radius:10px; display:flex; align-items:center; justify-content:center;
       color:#fff; font-size:.95rem; font-weight:700; background:linear-gradient(135deg,#6366f1,#8b5cf6);
       box-shadow:0 4px 10px rgba(99,102,241,.35);}
.ctitle small {font-weight:500; color:#8087a2; font-size:.82rem; margin-left:auto;}

/* ---- mẫu màu ---- */
.sw {position:relative; border-radius:18px; height:150px; overflow:hidden;
     box-shadow: 0 10px 22px rgba(30,34,53,.16), inset 0 0 0 1px rgba(0,0,0,.07);}
.sw:before {content:""; position:absolute; inset:0; background:linear-gradient(155deg, rgba(255,255,255,.42) 0%, rgba(255,255,255,0) 46%);}
.sw .hex {position:absolute; left:14px; bottom:12px; font-size:.82rem; font-weight:700; letter-spacing:.6px;
     background:rgba(255,255,255,.28); padding:3px 10px; border-radius:999px; backdrop-filter: blur(3px);}
.swl {text-align:center; margin-top:10px; font-size:.86rem; color:#5b617a;}
.swl b {color:#1e2235;}
.arrow {display:flex; align-items:center; justify-content:center; height:150px; font-size:2rem; color:#a5a8c4;}

/* ---- chỉ số ---- */
.metric {position:relative; background:#fff; border-radius:16px; padding:14px 14px 12px 14px; text-align:center;
         border:1px solid #ecebf8; box-shadow:0 4px 14px rgba(79,70,229,.07); overflow:hidden;}
.metric:before {content:""; position:absolute; left:0; right:0; top:0; height:4px;
         background:linear-gradient(90deg,#6366f1,#ec4899);}
.metric .v {font-size:1.6rem; font-weight:800; color:#3730a3; line-height:1.2; margin-top:4px;}
.metric .l {font-size:.78rem; color:#7a8099; margin-top:3px;}

/* ---- nhãn đánh giá ---- */
.pill {display:inline-block; padding:5px 14px; border-radius:999px; font-size:.84rem; font-weight:700;}
.pill.good {background:#d1fae5; color:#047857;} .pill.mid {background:#fef3c7; color:#b45309;}
.pill.bad {background:#fee2e2; color:#b91c1c;}
.center {text-align:center; margin-top:12px;}

.note {background:#fff8e6; border:1px solid #fde7a8; border-radius:14px; padding:11px 16px; font-size:.86rem; color:#7a5b00;}
.note.info {background:#eef2ff; border-color:#d9defc; color:#3b4290;}

/* ---- tab dạng viên thuốc ---- */
.stTabs [data-baseweb="tab-list"] {gap:8px; background:#fff; padding:7px; border-radius:18px; border:1px solid #ecebf8;
       box-shadow:0 6px 20px rgba(79,70,229,.07); margin-bottom:18px;}
.stTabs [data-baseweb="tab"] {border-radius:12px; padding:12px 24px; height:auto; background:transparent;}
.stTabs [data-baseweb="tab"] p {font-size:1.0rem; font-weight:600; color:#5b617a;}
.stTabs [aria-selected="true"] {background:linear-gradient(120deg,#4f46e5,#7c3aed); box-shadow:0 6px 16px rgba(99,102,241,.38);}
.stTabs [aria-selected="true"] p {color:#fff !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}

/* ---- thanh bên ---- */
[data-testid="stSidebar"] {background:linear-gradient(185deg,#1e1b4b 0%,#312e81 60%,#4c1d95 100%);}
[data-testid="stSidebar"] * {color:#e0e7ff;}
[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.18);}

.footer {text-align:center; color:#9aa0b8; font-size:.8rem; margin-top:10px;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- dữ liệu & mô hình
@st.cache_data
def load_data(path: str):
    d = pd.read_csv(path, index_col=0)
    d = d[d.L > 0].reset_index(drop=True)              # bỏ mẫu chưa có số đo màu
    d["Colour Name"] = d["Colour Name"].astype(str)
    return d


def make_svr():
    return make_pipeline(StandardScaler(),
                         MultiOutputRegressor(SVR(C=500, epsilon=0.3, gamma=0.03)))


def make_cat():
    return CatBoostRegressor(depth=6, iterations=280, learning_rate=0.05, loss_function="MultiRMSE",
                             verbose=0, random_seed=42, thread_count=-1)


@st.cache_resource(show_spinner="Đang huấn luyện mô hình từ dữ liệu…")
def train_models(path: str):
    d = load_data(path)
    X, Y = d[KS].values, d[["L", "a", "b"]].values
    svr, cat = make_svr().fit(X, Y), make_cat().fit(X, Y)
    inv = make_pipeline(StandardScaler(),
                        _GP()).fit(Y, X)
    return svr, cat, inv


class _GP(GaussianProcessRegressor):
    def __init__(self):
        super().__init__(kernel=RBF(1.0), alpha=0.05, normalize_y=True, optimizer=None)


def forward(svr, cat, x):
    x = np.atleast_2d(x)
    return W_SVR * svr.predict(x) + W_CAT * cat.predict(x)


def inverse(inv, lab, lo, hi):
    return np.clip(inv.predict(np.atleast_2d(lab)), lo, hi)      # giới hạn theo khoảng của dữ liệu


# ----------------------------------------------------------------------------- tiện ích hiển thị
def lab2hex(lab):
    rgb = np.clip(lab2rgb(np.asarray(lab, float).reshape(1, 1, 3)).reshape(3), 0, 1)
    return "#%02x%02x%02x" % tuple((rgb * 255).round().astype(int))


def swatch(lab, label):
    hx = lab2hex(lab)
    lum = 0.299 * int(hx[1:3], 16) + 0.587 * int(hx[3:5], 16) + 0.114 * int(hx[5:7], 16)
    tc = "#1e2235" if lum > 150 else "#ffffff"
    st.markdown(f'<div class="sw" style="background:{hx}"><span class="hex" style="color:{tc}">{hx.upper()}</span></div>'
                f'<div class="swl">{label}<br><b>L {lab[0]:.1f} · a {lab[1]:.1f} · b {lab[2]:.1f}</b></div>',
                unsafe_allow_html=True)


def metric(col, value, label):
    col.markdown(f'<div class="metric"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def ctitle(icon, text, hint=""):
    h = f"<small>{hint}</small>" if hint else ""
    st.markdown(f'<div class="ctitle"><span class="bd">{icon}</span>{text}{h}</div>', unsafe_allow_html=True)


def de_class(v):
    return "good" if v < 1 else ("mid" if v < 2.5 else "bad")


def de_text(v):
    return "Gần như không phân biệt được" if v < 1 else ("Sai khác nhỏ, chấp nhận được" if v < 2.5 else "Sai khác nhìn thấy rõ")


def verdict(v):
    st.markdown(f'<div class="center"><span class="pill {de_class(v)}">{de_text(v)}</span></div>', unsafe_allow_html=True)


def formula_chart(vals, color=INDIGO):
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    fig.patch.set_alpha(0); ax.set_facecolor("none")
    y = np.arange(len(KS))[::-1]
    top = max(vals.max(), 1e-3)
    ax.barh(y, [top] * len(KS), color="#f1f2f9", height=.62, zorder=1)          # nền mờ
    ax.barh(y, vals, color=[color if v > 1e-4 else "#e3e5f1" for v in vals], height=.62, zorder=2)
    for yy, v in zip(y, vals):
        ax.text(top * 1.03, yy, f"{v:.3f}", va="center", fontsize=8.5, color="#444a66", fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(KS, fontsize=9, color="#444a66")
    ax.set_xlim(0, top * 1.25); ax.set_xticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    return fig


def sample_palette(d, n=24, cols=6, seed=3):
    """Ảnh mẫu: bảng màu ghép từ các màu có trong dữ liệu."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), n, replace=False)
    cw, ch = 150, 110
    rows = int(np.ceil(n / cols))
    img = Image.new("RGB", (cols * cw, rows * ch), "white")
    dr = ImageDraw.Draw(img)
    for k, i in enumerate(idx):
        c = tuple(int(v) for v in d.loc[i, "RGB"].split(","))
        x0, y0 = (k % cols) * cw, (k // cols) * ch
        dr.rectangle([x0 + 4, y0 + 4, x0 + cw - 4, y0 + ch - 4], fill=c)
    return img


# ----------------------------------------------------------------------------- nạp dữ liệu
DATA = Path(__file__).with_name("data.csv")
if not DATA.exists():
    up = st.sidebar.file_uploader("Tải file dữ liệu CSV", type="csv")
    if up is None:
        st.info("Đặt file `data.csv` cạnh `app.py` hoặc tải lên ở thanh bên.")
        st.stop()
    DATA = Path("uploaded.csv"); DATA.write_bytes(up.getvalue())
path = str(DATA)
data = load_data(path)
svr_m, cat_m, inv_m = train_models(path)
KS_LO, KS_HI = data[KS].min().values, data[KS].max().values
LAB = data[["L", "a", "b"]].values

# ----------------------------------------------------------------------------- tiêu đề
st.markdown(f"""
<div class="hero">
  <div class="dots"><i style="background:#f9a8d4"></i><i style="background:#fde68a"></i><i style="background:#a5f3fc"></i><i style="background:#c4b5fd"></i></div>
  <h1>🎨 Hệ thống AI pha màu sơn tự động</h1>
  <p>Dự đoán màu từ công thức pha và đề xuất công thức pha từ màu mục tiêu, bằng học máy trên không gian màu CIELAB.</p>
  <div class="chips"><span>{len(data)} mẫu màu · 11 thành phần KS</span><span>Mô hình thuận: SVR + CatBoost</span>
  <span>Mô hình nghịch: Gaussian Process</span><span>Đánh giá: ΔE00 (CIEDE2000)</span></div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🎨 Pha màu AI")
    st.markdown("**Thuận:** công thức → màu Lab  \n**Nghịch:** màu Lab → công thức")
    st.markdown("---")
    st.markdown("**Thang đọc ΔE00**")
    st.markdown("<span style='color:#6ee7b7'>●</span> &lt; 1 &nbsp; gần như không phân biệt  \n"
                "<span style='color:#fcd34d'>●</span> 1 – 2,5 &nbsp; sai khác nhỏ  \n"
                "<span style='color:#fca5a5'>●</span> &gt; 2,5 &nbsp; nhìn thấy rõ", unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Công thức dự đoán chỉ mang tính tham khảo, cần pha thử và đo màu thực tế trước khi sử dụng.")

tab1, tab2 = st.tabs(["🧪  Mô hình thuận  ·  Công thức → Màu", "🖼️  Mô hình nghịch  ·  Màu / Ảnh → Công thức"])

# =============================================================================== TAB 1
with tab1:
    names = ["(công thức tự nhập)"] + data["Colour Name"].tolist()

    def load_sample():
        nm = st.session_state["pick"]
        if nm != names[0]:
            row = data[data["Colour Name"] == nm].iloc[0]
            for c in KS:
                st.session_state["ks_" + c] = float(row[c])

    for c in KS:
        st.session_state.setdefault("ks_" + c, 0.0)

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        with st.container(key="card_formula"):
            ctitle("1", "Công thức pha", "11 thành phần KS")
            st.selectbox("Nạp công thức của một mẫu có sẵn", names, key="pick", on_change=load_sample)
            cols = st.columns(3)
            for k, c in enumerate(KS):
                cols[k % 3].slider(c, 0.0, float(np.ceil(KS_HI[k] * 100) / 100), step=0.001,
                                   key="ks_" + c, format="%.3f")

    x = np.array([st.session_state["ks_" + c] for c in KS])
    pred = forward(svr_m, cat_m, x)[0]
    with right:
        with st.container(key="card_result"):
            ctitle("2", "Màu dự đoán", "mô hình thuận")
            pick = st.session_state["pick"]
            if pick != names[0]:
                meas = data[data["Colour Name"] == pick][["L", "a", "b"]].values[0]
                dE = float(de00(meas.reshape(1, 3), pred.reshape(1, 3))[0])
                c1, c2 = st.columns(2)
                with c1: swatch(pred, "Màu dự đoán")
                with c2: swatch(meas, f"Màu đo · {pick}")
                st.write("")
                m1, m2 = st.columns(2)
                metric(m1, f"{dE:.2f}", "ΔE00 so với màu đo")
                metric(m2, f"{x.sum():.3f}", "Tổng lượng KS")
                verdict(dE)
            else:
                swatch(pred, "Màu dự đoán từ công thức")
                st.write("")
                m1, m2 = st.columns(2)
                metric(m1, f"{pred[0]:.1f}", "L* (độ sáng)")
                metric(m2, f"{x.sum():.3f}", "Tổng lượng KS")
                st.caption("Chọn một mẫu có sẵn để so sánh với màu đo thực tế.")
        with st.container(key="card_structure"):
            ctitle("3", "Cấu trúc công thức")
            if x.sum() > 0:
                st.pyplot(formula_chart(x), width="stretch")
            else:
                st.caption("Kéo các thanh trượt để xây dựng công thức.")

# =============================================================================== TAB 2
with tab2:
    with st.container(key="card_source"):
        ctitle("1", "Chọn màu mục tiêu", "từ ảnh hoặc chọn trực tiếp")
        mode = st.radio("Nguồn màu", ["Ảnh mẫu (bảng màu từ dữ liệu)", "Tải ảnh lên", "Chọn màu trực tiếp"],
                        horizontal=True)
        target = None
        img_col, ctl_col = st.columns([1.6, 1], gap="large")
        if mode == "Chọn màu trực tiếp":
            with img_col:
                hexv = st.color_picker("Bấm vào ô màu để chọn", "#f0cfe0")
            rgb = np.array([int(hexv[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
            target = rgb2lab(rgb.reshape(1, 1, 3)).reshape(3)
        else:
            if mode == "Tải ảnh lên":
                up = st.file_uploader("Ảnh màu (PNG/JPG)", type=["png", "jpg", "jpeg"])
                img = Image.open(up).convert("RGB") if up else None
            else:
                img = sample_palette(data)
            if img is not None:
                if max(img.size) > 1400:
                    img.thumbnail((1400, 1400))
                with ctl_col:
                    st.markdown("**Vùng lấy màu** (% kích thước ảnh)")
                    xr = st.slider("Chiều ngang", 0, 100, (8, 20))
                    yr = st.slider("Chiều dọc", 0, 100, (10, 28))
                W, H = img.size
                box = (int(W * xr[0] / 100), int(H * yr[0] / 100), max(int(W * xr[1] / 100), int(W * xr[0] / 100) + 2),
                       max(int(H * yr[1] / 100), int(H * yr[0] / 100) + 2))
                shown = img.copy(); ImageDraw.Draw(shown).rectangle(box, outline="#ef4444", width=max(3, W // 250))
                with img_col:
                    st.image(shown, width="stretch")
                region = np.asarray(img.crop(box), dtype=float) / 255.0
                target = np.median(rgb2lab(region).reshape(-1, 3), axis=0)     # trung vị L, a, b của vùng chọn
            else:
                with img_col:
                    st.info("Tải một ảnh lên để chọn vùng màu.")

    if target is not None:
        formula = inverse(inv_m, target, KS_LO, KS_HI)[0]
        back = forward(svr_m, cat_m, formula)[0]                 # màu mô phỏng khi pha công thức này
        dE = float(de00(target.reshape(1, 3), back.reshape(1, 3))[0])
        nn = int(np.argmin(de00(np.tile(target, (len(LAB), 1)), LAB)))
        dnn = float(de00(target.reshape(1, 3), LAB[nn].reshape(1, 3))[0])

        with st.container(key="card_proposal"):
            ctitle("2", "Công thức đề xuất", "mô hình nghịch + kiểm tra bằng mô hình thuận")
            a, arr, b, c = st.columns([1, 0.28, 1, 1.35], gap="medium")
            with a: swatch(target, "Màu mục tiêu")
            with arr: st.markdown('<div class="arrow">➜</div>', unsafe_allow_html=True)
            with b: swatch(back, "Màu mô phỏng từ công thức")
            with c:
                m1, m2 = st.columns(2)
                metric(m1, f"{dE:.2f}", "ΔE00 (mô phỏng)")
                metric(m2, f"{formula.sum():.3f}", "Tổng lượng KS")
                verdict(dE)
                st.caption(f"Mẫu gần nhất trong dữ liệu: **{data.loc[nn, 'Colour Name']}** (ΔE00 = {dnn:.2f})")

        g1, g2 = st.columns([1.1, 1], gap="large")
        with g1:
            with st.container(key="card_chart"):
                ctitle("3", "Thành phần của công thức")
                st.pyplot(formula_chart(formula, TEAL), width="stretch")
        with g2:
            with st.container(key="card_table"):
                ctitle("4", "Bảng công thức")
                st.dataframe(pd.DataFrame({"Thành phần": KS, "Lượng": formula.round(4),
                                           "Khoảng trong dữ liệu": [f"0 – {h:.2f}" for h in KS_HI]}),
                             hide_index=True, width="stretch", height=330)

        out_of_range = (target[0] < LAB[:, 0].min() - 2 or target[0] > LAB[:, 0].max() + 2 or dnn > 6)
        if out_of_range:
            st.markdown("<div class='note'>⚠️ Màu mục tiêu nằm xa vùng màu có trong dữ liệu huấn luyện "
                        "(chỉ có màu sáng của một nền sơn), nên đề xuất có độ tin cậy thấp.</div>",
                        unsafe_allow_html=True)
            st.write("")
        st.markdown("<div class='note info'>ΔE00 ở trên được ước lượng qua mô hình thuận (mô phỏng), chưa phải "
                    "số đo trên sơn pha thực tế. Màu lấy từ ảnh phụ thuộc ánh sáng và camera nên không tương "
                    "đương máy đo màu.</div>", unsafe_allow_html=True)

st.markdown('<div class="footer">AI pha màu sơn tự động · Mô hình thuận SVR + CatBoost · Mô hình nghịch Gaussian Process</div>',
            unsafe_allow_html=True)
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import BytesIO

st.set_page_config(page_title="Sales Intelligence PT X", page_icon="📊", layout="wide")

st.title("Sales Intelligence & Tactical Planning — PT X")
st.caption("Prototipe akademik: Customer Intelligence, Product Intelligence, Demand Forecasting, dan rekomendasi taktis.")

REQUIRED = ["Tgl", "Pelanggan_Standar", "Produk_Standar", "Invoice_Standar", "Jumlah", "Total"]

def clean_frame(df):
    df = df.copy()
    df["Tgl"] = pd.to_datetime(df["Tgl"], errors="coerce")
    for c in ["Jumlah", "Total", "Total PO", "UNTUNG"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["Pelanggan_Standar", "Produk_Standar", "Invoice_Standar"]:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str).str.strip().str.upper()
    df = df.dropna(subset=["Tgl"])
    df = df[(df["Produk_Standar"] != "") & (df["Pelanggan_Standar"] != "")]
    return df

def load_uploaded(file):
    xls = pd.ExcelFile(file)
    sheet = "Transaksi_Bersih" if "Transaksi_Bersih" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(file, sheet_name=sheet)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}. Unggah workbook prototipe Tahap 1–3.")
    df = clean_frame(df)
    # Bring category assignments if available
    if "Kategori_Usulan" not in df.columns and "Master_Produk" in xls.sheet_names:
        master = pd.read_excel(file, sheet_name="Master_Produk")
        if {"Nama_Produk_Standar", "Kategori_Usulan"}.issubset(master.columns):
            df = df.merge(master[["Nama_Produk_Standar", "Kategori_Usulan"]].drop_duplicates(),
                          left_on="Produk_Standar", right_on="Nama_Produk_Standar", how="left")
            df = df.drop(columns=["Nama_Produk_Standar"], errors="ignore")
    return df

def rfm_table(df):
    asof = df["Tgl"].max()
    invoice = (df.groupby(["Pelanggan_Standar", "Invoice_Standar"], as_index=False)
               .agg(Tanggal_Invoice=("Tgl", "max"), Nilai_Invoice=("Total", "sum")))
    out = (invoice.groupby("Pelanggan_Standar")
           .agg(Tanggal_Terakhir=("Tanggal_Invoice", "max"),
                Frequency=("Invoice_Standar", "nunique"),
                Monetary=("Nilai_Invoice", "sum")).reset_index())
    out["Recency"] = (asof - out["Tanggal_Terakhir"]).dt.days
    out["R"] = np.ceil((1 - out["Recency"].rank(method="average", pct=True)) * 5).clip(1, 5).astype(int)
    out["F"] = np.ceil(out["Frequency"].rank(method="average", pct=True) * 5).clip(1, 5).astype(int)
    out["M"] = np.ceil(out["Monetary"].rank(method="average", pct=True) * 5).clip(1, 5).astype(int)
    out["Skor_RFM"] = out[["R", "F", "M"]].astype(str).agg("".join, axis=1)
    out["Segmen"] = np.select(
        [(out.R >= 4) & (out.F >= 4) & (out.M >= 4),
         (out.R >= 4) & (out.F <= 2),
         (out.R <= 2) & (out.F >= 3),
         (out.R <= 2) & (out.F <= 2)],
        ["Pelanggan Utama", "Pelanggan Baru/Potensial", "Pelanggan Berisiko", "Pelanggan Tidak Aktif"],
        default="Pelanggan Menengah")
    return out

def abc_table(df):
    out = (df.groupby("Produk_Standar", as_index=False)
           .agg(Total_Kuantitas=("Jumlah", "sum"), Total_Penjualan=("Total", "sum"),
                Invoice=("Invoice_Standar", "nunique")))
    out = out.sort_values("Total_Penjualan", ascending=False).reset_index(drop=True)
    total = out["Total_Penjualan"].sum()
    out["Kontribusi"] = out["Total_Penjualan"] / total if total else 0
    out["Kumulatif"] = out["Kontribusi"].cumsum()
    out["ABC"] = np.where(out["Kumulatif"] <= .80, "A",
                  np.where(out["Kumulatif"] <= .95, "B", "C"))
    if len(out):
        out.loc[0, "ABC"] = "A"
    return out

def make_category_template(df):
    products = sorted(df["Produk_Standar"].dropna().unique())
    return pd.DataFrame({"Produk_Standar": products, "Kategori_Resmi": "", "Satuan_Resmi": ""})

def forecast_one(series, model, alpha=0.3, window=4):
    s = series.astype(float).fillna(0)
    if len(s) == 0:
        return np.nan
    if model == "Naive":
        return float(s.iloc[-1])
    if model == "Moving Average":
        return float(s.tail(window).mean())
    if model == "SES":
        level = float(s.iloc[0])
        for x in s.iloc[1:]:
            level = alpha * float(x) + (1-alpha) * level
        return level
    return np.nan

def forecast_eval(df, grain, group_col, model, holdout, freq, alpha, window):
    temp = df.copy()
    temp["Periode"] = temp["Tgl"].dt.to_period("W-MON" if freq == "Mingguan" else "M").dt.start_time
    if grain == "Penjualan (Rp)":
        val_col = "Total"
    else:
        val_col = "Jumlah"
    panel = temp.groupby([group_col, "Periode"])[val_col].sum().unstack(fill_value=0).sort_index(axis=1)
    # Exclude last period if not fully observed (only when current max date falls before period end)
    max_date = temp["Tgl"].max()
    last_period = panel.columns.max()
    if freq == "Mingguan":
        period_end = last_period + pd.Timedelta(days=6)
    else:
        period_end = last_period + pd.offsets.MonthEnd(0)
    if max_date < period_end:
        panel = panel.drop(columns=[last_period])
    results = []
    for entity, row in panel.iterrows():
        s = row.astype(float)
        if len(s) <= holdout:
            continue
        for i in range(len(s)-holdout, len(s)):
            hist = s.iloc[:i]
            actual = float(s.iloc[i])
            pred = forecast_one(hist, model, alpha, window)
            results.append([entity, s.index[i], actual, pred, abs(actual-pred)])
    res = pd.DataFrame(results, columns=["Kelompok", "Periode", "Aktual", "Prediksi", "Absolute_Error"])
    if res.empty:
        return res, pd.DataFrame()
    metrics = (res.groupby("Kelompok")
               .agg(MAE=("Absolute_Error", "mean"), Total_Aktual=("Aktual", "sum"),
                    Total_Error=("Absolute_Error", "sum"), Jumlah_Periode_Uji=("Periode", "count"))
               .reset_index())
    metrics["WAPE"] = np.where(metrics["Total_Aktual"] != 0,
                                metrics["Total_Error"] / metrics["Total_Aktual"], np.nan)
    return res, metrics

with st.sidebar:
    st.header("Pengaturan data")
    uploaded = st.file_uploader("Unggah workbook Excel PT X", type=["xlsx"])
    st.caption("Gunakan workbook Prototipe Tahap 3. Sheet Transaksi_Bersih menjadi sumber transaksi.")
    st.divider()
    st.caption("Semua analisis dihitung ulang dari data yang diunggah.")

if uploaded is None:
    st.info("Silakan unggah file Prototipe_Sales_Intelligence_PT_X_Tahap3_Analisis_Kategori.xlsx untuk membuka dashboard.")
    st.stop()

try:
    df = load_uploaded(uploaded)
except Exception as e:
    st.error(str(e))
    st.stop()

if "Kategori_Resmi" not in df.columns:
    df["Kategori_Resmi"] = ""
if "Kategori_Usulan" in df.columns:
    df["Kategori_Tampilan"] = df["Kategori_Resmi"].replace("", np.nan).fillna(df["Kategori_Usulan"])
else:
    df["Kategori_Tampilan"] = df["Kategori_Resmi"].replace("", "Belum dikategorikan")

# Optional category mapping upload
with st.sidebar:
    mapping_file = st.file_uploader("Opsional: unggah master kategori resmi (CSV)", type=["csv"])
    if mapping_file is not None:
        try:
            mapping = pd.read_csv(mapping_file)
            if {"Produk_Standar", "Kategori_Resmi"}.issubset(mapping.columns):
                df = df.merge(mapping[["Produk_Standar", "Kategori_Resmi"]].drop_duplicates(),
                              on="Produk_Standar", how="left", suffixes=("", "_mapping"))
                if "Kategori_Resmi_mapping" in df.columns:
                    df["Kategori_Resmi"] = df["Kategori_Resmi_mapping"].fillna(df["Kategori_Resmi"])
                    df = df.drop(columns=["Kategori_Resmi_mapping"])
                df["Kategori_Tampilan"] = df["Kategori_Resmi"].replace("", np.nan).fillna(df.get("Kategori_Usulan", "Belum dikategorikan"))
        except Exception as e:
            st.warning(f"Master kategori tidak dapat dibaca: {e}")

rfm = rfm_table(df)
abc = abc_table(df)
category_col = "Kategori_Tampilan"

page = st.sidebar.radio("Navigasi", ["Ringkasan Eksekutif", "Customer Intelligence — RFM",
                                      "Product Intelligence — ABC", "Demand Forecasting",
                                      "Rekomendasi Taktis", "Kualitas & Batasan Data"])

if page == "Ringkasan Eksekutif":
    st.subheader("Ringkasan transaksi")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Baris transaksi", f"{len(df):,}")
    c2.metric("Pelanggan", f"{df.Pelanggan_Standar.nunique():,}")
    c3.metric("Produk", f"{df.Produk_Standar.nunique():,}")
    c4.metric("Invoice", f"{df.Invoice_Standar.nunique():,}")
    c5,c6,c7 = st.columns(3)
    c5.metric("Penjualan", f"Rp{df.Total.sum():,.0f}")
    c6.metric("Kuantitas", f"{df.Jumlah.sum():,.0f}")
    c7.metric("Periode", f"{df.Tgl.min():%d %b %Y} – {df.Tgl.max():%d %b %Y}")
    monthly = df.assign(Bulan=df.Tgl.dt.to_period("M").dt.to_timestamp()).groupby("Bulan",as_index=False).agg(Penjualan=("Total","sum"),Kuantitas=("Jumlah","sum"))
    st.plotly_chart(px.bar(monthly,x="Bulan",y="Penjualan",title="Penjualan per bulan (Rp)"), use_container_width=True)
    st.plotly_chart(px.bar(monthly,x="Bulan",y="Kuantitas",title="Kuantitas transaksi per bulan"), use_container_width=True)
    st.caption("Nilai dihitung dari kolom Total dan Jumlah pada data transaksi; belum merekonsiliasi perbedaan dengan ringkasan omzet sumber.")

elif page == "Customer Intelligence — RFM":
    st.subheader("Customer Intelligence — RFM")
    st.caption("Frequency dihitung berdasarkan invoice unik, bukan jumlah baris item.")
    seg = rfm.groupby("Segmen",as_index=False).agg(Jumlah_Pelanggan=("Pelanggan_Standar","count"),Monetary=("Monetary","sum"))
    st.plotly_chart(px.bar(seg,x="Segmen",y="Jumlah_Pelanggan",title="Jumlah pelanggan per segmen"),use_container_width=True)
    st.dataframe(rfm.sort_values(["R","F","M"],ascending=False),use_container_width=True,hide_index=True)
    st.download_button("Unduh hasil RFM (CSV)",rfm.to_csv(index=False).encode("utf-8-sig"),"hasil_rfm_ptx.csv","text/csv")

elif page == "Product Intelligence — ABC":
    st.subheader("Product Intelligence — ABC")
    st.caption("ABC berdasarkan kontribusi nilai penjualan pada kolom Total.")
    a,b,c = st.columns(3)
    for col, cls in zip([a,b,c],["A","B","C"]):
        subset=abc[abc.ABC==cls]
        col.metric(f"SKU kelas {cls}",len(subset))
        col.caption(f"Kontribusi penjualan: {subset.Kontribusi.sum():.1%}")
    st.plotly_chart(px.bar(abc.head(20),x="Produk_Standar",y="Total_Penjualan",color="ABC",
                           title="20 produk dengan penjualan tertinggi"),use_container_width=True)
    st.dataframe(abc,use_container_width=True,hide_index=True)
    st.download_button("Unduh hasil ABC (CSV)",abc.to_csv(index=False).encode("utf-8-sig"),"hasil_abc_ptx.csv","text/csv")

elif page == "Demand Forecasting":
    st.subheader("Demand Forecasting — Uji baseline")
    st.warning("Uji ini bersifat eksploratif. Data historis pendek dan pola transaksi sporadis; jangan gunakan hasil sebagai kuantitas pembelian final.")
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        group = st.selectbox("Tingkat analisis",["Kategori","SKU"])
    with c2:
        freq = st.selectbox("Granularitas",["Mingguan","Bulanan"])
    with c3:
        metric = st.selectbox("Variabel",["Penjualan (Rp)","Kuantitas"])
    with c4:
        model = st.selectbox("Model baseline",["Naive","Moving Average","SES"])
    holdout = st.slider("Jumlah periode holdout",2,8,4)
    window = st.slider("Jendela Moving Average",2,8,4)
    alpha = st.slider("Alpha SES",0.1,0.9,0.3,0.1)
    group_col = category_col if group == "Kategori" else "Produk_Standar"
    res, metrics = forecast_eval(df,metric,group_col,model,holdout,freq,alpha,window)
    if res.empty:
        st.error("Data tidak cukup untuk kombinasi granularitas dan holdout ini.")
    else:
        st.dataframe(metrics.sort_values("WAPE"),use_container_width=True,hide_index=True)
        selected = st.selectbox("Lihat detail kelompok",metrics["Kelompok"].astype(str).tolist())
        detail=res[res["Kelompok"].astype(str)==selected]
        st.plotly_chart(px.line(detail,x="Periode",y=["Aktual","Prediksi"],markers=True,
                                title=f"Perbandingan aktual dan prediksi — {selected}"),use_container_width=True)
        st.download_button("Unduh evaluasi forecasting (CSV)",res.to_csv(index=False).encode("utf-8-sig"),
                           "evaluasi_forecasting_ptx.csv","text/csv")
        st.caption("MAE dan WAPE dihitung dari periode holdout. WAPE tidak terdefinisi bila total aktual nol.")

elif page == "Rekomendasi Taktis":
    st.subheader("Rekomendasi taktis — berbasis aturan")
    st.caption("Rekomendasi indikatif dari RFM dan ABC. Tidak menghitung kuantitas pembelian karena data stok, PO berjalan, lead time, dan safety stock belum tersedia.")
    merged = abc.merge(master if False else pd.DataFrame(), how="left") if False else abc.copy()
    top_customers=rfm.sort_values("Monetary",ascending=False).head(10)
    st.markdown("**Prioritas pelanggan berdasarkan Monetary tertinggi**")
    st.dataframe(top_customers[["Pelanggan_Standar","Recency","Frequency","Monetary","Segmen"]],use_container_width=True,hide_index=True)
    st.markdown("**Prioritas produk berdasarkan kelas ABC**")
    st.dataframe(abc[abc.ABC=="A"].head(20)[["Produk_Standar","Total_Penjualan","Kontribusi","Kumulatif","ABC"]],
                 use_container_width=True,hide_index=True)
    st.info("Aturan awal: pelanggan utama diprioritaskan untuk account review; pelanggan berisiko ditindaklanjuti sales; produk kelas A dipantau ketersediaan dan tren permintaannya. Semua keputusan memerlukan validasi manajer.")

else:
    st.subheader("Kualitas data dan batasan")
    checks = pd.DataFrame([
        ["Rentang tanggal",f"{df.Tgl.min():%d-%m-%Y} s.d. {df.Tgl.max():%d-%m-%Y}","Riwayat belum mencakup 12 bulan."],
        ["Invoice unik",df.Invoice_Standar.nunique(),"Frequency RFM memakai invoice unik."],
        ["Baris kategori belum resmi",int((df["Kategori_Resmi"].fillna("")=="").sum()),"Kategori usulan otomatis bukan pengganti master resmi."],
        ["Harga sumber kosong",int(df["Harga sumber"].isna().sum()) if "Harga sumber" in df.columns else "Tidak tersedia","Perlu konfirmasi."],
        ["ONGKIR kosong",int(df["ONGKIR"].isna().sum()) if "ONGKIR" in df.columns else "Tidak tersedia","Tidak otomatis dianggap nol."],
    ],columns=["Pemeriksaan","Hasil","Catatan"])
    st.dataframe(checks,use_container_width=True,hide_index=True)
    st.markdown("""
    **Batasan prototipe**
    - Kategori yang belum dipetakan resmi masih menggunakan kategori usulan berbasis kata kunci.
    - Satuan produk belum dijadikan dasar agregasi lintas SKU.
    - Forecast belum dapat dikonversi menjadi jumlah pembelian optimal.
    - Rekomendasi bersifat decision support, bukan keputusan otomatis.
    """)

st.divider()
st.caption("PT X — Prototipe penelitian Sistem Pendukung Keputusan Taktis | Hasil analitik mengikuti kualitas dan kelengkapan data yang diunggah.")

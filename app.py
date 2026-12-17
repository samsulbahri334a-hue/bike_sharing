import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.preprocessing import load_data, feature_columns
from src.eda import dataset_summary, data_quality
from src.train_model import MODEL_OPTIONS, train_and_evaluate, save_model
from src.prediction import make_input, predict_count

st.set_page_config(page_title="Bike Sharing Analytics | Kelompok 12", page_icon="🚲",
                   layout="wide", initial_sidebar_state="expanded")

# Tema warna dan CSS sederhana untuk tampilan dashboard.
st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 2.5rem;}
[data-testid="stMetric"] {background: rgba(90,140,180,.08); padding: 14px; border-radius: 12px;}
.hero {padding: 1.2rem 1.5rem; border-radius: 16px; background: linear-gradient(120deg,#123b55,#187a78); color:white; margin-bottom:1rem;}
.hero h1 {color:white; margin-bottom:.25rem;}
.small-note {color:#6b7280; font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_dataset():
    return load_data(ROOT / "day.csv")

df = get_dataset()
summary = dataset_summary(df)

with st.sidebar:
    st.markdown("## 🚲 Bike Sharing")
    st.caption("Analytics • EDA • Machine Learning")
    page = st.radio("Navigasi", [
        "Dashboard", "Dataset", "EDA", "Machine Learning",
        "Prediction", "Model Evaluation", "About Project"
    ])
    st.divider()
    st.caption("Tugas UAS Machine Learning")
    st.caption("Bike Sharing Data Set")
    st.caption("Dibuat Oleh")
    st.caption("Bima Bratasena (241011400440)")
    st.caption("Samsul Bahri (241011402880)")

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def label_season(v):
    return {1:"Spring", 2:"Summer", 3:"Fall", 4:"Winter"}.get(int(v), str(v))

def label_weather(v):
    return {1:"Clear / Partly cloudy", 2:"Mist / Cloudy", 3:"Light rain or snow", 4:"Heavy rain or snow"}.get(int(v), str(v))

if page == "Dashboard":
    hero("Bike Sharing Analytics", "Analisis pola penyewaan sepeda harian dan prediksi permintaan dengan Machine Learning.")
    st.write("Project ini mengolah data historis untuk memahami tren dan memperkirakan total penyewaan harian (`cnt`).")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Jumlah data", f'{summary["rows"]:,}')
    c2.metric("Jumlah fitur", len(feature_columns()))
    c3.metric("Rata-rata rentals/hari", f'{summary["mean_rentals"]:,.0f}')
    c4.metric("Total rental", f'{summary["total_rentals"]:,}')
    col1,col2 = st.columns([1.5,1])
    with col1:
        daily = df.sort_values("dteday")
        fig = px.line(daily, x="dteday", y="cnt", title="Tren total penyewaan harian",
                      labels={"dteday":"Tanggal","cnt":"Jumlah penyewaan"})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        monthly = df.groupby("mnth", as_index=False)["cnt"].mean()
        fig = px.bar(monthly, x="mnth", y="cnt", title="Rata-rata penyewaan per bulan",
                     labels={"mnth":"Bulan","cnt":"Rata-rata rentals"})
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Ringkasan data")
    st.write(f"Periode data: **{df.dteday.min().date()} – {df.dteday.max().date()}**.")
    st.write(f"Nilai `cnt` berkisar dari **{df.cnt.min():,}** hingga **{df.cnt.max():,}** penyewaan per hari.")
    st.info("Gunakan menu EDA untuk melihat hubungan antarvariabel, dan menu Machine Learning untuk melatih serta membandingkan model.")

elif page == "Dataset":
    hero("Dataset & Data Cleaning", "Lihat data asli, kualitas data, dan hasil pembersihan konservatif.")
    st.write("CSV dibaca dari file project `day.csv`. Kolom tanggal diparsing sebagai datetime (format hari-bulan-tahun). Missing numerik diisi median, missing non-numerik diisi modus, dan duplikat penuh dihapus bila ada.")
    c1,c2,c3 = st.columns(3)
    c1.metric("Baris",len(df)); c2.metric("Kolom",len(df.columns)); c3.metric("Missing setelah cleaning",int(df.isna().sum().sum()))
    with st.expander("Data 5 baris pertama", expanded=True): st.dataframe(df.head(), use_container_width=True)
    with st.expander("Data 5 baris terakhir"): st.dataframe(df.tail(), use_container_width=True)
    st.subheader("Filter data")
    col1,col2,col3 = st.columns(3)
    months = col1.multiselect("Bulan", sorted(df.mnth.unique()), default=sorted(df.mnth.unique()))
    seasons = col2.multiselect("Musim", sorted(df.season.unique()), default=sorted(df.season.unique()))
    weather = col3.multiselect("Cuaca", sorted(df.weathersit.unique()), default=sorted(df.weathersit.unique()))
    filtered = df[df.mnth.isin(months) & df.season.isin(seasons) & df.weathersit.isin(weather)]
    st.caption(f"{len(filtered):,} baris cocok dengan filter.")
    st.dataframe(filtered, use_container_width=True, height=350)
    st.subheader("Statistik deskriptif")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
    st.subheader("Data quality")
    st.dataframe(data_quality(df), use_container_width=True)
    st.write("Missing value:", df.isna().sum().to_frame("Jumlah"))
    st.write("Duplikat baris penuh:", int(df.duplicated().sum()))

elif page == "EDA":
    hero("Exploratory Data Analysis", "Eksplorasi visual untuk memahami tren, pola musiman, dan faktor terkait permintaan.")
    tab1,tab2 = st.tabs(["Visualisasi", "Insight berbasis data"])
    with tab1:
        st.subheader("1. Distribusi jumlah penyewaan")
        st.plotly_chart(px.histogram(df,x="cnt",nbins=30,title="Distribusi cnt",labels={"cnt":"Total rentals"}),use_container_width=True)
        st.subheader("2. Tren penyewaan berdasarkan tanggal")
        st.plotly_chart(px.line(df.sort_values("dteday"),x="dteday",y="cnt",title="Daily rental trend"),use_container_width=True)
        st.subheader("3. Rata-rata penyewaan per bulan")
        m=df.groupby("mnth",as_index=False)["cnt"].mean()
        st.plotly_chart(px.bar(m,x="mnth",y="cnt",title="Monthly average",labels={"mnth":"Bulan","cnt":"Rata-rata rentals"}),use_container_width=True)
        st.subheader("4. Rata-rata penyewaan per musim")
        s=df.groupby("season",as_index=False)["cnt"].mean(); s["Musim"]=s.season.map(label_season)
        st.plotly_chart(px.bar(s,x="Musim",y="cnt",title="Average rentals by season"),use_container_width=True)
        st.subheader("5. Hari kerja vs bukan hari kerja")
        w=df.groupby("workingday",as_index=False)["cnt"].mean(); w["Tipe hari"]=w.workingday.map({0:"Bukan hari kerja",1:"Hari kerja"})
        st.plotly_chart(px.bar(w,x="Tipe hari",y="cnt",title="Average rentals by working day"),use_container_width=True)
        st.subheader("6. Kondisi cuaca")
        weather_df=df.groupby("weathersit",as_index=False)["cnt"].mean(); weather_df["Cuaca"]=weather_df.weathersit.map(label_weather)
        st.plotly_chart(px.bar(weather_df,x="Cuaca",y="cnt",title="Average rentals by weather"),use_container_width=True)
        st.subheader("7. Temperatur dan penyewaan")
        st.plotly_chart(px.scatter(df,x="temp",y="cnt",color="season",title="Temperature vs rentals",labels={"temp":"Temperatur (normalized)","cnt":"Rentals"}),use_container_width=True)
        st.subheader("8. Kelembapan dan penyewaan")
        st.plotly_chart(px.scatter(df,x="hum",y="cnt",title="Humidity vs rentals",labels={"hum":"Kelembapan (normalized)","cnt":"Rentals"}),use_container_width=True)
        st.subheader("9. Kecepatan angin dan penyewaan")
        st.plotly_chart(px.scatter(df,x="windspeed",y="cnt",title="Wind speed vs rentals",labels={"windspeed":"Kecepatan angin (normalized)","cnt":"Rentals"}),use_container_width=True)
        st.subheader("10. Heatmap korelasi")
        corr=df.select_dtypes(include="number").corr()
        fig=px.imshow(corr,text_auto=".2f",aspect="auto",color_continuous_scale="RdBu_r",title="Correlation matrix")
        st.plotly_chart(fig,use_container_width=True)
    with tab2:
        st.subheader("Insight otomatis dari ringkasan dataset")
        month_avg=df.groupby("mnth")["cnt"].mean()
        season_avg=df.groupby("season")["cnt"].mean()
        weather_avg=df.groupby("weathersit")["cnt"].mean()
        corr_temp=df["temp"].corr(df["cnt"])
        corr_hum=df["hum"].corr(df["cnt"])
        corr_wind=df["windspeed"].corr(df["cnt"])
        st.write(f"- Bulan dengan rata-rata penyewaan tertinggi: **bulan {int(month_avg.idxmax())}** ({month_avg.max():,.0f} rentals/hari).")
        st.write(f"- Musim dengan rata-rata penyewaan tertinggi: **{label_season(season_avg.idxmax())}** ({season_avg.max():,.0f} rentals/hari).")
        st.write(f"- Kondisi cuaca dengan rata-rata tertinggi: **{label_weather(weather_avg.idxmax())}**.")
        st.write(f"- Korelasi Pearson temperatur dengan `cnt`: **{corr_temp:.3f}**.")
        st.write(f"- Korelasi Pearson kelembapan dengan `cnt`: **{corr_hum:.3f}**; kecepatan angin: **{corr_wind:.3f}**.")
        st.caption("Korelasi menunjukkan hubungan linear, bukan bukti sebab-akibat. Kategori musim/cuaca mengikuti encoding dataset.")
        st.write("Variabel yang digunakan model: season, yr, mnth, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed. Kolom casual dan registered dikeluarkan untuk menghindari target leakage.")

elif page == "Machine Learning":
    hero("Machine Learning", "Latih model regresi, ubah parameter, dan bandingkan performanya.")
    st.warning("Target `cnt` adalah nilai numerik, sehingga model menggunakan regresi. `casual` dan `registered` tidak digunakan sebagai fitur karena keduanya membentuk `cnt` (target leakage).")
    model_name=st.selectbox("Algoritma",MODEL_OPTIONS)
    col1,col2,col3=st.columns(3)
    test_size=col1.slider("Porsi data testing",0.1,0.4,0.2,0.05)
    max_depth=col2.slider("Max depth (tree)",2,30,12)
    n_estimators=col3.slider("Jumlah pohon (Random Forest)",50,500,200,50)
    if st.button("🚀 Train model",type="primary"):
        model,metrics,results,*_=train_and_evaluate(df,model_name,test_size=test_size,max_depth=max_depth,n_estimators=n_estimators)
        save_model(model,ROOT/"models"/"model.pkl")
        st.session_state["trained_model"]=model
        st.session_state["trained_name"]=model_name
        st.session_state["trained_metrics"]=metrics
        st.session_state["trained_results"]=results
        st.success(f"Model {model_name} berhasil dilatih dan disimpan.")
    if "trained_metrics" in st.session_state:
        st.subheader(f"Hasil: {st.session_state['trained_name']}")
        cols=st.columns(4)
        for col,(metric,value) in zip(cols,st.session_state["trained_metrics"].items()):
            col.metric(metric,f"{value:.3f}")
        st.dataframe(st.session_state["trained_results"].head(20),use_container_width=True)
        st.caption("Model tersimpan di models/model.pkl untuk sesi/project lokal. Pada Cloud, file hasil training runtime bisa bersifat sementara; retrain setelah deploy bila diperlukan.")
    st.subheader("Perbandingan model")
    if st.button("Bandingkan semua model"):
        rows=[]
        for name in MODEL_OPTIONS:
            _,metrics,_,*_=train_and_evaluate(df,name,test_size=test_size,max_depth=max_depth,n_estimators=n_estimators)
            rows.append({"Model":name,**metrics})
        compare=pd.DataFrame(rows).sort_values("RMSE")
        st.session_state["comparison"]=compare
    if "comparison" in st.session_state:
        st.dataframe(st.session_state["comparison"],use_container_width=True)
        st.write("Model dengan RMSE terkecil pada split yang sama memiliki error rata-rata kuadrat akar paling rendah. Nilai ini bukan jaminan performa pada data masa depan.")

elif page == "Prediction":
    hero("Prediksi Penyewaan", "Masukkan kondisi hari untuk mengestimasi total rental sepeda.")
    if "trained_model" not in st.session_state:
        st.info("Latih model terlebih dahulu pada menu Machine Learning. Untuk prediksi, model perlu tersedia di sesi aplikasi.")
    else:
        st.caption("Gunakan skala fitur cuaca/temperatur yang sesuai dengan dataset; kolom temp, atemp, hum, windspeed tersimpan dalam skala normalisasi.")
        with st.form("prediction_form"):
            c1,c2,c3=st.columns(3)
            season=c1.selectbox("Musim", [1,2,3,4],format_func=label_season)
            year=c2.selectbox("Tahun (yr)",[0,1],format_func=lambda x:"2018 (0)" if x==0 else "2019 (1)")
            month=c3.selectbox("Bulan (mnth)",list(range(1,13)))
            holiday=c1.selectbox("Hari libur (holiday)",[0,1],format_func=lambda x:"Tidak" if x==0 else "Ya")
            weekday=c2.selectbox("Hari (weekday)",list(range(7)),format_func=lambda x:["Minggu","Senin","Selasa","Rabu","Kamis","Jumat","Sabtu"][x])
            workingday=c3.selectbox("Hari kerja (workingday)",[0,1],format_func=lambda x:"Tidak" if x==0 else "Ya")
            weather=c1.selectbox("Kondisi cuaca", [1,2,3],format_func=label_weather)
            temp=c2.slider("Temperatur (normalized)",0.0,1.0,0.5)
            atemp=c3.slider("Temperatur terasa (normalized)",0.0,1.0,0.5)
            humidity=c1.slider("Kelembapan (normalized)",0.0,1.0,0.6)
            windspeed=c2.slider("Kecepatan angin (normalized)",0.0,1.0,0.2)
            submit=st.form_submit_button("Prediksi jumlah rental",type="primary")
        if submit:
            row=make_input(season,year,month,holiday,weekday,workingday,weather,temp,atemp,humidity,windspeed)
            estimate=predict_count(st.session_state["trained_model"],row)
            st.success(f"Estimasi total penyewaan: **{estimate:,.0f} sepeda**")
            st.caption(f"Model yang digunakan: {st.session_state['trained_name']}. Ini estimasi statistik, bukan jaminan jumlah aktual.")

elif page == "Model Evaluation":
    hero("Model Evaluation", "Metric regresi, visualisasi hasil prediksi, dan perbandingan algoritma.")
    if "trained_metrics" not in st.session_state:
        st.info("Belum ada hasil training. Buka Machine Learning lalu latih model atau bandingkan semua model.")
    else:
        metrics=st.session_state["trained_metrics"]
        c=st.columns(4)
        for col,(name,val) in zip(c,metrics.items()): col.metric(name,f"{val:.3f}")
        results=st.session_state["trained_results"]
        fig=px.scatter(results,x="Aktual",y="Prediksi",title="Aktual vs Prediksi")
        lo=min(results.Aktual.min(),results.Prediksi.min()); hi=max(results.Aktual.max(),results.Prediksi.max())
        fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode="lines",name="Prediksi ideal"))
        st.plotly_chart(fig,use_container_width=True)
        st.plotly_chart(px.scatter(results,x="Prediksi",y="Residual",title="Residual plot"),use_container_width=True)
        st.dataframe(results,use_container_width=True)
        if "comparison" in st.session_state:
            st.subheader("Perbandingan algoritma")
            st.dataframe(st.session_state["comparison"],use_container_width=True)
    st.markdown("""
    **Makna metric**
    - **MAE:** rata-rata selisih absolut; makin kecil makin baik.
    - **MSE:** rata-rata error kuadrat; menghukum error besar lebih kuat.
    - **RMSE:** akar MSE, kembali ke satuan jumlah rental; makin kecil makin baik.
    - **R²:** proporsi variasi target yang dijelaskan model; mendekati 1 umumnya lebih baik.
    """)

else:
    hero("About Project", "Project pembelajaran analisis data dan Machine Learning berbasis Streamlit.")
    st.markdown("""
    **Nama:** Bike Sharing Data Analysis and Prediction Using Streamlit

    **Tujuan:** melakukan data cleaning, EDA, membangun model regresi, mengevaluasi metrik, dan menyediakan form prediksi interaktif.

    **Dataset:** `day.csv` berisi catatan penyewaan sepeda harian. Target prediksi adalah `cnt`.

    **Algoritma:** Linear Regression sebagai baseline, Decision Tree Regressor, dan Random Forest Regressor.

    **Library:** Python, Streamlit, Pandas, NumPy, Plotly, scikit-learn, Joblib.

    **Kelompok / mahasiswa:** [Kelompok 12 | Bima Bratasena (241011400440) | samsul bahri (241011402880)].

    **Referensi metodologi:** Buku *Implementasi Machine Learning Berbasis Web dengan Framework Streamlit*, Bab 3–7 yang membahas tahapan dataset, pembersihan data, pembuatan model, evaluasi, penyimpanan, dan GUI Streamlit. Algoritma disesuaikan dengan target numerik `cnt` sehingga digunakan regresi.
    """)

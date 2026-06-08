"""
app.py  (09'un yenilenmiş hali - bunu kullan)
Deprem Sonrası Yol Kapanma Riski ve Güvenli Rota - Fatih, İstanbul

YENİLİKLER:
- Açılışta TÜM ağ risk renkleriyle gösterilir (kırmızı = kapanma riski yüksek)
- Üstte özet: kaç segment / % kaçı yüksek riskli
- Daha temiz arayüz, net lejant, açıklama
- Tıkla -> en güvenli rota üste çizilir

Yerel çalıştırma:
    pip install streamlit folium streamlit-folium osmnx networkx geopandas joblib xgboost
    streamlit run app.py

Gerekli dosyalar: veri/fatih_yol_agi.graphml, veri/tahmin.gpkg, kritik_tesisler.csv
"""

import streamlit as st
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox
import folium
from streamlit_folium import st_folium

ALPHA = 6.0
HEDEF = {"hastane": "🏥 Hastane", "toplanma_alani": "⛺ Toplanma Alanı", "karakol": "🚓 Karakol"}
RENK = [("#1a6634", "Kesin Açık"), ("#66c266", "B.İht. Açık"), ("#f2d12e", "Belirsiz"),
        ("#f08c2e", "B.İht. Kapalı"), ("#d92b2b", "Kesin Kapalı")]

st.set_page_config(page_title="Fatih Deprem Yol Riski", layout="wide")


@st.cache_resource
def yukle():
    G = ox.load_graphml("veri/fatih_yol_agi.graphml")
    seg = gpd.read_file("veri/tahmin.gpkg").to_crs(4326)
    seg["geometry"] = seg.geometry.simplify(0.00008)   # çizim hızlandırma
    fac = pd.read_csv("kritik_tesisler.csv")
    fac["node"] = ox.distance.nearest_nodes(G, fac["boylam"].values, fac["enlem"].values)
    olas = {(int(u), int(v)): float(p) for u, v, p in
            zip(seg["u"], seg["v"], seg["kapanma_olasiligi"])} if "u" in seg.columns else {}
    return G, seg, fac, olas


# u,v tahmin.gpkg'de yoksa tahmin.csv'den al
@st.cache_resource
def uv_olas():
    try:
        t = pd.read_csv("tahmin.csv")
        return {(int(r.u), int(r.v)): float(r.kapanma_olasiligi) for r in t.itertuples()}
    except Exception:
        return {}


G, seg, fac, _olas = yukle()
OLAS = _olas or uv_olas()

st.title("🧭 Fatih — Deprem Sonrası Yol Kapanma Riski")

# --- Kenar çubuğu ---
with st.sidebar:
    st.header("Ayarlar")
    siddet = st.slider("Deprem şiddeti (Mw)", 5.0, 8.5, 7.5, 0.1)
    st.caption("Temel veri Mw 7,5 senaryosudur (İBB/KOERI). Kaydırıcı olasılıkları açıklayıcı ölçekler.")
    hedef = st.selectbox("Gitmek istediğiniz yer", list(HEDEF), format_func=lambda k: HEDEF[k])
    st.markdown("---")
    st.markdown("**Renk Lejantı**")
    for c, ad in RENK:
        st.markdown(f"<span style='color:{c};font-size:20px'>■</span> {ad}", unsafe_allow_html=True)
    st.markdown("---")
    st.info("Haritaya tıklayarak **bulunduğunuz konumu** seçin; en güvenli rota çizilsin.")
    if st.button("🔄 Konumu sıfırla"):
        st.session_state.bas = None
        st.rerun()

faktor = 2 ** ((siddet - 7.5) / 1.0)


def ayarli(p): return min(max(p * faktor, 0.0), 1.0)
def kat(p): return 0 if p < .2 else 1 if p < .4 else 2 if p < .6 else 3 if p < .8 else 4
def renk(p): return RENK[kat(p)][0]


seg["olasilik"] = seg["kapanma_olasiligi"].map(ayarli)
seg["renk"] = seg["olasilik"].map(renk)

# --- Özet bant ---
yuksek = int((seg["olasilik"] >= 0.6).sum())
toplam = len(seg)
c1, c2, c3 = st.columns(3)
c1.metric("Toplam yol segmenti", f"{toplam:,}")
c2.metric(f"Yüksek riskli (Mw {siddet})", f"{yuksek:,}", f"%{100*yuksek/toplam:.1f}")
c3.metric("Kritik tesis", f"{(fac['tip']==hedef).sum()} {HEDEF[hedef].split()[1]}")

if "bas" not in st.session_state:
    st.session_state.bas = None

# --- Harita: TÜM ağı renkli çiz (açılışta görünür) ---
m = folium.Map(location=[41.012, 28.949], zoom_start=14, tiles="cartodbpositron")
folium.GeoJson(
    seg[["geometry", "renk"]].to_json(),
    style_function=lambda f: {"color": f["properties"]["renk"], "weight": 2, "opacity": 0.75},
).add_to(m)
for r in fac[fac["tip"] == hedef].itertuples():
    folium.CircleMarker([r.enlem, r.boylam], radius=4, color="#1f4e8c",
                        fill=True, fill_opacity=0.9).add_to(m)

# --- Rota (tıklanmışsa) ---
rota = []
if st.session_state.bas:
    blat, blng = st.session_state.bas
    folium.Marker([blat, blng], tooltip="Konumunuz",
                  icon=folium.Icon(color="green", icon="user", prefix="fa")).add_to(m)
    for u, v, d in G.edges(data=True):
        d["agirlik"] = d.get("length", 1.0) * (1 + ALPHA * ayarli(OLAS.get((u, v), 0.0)))
    try:
        bn = ox.distance.nearest_nodes(G, blng, blat)
        uzn, yollar = nx.single_source_dijkstra(G, bn, weight="agirlik")
        hn = [(uzn[n], n) for n in set(fac[fac["tip"] == hedef]["node"]) if n in uzn]
        if hn:
            _, hedefn = min(hn)
            yol = yollar[hedefn]
            # alt çizgi (rota vurgusu) + üstüne renkli risk
            folium.PolyLine([(G.nodes[n]["y"], G.nodes[n]["x"]) for n in yol],
                            color="#1a1a1a", weight=9, opacity=0.5).add_to(m)
            for u, v in zip(yol[:-1], yol[1:]):
                p = ayarli(OLAS.get((u, v), 0.0))
                folium.PolyLine([(G.nodes[u]["y"], G.nodes[u]["x"]),
                                 (G.nodes[v]["y"], G.nodes[v]["x"])],
                                color=renk(p), weight=5, opacity=1).add_to(m)
                ad = G.get_edge_data(u, v)[0].get("name", "İsimsiz yol")
                rota.append((ad[0] if isinstance(ad, list) else ad, p))
            folium.Marker([G.nodes[hedefn]["y"], G.nodes[hedefn]["x"]], tooltip=HEDEF[hedef],
                          icon=folium.Icon(color="red", icon="flag", prefix="fa")).add_to(m)
        else:
            st.warning("Bu hedefe ulaşılabilir rota bulunamadı.")
    except Exception as e:
        st.error(f"Rota hesaplanamadı: {e}")

sol, sag = st.columns([3, 2])
with sol:
    out = st_folium(m, width=760, height=600)
    if out and out.get("last_clicked"):
        yeni = (out["last_clicked"]["lat"], out["last_clicked"]["lng"])
        if yeni != st.session_state.bas:
            st.session_state.bas = yeni
            st.rerun()
with sag:
    st.subheader("Önerilen Güvenli Rota")
    if not st.session_state.bas:
        st.info("👆 Başlamak için haritada konumunuza tıklayın.")
    elif rota:
        gor = []
        for ad, p in rota:
            if ad not in gor:
                gor.append(ad)
                durum = "✅" if p < .4 else "⚠️" if p < .6 else "⛔"
                st.write(f"{durum} **{ad}** — %{p*100:.0f} kapanma olasılığı")
# -*- coding: utf-8 -*-
import os
import json
import pickle
import warnings
import calendar
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Korea Climate · 대한민국 기후", layout="wide")

DATA_PATH = "korea_asos_daily_temperature_1970_2025.csv"
GEO_JSON = "korea_geo.json"
CLIMATE_JSON = "climate_data.json"
TEMPLATE = "viz_template.html"
FEATURES = ["year", "day_of_year", "sin_day", "cos_day", "sin2_day", "cos2_day"]
REF_YEAR = 2025.0

geo_data = {
    "서울": {"lat": 37.5665, "lon": 126.9780, "stnId": 108},
    "인천": {"lat": 37.4563, "lon": 126.7052, "stnId": 112},
    "대전": {"lat": 36.3504, "lon": 127.3845, "stnId": 133},
    "대구": {"lat": 35.8714, "lon": 128.6014, "stnId": 143},
    "광주": {"lat": 35.1595, "lon": 126.8526, "stnId": 156},
    "부산": {"lat": 35.1796, "lon": 129.0756, "stnId": 159},
    "제주": {"lat": 33.4996, "lon": 126.5312, "stnId": 184},
}
CLIP = {"rhm": (0, 100), "rn": (0, None), "ws": (0, None)}

# ── 설정 영구 저장 (테마 / API 키 / 모델명) ──────────────────
CONFIG_PATH = "climy_config.json"


def load_config():
    try:
        return json.load(open(CONFIG_PATH, encoding="utf-8"))
    except Exception:
        return {}


def save_config():
    try:
        json.dump({"theme": st.session_state.get("theme", "dark"),
                   "lang": st.session_state.get("lang", "ko"),
                   "gkey": st.session_state.get("gkey", ""),
                   "gmodel": st.session_state.get("gmodel", "gemini-2.5-flash")},
                  open(CONFIG_PATH, "w", encoding="utf-8"), ensure_ascii=False)
    except Exception:
        pass


_cfg = load_config()
st.session_state.setdefault("theme", _cfg.get("theme", "dark"))
st.session_state.setdefault("lang", _cfg.get("lang", "ko"))
st.session_state.setdefault("gkey", _cfg.get("gkey", ""))
st.session_state.setdefault("gmodel", _cfg.get("gmodel", "gemini-2.5-flash"))
THEME = st.session_state.theme
IS_LIGHT = THEME == "light"
LANG = st.session_state.lang
DIM = "#5a6789" if IS_LIGHT else "#7c89b0"


def L(ko, en):
    """언어에 따라 문자열 선택 (ko/en)."""
    return en if LANG == "en" else ko


CITY_EN = {"서울": "Seoul", "인천": "Incheon", "대전": "Daejeon", "대구": "Daegu",
           "광주": "Gwangju", "부산": "Busan", "제주": "Jeju"}
TYPE_EN = {"avg": "Avg temp", "min": "Min temp", "max": "Max temp",
           "rhm": "Humidity", "rn": "Precip", "ws": "Wind"}


def cityname(k):
    return CITY_EN.get(k, k) if LANG == "en" else k


def typename(key):
    return TYPE_EN.get(key, key) if LANG == "en" else TYPE_META[key]["label"]

# ── 앱 테마 CSS ──────────────────────────────────────────────
if IS_LIGHT:
    st.markdown("""<style>
      .stApp{background:#f4f7fd;color:#16203a}
      h1,h2,h3,h4,h5,p,span,label,li,.stMarkdown{color:#16203a !important}
    </style>""", unsafe_allow_html=True)
else:
    st.markdown("""<style>
      .stApp{background:#070b16;color:#dbe4ff}
      h1,h2,h3,h4,h5,p,span,label,li,.stMarkdown{color:#dbe4ff !important}
    </style>""", unsafe_allow_html=True)


def plot_theme():
    if IS_LIGHT:
        return dict(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font_color="#16203a")
    return dict(plot_bgcolor="#0f172a", paper_bgcolor="#0f172a", font_color="#e2e8f0")


# ════════════════════════════════════════════════════════════
# 로딩
# ════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_raw_data(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["tm"] = pd.to_datetime(df["tm"])
    df["year"] = df["tm"].dt.year
    df["sumRn"] = df["sumRn"].fillna(0.0)
    return df


def ensure_precomputed():
    if not os.path.exists(GEO_JSON):
        import gen_geo; gen_geo.main()
    if not (os.path.exists(CLIMATE_JSON) and os.path.exists("model_rhm_108.pkl")):
        if not os.path.exists("model_rhm_108.pkl"):
            import train_models; train_models.main()
        import gen_climate; gen_climate.main()


@st.cache_data(show_spinner=False)
def load_clim():
    ensure_precomputed()
    return json.load(open(CLIMATE_JSON, encoding="utf-8"))


COMPONENT_DIR = "climy_component"


@st.cache_resource(show_spinner=False)
def get_map_component():
    """지도 클릭을 Python 으로 되돌려받는 양방향 컴포넌트를 등록한다."""
    ensure_precomputed()
    os.makedirs(COMPONENT_DIR, exist_ok=True)
    tpl = open(TEMPLATE, encoding="utf-8").read()
    geo = open(GEO_JSON, encoding="utf-8").read()
    clim = open(CLIMATE_JSON, encoding="utf-8").read()
    proto = open("component_protocol.html", encoding="utf-8").read()
    html = (tpl.replace("/*__GEO__*/", geo)
               .replace("/*__CLIMATE__*/", clim)
               .replace("__THEME__", "dark") + "\n" + proto)
    with open(os.path.join(COMPONENT_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    return components.declare_component("climy_map", path=os.path.abspath(COMPONENT_DIR))


try:
    raw_df = load_raw_data(DATA_PATH)
except Exception as e:
    st.error(L(f"❌ 데이터 파일 오류: {e}", f"❌ Data file error: {e}"))
    st.stop()

with st.spinner(L("기후 데이터 불러오는 중...", "Loading climate data...")):
    CLIM = load_clim()

STN_IDX = {s["id"]: i for i, s in enumerate(CLIM["stations"])}
TYPE_META = {t["key"]: t for t in CLIM["types"]}
TYPE_LABELS = {t["label"]: t["key"] for t in CLIM["types"]}


# ── 예측 (미리 계산된 주간 그리드에서 보간 — 런타임에 pkl/sklearn 불필요) ──
def predict_series(city, ctype, dates):
    sidx = STN_IDX[geo_data[city]["stnId"]]
    dts = pd.DatetimeIndex(dates)
    nF = CLIM["nFrames"]
    frac = np.asarray((dts - pd.Timestamp(CLIM["start"])) / pd.Timedelta(days=CLIM["stepDays"]), dtype=float)
    frac = np.clip(frac, 0, nF - 1)
    f0 = np.floor(frac).astype(int)
    f1 = np.minimum(nF - 1, f0 + 1)
    a = frac - f0

    def interp(row):
        g = np.asarray(row, dtype=float)
        return g[f0] * (1 - a) + g[f1] * a

    if ctype in ("avg", "min", "max"):
        val = interp(CLIM["grids"]["avg"][sidx])
        doy = np.minimum(365, dts.dayofyear.values - 1)
        if ctype == "min":
            val = val + np.array(CLIM["offMin"][sidx])[doy]
        elif ctype == "max":
            val = val + np.array(CLIM["offMax"][sidx])[doy]
    else:
        val = interp(CLIM["grids"][ctype][sidx])
    return np.round(val, TYPE_META[ctype]["dec"])


def safe_date(y, m, d):
    return datetime(y, m, min(d, calendar.monthrange(y, m)[1]))


# ── 옷차림 추천 ──────────────────────────────────────────────
OUTFIT_TIERS = [  # (최저기온, 이모지, (ko추천,en추천), 색, (ko체감,en체감))
    (28, "🥵", ("민소매·반팔·반바지·원피스", "Tank top, tee, shorts, dress"), "#ef4444", ("매우 더움", "Very hot")),
    (23, "😎", ("반팔·얇은 셔츠·반바지·면바지", "Tee, light shirt, shorts, chinos"), "#f97316", ("더움", "Hot")),
    (20, "🙂", ("긴팔·얇은 가디건·면바지·청바지", "Long sleeve, light cardigan, jeans"), "#eab308", ("따뜻/선선", "Warm/Mild")),
    (17, "🍃", ("얇은 니트·맨투맨·가디건·청바지", "Light knit, sweatshirt, cardigan, jeans"), "#22c55e", ("선선", "Mild")),
    (12, "🧥", ("자켓·가디건·야상·스타킹·청바지", "Jacket, cardigan, jeans, tights"), "#14b8a6", ("쌀쌀", "Cool")),
    (9,  "🧥", ("트렌치코트·야상·점퍼·스타킹", "Trench coat, field jacket, jumper"), "#0ea5e9", ("추움", "Cold")),
    (5,  "🧣", ("코트·가죽자켓·히트텍·니트", "Coat, leather jacket, thermal, knit"), "#6366f1", ("많이 추움", "Very cold")),
    (-100, "❄️", ("패딩·두꺼운 코트·목도리·기모제품", "Padded coat, heavy coat, scarf, fleece"), "#a855f7", ("혹한", "Freezing")),
]


def outfit_reco(temp):
    for thr, emoji, rec, color, feel in OUTFIT_TIERS:
        if temp >= thr:
            return emoji, rec, color, feel
    return OUTFIT_TIERS[-1][1:]


def render_outfit(city, the_date, title):
    """해당 날짜의 예측 기온/강수/바람으로 옷차림 카드를 그린다."""
    dt_ = datetime.combine(the_date, datetime.min.time()) if not isinstance(the_date, datetime) else the_date
    t = float(predict_series(city, "avg", [dt_])[0])
    rain = float(predict_series(city, "rn", [dt_])[0])
    wind = float(predict_series(city, "ws", [dt_])[0])
    emoji, rec, color, feel = outfit_reco(t)
    rec = rec[1] if LANG == "en" else rec[0]
    feel = feel[1] if LANG == "en" else feel[0]
    extras = []
    if rain >= 3.0:
        extras.append(L("☔ 우산", "☔ Umbrella"))
    if wind >= 6.0:
        extras.append(L("🌬️ 바람막이", "🌬️ Windbreaker"))
    extra_txt = ("　" + " · ".join(extras)) if extras else ""
    st.markdown(
        f"""<div style="border:1px solid {color}66;background:{color}1f;border-radius:14px;padding:14px 18px;margin:2px 0">
          <div style="font-size:12.5px;color:{DIM}">{title} · {cityname(city)} · {dt_.strftime('%Y-%m-%d')} ({feel})</div>
          <div style="font-size:23px;font-weight:800;margin:5px 0">{emoji} {t:.1f}°C{extra_txt}</div>
          <div style="font-size:15px;line-height:1.5">👕 <b>{rec}</b></div>
        </div>""",
        unsafe_allow_html=True,
    )


def gemini_generate(prompt):
    key = st.session_state.gkey.strip()
    model = st.session_state.gmodel.strip() or "gemini-2.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    r = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=40)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def station_chart(city2, height=340, compact=False):
    """관측소별 과거 기온 추이 그래프 (지도 클릭/선택으로 제어)."""
    sid2 = geo_data[city2]["stnId"]
    df_s = raw_df[raw_df["stnId"] == sid2].dropna(subset=["avgTa"]).copy()
    yearly = df_s.groupby("year")["avgTa"].mean().reset_index()
    z = np.polyfit(yearly["year"], yearly["avgTa"], 1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yearly["year"], y=yearly["avgTa"], mode="lines",
                             line=dict(color="#38bdf8", width=2), name=L("연평균기온", "Annual avg")))
    fig.add_trace(go.Scatter(x=yearly["year"], y=np.poly1d(z)(yearly["year"]), mode="lines",
                             line=dict(color="#f472b6", dash="dash"),
                             name=L(f"추세 {z[0]*10:+.2f}°C/10년", f"Trend {z[0]*10:+.2f}°C/decade")))
    fig.update_layout(title=L(f"{city2} 연도별 평균기온 (1970~2025)", f"{cityname(city2)} annual avg temp (1970–2025)"),
                      xaxis_title=L("연도", "Year"), yaxis_title=L("평균기온(°C)", "Avg temp (°C)"),
                      height=height, legend=dict(orientation="h", y=1.15), margin=dict(t=44, b=10),
                      **plot_theme())
    st.plotly_chart(fig, use_container_width=True)

    recent = df_s[df_s["year"] >= 2020]
    if compact:
        c1, c2 = st.columns(2)
        c1.metric(L("최근 평균", "Recent avg"), f"{recent['avgTa'].mean():.1f}°C")
        c2.metric(L("온난화 추세", "Warming"), f"{z[0]*10:+.2f}°C" + L("/10년", "/dec"))
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(L("최근 평균기온", "Recent avg"), f"{recent['avgTa'].mean():.1f}°C")
        c2.metric(L("최고기온", "Max"), f"{recent['maxTa'].max():.1f}°C")
        c3.metric(L("최저기온", "Min"), f"{recent['minTa'].min():.1f}°C")
        c4.metric(L("온난화 추세", "Warming"), f"{z[0]*10:+.2f}°C" + L("/10년", "/dec"))


# ════════════════════════════════════════════════════════════
# 헤더 & 상태 유지 네비게이션 (탭 대신 segmented_control)
# ════════════════════════════════════════════════════════════
st.markdown(
    L(f"<h1 style='margin-bottom:0'>🌏 대한민국 기후 데이터 시각화 &amp; AI 기온 예측</h1>"
      f"<p style='color:{DIM};margin-top:4px'>1970년 관측부터 2126년 예측까지 · "
      f"RandomForest 계절 모델 + 실측 추세 · 기온·습도·강수·풍속</p>",
      f"<h1 style='margin-bottom:0'>🌏 Korea Climate Visualization &amp; AI Temperature Forecast</h1>"
      f"<p style='color:{DIM};margin-top:4px'>From 1970 observations to 2126 projections · "
      f"RandomForest seasonal model + observed trend · temp · humidity · precip · wind</p>"),
    unsafe_allow_html=True,
)

NAV_KEYS = ["intro", "map", "predict", "settings"]
NAV_LABELS = {
    "intro": L("📖 소개", "📖 About"),
    "map": L("🗺️ 인터랙티브 지도", "🗺️ Interactive Map"),
    "predict": L("🔮 AI 예측", "🔮 AI Forecast"),
    "settings": L("⚙️ 설정", "⚙️ Settings"),
}
nav = st.segmented_control("menu", NAV_KEYS, default="intro", key="nav",
                           format_func=lambda k: NAV_LABELS[k], label_visibility="collapsed")
if nav is None:
    nav = "intro"

# ── 소개 ─────────────────────────────────────────────────────
if nav == "intro":
    st.subheader(L("📖 기후변화, 무엇이 다가오고 우리는 무엇을 해야 할까",
                   "📖 Climate change: what's coming and what we must do"))

    oc1, oc2 = st.columns([1, 3])
    with oc1:
        today_city = st.selectbox(L("지역", "Region"), list(geo_data.keys()),
                                  key="today_city", format_func=cityname)
    with oc2:
        render_outfit(today_city, datetime.today(), L("👕 오늘의 옷차림", "👕 Today's outfit"))

    st.markdown(L("""
대한민국은 **지난 50여 년간 10년마다 약 0.3~0.4°C씩 꾸준히 더워졌습니다.** 이 앱의 예측(계절 모델 + 실측 추세)에
따르면 이대로라면 21세기 말 한반도의 여름은 지금보다 **수 도(°C) 더 뜨거워지고, 폭염·열대야가 크게 늘며**,
습도·강수 패턴도 달라질 것으로 보입니다. 세계 기후학계는 이 변화의 폭을 **배출 시나리오(SSP·RCP)** 로 나타냅니다.
""", """
Over **the past ~50 years, Korea has warmed steadily by about 0.3–0.4°C per decade.** By this app's projection
(seasonal model + observed trend), by the end of the century Korean summers could be **several °C hotter, with far more
heatwaves and tropical nights**, and shifting humidity and rainfall patterns. Climate science frames the range of this
change with **emission scenarios (SSP · RCP).**
"""))

    # ── SSP + RCP 합친 그래프 ──
    st.markdown(L("##### 🌡️ SSP · RCP 시나리오별 지구 평균기온 상승 전망",
                  "##### 🌡️ Projected global warming by SSP · RCP scenario"))
    hist_y = np.arange(1990, 2021)
    hist_v = 0.45 + (hist_y - 1990) / 30 * (1.10 - 0.45)
    fy = np.arange(2020, 2101)
    x = (fy - 2020) / 80.0

    def curve(end): return 1.10 + (end - 1.10) * x ** 1.25

    scen = [  # (label, 2100 anomaly °C vs 산업화 이전, color, dash, group)
        ("SSP1-2.6", 1.8, "#38bdf8", "solid", "SSP"),
        ("SSP2-4.5", 2.7, "#f59e0b", "solid", "SSP"),
        ("SSP5-8.5", 4.4, "#ef4444", "solid", "SSP"),
        ("RCP2.6", 1.6, "#7dd3fc", "dash", "RCP"),
        ("RCP4.5", 2.4, "#fcd34d", "dash", "RCP"),
        ("RCP8.5", 4.3, "#b91c1c", "dash", "RCP"),
    ]
    figs = go.Figure()
    figs.add_trace(go.Scatter(x=hist_y, y=hist_v, mode="lines",
                              line=dict(color="#94a3b8", width=3), name=L("관측(역사)", "Observed")))
    for label, end, color, dash, grp in scen:
        figs.add_trace(go.Scatter(x=fy, y=curve(end), mode="lines",
                                  line=dict(color=color, width=2.4, dash=dash),
                                  name=f"{grp} · {label} (~{end}°C)"))
    figs.add_hline(y=1.5, line_dash="dot", line_color="#22c55e",
                   annotation_text=L("파리협정 1.5°C", "Paris 1.5°C"), annotation_position="right")
    figs.add_hline(y=2.0, line_dash="dot", line_color="#f97316",
                   annotation_text=L("2.0°C 한계선", "2.0°C limit"), annotation_position="right")
    figs.update_layout(height=440, xaxis_title=L("연도", "Year"),
                       yaxis_title=L("산업화 이전 대비 기온 상승(°C)", "Warming vs pre-industrial (°C)"),
                       legend=dict(orientation="h", y=-0.22),
                       margin=dict(t=20), **plot_theme())
    st.plotly_chart(figs, use_container_width=True)
    st.caption(L("※ IPCC AR5(RCP)·AR6(SSP)의 대표 시나리오 전망치를 교육용으로 도식화한 것입니다. "
                 "실선=SSP(신 시나리오), 점선=RCP(구 시나리오). 한반도는 지구 평균보다 더 빠르게 더워지는 경향이 있습니다.",
                 "※ An educational sketch of representative IPCC AR5 (RCP) / AR6 (SSP) scenario projections. "
                 "Solid = SSP (newer), dashed = RCP (older). Korea tends to warm faster than the global average."))

    st.markdown(L("""
- **SSP**(공통사회경제경로, IPCC AR6) / **RCP**(대표농도경로, IPCC AR5)는 *미래에 온실가스를 얼마나 배출하느냐*에 따른 시나리오입니다.
- **낮은 숫자(1.9·2.6)** = 탄소중립 등 강력한 감축 → 상승 폭 작음. **높은 숫자(7.0·8.5)** = 지금처럼 배출 → 파국적 상승.
- 즉 **미래 기후는 정해진 것이 아니라 '지금 우리의 선택'** 에 달려 있습니다.
""", """
- **SSP** (Shared Socioeconomic Pathways, IPCC AR6) / **RCP** (Representative Concentration Pathways, IPCC AR5) are scenarios based on *how much greenhouse gas we emit in the future*.
- **Lower numbers (1.9 · 2.6)** = strong cuts like carbon neutrality → small rise. **Higher numbers (7.0 · 8.5)** = business-as-usual → catastrophic rise.
- In short, **the future climate is not fixed — it depends on the choices we make now.**
"""))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(L("""
##### 🛡️ 어떻게 **대비(적응)** 할까
- **폭염·열대야**: 무더위 쉼터·냉방 취약계층 보호, 도시 녹지·물순환으로 열섬 완화
- **물 관리**: 가뭄·집중호우 양극화 대비 저수·배수 인프라, 스마트 물관리
- **농업·생태**: 재배 적지 북상에 맞춘 작물 전환, 아열대 작물·병해충 대응
- **건강**: 온열질환·감염병 매개체 확산 감시, 대기질 관리
- **해안·인프라**: 해수면 상승·태풍 강화 대비 방재 설계 강화
""", """
##### 🛡️ How to **adapt**
- **Heatwaves / tropical nights**: cooling shelters, protect vulnerable groups, urban greenery & water cycle to ease heat islands
- **Water**: reservoirs & drainage for drought / downpour extremes, smart water management
- **Agriculture / ecology**: shift crops as suitable zones move north, subtropical crops & pest control
- **Health**: monitor heat illness & disease vectors, manage air quality
- **Coast / infrastructure**: stronger disaster design for sea-level rise & intensifying typhoons
"""))
    with c2:
        st.markdown(L("""
##### 🌱 어떻게 **예방(완화)** 할까
- **에너지 전환**: 석탄→재생에너지(태양광·풍력), 2050 탄소중립 이행
- **효율화**: 건물 단열·고효율 기기, 산업 공정 저탄소화
- **교통**: 대중교통·전기차·자전거, 항공·자동차 배출 감축
- **자연 기반 해법**: 숲·갯벌·습지 복원으로 탄소 흡수
- **개인 실천**: 절전·대중교통·재활용·저탄소 식단·불필요한 소비 줄이기
""", """
##### 🌱 How to **mitigate**
- **Energy transition**: coal → renewables (solar / wind), reach carbon neutrality by 2050
- **Efficiency**: building insulation, high-efficiency appliances, low-carbon industry
- **Transport**: public transit, EVs, bikes; cut car & aviation emissions
- **Nature-based solutions**: restore forests, tidal flats & wetlands to absorb carbon
- **Individual action**: save power, use transit, recycle, low-carbon diet, cut needless consumption
"""))
    st.info(L("🌍 **핵심 메시지** — 위 지도에서 2126년으로 갈수록 붉게 물드는 국토는 '높은 배출' 경로의 미래입니다. "
              "감축 노력에 따라 그 색은 얼마든지 달라질 수 있습니다.",
              "🌍 **Key message** — the land glowing redder toward 2126 on the map is the 'high-emission' future. "
              "With mitigation, that color can change."))

# ── 인터랙티브 지도 (+ 관측소 분석 그래프 나란히, 클릭 동기화) ─
elif nav == "map":
    st.session_state.setdefault("map_station", "서울")
    st.session_state.setdefault("hist_sel", st.session_state.map_station)
    col_map, col_hist = st.columns([3, 2])
    with col_map:
        comp = get_map_component()
        clicked = comp(theme=THEME, lang=LANG, pin=st.session_state.map_station, key="climy_map", default=None)
        # 지도에서 지역을 클릭하면 오른쪽 그래프도 그 지역으로 전환
        if isinstance(clicked, dict):
            name = clicked.get("station")
            if name in geo_data and name != st.session_state.map_station:
                st.session_state.map_station = name
                st.session_state.hist_sel = name       # 셀렉트박스도 동기화 (위젯 생성 전)
    with col_hist:
        st.markdown(L("##### 📈 관측소 과거 기온 추이 (여태까지의 관측)",
                      "##### 📈 Station past temperature trend (observed)"))
        sel = st.selectbox(L("관측소", "Station"), list(geo_data.keys()), key="hist_sel", format_func=cityname)
        st.session_state.map_station = sel             # 셀렉트박스로 바꿔도 지도 고정지역 동기화
        station_chart(sel, height=300, compact=True)
    st.caption(L(
        "▶ 또는 **Space** 로 시간 재생, **1~9** / 속도 슬라이더로 속도 조절. "
        "지역에 마우스를 올리면 **모든 기후 데이터**가 한 번에 표시되고, **클릭하면 오른쪽 과거 그래프도 그 지역으로 바뀝니다.** "
        "*키보드 단축키는 지도를 한 번 클릭해 활성화하세요.*",
        "▶ or **Space** to play time, **1–9** / speed slider to change speed. "
        "Hover a region to see **all climate data** at once; **click it and the past-trend chart on the right switches to that region.** "
        "*Click the map once to enable keyboard shortcuts.*"))

# ── AI 예측 (입력 변경 시 자동 갱신, Gemini는 선택) ──────────
elif nav == "predict":
    st.subheader(L("🔮 기후 예측 (기온·습도·강수·풍속)", "🔮 Climate forecast (temp · humidity · precip · wind)"))
    if "grids" not in CLIM:
        st.error(L("❌ climate_data.json 형식 오류.", "❌ climate_data.json format error."))
    else:
        col_a, col_b = st.columns([1, 2])
        with col_a:
            city = st.selectbox(L("📍 도시 선택", "📍 City"), list(geo_data.keys()),
                                key="pred_city", format_func=cityname)
            ctype = st.selectbox(L("🌡️ 기후 타입", "🌡️ Climate type"), [t["key"] for t in CLIM["types"]],
                                 key="pred_type", format_func=typename)
            type_label = typename(ctype)
            pred_date = st.date_input(L("📅 예측 시작 날짜", "📅 Forecast start date"), value=datetime(2050, 7, 1),
                                      min_value=datetime(1970, 1, 1), max_value=datetime(2126, 12, 31))
            days = st.slider(L("📆 예측 기간 (일)", "📆 Forecast horizon (days)"), 7, 120, 30)
            st.caption(L("입력을 바꾸면 오른쪽 그래프가 **자동으로 갱신**됩니다. (버튼 필요 없음)",
                         "Change any input and the charts update **automatically**. (no button needed)"))

        unit, dec = TYPE_META[ctype]["unit"], TYPE_META[ctype]["dec"]
        start = datetime.combine(pred_date, datetime.min.time())
        drange = pd.date_range(start, periods=days, freq="D")
        vals = predict_series(city, ctype, drange)
        years = list(range(1990, 2127))
        ydates = [safe_date(y, pred_date.month, pred_date.day) for y in years]
        yvals = predict_series(city, ctype, ydates)
        slope = CLIM["slopes"][ctype][STN_IDX[geo_data[city]["stnId"]]]

        # 입력이 바뀌면 이전 Gemini 해설은 폐기
        sig = f"{city}|{ctype}|{pred_date}|{days}"
        if st.session_state.get("gem_sig") != sig:
            st.session_state.pop("gem_result", None)
            st.session_state["gem_sig"] = sig

        with col_b:
            tag = L("예측", "Forecast") if pred_date.year > REF_YEAR else L("관측 기반", "Observed-based")
            st.metric(f"{pred_date} ({tag}) · {type_label}", f"{vals[0]:.{dec}f}{unit}")

            render_outfit(city, pred_date, L("👕 이 날의 옷차림", "👕 Outfit for this day"))

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=drange, y=vals, mode="lines+markers",
                                      line=dict(color="#38bdf8", width=2), marker=dict(size=5), name=type_label))
            fig2.update_layout(
                title=L(f"① {cityname(city)} · {pred_date}부터 {days}일 {type_label} 예측",
                        f"① {cityname(city)} · {days}-day {type_label} forecast from {pred_date}"),
                xaxis_title=L("날짜", "Date"), yaxis_title=f"{type_label} ({unit})", height=330, **plot_theme())
            st.plotly_chart(fig2, use_container_width=True)

            figy = go.Figure()
            figy.add_trace(go.Scatter(x=years, y=yvals, mode="lines",
                                      line=dict(color="#f472b6", width=2), name=type_label))
            figy.add_vline(x=2025, line_dash="dot", line_color="#94a3b8",
                           annotation_text=L("관측→예측", "obs→forecast"))
            figy.update_layout(
                title=L(f"② 매년 {pred_date.month}월 {pred_date.day}일의 {type_label} 변화 (1990→2126)",
                        f"② {type_label} on {pred_date.month}/{pred_date.day} each year (1990→2126)"),
                xaxis_title=L("연도", "Year"), yaxis_title=f"{type_label} ({unit})", height=330, **plot_theme())
            st.plotly_chart(figy, use_container_width=True)

            c1, c2, c3 = st.columns(3)
            c1.metric(L("기간 평균", "Period avg"), f"{vals.mean():.{dec}f}{unit}")
            c2.metric(L("기간 최고", "Period max"), f"{vals.max():.{dec}f}{unit}")
            c3.metric(L("기간 최저", "Period min"), f"{vals.min():.{dec}f}{unit}")

            with st.expander(L("📋 날짜별 상세 예측표", "📋 Daily forecast table")):
                st.dataframe(pd.DataFrame({L("날짜", "Date"): drange, type_label: vals}).set_index(L("날짜", "Date")),
                             use_container_width=True)

            st.divider()
            st.markdown(L("#### 🤖 Gemini 비교 분석 *(선택 기능)*", "#### 🤖 Gemini comparison *(optional)*"))
            if not st.session_state.gkey.strip():
                st.caption(L("💡 위 예측 그래프는 **API 키 없이도 정상 동작**합니다. "
                             "**설정**에서 Gemini API 키를 저장하면, 여기서 '지금과 얼마나 달라지는지' AI 해설도 볼 수 있어요.",
                             "💡 The charts above work **without any API key**. "
                             "Save a Gemini API key in **Settings** to also get an AI explanation of how much things change vs. today."))
            else:
                if st.button(L("✨ Gemini에게 물어보기", "✨ Ask Gemini"), key="gem_btn"):
                    ref = safe_date(2025, pred_date.month, pred_date.day)
                    cur = float(predict_series(city, ctype, [ref])[0])
                    if LANG == "en":
                        prompt = (
                            f"You are a friendly climate-data explainer. Explain the '{type_label}' forecast for "
                            f"{cityname(city)}, South Korea to a general audience.\n"
                            f"- Baseline today ({ref.date()}): {cur:.{dec}f}{unit}\n"
                            f"- Future forecast ({pred_date}): {vals[0]:.{dec}f}{unit}\n"
                            f"- Over {days} days: mean {vals.mean():.{dec}f}{unit}, max {vals.max():.{dec}f}{unit}, min {vals.min():.{dec}f}{unit}\n"
                            f"- Long-term trend: {slope*10:+.2f}{unit}/decade\n"
                            f"In 3–4 vivid sentences, explain how much and how it differs from today, then end with "
                            f"'Summary:'. Answer in English."
                        )
                    else:
                        prompt = (
                            f"너는 친절한 기후 데이터 해설가야. 대한민국 {city}의 '{type_label}' 예측을 일반인에게 설명해줘.\n"
                            f"- 현재 기준 ({ref.date()}): {cur:.{dec}f}{unit}\n"
                            f"- 미래 예측 ({pred_date}): {vals[0]:.{dec}f}{unit}\n"
                            f"- 예측 기간({days}일) 평균 {vals.mean():.{dec}f}{unit}, 최고 {vals.max():.{dec}f}{unit}, 최저 {vals.min():.{dec}f}{unit}\n"
                            f"- 장기 추세: {slope*10:+.2f}{unit}/10년\n"
                            f"지금과 비교해 얼마나·어떻게 달라지는지 3~4문장으로 체감되게 설명하고, "
                            f"마지막에 '한 줄 요약:' 으로 끝맺어줘. 한국어로."
                        )
                    try:
                        with st.spinner(L("Gemini가 분석 중...", "Gemini is analyzing...")):
                            st.session_state["gem_result"] = gemini_generate(prompt)
                    except Exception as e:
                        st.session_state["gem_result"] = None
                        st.error(L(f"Gemini 호출 실패: {e}\n\n설정에서 모델명을 확인해 보세요.",
                                   f"Gemini call failed: {e}\n\nCheck the model name in Settings."))
                if st.session_state.get("gem_result"):
                    st.success(st.session_state["gem_result"])

# ── 설정 ─────────────────────────────────────────────────────
elif nav == "settings":
    st.subheader(L("⚙️ 설정", "⚙️ Settings"))
    st.markdown(L("##### 🌐 언어 / Language", "##### 🌐 Language / 언어"))
    st.radio("language", ["ko", "en"], key="lang", horizontal=True, on_change=save_config,
             format_func=lambda x: "🇰🇷 한국어" if x == "ko" else "🇺🇸 English", label_visibility="collapsed")

    st.divider()
    st.markdown(L("##### 🎨 화면 테마", "##### 🎨 Theme"))
    st.radio("theme", ["dark", "light"], key="theme", horizontal=True, on_change=save_config,
             label_visibility="collapsed",
             format_func=lambda x: (L("🌙 다크 모드", "🌙 Dark") if x == "dark" else L("☀️ 라이트 모드", "☀️ Light")))
    st.caption(L("테마는 지도·그래프·전체 화면에 즉시 적용됩니다.", "Applies instantly to map, charts and the whole app."))

    st.divider()
    st.markdown("##### 🤖 Gemini API")
    with st.form("gemini_form", clear_on_submit=False):
        k_in = st.text_input(L("API 키", "API key"), value=st.session_state.gkey, type="password",
                             placeholder=L("AIza... (Google AI Studio에서 발급)", "AIza... (from Google AI Studio)"))
        m_in = st.text_input(L("모델명", "Model name"), value=st.session_state.gmodel,
                             help=L("예: gemini-2.5-flash, gemini-2.0-flash. 404가 나면 다른 모델명으로 바꿔보세요.",
                                    "e.g. gemini-2.5-flash, gemini-2.0-flash. On a 404, try another model name."))
        if st.form_submit_button(L("💾 저장", "💾 Save"), type="primary", use_container_width=True):
            st.session_state.gkey = k_in.strip()
            st.session_state.gmodel = m_in.strip() or "gemini-2.5-flash"
            save_config()
            st.success(L("✅ 저장되었습니다! 'AI 예측' 메뉴에서 Gemini 분석을 사용할 수 있어요.",
                         "✅ Saved! You can use Gemini analysis in the 'AI Forecast' menu."))

    if st.session_state.gkey.strip():
        masked = "•" * 6 + st.session_state.gkey.strip()[-4:]
        st.info(L(f"현재 저장된 키: `{masked}` · 모델: `{st.session_state.gmodel}`",
                  f"Saved key: `{masked}` · model: `{st.session_state.gmodel}`"))
    else:
        st.caption(L("아직 키가 없습니다. 입력 후 **💾 저장**을 누르세요. "
                     "[Google AI Studio](https://aistudio.google.com/apikey)에서 무료 발급 가능합니다.",
                     "No key yet. Enter one and press **💾 Save**. "
                     "Get one free at [Google AI Studio](https://aistudio.google.com/apikey)."))
    st.caption(L(f"⚠️ 설정(테마·키·모델명)은 앱 폴더의 `{CONFIG_PATH}` 파일에 **평문으로 저장**되어 다음 실행에도 유지됩니다. "
                 "공용 PC나 폴더 공유 시 키 노출에 유의하세요.",
                 f"⚠️ Settings (theme · key · model) are saved as **plain text** in `{CONFIG_PATH}` and persist across runs. "
                 "Be careful about key exposure on shared PCs or folders."))

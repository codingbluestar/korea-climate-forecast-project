# 🌏 Korea Climate Visualization & AI Forecast · 대한민국 기후 시각화 & AI 예측

An interactive Streamlit app that visualizes South Korea's climate from **1970 observations to 2126 projections**,
using RandomForest seasonal models combined with the observed long-term trend. Bilingual (한국어 / English).

인터랙티브 Streamlit 앱으로, 1970년 관측부터 2126년 예측까지 대한민국 기후를 시각화합니다.
RandomForest 계절 모델 + 실측 온난화 추세를 결합했습니다.

## Features · 주요 기능
- 🗺️ **Low-poly neon map** of Korea — time slider, playback (Space / 1–9 speed), hover for all climate data, click a region to pin details and switch the trend chart.
- 🔮 **AI Forecast** — temperature (avg/min/max), humidity, precipitation, wind for any date up to 2126; per-day and per-year charts; optional Gemini explanation.
- 👕 **Outfit recommendation** for today and any selected day.
- 📖 **About** — climate change outlook, SSP/RCP scenario chart, adaptation & mitigation.
- ⚙️ **Settings** — language (KO/EN), light/dark theme, Gemini API key. Saved to `climy_config.json` (git-ignored).

## Run · 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```
> ⚡ Runs **instantly** — the app serves every value from the precomputed weekly grid `climate_data.json`, so **no model files or training are needed at runtime.**
> 앱은 미리 계산된 주간 그리드 `climate_data.json`에서 모든 값을 제공하므로, **런타임에 모델 파일·학습이 전혀 필요 없어 즉시 실행**됩니다.

## Data · 데이터
- `korea_asos_daily_temperature_1970_2025.csv` — daily ASOS observations (7 stations, 1970–2025).
- `climate_data.json` — precomputed weekly grid (1970–2126) for all climate types. **This powers the whole app.**
- `korea_geo.json` — low-poly Korea mesh for the map.

### Regenerating the grid (maintainers) · 그리드 재생성
The `.pkl` models are **not** in this repo (~1.3 GB). They live in a separate models repo:
**[korea-climate-forecast-models](https://github.com/codingbluestar/korea-climate-forecast-models)**.
To rebuild `climate_data.json` from scratch, place those models next to the scripts and run:
```bash
python gen_geo.py        # -> korea_geo.json
python train_models.py   # -> humidity/precip/wind models
python gen_climate.py    # -> climate_data.json
```

## Method note · 예측 방법
RandomForest cannot extrapolate beyond its training range (~2025) — future years would otherwise be flat.
We keep the model's **seasonal shape** and add the **observed trend** (fitted from 1970–2024 yearly means) for the future.
Temperature is reliable; humidity/precip/wind are experimental long-range extrapolations.

## Files · 파일 구성
| File | Role |
|---|---|
| `app.py` | Streamlit app (UI, forecasting, i18n) |
| `viz_template.html` / `component_protocol.html` | Interactive low-poly neon map (bidirectional component) |
| `gen_geo.py` | Build low-poly Korea mesh → `korea_geo.json` |
| `train_models.py` | Train humidity/precip/wind models |
| `gen_climate.py` | Precompute weekly climate grid → `climate_data.json` |

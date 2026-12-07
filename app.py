import io
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from typing import Dict

app = FastAPI(title="BIST Bankacılık XAI Karar Destek Sistemi")

# Model ve metadata yükleme
model = joblib.load("bist_banka_xgb_multi.pkl")
le = joblib.load("bist_banka_le.pkl")
booster = model.get_booster()

with open("model_metadata.json", "r", encoding="utf-8") as f:
    META = json.load(f)

FEATURE_NAMES = META["feature_names"]
CLASSES = META["classes"]


class TahminIstegi(BaseModel):
    features: Dict[str, float]


@app.get("/", response_class=HTMLResponse)
def ana_sayfa():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/metadata")
def metadata_getir():
    return META


@app.post("/api/predict")
def tahmin_yap(istek: TahminIstegi):
    vektor = np.array(
        [[istek.features.get(col, META["defaults"].get(col, 0.0)) for col in FEATURE_NAMES]],
        dtype=np.float32,
    )

    probas = model.predict_proba(vektor)[0]
    en_iyi_idx = int(np.argmax(probas))
    tahmin_sinifi = CLASSES[en_iyi_idx]

    olasilik_sozluk = {CLASSES[i]: round(float(probas[i]) * 100, 2) for i in range(len(CLASSES))}

    dmat = xgb.DMatrix(vektor, feature_names=FEATURE_NAMES)
    contribs = booster.predict(dmat, pred_contribs=True)[0]
    sinif_shap = contribs[en_iyi_idx, :-1]

    shap_listesi = [
        {"feature": FEATURE_NAMES[i], "value": float(vektor[0, i]), "shap": round(float(sinif_shap[i]), 5)}
        for i in range(len(FEATURE_NAMES))
    ]
    shap_listesi.sort(key=lambda x: abs(x["shap"]), reverse=True)

    return {
        "prediction": tahmin_sinifi,
        "probabilities": olasilik_sozluk,
        "shap_top10": shap_listesi[:10],
        "olay_flag_shap": next((x["shap"] for x in shap_listesi if x["feature"] == "Olay_Flag"), 0.0),
    }


@app.post("/api/predict-batch")
async def toplu_tahmin(file: UploadFile = File(...)):
    dosya_adi = file.filename.lower()
    icerik = await file.read()

    try:
        if dosya_adi.endswith(".xlsx") or dosya_adi.endswith(".xls"):
            df_ham = pd.read_excel(io.BytesIO(icerik))
        elif dosya_adi.endswith(".csv"):
            try:
                df_ham = pd.read_csv(io.BytesIO(icerik))
            except UnicodeDecodeError:
                df_ham = pd.read_csv(io.BytesIO(icerik), encoding="cp1254", sep=";")
        else:
            raise HTTPException(status_code=400, detail="Lütfen yalnızca .xlsx, .xls veya .csv dosyası yükleyin.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Dosya okunamadı: {str(e)}")

    if df_ham.empty:
        raise HTTPException(status_code=400, detail="Yüklenen dosya boş.")

    # Modelin beklediği sütun formatına otomatik dönüştür
    df_islenen = df_ham.copy()
    kat_kolonlar = [c for c in ["Banka_Adi", "Dönem"] if c in df_islenen.columns]
    if kat_kolonlar and not all(col in df_islenen.columns for col in FEATURE_NAMES):
        df_islenen = pd.get_dummies(df_islenen, columns=kat_kolonlar)

    for col in FEATURE_NAMES:
        if col not in df_islenen.columns:
            df_islenen[col] = META["defaults"].get(col, 0.0)
        else:
            df_islenen[col] = pd.to_numeric(df_islenen[col], errors="coerce").fillna(META["defaults"].get(col, 0.0))

    X_mat = df_islenen[FEATURE_NAMES].to_numpy(dtype=np.float32)

    # Toplu olasılık tahmini ve tüm satırlar için hızlı SHAP hesabı
    probas = model.predict_proba(X_mat)
    en_iyi_indeksler = np.argmax(probas, axis=1)
    tahmin_etiketleri = [CLASSES[idx] for idx in en_iyi_indeksler]

    dmat = xgb.DMatrix(X_mat, feature_names=FEATURE_NAMES)
    contribs = booster.predict(dmat, pred_contribs=True)  # (N, n_classes, n_features + 1)

    flag_idx = FEATURE_NAMES.index("Olay_Flag") if "Olay_Flag" in FEATURE_NAMES else None
    olay_flag_shap_list = []
    baskin_etken_1 = []
    baskin_etken_2 = []

    for i, sinif_idx in enumerate(en_iyi_indeksler):
        satir_shap = contribs[i, sinif_idx, :-1]
        olay_flag_shap_list.append(round(float(satir_shap[flag_idx]), 5) if flag_idx is not None else 0.0)

        sirali_idx = np.argsort(np.abs(satir_shap))[::-1]
        f1 = sirali_idx[0]
        f2 = sirali_idx[1] if len(sirali_idx) > 1 else sirali_idx[0]
        baskin_etken_1.append(f"{FEATURE_NAMES[f1]} ({satir_shap[f1]:+.4f})")
        baskin_etken_2.append(f"{FEATURE_NAMES[f2]} ({satir_shap[f2]:+.4f})")

    # Sonuç tablosunu orijinal verinin üzerine ekle
    df_sonuc = df_ham.copy()
    df_sonuc["Model_Tahmin_Karari"] = tahmin_etiketleri
    for c_idx, c_adi in enumerate(CLASSES):
        df_sonuc[f"Olasilik_{c_adi}_%"] = np.round(probas[:, c_idx] * 100, 2)
    df_sonuc["Olay_Flag_SHAP"] = olay_flag_shap_list
    df_sonuc["En_Guclu_Etken_1"] = baskin_etken_1
    df_sonuc["En_Guclu_Etken_2"] = baskin_etken_2

    # Excel dosyasını bellekte oluştur ve indirilebilir akış olarak döndür
    cikti_buffer = io.BytesIO()
    with pd.ExcelWriter(cikti_buffer, engine="openpyxl") as writer:
        df_sonuc.to_excel(writer, index=False, sheet_name="BIST_XAI_Tahminler")
    cikti_buffer.seek(0)

    headers = {"Content-Disposition": 'attachment; filename="BIST_Banka_XAI_Toplu_Sonuclar.xlsx"'}
    return StreamingResponse(
        cikti_buffer,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers=headers,
    )
"""
Wine Recognition (Şarap Kültivarı Sınıflandırma) Flask Web Uygulaması.
Eğitilmiş scikit-learn modelini interaktif bir web arayüzü ve REST API olarak sunar.
"""

import json
import math
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"

app = Flask(__name__)

model = joblib.load(MODEL_PATH)
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata: dict[str, Any] = json.load(f)


def validate_and_parse_features(
    raw_data: dict[str, Any],
) -> tuple[dict[str, float] | None, dict[str, str]]:
    """
    Kullanıcıdan gelen 13 özelliğin varlığını, sayısal geçerliliğini
    ve tanımlı fiziksel/kimyasal sınırlar içinde olup olmadığını doğrular.
    """
    parsed: dict[str, float] = {}
    errors: dict[str, str] = {}

    for feat in metadata["features"]:
        name = feat["name"]
        label = feat["label"]
        unit = feat["unit"]
        min_val = feat["min_allowed"]
        max_val = feat["max_allowed"]

        raw_val = raw_data.get(name)
        if raw_val is None or str(raw_val).strip() == "":
            errors[name] = f"{label} alanı boş bırakılamaz."
            continue

        normalized = str(raw_val).strip().replace(",", ".")
        try:
            num_val = float(normalized)
        except ValueError:
            errors[name] = f"{label} geçerli bir sayı olmalıdır (girilen: '{raw_val}')."
            continue

        if not math.isfinite(num_val):
            errors[name] = f"{label} sonlu bir sayı olmalıdır (NaN veya Sonsuz olamaz)."
            continue

        if num_val < min_val or num_val > max_val:
            errors[name] = (
                f"{label} değeri {min_val} ile {max_val} {unit} arasında olmalıdır "
                f"(girilen: {num_val})."
            )
            continue

        parsed[name] = num_val

    if errors:
        return None, errors
    return parsed, {}


def run_prediction(parsed_features: dict[str, float]) -> dict[str, Any]:
    """Doğrulanmış özellik sözlüğünden sınıf tahmini ve olasılık yüzdelerini üretir."""
    feature_order = [feat["name"] for feat in metadata["features"]]
    df = pd.DataFrame([[parsed_features[col] for col in feature_order]], columns=feature_order)

    pred_idx = int(model.predict(df)[0])
    probabilities = model.predict_proba(df)[0]

    target_names = metadata["target_names"]
    pred_key = target_names[pred_idx]
    class_info = metadata["class_descriptions"][pred_key]

    prob_list = []
    for idx, cls_key in enumerate(target_names):
        cls_meta = metadata["class_descriptions"][cls_key]
        pct = round(float(probabilities[idx]) * 100, 2)
        prob_list.append(
            {
                "key": cls_key,
                "display_name": cls_meta["display_name"],
                "short_name": cls_meta["short_name"],
                "probability_percent": pct,
                "is_predicted": idx == pred_idx,
            }
        )

    # Olasılığa göre azalan sırada gösterim
    prob_list.sort(key=lambda item: item["probability_percent"], reverse=True)

    return {
        "predicted_class_index": pred_idx,
        "predicted_class_key": pred_key,
        "predicted_class_name": class_info["display_name"],
        "predicted_class_description": class_info["description"],
        "confidence_percent": round(float(probabilities[pred_idx]) * 100, 2),
        "probabilities": prob_list,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    form_values: dict[str, str] = {}
    field_errors: dict[str, str] = {}
    general_error: str | None = None
    prediction: dict[str, Any] | None = None

    if request.method == "POST":
        form_values = {
            feat["name"]: request.form.get(feat["name"], "").strip()
            for feat in metadata["features"]
        }
        parsed, field_errors = validate_and_parse_features(form_values)
        if field_errors:
            general_error = (
                f"Toplam {len(field_errors)} alanda eksik veya hatalı değer tespit edildi. "
                "Lütfen işaretli alanları kontrol ediniz."
            )
        else:
            prediction = run_prediction(parsed)

    return render_template(
        "index.html",
        metadata=metadata,
        form_values=form_values,
        field_errors=field_errors,
        general_error=general_error,
        prediction=prediction,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not request.is_json:
        return (
            jsonify(
                {
                    "error": "İstek Content-Type başlığı 'application/json' olmalıdır.",
                    "field_errors": {},
                }
            ),
            400,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify(
                {
                    "error": "Geçersiz JSON gövdesi. Özellikleri içeren bir JSON nesnesi gönderiniz.",
                    "field_errors": {},
                }
            ),
            400,
        )

    parsed, field_errors = validate_and_parse_features(payload)
    if field_errors:
        return (
            jsonify(
                {
                    "error": "Eksik veya hatalı giriş değerleri var.",
                    "field_errors": field_errors,
                }
            ),
            400,
        )

    result = run_prediction(parsed)
    return jsonify({"prediction": result}), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": metadata["selected_model"]}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

"""
Wine Recognition (UCI / scikit-learn) veri seti üzerinde makine öğrenmesi
modelini eğiten, değerlendiren ve Flask web uygulaması için kaydeden betik.
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURE_INFO = {
    "alcohol": {
        "label": "Alkol Oranı (Alcohol)",
        "unit": "% vol",
        "description": "Şaraptaki etil alkol yüzdesi",
        "min_allowed": 5.0,
        "max_allowed": 25.0,
    },
    "malic_acid": {
        "label": "Malik Asit (Malic Acid)",
        "unit": "g/L",
        "description": "Malik asit konsantrasyonu",
        "min_allowed": 0.0,
        "max_allowed": 15.0,
    },
    "ash": {
        "label": "Kül Miktarı (Ash)",
        "unit": "g/L",
        "description": "Toplam mineral kül içeriği",
        "min_allowed": 0.5,
        "max_allowed": 6.0,
    },
    "alcalinity_of_ash": {
        "label": "Kül Alkalinitesi (Alcalinity of Ash)",
        "unit": "mEq/L",
        "description": "Külün alkalinite derecesi",
        "min_allowed": 5.0,
        "max_allowed": 45.0,
    },
    "magnesium": {
        "label": "Magnezyum (Magnesium)",
        "unit": "mg/L",
        "description": "Magnezyum mineral konsantrasyonu",
        "min_allowed": 40.0,
        "max_allowed": 250.0,
    },
    "total_phenols": {
        "label": "Toplam Fenoller (Total Phenols)",
        "unit": "g/L",
        "description": "Toplam fenolik bileşik miktarı",
        "min_allowed": 0.1,
        "max_allowed": 8.0,
    },
    "flavanoids": {
        "label": "Flavanoidler (Flavanoids)",
        "unit": "g/L",
        "description": "Flavanoid fenol konsantrasyonu",
        "min_allowed": 0.0,
        "max_allowed": 10.0,
    },
    "nonflavanoid_phenols": {
        "label": "Flavanoid Olmayan Fenoller",
        "unit": "g/L",
        "description": "Flavanoid dışı fenolik bileşikler",
        "min_allowed": 0.0,
        "max_allowed": 2.0,
    },
    "proanthocyanins": {
        "label": "Proantosiyaninler (Proanthocyanins)",
        "unit": "g/L",
        "description": "Tanen öncülü proantosiyanin miktarı",
        "min_allowed": 0.0,
        "max_allowed": 8.0,
    },
    "color_intensity": {
        "label": "Renk Yoğunluğu (Color Intensity)",
        "unit": "abs",
        "description": "Spektrofotometrik renk yoğunluğu",
        "min_allowed": 0.5,
        "max_allowed": 20.0,
    },
    "hue": {
        "label": "Renk Tonu (Hue)",
        "unit": "oran",
        "description": "Renk tonu oranı",
        "min_allowed": 0.1,
        "max_allowed": 3.0,
    },
    "od280/od315_of_diluted_wines": {
        "label": "OD280/OD315 Oranı",
        "unit": "oran",
        "description": "Seyreltilmiş şarapta protein/fenol absorbans oranı",
        "min_allowed": 0.5,
        "max_allowed": 6.0,
    },
    "proline": {
        "label": "Prolin (Proline)",
        "unit": "mg/L",
        "description": "Prolin amino asidi konsantrasyonu",
        "min_allowed": 150.0,
        "max_allowed": 2500.0,
    },
}

CLASS_DESCRIPTIONS = {
    "class_0": {
        "display_name": "Kültivar 1 (Barolo / Sınıf 0)",
        "short_name": "Sınıf 0",
        "description": "Yüksek alkol, prolin ve flavanoid içeriğine sahip İtalyan şarap kültivarı.",
    },
    "class_1": {
        "display_name": "Kültivar 2 (Grignolino / Sınıf 1)",
        "short_name": "Sınıf 1",
        "description": "Daha düşük alkol ve renk yoğunluğuna sahip dengeli şarap kültivarı.",
    },
    "class_2": {
        "display_name": "Kültivar 3 (Barbera / Sınıf 2)",
        "short_name": "Sınıf 2",
        "description": "Yüksek malik asit ve yüksek renk yoğunluğu ile öne çıkan şarap kültivarı.",
    },
}


def main() -> None:
    data = load_wine(as_frame=True)
    X = data.data
    y = data.target
    feature_names = list(data.feature_names)
    target_names = list(data.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
            ]
        ),
        "SVC": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    best_name = None
    best_score = -1.0

    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        cv_results[name] = {
            "cv_mean_accuracy": round(mean_score, 4),
            "cv_std": round(std_score, 4),
        }
        if mean_score > best_score:
            best_score = mean_score
            best_name = name

    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)

    y_pred = best_model.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Her sınıf için örnek birer kayıt (test setinden)
    sample_examples = {}
    for idx, cls_name in enumerate(target_names):
        cls_rows = X_test[y_test == idx]
        row = cls_rows.iloc[0]
        sample_examples[cls_name] = {
            col: round(float(row[col]), 3) for col in feature_names
        }

    # Özellik metadata bilgisi
    features_meta = []
    for col in feature_names:
        info = FEATURE_INFO[col]
        features_meta.append(
            {
                "name": col,
                "label": info["label"],
                "unit": info["unit"],
                "description": info["description"],
                "dataset_min": round(float(X[col].min()), 3),
                "dataset_max": round(float(X[col].max()), 3),
                "dataset_mean": round(float(X[col].mean()), 3),
                "min_allowed": info["min_allowed"],
                "max_allowed": info["max_allowed"],
            }
        )

    metadata = {
        "dataset_name": "UCI Wine Recognition Dataset (scikit-learn load_wine)",
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": len(feature_names),
        "selected_model": best_name,
        "cv_results": cv_results,
        "test_accuracy": round(test_accuracy, 4),
        "classification_report": report,
        "confusion_matrix": cm,
        "target_names": target_names,
        "class_descriptions": CLASS_DESCRIPTIONS,
        "features": features_meta,
        "sample_examples": sample_examples,
    }

    base_dir = Path(__file__).resolve().parent
    joblib.dump(best_model, base_dir / "model.joblib")
    with open(base_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Seçilen model: {best_name}")
    print(f"5-Katlı CV Sonuçları: {cv_results}")
    print(f"Test Doğruluğu (Accuracy): {test_accuracy:.4f}")
    print("model.joblib ve model_metadata.json başarıyla kaydedildi.")


if __name__ == "__main__":
    main()

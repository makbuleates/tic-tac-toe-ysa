"""
YSA Final Projesi - Ortak model ve değerlendirme fonksiyonları
Veri seti : Tic-Tac-Toe Endgame (UCI) - 958 örnek, 9 özellik, 2 sınıf
Model     : Çok Katmanlı Algılayıcı (MLP), geri yayılım + momentumlu SGD
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RANDOM_STATE = 42
SINIF_ADLARI = ["Negatif (x kazanamadı)", "Pozitif (x kazandı)"]
VERI_DOSYASI = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "veri", "tic-tac-toe.csv")

SENARYOLAR = {
    "egitim_test": "Eğitim verisini test olarak kullanma",
    "cv5": "5-fold cross validation",
    "cv10": "10-fold cross validation",
    "split80": "%80-%20 ayırma (5 farklı rastgele ayırma)",
}


KODLAMA = {"x": 1, "o": -1, "b": 0}


def veri_yukle():
    """Veriyi yükler. Her kare sayısal kodlanır: x = 1, o = -1, boş (b) = 0.
    Etiketler: 0 = negatif (x kazanamadı), 1 = pozitif (x kazandı)."""
    d = pd.read_csv(VERI_DOSYASI)
    X = d.drop(columns=["sinif"]).replace(KODLAMA).to_numpy(dtype=float)
    y = (d["sinif"] == "pozitif").astype(int).to_numpy()
    return X, y, list(d.columns[:-1])


def model_olustur(gizli=(10,), aktivasyon="logistic", ogrenme_orani=0.01,
                  momentum=0.9, epoch=200, seed=RANDOM_STATE):
    """Standartlaştırma + MLP. Ölçekleyici her eğitim kümesinde yeniden
    öğrenildiği için test verisinden bilgi sızmaz."""
    mlp = MLPClassifier(hidden_layer_sizes=tuple(gizli),
                        activation=aktivasyon,
                        solver="sgd",
                        learning_rate_init=ogrenme_orani,
                        momentum=momentum,
                        nesterovs_momentum=False,
                        max_iter=epoch,
                        batch_size=32,
                        random_state=seed)
    return Pipeline([("olcek", StandardScaler()), ("mlp", mlp)])


def _metrikler(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def degerlendir(senaryo, X, y, params):
    """Bir senaryoyu verilen parametrelerle çalıştırır.

    Dönüş: dict(ortalama, std, parca_basarilari, cm, metrikler, son_model)
      - cm: tüm test parçalarının konfüzyon matrislerinin toplamı
      - metrikler: tüm test tahminleri birleştirilerek hesaplanır
    """
    parcalar, y_tum, p_tum = [], [], []
    son_model = None

    if senaryo == "egitim_test":
        bolmeler = [(np.arange(len(y)), np.arange(len(y)))]
    elif senaryo in ("cv5", "cv10"):
        k = 5 if senaryo == "cv5" else 10
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
        bolmeler = list(skf.split(X, y))
    elif senaryo == "split80":
        bolmeler = []
        idx = np.arange(len(y))
        for s in range(5):
            tr, te = train_test_split(idx, test_size=0.2, stratify=y,
                                      random_state=s)
            bolmeler.append((tr, te))
    else:
        raise ValueError(senaryo)

    for tr, te in bolmeler:
        m = model_olustur(**params)
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        parcalar.append(accuracy_score(y[te], p))
        y_tum.append(y[te])
        p_tum.append(p)
        son_model = m

    y_tum = np.concatenate(y_tum)
    p_tum = np.concatenate(p_tum)
    return {
        "ortalama": float(np.mean(parcalar)),
        "std": float(np.std(parcalar)),
        "parca_basarilari": [float(a) for a in parcalar],
        "cm": confusion_matrix(y_tum, p_tum, labels=[0, 1]).tolist(),
        "metrikler": {k: float(v) for k, v in _metrikler(y_tum, p_tum).items()},
        "son_model": son_model,
    }


def agirlik_sayisi(n_girdi, gizli, n_cikti=1):
    """Ağdaki toplam ağırlık + bias sayısı (topoloji karmaşıklığı)."""
    katmanlar = [n_girdi, *gizli, n_cikti]
    return sum((a + 1) * b for a, b in zip(katmanlar[:-1], katmanlar[1:]))


def topoloji_metni(gizli, n_girdi=9):
    return "-".join(str(v) for v in [n_girdi, *gizli, 1])

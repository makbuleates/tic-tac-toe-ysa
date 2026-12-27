"""
10-fold sonucunun şansa ne kadar bağlı olduğunu ölçer: en iyi ayarlarla
testi 10 farklı rastgele bölme ve başlangıç ağırlığıyla tekrarlar.

Çalıştırma:  python tekrar_testi.py
"""
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from ysa_model import model_olustur, veri_yukle

KLASOR = os.path.dirname(os.path.abspath(__file__))


def main():
    X, y, _ = veri_yukle()
    with open(os.path.join(KLASOR, "sonuclar", "ozet.json"), encoding="utf-8") as f:
        params = json.load(f)["cv10"]["params"]

    sonuclar = []
    for seed in range(100, 110):
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
        parcalar = []
        for tr, te in skf.split(X, y):
            m = model_olustur(**params, seed=seed).fit(X[tr], y[tr])
            parcalar.append(accuracy_score(y[te], m.predict(X[te])))
        sonuclar.append(np.mean(parcalar) * 100)
        print(f"Tekrar {len(sonuclar):2d}: %{sonuclar[-1]:.2f}")

    print(f"Ortalama: %{np.mean(sonuclar):.2f}  "
          f"(en düşük %{min(sonuclar):.2f}, en yüksek %{max(sonuclar):.2f})")


if __name__ == "__main__":
    main()

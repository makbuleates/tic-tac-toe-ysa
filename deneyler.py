"""
Dört senaryo için parametre / topoloji araması yapar, en iyi sonuçları
ve grafikleri 'sonuclar/' klasörüne kaydeder.

Çalıştırma:  python deneyler.py      (birkaç dakika sürebilir)
"""
import itertools
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ysa_model import (SENARYOLAR, SINIF_ADLARI, agirlik_sayisi, degerlendir,
                       model_olustur, topoloji_metni, veri_yukle)
from gorseller import ag_ciz, cm_ciz

CIKTI = "sonuclar"
os.makedirs(CIKTI, exist_ok=True)

# ---- Aranan parametre uzayı (6 x 3 x 3 x 2 x 2 = 216 kombinasyon) ----
IZGARA = {
    "gizli": [(5,), (10,), (15,), (20,), (10, 5), (20, 10)],
    "aktivasyon": ["logistic", "tanh", "relu"],
    "ogrenme_orani": [0.001, 0.01, 0.1],
    "momentum": [0.5, 0.9],
    "epoch": [200, 500],
}


def kombinasyonlar():
    anahtarlar = list(IZGARA)
    for degerler in itertools.product(*IZGARA.values()):
        yield dict(zip(anahtarlar, degerler))


def _calistir(senaryo, X, y, p):
    r = degerlendir(senaryo, X, y, p)
    return {**p, "gizli": topoloji_metni(p["gizli"]),
            "_gizli": p["gizli"],
            "ortalama": r["ortalama"], "std": r["std"],
            "agirlik": agirlik_sayisi(X.shape[1], p["gizli"])}


def main():
    X, y, _ = veri_yukle()
    print(f"Veri: {X.shape[0]} örnek, {X.shape[1]} özellik, "
          f"Pozitif={int((y == 1).sum())}, Negatif={int((y == 0).sum())}")
    ozet = {}

    for sen, ad in SENARYOLAR.items():
        t0 = time.time()
        sonuc = Parallel(n_jobs=-1)(delayed(_calistir)(sen, X, y, p)
                                    for p in kombinasyonlar())
        df = pd.DataFrame(sonuc)
        # Sıralama: başarı (azalan) > std (artan) > ağırlık sayısı > epoch
        df = df.sort_values(["ortalama", "std", "agirlik", "epoch"],
                            ascending=[False, True, True, True]).reset_index(drop=True)
        df.drop(columns="_gizli").to_csv(f"{CIKTI}/izgara_{sen}.csv",
                                         index=False, float_format="%.4f")

        en_iyi = df.iloc[0]
        params = {"gizli": list(en_iyi["_gizli"]),
                  "aktivasyon": en_iyi["aktivasyon"],
                  "ogrenme_orani": float(en_iyi["ogrenme_orani"]),
                  "momentum": float(en_iyi["momentum"]),
                  "epoch": int(en_iyi["epoch"])}
        r = degerlendir(sen, X, y, params)
        mlp = r.pop("son_model").named_steps["mlp"]

        cm_ciz(np.array(r["cm"]), SINIF_ADLARI, f"{ad}",
               f"{CIKTI}/cm_{sen}.png")
        ozet[sen] = {"ad": ad, "params": params,
                     "topoloji": topoloji_metni(params["gizli"]),
                     "agirlik": agirlik_sayisi(X.shape[1], params["gizli"]),
                     "gercek_epoch": int(mlp.n_iter_),
                     **r,
                     "ilk5": df.head(5).drop(columns="_gizli").to_dict("records")}
        print(f"[{ad}] {time.time() - t0:.0f} sn | en iyi: "
              f"{ozet[sen]['topoloji']} {params['aktivasyon']} "
              f"lr={params['ogrenme_orani']} m={params['momentum']} "
              f"epoch={params['epoch']} -> {r['ortalama']*100:.2f}% "
              f"(±{r['std']*100:.2f})", flush=True)

        # Gizli katman topolojisinin etkisi (diğer parametreler serbest, en iyisi)
        ozet[sen]["topoloji_etkisi"] = (df.groupby("gizli")["ortalama"].max()
                                        .reindex([topoloji_metni(g) for g in IZGARA["gizli"]])
                                        .to_dict())
        ozet[sen]["aktivasyon_etkisi"] = df.groupby("aktivasyon")["ortalama"].max().to_dict()
        ozet[sen]["lr_etkisi"] = {str(k): v for k, v in
                                  df.groupby("ogrenme_orani")["ortalama"].max().items()}

    with open(f"{CIKTI}/ozet.json", "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)

    # ---- Ek grafikler ----
    # 1) Topoloji etkisi
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    etiketler = [topoloji_metni(g) for g in IZGARA["gizli"]]
    w = 0.2
    for i, (sen, ad) in enumerate(SENARYOLAR.items()):
        vals = [ozet[sen]["topoloji_etkisi"][e] * 100 for e in etiketler]
        ax.bar(np.arange(len(etiketler)) + (i - 1.5) * w, vals, w, label=ad)
    ax.set_xticks(np.arange(len(etiketler)), etiketler)
    tum = [v * 100 for s_ in SENARYOLAR for v in ozet[s_]["topoloji_etkisi"].values()]
    ax.set_ylim(max(0, min(tum) - 3), 100.5)
    ax.set_ylabel("En iyi doğruluk (%)")
    ax.set_xlabel("Ağ topolojisi (girdi-gizli-çıktı)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              frameon=False)
    ax.set_title("Topolojiye göre en iyi doğruluk")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(f"{CIKTI}/topoloji_etkisi.png", dpi=160)
    plt.close(fig)

    # 2) 10-fold en iyi modelin tüm veride kayıp eğrisi + ağ çizimi
    p = ozet["cv10"]["params"]
    m = model_olustur(**p).fit(X, y)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(m.named_steps["mlp"].loss_curve_)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Kayıp (log-loss)")
    ax.set_title(f"Eğitim kaybı - {ozet['cv10']['topoloji']} ağı")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(f"{CIKTI}/kayip_egrisi.png", dpi=160)
    plt.close(fig)

    for sen in SENARYOLAR:
        ag_ciz(X.shape[1], ozet[sen]["params"]["gizli"],
               f"{CIKTI}/ag_{sen}.png",
               baslik=f"{ozet[sen]['ad']}: {ozet[sen]['topoloji']}")
    print("Bitti. Sonuçlar 'sonuclar/' klasöründe.")


if __name__ == "__main__":
    main()

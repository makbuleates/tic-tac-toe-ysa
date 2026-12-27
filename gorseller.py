"""Konfüzyon matrisi ve ağ topolojisi çizimleri (rapor ve GUI ortak kullanır)."""
import numpy as np
import matplotlib.pyplot as plt


def cm_ciz_ax(ax, cm, sinif_adlari, baslik="", cmap="Blues"):
    cm = np.asarray(cm)
    ax.imshow(cm, cmap=cmap)
    esik = cm.max() / 2
    toplam = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n(%{cm[i, j] / toplam * 100:.1f})",
                    ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > esik else "black")
    ax.set_xticks(range(len(sinif_adlari)), sinif_adlari, fontsize=9)
    ax.set_yticks(range(len(sinif_adlari)), sinif_adlari, fontsize=9)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(baslik, fontsize=10)


def cm_ciz(cm, sinif_adlari, baslik, dosya):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    cm_ciz_ax(ax, cm, sinif_adlari, baslik)
    fig.tight_layout()
    fig.savefig(dosya, dpi=160)
    plt.close(fig)


def ag_ciz_ax(ax, n_girdi, gizli, maks_goster=10, renk_seti=None):
    """Katmanları nöron daireleri ve bağlantılarla çizer.
    Çok nöronlu katmanlarda ilk/son nöronlar gösterilip arası '⋮' ile kısaltılır."""
    katmanlar = [n_girdi, *gizli, 1]
    adlar = ["Girdi"] + [f"Gizli {i + 1}" for i in range(len(gizli))] + ["Çıktı"]
    g, h, c = renk_seti or ("#4C9BE8", "#F5A623", "#5CB85C")
    renkler = [g] + [h] * len(gizli) + [c]
    konumlar = []
    for li, n in enumerate(katmanlar):
        goster = n if n <= maks_goster else maks_goster
        ys = np.linspace(1, 0, goster) if goster > 1 else np.array([0.5])
        konumlar.append((li, ys, n > maks_goster))
    for (x1, y1, _), (x2, y2, _) in zip(konumlar[:-1], konumlar[1:]):
        for a in y1:
            for b in y2:
                ax.plot([x1, x2], [a, b], color="gray", lw=0.3, alpha=0.5, zorder=1)
    for (x, ys, kisa), n, ad, r in zip(konumlar, katmanlar, adlar, renkler):
        ax.scatter([x] * len(ys), ys, s=170, color=r, edgecolor="k", zorder=3)
        if kisa:
            orta = len(ys) // 2
            ax.text(x, (ys[orta - 1] + ys[orta]) / 2, "⋮", ha="center",
                    va="center", fontsize=14, zorder=4,
                    bbox=dict(fc="white", ec="none", pad=0))
        ax.text(x, -0.13, f"{ad}\n({n} nöron)", ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.5, len(katmanlar) - 0.5)
    ax.set_ylim(-0.3, 1.08)
    ax.axis("off")


def ag_ciz(n_girdi, gizli, dosya, baslik=""):
    fig, ax = plt.subplots(figsize=(1.9 * (len(gizli) + 2) + 1, 4))
    ag_ciz_ax(ax, n_girdi, gizli)
    ax.set_title(baslik, fontsize=10)
    fig.tight_layout()
    fig.savefig(dosya, dpi=160)
    plt.close(fig)

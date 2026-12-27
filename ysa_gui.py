"""
YSA Final Projesi - Grafik arayüz (lila tema)
Tic-Tac-Toe Endgame veri setinde MLP eğitimi ve testi.

Çalıştırma:  python ysa_gui.py
"""
import json
import os
import queue
import threading
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from gorseller import ag_ciz_ax, cm_ciz_ax
from ysa_model import (SENARYOLAR, SINIF_ADLARI, agirlik_sayisi, degerlendir,
                       topoloji_metni, veri_yukle)

KLASOR = os.path.dirname(os.path.abspath(__file__))
OZET = os.path.join(KLASOR, "sonuclar", "ozet.json")

# ozet.json yoksa kullanılacak en iyi parametreler (deneyler.py çıktısı)
VARSAYILAN_EN_IYI = {
    "egitim_test": {"gizli": [10], "aktivasyon": "logistic", "ogrenme_orani": 0.1, "momentum": 0.9, "epoch": 200},
    "cv5": {"gizli": [20], "aktivasyon": "relu", "ogrenme_orani": 0.1, "momentum": 0.9, "epoch": 200},
    "cv10": {"gizli": [20, 10], "aktivasyon": "relu", "ogrenme_orani": 0.1, "momentum": 0.9, "epoch": 200},
    "split80": {"gizli": [20, 10], "aktivasyon": "relu", "ogrenme_orani": 0.1, "momentum": 0.5, "epoch": 200},
}

# ---------------------------------------------------------------- lila palet
MOR_KOYU = "#3E2465"     # başlık bandı
MOR = "#7B52C1"          # vurgu, düğmeler
MOR_ACIK = "#B9A2E3"     # ikincil vurgu
LILA_ZEMIN = "#F3EEFA"   # pencere zemini
KART = "#FCFAFF"         # kart zemini
CIZGI = "#DCCFF0"        # kart kenarı
YAZI = "#2E2145"         # ana metin
YAZI_SOLUK = "#6E6287"   # ikincil metin
LAVANTA = "#E9DFF7"      # seçili / pasif yüzeyler

LILA_CMAP = LinearSegmentedColormap.from_list("lila", ["#FBF8FF", "#CDB8EE", "#7B52C1", "#3E2465"])
AG_RENKLERI = ("#B9A2E3", "#7B52C1", "#E58FB8")   # girdi, gizli, çıktı


def en_iyi_parametreler():
    try:
        with open(OZET, encoding="utf-8") as f:
            return {k: v["params"] for k, v in json.load(f).items()}
    except (OSError, ValueError, KeyError):
        return VARSAYILAN_EN_IYI


class Uygulama(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Tic-Tac-Toe · Yapay Sinir Ağı Sınıflandırıcı")
        self.geometry("1240x760")
        self.minsize(1000, 660)
        self.configure(bg=LILA_ZEMIN)
        self.X, self.y, _ = veri_yukle()
        self.en_iyi = en_iyi_parametreler()
        self.ad_to_kod = {v: k for k, v in SENARYOLAR.items()}
        self._fontlari_ayarla()
        self._tema()
        self._arayuz()
        self.en_iyiyi_yukle()

    # ------------------------------------------------------------ görünüm
    def _fontlari_ayarla(self):
        """Türkçe karakterleri (ğ, ş, ı ...) içeren, sistemde bulunan ilk fontu seç."""
        aileler = set(tkfont.families(self))
        self.aile = next((f for f in ["Segoe UI", "DejaVu Sans", "Arial", "Liberation Sans"]
                          if f in aileler), "TkDefaultFont")
        self.sabit = next((f for f in ["Consolas", "DejaVu Sans Mono", "Courier New",
                                       "Liberation Mono"] if f in aileler), "Courier")
        for ad in ["TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"]:
            tkfont.nametofont(ad).configure(family=self.aile, size=10)

    def _tema(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        f = self.aile
        st.configure(".", background=LILA_ZEMIN, foreground=YAZI, font=(f, 10))
        st.configure("Kart.TFrame", background=KART)
        st.configure("Kart.TLabel", background=KART, foreground=YAZI)
        st.configure("KartBaslik.TLabel", background=KART, foreground=MOR, font=(f, 10, "bold"))
        st.configure("Soluk.TLabel", background=KART, foreground=YAZI_SOLUK, font=(f, 9))
        st.configure("Kart.TRadiobutton", background=KART, foreground=YAZI, font=(f, 10),
                     indicatorcolor=KART, indicatorbackground=KART)
        st.map("Kart.TRadiobutton",
               background=[("active", LAVANTA)],
               indicatorcolor=[("selected", MOR), ("!selected", KART)])
        st.configure("TEntry", fieldbackground="white", bordercolor=CIZGI,
                     lightcolor=CIZGI, darkcolor=CIZGI, padding=4)
        st.map("TEntry", bordercolor=[("focus", MOR)], lightcolor=[("focus", MOR)])
        st.configure("TCombobox", fieldbackground="white", background=LAVANTA,
                     bordercolor=CIZGI, arrowcolor=MOR, padding=3)
        st.map("TCombobox", fieldbackground=[("readonly", "white")],
               selectbackground=[("readonly", "white")], selectforeground=[("readonly", YAZI)])
        st.configure("Ana.TButton", background=MOR, foreground="white", borderwidth=0,
                     focusthickness=0, font=(f, 11, "bold"), padding=(10, 10))
        st.map("Ana.TButton", background=[("disabled", MOR_ACIK), ("active", MOR_KOYU)],
               foreground=[("disabled", "white")])
        st.configure("Ikincil.TButton", background=LAVANTA, foreground=MOR_KOYU, borderwidth=0,
                     focusthickness=0, font=(f, 10), padding=(8, 7))
        st.map("Ikincil.TButton", background=[("active", CIZGI)])
        st.configure("Lila.Horizontal.TProgressbar", troughcolor=LAVANTA, background=MOR,
                     bordercolor=LAVANTA, lightcolor=MOR, darkcolor=MOR, thickness=6)
        st.configure("TNotebook", background=LILA_ZEMIN, borderwidth=0, tabmargins=(0, 4, 0, 0))
        st.configure("TNotebook.Tab", background=LAVANTA, foreground=YAZI_SOLUK,
                     padding=(16, 8), borderwidth=0, font=(f, 10))
        st.map("TNotebook.Tab", background=[("selected", KART)],
               foreground=[("selected", MOR)], expand=[("selected", (0, 2, 0, 0))])

    def _kart(self, ebeveyn, baslik=None, **pack):
        """Mor kenarlı, açık zeminli bir kart çerçevesi döndürür."""
        dis = tk.Frame(ebeveyn, bg=CIZGI, padx=1, pady=1)
        dis.pack(**pack)
        ic = ttk.Frame(dis, style="Kart.TFrame", padding=12)
        ic.pack(fill="both", expand=True)
        if baslik:
            ttk.Label(ic, text=baslik.upper(), style="KartBaslik.TLabel").pack(anchor="w", pady=(0, 6))
        return ic

    # ------------------------------------------------------------ arayüz
    def _arayuz(self):
        self._baslik_bandi()

        govde = tk.Frame(self, bg=LILA_ZEMIN)
        govde.pack(fill="both", expand=True, padx=16, pady=(12, 16))
        sol = tk.Frame(govde, bg=LILA_ZEMIN, width=340)
        sol.pack(side="left", fill="y")
        sol.pack_propagate(False)
        sag = tk.Frame(govde, bg=LILA_ZEMIN)
        sag.pack(side="left", fill="both", expand=True, padx=(16, 0))

        # Senaryo kartı
        sk = self._kart(sol, "Test senaryosu", fill="x")
        self.senaryo = tk.StringVar(value=SENARYOLAR["cv10"])
        for ad in SENARYOLAR.values():
            ttk.Radiobutton(sk, text=ad, value=ad, variable=self.senaryo, style="Kart.TRadiobutton",
                            command=self.en_iyiyi_yukle).pack(anchor="w", pady=1)

        # Parametre kartı
        pk = self._kart(sol, "Ağ parametreleri", fill="x", pady=(12, 0))
        self.v_gizli, self.v_akt = tk.StringVar(), tk.StringVar()
        self.v_lr, self.v_mom, self.v_epoch = tk.StringVar(), tk.StringVar(), tk.StringVar()
        izgara = ttk.Frame(pk, style="Kart.TFrame")
        izgara.pack(fill="x")
        satirlar = [
            ("Gizli katmanlar", "ör. 10 veya 20,10", ttk.Entry(izgara, textvariable=self.v_gizli, width=13)),
            ("Aktivasyon", None, ttk.Combobox(izgara, textvariable=self.v_akt, width=11, state="readonly",
                                              values=["logistic", "tanh", "relu"])),
            ("Öğrenme oranı (η)", None, ttk.Entry(izgara, textvariable=self.v_lr, width=13)),
            ("Momentum (α)", None, ttk.Entry(izgara, textvariable=self.v_mom, width=13)),
            ("Maks. epoch", None, ttk.Entry(izgara, textvariable=self.v_epoch, width=13)),
        ]
        for i, (etiket, ipucu, w) in enumerate(satirlar):
            hucre = ttk.Frame(izgara, style="Kart.TFrame")
            hucre.grid(row=i, column=0, sticky="w", pady=4)
            ttk.Label(hucre, text=etiket, style="Kart.TLabel").pack(anchor="w")
            if ipucu:
                ttk.Label(hucre, text=ipucu, style="Soluk.TLabel").pack(anchor="w")
            w.grid(row=i, column=1, sticky="e", padx=(8, 0))
        izgara.columnconfigure(0, weight=1)

        ttk.Button(sol, text="↺  En iyi parametreleri yükle", style="Ikincil.TButton",
                   command=self.en_iyiyi_yukle).pack(fill="x", pady=(12, 6))
        self.btn = ttk.Button(sol, text="▶  Eğit ve Test Et", style="Ana.TButton", command=self.baslat)
        self.btn.pack(fill="x")
        self.ilerleme = ttk.Progressbar(sol, mode="determinate", value=0, style="Lila.Horizontal.TProgressbar")
        self.ilerleme.pack(fill="x", pady=(8, 0))

        # Ayrıntı kartı
        dk = self._kart(sol, "Ayrıntılar", fill="both", expand=True, pady=(10, 0))
        self.sonuc = tk.Text(dk, height=8, font=(self.sabit, 9), bg=KART, fg=YAZI, relief="flat",
                             highlightthickness=0, wrap="word", state="disabled")
        self.sonuc.pack(fill="both", expand=True)

        # Sağ: metrik kutucukları + sekmeler
        kutular = tk.Frame(sag, bg=LILA_ZEMIN)
        kutular.pack(fill="x")
        self.kutu = {}
        for i, (anahtar, ad) in enumerate([("acc", "Ortalama doğruluk"), ("std", "Standart sapma"),
                                           ("prec", "Precision"), ("rec", "Recall"), ("f1", "F1-skoru")]):
            dis = tk.Frame(kutular, bg=MOR if anahtar == "acc" else CIZGI, padx=1, pady=1)
            dis.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            kutular.columnconfigure(i, weight=2 if anahtar == "acc" else 1, uniform="k")
            zemin = MOR if anahtar == "acc" else KART
            ic = tk.Frame(dis, bg=zemin, padx=14, pady=10)
            ic.pack(fill="both", expand=True)
            tk.Label(ic, text=ad, bg=zemin, fg="#E9DFF7" if anahtar == "acc" else YAZI_SOLUK,
                     font=(self.aile, 9)).pack(anchor="w")
            deger = tk.Label(ic, text="—", bg=zemin, fg="white" if anahtar == "acc" else MOR_KOYU,
                             font=(self.aile, 22 if anahtar == "acc" else 16, "bold"))
            deger.pack(anchor="w")
            self.kutu[anahtar] = deger

        defter = ttk.Notebook(sag)
        defter.pack(fill="both", expand=True, pady=(12, 0))
        self.defter = defter
        self.fig_cm, self.can_cm = self._sekme(defter, "Konfüzyon Matrisi")
        self.fig_ag, self.can_ag = self._sekme(defter, "Ağ Topolojisi")
        self.fig_kayip, self.can_kayip = self._sekme(defter, "Kayıp Eğrisi")
        self.fig_parca, self.can_parca = self._sekme(defter, "Parça Başarıları")
        self._bos_grafik(self.fig_cm, self.can_cm, "Sonuç için  ▶ Eğit ve Test Et")

    def _baslik_bandi(self):
        bant = tk.Frame(self, bg=MOR_KOYU, height=86)
        bant.pack(fill="x")
        bant.pack_propagate(False)
        # Küçük XOX motifi
        tuval = tk.Canvas(bant, width=66, height=66, bg=MOR_KOYU, highlightthickness=0)
        tuval.pack(side="left", padx=(20, 14), pady=10)
        hucre = 22
        for r in range(3):
            for c in range(3):
                x0, y0 = c * hucre, r * hucre
                tuval.create_rectangle(x0 + 1, y0 + 1, x0 + hucre - 1, y0 + hucre - 1,
                                       fill="#5A3A8A" if r == c else "#4B2F76", outline="")
        for i in range(3):  # çapraz X'ler
            x0, y0 = i * hucre + 6, i * hucre + 6
            tuval.create_line(x0, y0, x0 + 10, y0 + 10, fill="#E58FB8", width=3)
            tuval.create_line(x0 + 10, y0, x0, y0 + 10, fill="#E58FB8", width=3)
        tuval.create_oval(hucre * 2 + 5, 5, hucre * 3 - 5, hucre - 5, outline="#B9A2E3", width=3)
        tuval.create_oval(5, hucre * 2 + 5, hucre - 5, hucre * 3 - 5, outline="#B9A2E3", width=3)

        yazi = tk.Frame(bant, bg=MOR_KOYU)
        yazi.pack(side="left", fill="y", pady=14)
        tk.Label(yazi, text="Tic-Tac-Toe · Yapay Sinir Ağı Sınıflandırıcı", bg=MOR_KOYU, fg="white",
                 font=(self.aile, 17, "bold")).pack(anchor="w")
        tk.Label(yazi, text="X oyunu kazandı mı?  Çok katmanlı algılayıcı (MLP) · geri yayılım · momentumlu SGD",
                 bg=MOR_KOYU, fg=MOR_ACIK, font=(self.aile, 10)).pack(anchor="w")

        bilgi = tk.Frame(bant, bg=MOR_KOYU)
        bilgi.pack(side="right", padx=20)
        for sayi, ad in [(len(self.y), "örnek"), (self.X.shape[1], "giriş"),
                         (int((self.y == 1).sum()), "pozitif"), (int((self.y == 0).sum()), "negatif")]:
            k = tk.Frame(bilgi, bg="#4B2F76", padx=12, pady=6)
            k.pack(side="left", padx=4)
            tk.Label(k, text=str(sayi), bg="#4B2F76", fg="white", font=(self.aile, 13, "bold")).pack()
            tk.Label(k, text=ad, bg="#4B2F76", fg=MOR_ACIK, font=(self.aile, 8)).pack()

    def _sekme(self, defter, ad):
        cerceve = tk.Frame(defter, bg=KART)
        defter.add(cerceve, text=ad)
        fig = Figure(figsize=(6, 5), dpi=100, facecolor=KART)
        can = FigureCanvasTkAgg(fig, master=cerceve)
        can.get_tk_widget().configure(bg=KART, highlightthickness=0)
        can.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        return fig, can

    def _eksen(self, fig):
        ax = fig.add_subplot(111)
        ax.set_facecolor(KART)
        for k in ["top", "right"]:
            ax.spines[k].set_visible(False)
        for k in ["left", "bottom"]:
            ax.spines[k].set_color(CIZGI)
        ax.tick_params(colors=YAZI_SOLUK)
        ax.xaxis.label.set_color(YAZI)
        ax.yaxis.label.set_color(YAZI)
        ax.title.set_color(MOR_KOYU)
        return ax

    def _bos_grafik(self, fig, can, mesaj):
        fig.clear()
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, mesaj, ha="center", va="center", fontsize=13, color=MOR_ACIK)
        can.draw()

    # ------------------------------------------------------------ işlemler
    def en_iyiyi_yukle(self):
        p = self.en_iyi[self.ad_to_kod[self.senaryo.get()]]
        self.v_gizli.set(",".join(str(n) for n in p["gizli"]))
        self.v_akt.set(p["aktivasyon"])
        self.v_lr.set(str(p["ogrenme_orani"]))
        self.v_mom.set(str(p["momentum"]))
        self.v_epoch.set(str(p["epoch"]))
        self._ag_guncelle(p["gizli"])

    def _parametreleri_oku(self):
        try:
            gizli = [int(s) for s in self.v_gizli.get().replace(" ", "").split(",") if s]
            p = {"gizli": gizli, "aktivasyon": self.v_akt.get(),
                 "ogrenme_orani": float(self.v_lr.get()),
                 "momentum": float(self.v_mom.get()),
                 "epoch": int(self.v_epoch.get())}
        except ValueError:
            raise ValueError("Parametreler sayısal olmalı. Gizli katman örneği: 10 veya 20,10")
        if not gizli or min(gizli) < 1:
            raise ValueError("En az bir gizli katman ve pozitif nöron sayısı girin.")
        if not (0 < p["ogrenme_orani"] <= 1 and 0 <= p["momentum"] < 1 and p["epoch"] > 0):
            raise ValueError("Öğrenme oranı (0,1], momentum [0,1), epoch > 0 olmalı.")
        return p

    def baslat(self):
        try:
            p = self._parametreleri_oku()
        except ValueError as e:
            messagebox.showerror("Hatalı parametre", str(e))
            return
        sen = self.ad_to_kod[self.senaryo.get()]
        self.btn.state(["disabled"])
        self.btn.configure(text="Eğitiliyor...")
        self.ilerleme.configure(mode="indeterminate")
        self.ilerleme.start(12)
        for k in self.kutu.values():
            k.configure(text="…")
        self._yaz("Eğitim sürüyor...\n")
        self._kuyruk = queue.Queue()
        threading.Thread(target=self._calistir, args=(sen, p), daemon=True).start()
        self.after(100, self._kuyrugu_kontrol)

    def _calistir(self, sen, p):
        # Yan iş parçacığı Tkinter'e dokunmaz; sonucu kuyruğa bırakır.
        try:
            self._kuyruk.put((sen, p, degerlendir(sen, self.X, self.y, p), None))
        except Exception as e:
            self._kuyruk.put((sen, p, None, e))

    def _kuyrugu_kontrol(self):
        try:
            self._bitti(*self._kuyruk.get_nowait())
        except queue.Empty:
            self.after(100, self._kuyrugu_kontrol)

    def _bitti(self, sen, p, r, hata):
        self.ilerleme.stop()
        self.ilerleme.configure(mode="determinate", value=0)
        self.btn.state(["!disabled"])
        self.btn.configure(text="▶  Eğit ve Test Et")
        if hata:
            self._yaz(f"Hata: {hata}")
            return
        mlp = r["son_model"].named_steps["mlp"]
        m = r["metrikler"]
        yuzde = lambda v: f"%{v * 100:.2f}".replace(".", ",")
        self.kutu["acc"].configure(text=yuzde(r["ortalama"]))
        self.kutu["std"].configure(text=yuzde(r["std"]))
        self.kutu["prec"].configure(text=f"{m['precision']:.4f}".replace(".", ","))
        self.kutu["rec"].configure(text=f"{m['recall']:.4f}".replace(".", ","))
        self.kutu["f1"].configure(text=f"{m['f1']:.4f}".replace(".", ","))

        satirlar = [
            f"Senaryo  : {SENARYOLAR[sen]}",
            f"Topoloji : {topoloji_metni(p['gizli'], self.X.shape[1])}"
            f"  ({agirlik_sayisi(self.X.shape[1], p['gizli'])} ağırlık)",
            f"Aktiv.   : {p['aktivasyon']}",
            f"η / α    : {p['ogrenme_orani']} / {p['momentum']}",
            f"Epoch    : maks {p['epoch']}, son modelde {mlp.n_iter_}",
            "Metrikler pozitif sınıfa (x kazandı) göre.",
        ]
        if len(r["parca_basarilari"]) > 1:
            satirlar.append("Parçalar : " + ", ".join(f"{a * 100:.1f}" for a in r["parca_basarilari"]))
        self._yaz("\n".join(satirlar))

        self.fig_cm.clear()
        ax = self._eksen(self.fig_cm)
        cm_ciz_ax(ax, r["cm"], SINIF_ADLARI, f"{SENARYOLAR[sen]}\n(tüm test tahminleri)", cmap=LILA_CMAP)
        self.fig_cm.tight_layout()
        self.can_cm.draw()

        self._ag_guncelle(p["gizli"])

        self.fig_kayip.clear()
        ax = self._eksen(self.fig_kayip)
        ax.plot(mlp.loss_curve_, color=MOR, lw=2.2)
        ax.fill_between(range(len(mlp.loss_curve_)), mlp.loss_curve_, color=MOR_ACIK, alpha=0.25)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Kayıp (log-loss)")
        ax.set_title("Eğitim kaybı (son eğitilen model)")
        ax.grid(alpha=.35, color=CIZGI)
        self.fig_kayip.tight_layout()
        self.can_kayip.draw()

        self.fig_parca.clear()
        ax = self._eksen(self.fig_parca)
        pb = [a * 100 for a in r["parca_basarilari"]]
        ax.bar(range(1, len(pb) + 1), pb, color=MOR_ACIK, edgecolor=MOR, width=0.6)
        ax.axhline(r["ortalama"] * 100, color="#C2408A", ls="--", lw=1.8, label="Ortalama")
        ax.set_ylim(min(pb) - 3, 100.5)
        ax.set_xticks(range(1, len(pb) + 1))
        ax.set_xlabel("Parça / ayırma no")
        ax.set_ylabel("Doğruluk (%)")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.35, color=CIZGI)
        self.fig_parca.tight_layout()
        self.can_parca.draw()
        self.defter.select(0)

    def _ag_guncelle(self, gizli):
        self.fig_ag.clear()
        ax = self.fig_ag.add_subplot(111)
        ax.set_facecolor(KART)
        ag_ciz_ax(ax, self.X.shape[1], gizli, renk_seti=AG_RENKLERI)
        ax.set_title(f"Ağ topolojisi: {topoloji_metni(gizli, self.X.shape[1])}", color=MOR_KOYU)
        self.fig_ag.tight_layout()
        self.can_ag.draw()

    def _yaz(self, metin):
        self.sonuc.configure(state="normal")
        self.sonuc.delete("1.0", "end")
        self.sonuc.insert("end", metin)
        self.sonuc.configure(state="disabled")


if __name__ == "__main__":
    Uygulama().mainloop()

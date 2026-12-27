# Tic-Tac-Toe Yapay Sinir Ağı

Bitmiş bir XOX tahtasına bakıp X'in kazanıp kazanmadığını tahmin eden yapay sinir ağı ve masaüstü arayüzü. Ağa oyunun kuralı verilmez, "üç X yan yana" kuralını örneklerden öğrenir.

*A neural network (MLP) that learns to tell whether X has won a finished tic-tac-toe game, with a desktop interface for training and testing. It reaches 99.27% accuracy in 10-fold cross-validation.*

![Uygulamanın ekran görüntüsü](ekran_goruntusu.png)

## Sonuçlar

Dört test yönteminin her biri için 216 farklı ayar denendi. En iyi sonuçlar:

| Test yöntemi | Ağ | Doğruluk | F1 |
|---|---|---|---|
| 10-fold cross validation | 9-20-10-1 | **%99,27** | 0,9944 |
| 5-fold cross validation | 9-20-1 | %99,06 | 0,9929 |
| %80-%20 ayırma, 5 tekrar | 9-20-10-1 | %99,58 | 0,9968 |
| Eğitim verisiyle test | 9-10-1 | %100 | 1,0000 |

Son satır gerçek başarıyı göstermez, çünkü ağ bu örnekleri eğitimde zaten görmüştür. Karşılaştırma için: her tahtaya "X kazandı" diyen bir model %65,34 doğruluk alır.

### Sonuç ne kadar güvenilir?

En iyi ayarlar, başarının ölçüldüğü bölmelere bakılarak seçildi. Bu, sonucu biraz iyimser gösterebilir. Bunu görmek için 10-fold testi, 10 farklı rastgele bölme ve başlangıç ağırlığıyla tekrarlandı (`tekrar_testi.py`). Ortalama doğruluk **%98,87** çıktı (en düşük %98,54, en yüksek %99,37).

## Kurulum

```
pip install -r requirements.txt
python ysa_gui.py
```

## Kullanım

1. Soldan bir test yöntemi seçin. En iyi ayarlar kendiliğinden yüklenir.
2. İsterseniz katmanları, aktivasyonu, öğrenme oranını, momentumu veya epoch sayısını değiştirin.
3. **Eğit ve Test Et** düğmesine basın.
4. Sonuçları konfüzyon matrisi, ağ topolojisi, kayıp eğrisi ve parça başarıları sekmelerinde inceleyin.

## Yöntem

| | |
|---|---|
| Veri | 958 oyun sonu tahtası, 9 giriş (x = 1, o = -1, boş = 0) |
| Model | scikit-learn `MLPClassifier`, geri yayılım ve momentumlu SGD |
| Ön işleme | Standartlaştırma, yalnızca eğitim verisinden öğrenilir |
| Denenen ayarlar | 6 topoloji, 3 aktivasyon, 3 öğrenme oranı, 2 momentum, 2 epoch sınırı |

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `ysa_gui.py` | Masaüstü arayüzü |
| `ysa_model.py` | Model ve test yöntemleri |
| `deneyler.py` | Bütün ayarları deneyip sonuçları kaydeder |
| `tekrar_testi.py` | Sonucu farklı rastgele bölmelerle tekrarlar |
| `gorseller.py` | Grafikler ve ağ çizimi |
| `veri/` | Veri seti |
| `sonuclar/` | Deney sonuçları ve grafikler |

## Kaynak

Aha, D. (1991). *Tic-Tac-Toe Endgame* [Veri seti]. UCI Machine Learning Repository. https://doi.org/10.24432/C5688J (CC BY 4.0). Sütun adları ve sınıf etiketleri Türkçeleştirildi.

**Makbule Ateş**, Konya Teknik Üniversitesi, Bilgisayar Mühendisliği

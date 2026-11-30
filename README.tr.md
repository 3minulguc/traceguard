# TraceGuard — YOLOv8 ile PCB Hata Tespiti

[English](README.md) | **Türkçe**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/3minulguc/traceguard/blob/main/notebooks/TraceGuard.ipynb)

TraceGuard, baskılı devre kartlarındaki (PCB) altı üretim hatasını tespit eden bir Otomatik
Optik İnceleme (AOI) prototipidir: **eksik delik, fare ısırığı, açık devre, kısa devre, çıkıntı
(spur) ve istenmeyen bakır artığı**. Transfer learning ile YOLOv8n üzerine kurulu, 693 PCB
görselinden oluşan açık bir veri setiyle eğitilmiştir ve operatör için bir Gradio arayüzü içerir.

**Durum:** Faz 1 (model geliştirme) tamamlandı. Geliştirme devam ediyor; [Yol Haritası](#yol-haritası)'na bakın.

## Sonuçlar

İki model de aynı test kümesinde değerlendirilmiştir: eğitimde hiç kullanılmamış 104 görsel,
448 etiketli hata.

| Metrik | Baseline | Final | Fark |
| --- | --- | --- | --- |
| **mAP50** | %87,6 | **%95,6** | +8,0 puan |
| mAP50-95 | %43,3 | %52,0 | +8,7 puan |
| Precision | %92,8 | %94,3 | +1,5 puan |
| Recall | %83,7 | %94,7 | +11,0 puan |

- **Baseline:** YOLOv8n, Ultralytics varsayılan ayarları (otomatik seçilen AdamW), 640 px.
- **Final:** YOLOv8n, hedefli oversampling + hard positive mining, Adam ve hafif augmentation,
  960 px.

En büyük kazanç recall'da: final model çok daha az hatayı kaçırıyor. Kalite kontrolde en önemli
nokta da bu.

**Sınıf bazında (test kümesi):**

| Hata tipi | Baseline mAP50 | Final mAP50 | Final precision | Final recall |
| --- | --- | --- | --- | --- |
| Eksik Delik (Missing Hole) | %97,7 | %99,5 | %99,6 | %100,0 |
| Fare Isırığı (Mouse Bite) | %88,7 | %96,5 | %92,3 | %98,8 |
| Açık Devre (Open Circuit) | %88,9 | %97,3 | %97,1 | %92,9 |
| Kısa Devre (Short) | %96,7 | %96,8 | %95,8 | %96,4 |
| Çıkıntı (Spur) | %67,4 | **%84,3** | %83,2 | %81,3 |
| İstenmeyen Bakır Artığı (Spurious Copper) | %86,3 | **%99,2** | %97,8 | %98,6 |

![Sınıf bazında mAP50, baseline ve final](assets/baseline_vs_final_map50.png)

En çok iyileşen sınıflar, hard positive mining ile hedeflenen Spur ve Spurious Copper oldu
(+16,9 ve +12,9 puan). Artık bütün sınıflar %80 mAP50'nin üzerinde.

**Hız:** Colab Tesla T4 GPU'da 960 px ile görsel başına uçtan uca yaklaşık 64 ms (saniyede
≈15,6 görsel).

### Örnek tahminler

![Açık Devre ve Fare Isırığı](assets/predictions_1.png)
![Eksik Delik ve Spur](assets/predictions_2.png)
![Kısa Devre ve İstenmeyen Bakır Artığı](assets/predictions_3.png)

### Confusion matrix (final model, test kümesi)

![Confusion matrix](assets/confusion_matrix.png)

## Final model nasıl geliştirildi

Baseline'dan başlayarak her adım yalnızca sonuçları iyileştirdiyse tutuldu. Elenen
alternatifler [deney kaydında](experiments/TraceGuard_experiment_log.ipynb) yer alıyor.

| Adım | Ne yapıldı | Neden |
| --- | --- | --- |
| 1 | **Hedefli oversampling:** Fare Isırığı eğitim görselleri ×2 | Fare Isırığı zayıf bir sınıftı. ×4 oranı Spur ve Spurious Copper'a zarar verdiği için ×2'de kalındı. Yerine daha güçlü yerleşik augmentation denendi, Spur'u kötüleştirdiği için elendi. |
| 2 | **Adam + hafif augmentation** (`scale=0.4`, `translate=0.1`, `degrees=5`) | Bu veri setinde iki ayrı karşılaştırmada Adam, AdamW'den iyi sonuç verdi. |
| 3 | Spur ve Spurious Copper için **hard positive mining** | Ara model eğitim kümesinde çalıştırılır. Bir hatayı kaçırdığı 96 görsel (IoU > 0,5 ve güven > 0,4 olan aynı sınıf tahmin yok) üçer ek kopyayla çoğaltılır; eğitim kümesi 858 görsele çıkar. |
| 4 | **Görsel boyutu 640 → 960** | Spur hataları görüntünün çok küçük bir kısmını kaplıyor; darboğaz veri miktarı değil çözünürlüktü. Karşılığında çıkarım yavaşladı. |

## Operatör arayüzü

Notebook'un sonundaki Gradio demosunda operatör bir PCB görseli yükler, güven eşiğini ayarlar
ve tespit edilen hataları kısa bir özetle birlikte görür.

![Gradio arayüzü](assets/gradio_interface.png)

## Repo yapısı

```
traceguard/
├── notebooks/
│   └── TraceGuard.ipynb                  # Sade, tekrarlanabilir akış (buradan başlayın)
├── experiments/
│   └── TraceGuard_experiment_log.ipynb   # Elenenler dahil tüm deneylerin kronolojik kaydı
├── weights/
│   ├── baseline_yolov8n_640.pt           # Baseline model
│   ├── intermediate_yolov8n_640.pt       # Ara model, hard positive mining için kullanılır
│   └── final_yolov8n_960.pt              # Final model
├── data/
│   └── dataset_split.json                # Sabit train / val / test bölünmesi (485 / 104 / 104 görsel)
├── assets/                               # README görselleri
├── requirements.txt
└── LICENSE
```

Deney kaydı sürecin kaydı olarak tutuluyor. İçindeki ilk baseline sonuçları bölünme
sabitlenmeden önce ölçüldü; adil karşılaştırma yukarıdaki ve `notebooks/TraceGuard.ipynb`
içindeki karşılaştırmadır.

## Başlarken

### Notebook'u Google Colab'de çalıştırma

1. Sayfanın üstündeki **Open in Colab** rozetine tıklayın.
2. GPU seçin: *Runtime → Change runtime type → T4 GPU*.
3. Kaggle API token'ınızı Colab'e `KAGGLE_API_TOKEN` adlı bir secret olarak ekleyin
   (Kaggle → *Settings → API → Create New Token*; Colab'de sol menüdeki anahtar simgesi).
4. Hepsini çalıştırın: *Runtime → Run all*.

Varsayılan ayarda (`RUN_TRAINING = False`) notebook hazır ağırlıkları yükler; birkaç dakikada
biter ve etkileşimli demoyla sonlanır. Bütün modelleri sıfırdan eğitmek için yapılandırma
hücresinde `RUN_TRAINING = True` yapın (T4'te yaklaşık 1,5–2 saat).

### Final modeli kendi bilgisayarınızda kullanma

```bash
git clone https://github.com/3minulguc/traceguard.git
cd traceguard
pip install ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("weights/final_yolov8n_960.pt")
results = model.predict("pcb_gorseliniz.jpg", imgsz=960, conf=0.25)
results[0].show()
```

## Veri seti

[Kaggle'daki PCB Defects veri seti](https://www.kaggle.com/datasets/akhatova/pcb-defects) altı
sınıfta yaklaşık 2.950 etiketli hata içeren 693 PCB görselinden oluşur. Görseller bu repoda
yer almaz; notebook bunları Kaggle API ile indirir. Bütün deneylerde kullanılan bölünme
`data/dataset_split.json` dosyasında saklandığı için sonuçlar birebir tekrarlanabilir.

## Sınırlılıklar

- **Küçük test kümesi:** 104 görsel, yani sınıf başına 13–20 görsel (Spur'da 13). Sınıf bazlı
  sonuçların varyansı yüksektir.
- **Ayrı bir hold-out kümesi yok:** yöntem seçimleri aynı test kümesindeki sonuçlara bakılarak
  yapıldı; bildirilen değerler bu yüzden biraz iyimser olabilir.
- **Her model bir kez eğitildi:** Kısa Devre'deki +0,1 puan gibi küçük farklar normal
  çalıştırmalar arası değişim içinde kalır.
- **Hız:** 960 px doğruluğu artırdı ama çıkarımı yavaşlattı. Üretim hattında gerçek zamanlı
  kullanım için optimizasyon gerekir (ör. ONNX / TensorRT dönüşümü, INT8 kuantizasyon).

## Yol Haritası

- [x] Sabit train / val / test bölünmesi
- [x] Adil karşılaştırma için baseline'ın sabit bölünmede yeniden eğitilmesi
- [x] Sade, tekrarlanabilir İngilizce notebook
- [ ] Sentetik hata görselleriyle fine-tuning
- [ ] Daha güvenilir sonuçlar için ayrı bir hold-out kümesi veya cross-validation
- [ ] Gömülü cihazda çalıştırma (ONNX / INT8 kuantizasyon)

## Geliştiren

**Emin Ülgüç** — Manisa Celal Bayar Üniversitesi, Bilgisayar Mühendisliği

## Lisans

Kod ve model ağırlıkları [MIT Lisansı](LICENSE) ile yayınlanmıştır. Veri seti bu lisansın
kapsamında değildir; kendi koşulları için Kaggle sayfasına bakın.

# TraceGuard — PCB Hata Tespiti

🇬🇧 [English version](README.md)

**Durum:** Faz 1 (model iyileştirme) tamamlandı. Geliştirme sürüyor; aşağıdaki yol haritasına bakın.

Baskılı devre kartlarındaki (PCB) üretim hatalarını YOLOv8 tabanlı bir nesne tespiti modeliyle otomatik olarak tespit eden bir Otomatik Optik İnceleme (AOI) sistemi prototipi.

## 🎯 Final Model Performansı

Model: **YOLOv8n** (transfer learning) · Optimizer: **Adam** · Görsel boyutu: **960×960** · Test kümesi: 104 görsel (eğitime hiç dahil edilmemiş)

| Metrik | Değer |
| --- | --- |
| mAP50 | **%95,6** |
| mAP50-95 | %52,0 |
| Precision | %94,3 |
| Recall | %94,7 |
| Çıkarım hızı | ~63,9 ms/görsel (~15,6 FPS, Tesla T4 GPU) |

**Sınıf bazlı sonuçlar (test kümesi):**

| Hata tipi | Precision | Recall | mAP50 |
| --- | --- | --- | --- |
| Eksik Delik (Missing Hole) | %99,6 | %100,0 | %99,5 |
| Fare Isırığı (Mouse Bite) | %92,3 | %98,8 | %96,5 |
| Açık Devre (Open Circuit) | %97,1 | %92,9 | %97,3 |
| Kısa Devre (Short) | %95,8 | %96,4 | %96,8 |
| Çıkıntı / İğne Ucu (Spur) | %83,2 | %81,3 | %84,3 |
| İstenmeyen Bakır Artığı (Spurious Copper) | %97,8 | %98,6 | %99,2 |

![Sınıf bazlı mAP50](assets/final_per_class_map50.png)

## 🔍 Örnek Tahminler

![Açık Devre ve Fare Isırığı](assets/predictions_1.png)
![Eksik Delik ve Spur](assets/predictions_2.png)
![Kısa Devre ve İstenmeyen Bakır Artığı](assets/predictions_3.png)

**Confusion matrix (test kümesi):**

![Confusion Matrix](assets/confusion_matrix.png)

## 🖥️ Operatör Arayüzü

Gradio tabanlı arayüzde operatör bir PCB görseli yükleyip güven eşiğini (confidence threshold) ayarlayarak anlık hata tespiti yapabilir.

![Gradio arayüzü](assets/gradio_interface.png)

## 🧪 İyileştirme Süreci

Baseline model (YOLOv8n, AdamW, 640px) ile başlayıp aşağıdaki adımlar sırayla denendi ve her adımda sonuçlar ölçüldü:

1. **Fare Isırığı sınıfı için veri dengeleme:** YOLO'nun yerleşik augmentation parametrelerini artırmak ile hedefli oversampling karşılaştırıldı. Augmentation diğer sınıflarda (özellikle Spur) gerilemeye yol açtığı için elendi, oversampling seçildi.
2. **Oversampling oranının yeniden ayarlanması:** İlk seçilen ×4 oran Spur ve Spurious Copper sınıflarında yan etki yarattı; oran ×2'ye düşürüldü.
3. **Optimizer seçimi:** Adam ve AdamW iki ayrı karşılaştırmada denendi, ikisinde de Adam önde çıktı.
4. **Hafif augmentation:** `scale=0.4`, `translate=0.1`, `degrees=5` (copy_paste bilinçli olarak kullanılmadı).
5. **Hard Positive Mining:** Eğitim setinde modelin zorlandığı görseller (düşük IoU eşleşmesi veya düşük güven) programatik olarak tespit edilip hedefli çoğaltıldı. Spurious Copper belirgin iyileşti, Spur %80 eşiğinin altında kaldı.
6. **Çözünürlük artırımı (640 → 960):** Spur hatasının görüntüde çok küçük bir alan kaplaması nedeniyle sorun veri miktarından çok çözünürlük kaynaklıydı. 960px ile tüm sınıflar %80 mAP50 üzerine çıktı. Karşılığında çıkarım hızı düştü (≈49,5 ms → ≈63,9 ms).

Elenen denemeler dahil tüm süreç `TraceGuard.ipynb` içinde kronolojik olarak kayıtlıdır.

## 📁 Repo İçeriği

| Dosya | Açıklama |
| --- | --- |
| `TraceGuard.ipynb` | Çalışma defteri: veri hazırlığı, tüm denemeler (elenenler dahil), final değerlendirme ve Gradio arayüzü |
| `best_v5_final_imgsz960.pt` | **Final model** ağırlıkları (imgsz=960) |
| `best.pt` | İlk (baseline) model ağırlıkları, karşılaştırma amaçlı saklanıyor |
| `dataset_split.json` | Kalıcı train/val/test bölünmesi (görsel adları) |
| `assets/` | README görselleri |

## 🚀 Kullanım

Final modelle çıkarım:

```python
from ultralytics import YOLO

model = YOLO("best_v5_final_imgsz960.pt")
results = model("pcb_gorsel.jpg", imgsz=960, conf=0.25)
results[0].show()
```

Veri seti [Kaggle PCB Defects Dataset](https://www.kaggle.com/datasets/akhatova/pcb-defects) üzerinden indirilir. Aynı bölünmeyi yeniden üretmek için `dataset_split.json` kullanılabilir.

> **Not:** Notebook'taki Google Drive yolları yazarın kendi ortamına aittir. Kendi ortamınızda çalıştırırken model yolunu bu repodaki ağırlık dosyasıyla değiştirin.

## ⚠️ Notlar ve Sınırlılıklar

- **Küçük test kümesi:** Test kümesi 104 görseldir; sınıf başına 13–20 görsel düşer (Spur'da 13). Sınıf bazlı sonuçlar bu nedenle yüksek varyans taşır.
- **Test kümesi iterasyonda da kullanıldı:** Yöntem seçimleri aynı test kümesindeki sonuçlara bakılarak yapıldı (ayrı bir son hold-out kümesi yok). Bildirilen değerler bu yüzden iyimser olabilir.
- **Baseline karşılaştırması:** Baseline sonuçları (mAP50 %86,1) ilk veri bölünmesinde ölçüldü. Bölünme sonradan farklı ortamlarda tutarsız üretildiği fark edilip `dataset_split.json` ile sabitlendi. Baseline yeni bölünmede yeniden eğitilmediği için bu iki sayı doğrudan karşılaştırılmamalıdır. Yeniden değerlendirme planlanmaktadır.
- **Çıkarım hızı:** 960px çözünürlük doğruluğu artırdı ancak hızı düşürdü. Gerçek zamanlı hat kullanımı için optimizasyon gerekir.
- Eğitim sonuçları, GPU ve rastgelelikten kaynaklanan küçük çalıştırmalar arası farklılıklar gösterebilir.

## 🗺️ Yol Haritası

Geliştirme devam ediyor. Sıradaki işler:

- [ ] Baseline'ın güncel bölünmede yeniden eğitilip adil karşılaştırma yapılması
- [ ] Sentetik (yapay zeka üretimi) hata görselleriyle fine-tuning
- [ ] Notebook'un sade, yalnızca final akışı gösteren bir sürümü
- [ ] İleride: kenar cihaz dağıtımı (Raspberry Pi 4, ONNX / INT8 kuantizasyon)

## 👤 Geliştiren

Emin Ülgüç — Manisa Celal Bayar Üniversitesi, Bilgisayar Mühendisliği

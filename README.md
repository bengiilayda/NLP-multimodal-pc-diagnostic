# ⚡ NEXUS-AI: Doğal Dil İşleme ve Multimodal Yapay Zekâ Tabanlı Bilgisayar Hata Teşhis Sistemi

Bu proje, kullanıcıların yaşadıkları teknik bilgisayar problemlerini **doğal dil şikayetleri**, **canlı işletim sistemi telemetrisi (Windows Event Logs & donanım metrikleri)** ve **hata ekran görüntüleri (OCR / görsel bağlam analizi)** ile ortak bir kanıt yapısında birleştirerek açıklanabilir kök neden teşhisi sunan çok modlu (multimodal) bir yapay zekâ sistemidir.

---

## 🧠 Sistem Mimarisi

Sistem 4 temel modülden oluşmaktadır:

1. **`nlp_extractor.py` (Doğal Dil İşleme Modülü):** Kullanıcının serbest metin girdisinden problem türünü, donanım/yazılım varlıklarını, semptomları, zaman ifadelerini ve neden-sonuç ilişkilerini yapılandırılmış JSON formatında çıkarır.
2. **`telemetry_collector.py` (Canlı Sistem Telemetrisi Modülü):** `psutil` ve `pywin32` (`win32evtlog`) kullanarak anlık CPU, RAM, disk kullanımını ve Windows Sistem/Uygulama Olay Günlüklerini (Event ID, kaynak, hata mesajı) toplar.
3. **`vision_analyzer.py` (Görsel Kanıt & OCR Modülü):** Yüklenen BSOD (Mavi Ekran), tarayıcı veya sistem hata pencerelerinden EasyOCR ve OpenCV ile hata kodlarını (`0x...`, `VIDEO_TDR_FAILURE`, `.sys/.dll`) okur, görsel bağlamı sınıflandırır ve tespit edilen kanıt bölgelerini çerçeve içine alır.
4. **`fusion_engine.py` (Çok Modlu Kanıt Füzyon Motoru):** Üç farklı kaynaktan gelen sinyalleri ortak bir kanıt grafiğinde ağırlıklandırarak en olası kök nedeni, alternatif hipotezleri, modalite katkı oranlarını ve adım adım çözüm protokolünü üretir.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Gereksinimleri Yükleyin
```bash
pip install -r requirements.txt
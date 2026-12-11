import pandas as pd
from nlp_extractor import UserComplaintNLPExtractor
from fusion_engine import MultimodalEvidenceFusionEngine


def build_60_benchmark_dataset() -> list:
    """
    5 Ana Hata Kategorisi x 12 Senaryo = 60 Gerçekçi Bilgisayar Hata Senaryosu.
    Zorluk Seviyeleri:
    - Kolay: Kullanıcı şikayeti açık, log ve görsel mevcut.
    - Orta: Kullanıcı şikayeti kısmen genel, log veya görselden biri eksik.
    - Zor: Kullanıcı ifadesi çok belirsiz ('Bilgisayar dondu', 'Hata verdi'), gerçek neden yalnızca log veya OCR ile anlaşılabiliyor.
    """
    scenarios = [
        # ======================================================================
        # 1. GPU SÜRÜCÜ ÇÖKMESİ / GRAFİK ZAMAN AŞIMI (TDR HATASI) - 12 SENARYO
        # ======================================================================
        {
            "id": "SCN-01", "difficulty": "Kolay",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Oyun oynarken ekran kartı sürücüsü yanıt vermeyi kesti ve mavi ekran verdi.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 75, "ram_usage_percent": 65, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "Display", "message_snippet": "Display driver nvlddmkm stopped responding"}]},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["VIDEO_TDR_FAILURE", "nvlddmkm.sys"], "ocr_full_text_snippet": "Stop code: VIDEO_TDR_FAILURE nvlddmkm.sys"}
        },
        {
            "id": "SCN-02", "difficulty": "Kolay",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "GPU güncellemesi sonrası ekranda bozulmalar oldu ve BSOD hatası aldım.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 60, "ram_usage_percent": 58, "disk_usage_percent": 48},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "amdkmdag", "message_snippet": "Display driver amdkmdag stopped responding"}]},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["0x00000116"], "ocr_full_text_snippet": "Error 0x00000116 dxgkrnl.sys"}
        },
        {
            "id": "SCN-03", "difficulty": "Orta",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Oyun açılır açılmaz siyah ekran geliyor ve fanlar son hızda dönüyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 72, "ram_usage_percent": 64, "disk_usage_percent": 52},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 41, "source": "Kernel-Power", "message_snippet": "System rebooted without cleanly shutting down"}]},
            "vision": {"visual_context": "Hata Penceresi", "detected_error_codes": ["nvlddmkm.sys"], "ocr_full_text_snippet": "Application blocked from accessing graphics hardware nvlddmkm.sys"}
        },
        {
            "id": "SCN-04", "difficulty": "Orta",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Video izlerken görüntü dondu ama arkadan ses gelmeye devam etti.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 42, "ram_usage_percent": 50, "disk_usage_percent": 48},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "Display", "message_snippet": "Display driver stopped responding"}]},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["VIDEO_TDR_FAILURE"], "ocr_full_text_snippet": "VIDEO_TDR_FAILURE"}
        },
        {
            "id": "SCN-05", "difficulty": "Zor",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Bilgisayar bir anda dondu ve kendi kendine yeniden başladı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 55, "ram_usage_percent": 54, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "Display", "message_snippet": "Display driver nvlddmkm stopped responding"}]},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["0x00000116"], "ocr_full_text_snippet": "0x00000116"}
        },
        {
            "id": "SCN-06", "difficulty": "Zor",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Sistem hata verip kapandı, alttaki kodu çekebildim.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 50, "ram_usage_percent": 52, "disk_usage_percent": 49},
                          "recent_event_logs": []},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["VIDEO_TDR_FAILURE", "nvlddmkm.sys"], "ocr_full_text_snippet": "Stop code: VIDEO_TDR_FAILURE What failed: nvlddmkm.sys"}
        },
        {
            "id": "SCN-07", "difficulty": "Orta",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "3D modelleme programı açıldığında ekran kararıyor ve hata veriyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 68, "ram_usage_percent": 61, "disk_usage_percent": 53},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "Display", "message_snippet": "dxgkrnl fatal error"}]},
            "vision": {"visual_context": "Hata Penceresi", "detected_error_codes": ["0x0000007E"], "ocr_full_text_snippet": "Error 0x0000007E dxgkrnl.sys"}
        },
        {
            "id": "SCN-08", "difficulty": "Zor",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Çalışırken aniden kilitlendi ve mavi bir ekran çıktı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 48, "ram_usage_percent": 55, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "amdkmdag", "message_snippet": "amdkmdag stopped responding"}]},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["VIDEO_TDR_FAILURE"], "ocr_full_text_snippet": "VIDEO_TDR_FAILURE"}
        },
        {
            "id": "SCN-09", "difficulty": "Kolay",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Valorant oynarken ekran kartı çöktü uyarısı aldım.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 78, "ram_usage_percent": 68, "disk_usage_percent": 55},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "Display", "message_snippet": "nvlddmkm stopped responding"}]},
            "vision": {"visual_context": "Hata Penceresi", "detected_error_codes": ["nvlddmkm.sys"], "ocr_full_text_snippet": "Graphics driver crashed nvlddmkm.sys"}
        },
        {
            "id": "SCN-10", "difficulty": "Zor",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Az önce bilgisayar yeniden başladı, hiçbir şeye basmadım.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 52, "ram_usage_percent": 50, "disk_usage_percent": 47},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "Display", "message_snippet": "Display driver nvlddmkm stopped responding"}]},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },
        {
            "id": "SCN-11", "difficulty": "Orta",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Harici monitöre bağlayınca görüntü gidiyor ve sistem donuyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 45, "ram_usage_percent": 53, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 4101, "source": "Display", "message_snippet": "dxgkrnl timeout"}]},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["0x00000116"], "ocr_full_text_snippet": "0x00000116 VIDEO_TDR_FAILURE"}
        },
        {
            "id": "SCN-12", "difficulty": "Zor",
            "ground_truth": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
            "text": "Ekranda bir hata kodu belirdi ve görüntü bozuldu.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 40, "ram_usage_percent": 49, "disk_usage_percent": 48},
                          "recent_event_logs": []},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["0x0000007E", "dxgkrnl.sys"], "ocr_full_text_snippet": "Stop code 0x0000007E dxgkrnl.sys"}
        },

        # ======================================================================
        # 2. DNS ÇÖZÜMLEME VE AĞ BAĞLANTI ZAMAN AŞIMI - 12 SENARYO
        # ======================================================================
        {
            "id": "SCN-13", "difficulty": "Kolay",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Google Chrome'da internet var görünüyor ama sayfalar açılmıyor, DNS hatası veriyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 22, "ram_usage_percent": 48, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 1014, "source": "Microsoft-Windows-DNS-Client", "message_snippet": "Name resolution timed out"}]},
            "vision": {"visual_context": "Tarayıcı", "detected_error_codes": ["ERR_NAME_NOT_RESOLVED"], "ocr_full_text_snippet": "ERR_NAME_NOT_RESOLVED DNS"}
        },
        {
            "id": "SCN-14", "difficulty": "Kolay",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Wi-Fi bağlı olmasına rağmen hiçbir web sitesi yüklenmiyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 18, "ram_usage_percent": 44, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 1014, "source": "DNS-Client", "message_snippet": "DNS server not responding"}]},
            "vision": {"visual_context": "Tarayıcı", "detected_error_codes": ["DNS_PROBE_FINISHED_NXDOMAIN"], "ocr_full_text_snippet": "DNS_PROBE_FINISHED_NXDOMAIN"}
        },
        {
            "id": "SCN-15", "difficulty": "Orta",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "KYK yurdunda ağa bağlandım ama tarayıcıda sitelere girmiyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 20, "ram_usage_percent": 50, "disk_usage_percent": 51},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 1014, "source": "DNS-Client", "message_snippet": "ab.chatgpt.com timed out"}]},
            "vision": {"visual_context": "Tarayıcı", "detected_error_codes": [], "ocr_full_text_snippet": "Bu siteye ulaşılamıyor DNS adresi bulunamadı"}
        },
        {
            "id": "SCN-16", "difficulty": "Orta",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Bağlantı sürekli kopuyor ve sunucu bulunamadı uyarısı çıkıyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 25, "ram_usage_percent": 52, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 1014, "source": "Tcpip", "message_snippet": "DHCP and DNS failure"}]},
            "vision": {"visual_context": "Ağ Hatası", "detected_error_codes": ["ERR_INTERNET_DISCONNECTED"], "ocr_full_text_snippet": "ERR_INTERNET_DISCONNECTED"}
        },
        {
            "id": "SCN-17", "difficulty": "Zor",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Hiçbir uygulama çalışmıyor, her şey zaman aşımına düşüyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 20, "ram_usage_percent": 46, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 1014, "source": "Microsoft-Windows-DNS-Client", "message_snippet": "Name resolution timed out"}]},
            "vision": {"visual_context": "Tarayıcı", "detected_error_codes": ["ERR_NAME_NOT_RESOLVED"], "ocr_full_text_snippet": "ERR_NAME_NOT_RESOLVED"}
        },
        {
            "id": "SCN-18", "difficulty": "Zor",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Sayfa beyaz ekranda dönüp duruyor ve hata kodu çıktı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 28, "ram_usage_percent": 52, "disk_usage_percent": 50},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Tarayıcı", "detected_error_codes": ["ERR_NAME_NOT_RESOLVED"], "ocr_full_text_snippet": "ERR_NAME_NOT_RESOLVED DNS"}
        },
        {
            "id": "SCN-19", "difficulty": "Kolay",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "İnternet erişimi yok uyarısı alıyorum ve ping atamıyorum.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 15, "ram_usage_percent": 42, "disk_usage_percent": 49},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 1014, "source": "WLAN", "message_snippet": "DNS lookup failed"}]},
            "vision": {"visual_context": "Ağ Durumu", "detected_error_codes": [], "ocr_full_text_snippet": "İnternet bağlantısı yok DNS sunucusu yanıt vermiyor"}
        },
        {
            "id": "SCN-20", "difficulty": "Zor",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Dünden beri bilgisayardan hiçbir yere erişemiyorum.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 19, "ram_usage_percent": 45, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 1014, "source": "Microsoft-Windows-DNS-Client", "message_snippet": "DNS timeout"}]},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },
        {
            "id": "SCN-21", "difficulty": "Orta",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "VPN kapattıktan sonra tarayıcıda hiçbir adres çözümlenmiyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 21, "ram_usage_percent": 49, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 1014, "source": "DNS-Client", "message_snippet": "Name resolution failed"}]},
            "vision": {"visual_context": "Tarayıcı", "detected_error_codes": ["DNS_PROBE_FINISHED_NXDOMAIN"], "ocr_full_text_snippet": "DNS_PROBE_FINISHED_NXDOMAIN"}
        },
        {
            "id": "SCN-22", "difficulty": "Zor",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Ekranda üzgün surat simgesi çıktı ve devam edemiyorum.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 24, "ram_usage_percent": 47, "disk_usage_percent": 50},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Tarayıcı", "detected_error_codes": ["ERR_INTERNET_DISCONNECTED"], "ocr_full_text_snippet": "ERR_INTERNET_DISCONNECTED bağlantı kesildi"}
        },
        {
            "id": "SCN-23", "difficulty": "Orta",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Modem ışıkları yanıyor ama bilgisayarda ağ bağlantısı kesik.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 17, "ram_usage_percent": 44, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 1014, "source": "Tcpip", "message_snippet": "DNS timeout"}]},
            "vision": {"visual_context": "Ağ Hatası", "detected_error_codes": [], "ocr_full_text_snippet": "Bağlantı sorunu"}
        },
        {
            "id": "SCN-24", "difficulty": "Zor",
            "ground_truth": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
            "text": "Sistem arka planda sürekli uyarı üretiyor ama ne olduğunu göremiyorum.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 20, "ram_usage_percent": 46, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 1014, "source": "Microsoft-Windows-DNS-Client", "message_snippet": "Name resolution timed out"}]},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },

        # ======================================================================
        # 3. YÜKSEK BELLEK (RAM) / İŞLEMCİ DARBOĞAZI VE KAYNAK TÜKENMESİ - 12 SENARYO
        # ======================================================================
        {
            "id": "SCN-25", "difficulty": "Kolay",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "RAM ve CPU %100 oldu, bilgisayar aşırı yavaşladı ve kasıyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 96, "ram_usage_percent": 95, "disk_usage_percent": 60},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 2004, "source": "Resource-Exhaustion-Detector", "message_snippet": "Low virtual memory condition"}]},
            "vision": {"visual_context": "Görev Yöneticisi", "detected_error_codes": [], "ocr_full_text_snippet": "Görev Yöneticisi Bellek 98% CPU 100%"}
        },
        {
            "id": "SCN-26", "difficulty": "Kolay",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Bellek yetersiz uyarısı çıktı ve uygulamalar yanıt vermiyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 88, "ram_usage_percent": 94, "disk_usage_percent": 58},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 2004, "source": "Resource-Exhaustion", "message_snippet": "Memory exhausted"}]},
            "vision": {"visual_context": "Hata Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "Uygulama yanıt vermiyor Bellek yetersiz"}
        },
        {
            "id": "SCN-27", "difficulty": "Orta",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Sistem aşırı ağırlaştı, fare imleci bile kesik kesik hareket ediyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 92, "ram_usage_percent": 91, "disk_usage_percent": 55},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Görev Yöneticisi", "detected_error_codes": [], "ocr_full_text_snippet": "Task Manager CPU 100% Memory 95%"}
        },
        {
            "id": "SCN-28", "difficulty": "Orta",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Chrome'da çok sekme açınca bilgisayar dondu ve tepki vermiyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 75, "ram_usage_percent": 97, "disk_usage_percent": 60},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 2004, "source": "Resource-Exhaustion-Detector", "message_snippet": "chrome.exe consumed high memory"}]},
            "vision": {"visual_context": "Tarayıcı", "detected_error_codes": [], "ocr_full_text_snippet": "Out of Memory Bellek yetersiz"}
        },
        {
            "id": "SCN-29", "difficulty": "Zor",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Bilgisayarım tamamen kilitlendi, hiçbir şeye tıklayamıyorum.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 95, "ram_usage_percent": 96, "disk_usage_percent": 55},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 2004, "source": "Resource-Exhaustion-Detector", "message_snippet": "Low memory"}]},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },
        {
            "id": "SCN-30", "difficulty": "Zor",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Pencere grileşti ve program kapandı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 60, "ram_usage_percent": 70, "disk_usage_percent": 50},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Görev Yöneticisi", "detected_error_codes": [], "ocr_full_text_snippet": "Görev Yöneticisi Bellek 100% Yanıt vermiyor"}
        },
        {
            "id": "SCN-31", "difficulty": "Kolay",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "İşlemci kullanımı çok yüksek, bilgisayar geç açılıyor ve takılıyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 94, "ram_usage_percent": 82, "disk_usage_percent": 52},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 2004, "source": "Resource-Exhaustion", "message_snippet": "High CPU load"}]},
            "vision": {"visual_context": "Görev Yöneticisi", "detected_error_codes": [], "ocr_full_text_snippet": "CPU 100% Task Manager"}
        },
        {
            "id": "SCN-32", "difficulty": "Zor",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Kod derlerken sistem bir anda durdu ve kaldı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 93, "ram_usage_percent": 94, "disk_usage_percent": 55},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 2004, "source": "Resource-Exhaustion-Detector", "message_snippet": "Virtual memory exhausted"}]},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },
        {
            "id": "SCN-33", "difficulty": "Orta",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Arka planda bir uygulama sistemi çok yavaşlatıyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 90, "ram_usage_percent": 89, "disk_usage_percent": 50},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Görev Yöneticisi", "detected_error_codes": [], "ocr_full_text_snippet": "Görev Yöneticisi Bellek 95%"}
        },
        {
            "id": "SCN-34", "difficulty": "Zor",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Ekran görüntüsündeki gibi değerler tavan yaptı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 65, "ram_usage_percent": 75, "disk_usage_percent": 50},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Görev Yöneticisi", "detected_error_codes": [], "ocr_full_text_snippet": "Task Manager Memory 100% CPU 100%"}
        },
        {
            "id": "SCN-35", "difficulty": "Orta",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Uygulamalar arası geçiş yaparken bilgisayar donuyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 87, "ram_usage_percent": 92, "disk_usage_percent": 54},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 2004, "source": "Resource-Exhaustion", "message_snippet": "Memory pressure"}]},
            "vision": {"visual_context": "Hata Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "Yanıt vermiyor"}
        },
        {
            "id": "SCN-36", "difficulty": "Zor",
            "ground_truth": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
            "text": "Her şey çok ağır işliyor, klavye bile geç yazıyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 95, "ram_usage_percent": 91, "disk_usage_percent": 51},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },

        # ======================================================================
        # 4. WINDOWS LİSANS / AKTİVASYON SERVİSİ HATASI - 12 SENARYO
        # ======================================================================
        {
            "id": "SCN-37", "difficulty": "Kolay",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Windows etkinleştirme uyarısı çıktı ve 0x8007007B lisans hatası veriyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 15, "ram_usage_percent": 45, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "Software Protection Platform Service", "message_snippet": "0x8007007B TimerEvent"}]},
            "vision": {"visual_context": "Uyarı Penceresi", "detected_error_codes": ["0x8007007B"], "ocr_full_text_snippet": "Hata kodu: 0x8007007B Windows etkinleştirme"}
        },
        {
            "id": "SCN-38", "difficulty": "Kolay",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Lisans süresi doluyor uyarısı alıyorum, aktivasyon başarısız oluyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 20, "ram_usage_percent": 48, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "SPP", "message_snippet": "Activation failed 0x8007007B"}]},
            "vision": {"visual_context": "Uyarı Penceresi", "detected_error_codes": ["0xC004F074"], "ocr_full_text_snippet": "0xC004F074 lisans sunucusuna ulaşılamadı"}
        },
        {
            "id": "SCN-39", "difficulty": "Orta",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Office ve Windows uygulamaları açılırken hata kodu gösteriyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 25, "ram_usage_percent": 50, "disk_usage_percent": 52},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "Software Protection Platform Service", "message_snippet": "0x8007007B"}]},
            "vision": {"visual_context": "Uyarı Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "Ürün etkinleştirme başarısız lisans"}
        },
        {
            "id": "SCN-40", "difficulty": "Orta",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Güncelleme sonrası Windows ayarlarında kırmızı uyarı çıktı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 22, "ram_usage_percent": 46, "disk_usage_percent": 51},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "SPP", "message_snippet": "0x8007007B"}]},
            "vision": {"visual_context": "Ayarlar Ekranı", "detected_error_codes": ["0x8007007B"], "ocr_full_text_snippet": "0x8007007B activation"}
        },
        {
            "id": "SCN-41", "difficulty": "Zor",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Ekranda sürekli bir uyarı penceresi belirip duruyor, ne olduğunu anlamadım.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 15, "ram_usage_percent": 45, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "Software Protection Platform Service", "message_snippet": "0x8007007B TimerEvent"}]},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },
        {
            "id": "SCN-42", "difficulty": "Zor",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Ayarlar kısmında kırmızı bir yazı çıktı ve işlem yapılamıyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 18, "ram_usage_percent": 42, "disk_usage_percent": 48},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Ayarlar Ekranı", "detected_error_codes": ["0x8007007B"], "ocr_full_text_snippet": "Windows etkinleştirilemedi 0x8007007B lisans"}
        },
        {
            "id": "SCN-43", "difficulty": "Zor",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Sağ alt köşede şeffaf bir yazı belirdi ve gitmiyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 14, "ram_usage_percent": 40, "disk_usage_percent": 49},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "Software Protection", "message_snippet": "License check failed"}]},
            "vision": {"visual_context": "Masaüstü", "detected_error_codes": [], "ocr_full_text_snippet": "Windows'u Etkinleştir Ayarlar'a gidin"}
        },
        {
            "id": "SCN-44", "difficulty": "Orta",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Sistem koruma servisi durmuş gibi görünüyor ve uyarı veriyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 19, "ram_usage_percent": 44, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "Software Protection Platform Service", "message_snippet": "0x8007007B"}]},
            "vision": {"visual_context": "Uyarı Penceresi", "detected_error_codes": ["0x8007007B"], "ocr_full_text_snippet": "0x8007007B"}
        },
        {
            "id": "SCN-45", "difficulty": "Zor",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Bilgisayar açıldığında bir kutucuk çıkıyor, ekran görüntüsünü attım.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 16, "ram_usage_percent": 43, "disk_usage_percent": 50},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Uyarı Penceresi", "detected_error_codes": ["0xC004F074"], "ocr_full_text_snippet": "Hata 0xC004F074 etkinleştir"}
        },
        {
            "id": "SCN-46", "difficulty": "Kolay",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Windows anahtarı doğrulanamadı hatası veriyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 17, "ram_usage_percent": 45, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "SPP", "message_snippet": "0x8007007B"}]},
            "vision": {"visual_context": "Ayarlar Ekranı", "detected_error_codes": ["0x8007007B"], "ocr_full_text_snippet": "0x8007007B lisans"}
        },
        {
            "id": "SCN-47", "difficulty": "Zor",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Her 15 dakikada bir arka planda bir servis hata kaydediyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 15, "ram_usage_percent": 44, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "Software Protection Platform Service", "message_snippet": "0x8007007B TimerEvent"}]},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },
        {
            "id": "SCN-48", "difficulty": "Orta",
            "ground_truth": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
            "text": "Kişiselleştirme ayarları kilitlendi ve uyarı veriyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 18, "ram_usage_percent": 45, "disk_usage_percent": 50},
                          "recent_event_logs": [{"level": "WARNING", "event_id": 8233, "source": "Software Protection", "message_snippet": "Activation required"}]},
            "vision": {"visual_context": "Ayarlar Ekranı", "detected_error_codes": [], "ocr_full_text_snippet": "Windows etkinleştirme gerekli"}
        },

        # ======================================================================
        # 5. DİSK G/Ç (I/O) DARBOĞAZI VEYA DEPOLAMA ALANI YETERSİZLİĞİ - 12 SENARYO
        # ======================================================================
        {
            "id": "SCN-49", "difficulty": "Kolay",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "C diskinde depolama alanı yetersiz uyarısı alıyorum ve dosyalar kaydedilmiyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 30, "ram_usage_percent": 52, "disk_usage_percent": 98},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 51, "source": "disk", "message_snippet": "Disk write error"}]},
            "vision": {"visual_context": "Uyarı Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "C sürücüsünde depolama alanı yetersiz"}
        },
        {
            "id": "SCN-50", "difficulty": "Kolay",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "SSD okuma hatası veriyor ve KERNEL_DATA_INPAGE_ERROR mavi ekranı çıktı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 35, "ram_usage_percent": 55, "disk_usage_percent": 96},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 51, "source": "disk", "message_snippet": "Error detected on Harddisk0 during paging"}]},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["KERNEL_DATA_INPAGE_ERROR", "0x0000007A"], "ocr_full_text_snippet": "Stop code: KERNEL_DATA_INPAGE_ERROR 0x0000007A"}
        },
        {
            "id": "SCN-51", "difficulty": "Orta",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "Büyük dosya kopyalarken sistem kilitlendi ve yer kalmadı dedi.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 28, "ram_usage_percent": 50, "disk_usage_percent": 99},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 153, "source": "disk", "message_snippet": "IO operation retried"}]},
            "vision": {"visual_context": "Uyarı Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "Alan yetersiz"}
        },
        {
            "id": "SCN-52", "difficulty": "Orta",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "Dosyalar açılmıyor ve NTFS dosya sistemi hatası veriyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 25, "ram_usage_percent": 48, "disk_usage_percent": 95},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 51, "source": "ntfs", "message_snippet": "NTFS file system error"}]},
            "vision": {"visual_context": "Hata Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "Disk okuma hatası"}
        },
        {
            "id": "SCN-53", "difficulty": "Zor",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "Bilgisayar açılırken mavi ekran verdi ve yeniden başladı.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 35, "ram_usage_percent": 55, "disk_usage_percent": 96},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 51, "source": "disk", "message_snippet": "Error detected on Harddisk0"}]},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["KERNEL_DATA_INPAGE_ERROR", "0x0000007A"], "ocr_full_text_snippet": "KERNEL_DATA_INPAGE_ERROR 0x0000007A"}
        },
        {
            "id": "SCN-54", "difficulty": "Zor",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "Kurulum yaparken hata kodu verdi ve işlem iptal oldu.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 26, "ram_usage_percent": 49, "disk_usage_percent": 97},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 7, "source": "disk", "message_snippet": "Bad block on device"}]},
            "vision": {"visual_context": "Genel", "detected_error_codes": [], "ocr_full_text_snippet": ""}
        },
        {
            "id": "SCN-55", "difficulty": "Zor",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "Mavi ekran hatası aldım, fotoğrafını çektim.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 32, "ram_usage_percent": 54, "disk_usage_percent": 80},
                          "recent_event_logs": []},
            "vision": {"visual_context": "BSOD", "detected_error_codes": ["KERNEL_DATA_INPAGE_ERROR", "0x0000007A"], "ocr_full_text_snippet": "Stop code: KERNEL_DATA_INPAGE_ERROR 0x0000007A"}
        },
        {
            "id": "SCN-56", "difficulty": "Orta",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "Harddisk çok ses çıkarıyor ve klasörler açılmıyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 24, "ram_usage_percent": 47, "disk_usage_percent": 93},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 7, "source": "disk", "message_snippet": "Bad sector"}]},
            "vision": {"visual_context": "Hata Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "Disk G/Ç hatası"}
        },
        {
            "id": "SCN-57", "difficulty": "Zor",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "İndirme işlemi sürekli başarısız oluyor ve sistem donuyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 28, "ram_usage_percent": 50, "disk_usage_percent": 98},
                          "recent_event_logs": []},
            "vision": {"visual_context": "Uyarı Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "Depolama alanı yetersiz"}
        },
        {
            "id": "SCN-58", "difficulty": "Kolay",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "SSD dolduğu için bilgisayar güncelleme yapamıyor.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 25, "ram_usage_percent": 48, "disk_usage_percent": 97},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 51, "source": "disk", "message_snippet": "Disk full"}]},
            "vision": {"visual_context": "Ayarlar Ekranı", "detected_error_codes": [], "ocr_full_text_snippet": "Yetersiz alan"}
        },
        {
            "id": "SCN-59", "difficulty": "Zor",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "Görev yöneticisinde bir değer sürekli %100'de takılı kalmış.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 20, "ram_usage_percent": 45, "disk_usage_percent": 94},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 153, "source": "disk", "message_snippet": "IO timeout"}]},
            "vision": {"visual_context": "Görev Yöneticisi", "detected_error_codes": [], "ocr_full_text_snippet": "Disk %100"}
        },
        {
            "id": "SCN-60", "difficulty": "Orta",
            "ground_truth": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
            "text": "Proje dosyasını kaydederken disk hatası aldım.",
            "telemetry": {"hardware_metrics": {"cpu_usage_percent": 27, "ram_usage_percent": 50, "disk_usage_percent": 96},
                          "recent_event_logs": [{"level": "ERROR", "event_id": 51, "source": "disk", "message_snippet": "Write error"}]},
            "vision": {"visual_context": "Hata Penceresi", "detected_error_codes": [], "ocr_full_text_snippet": "Dosya kaydedilemedi disk hatası"}
        }
    ]
    return scenarios


def run_ablation_experiment():
    nlp_engine = UserComplaintNLPExtractor()
    fusion_engine = MultimodalEvidenceFusionEngine()
    dataset = build_60_benchmark_dataset()

    modes = ["nlp_only", "nlp_system", "multimodal"]
    summary_rows = []
    difficulty_rows = []

    for mode in modes:
        correct_top1 = 0
        correct_top3 = 0
        confidences = []
        evidence_counts = []

        diff_stats = {
            "Kolay": {"total": 0, "correct": 0},
            "Orta": {"total": 0, "correct": 0},
            "Zor": {"total": 0, "correct": 0}
        }

        for item in dataset:
            nlp_res = nlp_engine.analyze_complaint(item["text"])
            report = fusion_engine.diagnose(
                nlp_data=nlp_res,
                telemetry_data=item["telemetry"],
                vision_data=item["vision"],
                mode=mode
            )

            pred_top1 = report["primary_diagnosis"]
            top3_list = [pred_top1] + [alt["diagnosis"] for alt in report["alternative_hypotheses"]]
            is_correct = (report["confidence_percent"] > 0 and pred_top1 == item["ground_truth"])

            diff = item["difficulty"]
            diff_stats[diff]["total"] += 1
            if is_correct:
                correct_top1 += 1
                diff_stats[diff]["correct"] += 1

            if report["confidence_percent"] > 0 and item["ground_truth"] in top3_list:
                correct_top3 += 1

            confidences.append(report["confidence_percent"])
            evidence_counts.append(len(report["supporting_evidences"]))

        n = len(dataset)
        mode_label = {
            "nlp_only": "1. NLP-Only (Sadece Metin)",
            "nlp_system": "2. NLP + Sistem Verileri",
            "multimodal": "3. Tam Multimodal (Önerilen)"
        }[mode]

        summary_rows.append({
            "Model Yaklaşımı": mode_label,
            "Senaryo Sayısı": n,
            "Top-1 Doğruluk (%)": round((correct_top1 / n) * 100, 1),
            "Top-3 Doğruluk (%)": round((correct_top3 / n) * 100, 1),
            "Ortalama Güven (%)": round(sum(confidences) / n, 1),
            "Ort. Kanıt Sayısı": round(sum(evidence_counts) / n, 2)
        })

        difficulty_rows.append({
            "Model Yaklaşımı": mode_label,
            "Kolay Senaryo Doğruluğu (%)": round((diff_stats["Kolay"]["correct"] / diff_stats["Kolay"]["total"]) * 100, 1),
            "Orta Senaryo Doğruluğu (%)": round((diff_stats["Orta"]["correct"] / diff_stats["Orta"]["total"]) * 100, 1),
            "Zor (Belirsiz) Senaryo Doğruluğu (%)": round((diff_stats["Zor"]["correct"] / diff_stats["Zor"]["total"]) * 100, 1)
        })

    df_results = pd.DataFrame(summary_rows)
    df_diff = pd.DataFrame(difficulty_rows)

    df_results.to_csv("experiment_results.csv", index=False, encoding="utf-8-sig")
    df_diff.to_csv("difficulty_breakdown.csv", index=False, encoding="utf-8-sig")

    print("\n=== 1. GENEL ABLATION STUDY SONUÇLARI (60 SENARYO) ===")
    print(df_results.to_string(index=False))
    print("\n=== 2. ZORLUK SEVİYESİNE GÖRE BAŞARI KIRILIMI ===")
    print(df_diff.to_string(index=False))
    print("\nSonuçlar 'experiment_results.csv' ve 'difficulty_breakdown.csv' dosyalarına kaydedildi.")


if __name__ == "__main__":
    run_ablation_experiment()
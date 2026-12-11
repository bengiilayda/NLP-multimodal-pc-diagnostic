import json


class MultimodalEvidenceFusionEngine:
    """
    Kullanıcı metni (NLP), Sistem Telemetrisi (Event Log + Donanım) ve
    Ekran Görüntüsü (OCR/Görsel) kanıtlarını ortak bir yapıda birleştirir.
    Ablation Study için 3 modu destekler: 'nlp_only', 'nlp_system', 'multimodal'.
    """

    def __init__(self):
        # Bilgi Tabanı (Teşhis Hipotezleri ve Kanıt Kuralları)
        self.knowledge_base = [
            {
                "diagnosis": "GPU Sürücü Çökmesi / Grafik Zaman Aşımı (TDR Hatası)",
                "category": "Donanım / Sürücü Hatası",
                "nlp_signals": ["ekran kartı", "gpu", "oyun", "dondu", "mavi ekran", "bsod", "fan", "siyah ekran"],
                "system_signals": ["nvlddmkm", "amdkmdag", "dxgkrnl", "4101", "display", "video_tdr", "41"],
                "vision_signals": ["video_tdr_failure", "nvlddmkm", "0x00000116", "0x0000007e", "dxgkrnl", "mavi ekran"],
                "solution_steps": [
                    "DDU (Display Driver Uninstaller) ile mevcut ekran kartı sürücüsünü Güvenli Modda tamamen kaldırın.",
                    "NVIDIA veya AMD resmi sitesinden en güncel WHQL onaylı sürücüyü temiz kurulum ile yükleyin.",
                    "Windows Güç Seçenekleri altından 'Yüksek Performans' modunu seçip PCI Express bağlantı güç yönetimini kapatın."
                ]
            },
            {
                "diagnosis": "DNS Çözümleme ve Ağ Bağlantı Zaman Aşımı",
                "category": "Ağ ve Bağlantı Sorunu",
                "nlp_signals": ["internet", "wifi", "wi-fi", "dns", "sayfa açılmıyor", "yüklenmiyor", "kopuyor", "chrome"],
                "system_signals": ["1014", "dns-client", "netbt", "dhcp", "wlan", "tcpip"],
                "vision_signals": ["err_name_not_resolved", "dns_probe", "err_internet_disconnected", "bağlantı", "dns"],
                "solution_steps": [
                    "Komut İstemi'ni (CMD) yönetici olarak açıp sırasıyla `ipconfig /flushdns` ve `netsh winsock reset` komutlarını çalıştırın.",
                    "Ağ bağdaştırıcısı IPv4 ayarlarından DNS sunucusunu manuel olarak Cloudflare (1.1.1.1) veya Google (8.8.8.8) yapın.",
                    "Modemi yeniden başlatın ve ağ kartı sürücüsünü güncelleyin."
                ]
            },
            {
                "diagnosis": "Yüksek Bellek (RAM) / İşlemci Darboğazı ve Kaynak Tükenmesi",
                "category": "Performans ve Bellek Darboğazı",
                "nlp_signals": ["yavaş", "kasıyor", "donuyor", "takılıyor", "ram", "cpu", "yanıt vermiyor", "geç açılıyor"],
                "system_signals": ["resource-exhaustion", "2004", "memory", "high_cpu", "high_ram"],
                "vision_signals": ["100%", "görev yöneticisi", "task manager", "bellek", "memory", "yanıt vermiyor"],
                "solution_steps": [
                    "Görev Yöneticisi üzerinden en çok RAM/CPU tüketen arka plan uygulamalarını sonlandırın.",
                    "Başlangıç (Startup) sekmesinden gereksiz programların otomatik açılmasını devre dışı bırakın.",
                    "Sanal bellek (Pagefile) boyutunu sistem yönetimli olarak yapılandırın."
                ]
            },
            {
                "diagnosis": "Windows Lisans / Sistem Aktivasyon ve Koruma Servisi Hatası",
                "category": "Yazılım / Sistem Servisi Hatası",
                "nlp_signals": ["lisans", "etkinleştirme", "windows", "uyarı", "hata kodu", "office"],
                "system_signals": ["8233", "0x8007007b", "software protection", "spp", "activation"],
                "vision_signals": ["0x8007007b", "0xc004f074", "etkinleştir", "activation", "lisans"],
                "solution_steps": [
                    "Komut İstemi'ni yönetici olarak çalıştırıp `slmgr /ato` komutuyla Windows etkinleştirme servisini tetikleyin.",
                    "Hizmetler (services.msc) üzerinden 'Software Protection' servisinin çalıştığından emin olun.",
                    "Kurumsal KMS veya dijital lisans anahtarınızın geçerliliğini doğrulayın."
                ]
            },
            {
                "diagnosis": "Disk G/Ç (I/O) Darboğazı veya Depolama Alanı Yetersizliği",
                "category": "Depolama ve Disk Sorunu",
                "nlp_signals": ["disk", "depolama", "yer kalmadı", "ssd", "hdd", "dosya", "okuma"],
                "system_signals": ["disk", "ntfs", "7", "51", "153", "high_disk"],
                "vision_signals": ["disk", "0x0000007a", "kernel_data_inpage_error", "depolama", "alan yetersiz"],
                "solution_steps": [
                    "C: sürücüsünde en az %15-20 boş alan kalacak şekilde gereksiz geçici dosyaları (Disk Temizleme) silin.",
                    "Yönetici CMD ekranında `chkdsk C: /f /r` komutu ile dosya sistemi hatalarını tarayın.",
                    "CrystalDiskInfo benzeri bir araçla SSD/HDD sağlık (SMART) durumunu kontrol edin."
                ]
            }
        ]

    def _collect_evidence_items(self, nlp_data: dict, telemetry_data: dict, vision_data: dict, mode: str) -> list:
        """Seçilen deney moduna göre aktif modalitelerden ham kanıt listesi oluşturur."""
        evidences = []

        # 1. NLP Kanıtları (Tüm modlarda aktif)
        if nlp_data:
            raw_text = nlp_data.get("raw_text", "").lower()
            entities = nlp_data.get("technical_entities", [])
            symptoms = nlp_data.get("symptoms", [])
            evidences.append({
                "modality": "NLP (Kullanıcı Metni)",
                "weight": 0.30,
                "content": f"{raw_text} {' '.join(entities)} {' '.join(symptoms)}".lower(),
                "display_text": f"Belirtiler: {', '.join(symptoms)} | Varlıklar: {', '.join(entities)}"
            })

        # 2. Sistem Telemetri Kanıtları ('nlp_system' ve 'multimodal' modlarında aktif)
        if mode in ("nlp_system", "multimodal") and telemetry_data:
            hw = telemetry_data.get("hardware_metrics", {})
            logs = telemetry_data.get("recent_event_logs", [])

            # Donanım eşik kontrolleri
            hw_flags = []
            if hw.get("cpu_usage_percent", 0) > 85:
                hw_flags.append("high_cpu")
                evidences.append({
                    "modality": "Sistem Telemetrisi (Donanım)",
                    "weight": 0.35,
                    "content": "high_cpu",
                    "display_text": f"Yüksek CPU Kullanımı tespit edildi: %{hw.get('cpu_usage_percent')}"
                })
            if hw.get("ram_usage_percent", 0) > 85:
                hw_flags.append("high_ram")
                evidences.append({
                    "modality": "Sistem Telemetrisi (Donanım)",
                    "weight": 0.35,
                    "content": "high_ram",
                    "display_text": f"Yüksek RAM Kullanımı tespit edildi: %{hw.get('ram_usage_percent')}"
                })
            if hw.get("disk_usage_percent", 0) > 90:
                hw_flags.append("high_disk")
                evidences.append({
                    "modality": "Sistem Telemetrisi (Donanım)",
                    "weight": 0.35,
                    "content": "high_disk",
                    "display_text": f"Kritik Disk Doluluğu tespit edildi: %{hw.get('disk_usage_percent')}"
                })

            # Windows Event Log kayıtları
            for log in logs:
                if "event_id" in log:
                    log_str = f"{log.get('event_id')} {log.get('source', '')} {log.get('message_snippet', '')}".lower()
                    evidences.append({
                        "modality": "Sistem Telemetrisi (Event Log)",
                        "weight": 0.35,
                        "content": log_str,
                        "display_text": f"[{log.get('level')}] Event ID {log.get('event_id')} ({log.get('source')}): {log.get('message_snippet', '')[:90]}..."
                    })

        # 3. Görsel Kanıtlar (Yalnızca 'multimodal' modunda aktif)
        if mode == "multimodal" and vision_data and "error" not in vision_data:
            codes = vision_data.get("detected_error_codes", [])
            ocr_text = vision_data.get("ocr_full_text_snippet", "")
            vis_ctx = vision_data.get("visual_context", "")
            combined_vis = f"{' '.join(codes)} {ocr_text} {vis_ctx}".lower()

            evidences.append({
                "modality": "Görsel Analiz (OCR + VLM)",
                "weight": 0.35,
                "content": combined_vis,
                "display_text": f"{vis_ctx} | Tespit Edilen Kodlar: {', '.join(codes) if codes else 'Yok'}"
            })

        return evidences

    def diagnose(self, nlp_data: dict, telemetry_data: dict = None, vision_data: dict = None, mode: str = "multimodal") -> dict:
        """
        Kanıtları birleştirir, hipotezleri puanlar ve açıklanabilir (XAI) teşhis raporu üretir.
        """
        evidences = self._collect_evidence_items(nlp_data, telemetry_data, vision_data, mode)
        hypothesis_results = []

        for rule in self.knowledge_base:
            score = 0.0
            matched_evidences = []
            modality_contributions = {
                "NLP (Kullanıcı Metni)": 0.0,
                "Sistem Telemetrisi": 0.0,
                "Görsel Analiz (OCR + VLM)": 0.0
            }

            for ev in evidences:
                mod = ev["modality"]
                content = ev["content"]

                if mod.startswith("NLP"):
                    hits = [sig for sig in rule["nlp_signals"] if sig in content]
                    if hits:
                        pts = min(0.30, len(hits) * 0.10)
                        score += pts
                        modality_contributions["NLP (Kullanıcı Metni)"] += pts
                        matched_evidences.append({
                            "source": mod,
                            "matched_signals": hits,
                            "detail": ev["display_text"]
                        })

                elif mod.startswith("Sistem Telemetrisi"):
                    hits = [sig for sig in rule["system_signals"] if sig in content]
                    if hits:
                        pts = min(0.35, len(hits) * 0.18)
                        score += pts
                        modality_contributions["Sistem Telemetrisi"] += pts
                        matched_evidences.append({
                            "source": mod,
                            "matched_signals": hits,
                            "detail": ev["display_text"]
                        })

                elif mod.startswith("Görsel Analiz"):
                    hits = [sig for sig in rule["vision_signals"] if sig in content]
                    if hits:
                        pts = min(0.35, len(hits) * 0.18)
                        score += pts
                        modality_contributions["Görsel Analiz (OCR + VLM)"] += pts
                        matched_evidences.append({
                            "source": mod,
                            "matched_signals": hits,
                            "detail": ev["display_text"]
                        })

            # Olasılığı normalize et (0 - %98 aralığı)
            confidence_pct = min(98.0, round(score * 100, 1))

            # Modalite katkı yüzdelerini hesapla
            total_contrib = sum(modality_contributions.values())
            if total_contrib > 0:
                contrib_pct = {k: round((v / total_contrib) * 100, 1) for k, v in modality_contributions.items()}
            else:
                contrib_pct = {k: 0.0 for k in modality_contributions}

            hypothesis_results.append({
                "diagnosis": rule["diagnosis"],
                "category": rule["category"],
                "confidence_percent": confidence_pct,
                "matched_evidences": matched_evidences,
                "modality_contributions": contrib_pct,
                "solution_steps": rule["solution_steps"]
            })

        # En yüksek güven skoruna göre sırala
        hypothesis_results.sort(key=lambda x: x["confidence_percent"], reverse=True)
        top_result = hypothesis_results[0]

        return {
            "evaluation_mode": mode,
            "primary_diagnosis": top_result["diagnosis"],
            "category": top_result["category"],
            "confidence_percent": top_result["confidence_percent"],
            "modality_contributions": top_result["modality_contributions"],
            "supporting_evidences": top_result["matched_evidences"],
            "recommended_solutions": top_result["solution_steps"],
            "alternative_hypotheses": [
                {"diagnosis": h["diagnosis"], "confidence_percent": h["confidence_percent"]}
                for h in hypothesis_results[1:3]
            ]
        }


if __name__ == "__main__":
    # Hızlı Uçtan Uca Test (3 Modun Karşılaştırması)
    sample_nlp = {
        "raw_text": "Oyun oynarken ekran aniden dondu, fanlar hızlandı ve mavi ekran verdi.",
        "technical_entities": ["oyun", "ekran"],
        "symptoms": ["dondu", "mavi ekran"]
    }
    sample_telemetry = {
        "hardware_metrics": {"cpu_usage_percent": 72, "ram_usage_percent": 68, "disk_usage_percent": 55},
        "recent_event_logs": [
            {"level": "ERROR", "event_id": 4101, "source": "Display", "message_snippet": "Display driver nvlddmkm stopped responding and has successfully recovered."}
        ]
    }
    sample_vision = {
        "visual_context": "Mavi Ekran (BSOD - Kritik Çekirdek Çökmesi)",
        "detected_error_codes": ["VIDEO_TDR_FAILURE", "nvlddmkm.sys"],
        "ocr_full_text_snippet": "Stop code: VIDEO_TDR_FAILURE What failed: nvlddmkm.sys"
    }

    engine = MultimodalEvidenceFusionEngine()
    for m in ["nlp_only", "nlp_system", "multimodal"]:
        res = engine.diagnose(sample_nlp, sample_telemetry, sample_vision, mode=m)
        print(f"\n--- MOD: {m.upper()} ---")
        print(f"Teşhis: {res['primary_diagnosis']} (Güven: %{res['confidence_percent']})")
        print(f"Modalite Katkıları: {res['modality_contributions']}")
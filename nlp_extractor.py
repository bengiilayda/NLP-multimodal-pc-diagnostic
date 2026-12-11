import json
import re


class UserComplaintNLPExtractor:
    """
    Kullanıcının doğal dildeki şikayetinden yapılandırılmış teknik kanıtlar çıkarır:
    - Problem Kategorisi (Ağ, Donanım/Sıcaklık, Yazılım/Çökme, Performans/RAM, Depolama)
    - Etkilenen Teknik Varlıklar (Uygulamalar, donanımlar, servisler)
    - Semptomlar (Donma, mavi ekran, yavaşlama, bağlanamama vb.)
    - Zaman İfadesi (Az önce, dünden beri, oyun oynarken vb.)
    - Olası Neden-Sonuç İlişkisi
    """

    def __init__(self):
        self.category_keywords = {
            "Ağ ve Bağlantı Sorunu": [
                "internet", "wifi", "wi-fi", "bağlantı", "dns", "sayfa açılmıyor",
                "yüklenmiyor", "ping", "kopuyor", "ağ", "modem", "ip"
            ],
            "Donanım / Termal / Güç Sorunu": [
                "fan", "ısınma", "sıcak", "kapanıyor", "ekran kartı", "gpu",
                "şarj", "batarya", "ses", "gürültü", "mavi ekran", "bsod"
            ],
            "Performans ve Bellek (RAM/CPU) Darboğazı": [
                "yavaş", "kasıyor", "donuyor", "takılıyor", "ram", "cpu",
                "işlemci", "bellek", "yanıt vermiyor", "geç açılıyor"
            ],
            "Yazılım / Sürücü / Sistem Hatası": [
                "hata kodu", "dll", "uygulama", "çöktü", "açılmıyor",
                "güncelleme", "windows", "sürücü", "driver", "lisans", "etkinleştirme"
            ],
            "Depolama ve Disk Sorunu": [
                "disk", "depolama", "yer kalmadı", "ssd", "hdd", "dosya", "okuma"
            ]
        }

        self.entity_patterns = [
            "chrome", "valorant", "oyun", "ekran kartı", "gpu", "cpu", "işlemci",
            "ram", "bellek", "disk", "ssd", "wifi", "wi-fi", "windows", "tarayıcı",
            "fan", "ekran", "ses", "klavye", "mouse", "uygulama", "office", "word"
        ]

        self.symptom_patterns = [
            "dondu", "donuyor", "kasıyor", "yavaşladı", "yavaş", "kapanıyor",
            "kapandı", "açılmıyor", "yüklenmiyor", "mavi ekran", "hata veriyor",
            "çöktü", "yanıt vermiyor", "çok hızlı dönüyor", "ısınıyor", "kopuyor"
        ]

        self.time_patterns = [
            r"az önce", r"demin", r"bugün", r"dünden beri", r"dün", r"son günlerde",
            r"oyun oynarken", r"güncellemeden sonra", r"açılırken", r"birkaç saattir",
            r"her zaman", r"sürekli"
        ]

    def extract_entities(self, text: str) -> list:
        text_lower = text.lower()
        found = [ent for ent in self.entity_patterns if ent in text_lower]
        return list(set(found)) if found else ["Belirtilmemiş Sistem Bileşeni"]

    def extract_symptoms(self, text: str) -> list:
        text_lower = text.lower()
        found = [sym for sym in self.symptom_patterns if sym in text_lower]
        return list(set(found)) if found else ["Genel Sistem Anomalisi"]

    def extract_time_context(self, text: str) -> list:
        text_lower = text.lower()
        found = []
        for pattern in self.time_patterns:
            matches = re.findall(pattern, text_lower)
            found.extend(matches)
        return list(set(found)) if found else ["Anlık / Zaman belirtilmemiş"]

    def classify_problem_type(self, text: str) -> list:
        text_lower = text.lower()
        scores = {}
        for category, keywords in self.category_keywords.items():
            match_count = sum(1 for kw in keywords if kw in text_lower)
            if match_count > 0:
                scores[category] = match_count

        if not scores:
            return [{"category": "Genel / Sınıflandırılamayan Problem", "confidence": 0.30}]

        total_matches = sum(scores.values())
        ranked = [
            {
                "category": cat,
                "confidence": round(count / total_matches, 2)
            }
            for cat, count in sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ]
        return ranked

    def extract_causal_relation(self, text: str) -> str:
        """Cümledeki 'oynarken', 'sonra', 'için', 'yüzünden' gibi neden-sonuç ipuçlarını yakalar."""
        causal_markers = ["sonra", "oynarken", "açınca", "yüzünden", "nedeniyle", "olunca"]
        for marker in causal_markers:
            if marker in text.lower():
                return f"Tetikleyici bağlam tespit edildi ('{marker}'): Kullanıcının belirttiği eylem/durum hatayı tetiklemiş olabilir."
        return "Doğrudan tetikleyici eylem belirtilmemiş; sistem logları ile korelasyon kurulmalı."

    def analyze_complaint(self, user_text: str) -> dict:
        """Kullanıcı şikayetini analiz edip yapılandırılmış NLP kanıt paketine dönüştürür."""
        return {
            "raw_text": user_text,
            "predicted_categories": self.classify_problem_type(user_text),
            "technical_entities": self.extract_entities(user_text),
            "symptoms": self.extract_symptoms(user_text),
            "temporal_context": self.extract_time_context(user_text),
            "causal_inference": self.extract_causal_relation(user_text)
        }


if __name__ == "__main__":
    extractor = UserComplaintNLPExtractor()
    sample_text = "Dünden beri Google Chrome'da sayfalar yüklenmiyor, internet var görünüyor ama tarayıcı çok yavaşladı ve yanıt vermiyor."
    result = extractor.analyze_complaint(sample_text)
    print(json.dumps(result, indent=2, ensure_ascii=False))
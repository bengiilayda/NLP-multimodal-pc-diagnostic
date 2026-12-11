import os
import re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False


class ScreenshotVisionAnalyzer:
    """
    Ekran görüntüsünden OCR ile hata kodlarını ve kritik metinleri çıkarır,
    kanıt bölgelerini görsel üzerinde kutucuk (bounding box) içine alır ve
    görsel bağlamı sınıflandırır.
    """

    def __init__(self):
        self.reader = easyocr.Reader(['en', 'tr'], gpu=False) if EASYOCR_AVAILABLE else None
        self.error_code_patterns = [
            r"0x[0-9a-fA-F]{6,8}",                 # Hex hata kodları (0x0000007E, 0x8007007B)
            r"[A-Z0-9_]{5,}_[A-Z0-9_]{3,}",        # BSOD Stop kodları (VIDEO_TDR_FAILURE, KERNEL_DATA_INPAGE_ERROR)
            r"\b[a-zA-Z0-9_-]+\.(?:sys|dll|exe)\b" # Hatalı sistem dosyaları (nvlddmkm.sys, dxgkrnl.sys)
        ]

    def _classify_visual_context(self, full_text: str) -> str:
        text_lower = full_text.lower()
        if any(k in text_lower for k in ["stop code", "your pc ran into a problem", "kişisel bilgisayarınız bir sorunla karşılaştı", "bsod"]):
            return "Mavi Ekran (BSOD - Kritik Çekirdek Çökmesi)"
        if any(k in text_lower for k in ["task manager", "görev yöneticisi", "cpu", "memory", "bellek", "disk"]):
            return "Görev Yöneticisi / Kaynak Kullanım Ekranı"
        if any(k in text_lower for k in ["device manager", "aygıt yöneticisi", "driver", "sürücü"]):
            return "Aygıt Yöneticisi / Donanım Sürücü Durumu"
        if any(k in text_lower for k in ["dns", "internet", "network", "ağ", "bağlantı", "err_"]):
            return "Tarayıcı veya Ağ Bağlantı Hatası Penceresi"
        if any(k in text_lower for k in ["error", "hata", "failed", "başarısız", "exception", "0x"]):
            return "Uygulama / Sistem Hata İletişim Kutusu"
        return "Genel Ekran Görüntüsü"

    def _extract_technical_codes(self, text: str) -> list:
        found_codes = []
        for pattern in self.error_code_patterns:
            matches = re.findall(pattern, text)
            found_codes.extend(matches)
        return list(set(found_codes))

    def analyze_image(self, image_path: str, output_annotated_path: str = "annotated_evidence.png") -> dict:
        """Görseli analiz eder, kanıt kutucuklarını çizer ve yapılandırılmış JSON döner."""
        if not os.path.exists(image_path):
            return {"error": f"Görsel bulunamadı: {image_path}"}

        if not EASYOCR_AVAILABLE or self.reader is None:
            return {"error": "easyocr kütüphanesi yüklü değil."}

        # Görseli OpenCV ile oku
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Görsel okunamadı, geçerli bir resim dosyası seçin."}

        results = self.reader.readtext(img)

        extracted_lines = []
        evidence_boxes = []
        annotated_img = img.copy()

        for (bbox, text, conf) in results:
            if conf < 0.35:
                continue

            extracted_lines.append(text)
            codes_in_line = self._extract_technical_codes(text)
            is_critical = len(codes_in_line) > 0 or any(
                kw in text.lower() for kw in ["error", "hata", "failed", "stop code", "critical", "uyarı", "warning", "err_"]
            )

            # Koordinatları tam sayıya çevir
            top_left = (int(bbox[0][0]), int(bbox[0][1]))
            bottom_right = (int(bbox[2][0]), int(bbox[2][1]))

            if is_critical:
                # Kritik kanıtları kırmızı kalın çerçeve ile işaretle
                cv2.rectangle(annotated_img, top_left, bottom_right, (0, 0, 255), 3)
                evidence_boxes.append({
                    "detected_text": text,
                    "confidence": round(float(conf), 2),
                    "matched_codes": codes_in_line,
                    "severity": "CRITICAL_EVIDENCE"
                })
            else:
                # Normal metinleri ince yeşil çerçeve ile işaretle
                cv2.rectangle(annotated_img, top_left, bottom_right, (0, 200, 100), 1)

        cv2.imwrite(output_annotated_path, annotated_img)

        full_text = " ".join(extracted_lines)
        detected_codes = self._extract_technical_codes(full_text)
        visual_context = self._classify_visual_context(full_text)

        return {
            "visual_context": visual_context,
            "detected_error_codes": detected_codes,
            "critical_evidence_regions": evidence_boxes,
            "ocr_full_text_snippet": full_text[:500],
            "annotated_image_path": output_annotated_path
        }


def create_sample_bsod_image(filename: str = "sample_error.png"):
    """Test etmek için örnek bir hata ekran görüntüsü üretir."""
    img = Image.new("RGB", (800, 420), color=(0, 102, 204))
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), ":(  Your PC ran into a problem and needs to restart.", fill=(255, 255, 255))
    draw.text((50, 130), "Stop code: VIDEO_TDR_FAILURE", fill=(255, 255, 0))
    draw.text((50, 170), "What failed: nvlddmkm.sys", fill=(255, 255, 0))
    draw.text((50, 210), "Error Code: 0x00000116", fill=(255, 255, 255))
    img.save(filename)


if __name__ == "__main__":
    import json
    sample_img = "sample_error.png"
    create_sample_bsod_image(sample_img)

    analyzer = ScreenshotVisionAnalyzer()
    analysis = analyzer.analyze_image(sample_img)
    print(json.dumps(analysis, indent=2, ensure_ascii=False))
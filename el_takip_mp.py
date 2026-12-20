"""Kamera + MediaPipe Hands: parmak hareketini ana programa gönderir (ayrı ortamda çalışır).

Hareketler:
  sadece işaret parmağı açık          -> "imlec"  (imleç işaret parmağının ucunda)
  işaret + orta parmak açık           -> "silgi"  (silgi iki parmak ucunun ortasında)
  diğer (yumruk, açık el, el yok)     -> "yok"

Çıktı (stdout, ikili): her kare için [4 bayt json uzunluğu][json][4 bayt jpeg uzunluğu][jpeg]
json: {"mod": ..., "x": 0-1, "y": 0-1, "w": genişlik, "h": yükseklik, "el": [[x, y] * 21] ya da null}
Gizlilik: gönderilen karede yüzler MediaPipe yüz algılamayla pikselleştirilir.
"""

import json
import struct
import sys

import cv2
import mediapipe as mp

KAMERA = int(sys.argv[1]) if len(sys.argv) > 1 else 0
UC = {"isaret": (8, 6), "orta": (12, 10), "yuzuk": (16, 14), "serce": (20, 18)}


def acik(lm, parmak):
    uc, eklem = UC[parmak]
    # Uç, orta eklemden bileğe (0) daha uzaksa parmak açıktır: el hangi yöne dönük olursa olsun çalışır
    b = lm[0]
    d_uc = (lm[uc].x - b.x) ** 2 + (lm[uc].y - b.y) ** 2
    d_eklem = (lm[eklem].x - b.x) ** 2 + (lm[eklem].y - b.y) ** 2
    return d_uc > d_eklem * 1.15


def yuzleri_gizle(kare, yuzler):
    """Algılanan yüzleri kaba piksellerle kapatır."""
    h, w = kare.shape[:2]
    sonuc = yuzler.process(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
    for yz in sonuc.detections or []:
        k = yz.location_data.relative_bounding_box
        pay = 0.35
        x0 = int(max(0, (k.xmin - pay * k.width) * w)); y0 = int(max(0, (k.ymin - pay * 1.4 * k.height) * h))
        x1 = int(min(w, (k.xmin + (1 + pay) * k.width) * w)); y1 = int(min(h, (k.ymin + (1 + pay) * k.height) * h))
        if x1 - x0 > 4 and y1 - y0 > 4:
            parca = kare[y0:y1, x0:x1]
            kucuk = cv2.resize(parca, (8, 8), interpolation=cv2.INTER_AREA)
            kare[y0:y1, x0:x1] = cv2.resize(kucuk, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return kare


def main():
    kamera = cv2.VideoCapture(KAMERA, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(KAMERA)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not kamera.isOpened():
        sys.stderr.write("Kamera açılamadı\n")
        sys.exit(2)
    out = sys.stdout.buffer
    with mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                  min_detection_confidence=0.6, min_tracking_confidence=0.5) as eller, \
            mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.4) as yuzler:
        while True:
            ok, kare = kamera.read()
            if not ok:
                continue
            kare = cv2.flip(kare, 1)  # ayna görüntü: elini sağa götürünce imleç de sağa gider
            h, w = kare.shape[:2]
            sonuc = eller.process(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
            bilgi = {"mod": "yok", "x": None, "y": None, "w": w, "h": h, "el": None}
            if sonuc.multi_hand_landmarks:
                el = sonuc.multi_hand_landmarks[0]
                lm = el.landmark
                isaret, orta = acik(lm, "isaret"), acik(lm, "orta")
                kapali = not acik(lm, "yuzuk") and not acik(lm, "serce")
                if isaret and orta and kapali:
                    bilgi.update(mod="silgi", x=(lm[8].x + lm[12].x) / 2, y=(lm[8].y + lm[12].y) / 2)
                elif isaret and not orta:
                    bilgi.update(mod="imlec", x=lm[8].x, y=lm[8].y)
                else:
                    bilgi.update(x=lm[8].x, y=lm[8].y)
                bilgi["el"] = [[round(n.x, 4), round(n.y, 4)] for n in lm]
            kare = yuzleri_gizle(kare, yuzler)
            kucuk = cv2.resize(kare, (960, int(960 * h / w)))
            jpeg = cv2.imencode(".jpg", kucuk, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            veri = json.dumps(bilgi).encode()
            try:
                out.write(struct.pack("<I", len(veri)) + veri + struct.pack("<I", len(jpeg)) + jpeg)
                out.flush()
            except (BrokenPipeError, OSError):
                break
    kamera.release()


if __name__ == "__main__":
    main()

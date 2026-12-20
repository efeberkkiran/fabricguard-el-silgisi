"""Kamera + MediaPipe Hands: parmak hareketini ana programa gönderir (ayrı ortamda çalışır).

Hareketler:
  sadece işaret parmağı açık          -> "imlec"  (imleç işaret parmağının ucunda)
  işaret + orta parmak açık           -> "silgi"  (silgi iki parmak ucunun ortasında)
  diğer (yumruk, açık el, el yok)     -> "yok"

Çıktı (stdout, ikili): her kare için [4 bayt json uzunluğu][json][4 bayt jpeg uzunluğu][jpeg]
json: {"mod": ..., "x": 0-1, "y": 0-1, "w": genişlik, "h": yükseklik}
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


def main():
    kamera = cv2.VideoCapture(KAMERA, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(KAMERA)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not kamera.isOpened():
        sys.stderr.write("Kamera açılamadı\n")
        sys.exit(2)
    cizim = mp.solutions.drawing_utils
    out = sys.stdout.buffer
    with mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                  min_detection_confidence=0.6, min_tracking_confidence=0.5) as eller:
        while True:
            ok, kare = kamera.read()
            if not ok:
                continue
            kare = cv2.flip(kare, 1)  # ayna görüntü: elini sağa götürünce imleç de sağa gider
            h, w = kare.shape[:2]
            sonuc = eller.process(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
            bilgi = {"mod": "yok", "x": None, "y": None, "w": w, "h": h}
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
                cizim.draw_landmarks(kare, el, mp.solutions.hands.HAND_CONNECTIONS)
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

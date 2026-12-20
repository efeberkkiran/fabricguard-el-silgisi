"""Kamera + MediaPipe Hands: parmak hareketini ana programa gönderir (ayrı ortamda çalışır).

Hareketler:
  sadece işaret parmağı açık          -> "imlec"  (imleç işaret parmağının ucunda)
  işaret + başparmak açık (L şekli)    -> "ekle"   (işaret parmağının ucundaki leke eklenir)
  işaret + orta parmak açık           -> "silgi"  (silgi iki parmak ucunun ortasında)
  dört parmak açık (açık avuç)        -> "avuc"   (basılı tutulunca leke otomatik silinir)
  diğer (yumruk, açık el, el yok)     -> "yok"

Çıktı (stdout, ikili): her kare için [4 bayt json uzunluğu][json][4 bayt jpeg uzunluğu][jpeg]
json: {"mod": ..., "x": 0-1, "y": 0-1, "w": genişlik, "h": yükseklik, "el": [[x, y] * 21] ya da null}
"""

import json
import struct
import sys
import threading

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


KARE_ISTEGI = {"var": True}


def istekleri_oku():
    """Ana program stdin'den "1" (kamera görüntüsü gönder) ya da "0" (yalnız el noktaları) yazar."""
    for satir in sys.stdin:
        KARE_ISTEGI["var"] = satir.strip() != "0"


def main():
    threading.Thread(target=istekleri_oku, daemon=True).start()
    kamera = cv2.VideoCapture(KAMERA, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(KAMERA)
    # MJPG: çoğu web kamerası 720p'de ancak bu biçimde 30 kare/sn verir (varsayılan biçimde ~10 kare/sn)
    kamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)  # düşük çözünürlük: daha yüksek kare hızı, el takibi aynı
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    kamera.set(cv2.CAP_PROP_FPS, 30)
    kamera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # eski kareler birikmesin, gecikme olmasın
    if not kamera.isOpened():
        sys.stderr.write("Kamera açılamadı\n")
        sys.exit(2)
    out = sys.stdout.buffer
    with mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                  min_detection_confidence=0.6, min_tracking_confidence=0.5) as eller:
        while True:
            ok, kare = kamera.read()
            if not ok:
                continue
            kare = cv2.flip(kare, 1)  # ayna görüntü: elini sağa götürünce imleç de sağa gider
            h, w = kare.shape[:2]
            # El modeli küçültülmüş karede çalışır (noktalar 0-1 arası olduğu için sonuç değişmez, hız artar)
            kucuk_el = cv2.resize(kare, (640, int(640 * h / w)), interpolation=cv2.INTER_AREA)
            sonuc = eller.process(cv2.cvtColor(kucuk_el, cv2.COLOR_BGR2RGB))
            bilgi = {"mod": "yok", "x": None, "y": None, "w": w, "h": h, "el": None}
            if sonuc.multi_hand_landmarks:
                el = sonuc.multi_hand_landmarks[0]
                lm = el.landmark
                isaret, orta = acik(lm, "isaret"), acik(lm, "orta")
                kapali = not acik(lm, "yuzuk") and not acik(lm, "serce")
                if isaret and orta and kapali:
                    bilgi.update(mod="silgi", x=(lm[8].x + lm[12].x) / 2, y=(lm[8].y + lm[12].y) / 2)
                elif isaret and not orta and kapali:
                    # Başparmak da açıksa (L şekli) "leke ekle", değilse imleç
                    boy = ((lm[0].x - lm[9].x) ** 2 + (lm[0].y - lm[9].y) ** 2) ** 0.5 + 1e-6
                    bas = ((lm[4].x - lm[5].x) ** 2 + (lm[4].y - lm[5].y) ** 2) ** 0.5
                    bilgi.update(mod="ekle" if bas > 0.75 * boy else "imlec", x=lm[8].x, y=lm[8].y)
                elif isaret and not orta:
                    bilgi.update(mod="imlec", x=lm[8].x, y=lm[8].y)
                elif isaret and orta and acik(lm, "yuzuk") and acik(lm, "serce"):
                    bilgi.update(mod="avuc", x=lm[9].x, y=lm[9].y)  # açık avuç: otomatik silme
                else:
                    bilgi.update(x=lm[8].x, y=lm[8].y)
                bilgi["el"] = [[round(n.x, 4), round(n.y, 4)] for n in lm]
            if KARE_ISTEGI["var"]:
                kucuk = kare if w <= 960 else cv2.resize(kare, (960, int(960 * h / w)), interpolation=cv2.INTER_AREA)
                jpeg = cv2.imencode(".jpg", kucuk, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
            else:
                jpeg = b""  # kamera görüntüsü gerekmiyor: yalnız el bilgisi
            veri = json.dumps(bilgi).encode()
            try:
                out.write(struct.pack("<I", len(veri)) + veri + struct.pack("<I", len(jpeg)) + jpeg)
                out.flush()
            except (BrokenPipeError, OSError):
                break
    kamera.release()


if __name__ == "__main__":
    main()

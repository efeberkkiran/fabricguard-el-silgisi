"""El silgisi: lekeyi elinle sil.

İki YOLO modeli + piksel tabanlı görüntü işleme:
  1. Leke YOLO'su (bizim model) fotoğraftaki lekeyi bulur.
  2. Piksel işleme lekenin maskesini çıkarır (LAB renk farkı + Otsu + morfoloji) ve
     lekesiz halini önceden hazırlar (doku kopyalama / Telea).
  3. El modeli (MediaPipe Hands, 21 nokta) parmakları izler:
       sadece işaret parmağı açık  -> imleç
       işaret + orta parmak açık   -> silgi
     MediaPipe kurulu değilse yedek: poz YOLO'su (bilek/dirsek) + ten rengiyle parmak ucu,
     el kalkıkken silgi.
  5. Silginin geçtiği yerde leke maskesinin içi lekesiz görüntüyle değiştirilir:
     leke parça parça silinir.
  6. Bitince leke YOLO'su son görüntüye tekrar bakar: "Leke kalmadı" ya da "Hâlâ leke var".

Açılış menüsü: Fotoğraf aç (O) · Örnek leke (F) · Kameradan çek (BOŞLUK; yalnız ortadaki kumaş çerçevesi
gösterilir, BOŞLUK ile çekilir) · M / ESC menüye dön
         R  silmeyi sıfırla   C  YOLO ile kontrol et   E  silgiyi aç/kapat
         + / -  silgi boyutu   S  görüntüyü kaydet   Q / ESC  çıkış

    python el_silgi.py                 # kamera
    python el_silgi.py lekeli.jpg      # bu fotoğrafla başla
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from leke_kaldir import hala_var, kaldir, leke_maskesi
except ImportError:  # FabricGuard deposunda dosyanın adı leke_kaldirma.py
    from leke_kaldirma import hala_var, kaldir, leke_maskesi

PROJE = Path(__file__).resolve().parent
LEKE_MODELI = PROJE / "models" / "defect_detector_yolo26n.pt"
POZ_MODELI = PROJE / "models" / "yolo26n-pose.pt"
ORNEK_KLASOR = PROJE / "ornekler"  # elle seçilmiş gerçek lekeli kumaş fotoğrafları
KAYIT = PROJE / "sonuclar" / "el_silgisi"
ESIK = 0.15
PENCERE = "FabricGuard - El Silgisi"
EKRAN_GEN = 1100
EKRAN_YUK = 720
GENISLET = 1.4  # leke kutusu silme için büyütülür: lekenin kutu dışına taşan soluk halesi de silinsin

# COCO poz noktaları
BURUN_GOZ_KULAK = range(0, 5)
DIRSEK = {"sol": 7, "sag": 8}
BILEK = {"sol": 9, "sag": 10}


def yazi_tipi(boyut):
    for ad in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        for yol in (Path("C:/Windows/Fonts") / ad, Path("/usr/share/fonts/truetype/dejavu") / ad):
            if yol.is_file():
                return ImageFont.truetype(str(yol), boyut)
    return ImageFont.load_default()


YAZI = yazi_tipi(22)
YAZI_KUCUK = yazi_tipi(17)
YAZI_BUYUK = yazi_tipi(34)


_YAZI_ONBELLEK = {}


def _yazi_parcasi(metin, yt, renk):
    """Bir yazıyı bir kez çizip saklar (her karede Pillow ile tüm ekranı çizmek yavaştı)."""
    anahtar = (metin, id(yt), tuple(renk))
    parca = _YAZI_ONBELLEK.get(anahtar)
    if parca is None:
        x0, y0, x1, y1 = yt.getbbox(metin, stroke_width=3)
        resim = Image.new("RGBA", (max(1, x1 + 4), max(1, y1 + 4)), (0, 0, 0, 0))
        ImageDraw.Draw(resim).text((0, 0), metin, font=yt, fill=tuple(renk) + (255,), stroke_width=3,
                                   stroke_fill=(0, 0, 0, 255))
        dizi = np.array(resim)
        parca = (cv2.cvtColor(dizi[..., :3], cv2.COLOR_RGB2BGR).astype(np.float32),
                 dizi[..., 3:4].astype(np.float32) / 255.0)
        if len(_YAZI_ONBELLEK) > 600:
            _YAZI_ONBELLEK.clear()
        _YAZI_ONBELLEK[anahtar] = parca
    return parca


def yaz(kare, satirlar):
    """[(metin, (x, y), renk RGB, yazı tipi)] listesini Türkçe karakterlerle çizer."""
    H, W = kare.shape[:2]
    for metin, (x, y), renk, yt in satirlar:
        bgr, alfa = _yazi_parcasi(metin, yt, renk)
        h, w = alfa.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        b = bgr[y0 - y:y1 - y, x0 - x:x1 - x]
        a = alfa[y0 - y:y1 - y, x0 - x:x1 - x]
        bolge = kare[y0:y1, x0:x1].astype(np.float32)
        kare[y0:y1, x0:x1] = (bolge * (1 - a) + b * a).astype(np.uint8)
    return kare


def lekeleri_bul(model, kare):
    sonuc = model.predict(kare, conf=ESIK, imgsz=960, classes=[1], verbose=False)[0]
    return sonuc.boxes.xyxy.cpu().numpy()


# ------------------------------------------------------------------ el takibi

class ElTakip:
    """Poz YOLO'su ile bilek/dirsek, ten rengiyle parmak ucu."""

    def __init__(self, model):
        self.model = model
        self.uc = None          # yumuşatılmış parmak ucu (0-1 normalize)
        self.kalkik = False
        self.iskelet = None

    def guncelle(self, kare):
        h, w = kare.shape[:2]
        sonuc = self.model.predict(kare, imgsz=480, conf=0.35, verbose=False)[0]
        self.iskelet = None
        if sonuc.keypoints is None or not len(sonuc.boxes):
            self.uc, self.kalkik = None, False
            return
        alan = (sonuc.boxes.xywh[:, 2] * sonuc.boxes.xywh[:, 3]).cpu().numpy()
        i = int(np.argmax(alan))
        xy = sonuc.keypoints.xy[i].cpu().numpy()
        guven = sonuc.keypoints.conf[i].cpu().numpy() if sonuc.keypoints.conf is not None else np.ones(17)
        self.iskelet = (xy, guven)
        self.kare_boyut = (w, h)

        # Görünen ve daha yukarıdaki bileği seç
        adaylar = [(t, BILEK[t], DIRSEK[t]) for t in BILEK if guven[BILEK[t]] > 0.35]
        if not adaylar:
            self.uc, self.kalkik = None, False
            return
        _, b, d = min(adaylar, key=lambda a: xy[a[1], 1])
        bilek = xy[b]
        dirsek_var = guven[d] > 0.3
        if dirsek_var:
            yon = bilek - xy[d]
            kol = float(np.linalg.norm(yon)) or 1.0
            tahmin = bilek + 0.45 * yon
            self.kalkik = bilek[1] < xy[d][1] - 0.15 * kol
        else:
            kol = 0.18 * h
            tahmin = bilek + np.array([0, -0.35 * kol])
            self.kalkik = True  # dirsek görünmüyorsa el kameraya yakın kabul edilir

        uc = self.parmak_ucu(kare, bilek, kol, xy, guven) if self.kalkik else None
        if uc is None:
            uc = tahmin
        uc = np.clip(uc / [w, h], 0, 1)
        self.uc = uc if self.uc is None else 0.55 * uc + 0.45 * self.uc

    @staticmethod
    def parmak_ucu(kare, bilek, kol, xy, guven):
        """Bileğin çevresindeki ten rengi bölgede bilekten en uzak noktayı döndürür."""
        h, w = kare.shape[:2]
        r = int(max(30, 0.9 * kol))
        x0, y0 = int(max(0, bilek[0] - r)), int(max(0, bilek[1] - r))
        x1, y1 = int(min(w, bilek[0] + r)), int(min(h, bilek[1] + 0.3 * r))
        if x1 - x0 < 10 or y1 - y0 < 10:
            return None
        ycc = cv2.cvtColor(kare[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb)
        ten = cv2.inRange(ycc, (0, 135, 80), (255, 180, 130))
        # Yüzü dışarıda bırak
        yuz = [xy[k] for k in BURUN_GOZ_KULAK if guven[k] > 0.3]
        if yuz:
            yuz = np.array(yuz)
            m = 0.6 * max(np.ptp(yuz[:, 0]), 40)
            cv2.rectangle(ten, (int(yuz[:, 0].min() - m - x0), int(yuz[:, 1].min() - 1.8 * m - y0)),
                          (int(yuz[:, 0].max() + m - x0), int(yuz[:, 1].max() + 1.8 * m - y0)), 0, -1)
        ten = cv2.morphologyEx(ten, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, etiket, ist, _ = cv2.connectedComponentsWithStats(ten)
        if n < 2:
            return None
        bx, by = int(bilek[0] - x0), int(bilek[1] - y0)
        # Bileğe en yakın büyük bileşen
        en_iyi, en_iyi_uz = None, 1e9
        for k in range(1, n):
            if ist[k, cv2.CC_STAT_AREA] < 150:
                continue
            ys, xs = np.nonzero(etiket == k)
            uz = float(np.min(np.hypot(xs - bx, ys - by)))
            if uz < en_iyi_uz:
                en_iyi, en_iyi_uz = (xs, ys), uz
        if en_iyi is None or en_iyi_uz > 0.4 * r:
            return None
        xs, ys = en_iyi
        j = int(np.argmax(np.hypot(xs - bx, ys - by)))
        return np.array([xs[j] + x0, ys[j] + y0], np.float32)


class OneEuro:
    """Titreşim süzgeci (One Euro filtresi): el yavaşken imleç sabit durur, hızlıyken gecikmeden izler."""

    def __init__(self, min_kesim=1.2, beta=8.0, d_kesim=1.0):
        self.min_kesim, self.beta, self.d_kesim = min_kesim, beta, d_kesim
        self.x = self.dx = self.t = None

    @staticmethod
    def _alfa(kesim, dt):
        tau = 1.0 / (2 * np.pi * kesim)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t=None):
        t = time.time() if t is None else t
        x = np.asarray(x, np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(1e-3, t - self.t)
        dx = (x - self.x) / dt
        self.dx = self.dx + self._alfa(self.d_kesim, dt) * (dx - self.dx)
        kesim = self.min_kesim + self.beta * float(np.linalg.norm(self.dx))
        self.x = self.x + self._alfa(kesim, dt) * (x - self.x)
        self.t = t
        return self.x

    def sifirla(self):
        self.x = None


class FpsSayaci:
    """Son 1 saniyedeki ekran ve kamera kare sayısı."""

    def __init__(self):
        self.ekran, self.kamera = [], []

    def isaretle(self, liste):
        t = time.time()
        liste.append(t)
        while liste and t - liste[0] > 1.0:
            liste.pop(0)

    def ciz(self, ekran):
        metin = f"FPS  ekran {len(self.ekran)}  |  kamera {len(self.kamera)}"
        (tw, th), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x, y = ekran.shape[1] - tw - 14, th + 14  # sağ üst köşe
        cv2.rectangle(ekran, (x - 6, y - th - 8), (x + tw + 6, y + 6), (0, 0, 0), -1)
        renk = (80, 230, 80) if len(self.kamera) >= 20 else ((60, 200, 255) if len(self.kamera) >= 12 else (80, 80, 255))
        cv2.putText(ekran, metin, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 1, cv2.LINE_AA)
        return ekran


class MpEl:
    """Ayrı ortamda çalışan el_takip_mp.py'den kare + parmak hareketi okur."""

    def __init__(self, python, kamera):
        self.uc, self.mod, self.kare, self.iskelet, self.el_noktalari = None, "yok", None, None, None
        self.suzgec = OneEuro()
        self.firca = 1.0  # parmak açıklığına göre silgi boyutu çarpanı
        self.kalkik = False
        self.calisiyor = True
        self.surec = subprocess.Popen([str(python), str(PROJE / "el_takip_mp.py"), str(kamera)],
                                      stdout=subprocess.PIPE, stdin=subprocess.PIPE, cwd=str(PROJE))
        self.yeni = False
        self._kare_istegi = True
        self._kilit = threading.Lock()
        self._son = None
        threading.Thread(target=self._oku, daemon=True).start()

    def _tam(self, n):
        veri = b""
        while len(veri) < n:
            parca = self.surec.stdout.read(n - len(veri))
            if not parca:
                raise EOFError
            veri += parca
        return veri

    def _oku(self):
        try:
            while True:
                bilgi = json.loads(self._tam(struct.unpack("<I", self._tam(4))[0]))
                jpeg = self._tam(struct.unpack("<I", self._tam(4))[0])
                with self._kilit:
                    self._son = (bilgi, jpeg)
        except (EOFError, OSError, ValueError):
            self.calisiyor = False

    def kare_iste(self, iste):
        """Kamera görüntüsü yalnız kamera modunda gerekir; diğer ekranlarda yalnız el noktaları gelir (daha hızlı)."""
        if iste != self._kare_istegi:
            try:
                self.surec.stdin.write(b"1\n" if iste else b"0\n")
                self.surec.stdin.flush()
                self._kare_istegi = iste
            except OSError:
                pass

    def guncelle(self):
        with self._kilit:
            son, self._son = self._son, None
        self.yeni = son is not None
        if son is None:
            return self.kare
        bilgi, jpeg = son
        if jpeg:
            self.kare = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.mod = bilgi["mod"]
        self.el_noktalari = bilgi.get("el")
        if bilgi["x"] is None:
            self.uc = None
            self.suzgec.sifirla()
        else:
            self.uc = self.suzgec([bilgi["x"], bilgi["y"]])
        n = self.el_noktalari
        if self.mod == "silgi" and n:
            # İşaret ve orta parmak uçlarının açıklığı, elin boyuna (bilek - orta parmak kökü) oranlanır
            acik = np.hypot(n[8][0] - n[12][0], n[8][1] - n[12][1])
            boy = np.hypot(n[0][0] - n[9][0], n[0][1] - n[9][1]) + 1e-6
            oran = float(np.clip((acik / boy - 0.15) / 0.6, 0, 1))  # parmaklar bitişik 0, iyice açık 1
            hedef = 0.5 + 1.7 * oran  # 0,5x - 2,2x
            self.firca = 0.7 * self.firca + 0.3 * hedef
        self.kalkik = self.mod == "silgi"
        return self.kare

    def kapat(self):
        try:
            self.surec.terminate()
        except OSError:
            pass


def mp_python():
    aday = os.environ.get("EL_PY") or str(PROJE / ".venv_el" / "Scripts" / "python.exe")
    return Path(aday) if Path(aday).is_file() else None


# ------------------------------------------------------------------ silgi

def doku_ekle(orijinal, temiz, maske):
    """Telea'nın düz/bulanık bıraktığı yamaya kumaşın ince dokusunu geri ekler.

    Yüksek frekanslı doku (görüntü - Gauss bulanığı), lekenin hemen yanındaki temiz kumaştan kaydırılarak
    alınır ve yalnız yamanın dokusuz kaldığı oranda eklenir; doku kopyalamayla dolan yerlere dokunulmaz.
    Maskenin kenarı da yumuşatılır."""
    m = (maske > 0).astype(np.uint8)
    if not m.any():
        return temiz
    h, w = m.shape
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    o = orijinal.astype(np.float32)
    t = temiz.astype(np.float32)
    yuksek = o - cv2.GaussianBlur(o, (0, 0), 2.0)
    engel = cv2.dilate(m, np.ones((15, 15), np.uint8))
    # Aday kaydırmalardan, yamanın çevresine renk/aydınlık olarak en çok benzeyen temiz bölge seçilir
    # (yaka, dikiş gibi belirgin kenarlar taşınmasın)
    ob, tb = cv2.GaussianBlur(o, (0, 0), 4), cv2.GaussianBlur(t, (0, 0), 4)
    mk = m[y0:y1, x0:x1] > 0
    kaydirma, en_iyi = None, 1e9
    for dx, dy in ((bw + 8, 0), (-bw - 8, 0), (0, bh + 8), (0, -bh - 8), (bw + 8, bh + 8), (-bw - 8, -bh - 8),
                   (bw + 8, -bh - 8), (-bw - 8, bh + 8)):
        if 0 <= x0 + dx and x1 + dx <= w and 0 <= y0 + dy and y1 + dy <= h:
            if engel[y0 + dy:y1 + dy, x0 + dx:x1 + dx][mk].any():
                continue
            fark = float(np.abs(ob[y0 + dy:y1 + dy, x0 + dx:x1 + dx][mk] - tb[y0:y1, x0:x1][mk]).mean())
            kenar = float(np.abs(yuksek[y0 + dy:y1 + dy, x0 + dx:x1 + dx][mk]).mean())
            puan = fark + 0.5 * kenar
            if puan < en_iyi:
                kaydirma, en_iyi = (dx, dy), puan
    if kaydirma is not None and en_iyi > 25:  # benzer temiz bölge yoksa doku eklenmez
        kaydirma = None
    sonuc = t.copy()
    enerji = lambda x: cv2.GaussianBlur(np.abs(x).mean(axis=2), (0, 0), 4)
    e_yama = enerji((t - cv2.GaussianBlur(t, (0, 0), 2.0))[y0:y1, x0:x1])
    halka = (cv2.dilate(m, np.ones((31, 31), np.uint8)) > 0) & (m == 0)
    e_ref = float(np.median(np.abs(yuksek[halka]).mean(axis=1))) + 1e-3 if halka.any() else 1.0
    # Yamanın dokusu çevredekinden ne kadar azsa (Telea dolgusu) o kadar işlem yapılır; doku kopyalanan yere dokunulmaz
    agirlik = np.clip(1 - e_yama / e_ref, 0, 1)[..., None] * m[y0:y1, x0:x1, None]
    # Telea'nın çizgi/çarpı izlerini düzleştir
    duz = cv2.GaussianBlur(t, (0, 0), max(3.0, min(bw, bh) / 10))[y0:y1, x0:x1]
    sonuc[y0:y1, x0:x1] = t[y0:y1, x0:x1] * (1 - agirlik) + duz * agirlik
    if kaydirma is not None:
        dx, dy = kaydirma
        bolge = yuksek[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        sinir = 3 * float(np.median(np.abs(bolge))) + 1.0
        bolge = np.clip(bolge, -sinir, sinir)  # tek tük güçlü kenarlar yamaya taşınmasın
        sonuc[y0:y1, x0:x1] += agirlik * bolge
    # Maske kenarını yumuşat
    yumusak = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]
    sonuc = o * (1 - yumusak) + sonuc * yumusak
    return np.clip(sonuc, 0, 255).astype(np.uint8)


class Silgi:
    def __init__(self, leke_modeli, kare):
        self.model = leke_modeli
        self.orijinal = kare
        self.kutular = lekeleri_bul(leke_modeli, kare)
        self.yolo_buldu = len(self.kutular) > 0
        self.hazir = True  # YOLO leke bulmasa da fotoğraf açılır: lekeyi doku kopyalamayla kendin silebilirsin
        self.silinen = np.zeros(kare.shape[:2], np.uint8)
        self.onceki = None
        self.son_silme = 0.0
        # Doku kopyalama (klon fırçası): kullanıcının seçtiği temiz kumaş, sürülen yere kopyalanır.
        # YOLO'nun bulmadığı lekeler de böyle silinebilir.
        self.klon_resim = kare.copy()
        self.klon_maske = np.zeros(kare.shape[:2], np.uint8)
        self.klon_kaynak = None   # seçilen temiz kumaş noktası
        self.klon_doku = None     # bir kez kopyalanan temiz kumaş parçası
        self.klon_kutu = None
        self.klon_evre = "kaynak"  # kaynak -> bekle (parmak kalksın) -> hazir
        self.klon_onceki = None
        self.sonuc_metni = None
        self.yaricap = max(18, int(0.035 * max(kare.shape[:2])))
        self.yaricap_taban = self.yaricap
        h, w = kare.shape[:2]
        if not self.yolo_buldu:
            self.maske = np.zeros((h, w), np.uint8)
            self.temiz = kare.copy()
            self.maske_alan = 1
            self.calisma_kutusu = (0, 0, w, h)
            self.kenar = np.zeros((h, w), bool)
            return
        genis = []
        for x0, y0, x1, y1 in self.kutular:
            cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * GENISLET, (y1 - y0) * GENISLET
            genis.append([max(0, cx - bw / 2), max(0, cy - bh / 2), min(w, cx + bw / 2), min(h, cy + bh / 2)])
        genis = np.array(genis)
        self.maske = np.zeros(kare.shape[:2], np.uint8)
        for k in genis:
            self.maske |= leke_maskesi(kare, k)
        temiz, _, _ = kaldir(kare, genis, "otomatik", np.random.default_rng(0))
        temiz = temiz if temiz is not None else cv2.inpaint(kare, self.maske, 5, cv2.INPAINT_TELEA)
        self.temiz = doku_ekle(kare, temiz, self.maske)
        self.maske_alan = max(1, int((self.maske > 0).sum()))
        ys, xs = np.nonzero(self.maske)
        pay = 40 + self.yaricap
        self.calisma_kutusu = (max(0, xs.min() - pay), max(0, ys.min() - pay), min(w, xs.max() + pay), min(h, ys.max() + pay))
        kenar = cv2.morphologyEx(self.maske, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        self.kenar = kenar > 0

    def klon_sifirla(self):
        self.klon_kaynak = self.klon_doku = self.klon_kutu = self.klon_onceki = None
        self.klon_evre = "kaynak"

    def _klon_disk(self, p):
        """Kopyalanan doku parçası, fırçanın değdiği yere döşenir (karo gibi tekrarlanarak)."""
        h, w = self.orijinal.shape[:2]
        r = self.yaricap
        x0, y0, x1, y1 = max(0, p[0] - r), max(0, p[1] - r), min(w, p[0] + r + 1), min(h, p[1] + r + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = (xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= r * r
        ph, pw = self.klon_doku.shape[:2]
        kaynak = self.klon_doku[(yy - self.klon_kaynak[1]) % ph, (xx - self.klon_kaynak[0]) % pw]
        self.klon_resim[y0:y1, x0:x1][disk] = kaynak[disk]
        self.klon_maske[y0:y1, x0:x1][disk] = 255

    def klonla(self, nokta):
        """Doku kopyalama fırçası. İlk dokunuşta oradaki temiz kumaş bir kez kopyalanır;
        sonra fırça nereye sürülürse o doku oraya döşenir."""
        if nokta is None:
            self.klon_onceki = None
            if self.klon_evre == "bekle":
                self.klon_evre = "hazir"
            return
        p = (int(nokta[0]), int(nokta[1]))
        if self.klon_evre == "kaynak":
            h, w = self.orijinal.shape[:2]
            k = int(np.clip(3 * self.yaricap, 40, min(h, w) // 3))
            x0, y0 = int(np.clip(p[0] - k // 2, 0, w - k)), int(np.clip(p[1] - k // 2, 0, h - k))
            self.klon_doku = self.orijinal[y0:y0 + k, x0:x0 + k].copy()
            self.klon_kaynak = (x0, y0)
            self.klon_kutu = (x0, y0, x0 + k, y0 + k)
            self.klon_evre = "bekle"
            return
        if self.klon_evre == "bekle":
            # Parmakları kapatmak gerekmez: kopyalanan bölgeden dışarı çıkınca sürme başlar
            x0, y0, x1, y1 = self.klon_kutu
            r = self.yaricap
            if x0 - r <= p[0] <= x1 + r and y0 - r <= p[1] <= y1 + r:
                return
            self.klon_evre = "hazir"
            self.klon_onceki = None
        onceki = self.klon_onceki or p
        adim = max(1, self.yaricap // 3)
        n = max(1, int(np.hypot(p[0] - onceki[0], p[1] - onceki[1]) // adim))
        for t in np.linspace(0, 1, n + 1):
            self._klon_disk((int(onceki[0] + (p[0] - onceki[0]) * t), int(onceki[1] + (p[1] - onceki[1]) * t)))
        self.klon_onceki = p
        self.sonuc_metni = None

    def sil(self, nokta):
        """nokta: fotoğraf koordinatında (x, y) ya da None (silgi kalktı)."""
        if nokta is None:
            self.onceki = None
            return
        p = tuple(int(v) for v in nokta)
        h, w = self.silinen.shape[:2]
        r = self.yaricap
        x0, y0, x1, y1 = max(0, p[0] - 3 * r), max(0, p[1] - 3 * r), min(w, p[0] + 3 * r), min(h, p[1] + 3 * r)
        once = int(((self.silinen[y0:y1, x0:x1] > 0) & (self.maske[y0:y1, x0:x1] > 0)).sum()) if x1 > x0 and y1 > y0 else 0
        if self.onceki is not None:
            cv2.line(self.silinen, self.onceki, p, 255, 2 * self.yaricap)
        cv2.circle(self.silinen, p, self.yaricap, 255, -1)
        self.onceki = p
        self.sonuc_metni = None
        sonra = int(((self.silinen[y0:y1, x0:x1] > 0) & (self.maske[y0:y1, x0:x1] > 0)).sum()) if x1 > x0 and y1 > y0 else 0
        if sonra > once:
            self.son_silme = time.time()

    def _durum(self):
        return cv2.countNonZero(self.silinen), cv2.countNonZero(self.klon_maske)

    def goruntu(self):
        """Silinmiş görüntü. Silinen alan değişmedikçe önbellekten gelir (her karede yeniden hesaplanmaz)."""
        if not self.hazir:
            return self.orijinal.copy()
        durum = self._durum()
        if getattr(self, "_onbellek", None) is not None and self._onbellek[0] == durum:
            return self._onbellek[1].copy()
        if durum[0] == 0:
            sonuc = self.orijinal.copy()
        else:
            # Yalnız lekenin çevresindeki kutuda çalışılır; dışarıda temiz görüntü orijinalle aynıdır
            x0, y0, x1, y1 = self.calisma_kutusu
            k = 2 * max(3, self.yaricap // 2) + 1
            a = cv2.GaussianBlur(self.silinen[y0:y1, x0:x1], (k, k), 0)
            # Yumuşak silgi: silinen alanın kenarı bulanık, iki görüntü harmanlanır; sert daire izi kalmaz
            sonuc = self.orijinal.copy()
            a3 = cv2.merge([a, a, a])
            sonuc[y0:y1, x0:x1] = cv2.add(cv2.multiply(self.orijinal[y0:y1, x0:x1], cv2.bitwise_not(a3), scale=1 / 255),
                                          cv2.multiply(self.temiz[y0:y1, x0:x1], a3, scale=1 / 255))
        if durum[1]:  # doku kopyalanan yerler, kenarları yumuşatılarak en üste konur
            ys, xs = np.nonzero(self.klon_maske)
            pad = 12
            h, w = sonuc.shape[:2]
            x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + pad), min(h, ys.max() + pad)
            a = cv2.GaussianBlur(self.klon_maske[y0:y1, x0:x1], (9, 9), 0)
            a3 = cv2.merge([a, a, a])
            sonuc[y0:y1, x0:x1] = cv2.add(cv2.multiply(sonuc[y0:y1, x0:x1], cv2.bitwise_not(a3), scale=1 / 255),
                                          cv2.multiply(self.klon_resim[y0:y1, x0:x1], a3, scale=1 / 255))
        self._onbellek = (durum, sonuc)
        return sonuc.copy()

    def ilerleme(self):
        if not self.hazir or not self.yolo_buldu:
            return 0.0
        durum = self._durum()
        if getattr(self, "_ilerleme", None) is None or self._ilerleme[0] != durum:
            x0, y0, x1, y1 = self.calisma_kutusu
            silinmis = cv2.bitwise_or(self.silinen[y0:y1, x0:x1], self.klon_maske[y0:y1, x0:x1])
            sayi = cv2.countNonZero(cv2.bitwise_and(silinmis, self.maske[y0:y1, x0:x1]))
            self._ilerleme = (durum, sayi / self.maske_alan)
        return self._ilerleme[1]

    def kontrol(self):
        sonra = lekeleri_bul(self.model, self.goruntu())
        if not self.yolo_buldu:  # leke kullanıcının gözüyle seçildiyse: YOLO fotoğrafın tamamında bakar
            self.sonuc_metni = (("YOLO fotoğrafta leke görmüyor", (90, 230, 120)) if not len(sonra) else
                                (f"YOLO {len(sonra)} yerde leke görüyor", (255, 190, 60)))
            return not len(sonra)
        kaldi = hala_var(self.kutular, sonra)
        self.sonuc_metni = ("YOLO hâlâ leke görüyor - silmeye devam et", (255, 190, 60)) if kaldi else \
                           ("YOLO kontrolü: leke kalmadı", (90, 230, 120))
        return not kaldi


# ------------------------------------------------------------------ gizlilik

EL_BAGLARI = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
def el_cizimi(el, en, boy):
    """Köşe penceresi: kamera görüntüsü yerine koyu zemin üstünde yalnız el/kol hareketi."""
    tuval = np.full((boy, en, 3), 35, np.uint8)
    noktalar = getattr(el, "el_noktalari", None)
    renk = (80, 230, 80) if getattr(el, "mod", "") == "silgi" or getattr(el, "kalkik", False) else (200, 200, 200)
    if noktalar:
        pts = [(int(x * en), int(y * boy)) for x, y in noktalar]
        for a, b in EL_BAGLARI:
            cv2.line(tuval, pts[a], pts[b], renk, 3, cv2.LINE_AA)
        for q in pts:
            cv2.circle(tuval, q, 4, (255, 255, 255), -1, cv2.LINE_AA)
    elif getattr(el, "iskelet", None) is not None:
        xy, g = el.iskelet
        cw, ch = getattr(el, "kare_boyut", (en, boy))
        for a, b in ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6)):
            if g[a] > 0.3 and g[b] > 0.3:
                pa = (int(xy[a][0] / cw * en), int(xy[a][1] / ch * boy))
                pb = (int(xy[b][0] / cw * en), int(xy[b][1] / ch * boy))
                cv2.line(tuval, pa, pb, renk, 4, cv2.LINE_AA)
    if el.uc is not None:
        cv2.circle(tuval, (int(el.uc[0] * en), int(el.uc[1] * boy)), 9, renk, -1, cv2.LINE_AA)
    return tuval


# ------------------------------------------------------------------ ekran

UST = 150  # silme ekranında fotoğrafın üstündeki bilgi/düğme şeridi
GORUNTU_KONUM = {"k": (0, UST, 1, 1)}  # fotoğrafın ekrandaki yeri: (x, y, genişlik, yükseklik)


def olcekle(kare, yuk=None):
    h, w = kare.shape[:2]
    s = min(EKRAN_GEN / w, (yuk or EKRAN_YUK) / h)
    return cv2.resize(kare, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s


_FOTO_ONBELLEK = {"anahtar": None, "foto": None, "s": 1.0}


def ekran_sil(silgi: Silgi, canli, el, aktif, silgi_acik):
    # Ölçeklenmiş fotoğraf, silinen alan değişmedikçe yeniden hesaplanmaz (her karede küçültmek en pahalı işti)
    anahtar = (id(silgi), silgi._durum() if silgi.hazir else 0)
    if _FOTO_ONBELLEK["anahtar"] != anahtar:
        resim = silgi.goruntu()
        if silgi.hazir:  # silinmemiş leke sınırı (yalnız leke çevresindeki kutuda)
            x0, y0, x1, y1 = silgi.calisma_kutusu
            kutu = resim[y0:y1, x0:x1]
            kutu[silgi.kenar[y0:y1, x0:x1] & (silgi.silinen[y0:y1, x0:x1] == 0)] = (60, 220, 255)
        for k in silgi.kutular:
            cv2.rectangle(resim, (int(k[0]), int(k[1])), (int(k[2]), int(k[3])), (0, 170, 255), 2)
        foto, olcek = olcekle(resim, EKRAN_YUK - UST)
        _FOTO_ONBELLEK.update(anahtar=anahtar, foto=foto, s=olcek)
    foto, s = _FOTO_ONBELLEK["foto"].copy(), _FOTO_ONBELLEK["s"]
    H, W = foto.shape[:2]
    klon = getattr(silgi, "arac", "silgi") == "klon"
    if klon and silgi.klon_kaynak is not None:  # kopyalanan doku parçasının yeri
        x0, y0, x1, y1 = [int(v * s) for v in silgi.klon_kutu]
        cv2.rectangle(foto, (x0, y0), (x1, y1), (255, 200, 60), 2, cv2.LINE_AA)
    if el.uc is not None:
        c = (int(el.uc[0] * W), int(el.uc[1] * H))
        renk = ((255, 200, 60) if klon else (80, 230, 80)) if aktif else (180, 180, 180)
        cv2.circle(foto, c, max(6, int(silgi.yaricap * s)), renk, 3, cv2.LINE_AA)
        cv2.circle(foto, c, 4, renk, -1, cv2.LINE_AA)
    if canli is not None:  # köşede kamera yerine yalnız el iskeleti
        en = max(120, W // 4)
        kucuk = el_cizimi(el, en, int(en * canli.shape[0] / canli.shape[1]))
        kh, kw = kucuk.shape[:2]
        foto[H - kh - 10:H - 10, W - kw - 10:W - 10] = kucuk
        cv2.rectangle(foto, (W - kw - 10, H - kh - 10), (W - 10, H - 10), (255, 255, 255), 2)
    # Fotoğrafın üstünde bilgi ve düğme şeridi: fotoğrafın hiçbir yeri kapanmaz
    CW = max(W, 760)
    gor = np.zeros((UST + H, CW, 3), np.uint8)
    gor[:UST] = (70, 50, 40)
    gor[UST:] = (38, 32, 28)
    ox = (CW - W) // 2
    gor[UST:UST + H, ox:ox + W] = foto
    GORUNTU_KONUM["k"] = (ox, UST, W, H)
    if klon and silgi.klon_kaynak is not None:  # kopyalanan doku, düğmenin yanında küçük önizleme
        onizleme = cv2.resize(silgi.klon_doku, (40, 40), interpolation=cv2.INTER_AREA)
        gor[99:139, 470:510] = onizleme
        cv2.rectangle(gor, (469, 98), (510, 139), (255, 200, 60), 2)
    oran = silgi.ilerleme()
    cx0 = CW - 230
    cv2.rectangle(gor, (cx0, 108), (cx0 + 150, 132), (60, 60, 60), -1)
    cv2.rectangle(gor, (cx0, 108), (cx0 + int(150 * min(1, oran)), 132), (80, 200, 80), -1)
    if not silgi_acik:
        durum = "Silgi KAPALI (E)"
    elif isinstance(el, MpEl):
        durum = {"silgi": f"SİLGİ x{el.firca:.1f} (parmakları aç/kapa)", "imlec": "İmleç (işaret parmağı)"}.get(el.mod, "El bekleniyor")
    else:
        durum = "Siliyor..." if aktif else "Silmek için elini kaldır"
    if klon:
        durum = {"kaynak": "DOKU: temiz kumaşa dokun (kopyala)",
                 "bekle": "Doku kopyalandı: lekenin üstüne götür",
                 "hazir": "DOKU: lekenin üstüne sür"}[silgi.klon_evre]
    DUGMELER.clear()
    satirlar = [
        dugme_ciz(gor, "menu", "Menü (M)", 20, 100, 120),
        dugme_ciz(gor, "ac", "Aç (O)", 150, 100, 100),
        dugme_ciz(gor, "arac", "Silgi (K)" if klon else "Doku kopyala (K)", 260, 100, 200,
                  (40, 140, 200) if not klon else (60, 140, 60)),
        (f"{len(silgi.kutular)} leke  ·  silinen %{100 * oran:.0f}  ·  {durum}", (20, 12), (255, 255, 255), YAZI),
        ("M menü · O aç · F örnek · K doku kopyala · R sıfırla · C kontrol · S kaydet · Q çıkış", (20, 44),
         (220, 220, 220), YAZI_KUCUK),
        (f"%{100 * oran:.0f}", (cx0 + 158, 103), (255, 255, 255), YAZI),
    ]
    if el.uc is None and canli is not None:
        satirlar.append(("Elini kameraya göster: işaret parmağı = imleç, işaret + orta = silgi"
                         if isinstance(el, MpEl) else "Kamerada kolunu ve elini göster",
                         (20, 70), (255, 200, 80), YAZI_KUCUK))
    if silgi.sonuc_metni:
        satirlar.append((silgi.sonuc_metni[0], (ox + 20, UST + H // 2 - 20), silgi.sonuc_metni[1], YAZI_BUYUK))
    return yaz(gor, satirlar)


def gercek_leke_mi(yol, kutular, kare_boyut):
    """YOLO kutularından biri, veri setinde elle etiketlenmiş bir lekeyle örtüşüyor mu?
    (Desen, logo ya da baskıyı leke sanan örnekler demoda gösterilmesin.)"""
    etiket = yol.parent.parent.parent / "labels" / yol.parent.name / f"{yol.stem}.txt"
    if not etiket.is_file():
        return False
    h, w = kare_boyut
    for satir in etiket.read_text(encoding="utf-8").splitlines():
        p = satir.split()
        if len(p) < 5 or p[0] != "1":
            continue
        cx, cy, bw, bh = map(float, p[1:5])
        e = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        for k in kutular:
            ix = max(0, min(e[2], k[2]) - max(e[0], k[0]))
            iy = max(0, min(e[3], k[3]) - max(e[1], k[1]))
            birlesim = (e[2] - e[0]) * (e[3] - e[1]) + (k[2] - k[0]) * (k[3] - k[1]) - ix * iy
            if birlesim > 0 and ix * iy / birlesim > 0.3:
                return True
    return False


ORNEK_SIRA = {"i": 0}
DUGMELER = {}  # ekrandaki tıklanabilir düğmeler: ad -> (x0, y0, x1, y1)
KAMERA_CERCEVE = 0.55  # kamera modunda yalnız ortadaki bu boyda kare (kumaş çerçevesi) gösterilir ve çekilir


def dosya_sec():
    """Windows dosya seçme penceresiyle bir fotoğraf seçtirir; iptal edilirse None."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        print("Dosya penceresi açılamadı (tkinter yok). Fotoğrafı EL_SILGI.bat dosyasının üstüne sürükleyebilirsin.")
        return None
    kok = tk.Tk()
    kok.withdraw()
    kok.attributes("-topmost", True)
    yol = filedialog.askopenfilename(title="Lekeli kumaş fotoğrafı seç",
                                     filetypes=[("Fotoğraflar", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tüm dosyalar", "*.*")])
    kok.destroy()
    return Path(yol) if yol else None


def fotograf_ac(leke_modeli, yol):
    kare = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
    if kare is None:
        return None, "Fotoğraf okunamadı"
    h, w = kare.shape[:2]
    if max(h, w) > 1600:  # çok büyük fotoğraf küçültülür
        kare = cv2.resize(kare, None, fx=1600 / max(h, w), fy=1600 / max(h, w), interpolation=cv2.INTER_AREA)
    elif max(h, w) < 700:
        kare = cv2.resize(kare, None, fx=700 / max(h, w), fy=700 / max(h, w), interpolation=cv2.INTER_CUBIC)
    return Silgi(leke_modeli, kare), None


def dugme_ciz(gor, ad, metin, x0, y0, en=200, renk=(60, 60, 200)):
    x1, y1 = x0 + en, y0 + 38
    cv2.rectangle(gor, (x0, y0), (x1, y1), renk, -1)
    cv2.rectangle(gor, (x0, y0), (x1, y1), (255, 255, 255), 2)
    DUGMELER[ad] = (x0, y0, x1, y1)
    return (metin, (x0 + 12, y0 + 6), (255, 255, 255), YAZI)


def merkez_kirp(kare):
    """Kamera karesinin ortasındaki kumaş çerçevesi (kare biçimli)."""
    h, w = kare.shape[:2]
    k = int(min(h, w) * KAMERA_CERCEVE)
    x0, y0 = (w - k) // 2, (h - k) // 2
    return kare[y0:y0 + k, x0:x0 + k]


def ekran_menu(el, mesaj=None):
    """Açılış ekranı: kamera görüntüsü yok; seçenekler ve el iskeleti."""
    W, H = EKRAN_GEN, EKRAN_YUK
    gor = np.zeros((H, W, 3), np.uint8)
    gor[:] = (38, 32, 28)
    cv2.rectangle(gor, (0, 0), (W, 120), (70, 50, 40), -1)
    DUGMELER.clear()
    kartlar = [("ac", "Fotoğraf aç", "O", "Bilgisayardan fotoğraf seç"),
               ("ornek", "Örnek leke", "F", "Hazır lekeli kumaş"),
               ("kamera", "Kameradan çek", "BOŞLUK", "Kumaşı çerçeveye tut, çek")]
    satirlar = [("FabricGuard El Silgisi", (40, 22), (255, 255, 255), YAZI_BUYUK),
                ("YOLO lekeyi bulur · piksel işleme maskeler · sen parmağınla silersin · YOLO doğrular",
                 (42, 74), (220, 220, 220), YAZI_KUCUK)]
    kx, ky, ken, kyu = 40, 160, (W - 120) // 3, 150
    for i, (ad, baslik, tus, aciklama) in enumerate(kartlar):
        x0 = kx + i * (ken + 20)
        cv2.rectangle(gor, (x0, ky), (x0 + ken, ky + kyu), (70, 60, 52), -1)
        cv2.rectangle(gor, (x0, ky), (x0 + ken, ky + kyu), (120, 200, 255), 2)
        DUGMELER[ad] = (x0, ky, x0 + ken, ky + kyu)
        satirlar += [(baslik, (x0 + 18, ky + 18), (255, 255, 255), YAZI_BUYUK),
                     (f"Tuş: {tus}", (x0 + 18, ky + 68), (120, 200, 255), YAZI),
                     (aciklama, (x0 + 18, ky + 104), (210, 210, 210), YAZI_KUCUK)]
    satirlar += [("Silerken:", (40, 350), (255, 255, 255), YAZI),
                 ("1 parmak: sadece işaret parmağı açık  →  imleç", (40, 388), (220, 220, 220), YAZI),
                 ("2 parmak: işaret + orta parmak açık  →  silgi", (40, 424), (90, 230, 120), YAZI),
                 ("Tuşlar çalışmazsa önce bu pencereye bir kez tıkla · Q: çıkış", (40, H - 40), (180, 180, 180), YAZI_KUCUK)]
    if mesaj:
        satirlar.append((mesaj, (40, 470), (255, 190, 60), YAZI))
    pen = W // 4
    kucuk = el_cizimi(el, pen, int(pen * 9 / 16))
    kh, kw = kucuk.shape[:2]
    gor[H - kh - 20:H - 20, W - kw - 20:W - 20] = kucuk
    cv2.rectangle(gor, (W - kw - 20, H - kh - 20), (W - 20, H - 20), (255, 255, 255), 2)
    satirlar.append(("Elin", (W - kw - 20, H - kh - 52), (220, 220, 220), YAZI_KUCUK))
    return yaz(gor, satirlar)


def ekran_kamera(canli, mesaj=None):
    """Kamera modu: yalnız ortadaki kumaş çerçevesi gösterilir."""
    gor, _ = olcekle(merkez_kirp(canli))
    DUGMELER.clear()
    H, W = gor.shape[:2]
    cv2.rectangle(gor, (10, 10), (W - 10, H - 10), (120, 200, 255), 3)
    satirlar = [("Lekeli kumaşı çerçeveye tut, BOŞLUK ile çek", (24, 20), (255, 255, 255), YAZI),
                ("ESC / M: menüye dön", (24, 54), (220, 220, 220), YAZI_KUCUK),
                dugme_ciz(gor, "cek", "Çek (BOŞLUK)", 24, H - 64, 190, (60, 140, 60)),
                dugme_ciz(gor, "menu", "Menü (M)", 230, H - 64, 140)]
    if mesaj:
        satirlar.append((mesaj, (24, 90), (255, 190, 60), YAZI))
    return yaz(gor, satirlar)


def ornek_fotograf(leke_modeli) -> "Silgi | None":
    if not ORNEK_KLASOR.is_dir():
        return None
    yollar = sorted(p for p in ORNEK_KLASOR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    liste = ORNEK_KLASOR / "liste.txt"  # varsa yalnız buradaki örnekler, bu sırayla kullanılır
    if liste.is_file():
        adlar = [a.strip() for a in liste.read_text(encoding="utf-8").splitlines() if a.strip()]
        yollar = [ORNEK_KLASOR / a for a in adlar if (ORNEK_KLASOR / a).is_file()]
    if (ORNEK_KLASOR / "labels").is_dir() or (ORNEK_KLASOR.parent.parent / "labels").is_dir():
        random.shuffle(yollar)  # büyük veri setinden rastgele
    else:  # seçilmiş örnekler sırayla gelir: her F'de bir sonraki
        bas = ORNEK_SIRA["i"] % max(1, len(yollar))
        yollar = yollar[bas:] + yollar[:bas]
        ORNEK_SIRA["i"] += 1
    for yol in yollar[:80]:
        kare = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
        if kare is None:
            continue
        h, w = kare.shape[:2]
        if max(h, w) < 900:  # küçük fotoğrafı büyüt ki silgi rahat kullanılsın
            kare = cv2.resize(kare, None, fx=900 / max(h, w), fy=900 / max(h, w), interpolation=cv2.INTER_CUBIC)
        silgi = Silgi(leke_modeli, kare)
        etiketli = (yol.parent.parent.parent / "labels").is_dir()
        if not silgi.yolo_buldu or (etiketli and not gercek_leke_mi(yol, silgi.kutular, kare.shape[:2])):
            continue
        silgi.silinen[:] = 255  # tamamen silinince YOLO temiz diyor mu? Demo için öyle örnekler seçilir
        if silgi.kontrol():
            silgi.silinen[:] = 0
            silgi.sonuc_metni = None
            return silgi
    return None
    return None


# ------------------------------------------------------------------ ana döngü

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fotograf", nargs="?", type=Path)
    ap.add_argument("--kamera", type=int, default=0)
    s = ap.parse_args()

    from ultralytics import YOLO
    print("Modeller yükleniyor...")
    leke_modeli = YOLO(str(LEKE_MODELI))
    mp_py = mp_python()
    kamera = None
    if mp_py is not None:
        print("El modeli: MediaPipe Hands (işaret = imleç, işaret + orta = silgi)")
        el = MpEl(mp_py, s.kamera)
        bekle = time.time()
        while el.calisiyor and el.guncelle() is None and time.time() - bekle < 20:
            time.sleep(0.05)
        kamera_var = el.kare is not None
        if not kamera_var:
            el.kapat()
    if mp_py is None or not kamera_var:
        print("El modeli: poz YOLO'su + ten rengi (yedek yöntem, el kalkıkken silgi)")
        poz_modeli = YOLO(str(POZ_MODELI) if POZ_MODELI.is_file() else "yolo26n-pose.pt")
        el = ElTakip(poz_modeli)
        kamera = cv2.VideoCapture(s.kamera, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(s.kamera)
        kamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        kamera.set(cv2.CAP_PROP_FPS, 30)
        kamera_var = kamera.isOpened()
    if not kamera_var:
        print("Kamera açılamadı. Fotoğrafla açıp el yerine fareyle silebilirsin.")

    silgi = None
    if s.fotograf:
        silgi, _ = fotograf_ac(leke_modeli, s.fotograf)
    mesaj = None
    silgi_acik = True
    fare = {"nokta": None, "basili": False, "tik": None}
    kamera_modu = False

    def fare_olayi(olay, x, y, bayrak, _):
        for ad, k in list(DUGMELER.items()):
            if k[0] <= x <= k[2] and k[1] <= y <= k[3]:
                if olay == cv2.EVENT_LBUTTONDOWN:
                    fare["tik"] = ad
                fare["basili"] = False
                return
        fare["basili"] = bool(bayrak & cv2.EVENT_FLAG_LBUTTON)
        fare["nokta"] = (x, y)

    cv2.namedWindow(PENCERE, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(PENCERE, fare_olayi)
    on_plana = 0  # pencere açılınca birkaç kare boyunca öne getirilir ki tuşlar ona gitsin
    son_kare = None
    fps = FpsSayaci()
    while True:
        canli = None
        if isinstance(el, MpEl):
            el.kare_iste(kamera_modu)
            canli = el.guncelle()
            if canli is not None:
                son_kare = canli
            if el.yeni:
                fps.isaretle(fps.kamera)
            elif not fare["basili"]:
                time.sleep(0.004)  # yeni kamera bilgisi yoksa işlemciyi boşuna yorma
        elif kamera_var:
            ok, kare = kamera.read()
            if ok:
                fps.isaretle(fps.kamera)
                canli = cv2.flip(kare, 1)  # ayna görüntü
                el.guncelle(canli)
                son_kare = canli

        aktif = False
        if silgi is not None and not silgi.hazir:
            mesaj, silgi = "YOLO bu fotoğrafta leke bulamadı, başka bir fotoğraf dene", None
        if silgi is None and kamera_modu and canli is not None:
            ekran = ekran_kamera(canli, mesaj)
        elif silgi is None:
            kamera_modu = False
            ekran = ekran_menu(el, mesaj)
        else:
            aktif = False
            if isinstance(el, MpEl):
                aktif = silgi_acik and el.mod == "silgi" and el.uc is not None
            elif canli is not None:
                aktif = silgi_acik and el.kalkik and el.uc is not None
            ox, oy, gor_w, gor_h = GORUNTU_KONUM["k"]
            if fare["basili"] and fare["nokta"] and fare["nokta"][1] >= oy:  # fareyle silme (yedek)
                fx, fy = fare["nokta"]
                el.uc, aktif = np.array([(fx - ox) / gor_w, (fy - oy) / gor_h]), True
            h, w = silgi.orijinal.shape[:2]
            if isinstance(el, MpEl):  # parmak açıklığı silgi boyutunu belirler
                silgi.yaricap = max(6, int(silgi.yaricap_taban * el.firca))
            if not hasattr(silgi, "arac"):  # YOLO leke bulmadıysa doku kopyalamayla başla
                silgi.arac = "silgi" if silgi.yolo_buldu else "klon"
                if not silgi.yolo_buldu:
                    silgi.sonuc_metni = ("YOLO leke bulmadı: gördüğün lekeyi doku kopyalamayla sil", (255, 200, 60))
            nokta = (el.uc[0] * w, el.uc[1] * h) if aktif else None
            if silgi.arac == "klon":
                silgi.klonla(nokta)
            else:
                silgi.sil(nokta)
            ekran = ekran_sil(silgi, canli, el, aktif, silgi_acik)
            if silgi.ilerleme() > 0.97 and silgi.sonuc_metni is None:
                silgi.kontrol()

        fps.isaretle(fps.ekran)
        cv2.imshow(PENCERE, fps.ciz(ekran))
        if on_plana < 3:
            try:
                cv2.setWindowProperty(PENCERE, cv2.WND_PROP_TOPMOST, 1 if on_plana < 2 else 0)
            except cv2.error:
                pass
            on_plana += 1
        tus = cv2.waitKey(1) & 0xFF
        if 65 <= tus <= 90:  # Caps Lock açıkken büyük harf de çalışsın
            tus += 32
        if tus == ord("q") or (tus == 27 and silgi is None and not kamera_modu) \
                or cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break
        tik, fare["tik"] = fare["tik"], None
        if tus in (ord("m"), 27) and (silgi is not None or kamera_modu):
            silgi, kamera_modu, mesaj = None, False, None
        elif (tus == ord(" ") or tik in ("kamera", "cek")) and silgi is None:
            if not kamera_modu:
                kamera_modu = son_kare is not None
                mesaj = None if kamera_modu else "Kamera açılamadı"
            elif son_kare is not None:
                mesaj, silgi = None, Silgi(leke_modeli, merkez_kirp(son_kare).copy())
        elif tik == "menu":
            silgi, kamera_modu, mesaj = None, False, None
        elif tus == ord("o") or tik == "ac":
            yol = dosya_sec()
            if yol is not None:
                yeni, hata = fotograf_ac(leke_modeli, yol)
                if hata:
                    mesaj = hata
                else:
                    mesaj, silgi = None, yeni
        elif tus == ord("f") or tik == "ornek":
            ornek = ornek_fotograf(leke_modeli)
            mesaj, silgi = (None, ornek) if ornek is not None else ("Örnek bulunamadı", None)
        elif silgi is not None and silgi.hazir and (tus == ord("k") or tik == "arac"):
            silgi.arac = "silgi" if getattr(silgi, "arac", "silgi") == "klon" else "klon"
            silgi.klon_sifirla()
            silgi.sil(None)
        elif silgi is not None and silgi.hazir:
            if tus == ord("r"):
                silgi.silinen[:] = 0
                silgi.klon_maske[:] = 0
                silgi.klon_resim = silgi.orijinal.copy()
                silgi.klon_sifirla()
                silgi.sonuc_metni = None
            elif tus == ord("c"):
                silgi.kontrol()
            elif tus == ord("e"):
                silgi_acik = not silgi_acik
            elif tus in (ord("+"), ord("=")):
                silgi.yaricap_taban = int(silgi.yaricap_taban * 1.25)
                silgi.yaricap = int(silgi.yaricap * 1.25)
            elif tus == ord("-"):
                silgi.yaricap_taban = max(6, int(silgi.yaricap_taban / 1.25))
                silgi.yaricap = max(6, int(silgi.yaricap / 1.25))
            elif tus == ord("s"):
                KAYIT.mkdir(parents=True, exist_ok=True)
                yol = KAYIT / f"el_silgisi_{time.strftime('%H%M%S')}.jpg"
                cv2.imencode(".jpg", np.hstack([silgi.orijinal, silgi.goruntu()]))[1].tofile(str(yol))
                cv2.imencode(".jpg", ekran)[1].tofile(str(KAYIT / f"ekran_{time.strftime('%H%M%S')}.jpg"))
                silgi.sonuc_metni = (f"Kaydedildi: sonuclar/el_silgisi/{yol.name}", (255, 255, 255))
    if isinstance(el, MpEl):
        el.kapat()
    if kamera is not None:
        kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

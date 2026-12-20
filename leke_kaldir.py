"""FabricGuard: YOLO lekeyi bulur, piksel tabanlı görüntü işleme kaldırır, YOLO tekrar kontrol eder.

Adımlar (hepsi klasik piksel işleme, öğrenme yok):
  1. Maske: YOLO kutusunun içinde lekenin gerçek şekli bulunur.
       - Kumaş rengi kutunun çevresinden ölçülür.
       - Her pikselin kumaştan renk farkı (LAB uzayında) hesaplanır.
       - Otsu eşikleme + morfolojik açma/kapama + biraz genişletme.
  2. Kaldırma, iki yöntem:
       - telea : OpenCV inpainting (Telea). Maskenin içini kenardaki renklerle doldurur.
       - doku  : Aynı kumaşın lekesiz bir yerinden en uygun parçayı kopyalar (yama),
                 parlaklığı çevreye eşitler, kenarları yumuşatır.
       - otomatik : önce doku, uygun yer bulunamazsa telea.
  3. Kontrol: YOLO onarılmış fotoğrafa tekrar bakar. Eski lekenin yerinde leke görmezse başarılı.

    python leke_kaldirma.py fotograf.jpg                  # tek fotoğraf -> fotograf_onarim.jpg
    python leke_kaldirma.py --deney --veri datasets/fabricguard_v8
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

PROJE = Path(__file__).resolve().parent
MODEL = PROJE / "models" / "defect_detector_yolo26n.pt"
LEKE, ESIK, BOYUT = 1, 0.15, 960


# ---------------------------------------------------------------- 1) maske

def leke_maskesi(kare: np.ndarray, kutu) -> np.ndarray:
    """Kutunun içindeki lekenin piksel maskesi (tam görüntü boyutunda, 0/255)."""
    h, w = kare.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in kutu]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    pay = max(6, int(0.25 * max(x1 - x0, y1 - y0)))
    ax, ay, bx, by = max(0, x0 - pay), max(0, y0 - pay), min(w, x1 + pay), min(h, y1 + pay)
    lab = cv2.cvtColor(cv2.GaussianBlur(kare[ay:by, ax:bx], (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ic = np.zeros(lab.shape[:2], bool)
    ic[y0 - ay:y1 - ay, x0 - ax:x1 - ax] = True
    cevre = ~ic
    kumas = np.median(lab[cevre], axis=0) if cevre.sum() > 30 else np.median(lab.reshape(-1, 3), axis=0)
    fark = np.linalg.norm(lab - kumas, axis=2)
    fark8 = np.clip(fark * 255 / max(float(np.percentile(fark[ic], 99)), 1.0), 0, 255).astype(np.uint8)
    esik, _ = cv2.threshold(fark8[ic], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maske = ((fark8 > esik) & ic).astype(np.uint8) * 255
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(cv2.morphologyEx(maske, cv2.MORPH_OPEN, e), cv2.MORPH_CLOSE, e)
    # Lekenin soluk kenarı da kalmasın diye maske biraz genişletilir.
    maske = cv2.dilate(maske, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(3, pay // 4) + 1,) * 2))
    tam = np.zeros((h, w), np.uint8)
    tam[ay:by, ax:bx] = maske
    return tam


# ---------------------------------------------------------------- 2) kaldırma

def telea(kare: np.ndarray, maske: np.ndarray) -> np.ndarray:
    return cv2.inpaint(kare, maske, 5, cv2.INPAINT_TELEA)


def doku(kare: np.ndarray, maske: np.ndarray, engel: np.ndarray, rng) -> np.ndarray | None:
    """Maskeyi aynı kumaşın temiz bir yerinden kopyalanan parçayla kapatır. Uygun yer yoksa None."""
    ys, xs = np.nonzero(maske)
    if not len(xs):
        return kare
    h, w = kare.shape[:2]
    pay = 8
    x0, y0 = max(0, xs.min() - 2 * pay), max(0, ys.min() - 2 * pay)
    x1, y1 = min(w, xs.max() + 1 + 2 * pay), min(h, ys.max() + 1 + 2 * pay)
    gen, yuk = x1 - x0, y1 - y0
    if gen >= w * 0.6 or yuk >= h * 0.6:
        return None
    yumusak = cv2.GaussianBlur(kare, (0, 0), 2).astype(np.float32)
    agirlik = cv2.GaussianBlur((maske[y0:y1, x0:x1] > 0).astype(np.float32), (0, 0), 3)
    agirlik = np.clip(agirlik * 1.5, 0, 1)
    halka = (agirlik < 0.02) & (engel[y0:y1, x0:x1] == 0)
    if halka.sum() < 40:
        return None
    hedef = yumusak[y0:y1, x0:x1][halka]
    dolu = cv2.integral((engel > 0).astype(np.uint8))
    en_iyi = None
    for _ in range(300):
        sx, sy = int(rng.integers(0, w - gen + 1)), int(rng.integers(0, h - yuk + 1))
        if dolu[sy + yuk, sx + gen] - dolu[sy, sx + gen] - dolu[sy + yuk, sx] + dolu[sy, sx]:
            continue
        aday = yumusak[sy:sy + yuk, sx:sx + gen][halka]
        kayma = np.median(hedef - aday, axis=0)
        puan = float(np.abs(hedef - aday - kayma).mean()) + 0.3 * float(np.abs(kayma).max())
        if en_iyi is None or puan < en_iyi[0]:
            en_iyi = (puan, sx, sy, kayma)
    if en_iyi is None or en_iyi[0] > 12:  # 0-255 ölçeğinde ortalama renk farkı
        return None
    _, sx, sy, kayma = en_iyi
    yama = kare[sy:sy + yuk, sx:sx + gen].astype(np.float32) + kayma
    cikti = kare.astype(np.float32)
    a = agirlik[..., None]
    cikti[y0:y1, x0:x1] = cikti[y0:y1, x0:x1] * (1 - a) + yama * a
    return np.clip(cikti, 0, 255).astype(np.uint8)


def kaldir(kare: np.ndarray, kutular, yontem: str, rng):
    """Tüm lekeleri kaldırır. (sonuç, maske, kullanılan yöntem) döndürür."""
    maske = np.zeros(kare.shape[:2], np.uint8)
    for k in kutular:
        maske |= leke_maskesi(kare, k)
    if yontem == "telea":
        return telea(kare, maske), maske, "telea"
    engel = cv2.dilate(maske, np.ones((15, 15), np.uint8))
    for k in kutular:  # kutuların kendisinden de doku alınmaz
        x0, y0, x1, y1 = [int(v) for v in k]
        engel[max(0, y0):y1, max(0, x0):x1] = 255
    sonuc, kullanilan = kare, "doku"
    _, etiket = cv2.connectedComponents((maske > 0).astype(np.uint8))
    for i in range(1, etiket.max() + 1):
        parca = (etiket == i).astype(np.uint8) * 255
        yeni = doku(sonuc, parca, engel, rng)
        if yeni is None:
            if yontem == "doku":
                return None, maske, "doku"
            yeni, kullanilan = telea(sonuc, parca), "doku+telea"
        sonuc = yeni
    return sonuc, maske, kullanilan


# ---------------------------------------------------------------- YOLO

def yolo_lekeler(model, kare):
    r = model.predict(kare, conf=ESIK, imgsz=BOYUT, classes=[LEKE], verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy()


def hala_var(onceki, sonraki) -> bool:
    """Eski lekelerden birinin yerinde hâlâ leke tahmini var mı?"""
    for k in sonraki:
        mx, my = (k[0] + k[2]) / 2, (k[1] + k[3]) / 2
        for b in onceki:
            if b[0] <= mx <= b[2] and b[1] <= my <= b[3]:
                return True
    return False


# ---------------------------------------------------------------- çalıştırma

def tek_fotograf(yol: Path, model, yontem: str) -> None:
    kare = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
    kutular = yolo_lekeler(model, kare)
    if not len(kutular):
        print("YOLO leke bulamadı.")
        return
    sonuc, maske, kullanilan = kaldir(kare, kutular, yontem, np.random.default_rng(0))
    if sonuc is None:
        print("Uygun temiz kumaş bulunamadı; --yontem otomatik ya da telea dene.")
        return
    kalan = hala_var(kutular, yolo_lekeler(model, sonuc))
    cv2.putText(sonuc, "Onarim onizlemesi", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(sonuc, "Onarim onizlemesi", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 1, cv2.LINE_AA)
    cikti = yol.with_name(f"{yol.stem}_onarim.jpg")
    cikti.write_bytes(cv2.imencode(".jpg", sonuc)[1].tobytes())
    print(f"{len(kutular)} leke, yöntem {kullanilan}. YOLO kontrolü: "
          f"{'leke hâlâ görünüyor' if kalan else 'leke görünmüyor'}. Kaydedildi: {cikti}")


def deney(veri: Path, model, liste: list[str] | None, cikti: Path) -> None:
    yollar = sorted((veri / "images" / "valid").iterdir())
    if liste:
        yollar = [p for p in yollar if p.name in set(liste)]
    satirlar, ornekler = [], []
    for no, yol in enumerate(yollar):
        kare = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
        if kare is None:
            continue
        kutular = yolo_lekeler(model, kare)
        if not len(kutular):
            continue
        satir = {"gorsel": yol.name, "kaynak": yol.name.split("__", 1)[0], "leke": len(kutular)}
        for yontem in ("doku", "telea", "otomatik"):
            sonuc, maske, kullanilan = kaldir(kare, kutular, yontem, np.random.default_rng(no))
            if sonuc is None:
                satir[yontem] = "uygun yer yok"
                continue
            temiz = not hala_var(kutular, yolo_lekeler(model, sonuc))
            satir[yontem] = "temiz" if temiz else "leke kaldı"
            if yontem == "otomatik" and temiz and len(ornekler) < 6:
                ornekler.append((kare, maske, sonuc, kutular))
        satirlar.append(satir)
    cikti.mkdir(parents=True, exist_ok=True)
    with (cikti / "leke_kaldirma.csv").open("w", newline="", encoding="utf-8-sig") as f:
        y = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        y.writeheader()
        y.writerows(satirlar)
    n = len(satirlar)
    md = [f"# Leke kaldırma deneyi ({n} fotoğraf, YOLO'nun leke bulduğu)", "",
          "| Yöntem | Onarım yapılabildi | YOLO tekrar bakınca leke yok |", "|---|---|---|"]
    for yontem, ad in (("doku", "Doku kopyalama"), ("telea", "OpenCV inpainting (Telea)"),
                       ("otomatik", "Otomatik (önce doku, olmazsa Telea)")):
        yapildi = sum(s[yontem] != "uygun yer yok" for s in satirlar)
        temiz = sum(s[yontem] == "temiz" for s in satirlar)
        md.append(f"| {ad} | {yapildi}/{n} | {temiz}/{n} |")
    md += ["", "\"Leke yok\": YOLO, onarılmış fotoğrafta eski lekenin yerinde leke tahmini yapmadı "
           "(güven eşiği 0,15). Bu, onarımın göze doğal göründüğünü kanıtlamaz; örnek görsellere bakılmalı."]
    (cikti / "LEKE_KALDIRMA_SONUC.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    if ornekler:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        sekil = Figure(figsize=(11, 3.2 * len(ornekler)), dpi=110, layout="constrained")
        FigureCanvasAgg(sekil)
        eks = sekil.subplots(len(ornekler), 3, squeeze=False)
        for i, (kare, maske, sonuc, kutular) in enumerate(ornekler):
            r = kare.copy()
            for k in kutular:
                cv2.rectangle(r, (int(k[0]), int(k[1])), (int(k[2]), int(k[3])), (0, 170, 255), 3)
            m = kare.copy()
            m[maske > 0] = (0.4 * m[maske > 0] + 0.6 * np.array([40, 40, 230])).astype(np.uint8)
            for j, (resim, baslik) in enumerate(((r, "1. YOLO lekeyi buldu"), (m, "2. Piksel işleme: leke maskesi"),
                                                 (sonuc, "3. Leke kaldırıldı, YOLO: leke yok"))):
                eks[i, j].imshow(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))
                eks[i, j].set_title(baslik, fontsize=10)
                eks[i, j].axis("off")
        sekil.savefig(cikti / "leke_kaldirma_ornekler.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fotograf", nargs="?", type=Path)
    ap.add_argument("--yontem", default="otomatik", choices=("otomatik", "doku", "telea"))
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--deney", action="store_true")
    ap.add_argument("--veri", type=Path, default=PROJE / "datasets" / "fabricguard_v8")
    ap.add_argument("--cikti", type=Path, default=PROJE / "sonuclar")
    s = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(s.model))
    if s.deney:
        deney(s.veri, model, None, s.cikti)
    elif s.fotograf:
        tek_fotograf(s.fotograf, model, s.yontem)
    else:
        ap.error("Bir fotoğraf ver ya da --deney kullan.")


if __name__ == "__main__":
    main()

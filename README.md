# FabricGuard El Silgisi

**YOLO ve el modeliyle kamerada leke silme.** Kumaştaki lekeyi YOLO bulur, piksel tabanlı görüntü işleme lekenin şeklini çıkarır, sen de kameraya iki parmağını gösterip lekeyi silersin. Bittiğinde YOLO tekrar bakar ve lekenin gidip gitmediğini söyler.

![El Silgisi](docs/el_silgisi.png)

## Nasıl çalışır?

| Adım | Ne yapar | Yöntem |
|---|---|---|
| 1. Bul | Fotoğraftaki lekeyi kutuyla bulur | **YOLO26n** (FabricGuard leke modeli) |
| 2. Maskele | Lekeyi sıkıca saran piksel maskesi çıkarır; kumaş gereksiz silinmez | LAB renk farkı, Otsu eşiği + histerezis (soluk kenar yalnız lekeye bağlıysa), morfoloji, leke boyuyla orantılı küçük kenar payı |
| 3. Hazırla | Lekenin silinmiş halini önceden üretir | Kumaşı karartmayan renk lekelerinde (sararma, hale) yalnız renk düzeltilir, desen ve doku aynen kalır; diğerlerinde doku kopyalama ve Telea denenip çevresiyle (renk, kenar, doku) en uyumlusu seçilir; Telea yamasına kumaş dokusu geri eklenir; lekenin içinden geçen kıyafet dış hattı, dikiş ve büyük kırışıklar (maskenin dışında da uzun süre devam eden kenarlar) silinmez, parlaklık ayrıntısı dolgunun üstüne geri konur |
| 4. Parmak izle | Kamerada elini ve parmaklarını izler | **MediaPipe Hands** (21 eklem noktası) |
| 5. Sil | Silginin geçtiği yerde maskenin içi lekesiz görüntüyle değişir | Piksel düzeyinde birleştirme |
| 6. Kontrol | Son görüntüde leke kalıp kalmadığına bakar | **YOLO26n** |

**Hareketler**

- ☝️ Sadece işaret parmağı açık → **imleç** (gezdirirsin, silmez)
- 🖐️ Açık avuç (dört parmak) 1 saniye tutulursa → lekenin **tamamı otomatik silinir** (merkezden dışa yayılan dalga); klavyede **A**
- 👆 **Başparmak + işaret parmağı açık (L şekli)** → işaret parmağının ucundaki, YOLO'nun bulamadığı leke eklenir (klavyede **L**, farede **sağ tık**; yanlış eklenen son leke **Z** ile geri alınır). Nokta yetmezse farenin **sağ tuşuyla lekenin çevresine çerçeve çiz**: çerçeve YOLO kutusu gibi kullanılır, soluk/gri lekeler de eklenir. Lekenin sınırını piksel tabanlı işleme çıkarır: renkli lekelerde renk sapması (LAB a,b; çizgili/kareli desenler renksiz olduğu için karışmaz), renksiz lekelerde parlaklık dahil sıkı maske. Kumaştan ayrışmayan yer (desen, çizgi) eklenmez.
- ✌️ İşaret + orta parmak açık → **silgi**; iki parmağı ne kadar açarsan silgi o kadar büyür (0,5x – 2,2x)

Silinmemiş lekeler yanıp sönen sarı sınır ve üstlerinde sarı uyarı işaretiyle gösterilir. İmleç titremesi One Euro filtresiyle süzülür (el yavaşken sabit, hızlıyken gecikmesiz). Kamera 960×540 ve MJPG biçiminde açılır; sağ üstteki FPS sayacı ekran ve kamera kare hızını gösterir.

El modeli kurulamazsa yedek yöntem devreye girer: poz YOLO'su (`yolo26n-pose`) bilek ve dirseği bulur, bileğin çevresindeki ten rengi (YCrCb) bölgeden parmak ucu çıkarılır; el kalkıkken silgi çalışır. Kamera yoksa fareyle silinebilir.

## Çalıştırma (Windows)

`EL_SILGI.bat` dosyasına çift tıkla. İlk açılışta gerekli ortamlar kurulur (YOLO için `.venv`, el modeli için `.venv_el`); sonraki açılışlar hızlıdır.
Masaüstüne simgeli bir kısayol için bir kez `KISAYOL_OLUSTUR.bat` çalıştır; sonra uygulama masaüstündeki **FabricGuard El Silgisi** simgesinden açılır.

Açılışta bir menü gelir: **Fotoğraf aç**, **Örnek leke**, **Kameradan çek**.

| Tuş | İşlev |
|---|---|
| BOŞLUK | Kamera modunu aç; kamera modunda fotoğrafı çek |
| M / ESC | Menüye dön |
| O ya da **Fotoğraf aç** düğmesi | Bilgisayardan fotoğraf seç |
| F | `ornekler/` klasöründen örnek lekeli fotoğraf |
| A | Lekenin tamamını otomatik sil (açık avuç hareketiyle aynı) |
| L ya da sağ tık | İmlecin olduğu yerdeki lekeyi ekle (YOLO'nun kaçırdığı lekeler için) |
| Sağ tuşla sürükle | Lekenin çevresine çerçeve çizerek ekle |
| Z | Son eklenen lekeyi geri al |
| C | YOLO ile kontrol et (leke %97 silinince kendiliğinden yapılır) |
| R | Silmeyi sıfırla |
| + / - | Silgi boyutu |
| E | Silgiyi aç/kapat |
| S | Önce/sonra görüntüsünü ve ekranı `sonuclar/el_silgisi/` içine kaydet |
| Q / ESC | Çıkış |

Bir fotoğrafı doğrudan açmak için dosyayı `EL_SILGI.bat` üstüne sürükleyebilirsin.

## Başarı ve sınırlar

Silme yöntemi FabricGuard doğrulama verisinde ölçüldü: YOLO'nun leke bulduğu 100 fotoğrafta, lekeli bölge tamamen silindikten sonra YOLO **76** fotoğrafta aynı yerde leke görmedi. Sıkı piksel maskesiyle silinen alan, önceki geniş maskeye göre %21 daha küçük (fotoğrafın ortalama %8,2'si; önceki maskede %10,4 ve 75/100). İlk sürümde yalnız doku kopyalama 39, yalnız Telea 59, ikisi birlikte 77 sonuç vermişti. Maskeyi GrabCut ile çıkarmak denendi; 72/100 ile Otsu'dan iyi olmadığı için kullanılmadı.

- YOLO'nun "leke yok" demesi silinmiş yerin göze doğal göründüğünü kanıtlamaz; soluk iz kalabilir.
- Desenli kumaşta (çizgi, kare) Telea dolgusu deseni bozar.
- YOLO bazen baskı ya da logoyu leke sanabilir; silmeden önce sarı sınırı kontrol et.
- El modeli iyi ışıkta ve elin kameraya tam göründüğü durumda en iyi çalışır.

**Gizlilik:** Uygulama kamera görüntüsü göstermeden açılır. Kameradan çekimde yalnız ortadaki kumaş çerçevesi gösterilir ve kaydedilir; köşedeki küçük pencerede kamera görüntüsü yerine yalnız el iskeleti (eklem noktaları) çizilir.

Silinmiş görüntü bir **önizlemedir**; kıyafetin temizlendikten sonra nasıl görüneceğini gösterir, ilanda gerçek fotoğraf yerine kullanılmamalıdır.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `el_silgi.py` | Ana program: YOLO, maske, silgi, ekran |
| `el_takip_mp.py` | Kamera + MediaPipe Hands; parmak hareketini ana programa gönderir (ayrı ortamda çalışır) |
| `leke_kaldir.py` | Piksel tabanlı leke maskesi ve silme (doku kopyalama, Telea) |
| `models/defect_detector_yolo26n.pt` | FabricGuard leke/yırtık modeli (YOLO26n, 960 px) |
| `models/yolo26n-pose.pt` | Yedek el takibi için poz modeli (Ultralytics) |
| `rapor/` | 7. hafta ilerleme raporu (PDF) |
| `ornekler/` | Seçilmiş 11 örnek lekeli kumaş fotoğrafı (4 tanesi birden çok lekeli) (FabricGuard v8 doğrulama verisinden; tam silindiğinde YOLO temiz diyor ve iz kalmıyor). F her basışta sıradakini getirir |

## İlgili proje

Leke modelinin eğitimi, veri seti ve web uygulaması: [FabricGuard AI](https://github.com/efeberkkiran/kiyafet-detection)

YZM209 Sayısal Görüntü İşleme – Efe Berk Kıran (241478099), Samsun Üniversitesi Yazılım Mühendisliği

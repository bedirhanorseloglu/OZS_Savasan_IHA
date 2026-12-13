<div align="center">

<br />

<sub>OTONOM HAVA MUHAREBESİ · MONOKÜLER GÖRÜŞ</sub>

<h1>Savaşan İHA — Otonom Takip ve Kilitlenme</h1>

<p>
  Bu projede <strong>radar veya LiDAR kullanmadan</strong>, yalnızca tek bir ön kamera görüntüsüyle<br />
  başka bir İHA'yı bulan, 6-durumlu EKF ile izini tutan, Augmented Proportional Navigation ile<br />
  önüne geçerek takip eden ve <strong>4.0 saniye kesintisiz kilitlenen</strong> bir otonom takip sistemi geliştirdim.
</p>

<br />

<p>
  <img src="https://img.shields.io/badge/Python-3.11-111827?style=flat-square&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/Vision-YOLOv11_%2B_OpenCV-111827?style=flat-square&logo=opencv&logoColor=white" alt="YOLOv11 + OpenCV" />
  <img src="https://img.shields.io/badge/Estimation-6--State_EKF-111827?style=flat-square" alt="6-State EKF" />
  <img src="https://img.shields.io/badge/Guidance-Augmented_PN_(N%3D3.2)-0F766E?style=flat-square" alt="Augmented PN" />
  <img src="https://img.shields.io/badge/Flight-ArduPilot_SITL_%2F_MAVLink-111827?style=flat-square" alt="ArduPilot SITL" />
  <img src="https://img.shields.io/badge/License-Apache_2.0-111827?style=flat-square" alt="Apache 2.0" />
</p>

<p>
  <a href="#demo">Demo</a> &nbsp;·&nbsp;
  <a href="#mimari">Mimari</a> &nbsp;·&nbsp;
  <a href="#algilama-ve-kestirim">Algılama & Kestirim</a> &nbsp;·&nbsp;
  <a href="#kilitlenme-ve-gudum">Kilitlenme & Güdüm</a> &nbsp;·&nbsp;
  <a href="#canli-simulasyon">Canlı Simülasyon</a> &nbsp;·&nbsp;
  <a href="#benchmark">Benchmark</a> &nbsp;·&nbsp;
  <a href="#kurulum">Kurulum</a>
</p>

<br />

<img src="docs/images/01_mission_hero.webp" alt="Görev Tanımı: Tek Sensörlü Otonom Hava Muharebesi" width="100%" />

</div>

<br />

<table width="100%">
  <tr>
    <td align="center" width="25%">
      <h2>41.8 sn</h2>
      <sub><strong>Kesintisiz Kilitlenme</strong><br />Klasik takibe göre 2.85× daha uzun</sub>
    </td>
    <td align="center" width="25%">
      <h2>0 Kopma</h2>
      <sub><strong>Yaklaşma Sonrası %100 Tutma</strong><br />Klasik takipte 7 kez kilit kaybı</sub>
    </td>
    <td align="center" width="25%">
      <h2>%33.6</h2>
      <sub><strong>Daha Az Açısal Hata</strong><br />16.11° → 10.69° 3B RMSE</sub>
    </td>
    <td align="center" width="25%">
      <h2>25 Hz</h2>
      <sub><strong>Kapalı Döngü Hızı</strong><br />Her 40 ms'de tam algı–eylem döngüsü</sub>
    </td>
  </tr>
</table>

<br />

---

<a id="demo"></a>

## Canlı Simülasyon Demosu

<p align="center">
  <img src="docs/images/simulation_demo.webp" alt="Canlı 3B Simülasyon Demosu: Arama, Takip, Kilitlenme ve Güdüm Geçişi" width="100%" /><br />
  <sub><em>Hedef arama, yaklaşma, 4.0 sn kesintisiz kilitlenme ve Evader AI kaçış manevraları altında <code>Augmented PN</code> → <code>Pure Pursuit</code> canlı güdüm geçişi · 2× hızlandırılmış kayıt.</em></sub>
</p>

<br />

---

<a id="mimari"></a>

## 25 Hz Kapalı Döngü Mimarisi

Kameradan gelen her kareyi **40 milisaniyede** bir işleyip dört aşamalı bir döngüden geçiriyorum: **Algılama (Sense) → Kestirim (Estimate) → Karar (Decide) → Eylem (Act)**.

<p align="center">
  <img src="docs/images/02_architecture_loop.webp" alt="25 Hz Kapalı Döngü Otonom Hava Muharebesi Mimarisi" width="100%" />
</p>

<table width="100%">
  <tr>
    <td width="25%" valign="top">
      <strong>01 · Algılama</strong><br /><br />
      1280×720 HD görüntüde 110°×75° geniş açıyla <strong>YOLOv11</strong> hedefi arıyor. Hedef uzaktayken tam karede kaçarsa 640×384 <strong>ROI Fallback</strong> penceresi devreye giriyor.
    </td>
    <td width="25%" valign="top">
      <strong>02 · Kestirim</strong><br /><br />
      <strong>6-Durumlu EKF</strong> (<code>[cx, cy, vx, vy, w, h]</code>) ile tespit titreşimini temizliyorum. Mahalanobis eşiği sahte tespitleri eliyor, <strong>Coasting</strong> ise kısa kayıplarda izi tutuyor.
    </td>
    <td width="25%" valign="top">
      <strong>03 · Karar</strong><br /><br />
      <strong>10-Durumlu Mission FSM</strong>, 5 geometrik kilit şartını aynı anda kontrol ediyor. 4.0 sn kesintisiz dolunca kilidi onaylıyor; hedef çıkarsa <em>Expanding Square</em> aramasına geçiyor.
    </td>
    <td width="25%" valign="top">
      <strong>04 · Eylem</strong><br /><br />
      <strong>Augmented PN (N = 3.2)</strong> ile hedefin bir sonraki konumuna önleme veriyorum. <strong>Logaritmik Mesafe PID</strong> ise çarpmadan kilit mesafesinde hız eşliyor.
    </td>
  </tr>
</table>

<br />

---

<a id="algilama-ve-kestirim"></a>

## Algılama ve Kestirim

Tek kamerayla takip yaparken en çok zorlandığım iki yer vardı: hedef uzaktayken birkaç piksele düşüp kaybolması ve tespit kutusunun her karede titremesi. Bunları iki aşamalı ROI taraması ve 6-durumlu EKF ile çözdüm.

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/03_perception_roi.webp" alt="YOLOv11 ve 640x384 ROI Fallback" width="100%" />
      <br /><br />
      <strong>İki Aşamalı Algılama (ROI Fallback)</strong><br />
      Tam karede hedef kaçtığında, EKF'nin tahmin ettiği bölgeden <code>640×384</code>'lük bir kırpma alıp modeli sadece o alana odaklıyorum.
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/04_ekf_tracking.webp" alt="6-Durumlu EKF, Coasting ve Mahalanobis Gating" width="100%" />
      <br /><br />
      <strong>6-Durumlu EKF & Coasting</strong><br />
      Konumun yanında hedefin piksel hızını ve kutu boyutunu da kestiriyorum. <code>Mahalanobis Gating</code> alakasız sıçramaları reddediyor; <code>Coasting</code> 15 kareye kadar hedefi bellekte sürdürüyor.
    </td>
  </tr>
</table>

<details>
<summary><strong>Teknik Parametreler — Kamera, Dedektör ve EKF</strong></summary>

| Bileşen | Yapılandırma |
|---|---|
| Kamera Geometrisi | `1280 × 720` piksel · `110°` yatay / `75°` dikey görüş açısı (Pinhole izdüşüm) |
| Birincil Dedektör | Ultralytics `YOLOv11` (`Savaşan_İHA_Görevi/models/model.pt`) |
| İkincil Tarama | EKF tahmin penceresi üzerinde `640 × 384` ROI Fallback |
| Durum Vektörü | `x = [cx, cy, vx, vy, w, h]ᵀ` (sabit hızlı kinematik + asimetrik boyut filtresi) |
| Aykırı Değer Reddi | Mahalanobis mesafe eşiği (gating) + güven skoru ağırlıklı güncelleme |

</details>

<br />

---

<a id="kilitlenme-ve-gudum"></a>

## Kilitlenme Doğrulaması ve Önleme Güdümü

Klasik kuyruk takibi (*Pure Pursuit*), rakip sert viraj attığında hep bir adım geriden geliyor. Bu yüzden hedefin **şu an olduğu yere değil, gideceği noktaya** yönelen Augmented PN kullandım ve kilit başarısını 5 geometrik şartla doğruladım.

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/05_lock_criteria.webp" alt="4.0 Saniyelik Kilitlenme İçin 5 Geometrik Kriter" width="100%" />
      <br /><br />
      <strong>5 Geometrik Kilit Kriteri (4.0 sn)</strong><br />
      Hedef boyutu ≥ %5, hedef ve kilit merkezlerinin nişangah alanında olması, kapsama ≥ %90 ve merkez sapması sınırı 4.0 sn boyunca kesintisiz sağlanmalı.
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/06_guidance_pn.webp" alt="Pure Pursuit vs Augmented PN N=3.2" width="100%" />
      <br /><br />
      <strong>Augmented Proportional Navigation (N = 3.2)</strong><br />
      Bakış hattının dönüş hızını (LOS rate) ve hedefin kaçış ivmesini hesaba katarak virajı içeriden kesiyor ve kilit kopmasını önlüyor.
    </td>
  </tr>
</table>

<br />

## Mesafe Kontrolü ve Kaçış Stres Testi

Sadece doğru yöne dönmek yetmiyor; yaklaşma hızı iyi ayarlanmazsa avcı ya hedefe çarpıyor ya da geride kalıp kilit boyutunun altına düşüyor. Bunu **logaritmik oranlı hız kontrolü** ile çözdüm ve sistemi kendi yazdığım **kural tabanlı rakip ajan (Evader AI)** karşısında test ettim.

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/07_log_pid.webp" alt="Logaritmik Mesafe PID Kontrolü" width="100%" />
      <br /><br />
      <strong>Logaritmik Mesafe PID</strong><br />
      Mesafe hatasını <code>ln(w / w_ref)</code> üzerinden hesaplıyorum. Uzakta hızlı kapatıp yakın mesafede yumuşak frenleyerek çarpışmayı önlüyor.
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/08_evader_ai.webp" alt="Hedef İHA Otonom Kaçış Manevraları" width="100%" />
      <br /><br />
      <strong>Evader AI — 3 Aşamalı Stres Testi</strong><br />
      85 m içinde takip edildiğini fark eden av İHA sırayla <code>Evade Zigzag</code>, <code>Altitude Jink</code> ve 85° <code>Break Turn</code> kaçış manevraları yapıyor.
    </td>
  </tr>
</table>

<br />

---

<a id="canli-simulasyon"></a>

## Canlı 3B Simülasyon ve HUD Telemetrisi

Gazebo, ROS veya uçuş kontrolcüsü kurmadan da sistemi canlı deneyebilmek için `live_simulation.py` içinde etkileşimli bir 3B sentetik simülasyon hazırladım. Uçuş sırasında tek tuşla güdüm modunu değiştirip aradaki farkı anında görebiliyorum.

<p align="center">
  <img src="docs/images/09_live_telemetry.webp" alt="Otonom Uçuş ve Kilitlenme Telemetrisi Analizi" width="100%" />
</p>

<table width="100%">
  <tr>
    <td width="60%" valign="top">
      <img src="docs/images/live_hud_3d.png" alt="Canlı 3B HUD ve 2B Taktik Radar" width="100%" />
    </td>
    <td width="40%" valign="middle">
      <strong>Canlı Klavye Kontrolleri</strong><br /><br />
      <table>
        <tr><td><code>G</code></td><td>Güdümü canlı değiştir (<code>Augmented PN</code> ↔ <code>Pure Pursuit</code>)</td></tr>
        <tr><td><code>Space</code></td><td>Rakip İHA otonom kaçışını aç / kapat</td></tr>
        <tr><td><code>W</code> / <code>S</code></td><td>Rakip İHA'yı manuel tırmandır / alçalt</td></tr>
        <tr><td><code>A</code> / <code>D</code></td><td>Rakip İHA'yı manuel sola / sağa döndür</td></tr>
        <tr><td><code>F</code></td><td>Çerçevesiz tam ekran moduna geç / çık</td></tr>
        <tr><td><code>P</code></td><td>Simülasyonu duraklat / devam ettir</td></tr>
        <tr><td><code>R</code></td><td>Başlangıç konumlarına dön ve sıfırla</td></tr>
        <tr><td><code>Q</code></td><td>Simülasyondan çık</td></tr>
      </table>
    </td>
  </tr>
</table>

<br />

---

<a id="benchmark"></a>

## Deneysel Benchmark Sonuçları

Aynı 60 saniyelik (25 Hz · 1.500 adım) test koşulunda üç farklı senaryoyu `benchmark_simulation.py` ile ölçüp karşılaştırdım:

| Senaryo | Rakip Davranışı | Güdüm Algoritması | İlk 4 sn Kilit | Kesintisiz Kilit | Toplam Süre Oranı | Yaklaşma Sonrası Tutma | Kilit Kopması | 3B Açısal Hata (RMSE) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Senaryo A** | Düz Devriye (Patrol) | Klasik Pure Pursuit PID | 21.64 sn | 38.4 sn | %64.0 | %100 | 0 | 7.28° |
| **Senaryo B** | Kaçan Av (Evader AI) | Klasik Pure Pursuit PID | 17.80 sn | 14.6 sn | %24.4 | %34.6 | 7 | 16.11° |
| **Senaryo C (Önerilen)** | **Kaçan Av (Evader AI)** | **EKF + Augmented PN (N=3.2) + Log PID** | **18.20 sn** | **41.8 sn** | **%69.7** | **%100** | **0** | **10.69°** |

> [!NOTE]
> Benchmark testi rakip İHA **80 metre öndeyken** başlıyor (`live_simulation.py` canlı demosunda ise arama fazını da görebilmek için 108.7 m'den başlıyor). İlk **~14.2 saniye** mesafeyi kapatıp hedefi `%5` boyut eşiğine getirmekle, sonraki **4.0 saniye** ise ilk kilit sayacını doldurmakla geçiyor (`18.20 sn`). Kilit oturduktan sonra kalan **41.8 saniyenin tamamında (%100'ünde)** tek bir kopma olmadan hedef tutuluyor; aynı kaçışa karşı klasik takip (Senaryo B) ise 7 kez kilidi düşürüp %24.4'te kalıyor.

<table width="100%">
  <tr>
    <td width="55%" valign="top">
      <img src="docs/images/benchmark_results.png" alt="Benchmark Karşılaştırma Grafiği" width="100%" />
    </td>
    <td width="45%" valign="top">
      <img src="docs/images/trajectories_3d.png" alt="3B Uçuş Yörüngeleri" width="100%" />
    </td>
  </tr>
</table>

<br />

---

<a id="kurulum"></a>

## Kurulum ve Çalıştırma

### 1. Ortam Kurulumu

Python 3.10+ (3.11 ile test ettim) gerekiyor.

```powershell
# Windows (PowerShell)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Canlı 3B Simülasyon & Benchmark

```bash
# Etkileşimli 3B takip simülasyonu (Windows'ta Canli_Simulasyonu_Baslat.bat ile tek tıkla açılabilir)
python live_simulation.py

# 60 saniyelik 3 senaryolu benchmark ve grafik üretimi
python benchmark_simulation.py
```

### 3. ROS / ArduPilot SITL Entegrasyonu

Gazebo, ROS kamera topic'leri ve ArduPilot SITL araçları çalışır durumdayken ana görev kodu doğrudan başlatılabilir:

```bash
cd Savaşan_İHA_Görevi
python main.py --config config/default.yaml
```

<details>
<summary><strong>Proje Dizin Yapısı</strong></summary>

```text
.
├── live_simulation.py                  # Etkileşimli 3B sentetik takip simülasyonu
├── benchmark_simulation.py             # Senaryo A / B / C karşılaştırma scripti
├── Canli_Simulasyonu_Baslat.bat        # Windows tek tık simülasyon başlatıcı
├── requirements.txt                    # Python bağımlılıkları
├── docs/images/                        # Mimari, algılama, güdüm, benchmark görselleri ve simülasyon demosu
└── Savaşan_İHA_Görevi/
    ├── main.py                         # ROS / ArduPilot SITL kapalı döngü görev kodu
    ├── config/default.yaml             # Kamera, YOLO, EKF, kilit, PID/PN ve MAVLink ayarları
    ├── perception/                     # YOLOv11 dedektör, 6-durumlu EKF, kilit değerlendirici
    ├── control/                        # Augmented PN, görsel servo, logaritmik mesafe PID, MAVLink
    ├── mission/                        # 10-durumlu Mission FSM, arama desenleri, Evader AI
    ├── iol/                            # Kamera arayüzü ve gerçek zamanlı HUD katmanı
    └── models/model.pt                 # Eğitilmiş YOLOv11 ağırlıkları
```

</details>

<br />

> [!IMPORTANT]
> Bu çalışma bir araştırma ve simülasyon prototipidir. Sentetik ortamdaki sonuçlar doğrudan gerçek saha uçuşuna aktarılmamalıdır; gerçek İHA üzerinde kullanmadan önce lens kalibrasyonu, kamera ufuk düzeltmesi ve uçuş emniyet limitleri ayrıca doğrulanmalıdır.

<br />

---

<div align="center">
  <p>
    <strong>Bedirhan Örseloğlu</strong><br />
    <sub>Karadeniz Teknik Üniversitesi · Yapay Zeka ve Veri Mühendisliği · Otonom Zeki Sistemler</sub><br />
    <sub>Ders Sorumlusu: Dr. Öğr. Üyesi Ercüment Öztürk · Lisans: <a href="LICENSE">Apache-2.0</a></sub>
  </p>
</div>

"""
Savaşan İHA - Canlı Kapalı Döngü 3D Uçuş ve Hava Muharebesi Simülatörü
(Live Closed-Loop Synthetic Flight & Combat Simulator)

===============================================================================
🧑‍🏫 BU SİMÜLATÖR NEDİR VE NASIL ÇALIŞIR?
===============================================================================
Bu simülatörde HİÇBİR VİDEO KAYDI KULLANILMAZ!
Her şey anlık olarak, canlı fizik motoru ve 3D kamera projeksiyonu ile üretilir:

1. CANLI 3D UZAY (Fizik Motoru):
   - Av İHA ve Avcı İHA gökyüzünde 3 boyutlu koordinatlarda (X, Y, Z) uçarlar.
   - Av İHA, Akıllı Kaçış Algoritmasıyla (Evader AI) zikzaklar, ani irtifa değişimleri
     ve virajlar yapar (İsterseniz klavyeyle siz de kaçırabilirsiniz!).

2. CANLI KAMERA (3D -> 2D Pinhole Projeksiyonu):
   - Avcı İHA'nın burnunda sanal bir kamera vardır (FOV: 110° x 75°).
   - Av İHA'nın 3D konumu, avcının kamerasına canlı olarak iz düşürülür (Perspective Projection).
   - Anlık olarak gerçek bir kamera görüntüsü (frame) render edilir.

3. KAPALI DÖNGÜ KONTROL (Closed-Loop Control):
   - Bu canlı görüntü YOLO / EKF Tracker'a verilir.
   - Oransal Seyrüsefer (PN) kontrolcümüz anlık yönelme komutu (yaw_rate, Vz) üretir.
   - Bu komut Avcı İHA'nın fizik motoruna uygulanır ve Avcı İHA canlı olarak hedefin
     peşinden uçar!

KLAVYE KONTROLLERİ:
- [A] / [D] : Av İHA'yı canlı olarak Sağa / Sola kaçırın!
- [W] / [S] : Av İHA'yı canlı olarak Tırmandırın / Daldırın!
- [SPACE]   : Otonom Kaçış Zekasını (Evader AI) Aç / Kapat!
- [G]       : Güdüm Modunu Canlı Değiştir (PN <-> PURE_PURSUIT)!
- [R]       : Konumları ve takibi sıfırla!
- [Q]       : Çıkış
===============================================================================
"""

from __future__ import annotations

import math
import os
import sys
import time
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAVASAN_DIR = os.path.join(PROJECT_ROOT, "Savaşan_İHA_Görevi")
sys.path.insert(0, SAVASAN_DIR)

from core.config import Config
from core.logger import init_logger
from perception.tracker import SingleTargetTracker, TrackState
from perception.lock_evaluator import LockEvaluator
from control.visual_servo import VisualServo
from control.distance_controller import DistanceController
from mission.fsm import MissionFSM, MissionState
from iol.hud import HUD


class SimulatedUAV:
    """3 Boyutlu Kinematik İHA Modeli"""
    def __init__(self, x=0.0, y=0.0, z=100.0, yaw=0.0, speed=16.0, name="UAV"):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)  # İrtifa (metre)
        self.yaw = float(yaw)  # Radyan
        self.pitch = 0.0
        self.roll = 0.0
        self.speed = float(speed)  # m/s
        self.vz = 0.0  # m/s dikey hız
        self.name = name

    def update(self, dt: float, yaw_rate_deg: float = 0.0, vz_cmd: float = 0.0, speed_cmd: float = None):
        if speed_cmd is not None:
            self.speed = np.clip(speed_cmd, 10.0, 24.0)

        # Yaw güncelleme
        yaw_rate_rad = math.radians(np.clip(yaw_rate_deg, -55.0, 55.0))
        self.yaw += yaw_rate_rad * dt

        # Dikey hız güncelleme ve yumuşak yunuslama (pitch) açısı
        self.vz = np.clip(vz_cmd, -5.0, 5.0)
        self.z += self.vz * dt
        self.z = np.clip(self.z, 20.0, 200.0)
        target_pitch = math.atan2(self.vz, max(self.speed, 1.0)) * 1.15
        self.pitch += (target_pitch - self.pitch) * min(1.0, 6.0 * dt)

        # Konum güncelleme (Kuzey-Doğu düzlemi)
        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt


class SyntheticCameraSimulator:
    """3D Dünyayı Avcı Kamerasının Gözünden Canlı Render Eden Motor"""
    def __init__(self, width=1280, height=720, fov_h_deg=110.0, fov_v_deg=75.0):
        self.w = width
        self.h = height
        self.fov_h = math.radians(fov_h_deg)
        self.fov_v = math.radians(fov_v_deg)
        self.focal_x = (width / 2.0) / math.tan(self.fov_h / 2.0)
        self.focal_y = (height / 2.0) / math.tan(self.fov_v / 2.0)
        self.cx = width / 2.0
        self.cy = height / 2.0

        # Ön hesaplı dikey gökyüzü ve arazi gradyanları (hızlı ve yüksek kaliteli)
        y_idx = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        # Gökyüzü: üstte derin gök mavisi (BGR: 185,120,60) -> ufukta açık sisli mavi (232,205,175)
        sky_top = np.array([185.0, 120.0, 62.0], dtype=np.float32)
        sky_hor = np.array([232.0, 206.0, 178.0], dtype=np.float32)
        self._sky_col = np.clip(sky_top + (sky_hor - sky_top) * np.power(y_idx, 0.75), 0, 255).astype(np.uint8)[:, None, :]
        # Zemin: ufukta sisli yeşil (118,148,118) -> yakında koyu doğal yeşil (58,95,62)
        gnd_hor = np.array([118.0, 148.0, 118.0], dtype=np.float32)
        gnd_near = np.array([56.0, 92.0, 60.0], dtype=np.float32)
        self._gnd_col = np.clip(gnd_hor + (gnd_near - gnd_hor) * y_idx, 0, 255).astype(np.uint8)[:, None, :]

    def _draw_ground_grid(self, frame: np.ndarray, hunter: SimulatedUAV, horizon_y: int):
        """Avcı İHA'nın gerçek konum ve yönüne göre akan 3B perspektif arazi ızgarası."""
        grid_step = 40.0
        max_range = 320.0
        min_range = 14.0
        cos_y = math.cos(-hunter.yaw)
        sin_y = math.sin(-hunter.yaw)
        alt = max(hunter.z, 10.0)

        def project_world(wx: float, wy: float) -> Optional[Tuple[int, int]]:
            dx = wx - hunter.x
            dy = wy - hunter.y
            fwd = dx * cos_y - dy * sin_y
            rgt = dx * sin_y + dy * cos_y
            if fwd < min_range:
                return None
            px = int(self.cx + (rgt / fwd) * self.focal_x)
            py = int(horizon_y + (alt / fwd) * self.focal_y)
            return (px, py)

        base_x = math.floor(hunter.x / grid_step) * grid_step
        base_y = math.floor(hunter.y / grid_step) * grid_step
        grid_color = (92, 134, 96)

        # Sabit X çizgileri (Doğu-Batı boyunca uzanan şeritler)
        for ix in range(-8, 9):
            wx = base_x + ix * grid_step
            pts = []
            for iy in range(-8, 9):
                wy = base_y + iy * grid_step
                if (wx - hunter.x) ** 2 + (wy - hunter.y) ** 2 > max_range ** 2:
                    continue
                p = project_world(wx, wy)
                if p is not None and horizon_y < p[1] < self.h + 120:
                    pts.append(p)
                else:
                    if len(pts) >= 2:
                        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, grid_color, 1, cv2.LINE_AA)
                    pts = []
            if len(pts) >= 2:
                cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, grid_color, 1, cv2.LINE_AA)

        # Sabit Y çizgileri (Kuzey-Güney boyunca uzanan şeritler)
        for iy in range(-8, 9):
            wy = base_y + iy * grid_step
            pts = []
            for ix in range(-8, 9):
                wx = base_x + ix * grid_step
                if (wx - hunter.x) ** 2 + (wy - hunter.y) ** 2 > max_range ** 2:
                    continue
                p = project_world(wx, wy)
                if p is not None and horizon_y < p[1] < self.h + 120:
                    pts.append(p)
                else:
                    if len(pts) >= 2:
                        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, grid_color, 1, cv2.LINE_AA)
                    pts = []
            if len(pts) >= 2:
                cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, grid_color, 1, cv2.LINE_AA)

    def render_view(self, hunter: SimulatedUAV, prey: SimulatedUAV) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
        """
        Avcının gözünden gökyüzünü, akan 3B arazi ızgarasını ve Av İHA'yı canlı çizer.
        Dönen: (kamera_goruntusu, gercek_bbox)
        """
        horizon_y = int(np.clip(self.cy + math.tan(hunter.pitch) * self.focal_y, 0, self.h - 1))

        # 1. Dikey gökyüzü ve zemin gradyanı
        frame = np.empty((self.h, self.w, 3), dtype=np.uint8)
        if horizon_y > 0:
            sky_band = cv2.resize(self._sky_col, (1, horizon_y), interpolation=cv2.INTER_LINEAR)
            frame[:horizon_y, :] = sky_band
        if horizon_y < self.h:
            gnd_h = self.h - horizon_y
            gnd_band = cv2.resize(self._gnd_col, (1, gnd_h), interpolation=cv2.INTER_LINEAR)
            frame[horizon_y:, :] = gnd_band

        # 2. Akan 3B perspektif arazi ızgarası + yumuşak ufuk çizgisi
        self._draw_ground_grid(frame, hunter, horizon_y)
        cv2.line(frame, (0, horizon_y), (self.w, horizon_y), (170, 195, 185), 2, cv2.LINE_AA)

        # 3D Bağıl Konum (Hunter Body Frame)
        dx = prey.x - hunter.x
        dy = prey.y - hunter.y
        dz = prey.z - hunter.z  # Yukarı pozitif

        # Avcının heading açısına göre döndür (Body Frame)
        cos_y = math.cos(-hunter.yaw)
        sin_y = math.sin(-hunter.yaw)
        forward = dx * cos_y - dy * sin_y
        right = dx * sin_y + dy * cos_y
        up = dz

        bbox = None

        # Eğer hedef kameranın önündeyse (forward > 1m)
        if forward > 1.5:
            # Pinhole Kamera Perspektif İzdüşümü
            px = int(self.cx + (right / forward) * self.focal_x)
            py = int(self.cy - (up / forward) * self.focal_y)

            # Hedef ekran sınırları içindeyse
            if -100 <= px <= self.w + 100 and -100 <= py <= self.h + 100:
                # İHA'nın fiziksel boyutu (~1.8m kanat açıklığı)
                apparent_w = int((1.8 / forward) * self.focal_x)
                apparent_h = int((0.8 / forward) * self.focal_y)
                apparent_w = max(apparent_w, 8)
                apparent_h = max(apparent_h, 6)

                x1 = int(px - apparent_w / 2)
                y1 = int(py - apparent_h / 2)
                x2 = int(px + apparent_w / 2)
                y2 = int(py + apparent_h / 2)

                # Av İHA Silueti Çiz (Gerçekçi VTOL / Uçak gövdesi)
                self._draw_uav_model(frame, px, py, apparent_w, apparent_h, prey.yaw - hunter.yaw)

                # Ekran sınırlarına kırp
                bx1 = max(0, x1)
                by1 = max(0, y1)
                bx2 = min(self.w, x2)
                by2 = min(self.h, y2)
                if bx2 > bx1 and by2 > by1:
                    bbox = (bx1, by1, bx2, by2)

        return frame, bbox

    def _draw_uav_model(self, frame, cx, cy, w, h, rel_yaw):
        """Kamera görüntüsü üzerine gerçekçi bir VTOL İHA gövdesi ve kanatları çizer."""
        color_body = (50, 50, 50)     # Koyu gri gövde
        color_wing = (70, 70, 70)     # Kanatlar
        color_prop = (200, 50, 50)    # Kırmızı motor uçları

        # Gövde (elips/çizgi)
        cv2.ellipse(frame, (cx, cy), (max(w // 2, 4), max(h // 3, 2)), 0, 0, 360, color_body, -1)
        # Ana Kanat
        wing_span = int(w * 0.9)
        cv2.line(frame, (cx - wing_span // 2, cy), (cx + wing_span // 2, cy), color_wing, max(h // 4, 2))
        # Dikey Kuyruk
        cv2.line(frame, (cx, cy), (cx, cy - max(h // 2, 4)), color_body, max(w // 10, 2))
        # Motor Pervane Daireleri (VTOL Quad)
        m_offset_x = wing_span // 3
        m_offset_y = max(h // 3, 3)
        for dx in (-m_offset_x, m_offset_x):
            for dy in (-m_offset_y, m_offset_y):
                cv2.circle(frame, (cx + dx, cy + dy), max(w // 14, 2), color_prop, 1)


def draw_heading_tape(frame: np.ndarray, heading_deg: float):
    """Üst ortaya savaş uçağı tarzı kayan pusula şeridi (Heading Tape) çizer."""
    h, w = frame.shape[:2]
    bar_w, bar_h = 380, 40
    x0 = (w - bar_w) // 2
    y0 = 12

    sub = frame[y0:y0 + bar_h, x0:x0 + bar_w]
    bg = np.full_like(sub, (22, 26, 32))
    frame[y0:y0 + bar_h, x0:x0 + bar_w] = cv2.addWeighted(sub, 0.30, bg, 0.70, 0)
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (95, 115, 135), 1)

    hdg = heading_deg % 360.0
    px_per_deg = 3.2
    cx = x0 + bar_w // 2
    cardinals = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}

    start_deg = int(math.floor((hdg - 60.0) / 5.0) * 5)
    end_deg = int(math.ceil((hdg + 60.0) / 5.0) * 5)
    for d in range(start_deg, end_deg + 1, 5):
        diff = d - hdg
        px = int(cx + diff * px_per_deg)
        if px <= x0 + 6 or px >= x0 + bar_w - 6:
            continue
        norm_d = d % 360
        is_major = (norm_d % 15 == 0)
        tick_h = 9 if is_major else 5
        cv2.line(frame, (px, y0 + bar_h - tick_h), (px, y0 + bar_h - 1), (190, 215, 235), 1, cv2.LINE_AA)
        if abs(px - cx) >= 38:
            if norm_d in cardinals:
                lbl = cardinals[norm_d]
                cv2.putText(frame, lbl, (px - 6 * len(lbl) // 2 - 2, y0 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 230, 255), 1, cv2.LINE_AA)
            elif norm_d % 30 == 0:
                lbl = f"{norm_d:03d}"
                cv2.putText(frame, lbl, (px - 11, y0 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 205, 220), 1, cv2.LINE_AA)

    # Merkez yön göstergesi ve dijital açı kutusu
    tri = np.array([[cx, y0 + bar_h - 1], [cx - 5, y0 + bar_h + 6], [cx + 5, y0 + bar_h + 6]], dtype=np.int32)
    cv2.fillPoly(frame, [tri], (0, 225, 255))
    box_w = 54
    cv2.rectangle(frame, (cx - box_w // 2, y0 + 2), (cx + box_w // 2, y0 + 22), (18, 28, 40), -1)
    cv2.rectangle(frame, (cx - box_w // 2, y0 + 2), (cx + box_w // 2, y0 + 22), (0, 225, 255), 1)
    cv2.putText(frame, f"{int(round(hdg)) % 360:03d}", (cx - 14, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)


def draw_altitude_tape(frame: np.ndarray, hunter: SimulatedUAV, prey: SimulatedUAV):
    """Sağ orta kenara savaş uçağı tarzı kayan dikey irtifa şeridi (Altitude Tape) çizer."""
    h, w = frame.shape[:2]
    bar_w, bar_h = 64, 196
    x0 = w - bar_w - 16
    y0 = 284
    cy = y0 + bar_h // 2

    sub = frame[y0:y0 + bar_h, x0:x0 + bar_w]
    bg = np.full_like(sub, (22, 30, 42))
    frame[y0:y0 + bar_h, x0:x0 + bar_w] = cv2.addWeighted(sub, 0.30, bg, 0.70, 0)
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (85, 130, 165), 1)

    cv2.putText(frame, "IRTIFA", (x0 + 12, y0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 225, 255), 1, cv2.LINE_AA)

    alt = hunter.z
    px_per_m = 3.2  # +/- 26 m görünür aralık
    min_alt = int(math.floor((alt - 28.0) / 5.0) * 5)
    max_alt = int(math.ceil((alt + 28.0) / 5.0) * 5)
    for a in range(min_alt, max_alt + 1, 5):
        if a < 0:
            continue
        py = int(cy - (a - alt) * px_per_m)
        if py <= y0 + 20 or py >= y0 + bar_h - 22:
            continue
        is_major = (a % 10 == 0)
        tick_w = 10 if is_major else 5
        cv2.line(frame, (x0 + 1, py), (x0 + 1 + tick_w, py), (190, 215, 235), 1, cv2.LINE_AA)
        if is_major and abs(py - cy) >= 16:
            cv2.putText(frame, f"{a:3d}", (x0 + 16, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (190, 205, 220), 1, cv2.LINE_AA)

    # Av İHA irtifa işareti (turuncu üçgen)
    prey_py = int(np.clip(cy - (prey.z - alt) * px_per_m, y0 + 22, y0 + bar_h - 24))
    p_tri = np.array([[x0 - 1, prey_py], [x0 - 8, prey_py - 5], [x0 - 8, prey_py + 5]], dtype=np.int32)
    cv2.fillPoly(frame, [p_tri], (40, 140, 255))

    # Merkez mevcut irtifa kutusu
    cv2.rectangle(frame, (x0 + 3, cy - 11), (x0 + bar_w - 3, cy + 11), (18, 28, 40), -1)
    cv2.rectangle(frame, (x0 + 3, cy - 11), (x0 + bar_w - 3, cy + 11), (0, 225, 255), 1)
    cv2.putText(frame, f"{alt:5.1f}", (x0 + 8, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    # Dikey hız (tırmanış/dalış) göstergesi
    vz = hunter.vz
    if vz > 0.25:
        v_col, v_txt = (100, 240, 130), f"+{vz:.1f}m/s"
    elif vz < -0.25:
        v_col, v_txt = (70, 150, 255), f"{vz:.1f}m/s"
    else:
        v_col, v_txt = (180, 195, 210), " 0.0m/s"
    cv2.putText(frame, v_txt, (x0 + 6, y0 + bar_h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, v_col, 1, cv2.LINE_AA)


def draw_mini_radar(
    frame: np.ndarray,
    hunter: SimulatedUAV,
    prey: SimulatedUAV,
    hunter_trail: list,
    prey_trail: list,
    fov_h_deg: float = 110.0,
):
    """Sağ alt köşeye avcı merkezli (heading-up) canlı 2B taktik radar çizer."""
    h, w = frame.shape[:2]
    rw, rh = 280, 210
    rx = w - rw - 16
    ry = h - rh - 16

    sub = frame[ry:ry + rh, rx:rx + rw]
    bg = np.full_like(sub, (18, 24, 30))
    frame[ry:ry + rh, rx:rx + rw] = cv2.addWeighted(sub, 0.25, bg, 0.75, 0)
    cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (85, 130, 165), 1)

    cv2.putText(frame, "CANLI 2B TAKTIK RADAR (120m)", (rx + 10, ry + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 225, 255), 1, cv2.LINE_AA)

    rcx = rx + rw // 2
    rcy = ry + rh // 2 + 12
    radar_r = 76
    max_range_m = 120.0
    scale = radar_r / max_range_m

    # Menzil çemberleri ve eksenler
    cv2.circle(frame, (rcx, rcy), radar_r, (55, 80, 95), 1, cv2.LINE_AA)
    cv2.circle(frame, (rcx, rcy), radar_r // 2, (45, 65, 78), 1, cv2.LINE_AA)
    cv2.line(frame, (rcx - radar_r, rcy), (rcx + radar_r, rcy), (40, 58, 70), 1)
    cv2.line(frame, (rcx, rcy - radar_r), (rcx, rcy + radar_r), (40, 58, 70), 1)

    # Kamera görüş konisi (heading-up: yukarı = avcının önü)
    half_fov = math.radians(fov_h_deg / 2.0)
    cone_pts = np.array([
        [rcx, rcy],
        [int(rcx - radar_r * math.sin(half_fov)), int(rcy - radar_r * math.cos(half_fov))],
        [int(rcx + radar_r * math.sin(half_fov)), int(rcy - radar_r * math.cos(half_fov))],
    ], dtype=np.int32)
    cone_overlay = frame.copy()
    cv2.fillPoly(cone_overlay, [cone_pts], (90, 175, 255))
    cv2.addWeighted(cone_overlay, 0.16, frame, 0.84, 0, dst=frame)
    cv2.line(frame, (rcx, rcy), tuple(cone_pts[1]), (90, 180, 230), 1, cv2.LINE_AA)
    cv2.line(frame, (rcx, rcy), tuple(cone_pts[2]), (90, 180, 230), 1, cv2.LINE_AA)

    cos_y = math.cos(-hunter.yaw)
    sin_y = math.sin(-hunter.yaw)

    def world_to_radar(wx: float, wy: float) -> Tuple[int, int]:
        dx = wx - hunter.x
        dy = wy - hunter.y
        fwd = dx * cos_y - dy * sin_y
        rgt = dx * sin_y + dy * cos_y
        px = int(np.clip(rcx + rgt * scale, rx + 8, rx + rw - 8))
        py = int(np.clip(rcy - fwd * scale, ry + 26, ry + rh - 24))
        return (px, py)

    # Uçuş izleri
    if len(hunter_trail) >= 2:
        h_pts = np.array([world_to_radar(x, y) for x, y in hunter_trail], dtype=np.int32)
        cv2.polylines(frame, [h_pts], False, (255, 195, 65), 1, cv2.LINE_AA)
    if len(prey_trail) >= 2:
        p_pts = np.array([world_to_radar(x, y) for x, y in prey_trail], dtype=np.int32)
        cv2.polylines(frame, [p_pts], False, (60, 130, 255), 2, cv2.LINE_AA)

    # Av İHA noktası ve yön oku
    ppx, ppy = world_to_radar(prey.x, prey.y)
    cv2.circle(frame, (ppx, ppy), 5, (60, 90, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (ppx, ppy), 7, (120, 175, 255), 1, cv2.LINE_AA)

    # Avcı İHA üçgeni (merkezde yukarı bakar)
    h_tri = np.array([[rcx, rcy - 8], [rcx - 6, rcy + 6], [rcx + 6, rcy + 6]], dtype=np.int32)
    cv2.fillPoly(frame, [h_tri], (255, 210, 60))

    # Alt kısa lejant
    cv2.putText(frame, "Mavi: Avci (Biz)   Turuncu: Av IHA", (rx + 14, ry + rh - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (205, 220, 232), 1, cv2.LINE_AA)


def run_live_simulation():
    """Canlı Kapalı Döngü Simülasyonu Başlatır"""
    init_logger(console=True)
    cfg_path = os.path.join(SAVASAN_DIR, "config", "default.yaml")
    cfg = Config.from_yaml(cfg_path)

    print("=" * 70)
    print("🚀 CANLI VE İNTERAKTİF SAVAŞAN İHA SİMÜLATÖRÜ BAŞLATILIYOR")
    print("🎮 Kontroller: [W/A/S/D] Manuel | [SPACE] Oto-Kaçış | [G] Güdüm | [P] Duraklat | [R] Sıfırla | [Q] Çık")
    print("=" * 70)

    # 1. 3D İHA'ları Başlat (~109 m mesafe, Avcı sola dönük başlar -> önce Arama -> Tespit -> 85m Kaçış)
    hunter = SimulatedUAV(x=0.0, y=0.0, z=100.0, yaw=-math.radians(100.0), speed=16.5, name="AVCI")
    prey = SimulatedUAV(x=108.0, y=12.0, z=100.0, yaw=0.0, speed=13.5, name="AV")

    camera_sim = SyntheticCameraSimulator(
        width=cfg.camera.frame_width,
        height=cfg.camera.frame_height,
        fov_h_deg=cfg.camera.horizontal_fov_deg,
        fov_v_deg=cfg.camera.vertical_fov_deg,
    )

    # 2. Otonom Algoritma Katmanları
    tracker = SingleTargetTracker(
        gate_threshold=cfg.tracker.gate_threshold,
        frame_width=cfg.camera.frame_width,
        frame_height=cfg.camera.frame_height,
    )

    lock_eval = LockEvaluator(
        frame_width=cfg.camera.frame_width,
        frame_height=cfg.camera.frame_height,
        target_area_margin_x=0.35,  # Daraltilmis deneme: yatayda ortadaki %30 (orijinal: 0.25)
        target_area_margin_y=0.22,  # Daraltilmis deneme: dikeyde ortadaki %56 (orijinal: 0.10)
        lock_rect_padding=0.16,
        min_target_size_ratio=cfg.lock.min_target_size_ratio,
        min_coverage_ratio=cfg.lock.min_coverage_ratio,
        max_center_offset_ratio=cfg.lock.max_center_offset_ratio,
        required_lock_duration=cfg.lock.required_lock_duration,
        hold_grace_time=cfg.lock.hold_grace_time,
        bbox_scale_factor=getattr(cfg.lock, "bbox_scale_factor", 0.80),
    )

    servo = VisualServo(
        frame_width=cfg.camera.frame_width,
        frame_height=cfg.camera.frame_height,
        max_yaw_rate=55.0,
        max_yaw_delta=float(getattr(cfg.control, "max_yaw_delta", 28.0)),
        guidance_mode=str(getattr(cfg.control, "guidance_mode", "PN")),
        pn_gain=float(getattr(cfg.control, "pn_gain", 3.2)),
        lead_time=float(getattr(cfg.control, "lead_time", 0.30)),
        horizontal_fov_deg=cfg.camera.horizontal_fov_deg,
        vertical_fov_deg=cfg.camera.vertical_fov_deg,
    )

    dist_ctrl = DistanceController(
        frame_width=cfg.camera.frame_width,
        frame_height=cfg.camera.frame_height,
        fwd_kp=float(getattr(cfg.control, "fwd_kp", 3.5)),
        fwd_ki=float(getattr(cfg.control, "fwd_ki", 0.15)),
        fwd_kd=float(getattr(cfg.control, "fwd_kd", 0.8)),
        max_forward_speed=3.5,
        max_reverse_speed=2.5,
        desired_width_ratio=0.044,
        max_speed_delta=0.6,
    )

    fsm = MissionFSM(detection_confirm_time=0.2)
    fsm.trigger_takeoff()
    fsm.trigger_takeoff_complete()

    hud = HUD(
        frame_width=cfg.camera.frame_width,
        frame_height=cfg.camera.frame_height,
        target_area=lock_eval.target_area,
    )

    # Simülasyon Döngüsü (30 FPS)
    dt = 0.033
    auto_evade = True
    evade_timer = 0.0
    evade_turn_rate = 0.0
    evade_vz = 0.0
    manual_turn_rate = 0.0
    manual_vz = 0.0
    manual_turn_until = 0.0
    manual_vz_until = 0.0
    prey_mode = "PATROL"
    prey_evasion_started_at = None
    prey_evasion_phase = -1
    prey_last_evasion_switch = 0.0
    prey_target_heading = prey.yaw
    prey_target_altitude = prey.z
    prey_patrol_center = (prey.x, prey.y + 80.0)
    search_scan_direction = +1.0
    search_scan_switch_at = 0.0

    win_name = "Savasan IHA - CANLI 3D KAPALI DONGU SIMULATORU"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, cfg.camera.frame_width, cfg.camera.frame_height)
    is_fullscreen = False

    def show_crisp(img: np.ndarray):
        """Windows HighGUI'nin pikselli yakın-komşu büyütmesi yerine kaliteli kübik ölçekleme uygular."""
        out = img
        try:
            _, _, win_w, win_h = cv2.getWindowImageRect(win_name)
            if win_w > 0 and win_h > 0 and (win_w != img.shape[1] or win_h != img.shape[0]):
                interp = cv2.INTER_CUBIC if win_w > img.shape[1] else cv2.INTER_AREA
                out = cv2.resize(img, (win_w, win_h), interpolation=interp)
        except Exception:
            pass
        cv2.imshow(win_name, out)
    sim_time = 0.0
    total_locks = 0
    event_banner_text = ""
    event_banner_bg = (0, 110, 0)
    event_banner_border = (80, 255, 120)
    event_banner_until = 0.0
    prev_fsm_state = fsm.state
    paused = False
    last_hud_frame = None
    hunter_trail = []
    prey_trail = []

    def reset_scenario():
        nonlocal fsm, total_locks, event_banner_until, prey_mode, prey_evasion_started_at
        nonlocal prey_evasion_phase, prey_last_evasion_switch, prey_target_heading
        nonlocal prey_target_altitude, prey_patrol_center, search_scan_direction
        nonlocal search_scan_switch_at, prev_fsm_state, evade_timer
        nonlocal manual_turn_rate, manual_vz, manual_turn_until, manual_vz_until
        hunter.x, hunter.y, hunter.z = 0.0, 0.0, 100.0
        hunter.yaw, hunter.pitch, hunter.vz, hunter.speed = -math.radians(100.0), 0.0, 0.0, 16.5
        prey.x, prey.y, prey.z = 108.0, 12.0, 100.0
        prey.yaw, prey.pitch, prey.vz, prey.speed = 0.0, 0.0, 0.0, 13.5
        tracker.reset()
        lock_eval.reset()
        servo.reset()
        fsm = MissionFSM(detection_confirm_time=0.2)
        fsm.trigger_takeoff()
        fsm.trigger_takeoff_complete()
        prev_fsm_state = fsm.state
        total_locks = 0
        event_banner_until = 0.0
        evade_timer = 0.0
        manual_turn_rate = 0.0
        manual_vz = 0.0
        manual_turn_until = 0.0
        manual_vz_until = 0.0
        prey_mode = "PATROL"
        prey_evasion_started_at = None
        prey_evasion_phase = -1
        prey_last_evasion_switch = 0.0
        prey_target_heading = prey.yaw
        prey_target_altitude = prey.z
        prey_patrol_center = (prey.x, prey.y + 80.0)
        search_scan_direction = +1.0
        search_scan_switch_at = 0.0
        hunter_trail.clear()
        prey_trail.clear()

    while True:
        if paused:
            if last_hud_frame is not None:
                paused_view = last_hud_frame.copy()
                cv2.rectangle(paused_view, (470, 62), (810, 98), (22, 26, 32), -1)
                cv2.rectangle(paused_view, (470, 62), (810, 98), (0, 220, 255), 2)
                cv2.putText(paused_view, "DURAKLATILDI  (Devam: [P])", (492, 86),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 235, 255), 2, cv2.LINE_AA)
                show_crisp(paused_view)
            kp = cv2.waitKey(30) & 0xFF
            if kp in (ord("p"), ord("P")):
                paused = False
            elif kp in (ord("q"), ord("Q")):
                break
            elif kp in (ord("r"), ord("R")):
                paused = False
                reset_scenario()
            continue

        sim_time += dt

        # -------------------------------------------------------------
        # 1. AV İHA HAREKETİ (Otonom Akıllı Kaçış veya Klavye WASD)
        # -------------------------------------------------------------
        # Windows'ta basılı tutulan W/A/S/D tuşlarını anlık okuyarak akıcı kontrol sağla
        if sys.platform == "win32":
            try:
                import ctypes
                user32 = ctypes.windll.user32
                w_down = bool(user32.GetAsyncKeyState(0x57) & 0x8000)
                s_down = bool(user32.GetAsyncKeyState(0x53) & 0x8000)
                a_down = bool(user32.GetAsyncKeyState(0x41) & 0x8000)
                d_down = bool(user32.GetAsyncKeyState(0x44) & 0x8000)
                if w_down or s_down or a_down or d_down:
                    auto_evade = False
                if a_down and not d_down:
                    manual_turn_rate = -55.0
                    manual_turn_until = sim_time + 0.12
                elif d_down and not a_down:
                    manual_turn_rate = +55.0
                    manual_turn_until = sim_time + 0.12
                if w_down and not s_down:
                    manual_vz = +5.0
                    manual_vz_until = sim_time + 0.12
                elif s_down and not w_down:
                    manual_vz = -5.0
                    manual_vz_until = sim_time + 0.12
            except Exception:
                pass

        evade_turn_rate = 0.0
        evade_vz = 0.0
        prey_speed_cmd = 15.0
        if auto_evade:
            evade_timer += dt

            # Mirror the project SmartPreyPilot: threat must be close and in
            # the prey's rear cone. Then run 3-second S-turn / altitude / break
            # phases at the configured 20 m/s evasion speed.
            hunter_dx = hunter.x - prey.x
            hunter_dy = hunter.y - prey.y
            threat_distance = math.sqrt(
                hunter_dx * hunter_dx + hunter_dy * hunter_dy + (hunter.z - prey.z) ** 2
            )
            threat_bearing = math.atan2(hunter_dy, hunter_dx)
            threat_angle = abs((threat_bearing - prey.yaw + math.pi) % (2.0 * math.pi) - math.pi)
            rear_threat = threat_angle > math.pi - math.radians(70.0)
            threat_detected = threat_distance <= 85.0 and rear_threat

            if threat_detected and prey_evasion_started_at is None:
                prey_evasion_started_at = evade_timer
                prey_evasion_phase = -1
                prey_last_evasion_switch = evade_timer - 3.0
                event_banner_text = f"AV IHA BIZI FARK ETTI ({threat_distance:.0f}m < 85m)! KACIS BASLADI"
                event_banner_bg = (0, 75, 165)
                event_banner_border = (0, 200, 255)
                event_banner_until = sim_time + 2.6
                print(f"⚠️ AV İHA BİZİ FARK ETTİ ({threat_distance:.1f} m <= 85 m)! Otonom kaçış başladı.")

            if (
                prey_evasion_started_at is not None
                and not threat_detected
                and evade_timer - prey_evasion_started_at > 12.0
            ):
                prey_evasion_started_at = None
                prey_evasion_phase = -1
                prey_mode = "PATROL"

            if prey_evasion_started_at is not None:
                # In this synthetic pursuit scene the hunter is capped at 16 m/s.
                # Keep the prey maneuvering while allowing a physically possible intercept.
                prey_speed_cmd = 14.0
                if evade_timer - prey_last_evasion_switch >= 3.0:
                    prey_evasion_phase = (prey_evasion_phase + 1) % 4
                    prey_last_evasion_switch = evade_timer
                    turn_offsets_deg = (45.0, 0.0, -50.0, 85.0)
                    prey_target_heading = prey.yaw + math.radians(turn_offsets_deg[prey_evasion_phase])
                    previous_mode = prey_mode

                    if prey_evasion_phase == 0:
                        prey_mode = "EVADE_ZIGZAG"
                        prey_target_altitude = 100.0
                    elif prey_evasion_phase == 1:
                        prey_mode = "EVADE_ALT"
                        prey_target_altitude = 80.0 if prey_target_altitude >= 95.0 else 125.0
                    elif prey_evasion_phase == 2:
                        prey_mode = "EVADE_ZIGZAG"
                    else:
                        prey_mode = "BREAK_TURN"

                    if prey_mode != previous_mode:
                        print(f"🛩️ Av manevrası: {prey_mode} (tehdit {threat_distance:.0f} m)")

                heading_error = (prey_target_heading - prey.yaw + math.pi) % (2.0 * math.pi) - math.pi
                evade_turn_rate = float(np.clip(math.degrees(heading_error) * 1.8, -50.0, 50.0))
                evade_vz = float(np.clip((prey_target_altitude - prey.z) * 0.45, -4.0, 4.0))
            else:
                # Native LOITER approximation: stable ~80 m radius patrol.
                center_bearing = math.atan2(prey_patrol_center[1] - prey.y, prey_patrol_center[0] - prey.x)
                patrol_heading = center_bearing - math.pi / 2.0
                heading_error = (patrol_heading - prey.yaw + math.pi) % (2.0 * math.pi) - math.pi
                evade_turn_rate = float(np.clip(math.degrees(heading_error) * 1.2, -25.0, 25.0))
        else:
            # Manuel klavye kontrolü (WASD): yüksek çeviklikle kilidi bozma testi
            if sim_time <= manual_turn_until:
                evade_turn_rate = manual_turn_rate
            if sim_time <= manual_vz_until:
                evade_vz = manual_vz
            prey_speed_cmd = 16.5

        prey.update(
            dt,
            yaw_rate_deg=evade_turn_rate,
            vz_cmd=evade_vz,
            speed_cmd=prey_speed_cmd,
        )

        # -------------------------------------------------------------
        # 2. CANLI KAMERA GÖRÜNTÜSÜ OLUŞTURMA (3D -> 2D Rendering)
        # -------------------------------------------------------------
        live_frame, true_bbox = camera_sim.render_view(hunter, prey)

        # -------------------------------------------------------------
        # 3. YAPAY ZEKA VE KALMAN TAKİPÇİSİ (SENSE & ESTIMATE)
        # -------------------------------------------------------------
        detections = []
        best_det_bbox = None
        if true_bbox is not None:
            # Kameranın tespitine hafif sensör gürültüsü ekle
            noise_x = int(np.random.normal(0, 1.2))
            noise_y = int(np.random.normal(0, 1.2))
            det_b = (
                max(0, true_bbox[0] + noise_x),
                max(0, true_bbox[1] + noise_y),
                min(cfg.camera.frame_width, true_bbox[2] + noise_x),
                min(cfg.camera.frame_height, true_bbox[3] + noise_y),
            )
            # Gerçekçi dinamik tespit güveni: hedef boyutuna, merkeze yakınlığa ve hafif sensör gürültüsüne bağlı
            det_w = float(det_b[2] - det_b[0])
            det_cx = 0.5 * (det_b[0] + det_b[2])
            det_cy = 0.5 * (det_b[1] + det_b[3])
            size_factor = min(1.0, det_w / 70.0)
            center_dist = math.hypot(
                (det_cx - cfg.camera.frame_width * 0.5) / (cfg.camera.frame_width * 0.5),
                (det_cy - cfg.camera.frame_height * 0.5) / (cfg.camera.frame_height * 0.5),
            )
            dyn_conf = 0.62 + 0.30 * size_factor - 0.10 * min(1.0, center_dist) + float(np.random.normal(0.0, 0.015))
            dyn_conf = float(np.clip(dyn_conf, 0.45, 0.97))

            from collections import namedtuple
            DetMock = namedtuple("DetMock", ["bbox", "confidence", "cls_id"])
            detections.append(DetMock(bbox=det_b, confidence=dyn_conf, cls_id=1))
            best_det_bbox = np.array(det_b, dtype=float)

        now = sim_time
        track_result = tracker.update(detections, now)
        has_detection = len(detections) > 0

        effective_bbox = None
        if track_result.state in (TrackState.CONFIRMED, TrackState.COASTING):
            effective_bbox = track_result.bbox
        elif best_det_bbox is not None:
            effective_bbox = best_det_bbox

        # -------------------------------------------------------------
        # 4. KİLİTLENME DEĞERLENDİRME VE FSM GÜNCELLEMESİ (DECIDE)
        # -------------------------------------------------------------
        # Sentetik kamerada gerçek bbox elimizde olduğundan kilidi filtrelenmiş
        # kutuyla değil güncel ölçümle değerlendir. Aksi halde EKF'nin yavaş
        # küçülen kutusu, uzaklaşan hedefte kilidi gerçekte olduğundan uzun tutar.
        ekf_lock_bbox = None
        if best_det_bbox is not None and effective_bbox is not None:
            ekf_lock_bbox = 0.35 * np.asarray(effective_bbox, dtype=float) + 0.65 * best_det_bbox
        lock_status = lock_eval.evaluate(best_det_bbox, now, lock_bbox=ekf_lock_bbox)
        fsm.update(
            track_state=track_result.state,
            has_detection=has_detection,
            lock_progress=lock_status.lock_progress,
            is_locked=lock_status.is_locked,
            now=now,
        )

        # -------------------------------------------------------------
        # 5. AVCI KONTROL VE HAREKET (ACT - Kapalı Döngü Otopilot)
        # -------------------------------------------------------------
        # Hedef ile avcı arasındaki gerçek 3D açı ve mesafe (Radar / Global Kestirim)
        dx_global = prey.x - hunter.x
        dy_global = prey.y - hunter.y
        dz_global = prey.z - hunter.z
        rel_3d_dist = math.sqrt(dx_global**2 + dy_global**2 + dz_global**2)
        prey_bearing = math.atan2(dy_global, dx_global)
        bearing_diff_deg = math.degrees(
            (prey_bearing - hunter.yaw + math.pi) % (2.0 * math.pi) - math.pi
        )

        hunter_yaw_rate = 0.0
        hunter_vz = 0.0
        hunter_speed = 16.0

        if effective_bbox is not None:
            # A) HEDEF KADRAJDA: Hassas Görsel Servo & Oransal Seyrüsefer (PN)
            cx = (effective_bbox[0] + effective_bbox[2]) / 2.0
            cy = (effective_bbox[1] + effective_bbox[3]) / 2.0
            bw = effective_bbox[2] - effective_bbox[0]
            # Hedef kadrajdan çıkarsa en son görüldüğü tarafa doğru 360° tarama yap
            search_scan_direction = -1.0 if cx < (cfg.camera.frame_width * 0.5) else +1.0

            raw_cx = (best_det_bbox[0] + best_det_bbox[2]) / 2.0 if best_det_bbox is not None else None
            servo_cmd = servo.compute(
                target_cx=cx,
                target_cy=cy,
                target_vx=track_result.velocity[0],
                target_vy=track_result.velocity[1],
                bbox_width=bw,
                now=now,
                hunter_yaw_deg=math.degrees(hunter.yaw),
                meas_cx=raw_cx,
            )
            hunter_yaw_rate = servo_cmd.yaw_rate
            # VisualServo.vz, araç katmanındaki NED işaretini kullanır
            # (negatif tırmanış); sentetik modelde z yukarı pozitif olduğundan
            # simülasyon eksenine dönüştür.
            hunter_vz = -servo_cmd.vz

            # Logaritmik Mesafe Kontrolcüsü (DistanceController) ile pürüzsüz hız ayarı
            speed_offset = dist_ctrl.compute(
                bbox_width=bw,
                x_error=servo_cmd.x_error,
                y_error=servo_cmd.y_error,
                dt=dt,
            )
            hunter_speed = float(np.clip(prey.speed + speed_offset, 12.0, 17.5))
        else:
            # Hedef kadraj dışındaysa 2 saniyede geri dönüp sıkışmak yerine
            # son görülen yönde kesintisiz 360° arama dönüşü yap (hedef arkadaysa bile kesin bulur)
            hunter_yaw_rate = 48.0 * search_scan_direction
            hunter_vz = float(np.clip((100.0 - hunter.z) * 0.35, -2.5, 2.5))
            hunter_speed = 14.5

        # Avcı İHA'nın fizik motorunu canlı güncelle (Kapalı döngü!)
        hunter.update(dt, yaw_rate_deg=hunter_yaw_rate, vz_cmd=hunter_vz, speed_cmd=hunter_speed)

        # Mini radar uçuş izlerini güncelle (son ~4 sn)
        hunter_trail.append((hunter.x, hunter.y))
        prey_trail.append((prey.x, prey.y))
        if len(hunter_trail) > 130:
            hunter_trail.pop(0)
        if len(prey_trail) > 130:
            prey_trail.pop(0)

        # -------------------------------------------------------------
        # 6. CANLI HUD VE TELEMETRİ GÖRSELLEŞTİRME
        # -------------------------------------------------------------
        # Gerçek 3D mesafe hesabı
        rel_3d_dist = math.sqrt((prey.x - hunter.x)**2 + (prey.y - hunter.y)**2 + (prey.z - hunter.z)**2)
        # Görev geçiş bildirimleri (Arama -> Tespit -> 85m Kaçış -> Kilitlenme)
        if prev_fsm_state == MissionState.SEARCH and fsm.state in (MissionState.DETECTED, MissionState.INTERCEPT):
            event_banner_text = f"HEDEF TESPIT EDILDI ({rel_3d_dist:.0f}m)! YONELIM BASLADI"
            event_banner_bg = (125, 65, 10)
            event_banner_border = (255, 220, 90)
            event_banner_until = sim_time + 2.2
        prev_fsm_state = fsm.state

        # Kilit tamamlandığında simülasyonu dondurmadan üst şeritte bildir ve akıcı devam et
        if lock_status.just_locked:
            total_locks += 1
            event_banner_text = f"KILITLENME BASARILI!  (Toplam Kilit: {total_locks})"
            event_banner_bg = (0, 110, 0)
            event_banner_border = (80, 255, 120)
            event_banner_until = sim_time + 2.6
            print(f"✓ KILITLENME BASARILI (#{total_locks})! Takip kesintisiz devam ediyor...")
            lock_eval.reset()

        prey_behavior_labels = {
            "PATROL": "Devriye (Sakin)",
            "EVADE_ZIGZAG": "Kacis: Zikzak",
            "EVADE_ALT": "Kacis: Irtifa",
            "BREAK_TURN": "Kacis: Sert Viraj",
        }
        prey_label = prey_behavior_labels.get(prey_mode, prey_mode) if auto_evade else "Manuel (Klavye)"

        hud_frame = hud.draw(
            frame=live_frame,
            mission_state=fsm.state,
            lock_status=lock_status,
            track_bbox=effective_bbox,
            raw_bbox=best_det_bbox,
            track_confidence=track_result.confidence,
            fps=1.0 / dt,
            mission_elapsed=evade_timer,
            vehicle_mode="FBWA (Canli Fizik)",
            altitude_m=hunter.z,
            airspeed_mps=hunter.speed,
            groundspeed_mps=hunter.speed,
            guidance_mode=servo.guidance_mode,
            prey_behavior=prey_label,
            target_distance_m=rel_3d_dist,
            show_lock_modal=False,
            show_legend=False,
            total_locks=total_locks,
            auto_evade=auto_evade,
        )

        # Üst orta: Savaş uçağı pusula şeridi (Heading Tape)
        draw_heading_tape(hud_frame, math.degrees(hunter.yaw))

        # Sağ orta: Kayan dikey irtifa şeridi (Altitude Tape + tırmanış/dalış hızı)
        draw_altitude_tape(hud_frame, hunter, prey)

        # Sağ alt: Canlı 2B taktik radar (Avcı, Av, görüş konisi ve uçuş izleri)
        draw_mini_radar(
            hud_frame,
            hunter=hunter,
            prey=prey,
            hunter_trail=hunter_trail,
            prey_trail=prey_trail,
            fov_h_deg=cfg.camera.horizontal_fov_deg,
        )

        # Dinamik görev / olay bildirim şeridi (pusulanın altında ortalanmış)
        if sim_time <= event_banner_until and event_banner_text:
            (tw, _), _ = cv2.getTextSize(event_banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            bw_box = tw + 36
            bx0 = (cfg.camera.frame_width - bw_box) // 2
            cv2.rectangle(hud_frame, (bx0, 62), (bx0 + bw_box, 100), event_banner_bg, -1)
            cv2.rectangle(hud_frame, (bx0, 62), (bx0 + bw_box, 100), event_banner_border, 2)
            cv2.putText(hud_frame, event_banner_text, (bx0 + 18, 87),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

        # -------------------------------------------------------------
        # 6.B HEDEF KADRAJ DIŞINDAYSA: YÖN VE RADAR GÖSTERGESİ
        # -------------------------------------------------------------
        if effective_bbox is None:
            if bearing_diff_deg < 0:
                radar_msg = f"<< ARAMA TARAMASI - HEDEF SOLDA ({abs(bearing_diff_deg):.0f} deg | {rel_3d_dist:.0f}m)"
            else:
                radar_msg = f"ARAMA TARAMASI - HEDEF SAGDA ({bearing_diff_deg:.0f} deg | {rel_3d_dist:.0f}m) >>"

            (tw, _), _ = cv2.getTextSize(radar_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
            bw_r = tw + 32
            rx = (cfg.camera.frame_width - bw_r) // 2
            cv2.rectangle(hud_frame, (rx, 112), (rx + bw_r, 150), (0, 0, 165), -1)
            cv2.rectangle(hud_frame, (rx, 112), (rx + bw_r, 150), (0, 225, 255), 2)
            cv2.putText(hud_frame, radar_msg, (rx + 16, 137), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

        # Kamera merkezindeki nişangahın yanına da "BİZİM NİŞANGAH" etiketi yaz
        frame_cx = cfg.camera.frame_width // 2
        frame_cy = cfg.camera.frame_height // 2
        cv2.putText(hud_frame, "BİZİM NİŞANGAH", (frame_cx - 55, frame_cy + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        last_hud_frame = hud_frame
        show_crisp(hud_frame)

        # Klavye Kontrolleri
        key = cv2.waitKey(int(dt * 1000)) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("p"), ord("P")):
            paused = not paused
        elif key in (ord("f"), ord("F")):
            is_fullscreen = not is_fullscreen
            cv2.setWindowProperty(
                win_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
            )
        elif key in (ord("g"), ord("G")):
            servo.guidance_mode = "PURE_PURSUIT" if servo.guidance_mode == "PN" else "PN"
            servo.reset()
            gudum_adi = "Augmented PN" if servo.guidance_mode == "PN" else "Pure Pursuit"
            print(f"🎯 Güdüm Modu Değiştirildi: {gudum_adi}")
        elif key == ord(" "):
            auto_evade = not auto_evade
            manual_turn_rate = 0.0
            manual_vz = 0.0
            manual_turn_until = 0.0
            manual_vz_until = 0.0
            print(f"🔄 Otonom Kaçış Modu: {'AÇIK' if auto_evade else 'KAPALI (WASD ile yonlendirebilirsiniz)'}")
        elif key in (ord("a"), ord("A")):
            auto_evade = False
            manual_turn_rate = -55.0
            manual_turn_until = sim_time + 0.25
        elif key in (ord("d"), ord("D")):
            auto_evade = False
            manual_turn_rate = +55.0
            manual_turn_until = sim_time + 0.25
        elif key in (ord("w"), ord("W")):
            auto_evade = False
            manual_vz = +5.0
            manual_vz_until = sim_time + 0.25
        elif key in (ord("s"), ord("S")):
            auto_evade = False
            manual_vz = -5.0
            manual_vz_until = sim_time + 0.25
        elif key in (ord("r"), ord("R")):
            reset_scenario()
            print("🔄 Senaryo Sıfırlandı: Arama -> Tespit -> 85m Kaçış -> Kilitlenme baştan başlıyor!")

    cv2.destroyAllWindows()
    print("⏹️ Canlı simülasyon sonlandırıldı.")


if __name__ == "__main__":
    run_live_simulation()


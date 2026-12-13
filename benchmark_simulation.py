"""
Savaşan İHA - Akademik Karşılaştırma ve Kapalı Döngü Benchmark Simülatörü
Otonom Zeki Sistemler Dersi Proje Değerlendirme Aracı

Bu modül; projedeki gerçek algılama/takip (SingleTargetTracker - 6 Durumlu EKF),
geometrik kilitlenme değerlendiricisi (LockEvaluator), görsel servo ve güdüm
kontrolcüsü (VisualServo: Pure Pursuit vs Augmented PN) ile logaritmik mesafe
kontrolcüsünü (DistanceController) 3 boyutlu kapalı döngü uçuş fiziği üzerinde
test eder ve karşılaştırmalı analiz grafiklerini üretir.

Karşılaştırılan 3 Senaryo (60 sn, 25 Hz):
1. Senaryo A: Sabit Devriye Av (Patrol) + Klasik Pure Pursuit (PID)
2. Senaryo B: Akıllı Kaçan Av (Evader AI) + Klasik Pure Pursuit (PID)
3. Senaryo C: Akıllı Kaçan Av (Evader AI) + EKF + Augmented PN (N=3.2) + Logaritmik Mesafe Kontrolü
"""

from __future__ import annotations

import math
import os
import sys
from collections import namedtuple
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAVASAN_DIR = os.path.join(PROJECT_ROOT, "Savaşan_İHA_Görevi")
if SAVASAN_DIR not in sys.path:
    sys.path.insert(0, SAVASAN_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.config import Config
from core.logger import init_logger
from perception.tracker import SingleTargetTracker, TrackState
from perception.lock_evaluator import LockEvaluator
from control.visual_servo import VisualServo
from control.distance_controller import DistanceController
from live_simulation import SimulatedUAV

DetMock = namedtuple("DetMock", ["bbox", "confidence", "cls_id"])


def _project_bbox_fast(
    hunter: SimulatedUAV,
    prey: SimulatedUAV,
    width: int,
    height: int,
    focal_x: float,
    focal_y: float,
):
    """Pinhole kamera perspektif izdüşümü ile hedefin 2B Bounding Box koordinatlarını hesaplar."""
    dx = prey.x - hunter.x
    dy = prey.y - hunter.y
    dz = prey.z - hunter.z

    cos_y = math.cos(-hunter.yaw)
    sin_y = math.sin(-hunter.yaw)
    forward = dx * cos_y - dy * sin_y
    right = dx * sin_y + dy * cos_y
    up = dz

    if forward <= 1.5:
        return None

    cx = width / 2.0
    cy = height / 2.0
    px = int(cx + (right / forward) * focal_x)
    py = int(cy - (up / forward) * focal_y)

    if not (-100 <= px <= width + 100 and -100 <= py <= height + 100):
        return None

    apparent_w = max(int((1.8 / forward) * focal_x), 8)
    apparent_h = max(int((0.8 / forward) * focal_y), 6)

    bx1 = max(0, px - apparent_w // 2)
    by1 = max(0, py - apparent_h // 2)
    bx2 = min(width, px + apparent_w // 2)
    by2 = min(height, py + apparent_h // 2)
    if bx2 <= bx1 or by2 <= by1:
        return None
    return (bx1, by1, bx2, by2)


def run_benchmark(duration_sec: float = 60.0, dt: float = 0.04) -> List[Dict]:
    """3 farklı hava muharebesi senaryosunu gerçek modüllerle simüle eder ve metrikleri üretir."""
    init_logger(console=False)
    cfg_path = os.path.join(SAVASAN_DIR, "config", "default.yaml")
    cfg = Config.from_yaml(cfg_path)

    print("=" * 76)
    print("SAVAŞAN İHA — 3B KAPALI DÖNGÜ AKADEMİK BENCHMARK TESTİ (60 sn @ 25 Hz)")
    print("=" * 76)

    fw = cfg.camera.frame_width
    fh = cfg.camera.frame_height
    fov_h_rad = math.radians(cfg.camera.horizontal_fov_deg)
    fov_v_rad = math.radians(cfg.camera.vertical_fov_deg)
    focal_x = (fw / 2.0) / math.tan(fov_h_rad / 2.0)
    focal_y = (fh / 2.0) / math.tan(fov_v_rad / 2.0)

    steps = int(duration_sec / dt)
    time_series = np.linspace(dt, duration_sec, steps)

    scenarios = [
        {
            "id": "A",
            "name": "Senaryo A: Sabit Devriye Av + Pure Pursuit",
            "smart_prey": False,
            "guidance": "PURE_PURSUIT",
        },
        {
            "id": "B",
            "name": "Senaryo B: Akıllı Kaçan Av + Pure Pursuit",
            "smart_prey": True,
            "guidance": "PURE_PURSUIT",
        },
        {
            "id": "C",
            "name": "Senaryo C: Akıllı Kaçan Av + EKF & Augmented PN (Önerilen)",
            "smart_prey": True,
            "guidance": "PN",
        },
    ]

    results: List[Dict] = []

    for sc in scenarios:
        print(f"\nTest Ediliyor: {sc['name']} ...")
        np.random.seed(42)

        hunter = SimulatedUAV(x=0.0, y=-25.0, z=100.0, yaw=math.radians(15.0), speed=16.5, name="AVCI")
        prey = SimulatedUAV(x=72.0, y=10.0, z=100.0, yaw=math.radians(5.0), speed=14.5, name="AV")

        tracker = SingleTargetTracker(
            gate_threshold=cfg.tracker.gate_threshold,
            frame_width=fw,
            frame_height=fh,
        )
        lock_eval = LockEvaluator(
            frame_width=fw,
            frame_height=fh,
            target_area_margin_x=0.35,
            target_area_margin_y=0.20,
            min_target_size_ratio=cfg.lock.min_target_size_ratio,
            min_coverage_ratio=cfg.lock.min_coverage_ratio,
            max_center_offset_ratio=cfg.lock.max_center_offset_ratio,
            required_lock_duration=cfg.lock.required_lock_duration,
            hold_grace_time=0.20,
            bbox_scale_factor=getattr(cfg.lock, "bbox_scale_factor", 0.80),
        )
        servo = VisualServo(
            frame_width=fw,
            frame_height=fh,
            yaw_kp=0.95,
            yaw_ki=0.02,
            yaw_kd=0.08,
            max_yaw_rate=55.0,
            max_yaw_delta=float(getattr(cfg.control, "max_yaw_delta", 28.0)),
            alt_kp=0.75,
            alt_ki=0.03,
            alt_kd=0.15,
            lead_time=0.28,
            guidance_mode=sc["guidance"],
            pn_gain=float(getattr(cfg.control, "pn_gain", 3.2)),
            horizontal_fov_deg=cfg.camera.horizontal_fov_deg,
            vertical_fov_deg=cfg.camera.vertical_fov_deg,
        )
        dist_ctrl = DistanceController(
            frame_width=fw,
            frame_height=fh,
            fwd_kp=3.5,
            fwd_ki=0.15,
            fwd_kd=0.8,
            max_forward_speed=3.2,
            max_reverse_speed=2.5,
            desired_width_ratio=0.036,
            max_speed_delta=0.6,
        )

        prey_evasion_started_at = None
        prey_evasion_phase = -1
        prey_last_evasion_switch = 0.0
        prey_target_heading = prey.yaw
        prey_target_altitude = prey.z
        prey_patrol_center = (prey.x, prey.y + 85.0)
        search_scan_direction = 1.0
        search_scan_switch_at = 0.0

        error_history = []
        dist_history = []
        progress_history = []
        locked_seconds = 0.0
        criteria_seconds = 0.0
        streak_breaks = 0
        prev_criteria_met = False
        first_lock_time = None

        for sim_time in time_series:
            # 1. Av İHA Hareketi (Sabit Devriye veya Evader AI)
            hdx = hunter.x - prey.x
            hdy = hunter.y - prey.y
            tdist = math.sqrt(hdx * hdx + hdy * hdy + (hunter.z - prey.z) ** 2)
            tbearing = math.atan2(hdy, hdx)
            tangle = abs((tbearing - prey.yaw + math.pi) % (2.0 * math.pi) - math.pi)
            threat_detected = sc["smart_prey"] and (tdist <= 85.0 and tangle > math.pi - math.radians(70.0))

            if threat_detected and prey_evasion_started_at is None:
                prey_evasion_started_at = sim_time
                prey_evasion_phase = -1
                prey_last_evasion_switch = sim_time - 3.0

            prey_speed_cmd = 14.2
            if prey_evasion_started_at is not None:
                if sim_time - prey_last_evasion_switch >= 2.8:
                    prey_evasion_phase = (prey_evasion_phase + 1) % 4
                    prey_last_evasion_switch = sim_time
                    turn_offsets = (58.0, -55.0, 62.0, -82.0)
                    prey_target_heading = prey.yaw + math.radians(turn_offsets[prey_evasion_phase])
                    if prey_evasion_phase == 1:
                        prey_target_altitude = 84.0
                    elif prey_evasion_phase == 3:
                        prey_target_altitude = 116.0
                    else:
                        prey_target_altitude = 100.0
                herr = (prey_target_heading - prey.yaw + math.pi) % (2.0 * math.pi) - math.pi
                eturn = float(np.clip(math.degrees(herr) * 2.2, -52.0, 52.0))
                evz = float(np.clip((prey_target_altitude - prey.z) * 0.55, -4.2, 4.2))
            else:
                cbearing = math.atan2(prey_patrol_center[1] - prey.y, prey_patrol_center[0] - prey.x)
                herr = (cbearing - math.pi / 2.0 - prey.yaw + math.pi) % (2.0 * math.pi) - math.pi
                eturn = float(np.clip(math.degrees(herr) * 1.2, -20.0, 20.0))
                evz = 0.0

            prey.update(dt, yaw_rate_deg=eturn, vz_cmd=evz, speed_cmd=prey_speed_cmd)

            # 2. Kamera Projeksiyonu ve Gürültülü Ölçüm
            tbbox = _project_bbox_fast(hunter, prey, fw, fh, focal_x, focal_y)
            detections = []
            best_det_bbox = None
            if tbbox is not None:
                nx = int(np.random.normal(0, 1.2))
                ny = int(np.random.normal(0, 1.2))
                det_b = (
                    max(0, tbbox[0] + nx),
                    max(0, tbbox[1] + ny),
                    min(fw, tbbox[2] + nx),
                    min(fh, tbbox[3] + ny),
                )
                detections.append(DetMock(bbox=det_b, confidence=0.88, cls_id=1))
                best_det_bbox = np.array(det_b, dtype=float)

            # 3. EKF Takipçisi ve Kilit Değerlendirici
            track_result = tracker.update(detections, sim_time)
            effective_bbox = (
                track_result.bbox
                if track_result.state in (TrackState.CONFIRMED, TrackState.COASTING)
                else best_det_bbox
            )
            lock_status = lock_eval.evaluate(best_det_bbox, sim_time)

            # 4. 3B Açısal Nişangah Hatası ve Metrik Kaydı
            dx_g = prey.x - hunter.x
            dy_g = prey.y - hunter.y
            dz_g = prey.z - hunter.z
            horiz_dist = max(math.hypot(dx_g, dy_g), 1.0)
            true_3d_dist = math.sqrt(dx_g * dx_g + dy_g * dy_g + dz_g * dz_g)
            yaw_err_deg = math.degrees((math.atan2(dy_g, dx_g) - hunter.yaw + math.pi) % (2.0 * math.pi) - math.pi)
            pitch_err_deg = math.degrees(math.atan2(dz_g, horiz_dist))
            total_ang_err = math.hypot(yaw_err_deg, pitch_err_deg)

            error_history.append(total_ang_err)
            dist_history.append(true_3d_dist)
            progress_history.append(lock_status.lock_progress * 100.0)

            if lock_status.all_criteria_met:
                criteria_seconds += dt
            if lock_status.lock_duration >= 4.0:
                locked_seconds += dt
                if first_lock_time is None:
                    first_lock_time = sim_time
            if prev_criteria_met and not lock_status.all_criteria_met:
                streak_breaks += 1
            prev_criteria_met = lock_status.all_criteria_met

            # 5. Güdüm ve Mesafe Kontrolü
            if effective_bbox is not None:
                cx = (effective_bbox[0] + effective_bbox[2]) / 2.0
                cy = (effective_bbox[1] + effective_bbox[3]) / 2.0
                bw = effective_bbox[2] - effective_bbox[0]

                raw_cx = (best_det_bbox[0] + best_det_bbox[2]) / 2.0 if best_det_bbox is not None else None
                servo_cmd = servo.compute(
                    target_cx=cx,
                    target_cy=cy,
                    target_vx=track_result.velocity[0],
                    target_vy=track_result.velocity[1],
                    bbox_width=bw,
                    now=sim_time,
                    hunter_yaw_deg=math.degrees(hunter.yaw),
                    meas_cx=raw_cx,
                )
                hyaw = servo_cmd.yaw_rate
                hvz = -servo_cmd.vz
                dv = dist_ctrl.compute(bw, servo_cmd.x_error, servo_cmd.y_error, dt)
                hspd = float(np.clip(prey_speed_cmd + dv, 12.0, 17.5))
            else:
                if sim_time >= search_scan_switch_at:
                    search_scan_direction *= -1.0
                    search_scan_switch_at = sim_time + 2.0
                hyaw = 45.0 * search_scan_direction
                hvz = 0.0
                hspd = 12.5

            hunter.update(dt, yaw_rate_deg=hyaw, vz_cmd=hvz, speed_cmd=hspd)

        rmse = float(math.sqrt(np.mean(np.square(error_history))))
        lock_ratio = (locked_seconds / duration_sec) * 100.0

        res = {
            "id": sc["id"],
            "name": sc["name"],
            "lock_time": locked_seconds,
            "lock_ratio": lock_ratio,
            "criteria_time": criteria_seconds,
            "first_lock": first_lock_time,
            "track_losses": streak_breaks,
            "rmse": rmse,
            "mean_dist": float(np.mean(dist_history)),
            "error_hist": error_history,
            "dist_hist": dist_history,
            "progress_hist": progress_history,
        }
        results.append(res)

        fl_str = f"{first_lock_time:.2f} sn" if first_lock_time is not None else "Yok"
        print(f"   İlk 4 sn Kilit Anı      : {fl_str}")
        print(f"   Kesintisiz Kilit Süresi : {locked_seconds:.1f} sn (%{lock_ratio:.1f})")
        print(f"   Kilit Kopması (Adet)    : {streak_breaks}")
        print(f"   3B Açısal Takip RMSE    : {rmse:.2f}°")

    _plot_results(time_series, results)
    return results


def _plot_results(time_series: np.ndarray, results: List[Dict]):
    """Akademik kalitede (300 DPI, aydınlık tema) 3 panelli karşılaştırma grafiği üretir."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
    })

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.8), sharex=True)
    fig.patch.set_facecolor("white")

    colors = ["#16a34a", "#dc2626", "#2563eb"]
    linestyles = ["--", "-.", "-"]
    linewidths = [1.8, 1.8, 2.4]

    # Panel 1: 3B Açısal Nişangah Hatası
    ax1 = axes[0]
    for idx, res in enumerate(results):
        ax1.plot(
            time_series,
            res["error_hist"],
            label=f"{res['name']} (RMSE: {res['rmse']:.2f}°)",
            color=colors[idx],
            linestyle=linestyles[idx],
            lw=linewidths[idx],
        )
    ax1.axhline(16.5, color="#475569", linestyle=":", lw=1.4, label="Yatay Vuruş Alanı Sınırı (16.5°)")
    ax1.set_ylabel("3B Nişangah Açı Hatası (°)")
    ax1.set_title("a) Hava Muharebesi Güdüm Başarımı: 3B Açısal Nişangah Takip Hatası")
    ax1.grid(True, linestyle=":", alpha=0.55, color="#cbd5e1")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.2)

    # Panel 2: 3B Takip Mesafesi (Logaritmik Mesafe Kontrolü)
    ax2 = axes[1]
    ax2.axhspan(15.0, 55.0, color="#dbeafe", alpha=0.35, label="Optimum Kilitlenme Menzil Bandı (15–55 m)")
    for idx, res in enumerate(results):
        ax2.plot(
            time_series,
            res["dist_hist"],
            label=res["name"],
            color=colors[idx],
            linestyle=linestyles[idx],
            lw=linewidths[idx],
        )
    ax2.set_ylabel("Bağıl 3B Mesafe (m)")
    ax2.set_title("b) Logaritmik Mesafe Kontrolcüsü: Çarpışma ve Hedefi Aşma (Fly-Past) Önleme Başarımı")
    ax2.grid(True, linestyle=":", alpha=0.55, color="#cbd5e1")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.2)

    # Panel 3: 4.0 Saniye Kesintisiz Kilitlenme Sayacı İlerlemesi (%)
    ax3 = axes[2]
    for idx, res in enumerate(results):
        ax3.plot(
            time_series,
            res["progress_hist"],
            label=f"{res['name']} (Kilit: {res['lock_time']:.1f} sn | Kopma: {res['track_losses']})",
            color=colors[idx],
            linestyle=linestyles[idx],
            lw=linewidths[idx],
        )
    ax3.axhline(100.0, color="#0f172a", linestyle=":", lw=1.3, label="4.0 sn Tam Kilitlenme Eşiği (%100)")
    ax3.set_xlabel("Simülasyon Zamanı (saniye)")
    ax3.set_ylabel("Kilit Sayacı (%)")
    ax3.set_ylim(-5, 108)
    ax3.set_title("c) 4.0 Saniye Kesintisiz Otonom Kilitlenme Sürekliliği")
    ax3.grid(True, linestyle=":", alpha=0.55, color="#cbd5e1")
    ax3.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.2)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(PROJECT_ROOT, "benchmark_results.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nKarşılaştırma Grafiği Kaydedildi: {save_path}")


if __name__ == "__main__":
    run_benchmark(duration_sec=60.0, dt=0.04)

"""
ROI ë° ì „ì²´ ì´ë¯¸ì§€ì— ëŒ€í•´ ë‹¤ì–‘í•œ ì„  ê²€ì¶œ ì•Œê³ ë¦¬ì¦˜ì„ í…ŒìŠ¤íŠ¸í•˜ê³  ê²°ê³¼ë¥¼ ì €ìž¥í•©ë‹ˆë‹¤.

ì‹¤í–‰ ë°©ë²• (í”„ë¡œì íŠ¸ ë£¨íŠ¸ 'samsung2024'ì—ì„œ ì‹¤í–‰):
python YOLO_AirLine/test_clone.py ^
  --data_dir "C:\\...\\realDataset_1" ^
  --out_dir  "C:\\...\\line_exp"
"""

import argparse
import datetime
import json
import os
import pathlib
import sys
from collections import defaultdict
from pathlib import Path

# [ì¶”ê°€] ë©”ëª¨ë¦¬ ì§„ë‹¨ì„ ìœ„í•œ ë¼ì´ë¸ŒëŸ¬ë¦¬
import gc
import psutil

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import RANSACRegressor
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator
import CRG311 as crg
from deximodel import DexiNed
from abs_6_dof import *
from run_inference import CoordNet, run_inference, run_evaluation
from run_metric import run_formula_based_inference
from pendant_inference import calculate_final_information

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
import math

# â”€â”€â”€â”€â”€â”€â”€â”€â”€ ë¡œì»¬ ëª¨ë“ˆ ìž„í¬íŠ¸ (ì¤‘ìš”) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# ì´ ìŠ¤í¬ë¦½íŠ¸ëŠ” ìƒìœ„ ë””ë ‰í† ë¦¬ì—ì„œ ì‹¤í–‰ë˜ë¯€ë¡œ, 
# CRG311.pyd, deximodel.py ë“±ì´ ìžˆëŠ” ê²½ë¡œë¥¼ sys.pathì— ì¶”ê°€í•´ì¤˜ì•¼ í•©ë‹ˆë‹¤.
sys.path.append(os.path.join(os.path.dirname(__file__)))  # current directory
# Add AirLine build directory (set AIRLINE_BUILD_DIR env var or adjust path)
sys.path.append(os.environ.get("AIRLINE_BUILD_DIR", os.path.join(os.path.dirname(__file__), "..", "external", "AirLine", "build")))

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ 1. ì „ì—­ ë³€ìˆ˜ ë° ëª¨ë¸ ì´ˆê¸°í™” â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# YOLO ëª¨ë¸
# YOLO model path (adjust to your setup)
YOLO_MODEL = YOLO(os.path.join(os.path.dirname(__file__), "..", "models", "yolo_best.pt"))

# AirLine ëª¨ë¸ (Coordinate Detector.pyì™€ ì™„ì „ížˆ ë™ì¼í•œ ë°©ì‹)
THETA_RES, K_SIZE = 6, 9

def build_oridet():
    """OrientationDetector ë¹Œë“œ í•¨ìˆ˜"""
    thetaN = nn.Conv2d(1, THETA_RES, K_SIZE, 1, K_SIZE // 2, bias=False).cuda()
    for i in range(THETA_RES):
        kernel = np.zeros((K_SIZE, K_SIZE))
        angle = i * 180 / THETA_RES
        x = (np.cos(angle / 180 * np.pi) * (K_SIZE // 2)).astype(np.int32)
        y = (np.sin(angle / 180 * np.pi) * (K_SIZE // 2)).astype(np.int32)
        cv2.line(kernel, (K_SIZE // 2 - x, K_SIZE // 2 - y),
                 (K_SIZE // 2 + x, K_SIZE // 2 + y), 1, 1)
        thetaN.weight.data[i] = torch.tensor(kernel, dtype=torch.float32)
    return thetaN

ORI_DET = build_oridet()
EDGE_DET = DexiNed().cuda()

# [ì¤‘ìš”] ì›ë³¸ê³¼ ë™ì¼í•˜ê²Œ ìƒìœ„ í´ë”ì—ì„œ ì‹¤í–‰í•˜ëŠ” ê²ƒì„ ê°€ì •í•˜ê³  ëª¨ë¸ ê²½ë¡œ ì„¤ì •
# ë˜í•œ .eval()ì„ í˜¸ì¶œí•˜ì§€ ì•ŠìŒìœ¼ë¡œì¨ "ë¸”ëž™ ë§¤ì§"ì„ ìœ ì§€í•©ë‹ˆë‹¤.
edge_state_dict = torch.load(os.path.join(os.path.dirname(__file__), "..", "models", "dexi.pth"), map_location='cuda:0')
EDGE_DET.load_state_dict(edge_state_dict)

AL_CFG = dict(edgeThresh=0, simThresh=0.9, pixelNumThresh=10)

# AirLineìš© ìŠ¤í¬ëž˜ì¹˜ ë²„í¼
TMP1 = np.zeros((50000, 2), np.int32)
TMP2 = np.zeros((2, 300000, 2), np.int32)
TMP3 = np.zeros((3000, 2, 2), np.float32)

# ì¢Œí‘œë³€í™˜ config
STANDALONE_L_FILLET = np.array([909, 1589])
STANDALONE_R_FILLET = np.array([2316, 1573])
STANDALONE_IS_DTS = False

# ì˜ˆì™¸ ì²˜ë¦¬ íŒŒë¼ë¯¸í„°
BLUR_THRESHOLD_1ST = 15.0  # 1ì°¨ ë¸”ëŸ¬ í•„í„°ë§ ìž„ê³„ê°’
BLUR_THRESHOLD_2ND = 300.0 # 2ì°¨ ë¸”ëŸ¬ (ë§ˆì»¤ ì˜ì—­) í•„í„°ë§ ìž„ê³„ê°’
ROTATION_THRESHOLD_DEG = 50.0 # í—ˆìš© ì´ íšŒì „ ê°ë„ (pitch+yaw+rollì˜ ì ˆëŒ€ê°’ í•©)

# 6. MLP ëª¨ë¸ ê²½ë¡œ
# MLP model path (adjust to your setup)
MLP_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "model_A.pth")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ 2. ë³´ì¡° ë° ì²˜ë¦¬ í•¨ìˆ˜ â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
EXTS = {".png", ".jpg", ".jpeg"}

def laplacian_variance(gray_image: np.ndarray):
    """ê·¸ë ˆì´ìŠ¤ì¼€ì¼ ì´ë¯¸ì§€ì˜ ë¼í”Œë¼ì‹œì•ˆ ë¶„ì‚°ì„ ê³„ì‚°í•˜ì—¬ ë¸”ëŸ¬ ì •ë„ë¥¼ ì¸¡ì •í•©ë‹ˆë‹¤."""
    return cv2.Laplacian(gray_image, cv2.CV_64F).var()

def run_pre_flight_checks(bgr_img: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray, img_name: str) -> bool:
    """
    ì´ë¯¸ì§€ ì²˜ë¦¬ ì „, ë¸”ëŸ¬ì™€ ì¹´ë©”ë¼ ê°ë„ë¥¼ ê²€ì‚¬í•˜ì—¬ ì²˜ë¦¬ ê°€ëŠ¥ ì—¬ë¶€ë¥¼ ë°˜í™˜í•©ë‹ˆë‹¤.
    """
    print(f"    [PRE-CHECK] Pre-flight checks for {img_name}...")
    
    # 1. 1ì°¨ ì „ì²´ ì´ë¯¸ì§€ ë¸”ëŸ¬ ê²€ì‚¬
    gray_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    var = laplacian_variance(gray_img)
    if var < BLUR_THRESHOLD_1ST:
        print(f"    [FAIL] Image is too blurry (Variance: {var:.2f} < {BLUR_THRESHOLD_1ST}). Skipping.")
        return False
    
    # 2. ArUco ë§ˆì»¤ ê²€ì¶œ
    # [ìˆ˜ì •] estimate_aruco_poseê°€ ì´ì œ ì‹¤íŒ¨ ì‹œ Noneë“¤ì„ ë°˜í™˜í•˜ë¯€ë¡œ, idsë§Œ ì²´í¬í•˜ë©´ ë¨.
    rvecs, tvecs, ids, corners = estimate_aruco_pose(bgr_img, camera_matrix, dist_coeffs)
    if ids is None:
        print(f"    [FAIL] ArUco marker not detected. Skipping.")
        return False
        
    # 3. ë§ˆì»¤ ì˜ì—­ë§Œ ìž˜ë¼ë‚´ì–´ 2ì°¨ ë¸”ëŸ¬ ê²€ì‚¬
    src_pts = corners.astype(np.float32)
    dst_pts = np.array([[0,0],[199,0],[199,199],[0,199]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    marker_crop = cv2.warpPerspective(bgr_img, M, (200,200))
    marker_gray = cv2.cvtColor(marker_crop, cv2.COLOR_BGR2GRAY)
    marker_var = laplacian_variance(marker_gray)
    
    if marker_var < BLUR_THRESHOLD_2ND:
        print(f"    [FAIL] Marker region is too blurry (Variance: {marker_var:.2f} < {BLUR_THRESHOLD_2ND}). Skipping.")
        return False
        
    # 4. ì¹´ë©”ë¼ ê°ë„ ê²€ì‚¬
    R_mat, _ = cv2.Rodrigues(rvecs[0])
    p_y_r = rotation_matrix_to_euler_angles(R_mat)
    p_y_r = np.degrees(p_y_r)
    _, relative_rvecs = convert_marker_relative_6dof_to_camera_relative_6dof(tvecs[0][0], p_y_r) # tvecsê°€ ì´ì¤‘ ë¦¬ìŠ¤íŠ¸ì¼ ìˆ˜ ìžˆìœ¼ë¯€ë¡œ [0][0] ì ‘ê·¼
    
    total_rotation = np.sum(np.abs(relative_rvecs))
    if total_rotation > ROTATION_THRESHOLD_DEG:
        print(f"    [FAIL] Camera angle is too high (Total Rotation: {total_rotation:.2f}Â° > {ROTATION_THRESHOLD_DEG}Â°). Skipping.")
        return False
        
    print(f"    [PASS] Pre-flight checks passed.")
    return True

def sharp_S(gray_blur):
    mu = gray_blur.mean()
    varL = cv2.Laplacian(gray_blur, cv2.CV_64F).var()
    return varL / (mu**2 + 1e-6) * 255 / (mu + 12.8)

def enhance(gray_blur, S, t1=2e-3, t2=6e-3, clip_hi=8.0):
    if S < t1:
        clip = clip_hi
    elif S < t2:
        clip = 1 + (clip_hi - 1) * (t2 - S) / (t2 - t1)
    else:
        return cv2.GaussianBlur(gray_blur, (3, 3), 0.8)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return clahe.apply(gray_blur)

# [ì¶”ê°€] ì €ì¡°ë„ ROIì—ì„œ ë” ê°•í•œ CLAHEë¥¼ ì“¸ ìˆ˜ ìžˆë„ë¡ í—¬í¼ í•¨ìˆ˜
def apply_clahe_with_params(gray_img: np.ndarray, clip_limit: float, tile_grid: tuple) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray_img)

# [ì¶”ê°€] ì—°ì† ë§¤í•‘ ìœ í‹¸ë¦¬í‹°
def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x

def _remap01(x: float, a: float, b: float) -> float:
    # a..b -> 0..1
    return _clamp((x - a) / (b - a + 1e-6), 0.0, 1.0)

def _smoothstep01(t: float) -> float:
    # 0..1 -> smooth 0..1
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def enhance_color(bgr_image, pre_gray: np.ndarray=None, pre_S: float=None, pre_mean: float=None):
    """
    L*a*b* ìƒ‰ìƒ ê³µê°„ì„ ì‚¬ìš©í•˜ì—¬, ì»¬ëŸ¬ ì •ë³´ëŠ” ìœ ì§€í•œ ì±„ ë°ê¸° ì±„ë„ë§Œ ë™ì ìœ¼ë¡œ ë³´ì •í•©ë‹ˆë‹¤.
    ì•„ë‚ ë¡œê·¸ì‹(ì—°ì†) ë§¤í•‘ìœ¼ë¡œ ì €ì¡°ë„ì—ì„  ëŒ€ë¹„ë¥¼ ë”, ê³ ì¡°ë„ì—ì„  ê³¼ëŒ€ë¹„ë¥¼ ì–µì œí•©ë‹ˆë‹¤.
    """
    # 1. BGR -> L*a*b* ë³€í™˜ ë° ì±„ë„ ë¶„ë¦¬
    lab_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    # 2. L-Channel(ë°ê¸°) ì „ì²˜ë¦¬ ë° ì§€í‘œ ê³„ì‚° + ê·¸ë ˆì´ìŠ¤ì¼€ì¼ ê¸°ë°˜ ì§€í‘œ ì‚°ì¶œ(ì˜ë¬´ ì ìš©)
    l_blur = cv2.GaussianBlur(l_channel, (3, 3), 0.8)
    if pre_gray is None:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
    else:
        gray_blur = pre_gray
    S = float(pre_S) if pre_S is not None else sharp_S(gray_blur)
    mean_l = float(pre_mean) if pre_mean is not None else float(gray_blur.mean())

    # 3. ì—°ì† ë§¤í•‘ íŒŒë¼ë¯¸í„° ì‚°ì¶œ
    # darkness: 0(ë°ìŒ) ~ 1(ì–´ë‘ì›€)
    darkness = 1.0 - _remap01(mean_l, 70.0, 170.0)
    darkness_s = _smoothstep01(darkness)
    # blur_factor: 0(ìƒ¤í”„) ~ 1(ë¸”ëŸ¬) â€” S ìž‘ì„ìˆ˜ë¡ ë¸”ëŸ¬ë¼ ê°€ì •
    s_norm = _remap01(S, 2e-3, 6e-3)  # 0~1ë¡œ ì •ê·œí™”(ëŒ€ëžµ)
    blur_factor = 1.0 - _smoothstep01(s_norm)

    # ëŒ€ë¹„ ê°•ë„(0~1): ì–´ë‘ì›€ê³¼ ë¸”ëŸ¬ ì •ë„ì— ë”°ë¼ ì—°ì† ì¦ê°€
    strength = _clamp(0.15 + 0.75 * darkness_s * (0.5 + 0.5 * blur_factor), 0.0, 1.0)

    # CLAHE clipLimit ì—°ì† ê²°ì •: 2.0 ~ 12.0
    clip_limit = _lerp(2.0, 12.0, strength)
    # íƒ€ì¼ í¬ê¸° ì—°ì† ê²°ì •: 8 -> 4 (ì–´ë‘ìš¸ìˆ˜ë¡ ìž‘ê²Œ)
    tile_f = _lerp(8.0, 4.0, darkness_s)
    tile_size = int(round(tile_f))
    tile_size = max(4, min(8, tile_size))
    tile_size = tile_size if tile_size % 2 == 0 else tile_size + 1  # ì§ìˆ˜ ë³´ì •

    # 4. CLAHE ì ìš© ë° ë¸”ë Œë”©(ì›ë³¸ Lê³¼ ê°€ì¤‘í•©ìœ¼ë¡œ ê³¼ëŒ€ë¹„ ì–µì œ)
    clahe_l = apply_clahe_with_params(l_blur, clip_limit=float(clip_limit), tile_grid=(tile_size, tile_size))
    alpha = strength  # ê°€ì¤‘ì¹˜
    enhanced_l = cv2.addWeighted(clahe_l, alpha, l_blur, 1.0 - alpha, 0.0)

    # 5. ë³´ì •ëœ L ì±„ë„ê³¼ ì›ë³¸ a, b ì±„ë„ ìž¬ê²°í•© -> BGR ë°˜í™˜
    updated_lab_image = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(updated_lab_image, cv2.COLOR_LAB2BGR)

def get_line_pixels(x1, y1, x2, y2):
    """Bresenham's line algorithmê³¼ ìœ ì‚¬í•˜ê²Œ ì„ ë¶„ì„ êµ¬ì„±í•˜ëŠ” ëª¨ë“  í”½ì…€ ì¢Œí‘œ ë°˜í™˜"""
    points = []
    dx, dy = abs(x2 - x1), abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy
    
    while True:
        points.append((x1, y1))
        if x1 == x2 and y1 == y2:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy
    return points

def find_best_fit_line_ransac(lines_by_algo, roi_w, roi_h, consensus_weight=5):
    """
    [ë‹¨ìˆœí™”] ì£¼ì–´ì§„ ì„  í›„ë³´ë“¤ì„ ë°”íƒ•ìœ¼ë¡œ, AirLine ì¤‘ì‹¬ì˜ ê°€ì¤‘ RANSACì„ ìˆ˜í–‰í•˜ì—¬ ìµœì ì˜ ì„  ëª¨ë¸ì„ ì°¾ìŠµë‹ˆë‹¤.
    """
    # 1) í”½ì…€ í’€ ìƒì„± (ì•Œê³ ë¦¬ì¦˜ë³„ í”½ì…€ ì§‘í•©)
    pixels_by_algo = defaultdict(set)
    for algo, lines in lines_by_algo.items():
        if lines.size == 0:
            continue
        for x1, y1, x2, y2 in lines:
            pixels_by_algo[algo].update(get_line_pixels(int(x1), int(y1), int(x2), int(y2)))

    # 2) AirLine ë‘ í”„ë¦¬ì…‹ê³¼ ê¸°íƒ€ ì•Œê³ ë¦¬ì¦˜ í”½ì…€ ì§‘í•© ì‚°ì¶œ
    air_q = pixels_by_algo.get("AirLine_Q", set())
    air_qg = pixels_by_algo.get("AirLine_QG", set())
    airline_any = air_q.union(air_qg)
    airline_both = air_q.intersection(air_qg)

    other_pixels = set()
    for algo, pix in pixels_by_algo.items():
        if not algo.startswith("AirLine"):
            other_pixels.update(pix)

    # 3) ì¹´í…Œê³ ë¦¬ ë¶„ë¥˜ (ìš”ì²­ ê°€ì¤‘ì¹˜ ê·œì¹™ ì ìš©)
    # - í•œ ì—ì–´ë¼ì¸ì—ì„œë§Œ ë‚˜ì˜´: weight=3
    # - ë‘ ì—ì–´ë¼ì¸ì—ì„œ ë™ì‹œì— ë‚˜ì˜´: weight=10 (íƒ€ ì•Œê³ ë¦¬ì¦˜ê³¼ ê²¹ì³ë„ ë™ì¼ ê°€ì¤‘ì¹˜ ìœ ì§€)
    # - í•œ ì—ì–´ë¼ì¸ + ë‹¤ë¥¸ ì„  ê²€ì¶œ ê²¹ì¹¨: weight=5
    # - ë‹¤ë¥¸ ì„  ê²€ì¶œë§Œ ë‚˜ì˜´: weight=1
    both_air = airline_both  # AirLine_Q âˆ© AirLine_QG
    one_air_any = airline_any - airline_both
    one_air_and_other = (airline_any.intersection(other_pixels)) - airline_both
    one_air_only = one_air_any - other_pixels
    other_only = other_pixels - airline_any

    # 4) í”½ì…€ ê°€ì¤‘ì¹˜ í’€ ì¡°í•© (ì„œë¡œ ë°°íƒ€ ì§‘í•©ìœ¼ë¡œ êµ¬ì„±)
    pixel_pool = []
    pixel_pool.extend(list(other_only) * 1)
    pixel_pool.extend(list(one_air_only) * 3)
    pixel_pool.extend(list(one_air_and_other) * 5)
    pixel_pool.extend(list(both_air) * 10)

    # ë””ë²„ê·¸ ì¶œë ¥
#    print(f"    [DEBUG]   - Pixels: Air_Q={len(air_q)}, Air_QG={len(air_qg)}, Other={len(other_pixels)}")
#    print(f"    [DEBUG]   - Categories: both_air={len(both_air)}, one_air_and_other={len(one_air_and_other)}, one_air_only={len(one_air_only)}, other_only={len(other_only)}")

    if len(pixel_pool) < 2:
        return None

    points = np.array(pixel_pool)

    # 5) RANSAC ì í•© ë° ì„  ì—°ìž¥
    ransac = RANSACRegressor(max_trials=10000)
    try:
        x_range = np.ptp(points[:, 0])
        y_range = np.ptp(points[:, 1])
        is_vertical = x_range < y_range

        X = points[:, 1].reshape(-1, 1) if is_vertical else points[:, 0].reshape(-1, 1)
        y = points[:, 0] if is_vertical else points[:, 1]

        ransac.fit(X, y)

        inlier_ratio = np.mean(ransac.inlier_mask_)
#        print(f"    [DEBUG]   - RANSAC Inlier Ratio: {inlier_ratio:.2f}")

        m, c = ransac.estimator_.coef_[0], ransac.estimator_.intercept_
        if is_vertical:
            x1, x2 = m * 0 + c, m * roi_h + c
            y1, y2 = 0, roi_h
        else:
            y1, y2 = m * 0 + c, m * roi_w + c
            x1, x2 = 0, roi_w

        return extend_line((x1, y1), (x2, y2), roi_w, roi_h)

    except ValueError:
        return None

def find_model_for_warped_lines(lines_by_algo, consensus_weight=5):
    """
    [ìˆ˜ì •ì™„ë£Œ] ë³´ì •ëœ ê³µê°„ì˜ ì„ ë“¤ì„ ìœ„í•œ RANSAC. 
    ìˆ˜ì§ì„  (x = c)ê³¼ ì¼ë°˜ì„  (y = mx + c)ì„ ì •í™•ížˆ êµ¬ë¶„í•˜ì—¬ ë°˜í™˜í•©ë‹ˆë‹¤.
    """
    pixel_pool = []
    pixels_by_algo = defaultdict(set)
    
    for algo, lines in lines_by_algo.items():
        if lines.size > 0:
            for x1, y1, x2, y2 in lines:
                pixels_by_algo[algo].update(get_line_pixels(int(x1), int(y1), int(x2), int(y2)))

    airline_pixels = pixels_by_algo.get("AirLine", set())
    other_pixels = {p for algo, pixels in pixels_by_algo.items() if algo != "AirLine" for p in pixels}
    consensus_pixels = airline_pixels.intersection(other_pixels)

    pixel_pool.extend(list(airline_pixels - consensus_pixels))
    pixel_pool.extend(list(other_pixels - consensus_pixels))
    pixel_pool.extend(list(consensus_pixels) * consensus_weight)

    if len(pixel_pool) < 2:
        return None
    points = np.array(pixel_pool)

    ransac = RANSACRegressor(max_trials=10000)

    try:
        y_range = np.ptp(points[:, 1])
        x_range = np.ptp(points[:, 0])
        is_vertical = y_range > x_range

        if is_vertical:
            x_mean = np.mean(points[:, 0])
            return 0, x_mean, True  # ìˆ˜ì§ì„ ì€ m=0ìœ¼ë¡œ ì§€ì •
        else:
            X = points[:, 0].reshape(-1, 1)
            y = points[:, 1]
            ransac.fit(X, y)
            m = ransac.estimator_.coef_[0]
            c = ransac.estimator_.intercept_
            return m, c, False  # ì¼ë°˜ì„  ëª¨ë¸ (y=mx+c)

    except ValueError:
        return None


def filter_lines_by_diagonal(lines: np.ndarray, roi_w: int, roi_h: int):
    """
    ROIì˜ ëŒ€ê°ì„  ê°ë„ 'ì½˜(cone)'ì„ ê¸°ì¤€ìœ¼ë¡œ, ì„ ë“¤ì„ ìˆ˜í‰/ìˆ˜ì§ ì§€í–¥ìœ¼ë¡œ í•„í„°ë§í•©ë‹ˆë‹¤.
    """
    if lines.size == 0:
        return {'horizontal': np.empty((0, 4)), 'vertical': np.empty((0, 4))}

    # 1. ëŒ€ê°ì„  ê¸°ì¤€ ê°ë„ ê³„ì‚° (0-90ë„)
    diag_angle_deg = np.rad2deg(np.arctan2(roi_h, roi_w))

    # 2. ê° ì„ ë¶„ì˜ ê°ë„ ê³„ì‚° (0-180ë„)
    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    # arctan2ëŠ” -180~180 ë²”ìœ„ë¥¼ ë°˜í™˜í•˜ë¯€ë¡œ, 0~180 ë²”ìœ„ë¡œ ë³€í™˜
    line_angles_deg = np.rad2deg(np.mod(np.arctan2(dy, dx), np.pi))

    # 3. 'ë‚˜ë¹„ë„¥íƒ€ì´' ë˜ëŠ” 'ëª¨ëž˜ì‹œê³„' ëª¨ì–‘ì˜ í•„í„° ë§ˆìŠ¤í¬ ìƒì„±
    # ìˆ˜í‰ ì½˜ í•„í„°: (0 ~ diag_angle) U (180-diag_angle ~ 180)
    horizontal_mask = (line_angles_deg <= diag_angle_deg) | \
                      (line_angles_deg >= (180 - diag_angle_deg))
    
    # ìˆ˜ì§ ì½˜ í•„í„°: (90-diag_angle) ~ (90+diag_angle)
    vertical_mask = (line_angles_deg >= (90 - diag_angle_deg)) & \
                    (line_angles_deg <= (90 + diag_angle_deg))

    return {
        'horizontal': lines[horizontal_mask],
        'vertical': lines[vertical_mask]
    }

def run_ransac_on_points(points: np.ndarray, roi_w: int, roi_h: int):
    """ì£¼ì–´ì§„ ì ë“¤ì— ëŒ€í•´ RANSACì„ ì‹¤í–‰í•˜ê³  ì—°ìž¥ëœ ì„ ë¶„ ì¢Œí‘œë¥¼ ë°˜í™˜í•©ë‹ˆë‹¤."""
    if len(points) < 2:
        return None

    X = points[:, 0].reshape(-1, 1)
    y = points[:, 1]

    try:
        x_range = np.ptp(X)
        y_range = np.ptp(y)

        if x_range < y_range:
            ransac = RANSACRegressor().fit(y.reshape(-1, 1), X.ravel())
            is_vertical = True
        else:
            ransac = RANSACRegressor().fit(X, y)
            is_vertical = False
    except ValueError:
        return None

    if is_vertical:
        m, c = ransac.estimator_.coef_[0], ransac.estimator_.intercept_
        x1, x2 = m * 0 + c, m * roi_h + c
        y1, y2 = 0, roi_h
    else:
        m, c = ransac.estimator_.coef_[0], ransac.estimator_.intercept_
        y1, y2 = m * 0 + c, m * roi_w + c
        x1, x2 = 0, roi_w

    points_to_clip = []
    # top/bottom
    for t_y in [0, roi_h]:
        if y1 != y2:
            x = x1 + (x2 - x1) * (t_y - y1) / (y2 - y1)
            if 0 <= x <= roi_w: points_to_clip.append((int(x), t_y))
    # left/right
    for t_x in [0, roi_w]:
        if x1 != x2:
            y = y1 + (y2 - y1) * (t_x - x1) / (x2 - x1)
            if 0 <= y <= roi_h: points_to_clip.append((t_x, int(y)))
    
    if len(points_to_clip) < 2: return None

    # ì¤‘ë³µì  ì œê±° (ì½”ë„ˆì—ì„œ ë§Œë‚  ê²½ìš°)
    unique_points = sorted(list(set(points_to_clip)))
    if len(unique_points) < 2: return None
    
    return unique_points[0], unique_points[-1]

def extend_line(p1, p2, roi_w, roi_h):
    """
    [ì‹ ì„¤] ë‘ ì ìœ¼ë¡œ ì •ì˜ëœ ì„ ë¶„ì„ ROI ê²½ê³„ê¹Œì§€ ì—°ìž¥í•©ë‹ˆë‹¤.
    RANSACì˜ ë¬´ìž‘ìœ„ì„± ì—†ì´, ê²°ì •ë¡ ì ìœ¼ë¡œ ë™ìž‘í•©ë‹ˆë‹¤.
    """
    x1, y1 = p1
    x2, y2 = p2
    
    # ìˆ˜ì§ì„ , ìˆ˜í‰ì„  ë“± ì—£ì§€ ì¼€ì´ìŠ¤ ì²˜ë¦¬
    if x1 == x2: # ìˆ˜ì§ì„ 
        return (x1, 0), (x1, roi_h)
    if y1 == y2: # ìˆ˜í‰ì„ 
        return (0, y1), (roi_w, y1)

    # ì§ì„ ì˜ ë°©ì •ì‹ y = mx + c ê³„ì‚°
    m = (y2 - y1) / (x2 - x1)
    c = y1 - m * x1

    # ê²½ê³„ì™€ ë§Œë‚˜ëŠ” êµì  ê³„ì‚°
    points = []
    # y = 0 (ìƒë‹¨)
    x = -c / m
    if 0 <= x <= roi_w: points.append((x, 0))
    # y = roi_h (í•˜ë‹¨)
    x = (roi_h - c) / m
    if 0 <= x <= roi_w: points.append((x, roi_h))
    # x = 0 (ì¢Œì¸¡)
    y = c
    if 0 <= y <= roi_h: points.append((0, y))
    # x = roi_w (ìš°ì¸¡)
    y = m * roi_w + c
    if 0 <= y <= roi_h: points.append((roi_w, y))
    
    # ìœ íš¨í•œ êµì ì´ 2ê°œ ì´ìƒì¼ ë•Œë§Œ ë°˜í™˜
    if len(points) >= 2:
        # ì¤‘ë³µ ì œê±° ë° ì •ë ¬í•˜ì—¬ ì–‘ ëì ì„ ë°˜í™˜
        unique_points = sorted(list(set(points)))
        p_start = (int(round(unique_points[0][0])), int(round(unique_points[0][1])))
        p_end = (int(round(unique_points[-1][0])), int(round(unique_points[-1][1])))
        return p_start, p_end
    
    return None

def filter_line_by_centrality(lines, roi_w, roi_h, tolerance_ratio=0.10):
    """
    [ê°œì„ ] ì£¼ì–´ì§„ ì„ ë¶„ë“¤ ì¤‘, ë¬´í•œ ì—°ìž¥ì„ ì´ ROI ì¤‘ì‹¬ ì˜ì—­ì„ í†µê³¼í•˜ëŠ” ê²ƒë“¤ë§Œ í•„í„°ë§í•©ë‹ˆë‹¤.
    """
    if lines.size == 0:
        return np.empty((0, 4))

    center_x, center_y = roi_w / 2, roi_h / 2
    radius = min(roi_w, roi_h) * tolerance_ratio
    
    passed_lines = []
    for line in lines:
        x1, y1, x2, y2 = line
        
        # ì„ ê³¼ ì  ì‚¬ì´ì˜ ìµœë‹¨ ê±°ë¦¬ ê³„ì‚° (ì§ì„  ê¸°ì¤€)
        p1 = np.array([x1, y1])
        p2 = np.array([x2, y2])
        p3 = np.array([center_x, center_y])
        
        distance = np.abs(np.cross(p2 - p1, p1 - p3)) / (np.linalg.norm(p2 - p1) + 1e-6)
        
        if distance <= radius:
            passed_lines.append(line)
            
    return np.array(passed_lines) if passed_lines else np.empty((0, 4))

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ 3. ì„  ê²€ì¶œ ì•Œê³ ë¦¬ì¦˜ ëž˜í¼ â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def run_lsd(img):
    det = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
    lines = det.detect(img)[0]
    if lines is None:
        return np.empty((0, 4))
    
    # [ì¶”ê°€] LSD ê²°ê³¼ì— ëŒ€í•œ ê¸¸ì´ í•„í„° í›„ì²˜ë¦¬
    min_len_sq = 40**2
    long_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if (x2 - x1)**2 + (y2 - y1)**2 > min_len_sq:
            long_lines.append([x1, y1, x2, y2])
            
    return np.array(long_lines) if long_lines else np.empty((0, 4))

def run_fld(img):
    # [ìˆ˜ì •] ê¸°ì¤€ ìž¬ì¡°ì •
    fld = cv2.ximgproc.createFastLineDetector(length_threshold=25)
    l = fld.detect(img)
    return np.empty((0, 4)) if l is None else l.reshape(-1, 4)

def run_hough(img):
    e = cv2.Canny(img, 40, 120)
    # [ìˆ˜ì •] ìµœì¢… íŒŒë¼ë¯¸í„° ì¡°ì •
    l = cv2.HoughLinesP(e, 1, np.pi / 180, 30, 40, 20)
    return np.empty((0, 4)) if l is None else l.reshape(-1, 4)

def run_airline(roi_bgr: np.ndarray, airline_config: dict):
    """ì„±ê³µì´ í™•ì¸ëœ AirLine ë¡œì§ì„ í•¨ìˆ˜ë¡œ ëž˜í•‘"""
    H0, W0 = roi_bgr.shape[:2]
    
    res = 16; dscale = 1
    resized_height = H0 // dscale // res * res
    resized_width = W0 // dscale // res * res
    if resized_height == 0 or resized_width == 0:
        return np.empty((0, 4), float)
        
    rx1_resized = cv2.resize(roi_bgr, (resized_width, resized_height))
    scale_x = W0 / resized_width
    scale_y = H0 / resized_height

    rx1_resized = np.ascontiguousarray(rx1_resized)
    x1 = torch.tensor(rx1_resized, dtype=torch.float32).cuda() / 255.0
    x1 = x1.permute(2, 0, 1)

    with torch.no_grad():
        edgeDetection = EDGE_DET(x1.unsqueeze(0))

    edgeNp = edgeDetection.detach().cpu().numpy()[0, 0]
    
    edgeNp_binary = (edgeNp > airline_config["edgeThresh"]).astype(np.uint8) * 255
    if np.sum(edgeNp_binary) == 0:
        return np.empty((0, 4), float)

    ODes = ORI_DET(edgeDetection)
    ODes = torch.nn.functional.normalize(ODes - ODes.mean(1, keepdim=True), p=2.0, dim=1)

    outMap = np.zeros_like(edgeNp, dtype=np.uint8)
    outMap = np.expand_dims(outMap, 2).repeat(3, axis=2)
    out = np.zeros((3000, 2, 3), dtype=np.float32)

    rawLineNum = crg.desGrow(
        outMap, edgeNp_binary, ODes[0].detach().cpu().numpy(), out,
        airline_config["simThresh"], airline_config["pixelNumThresh"],
        TMP1, TMP2, TMP3, THETA_RES
    )
    rawLineNum = min(rawLineNum, 3000)

    if rawLineNum == 0: return np.empty((0, 4), float)

    lines = []
    for i in range(rawLineNum):
        pt1 = (out[i, 0, 1] * scale_x, out[i, 0, 0] * scale_y)
        pt2 = (out[i, 1, 1] * scale_x, out[i, 1, 0] * scale_y)
        lines.append([pt1[0], pt1[1], pt2[0], pt2[1]])
    
    return np.asarray(lines, float)

ALGOS = {
    "LSD": (run_lsd, (0, 255, 0)),
    "FLD": (run_fld, (0, 0, 255)),
    "Hough": (run_hough, (255, 0, 0)),
    "AirLine": (run_airline, (0, 255, 255)),
}

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ 4. ë©”ì¸ ë£¨í”„ â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def get_intersection(line1, line2):
    """ ë‘ ì„ ë¶„ì˜ êµì ì„ ê³„ì‚°í•©ë‹ˆë‹¤. """
    if line1 is None or line2 is None:
        return None
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if denom == 0:
        return None  # ì„ ì´ í‰í–‰í•˜ê±°ë‚˜ ë™ì¼í•¨

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

    # êµì ì´ ì„ ë¶„ ë‚´ì— ìžˆì„ ë•Œë§Œ ìœ íš¨í•¨ (ì§€ê¸ˆì€ ë¬´í•œ ì§ì„ ì˜ êµì ì„ ì°¾ìŒ)
    # if not (0 <= t <= 1 and 0 <= u <= 1):
    #     return None

    ix = x1 + t * (x2 - x1)
    iy = y1 + t * (y2 - y1)
    return int(ix), int(iy)

def process(data_dir: Path, out_root: Path, airline_config: dict):
    """
    ì£¼ì–´ì§„ ë°ì´í„°ì…‹ê³¼ AirLine ì„¤ì •ì„ ì‚¬ìš©í•˜ì—¬ ì„  ê²€ì¶œì„ ìˆ˜í–‰í•˜ê³  ê²°ê³¼ë¥¼ ì €ìž¥í•©ë‹ˆë‹¤.
    """
    # [ì¶”ê°€] ì¹´ë©”ë¼ íŒŒë¼ë¯¸í„° ë¡œë“œ
    try:
        camera_matrix = np.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'camera_matrix_filtered.npy'))
        dist_coeffs = np.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'dist_coeffs_filtered.npy'))
        print("[INFO] Real camera parameters loaded.")
    except FileNotFoundError:
        print("[ERROR] Camera parameter files not found! Pose estimation will be skipped.")
        camera_matrix, dist_coeffs = None, None

    # [ìˆ˜ì •] ìƒˆë¡œìš´ ë°ì´í„°ì…‹ êµ¬ì¡°ì— ë§žê²Œ ê²½ë¡œ ì²˜ë¦¬ ë¡œì§ ë‹¨ìˆœí™”
    image_dir = data_dir / "images"
    label_dir = data_dir / "labels"

    if not image_dir.exists():
        print(f"[ì˜¤ë¥˜] ì´ë¯¸ì§€ í´ë”ë¥¼ ì°¾ì„ ìˆ˜ ì—†ìŠµë‹ˆë‹¤: {image_dir.resolve()}")
        return
        
    imgs = sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in EXTS])
    
    print(f"\n[INFO] í˜„ìž¬ ì„¤ì •: {airline_config}")
    print(f"ì´ {len(imgs)} ìž¥ì˜ ì´ë¯¸ì§€ë¥¼ ì²˜ë¦¬í•©ë‹ˆë‹¤.")

    # [ìˆ˜ì •] YOLO ê²°ê³¼ ë° JSON, í˜¸ëª¨ê·¸ëž˜í”¼, í¬ì¦ˆì¶”ì • ì‹œê°í™” ê²°ê³¼ ì €ìž¥ í´ë” ì¶”ê°€
    for n in list(ALGOS.keys()) + ["AirLine_Q", "AirLine_QG", "RANSAC_combined", "YOLO_only_results", "final_json_results", "Homography_Results", "Pose_Estimation_Vis", "ROI_Crops", "enhance_color"]:
        (out_root / n).mkdir(parents=True, exist_ok=True)
    
    for i, p in enumerate(tqdm(imgs, desc="Total Progress")):
        print(f"\n[INFO] >> ì´ë¯¸ì§€ ì²˜ë¦¬ ì‹œìž‘ ({i+1}/{len(imgs)}): {p.name}")
        
        bgr = cv2.imread(str(p))
        if bgr is None:
            print(f"  [WARN] ì´ë¯¸ì§€ë¥¼ ì½ì„ ìˆ˜ ì—†ì–´ ê±´ë„ˆëœë‹ˆë‹¤.")
            continue

        # [ì¶”ê°€] ì˜ˆì™¸ ì²˜ë¦¬ ê²€ì‚¬ ìˆ˜í–‰
        if camera_matrix is not None and dist_coeffs is not None:
            # ìƒˆë¡œ ì¶”ê°€ëœ í•¨ìˆ˜ë“¤ì„ ì‚¬ìš©í•˜ê¸° ìœ„í•´ bgr ì´ë¯¸ì§€ë¥¼ ì „ë‹¬í•©ë‹ˆë‹¤.
            is_ok = run_pre_flight_checks(bgr, camera_matrix, dist_coeffs, p.name)
            if not is_ok:
                # ê²€ì‚¬ì— ì‹¤íŒ¨í•˜ë©´ í•´ë‹¹ ì´ë¯¸ì§€ëŠ” ê±´ë„ˆëœ€
                # ì‹¤íŒ¨ ì´ìœ ëŠ” í•¨ìˆ˜ ë‚´ë¶€ì—ì„œ ì¶œë ¥ë¨
                continue

        # [ì¶”ê°€] ìµœì¢… JSON ì¶œë ¥ì„ ìœ„í•œ ë°ì´í„° êµ¬ì¡° ì´ˆê¸°í™”
        output_data = {
            "is_collar": 0, "is_collar_hole": 0, "collar_type": 0, "is_hole_left": 0, "is_hole_right": 0,
            "hole_left_bounding_width": 0, "hole_right_bounding_width": 0,
            "coordinates": {"longi_left_upper_x": 0, "longi_left_upper_y": 0, "longi_left_lower_x": 0, "longi_left_lower_y": 0,
                            "longi_right_upper_x": 0, "longi_right_upper_y": 0, "longi_right_lower_x": 0, "longi_right_lower_y": 0,
                            "collar_left_lower_x": 0, "collar_left_lower_y": 0, "collar_left_upper_x": 0, "collar_left_upper_y": 0},
            "pixel_scalar": {"fillet": 0, "longi": 0, "collar_vertical": 0, "collar_horizontal": 0},
            "camera_pose": {"x": 0, "y": 0, "z": 0, "pitch": 0, "yaw": 0, "roll": 0}
        }
        
        acc = {n: [] for n in ALGOS}
        acc["AirLine_Q"] = []
        acc["AirLine_QG"] = []
        ransac_vis = bgr.copy()
        enhanced_image_canvas = bgr.copy()
        collar_debug_vis = bgr.copy()
        welding_debug_vis = bgr.copy()

        h, w = bgr.shape[:2]
        
        # [ìˆ˜ì •] 1. YOLO ê²°ê³¼ ë¶„ì„ ë° JSON íŠ¹ì§• ì¶”ì¶œ (1ë‹¨ê³„) ---
        yolo_results = YOLO_MODEL(bgr, verbose=False, conf=0.6)
        
        # [ìˆ˜ì •] ìˆœìˆ˜ YOLO ê²°ê³¼ ì‹œê°í™” ë° ì €ìž¥ (í–¥ìƒëœ ê°€ì‹œì„±)
        yolo_only_vis = bgr.copy()
        if yolo_results and yolo_results[0].boxes:
            # í°íŠ¸, êµµê¸°, í¬ê¸° ì„¤ì •
            font_face = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2
            thickness = 3
            
            for box in yolo_results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls)
                conf = float(box.conf)
                
                # í´ëž˜ìŠ¤ë³„ ìƒ‰ìƒ ì •ì˜ (BGR ìˆœì„œ)
                if cls == 0:
                    color = (203, 192, 255)  # í•‘í¬ìƒ‰
                elif cls == 1:
                    color = (255, 0, 0)      # íŒŒëž€ìƒ‰
                elif cls == 2:
                    color = (0, 0, 255)      # ë¹¨ê°„ìƒ‰
                elif cls in [3, 4, 5, 6]:
                    color = (0, 255, 0)      # ë…¹ìƒ‰
                else:
                    color = (255, 255, 255)  # ê¸°ë³¸ í°ìƒ‰
                    
                # Bbox ê·¸ë¦¬ê¸°
                cv2.rectangle(yolo_only_vis, (x1, y1), (x2, y2), color, thickness)
                
                # ë¼ë²¨ í…ìŠ¤íŠ¸ ìƒì„± ë° ê·¸ë¦¬ê¸°
                label = f'{YOLO_MODEL.names[cls]} {conf:.2f}'
                (label_width, label_height), baseline = cv2.getTextSize(label, font_face, font_scale, thickness)
                
                # í…ìŠ¤íŠ¸ ë°°ê²½ ì‚¬ê°í˜• ê·¸ë¦¬ê¸°
                cv2.rectangle(yolo_only_vis, (x1, y1 - label_height - baseline), (x1 + label_width, y1), color, -1)
                # í…ìŠ¤íŠ¸ ì“°ê¸° (í°ìƒ‰)
                cv2.putText(yolo_only_vis, label, (x1, y1 - baseline), font_face, font_scale, (255, 255, 255), 2)
                
        cv2.imwrite(str(out_root / "YOLO_only_results" / f"{p.stem}_yolo.png"), yolo_only_vis)

        rois = []
        boxes_by_class = defaultdict(list)
        if yolo_results and yolo_results[0].boxes:
            for box in yolo_results[0].boxes:
                class_id = int(box.cls)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                rois.append((class_id, x1, y1, x2, y2))
                boxes_by_class[class_id].append([x1, y1, x2, y2])
        
        # [í•µì‹¬ ìˆ˜ì •] ROI ë¦¬ìŠ¤íŠ¸ë¥¼ í´ëž˜ìŠ¤ ID ê¸°ì¤€ìœ¼ë¡œ ì •ë ¬
        rois.sort(key=lambda x: x[0])

        # [ì¶”ê°€] YOLO ê¸°ë°˜ íŠ¹ì§• ê³„ì‚°
        collar_classes = {3, 4, 5, 6}
        detected_collar_classes = collar_classes.intersection(boxes_by_class.keys())
        if detected_collar_classes:
            output_data["is_collar"] = 1
            # ì—¬ëŸ¬ ì¹¼ë¼ í´ëž˜ìŠ¤ê°€ ê²€ì¶œë  ê²½ìš° ì²« ë²ˆì§¸ ê²ƒì„ ê¸°ì¤€ìœ¼ë¡œ collar_type ì„¤ì •
            first_collar_cls = sorted(list(detected_collar_classes))[0]
            if first_collar_cls == 3: output_data["collar_type"] = 3
            elif first_collar_cls == 4: output_data["collar_type"] = 0
            elif first_collar_cls == 5: output_data["collar_type"] = 1
            elif first_collar_cls == 6: output_data["collar_type"] = 2

        hole_boxes = boxes_by_class.get(0, [])
        collar_boxes = [box for cls in detected_collar_classes for box in boxes_by_class[cls]]

        if hole_boxes and collar_boxes:
            for h_box in hole_boxes:
                for c_box in collar_boxes:
                    # ë‘ ë°•ìŠ¤ì˜ IoU(Intersection over Union)ë¥¼ ê³„ì‚°í•˜ì—¬ ê²¹ì¹˜ëŠ”ì§€ í™•ì¸
                    hx1, hy1, hx2, hy2 = h_box
                    cx1, cy1, cx2, cy2 = c_box
                    inter_x1 = max(hx1, cx1)
                    inter_y1 = max(hy1, cy1)
                    inter_x2 = min(hx2, cx2)
                    inter_y2 = min(hy2, cy2)
                    if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                        output_data["is_collar_hole"] = 1
                        break
                if output_data["is_collar_hole"] == 1:
                    break
        
        for h_box in hole_boxes:
            h_center_x = (h_box[0] + h_box[2]) / 2
            h_width = h_box[2] - h_box[0]
            if h_center_x < w / 2:
                output_data["is_hole_left"] = 1
                output_data["hole_left_bounding_width"] = h_width
            else:
                output_data["is_hole_right"] = 1
                output_data["hole_right_bounding_width"] = h_width

        # [ì¶”ê°€] ROI ì²˜ë¦¬ ê²°ê³¼ë¥¼ ë‹´ì„ ë¦¬ìŠ¤íŠ¸
        processed_results = []

        # ROIê°€ ì—†ìœ¼ë©´ ì „ì²´ ì´ë¯¸ì§€ë¥¼ ëŒ€ìƒìœ¼ë¡œ (ê¸°ì¡´ ë¡œì§ ìœ ì§€)
        if not rois:
            rois = [(0, 0, 0, w, h)]

        # [ì‹ ê·œ] 1. ë£¨í”„ ì‹œìž‘ ì „, ì„ í–‰ ì²˜ë¦¬ë¡œ H í–‰ë ¬ ê³„ì‚°
        H = None
        guideline_rois = [r for r in rois if r[0] in [1, 2]]
        temp_guideline_results = {}
        for cls_h, x1_h, y1_h, x2_h, y2_h in guideline_rois:
            roi_bgr_h = bgr[y1_h:y2_h, x1_h:x2_h]
            if roi_bgr_h.size == 0: continue
            roi_gray_h = cv2.cvtColor(roi_bgr_h, cv2.COLOR_BGR2GRAY)
            roi_gray_h_blur = cv2.GaussianBlur(roi_gray_h, (3, 3), 0.8)
            S_h = sharp_S(roi_gray_h_blur)
            mean_h = float(roi_gray_h_blur.mean())
            enhanced_h = enhance_color(roi_bgr_h, pre_gray=roi_gray_h_blur, pre_S=S_h, pre_mean=mean_h)
            lines_by_algo_h = {n: fn(cv2.cvtColor(enhanced_h, cv2.COLOR_BGR2GRAY)) if "air" not in n.lower() else fn(enhanced_h, airline_config) for n, (fn, _) in ALGOS.items()}
            ransac_line_h = find_best_fit_line_ransac(lines_by_algo_h, roi_bgr_h.shape[1], roi_bgr_h.shape[0])
            if ransac_line_h:
                p1_g = (int(ransac_line_h[0][0] + x1_h), int(ransac_line_h[0][1] + y1_h))
                p2_g = (int(ransac_line_h[1][0] + x1_h), int(ransac_line_h[1][1] + y1_h))
                line_info_h = {"line": [p1_g[0], p1_g[1], p2_g[0], p2_g[1]]}
                if cls_h == 1: temp_guideline_results['fillet'] = line_info_h
                else:
                    if (x1_h + x2_h) / 2 < w / 2: temp_guideline_results['longi_left'] = line_info_h
                    else: temp_guideline_results['longi_right'] = line_info_h
        
        if 'fillet' in temp_guideline_results and 'longi_left' in temp_guideline_results and 'longi_right' in temp_guideline_results:
            l_pt = get_intersection(temp_guideline_results['fillet']['line'], temp_guideline_results['longi_left']['line'])
            r_pt = get_intersection(temp_guideline_results['fillet']['line'], temp_guideline_results['longi_right']['line'])
            if l_pt and r_pt:
                try:
                    _, _, H = get_absolute_pose(bgr, camera_matrix, dist_coeffs, np.array(l_pt), np.array(r_pt), is_dts=False)
                except Exception: H = None # ì‹¤íŒ¨ ì‹œ HëŠ” None
        if H is not None: print("  [INFO] Master Homography Matrix H calculated successfully.")

        processed_results = []
        left_longi_res = None
        right_longi_res = None
        fillet_res = None # fillet_resë„ í•¨ê»˜ ì´ˆê¸°í™”
        
        # [ì‹ ê·œ] 2. ë©”ì¸ ë£¨í”„ ì‹¤í–‰
        for rid, (cls, x1_roi, y1_roi, x2_roi, y2_roi) in enumerate(rois):
            # [ì¶”ê°€] í´ëž˜ìŠ¤ 0 ì²˜ë¦¬ ë¡œì§
            if cls == 0:
                print(f"    [INFO] Class 0 ROI ë°œê²¬, ë°”ìš´ë”© ë°•ìŠ¤ë§Œ í‘œì‹œí•©ë‹ˆë‹¤.")
                cv2.rectangle(ransac_vis, (x1_roi, y1_roi), (x2_roi, y2_roi), (255, 255, 255), 10)
                continue

            roi_bgr = bgr[y1_roi:y2_roi, x1_roi:x2_roi]
            if roi_bgr.size == 0: continue

            # [ì‹ ê·œ] ROI í¬ë¡­ ê°œë³„ ì €ìž¥
            roi_crops_dir = out_root / "ROI_Crops"
            roi_name = f"{p.stem}_cls{cls}_roi{rid}_{x1_roi}-{y1_roi}-{x2_roi}-{y2_roi}.png"
            cv2.imwrite(str(roi_crops_dir / roi_name), roi_bgr)

            # --- 1. ì „ì²˜ë¦¬ (ê·¸ë ˆì´ìŠ¤ì¼€ì¼ ìš°ì„ ) ---
            roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            roi_gray_blur = cv2.GaussianBlur(roi_gray, (3, 3), 0.8)
            S_roi = sharp_S(roi_gray_blur)
            mean_roi = float(roi_gray_blur.mean())
            roi_bgr_enhanced = enhance_color(roi_bgr, pre_gray=roi_gray_blur, pre_S=S_roi, pre_mean=mean_roi)
            enhanced_image_canvas[y1_roi:y2_roi, x1_roi:x2_roi] = roi_bgr_enhanced
            roi_gray_enhanced = cv2.cvtColor(roi_bgr_enhanced, cv2.COLOR_BGR2GRAY)

            # [ìž„ì‹œ ì €ìž¥] ROI ë³´ì •ë³¸ ë° ì•Œê³ ë¦¬ì¦˜ë³„ ë¼ì¸ ì˜¤ë²„ë ˆì´ ì €ìž¥
            _roi_dbg_dir = out_root / "ROI_Crops"
            _roi_base = f"{p.stem}_cls{cls}_roi{rid}"
            # ë³´ì •ë³¸ ì €ìž¥
            cv2.imwrite(str(_roi_dbg_dir / f"{_roi_base}_enh.png"), roi_bgr_enhanced)
            # ì•Œê³ ë¦¬ì¦˜ë³„ ìƒ‰ìƒ ì •ì˜ (AirLine í™•ìž¥ í¬í•¨)
            _algo_colors = {name: col for name, (_, col) in ALGOS.items()}
            _algo_colors.update({"AirLine_Q": (0, 255, 200), "AirLine_QG": (0, 200, 255)})

            # --- 2. ëª¨ë“  ì•Œê³ ë¦¬ì¦˜ìœ¼ë¡œ ì„  ê²€ì¶œ ---
            lines_by_algo = {}
            # ë¹„-AirLine ê³„ì—´ ì‹¤í–‰
            for n, (fn, _) in ALGOS.items():
                if n != "AirLine":
                    lines_by_algo[n] = fn(roi_gray_enhanced)
            # AirLineì„ ë‘ í”„ë¦¬ì…‹ìœ¼ë¡œ ë™ì‹œ ì‹¤í–‰
            airline_preset_Q = {
                "edgeThresh": -3.0,
                "simThresh": 0.98,
                "pixelNumThresh": airline_config.get("pixelNumThresh", 300),
            }
            airline_preset_QG = {
                "edgeThresh": 1.0,
                "simThresh": 0.75,
                "pixelNumThresh": airline_config.get("pixelNumThresh", 300),
            }
            lines_by_algo["AirLine_Q"] = run_airline(roi_bgr_enhanced, airline_preset_Q)
            lines_by_algo["AirLine_QG"] = run_airline(roi_bgr_enhanced, airline_preset_QG)

            # [ìž„ì‹œ ì €ìž¥] ì•Œê³ ë¦¬ì¦˜ë³„ ROI ì˜¤ë²„ë ˆì´ ì´ë¯¸ì§€ ì €ìž¥
            for _algo_name, _lines in lines_by_algo.items():
                _ov = roi_bgr_enhanced.copy()
                _col = _algo_colors.get(_algo_name, (255, 255, 255))
                if _lines is not None and _lines.size > 0:
                    for _x1, _y1, _x2, _y2 in _lines.astype(int):
                        cv2.line(_ov, (int(_x1), int(_y1)), (int(_x2), int(_y2)), _col, 3)
                cv2.imwrite(str(_roi_dbg_dir / f"{_roi_base}_{_algo_name}.png"), _ov)

            # --- 3. [ì¤‘ìš”] í•„í„°ë§ ì „ì˜ ì›ë³¸ ê²°ê³¼ë¥¼ ë¨¼ì € ì €ìž¥ìš©ìœ¼ë¡œ ëˆ„ì  ---
            for n, lines in lines_by_algo.items():
                lines_global = lines.copy()
                if lines_global.size:
                    lines_global[:, [0, 2]] += x1_roi
                    lines_global[:, [1, 3]] += y1_roi
                acc[n].append(lines_global)

            # --- 4. RANSAC ë° í•„í„°ë§ ---
            # í´ëž˜ìŠ¤ 1, 2 ë¨¼ì € ì²˜ë¦¬
            if cls in [1, 2]:
                # 1. ë°©í–¥ì„± í•„í„°
                filtered_after_diag = {}
                for algo, lines in lines_by_algo.items():
                    result_dict = filter_lines_by_diagonal(lines, roi_bgr.shape[1], roi_bgr.shape[0])
                    key = 'horizontal' if roi_bgr.shape[1] > roi_bgr.shape[0] else 'vertical'
                    filtered_after_diag[algo] = result_dict[key]

                # 2. "ì§€ëŠ¥í˜• ìž¬ì‹œë„" ì¤‘ì‹¬ ì˜ì—­ í•„í„°
                all_passed_diag_list = [lines for lines in filtered_after_diag.values() if lines.size > 0]
                passed_after_center = np.empty((0,4), dtype=np.float32)

                if all_passed_diag_list:
                    all_passed_diag = np.vstack(all_passed_diag_list)
                    
                    for tolerance in [0.10, 0.20, 0.30, 0.40, 0.50]:
                        passed_after_center = filter_line_by_centrality(all_passed_diag, roi_bgr.shape[1], roi_bgr.shape[0], tolerance_ratio=tolerance)
                        if passed_after_center.size > 0:
                            break
                
                # 3. ê°€ì¤‘ RANSACì„ ìœ„í•œ ìµœì¢… í›„ë³´ ìž¬êµ¬ì„±
                final_candidates = defaultdict(list)
                if passed_after_center.size > 0:
                    passed_center_set = {tuple(map(int, row)) for row in passed_after_center}
                    for algo, lines in filtered_after_diag.items():
                        if lines.size > 0:
                            for line in lines:
                                if tuple(map(int, line)) in passed_center_set:
                                    final_candidates[algo].append(line)
                
                for algo, lines in final_candidates.items():
                    final_candidates[algo] = np.array(lines)
                
                print(f"    [DEBUG]   - RANSAC í›„ë³´ (ê°€ì¤‘ì¹˜ ì ìš© ëŒ€ìƒ):")
                for algo, lines in final_candidates.items():
                    print(f"      - {algo}: {len(lines)}ê°œ ì„ ")

                ransac_line = find_best_fit_line_ransac(final_candidates, roi_bgr.shape[1], roi_bgr.shape[0])
                
                if ransac_line:
                    pt1, pt2 = ransac_line
                    pt1_global = (int(pt1[0] + x1_roi), int(pt1[1] + y1_roi))
                    pt2_global = (int(pt2[0] + x1_roi), int(pt2[1] + y1_roi))
                    
                    current_res = {
                        "class_id": cls,
                        "type": "ransac_line",
                        "line": [pt1_global[0], pt1_global[1], pt2_global[0], pt2_global[1]],
                        "roi": [x1_roi, y1_roi, x2_roi, y2_roi],
                        "airline_lines_in_roi": lines_by_algo.get("AirLine", np.empty((0,4)))
                    }
                    
                    processed_results.append(current_res)

                    if cls == 2:
                        if (x1_roi + x2_roi)/2 < w/2:
                            left_longi_res = current_res
                        else:
                            right_longi_res = current_res

                    col = {1: (255, 0, 0), 2: (0, 0, 255)}.get(cls, (255,0,255))
                    cv2.line(ransac_vis, pt1_global, pt2_global, col, 12)

            # ì´í›„ í´ëž˜ìŠ¤ 3, 4, 5, 6 ì²˜ë¦¬
            elif cls in [3, 4, 5, 6]:
                is_left = (x1_roi + x2_roi) / 2 < w / 2
                three_sides_roi = find_3_sides_of_collar(lines_by_algo, roi_bgr.shape[1], roi_bgr.shape[0], is_left)

                # ì—¬ê¸°ì„œ ì „ì—­ ì¢Œí‘œë¡œ ë³€í™˜ (ROI ì¢Œìƒë‹¨ì„ ë”í•´ì¤Œ)
                three_sides = {}
                for key, line in three_sides_roi.items():
                    if line is not None:
                        line_global = [line[0] + x1_roi, line[1] + y1_roi, line[2] + x1_roi, line[3] + y1_roi]
                        three_sides[key] = line_global

                longi_to_use = left_longi_res if is_left else right_longi_res

                print(f"    [DEBUG] Checking conditions: len(three_sides) = {len(three_sides)}, longi_to_use is not None: {longi_to_use is not None}")

                if len(three_sides) == 3 and longi_to_use:
                    p1 = get_intersection(three_sides['top'], three_sides['outer_vertical'])
                    p2 = get_intersection(three_sides['bottom'], three_sides['outer_vertical'])
                    p3 = get_intersection(three_sides['top'], longi_to_use['line'])
                    p4 = get_intersection(three_sides['bottom'], longi_to_use['line'])

                    final_points = [p for p in [p1, p2, p3, p4] if p is not None]

                    if len(final_points) == 4:
                        final_points = sort_rectangle_points_clockwise(final_points)

                    if len(final_points) == 4:
                        processed_results.append({
                            "class_id": cls,
                            "type": "collar_points",
                            "points": final_points
                        })
                        cv2.polylines(ransac_vis, [np.array(final_points, dtype=np.int32)], True, (0,255,0), 12)
                        # RANSAC_combinedì—ë„ í‘œì‹œë˜ë„ë¡ ìœ ì§€(í˜„ìž¬ ransac_visê°€ ì €ìž¥ë¨)

        # --- 2. ì¢Œí‘œ ê³„ì‚° ë° JSON íŠ¹ì§• ì¶”ì¶œ (2ë‹¨ê³„) ---
        fillet_line = None
        longi_lines = {"left": [], "right": []}
        collar_item = None
        
        # 1. ì²˜ë¦¬ëœ ê²°ê³¼ ë¶„ë¥˜
        for res in processed_results:
            if res["class_id"] == 1 and res["type"] == "ransac_line":
                fillet_line = res["line"]
            elif res["class_id"] == 2 and res["type"] == "ransac_line":
                # ROIì˜ ì¤‘ì‹¬ xì¢Œí‘œë¥¼ ê¸°ì¤€ìœ¼ë¡œ ì¢Œ/ìš° êµ¬ë¶„
                roi_center_x = (res["roi"][0] + res["roi"][2]) / 2
                if roi_center_x < w / 2:
                    longi_lines["left"].append(res)
                else:
                    longi_lines["right"].append(res)
            elif res["type"] == "collar_points":
                collar_item = res

        # 2. ì¢Œí‘œ ê³„ì‚°
        coords = output_data["coordinates"]
        
        # í´ëž˜ìŠ¤ 2ê°€ ì¢Œ/ìš° í•˜ë‚˜ì”© ìžˆë‹¤ê³  ê°€ì •í•˜ê³  ì²«ë²ˆì§¸ ê²ƒë§Œ ì‚¬ìš©
        left_longi_res = longi_lines["left"][0] if longi_lines["left"] else None
        right_longi_res = longi_lines["right"][0] if longi_lines["right"] else None

        if fillet_line and left_longi_res:
            pt = get_intersection(fillet_line, left_longi_res["line"])
            if pt: coords["longi_left_lower_x"], coords["longi_left_lower_y"] = pt
        
        if fillet_line and right_longi_res:
            pt = get_intersection(fillet_line, right_longi_res["line"])
            if pt: coords["longi_right_lower_x"], coords["longi_right_lower_y"] = pt

        # [ìµœì¢… ìˆ˜ì •] Longiê°€ ì—†ì„ ê²½ìš°, Hole ROIì™€ 'ì´ì°¨ ê³¡ì„  ê°ì†'ìœ¼ë¡œ ì¢Œí‘œ ì¶”ì •
        if fillet_line:
            fillet_dx = fillet_line[2] - fillet_line[0]
            fillet_dy = fillet_line[3] - fillet_line[1]
            # ê°ë„ë¥¼ 0(ìˆ˜í‰)~1(ìˆ˜ì§) ë²”ìœ„ë¡œ ì •ê·œí™”
            normalized_angle = np.arctan2(np.abs(fillet_dy), np.abs(fillet_dx)) / (np.pi / 2)
            
            # [ìˆ˜ì •] "ì´ì°¨ ì´ì§•(Quadratic Easing)"ì„ ì‚¬ìš©í•˜ì—¬ ê°ë„ì— ë”°ë¥¸ ì˜¤í”„ì…‹ ê°ì†Œë¥¼ ê°€ì†í™”
            power = 0.5
            interpolation_factor = (1 - normalized_angle) ** power

            # ì™¼ìª½ Longi ì—†ê³  ì™¼ìª½ Hole ìžˆì„ ë•Œ
            if coords["longi_left_lower_x"] == 0 and output_data["is_hole_left"] == 1:
                left_hole_boxes = [b for b in boxes_by_class.get(0, []) if (b[0] + b[2]) / 2 < w / 2]
                if left_hole_boxes:
                    hole_box = min(left_hole_boxes, key=lambda b: b[0])
                    
                    min_offset = (hole_box[2] - hole_box[0]) * 0.3
                    max_offset = (hole_box[2] - hole_box[0]) * 0.9
                    dynamic_offset = min_offset + (max_offset - min_offset) * interpolation_factor
                    
                    # [í•µì‹¬ ìˆ˜ì •] í™€ì˜ 'ì˜¤ë¥¸ìª½(ì•ˆìª½)' ê²½ê³„ì—ì„œ ì•ˆìª½ìœ¼ë¡œ ì˜¤í”„ì…‹ì„ ëºŒ
                    virtual_x = int(hole_box[2] - dynamic_offset)
                    virtual_line = [virtual_x, 0, virtual_x, h]
                    
                    pt = get_intersection(fillet_line, virtual_line)
                    if pt:
                        coords["longi_left_lower_x"], coords["longi_left_lower_y"] = pt
                        print(f"  [INFO] Left lower point ESTIMATED INWARDLY at x={virtual_x}")

            # ì˜¤ë¥¸ìª½ Longi ì—†ê³  ì˜¤ë¥¸ìª½ Hole ìžˆì„ ë•Œ
            if coords["longi_right_lower_x"] == 0 and output_data["is_hole_right"] == 1:
                right_hole_boxes = [b for b in boxes_by_class.get(0, []) if (b[0] + b[2]) / 2 >= w / 2]
                if right_hole_boxes:
                    hole_box = max(right_hole_boxes, key=lambda b: b[2])

                    min_offset = (hole_box[2] - hole_box[0]) * 0.3
                    max_offset = (hole_box[2] - hole_box[0]) * 0.9
                    dynamic_offset = min_offset + (max_offset - min_offset) * interpolation_factor
                    
                    # [í•µì‹¬ ìˆ˜ì •] í™€ì˜ 'ì™¼ìª½(ì•ˆìª½)' ê²½ê³„ì—ì„œ ì•ˆìª½ìœ¼ë¡œ ì˜¤í”„ì…‹ì„ ë”í•¨
                    virtual_x = int(hole_box[0] + dynamic_offset)
                    virtual_line = [virtual_x, 0, virtual_x, h]
                    
                    pt = get_intersection(fillet_line, virtual_line)
                    if pt:
                        coords["longi_right_lower_x"], coords["longi_right_lower_y"] = pt
                        print(f"  [INFO] Right lower point ESTIMATED INWARDLY at x={virtual_x}")

        # [ìˆ˜ì •] ê³„ì¸µì  Upper Point íƒìƒ‰ ë¡œì§ -> ìˆ˜ì„ ì˜ ë°œ ì „ëžµ íê¸°í•˜ê³  ë‹¨ìˆœí™”
        upper_pt_left = find_upper_point_by_intersection(left_longi_res)
        if not upper_pt_left:
            upper_pt_left = find_upper_point_by_roi_fallback(left_longi_res)

        upper_pt_right = find_upper_point_by_intersection(right_longi_res)
        if not upper_pt_right:
            upper_pt_right = find_upper_point_by_roi_fallback(right_longi_res)

        if upper_pt_left: coords["longi_left_upper_x"], coords["longi_left_upper_y"] = upper_pt_left
        if upper_pt_right: coords["longi_right_upper_x"], coords["longi_right_upper_y"] = upper_pt_right
        
        # [ìˆ˜ì •] Collar Point íƒìƒ‰ ë¡œì§ -> ìœ„ì¹˜ ê¸°ë°˜ìœ¼ë¡œ ë‹¨ìˆœí™”
        if collar_item:
            points = np.array(collar_item["points"])
            
            if len(points) == 4:
                # 4ê°œ êµì ì˜ xì¢Œí‘œ ì¤‘ì‹¬ ê³„ì‚°
                collar_center_x = np.mean(points[:, 0])
                
                # xì¢Œí‘œ ê¸°ì¤€ìœ¼ë¡œ ì ë“¤ì„ ì •ë ¬
                sorted_by_x = sorted(points, key=lambda p: p[0])

                target_points = []
                # ì¹¼ë¼ê°€ ì´ë¯¸ì§€ ì™¼ìª½ì— ìžˆìœ¼ë©´, xê°’ì´ í° ë‘ ì  (ì˜¤ë¥¸ìª½ ë³€)ì„ ì„ íƒ
                if collar_center_x < w / 2:
                    target_points = sorted_by_x[2:]
                # ì¹¼ë¼ê°€ ì´ë¯¸ì§€ ì˜¤ë¥¸ìª½ì— ìžˆìœ¼ë©´, xê°’ì´ ìž‘ì€ ë‘ ì  (ì™¼ìª½ ë³€)ì„ ì„ íƒ
                else:
                    target_points = sorted_by_x[:2]

                if len(target_points) == 2:
                    p_a, p_b = target_points[0], target_points[1]
    
                    # yê°’ì— ë”°ë¼ upper, lower ê²°ì •
                    if p_a[1] < p_b[1]:
                        coords["collar_left_upper_x"], coords["collar_left_upper_y"] = int(p_a[0]), int(p_a[1])
                        coords["collar_left_lower_x"], coords["collar_left_lower_y"] = int(p_b[0]), int(p_b[1])
                    else:
                        coords["collar_left_upper_x"], coords["collar_left_upper_y"] = int(p_b[0]), int(p_b[1])
                        coords["collar_left_lower_x"], coords["collar_left_lower_y"] = int(p_a[0]), int(p_a[1])
        
        # [ì¶”ê°€] í˜¸ëª¨ê·¸ëž˜í”¼ ì ìš© ì „ì˜ ì›ë³¸ ì¢Œí‘œë¥¼ ì‹œê°í™”ìš©ìœ¼ë¡œ ë°±ì—…
        points_to_draw_orig = {
            "L_LOWER": (coords["longi_left_lower_x"], coords["longi_left_lower_y"]),
            "R_LOWER": (coords["longi_right_lower_x"], coords["longi_right_lower_y"]),
            "L_UPPER": (coords["longi_left_upper_x"], coords["longi_left_upper_y"]),
            "R_UPPER": (coords["longi_right_upper_x"], coords["longi_right_upper_y"]),
            "C_LOWER": (coords["collar_left_lower_x"], coords["collar_left_lower_y"]),
            "C_UPPER": (coords["collar_left_upper_x"], coords["collar_left_upper_y"]),
        }

        # --- 3. 6-DoF ìžì„¸ ì¶”ì • ---
        if camera_matrix is not None and dist_coeffs is not None:
            l_fillet_pt = np.array([coords["longi_left_lower_x"], coords["longi_left_lower_y"]], dtype='int32')
            r_fillet_pt = np.array([coords["longi_right_lower_x"], coords["longi_right_lower_y"]], dtype='int32')

            # í•„ë › í¬ì¸íŠ¸ê°€ ìœ íš¨í•  ë•Œë§Œ ìžì„¸ ì¶”ì • ì‹œë„
            if np.all(l_fillet_pt != 0) and np.all(r_fillet_pt != 0):
                print("  [INFO] Attempting to estimate camera pose...")
                try:
                    # [ìˆ˜ì •] Pose Estimation ì‹œê°í™” ì €ìž¥ì„ ìœ„í•´ save_dir, img_path ì¸ìž ì „ë‹¬
                    pose_vis_save_dir = out_root / "Pose_Estimation_Vis"
                    abs_tvecs, abs_rvecs, H = get_absolute_pose(bgr, camera_matrix, dist_coeffs, l_fillet_pt, r_fillet_pt, is_dts=False, save_dir=pose_vis_save_dir, img_path=p)
                    
                    if abs_tvecs is None: # ë§ˆì»¤ ê²€ì¶œ ì‹¤íŒ¨ ë“±ì˜ ì´ìœ ë¡œ Noneì´ ë°˜í™˜ëœ ê²½ìš°
                        print("  [WARN] get_absolute_pose returned None. Skipping further pose processing.")
                        continue

                    output_data["camera_pose"]["x"] = float(abs_tvecs[0])
                    output_data["camera_pose"]["y"] = float(abs_tvecs[1])
                    output_data["camera_pose"]["z"] = float(abs_tvecs[2])
                    output_data["camera_pose"]["pitch"] = float(abs_rvecs[0])
                    output_data["camera_pose"]["yaw"] = float(abs_rvecs[1])
                    output_data["camera_pose"]["roll"] = float(abs_rvecs[2])
                    print("  [INFO] Pose estimation successful.")

                    # í˜¸ëª¨ê·¸ëž˜í”¼ ì ìš©
                    if H is not None:
                        # 1. ë³€í™˜í•  ëª¨ë“  ì¢Œí‘œë¥¼ (N, 1, 2) í˜•íƒœì˜ numpy ë°°ì—´ë¡œ ë§Œë“¦
                        original_points = []
                        keys = []
                        for key, value in coords.items():
                            if key.endswith('_x'):
                                y_key = key.replace('_x', '_y')
                                if coords[y_key] != 0:
                                    original_points.append([[coords[key], coords[y_key]]])
                                    keys.append(key.replace('_x', ''))

                        if original_points:
                            original_points_np = np.array(original_points, dtype=np.float32)
                            transformed_points_np = cv2.perspectiveTransform(original_points_np, H)
                            
                            for i, base_key in enumerate(keys):
                                trans_pt = transformed_points_np[i][0]
                                coords[base_key + '_x'] = int(trans_pt[0])
                                coords[base_key + '_y'] = int(trans_pt[1])
                            print("  [INFO] Homography applied to all coordinates.")
                        
                        # [ì¶”ê°€] í˜¸ëª¨ê·¸ëž˜í”¼ ì ìš©ëœ ì´ë¯¸ì§€ ë° ì¢Œí‘œ ì‹œê°í™”
                        warped_image = cv2.warpPerspective(bgr, H, (w, h))
                        transformed_points_to_draw = {
                            "L_LOWER": (coords["longi_left_lower_x"], coords["longi_left_lower_y"]),
                            "R_LOWER": (coords["longi_right_lower_x"], coords["longi_right_lower_y"]),
                            "L_UPPER": (coords["longi_left_upper_x"], coords["longi_left_upper_y"]),
                            "R_UPPER": (coords["longi_right_upper_x"], coords["longi_right_upper_y"]),
                            "C_LOWER": (coords["collar_left_lower_x"], coords["collar_left_lower_y"]),
                            "C_UPPER": (coords["collar_left_upper_x"], coords["collar_left_upper_y"]),
                        }
                        for label, (px, py) in transformed_points_to_draw.items():
                             if px != 0 and py != 0:
                                color = (0, 0, 255)
                                if "UPPER" in label: color = (255, 100, 0)
                                if "C_" in label: color = (0, 255, 0)
                                cv2.circle(warped_image, (px, py), radius=10, color=color, thickness=-1)
                                cv2.putText(warped_image, label, (px + 15, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                        
                        cv2.imwrite(str(out_root / "Homography_Results" / f"{p.stem}_homography.png"), warped_image)
                        print("  [INFO] Saved homography-transformed image with points.")

                        # [ì¶”ê°€] í˜¸ëª¨ê·¸ëž˜í”¼ ê¸°ë°˜ìœ¼ë¡œ Hole í­ ìž¬ê³„ì‚°í•˜ì—¬ JSON ê°±ì‹ 
                        try:
                            transformed_left_w = None
                            transformed_right_w = None
                            if hole_boxes:
                                for h_box in hole_boxes:
                                    hx1, hy1, hx2, hy2 = h_box
                                    pts = np.array([[[hx1, hy1]], [[hx2, hy1]], [[hx1, hy2]], [[hx2, hy2]]], dtype=np.float32)
                                    tpts = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
                                    top_w = float(np.linalg.norm(tpts[1] - tpts[0]))
                                    bot_w = float(np.linalg.norm(tpts[3] - tpts[2]))
                                    width_warp = (top_w + bot_w) * 0.5
                                    cx = float(np.mean(tpts[:, 0]))
                                    if cx < w / 2:
                                        if (transformed_left_w is None) or (width_warp > transformed_left_w):
                                            transformed_left_w = width_warp
                                    else:
                                        if (transformed_right_w is None) or (width_warp > transformed_right_w):
                                            transformed_right_w = width_warp
                            if transformed_left_w is not None:
                                output_data["is_hole_left"] = 1
                                output_data["hole_left_bounding_width"] = float(transformed_left_w)
                                print(f"  [INFO] Updated left hole width (warped): {transformed_left_w:.2f} px (~{transformed_left_w/20.0:.2f} cm)")
                            if transformed_right_w is not None:
                                output_data["is_hole_right"] = 1
                                output_data["hole_right_bounding_width"] = float(transformed_right_w)
                                print(f"  [INFO] Updated right hole width (warped): {transformed_right_w:.2f} px (~{transformed_right_w/20.0:.2f} cm)")
                        except Exception as e:
                            print(f"  [WARN] Failed to update hole widths via homography: {e}")

                        # --- 5. Pixel Scalar ê³„ì‚° ---
                        print("  [INFO] Calculating pixel scalars from transformed coordinates...")
                        
                        # Fillet ê¸¸ì´
                        if coords["longi_right_lower_x"] != 0 and coords["longi_left_lower_x"] != 0:
                            output_data["pixel_scalar"]["fillet"] = float(abs(coords["longi_right_lower_x"] - coords["longi_left_lower_x"]))

                        # Longi ê¸¸ì´
                        longi_lengths = []
                        if coords["longi_left_upper_y"] != 0 and coords["longi_left_lower_y"] != 0:
                            longi_lengths.append(abs(coords["longi_left_upper_y"] - coords["longi_left_lower_y"]))
                        if coords["longi_right_upper_y"] != 0 and coords["longi_right_lower_y"] != 0:
                            longi_lengths.append(abs(coords["longi_right_upper_y"] - coords["longi_right_lower_y"]))
                        
                        if longi_lengths:
                            output_data["pixel_scalar"]["longi"] = float(np.mean(longi_lengths))

                        # Collar ê¸¸ì´
                        if coords["collar_left_upper_x"] != 0:
                            if collar_item and 'points' in collar_item:
                                collar_pts_orig = np.array(collar_item['points'], dtype=np.float32).reshape(-1, 1, 2)
                                collar_pts_trans = cv2.perspectiveTransform(collar_pts_orig, H)
                                
                                x_coords = collar_pts_trans[:, 0, 0]
                                y_coords = collar_pts_trans[:, 0, 1]
                                
                                width = np.max(x_coords) - np.min(x_coords)
                                height = np.max(y_coords) - np.min(y_coords)

                                output_data["pixel_scalar"]["collar_horizontal"] = float(width)
                                output_data["pixel_scalar"]["collar_vertical"] = float(height)

                except Exception as e:
                    print(f"  [WARN] Pose estimation failed: {e}")
            else:
                print("  [INFO] Fillet points not found, skipping pose estimation.")

        # [ì‚­ì œ] ìµœì¢… êµì  ì‹œê°í™” ë¡œì§ (ìœ„ë¡œ ì´ë™í–ˆìŒ)
        
        # --- ì´ë¯¸ì§€ ë£¨í”„ ëë‚œ í›„ íŒŒì¼ ì €ìž¥ ---
        #cv2.imwrite(str(out_root / "Collar_Filter_Debug" / f"{p.stem}_collar_debug.png"), collar_debug_vis)
        # cv2.imwrite(str(out_root / "Welding_Filter_Debug" / f"{p.stem}_welding_debug.png"), welding_debug_vis)  # disabled to save space

        # [ì¶”ê°€] RANSAC_combined ì €ìž¥ ì „ì— ë°±ì—…í•´ë‘” ì›ë³¸ ì¢Œí‘œë¡œ ì  ê·¸ë¦¬ê¸°
        for label, (px, py) in points_to_draw_orig.items():
            if px != 0 and py != 0:
                color = (0, 0, 255)  # Default Red (LOWER)
                if "UPPER" in label: color = (255, 100, 0)  # Blue
                if "C_" in label: color = (0, 255, 0)      # Green (Collar)
                cv2.circle(ransac_vis, (px, py), radius=16, color=color, thickness=-1)
                cv2.putText(ransac_vis, label, (px + 22, py + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3)
        
        # [ì¶”ê°€] ROI ë³´ì • ì ìš©ë³¸ë§Œ ì €ìž¥ (ì‹œì—°ìš©)
        try:
            cv2.imwrite(str(out_root / "enhance_color" / f"{p.stem}_roi_enh.png"), enhanced_image_canvas)
        except Exception as e:
            print(f"  [WARN] Failed to save ROI enhance_color composite: {e}")
        
        cv2.imwrite(str(out_root / "RANSAC_combined" / f"{p.stem}_ransac.png"), ransac_vis)
        # cv2.imwrite(str(out_root / "enhanced_full_image" / f"{p.stem}_enhanced.jpg"), enhanced_image_canvas)  # disabled to save space
        
        # [ì¶”ê°€] JSON íŒŒì¼ ì €ìž¥
        json_path = out_root / "final_json_results" / f"{p.stem}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=4)

        # [ìˆ˜ì •] ì•Œê³ ë¦¬ì¦˜ë³„ ê²°ê³¼ ì €ìž¥ (ê¸°ì¡´ + AirLine_Q, AirLine_QG í¬í•¨)
        save_algo_names = list(ALGOS.keys()) + ["AirLine_Q", "AirLine_QG"]
        base_colors = {name: col for name, (_, col) in ALGOS.items()}
        base_colors.update({
            "AirLine_Q": (0, 255, 200),
            "AirLine_QG": (0, 200, 255),
        })

        for n in save_algo_names:
            vis = bgr.copy()
            all_lines_for_algo = [ln for ln in acc.get(n, []) if ln.size > 0]
            if not all_lines_for_algo:
                cv2.imwrite(str(out_root / n / f"{p.stem}_{n}.png"), vis)
                continue

            for rid_save, lines_save in enumerate(acc.get(n, [])):
                if lines_save.size == 0:
                    continue

                if rid_save < len(rois):
                    cls_save = rois[rid_save][0]
                else:
                    cls_save = -1

                # AirLine ê³„ì—´ì€ í´ëž˜ìŠ¤ ìƒ‰ìƒ ê·œì¹™ ì ìš©
                if n.startswith("AirLine"):
                    base_col = base_colors.get(n, (0, 255, 255))
                    col = {1: (255, 0, 0), 2: (0, 0, 255)}.get(
                        cls_save, (0, 255, 0) if cls_save in [3, 4, 5, 6] else base_col
                    )
                else:
                    col = base_colors.get(n, (255, 255, 255))

                for lx1, ly1, lx2, ly2 in lines_save.astype(int):
                    cv2.line(vis, (lx1, ly1), (lx2, ly2), col, 3)

            cv2.imwrite(str(out_root / n / f"{p.stem}_{n}.png"), vis)

            final_lines_json = np.vstack(all_lines_for_algo)
            with open(out_root / n / f"{p.stem}_{n}.json", "w") as f:
                json.dump(final_lines_json.tolist(), f)

        # [ì¶”ê°€] ë©”ëª¨ë¦¬ ì •ë¦¬ ë° ìƒíƒœ ì¶œë ¥
        process_mem = psutil.Process(os.getpid())
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [MEMORY] - CPU: {process_mem.memory_info().rss / 1024 ** 2:.1f} MB | GPU: {torch.cuda.memory_allocated() / 1024 ** 2:.1f} MB (Cached: {torch.cuda.memory_reserved() / 1024 ** 2:.1f} MB)")


def find_upper_point_by_intersection(longi_res):
    """AirLine ìˆ˜ì§ êµì°¨ì„ ì„ ì´ìš©í•´ Upper Pointë¥¼ ì°¾ìŠµë‹ˆë‹¤."""
    if not longi_res: return None
            
    longi_line = np.array(longi_res["line"])
    roi = longi_res["roi"]
    x1_r, y1_r, x2_r, y2_r = roi
    airline_lines_roi = longi_res["airline_lines_in_roi"]
    
    if airline_lines_roi.size == 0: return None

    longi_dx = longi_line[2] - longi_line[0]
    longi_dy = longi_line[3] - longi_line[1]
    longi_angle = np.rad2deg(np.mod(np.arctan2(longi_dy, longi_dx), np.pi))
    
    candidate_intersections = []
    # [ì¶”ê°€] ROI ë†’ì´ ë° ìƒìœ„ ì˜ì—­ ê¸°ì¤€ ì„¤ì •
    roi_height = y2_r - y1_r
    upper_region_y_threshold = roi_height * 0.15 # ìƒìœ„ 15%

    for al_line in airline_lines_roi:
        al_dx = al_line[2] - al_line[0]
        al_dy = al_line[3] - al_line[1]
        al_angle = np.rad2deg(np.mod(np.arctan2(al_dy, al_dx), np.pi))
        
        angle_diff = abs(longi_angle - al_angle)
        if abs(angle_diff - 90) < 15:
            midpoint_y = (al_line[1] + al_line[3]) / 2
            if midpoint_y < upper_region_y_threshold:
                al_line_global = al_line + [x1_r, y1_r, x1_r, y1_r]
                pt = get_intersection(longi_line, al_line_global)
                if pt:
                    candidate_intersections.append(pt)
    
    if candidate_intersections:
        return min(candidate_intersections, key=lambda p: p[1])
    return None

def find_upper_point_by_roi_fallback(longi_res):
    """ROI ê²½ê³„ë¥¼ ê¸°ì¤€ìœ¼ë¡œ Upper Point í´ë°± ë¡œì§ì„ ìˆ˜í–‰í•©ë‹ˆë‹¤."""
    if not longi_res: return None
    longi_line = longi_res["line"]
    x1_r, y1_r, x2_r, y2_r = longi_res["roi"]
    lx1, ly1, lx2, ly2 = longi_line
    
    # User's Tweak: y_intersect + height * 0.035
    offset = (y2_r - y1_r) * 0.035

    if (lx2 - lx1) == 0:
        return (int(lx1), int(y1_r + offset))
    else:
        m = (ly2 - ly1) / (lx2 - lx1)
        c = ly1 - m * lx1
        y_intersect = y1_r
        x_intersect = (y_intersect - c) / m
        return (int(x_intersect), int(y_intersect + offset))

def find_3_sides_of_collar(lines_by_algo, roi_w, roi_h, is_left_side):
    # AirLine ë‘ í”„ë¦¬ì…‹ ë³‘í•© ì‚¬ìš©, ì—†ìœ¼ë©´ ê¸°íƒ€ ì•Œê³ ë¦¬ì¦˜ í´ë°± ë³‘í•©
    merged = []
    for key in ("AirLine_Q", "AirLine_QG"):
        arr = lines_by_algo.get(key)
        if arr is not None and arr.size > 0:
            merged.append(arr)
    if merged:
        airline_lines = np.vstack(merged)
    else:
        # í´ë°±: FLD/LSD/Hough ë³‘í•©
        merged_fb = []
        for key in ("FLD", "LSD", "Hough"):
            arr = lines_by_algo.get(key)
            if arr is not None and arr.size > 0:
                merged_fb.append(arr)
        if not merged_fb:
            return {}
        airline_lines = np.vstack(merged_fb)

    airline_lines = np.clip(airline_lines, [0, 0, 0, 0], [roi_w, roi_h, roi_w, roi_h])

    directional_groups = filter_lines_by_diagonal(airline_lines, roi_w, roi_h)
    h_lines = directional_groups['horizontal']
    v_lines = directional_groups['vertical']

    # Topê³¼ Bottom í›„ë³´ ì„ ì •
    top_lines = [l for l in h_lines if max(l[1], l[3]) < roi_h * 0.2]
    bottom_lines = [l for l in h_lines if min(l[1], l[3]) > roi_h * 0.8]

    print(f"[DEBUG] Top í›„ë³´ ê°œìˆ˜: {len(top_lines)}ê°œ")
    for i, l in enumerate(top_lines):
        length = np.hypot(l[2]-l[0], l[3]-l[1])
        print(f"  [Top í›„ë³´ {i}] ì¢Œí‘œ: {l}, ê¸¸ì´: {length:.2f}")

    print(f"[DEBUG] Bottom í›„ë³´ ê°œìˆ˜: {len(bottom_lines)}ê°œ")
    for i, l in enumerate(bottom_lines):
        length = np.hypot(l[2]-l[0], l[3]-l[1])
        print(f"  [Bottom í›„ë³´ {i}] ì¢Œí‘œ: {l}, ê¸¸ì´: {length:.2f}")

    # ê¸¸ì´ì™€ ì—°ê²°ì„±ì„ ê³ ë ¤í•œ ìµœì¢… ì„ ì •
    top_line = max(top_lines, key=lambda l: (np.hypot(l[2]-l[0], l[3]-l[1]), -max(l[1], l[3])), default=None)
    bottom_line = max(bottom_lines, key=lambda l: (np.hypot(l[2]-l[0], l[3]-l[1]), min(l[1], l[3])), default=None)

    if top_line is not None:
        print(f"[DEBUG] ìµœì¢… ì„ íƒëœ Top: {top_line}, ê¸¸ì´: {np.hypot(top_line[2]-top_line[0], top_line[3]-top_line[1]):.2f}")
    if bottom_line is not None:
        print(f"[DEBUG] ìµœì¢… ì„ íƒëœ Bottom: {bottom_line}, ê¸¸ì´: {np.hypot(bottom_line[2]-bottom_line[0], bottom_line[3]-bottom_line[1]):.2f}")

    outer_v_line = None
    if len(v_lines) > 0:
        if is_left_side:
            right_lines = [l for l in v_lines if min(l[0], l[2]) > roi_w * 0.7]
            outer_v_line = max(right_lines, key=lambda l: (np.hypot(l[2]-l[0], l[3]-l[1]), (l[0]+l[2])/2), default=None)
            print(f"[DEBUG] Right(Outer Vertical) í›„ë³´ ê°œìˆ˜: {len(right_lines)}ê°œ")
            for i, l in enumerate(right_lines):
                mid_x = (l[0]+l[2])/2
                length = np.hypot(l[2]-l[0], l[3]-l[1])
                print(f"  [Right í›„ë³´ {i}] ì¢Œí‘œ: {l}, ì¤‘ì x: {mid_x:.2f}, ê¸¸ì´: {length:.2f}")
        else:
            left_lines = [l for l in v_lines if max(l[0], l[2]) < roi_w * 0.3]
            outer_v_line = max(left_lines, key=lambda l: (np.hypot(l[2]-l[0], l[3]-l[1]), -(l[0]+l[2])/2), default=None)
            print(f"[DEBUG] Left(Outer Vertical) í›„ë³´ ê°œìˆ˜: {len(left_lines)}ê°œ")
            for i, l in enumerate(left_lines):
                mid_x = (l[0]+l[2])/2
                length = np.hypot(l[2]-l[0], l[3]-l[1])
                print(f"  [Left í›„ë³´ {i}] ì¢Œí‘œ: {l}, ì¤‘ì x: {mid_x:.2f}, ê¸¸ì´: {length:.2f}")

    if outer_v_line is not None:
        print(f"[DEBUG] ìµœì¢… ì„ íƒëœ Outer Vertical: {outer_v_line}")

    found_edges = {}
    if top_line is not None: found_edges['top'] = top_line
    if bottom_line is not None: found_edges['bottom'] = bottom_line
    if outer_v_line is not None: found_edges['outer_vertical'] = outer_v_line
        
    return found_edges

def sort_rectangle_points_clockwise(pts):
    """
    ë„¤ ì ì„ ì‹œê³„ë°©í–¥ìœ¼ë¡œ ì •ë ¬í•©ë‹ˆë‹¤.
    ì¢Œìƒë‹¨ ì ì—ì„œ ì‹œìž‘í•˜ì—¬ ì‹œê³„ë°©í–¥ìœ¼ë¡œ ìˆœì„œë¥¼ ë§Œë“­ë‹ˆë‹¤.
    """
    pts = np.array(pts)
    # ì¤‘ì‹¬ì  ê³„ì‚°
    center = np.mean(pts, axis=0)

    # ê° ì ì˜ ì¤‘ì‹¬ì  ëŒ€ë¹„ ê°ë„ ê³„ì‚°
    angles = np.arctan2(pts[:,1] - center[1], pts[:,0] - center[0])

    # ê°ë„ê°€ ìž‘ì€ ìˆœì„œëŒ€ë¡œ ì •ë ¬ (ë°˜ì‹œê³„ë°©í–¥)
    sort_idx = np.argsort(angles)

    # ì‹œê³„ë°©í–¥ìœ¼ë¡œ ë°”ê¾¸ë ¤ë©´ ìˆœì„œë¥¼ ë’¤ì§‘ìŒ
    sorted_pts = pts[sort_idx[::-1]]

    return sorted_pts.astype(int).tolist()
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ 5. CLI ë° ì‹¤í—˜ ì‹¤í–‰ê¸° â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if __name__ == "__main__":
    print(f"í˜„ìž¬ ìž‘ì—… ë””ë ‰í† ë¦¬: {os.getcwd()}")
    if not os.path.exists(os.path.join(os.path.dirname(__file__))):
        print("ì˜¤ë¥˜: ì´ ìŠ¤í¬ë¦½íŠ¸ëŠ” í”„ë¡œì íŠ¸ ë£¨íŠ¸(samsung2024)ì—ì„œ ì‹¤í–‰í•´ì•¼ í•©ë‹ˆë‹¤.")
        sys.exit(1)

    ap = argparse.ArgumentParser(description="ì„  ê²€ì¶œ ì•Œê³ ë¦¬ì¦˜ íŒŒë¼ë¯¸í„° ì¡°í•© í…ŒìŠ¤íŠ¸")
    ap.add_argument("--data_dir", required=True, help="ë°ì´í„°ì…‹ ë£¨íŠ¸ (ë‚´ë¶€ì— image, labels í´ë” ì¡´ìž¬)")
    ap.add_argument("--out_dir", default="./exp_lines", help="ê²°ê³¼ë¥¼ ì €ìž¥í•  ë£¨íŠ¸ í´ë”")
    args = ap.parse_args()

    # --- ì‹¤í—˜ íŒŒë¼ë¯¸í„° ì…‹ ì •ì˜ ---
    param_sets = []
    px_thresholds = [300] # 300ì˜ ì„±ëŠ¥ì´ ê°€ìž¥ ì¢‹ìŒ
    # (edgeThresh, simThresh) ì¡°í•©
    # [ìˆ˜ì •] í…ŒìŠ¤íŠ¸í•  ì „ëžµë§Œ ë‚¨ê¸°ê³  ì£¼ì„ ì²˜ë¦¬
    strategies = {
        # "Strict":                   (1.0, 0.98),
        # "Generous":                 (-1.0, 0.85),
        "QuantityFocused":          (-3.0, 0.98),
        #"QualityFocused":           (1.0, 0.85),
        "QualityFocused_GenerousSim": (1.0, 0.75), 
    }

    for name, (edge, sim) in strategies.items():
        for px in px_thresholds:
            param_sets.append({
                "name": f"strategy={name}_px={px}",
                "config": {"edgeThresh": edge, "simThresh": sim, "pixelNumThresh": px}
            })

    # --- ì‹¤í—˜ ì‹¤í–‰ ---
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_out_dir = Path(f"{args.out_dir}")
    print(f"ì´ {len(param_sets)}ê°œì˜ íŒŒë¼ë¯¸í„° ì…‹ìœ¼ë¡œ ì‹¤í—˜ì„ ì‹œìž‘í•©ë‹ˆë‹¤.")
    print(f"ê²°ê³¼ëŠ” '{base_out_dir}' í´ë”ì— ì €ìž¥ë©ë‹ˆë‹¤.")

    for param in tqdm(param_sets, desc="Total Progress"):
        # ê° íŒŒë¼ë¯¸í„° ì…‹ì„ ìœ„í•œ ë³„ë„ì˜ ì¶œë ¥ í´ë” ìƒì„±
        out_path_for_set = base_out_dir / param["name"] 
        process(Path(args.data_dir), out_path_for_set, param["config"])

    print("ëª¨ë“  ì‹¤í—˜ì´ ì™„ë£Œë˜ì—ˆìŠµë‹ˆë‹¤.")

    # --- [ì¶”ê°€] í›„ì²˜ë¦¬: ì¶”ë¡  ë° í‰ê°€ ì‹¤í–‰ ---
    print("\n--- ëª¨ë“  ì‹¤í—˜ ì™„ë£Œ. ì¶”ë¡  ë° í‰ê°€ë¥¼ ì‹œìž‘í•©ë‹ˆë‹¤. ---") 
    
    # # MLP ëª¨ë¸ ë¡œë“œ
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # model = CoordNet().to(device)
    # try:
    #     state = torch.load(MLP_MODEL_PATH, map_location=device)
    #     model.load_state_dict(state)
    #     model.eval()
    #     print(f"ì¶”ë¡  ëª¨ë¸ ë¡œë“œ ì„±ê³µ: {MLP_MODEL_PATH}")
    # except FileNotFoundError:
    #     print(f"[ì˜¤ë¥˜] ì¶”ë¡  ëª¨ë¸ íŒŒì¼ì„ ì°¾ì„ ìˆ˜ ì—†ìŠµë‹ˆë‹¤: {MLP_MODEL_PATH}. í›„ì²˜ë¦¬ë¥¼ ê±´ë„ˆëœë‹ˆë‹¤.")
    #     sys.exit(1)
    
    # ê° ì‹¤í—˜ ê²°ê³¼ì— ëŒ€í•´ ì¶”ë¡ /í‰ê°€ ì‹¤í–‰
    for param in param_sets:
        out_path_for_set = base_out_dir / param["name"]
        print(f"\n>>> '{param['name']}' ê²°ê³¼ì— ëŒ€í•œ í›„ì²˜ë¦¬ ì‹œìž‘...")
        
        inference_input_dir = out_path_for_set / "final_json_results"
        inference_result_dir = out_path_for_set / "inference_results"
        
        if not inference_input_dir.is_dir() or not any(inference_input_dir.iterdir()):
            print(f"  [ê²½ê³ ] ì¶”ë¡ í•  JSON íŒŒì¼ì´ ì—†ê±°ë‚˜ í´ë”ë¥¼ ì°¾ì„ ìˆ˜ ì—†ìŠµë‹ˆë‹¤. ê±´ë„ˆëœë‹ˆë‹¤: {inference_input_dir}")
            continue
            
        # ì¶”ë¡  ì‹¤í–‰
        run_formula_based_inference(str(inference_input_dir), str(inference_result_dir))
        calculate_final_information(str(inference_input_dir), str(inference_result_dir))
        # í‰ê°€ ì‹¤í–‰ (ë¼ë²¨ í´ë”ê°€ ìžˆëŠ” ê²½ìš°)
        labels_dir = Path(args.data_dir) / "labels"
        if labels_dir.is_dir():
            run_evaluation(str(inference_result_dir), str(labels_dir))
        else:
            print(f"  [ì •ë³´] ë¼ë²¨ í´ë”ë¥¼ ì°¾ì„ ìˆ˜ ì—†ì–´ í‰ê°€ë¥¼ ê±´ë„ˆëœë‹ˆë‹¤: {labels_dir}")
            
    print("\n--- ëª¨ë“  í›„ì²˜ë¦¬ ìž‘ì—…ì´ ì™„ë£Œë˜ì—ˆìŠµë‹ˆë‹¤. ---")
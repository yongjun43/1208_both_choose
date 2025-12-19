#!/usr/bin/env python3
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Crack detector (TensorRT YOLO segment) with:
- soft-mask feathering over patches
- global probability normalization (after loop)
- binarization -> component labeling
- longest skeleton path per component (length in mm)
- robust post-filters to reject contamination (thickness/length/edge/confidence)
Compatible with main_app.py (returns: results, global_path_mask, global_crack_mask)
"""

import time
from math import hypot
from PyQt5.QtCore import QObject, pyqtSignal
import cv2
import numpy as np
import scipy.ndimage as ndi
from skimage.morphology import skeletonize
from ultralytics import YOLO

# ───────── 하이퍼파라미터 ─────────
MM_PER_PX       = 0.1077

# YOLO / Seg
CONF_THRESH     = 0.25
IOU_THRESH_NMS  = 0.40
DEVICE          = 0            # "cuda:0" 도 가능

# Patch tiling
PATCH_SIZE      = 1024
OVERLAP_RATIO   = 0.21         # step = PATCH_SIZE * (1-OVERLAP_RATIO)

# Morphology (denoise)
ERODE_K_PATCH   = 3            # component(라벨링 후 sub-crop)에 적용(0이면 스킵)
ERODE_K_SKEL    = 0            # skeletonize 전 침식(0이면 스킵)

# Soft-mask blending
THRESH_GLOBAL   = 0.50         # 전역 확률맵 binarize
WINDOW_POWER    = 2.5          # feather 윈도우 모양 (↑면 중앙 가중 ↑)

# Post-filter rules (오염/글리치 컷)
MIN_LEN_MM         = 3.0       # 너무 짧은 건 제거
MIN_AREA_PER_LEN   = 0.6       # (px / mm) 면적/길이 하한(너무 가늘면 컷)
MAX_WIDTH_PX       = 25.0      # 평균 두께 상한(너무 두꺼운 오염선 컷)
MIN_WIDTH_PX       = 0.0       # 평균 두께 하한(너무 가느다란 잡선 컷, 필요시 0으로)
EDGE_MARGIN_PX     = 63        # 프레임 가장자리 글리치 제거
MIN_MEAN_PROB      = 0.10      # 전역 확률맵 평균(컴포넌트 내부) 하한

# ───────── 유틸 ─────────
def _cosine_window_2d(h: int, w: int, p: float = 2.0) -> np.ndarray:
    """중앙=1, 가장자리=0로 감소하는 2D 코사인 윈도우(분리형)"""
    y = np.hanning(h)
    x = np.hanning(w)
    wy = np.power(y, p)
    wx = np.power(x, p)
    return np.outer(wy, wx).astype(np.float32)
def _grid_1d(total: int, win: int, step: int):
    """
    [0, total-win] 구간을 step 간격으로 덮되,
    마지막 타일은 꼭 total-win 에 '정렬'해서 오버슈트 방지.
    예) 0, 902, 1804  (필요 시) 2012 (=total-win)
    """
    if total <= win:
        return [0]
    xs = list(range(0, max(0, total - win + 1), step))  # overshoot 없음
    if xs[-1] != (total - win):
        xs.append(total - win)  # 오른쪽/아래 끝 정렬
    return xs
def _erode_bool(mask: np.ndarray, k: int) -> np.ndarray:
    """k>0 이면 침식 후 bool mask 반환"""
    if k <= 0:
        return mask
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.erode(mask.astype(np.uint8), ker).astype(bool)
# [ADD]
class _CrackSignals(QObject):
    # (results, global_path_mask, global_crack_mask)
    done = pyqtSignal(object, object, object)

# ───────── 메인 클래스 ─────────
class CrackGraph:
    """
    Feathered soft-mask global merging → binarize → label → per-component longest-path.
    """
    SPUR_LEN = 2  # skeleton spur trimming length

    def __init__(self, model_path: str, mm_per_px: float = MM_PER_PX):
        self.mm_per_px = mm_per_px
        self._signals = _CrackSignals()
        self.sig_done = self._signals.done

        assert PATCH_SIZE == 1024, \
            f"Engine input is 1024. Set PATCH_SIZE=1024 (now {PATCH_SIZE})."
        try:
            # 세그먼트 태스크 명시 (auto 'detect' 추정 경고 차단)
            self.model = YOLO(model_path, task="segment")
            # 엔진/추론 파라미터 고정 (Ultralytics 내부 추정/변경 방지)
            self.model.overrides.update(dict(
                imgsz=PATCH_SIZE,
                conf=CONF_THRESH,
                iou=IOU_THRESH_NMS,
                device=DEVICE,
                half=True,
                verbose=False,
                retina_masks=False,
                agnostic_nms=False
            ))
            # 공통 예측 인자 (타일 추론 호출 시 사용)
            self._pred_kw = dict(
                imgsz=PATCH_SIZE,
                conf=CONF_THRESH,
                iou=IOU_THRESH_NMS,
                device=DEVICE,
                half=True,
                verbose=False,
                # 필요 시 아래 옵션으로 추가 튜닝
                # agnostic_nms=False,
                retina_masks=False,  # 속도↑(메모리↓), 마스크 해상도 약간 저하
            )
            print(f"[CrackGraph] TensorRT/YOLO segment loaded: {model_path}")
        except Exception as e:
            print(f"[CrackGraph][ERROR] Load model failed: {e}")
            raise
        self.mm_per_px = mm_per_px

    # --- helpers ---
    def _px_from_mm(self, mm: float) -> float:
        return mm / max(self.mm_per_px, 1e-9)

    def _adj(self, skel_bool: np.ndarray):
        ys, xs = np.nonzero(skel_bool)
        pts = set(zip(ys, xs))
        if not pts:
            return {}, set()

        N8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
        adj = {p: [] for p in pts}
        for y, x in pts:
            for dy, dx in N8:
                q = (y + dy, x + dx)
                if q in pts:
                    adj[(y, x)].append(q)

        # 끝점에서 짧은 가지(<=SPUR_LEN) 제거
        def trim(p):
            path, cur, prv = [p], p, None
            while len(adj[cur]) == 2 and len(path) <= self.SPUR_LEN:
                nxt = adj[cur][0] if adj[cur][1] == prv else adj[cur][1]
                prv, cur = cur, nxt
                path.append(cur)
            if len(path) <= self.SPUR_LEN:
                for u, v in zip(path, path[1:]):
                    if v in adj[u]: adj[u].remove(v)
                    if u in adj[v]: adj[v].remove(u)

        for p in [p for p in pts if len(adj[p]) == 1]:
            trim(p)

        return adj, pts

    def _longest_path_mask_and_len_mm(self, mask_bool: np.ndarray):
        """
        입력: 단일 컴포넌트 이진 마스크(boolean, bbox crop)
        출력: 최장 경로 mask(bool, 같은 크기), 길이(mm, 소수1)
        """
        skel = skeletonize(_erode_bool(mask_bool, ERODE_K_SKEL))
        adj, pts = self._adj(skel)
        if not pts:
            return np.zeros_like(mask_bool, bool), 0.0, 0.0

        endpoints = [p for p in pts if len(adj[p]) == 1] or list(pts)

        def bfs(src):
            visited = {src}
            q = [(src, 0.0)]
            parent = {src: None}
            far, far_d = src, 0.0
            while q:
                cur, d = q.pop(0)
                if d > far_d:
                    far, far_d = cur, d
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        parent[nxt] = cur
                        q.append((nxt, d + hypot(cur[0]-nxt[0], cur[1]-nxt[1])))
            return far, parent

        u, _ = bfs(endpoints[0])
        v, parent = bfs(u)
        # 경로 복원
        path = [v]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        path = path[::-1]

        # 길이(px→mm)a[0]-b[0], a[1]-b[1]) for a, b in zip(path, path[1:]))
        px_len = sum(hypot(a[0]-b[0], a[1]-b[1]) for a, b in zip(path, path[1:]))
        mm = round(px_len * self.mm_per_px, 1)

        pm = np.zeros_like(mask_bool, np.uint8)
        for p1, p2 in zip(path, path[1:]):
            cv2.line(pm, (p1[1], p1[0]), (p2[1], p2[0]), 1, 1)

        print(f"[crack] path_len_nodes={len(path)}  path_mask_sum={pm.sum()}  length_mm={mm}")
        return pm.astype(bool), mm, px_len

    # --- 메인 ---
    # --- 메인 ---
    def detect(self, image_bgr: np.ndarray):
        """
        Returns:
          crack_analysis_results: List[dict(id, bbox, mask, path_mask, length_mm, avg_width_px, mean_prob)]
          global_path_mask: np.uint8(H,W)
          global_crack_mask: np.uint8(H,W)
        """
        t0 = time.perf_counter()
        H, W = image_bgr.shape[:2]
        step = int(PATCH_SIZE * (1 - OVERLAP_RATIO))

        # 전역 soft probability & 가중치 누적 버퍼
        global_prob = np.zeros((H, W), np.float32)
        global_wsum = np.zeros((H, W), np.float32)

        # 기본 feather 윈도우(정규 패치 크기용). 경계 패치는 on-the-fly로 생성
        blend_w_full = _cosine_window_2d(PATCH_SIZE, PATCH_SIZE, p=WINDOW_POWER)

        # 1) 패치 추론 + feathered soft-mask 합성
        step = int(PATCH_SIZE * (1 - OVERLAP_RATIO))

        ys = _grid_1d(H, PATCH_SIZE, step)     # 오버슈트 없는 정렬형 그리드
        xs = _grid_1d(W, PATCH_SIZE, step)

        pcount = 0
        for y in ys:
            for x in xs:
                patch = image_bgr[y:y+PATCH_SIZE, x:x+PATCH_SIZE]  # 항상 1024x1024
                ph, pw = patch.shape[:2]
                pcount += 1

                res = self.model.predict(
                    source=patch, conf=CONF_THRESH, iou=IOU_THRESH_NMS,
                    device=DEVICE, imgsz=PATCH_SIZE, verbose=False
                )[0]
                if res.masks is None:
                    continue

                # (N, hM, wM) 보통 (N, PATCH_SIZE, PATCH_SIZE)
                pmasks = res.masks.data.detach().cpu().numpy().astype(np.float32)
                if pmasks.size == 0:
                    continue

                # 인스턴스 결합(픽셀별 최대) → (hM, wM)
                patch_prob_model = pmasks.max(axis=0)

                # 모델 해상도 → 실제 패치크기(ph, pw)로 리사이즈
                patch_prob = cv2.resize(
                    patch_prob_model, (pw, ph), interpolation=cv2.INTER_LINEAR
                )  # (ph, pw)

                # feather 윈도우(경계 패치면 맞춤 생성)
                if ph == PATCH_SIZE and pw == PATCH_SIZE:
                    win = blend_w_full
                else:
                    win = _cosine_window_2d(ph, pw, p=WINDOW_POWER)

                # 가중 누적
                wpatch = patch_prob * win
                # 안전 가드(개발 중 디버깅용)
                # assert wpatch.shape == (ph, pw)
                # assert global_prob[y:y+ph, x:x+pw].shape == wpatch.shape

                global_prob[y:y+ph, x:x+pw] += wpatch
                global_wsum[y:y+ph, x:x+pw] += win

        # 2) 전역 정규화(루프 밖에서 단 한 번) → 이진화
        valid = (global_wsum > 1e-6)
        global_prob[valid] /= global_wsum[valid]
        global_prob[~valid] = 0.0
        global_crack_mask = (global_prob >= THRESH_GLOBAL).astype(np.uint8)

        # 3) 라벨링 → 각 컴포넌트 최장경로
        labeled, n_cc = ndi.label(global_crack_mask.astype(bool))
        comps = []
        for lab in range(1, n_cc + 1):
            sub = (labeled == lab)
            if sub.sum() == 0:
                continue
            ys, xs = np.nonzero(sub)
            y1, x1 = ys.min(), xs.min()
            y2, x2 = ys.max() + 1, xs.max() + 1
            sub_crop = sub[y1:y2, x1:x2]

            # (선택) 얇은 연결 제거
            if ERODE_K_PATCH > 0:
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE_K_PATCH, ERODE_K_PATCH))
                sub_crop = cv2.erode(sub_crop.astype(np.uint8), ker).astype(bool)

            path_mask, length_mm, length_px = self._longest_path_mask_and_len_mm(sub_crop)

            # --- 프리필터: 너무 작고(대각선) 희박(mean_prob)하면 skeleton 생략 ---
            diag_px = ((y2 - y1)**2 + (x2 - x1)**2) ** 0.5
            mean_prob_local = float(global_prob[y1:y2, x1:x2][sub_crop].mean()) if sub_crop.any() else 0.0

            # 오버랩 낮춘 상태 방어선: 너무 작은 후보 + 낮은 확률은 drop
            if diag_px < 12 and mean_prob_local < 0.12:
                # print(f"[SKIP] tiny_diag={diag_px:.1f}px mean={mean_prob_local:.3f}")
                continue

            comps.append(dict(
                bbox=(x1, y1, x2, y2),
                mask=sub_crop,
                path_mask=path_mask,      # ← 한 번만!
                length_mm=length_mm,
                length_px=length_px,
            ))

        # 4) 후처리 규칙 (오염 컷)
        filtered = []

        def _rej(reason, extra=""):
            print(f"[FILTER_DROP] {reason} {extra}")

        for c in comps:
            x1, y1, x2, y2 = c["bbox"]
            area_px = int(c["mask"].sum())
            length_mm = float(c["length_mm"])
            length_px = float(c.get("length_px", 0.0))
            avg_width_px = area_px / max(length_px, 1.0)
            
            # 규칙 1: 길이 컷
            if length_mm < MIN_LEN_MM:
                _rej("len", f"len_mm={length_mm:.2f} < {MIN_LEN_MM}")
                continue

            # 규칙 2: 면적/길이 (너무 가늘면 컷)
            if (area_px / max(length_mm, 1e-6)) < MIN_AREA_PER_LEN:
                _rej("area/len", f"area={area_px}, len_mm={length_mm:.2f}, thr={MIN_AREA_PER_LEN}")
                continue

            # 규칙 3: 평균 두께 컷 (너무 두꺼움)
            if avg_width_px > MAX_WIDTH_PX:
                _rej("avg_width_max", f"avg_w={avg_width_px:.2f} > {MAX_WIDTH_PX}")
                continue

            # (선택) 너무 얇음 컷
            if avg_width_px < MIN_WIDTH_PX:
                _rej("avg_width_min", f"avg_w={avg_width_px:.2f} < {MIN_WIDTH_PX}")
                continue

            # 규칙 4: 프레임 가장자리 글리치 컷
            if (x1 < EDGE_MARGIN_PX or y1 < EDGE_MARGIN_PX or
                (W - x2) < EDGE_MARGIN_PX or (H - y2) < EDGE_MARGIN_PX):
                _rej("edge", f"bbox={c['bbox']}, edge_margin={EDGE_MARGIN_PX}")
                continue

            # 규칙 5: 전역 확률 평균 컷
            mean_prob = float(global_prob[y1:y2, x1:x2][c["mask"]].mean()) if area_px > 0 else 0.0
            if mean_prob < MIN_MEAN_PROB:
                _rej("mean_prob", f"mean={mean_prob:.3f} < {MIN_MEAN_PROB}")
                continue

            c["avg_width_px"] = avg_width_px
            c["mean_prob"]    = mean_prob
            filtered.append(c)

        print(f"[FILTER_SUMMARY] before={len(comps)} after={len(filtered)}")
        comps = filtered


        # 5) 시각화 마스크 생성
        global_path_mask = np.zeros((H, W), dtype=np.uint8)   # 최장 경로만
        for c in comps:
            x1, y1, x2, y2 = c["bbox"]
            # 보기 편하게 경로를 약간 굵게
            pm_d = cv2.dilate(
                c["path_mask"].astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )
            global_path_mask[y1:y2, x1:x2] |= pm_d

        # 6) 결과 포맷 (main_app.py 호환)
        crack_analysis_results = []
        for i, c in enumerate(comps, 1):
            crack_analysis_results.append({
                "id": i,
                "bbox": c["bbox"],
                "mask": c["mask"],              # bool (bbox crop)
                "path_mask": c["path_mask"],    # bool (bbox crop)
                "length_mm": c["length_mm"],
                "avg_width_px": c.get("avg_width_px"),
                "mean_prob": c.get("mean_prob"),
            })

        t1 = time.perf_counter()
        print(f"[TILES] ny={len(ys)} nx={len(xs)} patches={pcount} step={step}")
        print(f"[CrackGraph] patches merged={pcount}  comps={len(comps)}  time={t1 - t0:.2f}s")

        try:
            self._signals.done.emit(crack_analysis_results, global_path_mask, global_crack_mask)
        except Exception as e:
            print(f"[CRACK_EMIT] emit error: {e}")

        return crack_analysis_results, global_path_mask, global_crack_mask



# ───────── 기존 main_app.py 호환을 위해 ─────────
CrackDetector = CrackGraph

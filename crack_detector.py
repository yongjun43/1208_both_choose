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
from collections import deque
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

    _OFFS8 = [(-1,-1),(-1,0),(-1,1),
              (0,-1),        (0,1),
              (1,-1),(1,0),(1,1)]

    def _trim_short_spurs_fast(self, skel_u8: np.ndarray, spur_len: int):
        """endpoint에서 spur_len 이내에 junction(deg>=3) 만나면 그 가지만 제거 (가벼운 버전)"""
        if spur_len <= 0:
            return skel_u8

        h, w = skel_u8.shape
        ker = np.ones((3,3), np.uint8); ker[1,1] = 0
        deg = cv2.filter2D(skel_u8, -1, ker, borderType=cv2.BORDER_CONSTANT)

        endpoints = list(zip(*np.where((skel_u8 > 0) & (deg == 1))))
        if not endpoints:
            return skel_u8

        for (sy, sx) in endpoints:
            y, x = sy, sx
            py, px = -999, -999
            path = [(y, x)]
            ok = False

            for _ in range(spur_len):
                # 다음 이웃(스켈레톤=1) 하나만 따라가기
                nxt = None
                for dy, dx in self._OFFS8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and skel_u8[ny, nx] and not (ny == py and nx == px):
                        nxt = (ny, nx)
                        break
                if nxt is None:
                    break
                py, px = y, x
                y, x = nxt
                path.append((y, x))

                # junction 도달
                if deg[y, x] >= 3:
                    ok = True
                    break
                # 중간에 끊기면 탈출
                if deg[y, x] != 2:
                    break

            if ok:
                for yy, xx in path:
                    skel_u8[yy, xx] = 0

        return skel_u8

    def _bfs_farthest(self, skel_u8: np.ndarray, start_idx: int):
        """unweighted BFS(steps)로 farthest + parent 반환 (빠름)"""
        h, w = skel_u8.shape
        n = h * w
        visited = np.zeros(n, dtype=np.uint8)
        parent  = np.full(n, -1, dtype=np.int32)
        dist    = np.full(n, -1, dtype=np.int32)

        dq = deque([start_idx])
        visited[start_idx] = 1
        dist[start_idx] = 0
        far = start_idx

        while dq:
            idx = dq.popleft()
            d = dist[idx]
            if d > dist[far]:
                far = idx
            y = idx // w
            x = idx - y * w

            for dy, dx in self._OFFS8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and skel_u8[ny, nx]:
                    nidx = ny * w + nx
                    if not visited[nidx]:
                        visited[nidx] = 1
                        parent[nidx] = idx
                        dist[nidx] = d + 1
                        dq.append(nidx)

        return far, parent

    def _longest_path_mask_and_len_mm(self, mask_bool: np.ndarray):
        """
        (교체 버전)
        - skeletonize 후 adjacency dict 없이 BFS 2번
        - path_mask는 좌표 찍기(pm[y,x]=1)
        - (선택) 큰 컴포넌트는 downscale해서 더 빠르게
        """
        h0, w0 = mask_bool.shape[:2]

        # --- (선택) 큰 컴포넌트 downscale (속도 폭발) ---
        scale = 1.0
        if max(h0, w0) >= 300:     # 경험상 300~400부터 이득 큼
            scale = 0.5

        if scale != 1.0:
            sw, sh = int(w0 * scale), int(h0 * scale)
            small = cv2.resize(mask_bool.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            small = mask_bool

        # skeletonize (가능하면 C단 thinning으로 교체 가능)
        skel = skeletonize(_erode_bool(small, ERODE_K_SKEL))
        skel_u8 = skel.astype(np.uint8)

        # spur trimming(빠른 버전)
        skel_u8 = self._trim_short_spurs_fast(skel_u8, self.SPUR_LEN)

        ys, xs = np.nonzero(skel_u8)
        if ys.size == 0:
            return np.zeros_like(mask_bool, bool), 0.0, 0.0

        h, w = skel_u8.shape
        ker = np.ones((3,3), np.uint8); ker[1,1] = 0
        deg = cv2.filter2D(skel_u8, -1, ker, borderType=cv2.BORDER_CONSTANT)

        endpoints = np.column_stack(np.where((skel_u8 > 0) & (deg == 1)))
        if endpoints.size > 0:
            sy, sx = endpoints[0]
        else:
            sy, sx = ys[0], xs[0]

        start = int(sy) * w + int(sx)

        u, _      = self._bfs_farthest(skel_u8, start)
        v, parent = self._bfs_farthest(skel_u8, u)

        # 경로 복원 (v -> u)
        path_idx = []
        cur = v
        while cur != -1:
            path_idx.append(cur)
            cur = parent[cur]
        path_idx.reverse()

        # 길이(px): hypot 누적 (스케일 보정 포함)
        py = np.array([p // w for p in path_idx], dtype=np.float32)
        px = np.array([p - (p // w) * w for p in path_idx], dtype=np.float32)
        dpx = np.hypot(np.diff(py), np.diff(px)).sum()
        # 원본 스케일로 환산
        length_px_full = float(dpx / max(scale, 1e-9))
        mm = round(length_px_full * self.mm_per_px, 1)

        # path mask 만들기(찍기) → 원본 크기로 복원
        pm_small = np.zeros((h, w), np.uint8)
        pm_small[py.astype(np.int32), px.astype(np.int32)] = 1

        if scale != 1.0:
            pm_full = cv2.resize(pm_small, (w0, h0), interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            pm_full = pm_small.astype(bool)

        return pm_full, mm, length_px_full

    def __init__(self, model_path: str, mm_per_px: float = MM_PER_PX):
        self.mm_per_px = mm_per_px
        self._signals = _CrackSignals()
        self.sig_done = self._signals.done
        self._ker_erode_patch = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE_K_PATCH, ERODE_K_PATCH)) if ERODE_K_PATCH>0 else None
        self._ker_path_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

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


    def detect(self, image_bgr: np.ndarray):
        t0 = time.perf_counter()
        H, W = image_bgr.shape[:2]
        step = int(PATCH_SIZE * (1 - OVERLAP_RATIO))

        # ✅ 시간 분해용 누적
        t_pred = 0.0
        t_masks_cpu = 0.0
        t_merge = 0.0
        t_cc = 0.0
        t_skel = 0.0
        t_filters = 0.0

        global_prob = np.zeros((H, W), np.float32)
        global_wsum = np.zeros((H, W), np.float32)
        blend_w_full = _cosine_window_2d(PATCH_SIZE, PATCH_SIZE, p=WINDOW_POWER)

        ys = _grid_1d(H, PATCH_SIZE, step)
        xs = _grid_1d(W, PATCH_SIZE, step)

        pcount = 0

        # 1) 패치 추론 + soft-merge
        for y in ys:
            for x in xs:
                patch = image_bgr[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                ph, pw = patch.shape[:2]
                pcount += 1

                t1 = time.perf_counter()
                res = self.model.predict(source=patch, **self._pred_kw)[0]
                t_pred += (time.perf_counter() - t1)

                if res.masks is None:
                    continue

                # masks -> numpy (여기가 은근 병목일 수 있음)
                t1 = time.perf_counter()
                pmasks = res.masks.data.detach().cpu().numpy().astype(np.float32)
                t_masks_cpu += (time.perf_counter() - t1)

                if pmasks.size == 0:
                    continue

                patch_prob_model = pmasks.max(axis=0)

                # resize + weighted merge
                t1 = time.perf_counter()
                patch_prob = cv2.resize(patch_prob_model, (pw, ph), interpolation=cv2.INTER_LINEAR)

                win = blend_w_full if (ph == PATCH_SIZE and pw == PATCH_SIZE) else _cosine_window_2d(ph, pw, p=WINDOW_POWER)
                wpatch = patch_prob * win

                global_prob[y:y+ph, x:x+pw] += wpatch
                global_wsum[y:y+ph, x:x+pw] += win
                t_merge += (time.perf_counter() - t1)

        t_loop_end = time.perf_counter()

        # 2) normalize + binarize
        valid = (global_wsum > 1e-6)
        global_prob[valid] /= global_wsum[valid]
        global_prob[~valid] = 0.0
        global_crack_mask = (global_prob >= THRESH_GLOBAL).astype(np.uint8)

        # 3) connected components (C단)
        mask_u8 = (global_crack_mask > 0).astype(np.uint8)

        t1 = time.perf_counter()
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        t_cc += (time.perf_counter() - t1)

        comps = []
        for lab in range(1, num):
            x, y, w, h, area = stats[lab]
            if area <= 0:
                continue

            sub_crop = (labels[y:y+h, x:x+w] == lab)

            if ERODE_K_PATCH > 0:
                sub_crop = cv2.erode(sub_crop.astype(np.uint8), self._ker_erode_patch).astype(bool)

            t1 = time.perf_counter()
            path_mask, length_mm, length_px = self._longest_path_mask_and_len_mm(sub_crop)
            t_skel += (time.perf_counter() - t1)

            mean_prob_local = float(global_prob[y:y+h, x:x+w][sub_crop].mean()) if sub_crop.any() else 0.0
            diag_px = (w*w + h*h) ** 0.5
            if diag_px < 12 and mean_prob_local < 0.12:
                continue

            comps.append(dict(
                bbox=(x, y, x+w, y+h),
                mask=sub_crop,
                path_mask=path_mask,
                length_mm=length_mm,
                length_px=length_px,
            ))

        # 4) 후처리 필터
        t1 = time.perf_counter()

        filtered = []
        def _rej(reason, extra=""):
            print(f"[FILTER_DROP] {reason} {extra}")

        for c in comps:
            x1, y1, x2, y2 = c["bbox"]
            area_px = int(c["mask"].sum())
            length_mm = float(c["length_mm"])
            length_px = float(c.get("length_px", 0.0))
            avg_width_px = area_px / max(length_px, 1.0)

            if length_mm < MIN_LEN_MM:
                _rej("len", f"len_mm={length_mm:.2f} < {MIN_LEN_MM}")
                continue

            if (area_px / max(length_mm, 1e-6)) < MIN_AREA_PER_LEN:
                _rej("area/len", f"area={area_px}, len_mm={length_mm:.2f}, thr={MIN_AREA_PER_LEN}")
                continue

            if avg_width_px > MAX_WIDTH_PX:
                _rej("avg_width_max", f"avg_w={avg_width_px:.2f} > {MAX_WIDTH_PX}")
                continue

            if avg_width_px < MIN_WIDTH_PX:
                _rej("avg_width_min", f"avg_w={avg_width_px:.2f} < {MIN_WIDTH_PX}")
                continue

            if (x1 < EDGE_MARGIN_PX or y1 < EDGE_MARGIN_PX or
                (W - x2) < EDGE_MARGIN_PX or (H - y2) < EDGE_MARGIN_PX):
                _rej("edge", f"bbox={c['bbox']}, edge_margin={EDGE_MARGIN_PX}")
                continue

            mean_prob = float(global_prob[y1:y2, x1:x2][c["mask"]].mean()) if area_px > 0 else 0.0
            if mean_prob < MIN_MEAN_PROB:
                _rej("mean_prob", f"mean={mean_prob:.3f} < {MIN_MEAN_PROB}")
                continue

            c["avg_width_px"] = avg_width_px
            c["mean_prob"] = mean_prob
            filtered.append(c)

        comps = filtered
        t_filters = (time.perf_counter() - t1)

        # 5) global_path_mask
        global_path_mask = np.zeros((H, W), dtype=np.uint8)
        for c in comps:
            x1, y1, x2, y2 = c["bbox"]
            pm_d = cv2.dilate(c["path_mask"].astype(np.uint8), self._ker_path_dilate, iterations=1)
            global_path_mask[y1:y2, x1:x2] |= pm_d

        crack_analysis_results = []
        for i, c in enumerate(comps, 1):
            crack_analysis_results.append({
                "id": i,
                "bbox": c["bbox"],
                "mask": c["mask"],
                "path_mask": c["path_mask"],
                "length_mm": c["length_mm"],
                "avg_width_px": c.get("avg_width_px"),
                "mean_prob": c.get("mean_prob"),
            })

        t_end = time.perf_counter()
        t_total = t_end - t0
        t_post = t_end - t_loop_end
        print(f"[TILES] ny={len(ys)} nx={len(xs)} patches={pcount} step={step}")
        print(f"[TIME_LOOP_END] pred={t_pred*1000.0:.1f}ms  post={t_post*1000.0:.1f}ms")
        print(
            f"[TIME_SPLIT] total={t_total:.3f}s | "
            f"pred={t_pred:.3f}s, masks_cpu={t_masks_cpu:.3f}s, merge={t_merge:.3f}s, "
            f"cc={t_cc:.3f}s, skel+path={t_skel:.3f}s, filters={t_filters:.3f}s | "
            f"comps={len(comps)}"
        )

        try:
            self._signals.done.emit(crack_analysis_results, global_path_mask, global_crack_mask)
        except Exception as e:
            print(f"[CRACK_EMIT] emit error: {e}")

        return crack_analysis_results, global_path_mask, global_crack_mask



# ───────── 기존 main_app.py 호환을 위해 ─────────
CrackDetector = CrackGraph

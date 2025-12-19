#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Measure *longest endpoint-to-endpoint path* for every crack component
and overlay only that path.
"""

import cv2
import time
import numpy as np
from math import hypot
from skimage.morphology import skeletonize
import networkx as nx
from ultralytics import YOLO
from scipy.spatial.distance import cdist
import scipy.ndimage as ndi

# ───────── 하이퍼파라미터 ─────────
MM_PER_PX      = 0.1077
CONF_THRESH    = 0.25
IOU_THRESH_NMS = 0.40
ERODE_K_PATCH = 3
ERODE_K_SKEL = 0 	
LINK_DIST_PX = 6         
LINK_PIXELS_MIN = 5
PATCH_SIZE     = 1024               # 패치 크기
OVERLAP_RATIO  = 0.20               # 패치 간 오버랩 비율
DEVICE         = 0

# ───────── 유틸 함수 ─────────
def _erode_bool(mask: np.ndarray, k: int) -> np.ndarray:
    """k>0 이면 침식 후 bool mask 반환"""
    if k <= 0:
        return mask
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.erode(mask.astype(np.uint8), ker).astype(bool)

def mask_min_distance(frag1, frag2) -> float:
    """두 fragment mask 간 최소 픽셀 거리"""
    y1, x1 = np.nonzero(frag1["mask"])
    y2, x2 = np.nonzero(frag2["mask"])
    if y1.size == 0 or y2.size == 0:
        return 1e9
    y1g, x1g = y1 + frag1["bbox"][1], x1 + frag1["bbox"][0]
    y2g, x2g = y2 + frag2["bbox"][1], x2 + frag2["bbox"][0]
    return cdist(np.column_stack((y1g, x1g)), np.column_stack((y2g, x2g))).min()

# ───────── CrackGraph ─────────
class CrackGraph:
    SPUR_LEN      = 2
    MIN_MASK_IOU  = 0.1   # 충분히 겹치면 병합

    def __init__(self, model_path, mm_per_px: float = MM_PER_PX):
        try:
            # TensorRT 엔진 파일 로드
            self.model = YOLO(model_path, task="segment")
            print(f"CrackGraph: TensorRT engine loaded successfully from {model_path}")
        except Exception as e:
            print(f"CrackGraph Error: Failed to load TensorRT engine from {model_path}. Error: {e}")
            raise
            
        self.mm_per_px = mm_per_px

    # ---------- skeleton adjacency ----------
    def _adj(self, sk):
        ys, xs = np.nonzero(sk)
        pts = set(zip(ys, xs))
        if not pts:
            return {}, set()
        N = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
        adj = {p: [] for p in pts}
        for y, x in pts:
            for dy, dx in N:
                q = (y + dy, x + dx)
                if q in pts:
                    adj[(y, x)].append(q)

        # 끝점에서 SPUR_LEN 이하 가지 치기
        def trim(p):
            path, cur, prv = [p], p, None
            while len(adj[cur]) == 2 and len(path) <= self.SPUR_LEN:
                nxt = adj[cur][0] if adj[cur][1] == prv else adj[cur][1]
                prv, cur = cur, nxt
                path.append(cur)
            if len(path) <= self.SPUR_LEN:
                for u, v in zip(path, path[1:]):
                    adj[u].remove(v)
                    adj[v].remove(u)

        for p in [p for p in pts if len(adj[p]) == 1]:
            trim(p)
        return adj, pts

    # ---------- 가장 긴 경로 ----------
    def _longest(self, mask_bool):
        skel = skeletonize(_erode_bool(mask_bool, ERODE_K_SKEL))
        adj, pts = self._adj(skel)
        if not pts:
            return np.zeros_like(mask_bool, bool), 0.0

        endpoints = [p for p in pts if len(adj[p]) == 1] or list(pts)

        def bfs(src):
            vis, q = {src}, [(src, 0)]
            par, far, fd = {src: None}, src, 0
            while q:
                cur, d = q.pop(0)
                if d > fd:
                    far, fd = cur, d
                for nxt in adj[cur]:
                    if nxt not in vis:
                        vis.add(nxt)
                        par[nxt] = cur
                        q.append((nxt, d + hypot(cur[0]-nxt[0], cur[1]-nxt[1])))
            return far, par

        u, _ = bfs(endpoints[0])
        v, par = bfs(u)
        path = [v]
        while par[path[-1]] is not None:
            path.append(par[path[-1]])
        path = path[::-1]

        px = sum(hypot(a[0]-b[0], a[1]-b[1]) for a, b in zip(path, path[1:]))
        mm = round(px * self.mm_per_px, 1)

        pm = np.zeros_like(mask_bool, np.uint8)
        for p1, p2 in zip(path, path[1:]):
            cv2.line(pm, (p1[1], p1[0]), (p2[1], p2[0]), 1, 1)
        print(f"[DEBUG] crack_detector: path length={len(path)}, path_mask sum={pm.sum()}, mm={mm}")
        return pm.astype(bool), mm

    # ---------- fragment 병합 + 길이 ----------
    def cluster_and_longest_paths(self, frags):
        if not frags:
            return []
        G = nx.Graph()
        G.add_nodes_from(range(len(frags)))

        def overlap(f1, f2):
            (x1, y1, x2, y2), (u1, v1, u2, v2) = f1["bbox"], f2["bbox"]
            xi1, yi1, xi2, yi2 = max(x1, u1), max(y1, v1), min(x2, u2), min(y2, v2)
            if xi2 <= xi1 or yi2 <= yi1:
                return 0, 0, 0
            s1 = f1["mask"][yi1 - y1:yi2 - y1, xi1 - x1:xi2 - x1]
            s2 = f2["mask"][yi1 - v1:yi2 - v1, xi1 - u1:xi2 - u1]
            inter = np.logical_and(s1, s2).sum()
            return inter, f1["mask"].sum(), f2["mask"].sum()

        for i in range(len(frags)):
            for j in range(i + 1, len(frags)):
                inter, a1, a2 = overlap(frags[i], frags[j])
                if a1 == 0 or a2 == 0:
                    continue
                iou = inter / (a1 + a2 - inter + 1e-8)
                touch = (mask_min_distance(frags[i], frags[j]) == 0)

                if iou >= self.MIN_MASK_IOU:
                    G.add_edge(i, j)
                elif touch and inter >= LINK_PIXELS_MIN:
                    if touch and (inter >= LINK_PIXELS_MIN or min(a1, a2) <= 100):
                        G.add_edge(i, j)

        comps = []
        for comp in nx.connected_components(G):
            comp = list(comp)
            x1 = min(frags[k]["bbox"][0] for k in comp)
            y1 = min(frags[k]["bbox"][1] for k in comp)
            x2 = max(frags[k]["bbox"][2] for k in comp)
            y2 = max(frags[k]["bbox"][3] for k in comp)
            merged = np.zeros((y2 - y1, x2 - x1), bool)
            for k in comp:
                bx1, by1, _, _ = frags[k]["bbox"]
                dy, dx = by1 - y1, bx1 - x1
                mh, mw = frags[k]["mask"].shape
                merged[dy:dy + mh, dx:dx + mw] |= frags[k]["mask"]
            
            labeled, n_cc = ndi.label(merged)
            for lab in range(1, n_cc + 1):
                sub = (labeled == lab)
                if sub.sum() == 0:
                    continue
                # bbox
                ys, xs = np.nonzero(sub)
                sy1, sx1, sy2, sx2 = ys.min(), xs.min(), ys.max()+1, xs.max()+1
                sub_crop = sub[sy1:sy2, sx1:sx2]

                pm, lm = self._longest(sub_crop)

                # 1) 서브 bbox (글로벌)
                gx1, gy1 = x1 + sx1, y1 + sy1
                gx2, gy2 = x1 + sx2, y1 + sy2

                # 2) path_mask 를 bbox 크기에 맞춰 패딩
                h, w = gy2 - gy1, gx2 - gx1
                pm_full = np.zeros((h, w), bool)
                pm_full[:pm.shape[0], :pm.shape[1]] = pm

                print(f"[DEBUG] crack_detector: component path_mask sum={pm_full.sum()}, length_mm={lm}")
                comps.append(dict(
                    bbox=(gx1, gy1, gx2, gy2),
                    mask=sub_crop,          # contour 용
                    path_mask=pm_full,      # 시각화용 (bbox 크기와 동일)
                    length_mm=lm))
                                
        return comps

    # ---------- 패치 기반 추론 메서드 ----------
    def detect(self, image_bgr: np.ndarray) -> tuple[list, np.ndarray, np.ndarray]:
        """패치 기반 추론을 사용한 균열 검출"""
        print("CrackGraph: detect() process started with patch-based inference.")
        t_start = time.perf_counter()

        H, W = image_bgr.shape[:2]
        step = int(PATCH_SIZE * (1 - OVERLAP_RATIO))
        
        print(f"[DEBUG] Image size: {W}x{H}, Patch size: {PATCH_SIZE}, Step: {step}")

        frags = []
        patch_count = 0
        
        # ─── 1. 패치 기반 추론 ───
        for y in range(0, H, step):
            for x in range(0, W, step):
                y2, x2 = min(y + PATCH_SIZE, H), min(x + PATCH_SIZE, W)
                patch = image_bgr[y:y2, x:x2]
                ph, pw = patch.shape[:2]
                
                patch_count += 1
                print(f"[DEBUG] Processing patch {patch_count}: ({x},{y}) -> ({x2},{y2}), size: {pw}x{ph}")

                print(f"[DEBUG] crack_detector: patch shape = {patch.shape}")
                print(f"[DEBUG] crack_detector: PATCH_SIZE = {PATCH_SIZE}")
                res = self.model.predict(patch,
                                        conf=CONF_THRESH,
                                        iou=IOU_THRESH_NMS,
                                        device=DEVICE,
                                        imgsz=PATCH_SIZE,  # 명시적으로 패치 크기 지정
                                        verbose=False)[0]
                
                if res.masks is None:
                    continue

                for poly in res.masks.xy:
                    if poly.shape[0] < 3:
                        continue
                    m = np.zeros((ph, pw), np.uint8)
                    cv2.fillPoly(m, [poly.astype(np.int32)], 1)

                    # 추가 침식으로 얇은 연결 제거
                    if ERODE_K_PATCH > 0:
                        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE_K_PATCH, ERODE_K_PATCH))
                    m = cv2.erode(m, ker)

                    ys, xs = np.nonzero(m)
                    if ys.size == 0:
                        continue
                    
                    # 패치 좌표를 전체 이미지 좌표로 변환
                    frags.append({
                        "bbox": (xs.min() + x, ys.min() + y,
                                 xs.max() + 1 + x, ys.max() + 1 + y),
                        "mask": (m > 0)[ys.min():ys.max() + 1,
                                        xs.min():xs.max() + 1]
                    })

        print(f"[DEBUG] Total fragments found: {len(frags)}")

        # ─── 2. 병합 + 길이 계산 ───
        comps = self.cluster_and_longest_paths(frags)
        
        if not comps:
            print("CrackGraph: No cracks found.")
            return [], np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.uint8)

        # ─── 3. 시각화 마스크 생성 (전체 크랙 + 최장 경로) ───
        global_path_mask = np.zeros((H, W), dtype=np.uint8)   # 최장 경로만
        global_crack_mask = np.zeros((H, W), dtype=np.uint8)  # 모든 크랙
        
        # 최장 경로 마스크 생성 (더 굵게)
        for crack_info in comps:
            x1, y1, x2, y2 = crack_info["bbox"]
            if x2 > x1 and y2 > y1:
                # path_mask를 dilate하여 더 굵게 만들기
                path_mask_dilated = cv2.dilate(crack_info["path_mask"].astype(np.uint8), 
                                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                global_path_mask[y1:y2, x1:x2] |= path_mask_dilated
        
        # 전체 크랙 마스크 생성 (병합된 컴포넌트들)
        for component in comps:
            x1, y1, x2, y2 = component["bbox"]
            if x2 > x1 and y2 > y1:
                global_crack_mask[y1:y2, x1:x2] |= component["mask"].astype(np.uint8)

        # 4. 결과 데이터 구조 변환 (기존 main_app.py 호환성 유지)
        crack_analysis_results = []
        for i, comp in enumerate(comps, 1):
            crack_analysis_results.append({
                "id": i,
                "bbox": comp["bbox"],
                "mask": comp["mask"],  # 전체 크랙 마스크 (contour용)
                "path_mask": comp["path_mask"],  # 최장 경로 마스크 (시각화용)
                "length_mm": comp["length_mm"]
            })
        
        t_end = time.perf_counter()
        print(f"CrackGraph: detect() process finished in {t_end - t_start:.2f} seconds.")
        print(f"CrackGraph: Found {len(crack_analysis_results)} cracks.")
        
        return crack_analysis_results, global_path_mask, global_crack_mask

# ───────── 기존 main_app.py 호환성을 위해 ─────────
CrackDetector = CrackGraph

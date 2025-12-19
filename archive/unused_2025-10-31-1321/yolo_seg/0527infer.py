import cv2
import numpy as np
from skimage.morphology import skeletonize
import networkx as nx
from ultralytics import YOLO
from tqdm import tqdm
import time

# ---------- 설정 -------------------------------------------------------------------------------
IMAGE_PATH    = "./test2_crop.jpg"          # 분석할 원본 이미지
MODEL_PATH    = "./yoloseg.engine"  # TensorRT 엔진
CONF_THRESH   = 0.25                                  # YOLO confidence cut‑off
MM_PER_PX     = 0.107                                 # 픽셀당 mm (센서/광학 계측값)
SPUR_LEN      = 3                                     # skeletonize spurs 제거 길이(px)
PATCH_SIZE    = 1024                                  # 슬라이딩 패치 한 변 크기
OVERLAP_RATIO = 0.10                                  # 패치 overlap 비율 (0.0 ~ <1.0)
OUTPUT_IMAGE  = "./result_crack_trt_merged.jpg"        # 최종 결과 이미지(save path)
IOU_THRESH    = 0.5                                   # 병합용 bbox IoU threshold

# ---------- helper functions -------------------------------------------------------------------

def compute_length_from_mask(mask: np.ndarray, mm_per_px: float, spur_len: int = 3) -> float:
    """mask(bool H×W) 의 skeleton 길이를 mm 단위로 반환."""
    skel = skeletonize(mask)
    G = nx.Graph()
    ys, xs = np.nonzero(skel)
    for y, x in zip(ys, xs):
        G.add_node((y, x))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == dx == 0:
                    continue
                if (y + dy, x + dx) in G:
                    G.add_edge((y, x), (y + dy, x + dx))
    # 짧은 spur 제거
    ends = [n for n in G if G.degree(n) == 1]
    for end in ends:
        path = [end]
        cur = end
        while G.degree(cur) == 2 and len(path) <= spur_len:
            nxt = [n for n in G.neighbors(cur) if n != path[-1]]
            if not nxt:
                break
            cur = nxt[0]
            path.append(cur)
        if len(path) <= spur_len:
            G.remove_nodes_from(path)
    total_px = sum(np.hypot(u[0] - v[0], u[1] - v[1]) for u, v in G.edges)
    return total_px * mm_per_px


def compute_mask_iou(c1, c2):
    """두 crack dict 의 mask IoU (pixel wise)"""
    x1_i, y1_i, x2_i, y2_i = c1["bbox"]
    x1_j, y1_j, x2_j, y2_j = c2["bbox"]
    xi1, yi1 = max(x1_i, x1_j), max(y1_i, y1_j)
    xi2, yi2 = min(x2_i, x2_j), min(y2_i, y2_j)
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    # slice range 안전하게 clip
    s1_y0, s1_y1 = max(0, yi1 - y1_i), max(0, yi2 - y1_i)
    s1_x0, s1_x1 = max(0, xi1 - x1_i), max(0, xi2 - x1_i)
    s2_y0, s2_y1 = max(0, yi1 - y1_j), max(0, yi2 - y1_j)
    s2_x0, s2_x1 = max(0, xi1 - x1_j), max(0, xi2 - x1_j)
    sub1 = c1["mask"][s1_y0:s1_y1, s1_x0:s1_x1]
    sub2 = c2["mask"][s2_y0:s2_y1, s2_x0:s2_x1]
    inter = np.logical_and(sub1, sub2).sum()
    if inter == 0:
        return 0.0
    union = c1["mask"].sum() + c2["mask"].sum() - inter
    return inter / (union + 1e-8)


def compute_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interW, interH = max(0, xB - xA), max(0, yB - yA)
    if interW == 0 or interH == 0:
        return 0.0
    interArea = interW * interH
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / (boxAArea + boxBArea - interArea + 1e-8)


def cluster_and_merge(cracks, iou_thresh: float):
    """다수의 crack 조각(bbox+mask) → component 단위로 병합 후 길이 계산"""
    N = len(cracks)
    if N == 0:
        return []
    G = nx.Graph()
    G.add_nodes_from(range(N))

    for i in range(N):
        for j in range(i + 1, N):
            m_iou = compute_mask_iou(cracks[i], cracks[j])
            b_iou = compute_iou(cracks[i]["bbox"], cracks[j]["bbox"])
            if m_iou > 0.0 or b_iou >= iou_thresh:  # overlap 조건 제거
                G.add_edge(i, j)

    merged = []
    for comp in nx.connected_components(G):
        comp = list(comp)
        x1 = min(cracks[k]["bbox"][0] for k in comp)
        y1 = min(cracks[k]["bbox"][1] for k in comp)
        x2 = max(cracks[k]["bbox"][2] for k in comp)
        y2 = max(cracks[k]["bbox"][3] for k in comp)
        H, W = y2 - y1, x2 - x1
        mask = np.zeros((H, W), dtype=bool)
        for k in comp:
            bx1, by1, bx2, by2 = cracks[k]["bbox"]
            dy, dx = by1 - y1, bx1 - x1
            mask[dy:dy + cracks[k]["mask"].shape[0], dx:dx + cracks[k]["mask"].shape[1]] |= cracks[k]["mask"]
        length_mm = compute_length_from_mask(mask, MM_PER_PX, SPUR_LEN)
        merged.append({"bbox": (x1, y1, x2, y2), "mask": mask, "length_mm": length_mm})
    return merged

# ---------- Main loop -------------------------------------------------------------------------

def main():
    t0 = time.perf_counter()
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(IMAGE_PATH)
    h, w = img.shape[:2]

    yolo = YOLO(MODEL_PATH, task="segment")

    step = int(PATCH_SIZE * (1 - OVERLAP_RATIO))
    coords = [(y, x, min(y + PATCH_SIZE, h), min(x + PATCH_SIZE, w))
              for y in range(0, h, step) for x in range(0, w, step)]

    cracks = []
    for y1, x1, y2, x2 in tqdm(coords, desc="패치 추론 중"):
        patch = img[y1:y2, x1:x2]
        ph, pw = patch.shape[:2]
        res = yolo.predict(patch, imgsz=PATCH_SIZE, conf=CONF_THRESH,
                            iou=0.5, device="cuda")[0]
        if res.masks is None:
            continue

        # --- 마스크: res.masks.xy  (list of polygons in patch coords) --------------------------
        for poly in res.masks.xy:
            if poly.shape[0] < 3:  # degenerate
                continue
            poly_int = poly.astype(np.int32)
            local_mask_u8 = np.zeros((ph, pw), dtype=np.uint8)
            cv2.fillPoly(local_mask_u8, [poly_int], 1)
            local_mask = local_mask_u8.astype(bool)
            
            ys, xs = np.nonzero(local_mask)
            if xs.size == 0:
                continue
            ly1, ly2 = ys.min(), ys.max() + 1
            lx1, lx2 = xs.min(), xs.max() + 1
            submask = local_mask[ly1:ly2, lx1:lx2]

            gx1, gy1 = lx1 + x1, ly1 + y1
            gx2, gy2 = lx2 + x1, ly2 + y1
            if gx1 >= gx2 or gy1 >= gy2:
                continue
            cracks.append({"bbox": (gx1, gy1, gx2, gy2), "mask": submask})

    # -------------- 병합 & 길이 계산 -----------------------------------------------------------
    merged = cluster_and_merge(cracks, IOU_THRESH)

    # -------------- 시각화 -------------------------------------------------------------------
    overlay = img.copy()
    full_mask = np.zeros((h, w), dtype=bool)
    for idx, c in enumerate(merged, 1):
        x1, y1, x2, y2 = c["bbox"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(overlay, f"{idx}: {c['length_mm']:.1f} mm",
                    (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 2)
        full_mask[y1:y2, x1:x2] |= c["mask"]

    color_mask = np.zeros_like(img)
    color_mask[full_mask] = (0, 0, 255)
    cv2.addWeighted(color_mask, 0.4, overlay, 0.6, 0, overlay)

    total_len = sum(c["length_mm"] for c in merged)
    cv2.putText(overlay, f"Total Length: {total_len:.1f} mm", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 4, cv2.LINE_AA)

    cv2.imwrite(OUTPUT_IMAGE, overlay)

    print(f"[INFO] 수행 시간: {time.perf_counter() - t0:.2f}s")
    print(f"[INFO] 최종 균열 개수: {len(merged)}")
    print(f"[INFO] 결과 이미지: {OUTPUT_IMAGE}")


if __name__ == "__main__":
    main()



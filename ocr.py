from pathlib import Path
from typing import Dict, Tuple, Optional, List

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from transformers.utils import logging as hf_logging
import re
import time



# ★ 추가: strict 패턴 정의 (N-YYYY-MM-B/T-NNN)
STRICT_PAT = re.compile(r"^N-\d{4}-\d{2}-[BT]-\d{3}$")


class TrocrOCR:
    def __init__(self, model_dir: Path, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"[모델 경로 없음] {self.model_dir}")

        hf_logging.set_verbosity_error()
        self.model = (
            VisionEncoderDecoderModel
            .from_pretrained(
                self.model_dir,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            .to(self.device)
            .eval()
        )
        self.processor = TrOCRProcessor.from_pretrained(self.model_dir, use_fast=True)

    def _prepare_ocr_pil(self, img: np.ndarray) -> Image.Image:
        """
        OCR용으로 살짝 강화된 이미지로 변환:
        - GRAY 변환
        - CLAHE
        - 어두우면 invert
        - 다시 3채널로 확장해서 PIL.Image 로 반환
        """
        if img is None:
            raise ValueError("prepare_ocr_pil: img is None")

        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # 대비 강화
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 16))
        eq = clahe.apply(gray)

        # 글자가 너무 어두우면 반전
        if eq.mean() < 110:
            eq = cv2.bitwise_not(eq)

        # 다시 3채널로 만들어서 TrOCR가 기대하는 형태로
        eq_bgr = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
        pil = Image.fromarray(cv2.cvtColor(eq_bgr, cv2.COLOR_BGR2RGB))
        return pil


    # ───────────── 기본 전처리 ─────────────
# ───────────── 기본 전처리 ─────────────
    def rotate_image(self, img: "np.ndarray", angle: float) -> "np.ndarray":
        if img is None: return None
        h, w = img.shape[:2]
        
        # 회전 중심점 계산
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # ✅ [수정] flags=cv2.INTER_NEAREST 추가
        # 기본값(Linear) 대비 화질은 약간 거칠어지지만, 속도는 압도적으로 빠름 (700ms -> 200ms 예상)
        rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_NEAREST)
        
        return rotated

    def crop_roi(self, img: "np.ndarray", roi_x: int, roi_y: int, roi_w: int, roi_h: int) -> "np.ndarray":
        h, w = img.shape[:2]
        # ROI 유효성 검사 (안전장치)
        if roi_x < 0 or roi_y < 0:
            # 음수 좌표 보정 또는 에러 처리 (여기선 간단히 0으로 클립)
            roi_x = max(0, roi_x)
            roi_y = max(0, roi_y)
            
        # 범위 초과 시 클리핑
        if roi_x + roi_w > w: roi_w = w - roi_x
        if roi_y + roi_h > h: roi_h = h - roi_y
            
        return img[roi_y: roi_y + roi_h, roi_x: roi_x + roi_w]
    # ───────────── 시리얼 정규화 & 슬롯 변환 ─────────────
    # 시리얼 정규화
    def _normalize_serial_bt_one(self, txt: str) -> str:
        TRANS = str.maketrans({
            "O": "0", "I": "1", "L": "1", "G": "6", "H": "4", " ": "-"
        })
        PAT = re.compile(r"N-([0-9A-Z]{4})-([0-9A-Z]{1,3})-([BT8])-(\w{1,5})")
        t = txt.strip().upper().translate(TRANS)
        t = re.sub(r'^[^N]*N-*', 'N-', t, count=1)
        m = PAT.match(t)
        if not m:
            return t

        yyyy, mm_raw, bt_raw, nnn_raw = m.groups()
        mm_int = int(mm_raw[:2]) if mm_raw[:2].isdigit() else 1
        mm_int = max(1, min(mm_int, 12))
        mm = f"{mm_int:02d}"
        bt = bt_raw if bt_raw in ("B", "T") else ("B" if bt_raw == "8" else "T")
        nnn = nnn_raw.translate(TRANS)[:3].zfill(3)
        return f"N-{yyyy}-{mm}-{bt}-{nnn}"

    def _serial_to_slots11(self, s: str) -> List[str]:
        s_norm = self._normalize_serial_bt_one(s) or ""
        core = s_norm.replace("-", "")
        core = (core + "X" * 11)[:11]
        slots = list(core[:11]) if core else ["X"] * 11
        slots[0] = "N"
        return slots

#------------------------------------------------------------
    # class TrocrOCR: 내부에 추가/교체 (BT 유틸)
    _BT_FULL_PAT = re.compile(r"^N-\d{4}-\d{2}-([BT])-\d{3}$")

    def _extract_bt(self, s: str) -> Optional[str]:
        """
        1) strict: N-YYYY-MM-[BT]-NNN
        2) fallback: split 기반으로 BT 자리(parts[3])만이라도 살림
        """
        s = (s or "").strip().upper()
        m = self._BT_FULL_PAT.match(s)
        if m:
            return m.group(1)

        # fallback: 포맷이 깨져도 BT만 뽑아보자
        parts = s.split("-")
        if len(parts) >= 4 and parts[0] == "N" and parts[3] in ("B", "T"):
            return parts[3]
        return None

    def _flip_bt(self, bt: Optional[str]) -> Optional[str]:
        if bt == "B":
            return "T"
        if bt == "T":
            return "B"
        return None

    def _replace_bt(self, s: str, bt_new: str) -> str:
        s = (s or "").strip().upper()
        if bt_new not in ("B", "T"):
            return s

        parts = s.split("-")
        if len(parts) == 5 and parts[0] == "N":
            parts[3] = bt_new
            return "-".join(parts)
        return s
    # ───────────── 슬롯 품질 가중치 계산 ─────────────
    def _slot_quality_weights(self, gray: np.ndarray, num_slots: int = 11) -> List[float]:
        """
        ROI(gray)를 가로로 11등분하여 각 슬롯의 글자 품질을 [0~1] weight로 계산.
        스트로크 RMS를 이용해 글자 대비를 평가한다.
        """
        if gray is None:
            return [0.0] * num_slots

        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

        eq, mask = self._make_stroke_mask(gray)
        h, w = gray.shape[:2]
        weights = [1.0] * num_slots
        weights[0] = 1.0  # 0번 슬롯 'N' 고정

        for i in range(1, num_slots):
            x0 = int(w * i / num_slots)
            x1 = int(w * (i + 1) / num_slots) if i < num_slots - 1 else w

            slot_mask = mask[:, x0:x1]
            slot_eq = eq[:, x0:x1]
            if slot_mask.sum() < 10:
                weights[i] = 0.0
                continue

            vals = slot_eq[slot_mask > 0]
            if vals.size == 0:
                weights[i] = 0.0
                continue

            stroke_rms = float(vals.std())
            # RMS 5~20 범위를 0~1로 정규화
            weights[i] = self._norm_linear(stroke_rms, 5.0, 20.0)
        return weights

    # ───────────── 슬롯 기반 하이브리드 결합 ─────────────
    def fuse_two_serials(
        self,
        text1: str,
        probs1: List[float],
        text2: str,
        probs2: List[float],
        slot_w1: Optional[List[float]] = None,
        slot_w2: Optional[List[float]] = None,
    ) -> str:
        """
        두 OCR 결과와 토큰 확률(probs1, probs2)을 받아
        슬롯별 품질(weight)과 함께 신뢰도 높은 쪽 글자를 선택해 하이브리드 시리얼을 만든다.
        연도(YYYY)가 혼합되는 경우에는 그룹 평균 conf를 비교해 한쪽 전체를 선택한다.
        """
        print(f"[FUSE] text1(raw)={text1!r}, text2(raw)={text2!r}")

        slots1 = self._serial_to_slots11(text1)
        slots2 = self._serial_to_slots11(text2)
        print(f"[FUSE] slots1={slots1}, slots2={slots2}")

        # 토큰 확률을 슬롯별 conf로 매핑하면서 품질 weight 적용
        def _slot_confs(probs: List[float], slot_w: Optional[List[float]]) -> List[float]:
            confs = [1.0] + [0.0] * 10
            for i in range(1, 11):
                if i - 1 < len(probs):
                    try:
                        base_conf = float(probs[i - 1])
                    except Exception:
                        base_conf = 0.0
                    base_conf = max(0.0, min(1.0, base_conf))
                else:
                    base_conf = 0.0
                # 품질 weight 적용 (없으면 1.0)
                if slot_w is not None and len(slot_w) == 11:
                    w = float(slot_w[i])
                    w = max(0.0, min(1.0, w))
                    # ★ 완충: 영향 줄이기 위해 0.7~1.0 범위로 축소
                    eff = 0.7 + 0.3 * w
                    base_conf *= eff
                confs[i] = base_conf
            return confs

        c1 = _slot_confs(probs1 or [], slot_w1)
        c2 = _slot_confs(probs2 or [], slot_w2)

        fused_slots = ["X"] * 11
        fused_slots[0] = "N"

        for i in range(1, 11):
            ch1, ch2 = slots1[i], slots2[i]
            p1, p2 = c1[i], c2[i]

            if ch1 == "X" and ch2 == "X":
                fused_slots[i] = "X"
            elif ch1 != "X" and ch2 == "X":
                fused_slots[i] = ch1
            elif ch2 != "X" and ch1 == "X":
                fused_slots[i] = ch2
            elif ch1 == ch2:
                fused_slots[i] = ch1
            else:
                fused_slots[i] = ch1 if p1 >= p2 else ch2

        # 연도(YYYY) 블록 보정: 혼합된 경우 그룹 평균 conf로 한쪽을 선택
        year1 = "".join(slots1[1:5])
        year2 = "".join(slots2[1:5])
        fused_year = "".join(fused_slots[1:5])
        if fused_year not in (year1, year2):
            def _year_group_conf(confs: List[float]) -> float:
                return float(np.mean(confs[1:5])) if len(confs) >= 5 else 0.0
            g1 = _year_group_conf(c1)
            g2 = _year_group_conf(c2)
            if g1 >= g2:
                fused_slots[1:5] = slots1[1:5]
                fused_year = year1
            else:
                fused_slots[1:5] = slots2[1:5]
                fused_year = year2
            print(f"[FUSE][YEAR_FIX] fused_year was mixed → choose '{fused_year}' (g1={g1:.3f}, g2={g2:.3f})")

        print(f"[FUSE] fused_slots={fused_slots}")

        fused_str = (
            f"N-{''.join(fused_slots[1:5])}-"
            f"{''.join(fused_slots[5:7])}-"
            f"{fused_slots[7]}-"
            f"{''.join(fused_slots[8:11])}"
        )
        print(f"[FUSE] fused_str(before post)={fused_str}")
        fused_norm = self.post_process(fused_str)
        print(f"[FUSE] fused_str(after post)={fused_norm}")
        return fused_norm

    # ───────────── 스트로크 마스크 & 고급 지표 ─────────────
    def _make_stroke_mask(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 16))
        eq = clahe.apply(gray)
        if float(eq.mean()) < 110.0:
            eq = cv2.bitwise_not(eq)

        edges = cv2.Canny(eq, 30, 120)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(edges, kernel, iterations=1)
        mask = (mask > 0).astype(np.uint8)

        h, w = mask.shape
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        filtered_mask = np.zeros_like(mask, dtype=np.uint8)
        for i in range(1, num_labels):
            x, y, comp_w, comp_h, area = stats[i]
            if comp_w >= 0.5 * w or comp_h <= 1:
                continue
            filtered_mask[labels == i] = 1

        return eq, filtered_mask

    def _entropy_from_values(self, values: np.ndarray) -> float:
        vals = values.astype(np.uint8).ravel()
        if vals.size == 0:
            return 0.0
        hist = cv2.calcHist([vals], [0], None, [256], [0, 256]).flatten()
        p = hist / (hist.sum() + 1e-9)
        p = p[p > 0]
        ent = -(p * np.log2(p)).sum()
        return float(ent)

    def _hf_lf_ratio(self, gray: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        g = gray.astype(np.float32) / 255.0
        low = cv2.GaussianBlur(g, (9, 9), 2.0)
        high = g - low

        if mask is not None:
            m = (mask > 0).astype(np.float32)
            if m.sum() < 1:
                m = np.ones_like(g, dtype=np.float32)
            hf = (high ** 2 * m).sum() / (m.sum() + 1e-6)
            lf = (low ** 2 * m).sum() / (m.sum() + 1e-6)
        else:
            hf = float((high ** 2).mean())
            lf = float((low ** 2).mean())

        return float(hf / (lf + 1e-6))

    # ───── 정규화 유틸리티 함수 ─────
    def _norm_linear(self, x: float, bad: float, good: float) -> float:
        if good == bad:
            return 0.0
        return float(np.clip((x - bad) / (good - bad), 0.0, 1.0))

    def _norm_tri(self, x: float, mid: float, tol: float) -> float:
        if tol <= 0:
            return 0.0
        return float(max(0.0, 1.0 - abs(x - mid) / tol))

    # ───── 품질 지표 함수 ─────
    def contrast_sigma(self, gray):
        return gray.std()

    def sharpness_lapvar(self, gray):
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def histogram_spread(self, gray):
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        nonzero_bins = np.where(hist > 0)[0]
        return (nonzero_bins[-1] - nonzero_bins[0]) if len(nonzero_bins) > 0 else 0

    def edge_density(self, gray):
        edges = cv2.Canny(gray, 100, 200)
        return np.sum(edges > 0) / edges.size


    def quality_score(self, img: np.ndarray) -> Dict[str, float]:
        """
        이미지 품질 지표 계산.
        - 스트로크 마스크 기반 ROI 잡고
        - region이 비면 전체 gray를 사용하도록 안전장치
        """
        if img is None:
            return {
                "score": 0.0,
                "contrast": 0.0,
                "sharpness": 0.0,
                "hist_spread": 0.0,
                "edge_density": 0.0,
                "stroke_rms": 0.0,
                "stroke_entropy": 0.0,
                "stroke_edge_density": 0.0,
                "hf_lf_ratio": 0.0,
            }

        # 1) 그레이 + 스트로크 마스크
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        eq, mask = self._make_stroke_mask(gray)

        # 2) 마스크가 있으면 bounding box만 사용, 없으면 전체 사용
        if mask.any():
            ys, xs = np.where(mask > 0)
            min_y, max_y = ys.min(), ys.max()
            min_x, max_x = xs.min(), xs.max()

            # ★ 여기 버그 수정: min_x:max_y 가 아니라 min_x:max_x
            region = gray[min_y:max_y + 1, min_x:max_x + 1]
            region_eq = eq[min_y:max_y + 1, min_x:max_x + 1]
            region_mask = mask[min_y:max_y + 1, min_x:max_x + 1]

            # ★ 안전장치: 혹시라도 slicing 결과가 비면 전체로 fallback
            if region.size == 0:
                region = gray
                region_eq = eq
                region_mask = np.ones_like(eq, dtype=np.uint8)
        else:
            region = gray
            region_eq = eq
            region_mask = np.ones_like(eq, dtype=np.uint8)

        # 3) region 기준 기본 지표
        contrast = self.contrast_sigma(region)
        sharpness = self.sharpness_lapvar(region)
        hist = cv2.calcHist([region], [0], None, [256], [0, 256]).flatten()
        nonzero = np.where(hist > 0)[0]
        hist_spread = float(nonzero.max() - nonzero.min()) if nonzero.size > 0 else 0.0

        edge = self.edge_density(region)

        # 4) stroke 영역 기준 지표
        vals = region_eq[region_mask > 0]
        if vals.size == 0:
            # stroke 영역이 너무 적으면 그냥 기본값 0으로
            stroke_rms = 0.0
            stroke_entropy = 0.0
            stroke_edge_density = 0.0
            hf_lf = 0.0
        else:
            stroke_rms = float(vals.std())
            stroke_entropy = self._entropy_from_values(vals)
            stroke_edge_density = float(region_mask.mean())
            hf_lf = self._hf_lf_ratio(region_eq, region_mask)

        # 5) 정규화
        contrast_n   = self._norm_linear(contrast,      5.0, 20.0)
        sharp_n      = self._norm_linear(sharpness,    50.0, 200.0)
        stroke_rms_n = self._norm_linear(stroke_rms,    5.0, 20.0)
        stroke_edge_n = self._norm_tri(stroke_edge_density, 0.08, 0.04)
        hf_lf_n      = self._norm_tri(hf_lf,            0.008, 0.006)
        entropy_n    = self._norm_tri(stroke_entropy,   2.5, 0.7)

        score = (
            0.20 * contrast_n +
            0.15 * sharp_n +
            0.25 * stroke_rms_n +
            0.10 * stroke_edge_n +
            0.20 * hf_lf_n +
            0.10 * entropy_n
        )

        return {
            "score": float(score),
            "contrast": float(contrast),
            "sharpness": float(sharpness),
            "hist_spread": float(hist_spread),
            "edge_density": float(edge),
            "stroke_rms": float(stroke_rms),
            "stroke_entropy": float(stroke_entropy),
            "stroke_edge_density": float(stroke_edge_density),
            "hf_lf_ratio": float(hf_lf),
        }



    def compare_image_quality(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        info1 = self.quality_score(img1) if img1 is not None else {"score": -1e9}
        info2 = self.quality_score(img2) if img2 is not None else {"score": -1e9}

        info1["candidate_index"] = 0
        info2["candidate_index"] = 1

        if info1["score"] >= info2["score"]:
            better_img = img1
            better_info = info1
            better_info["selected_index"] = 0
        else:
            better_img = img2
            better_info = info2
            better_info["selected_index"] = 1

        return better_img, better_info

    # OCR 후처리
    def post_process(self, txt: str) -> str:
        result = self._normalize_serial_bt_one(txt)
        print(f"Post-processed: '{txt}' -> '{result}'")
        return result

    # ───────────── TrOCR 추론 ─────────────
    @torch.inference_mode()
    def run_ocr_with_probs(self, pil_img: Image.Image) -> Tuple[str, List[float], float]:
        px = self.processor(pil_img, return_tensors="pt").pixel_values.to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.autocast(
            device_type=self.device,
            dtype=torch.float16 if self.device == "cuda" else torch.float32
        ):
            outputs = self.model.generate(
                px,
                max_new_tokens=64,
                return_dict_in_generate=True,
                output_scores=True,
            )

        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        seq_ids = outputs.sequences[0]

        text = self.processor.tokenizer.decode(
            seq_ids,
            skip_special_tokens=True,
        )

        char_probs: List[float] = []
        if outputs.scores is not None:
            for step, logits in enumerate(outputs.scores):
                if step + 1 >= len(seq_ids):
                    break
                token_id = seq_ids[step + 1]
                prob = torch.softmax(logits[0], dim=-1)[int(token_id)].item()
                char_probs.append(prob)

        return text, char_probs, elapsed

    @torch.inference_mode()
    def run_ocr(self, pil_img: Image.Image) -> Tuple[str, float]:
        px = self.processor(pil_img, return_tensors="pt").pixel_values.to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.autocast(
            device_type=self.device,
            dtype=torch.float16 if self.device == "cuda" else torch.float32
        ):
            ids = self.model.generate(px, max_new_tokens=64)

        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
        return text, elapsed

    # ───────────── 단일 이미지용 편의 함수 ─────────────
    def process_image(self, image: np.ndarray, rotate_angle: float, roi: tuple) -> Tuple[str, float, np.ndarray]:
        rotated = self.rotate_image(image, rotate_angle)
        roi_x, roi_y, roi_w, roi_h = roi
        cropped = self.crop_roi(rotated, roi_x, roi_y, roi_w, roi_h)

        pil_roi = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
        text, elapsed = self.run_ocr(pil_roi)
        processed_text = self.post_process(text)

        return processed_text, elapsed, cropped

    # ───────────── 앞/뒷면 하이브리드 OCR ─────────────
    # ───────────── 앞/뒷면 하이브리드 OCR ─────────────
    def process_two_images(self, image1: np.ndarray, image2: np.ndarray) -> Tuple[str, float, np.ndarray, Dict]:
        """
        두 이미지를 각각 OCR 수행 후,
        1) 문자열 단위 선택 (패턴 + seq_conf)
        2) 둘 다 애매하면 슬롯 기반 하이브리드 결합(fuse_two_serials) fallback.
        3) 최종 결과(final_text)는 "Front 기준 BT"로 canonicalize:
           - Front에서 BT가 추출되면 그 값을 사용
           - Front BT가 없으면 Back BT를 뒤집어서(반전) 사용
        return: (final_text, elapsed, chosen_img, quality_info)
        """
        better_img, quality_info = self.compare_image_quality(image1, image2)

        def _to_gray(img: Optional[np.ndarray]) -> Optional[np.ndarray]:
            if img is None:
                return None
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

        pil1 = self._prepare_ocr_pil(image1) if image1 is not None else None
        pil2 = self._prepare_ocr_pil(image2) if image2 is not None else None

        raw1 = raw2 = ""
        post1 = post2 = ""
        probs1: List[float] = []
        probs2: List[float] = []
        elapsed1 = elapsed2 = 0.0
        seq_conf1 = seq_conf2 = 0.0

        # 슬롯 품질 weight 계산용
        gray1 = _to_gray(image1)
        gray2 = _to_gray(image2)
        slot_w1 = self._slot_quality_weights(gray1) if gray1 is not None else None
        slot_w2 = self._slot_quality_weights(gray2) if gray2 is not None else None

        if pil1 is not None:
            raw1, probs1, elapsed1 = self.run_ocr_with_probs(pil1)
            post1 = self.post_process(raw1)
            if probs1:
                seq_conf1 = float(np.mean(probs1))

        if pil2 is not None:
            raw2, probs2, elapsed2 = self.run_ocr_with_probs(pil2)
            post2 = self.post_process(raw2)
            if probs2:
                seq_conf2 = float(np.mean(probs2))

        # ★★★ 문자열 단위 선택 우선, 슬롯 하이브리드는 fallback ★★★
        pat1_ok = bool(STRICT_PAT.match(post1))
        pat2_ok = bool(STRICT_PAT.match(post2))

        use_fuse = False
        chosen_idx = -1

        if pat1_ok and not pat2_ok:
            final_text = post1
            final_elapsed = elapsed1
            chosen_idx = 0
        elif pat2_ok and not pat1_ok:
            final_text = post2
            final_elapsed = elapsed2
            chosen_idx = 1
        elif pat1_ok and pat2_ok:
            if seq_conf1 >= seq_conf2:
                final_text = post1
                final_elapsed = elapsed1
                chosen_idx = 0
            else:
                final_text = post2
                final_elapsed = elapsed2
                chosen_idx = 1
        else:
            use_fuse = True
            final_text = self.fuse_two_serials(
                raw1, probs1, raw2, probs2,
                slot_w1, slot_w2
            )
            final_elapsed = max(elapsed1, elapsed2)
            chosen_idx = 0 if seq_conf1 >= seq_conf2 else 1

        # 어떤 이미지를 UI에 보여줄지 선택
        if chosen_idx == 0:
            chosen_img = image1
        elif chosen_idx == 1:
            chosen_img = image2
        else:
            chosen_img = better_img  # 안전장치

        if quality_info is None:
            quality_info = {}

        # chosen_conf는 "선택된 이미지" 기준으로
        if chosen_idx == 0:
            chosen_conf = seq_conf1
        elif chosen_idx == 1:
            chosen_conf = seq_conf2
        else:
            chosen_conf = max(seq_conf1, seq_conf2)

        # ---- [BT CANONICAL PATCH] (ocr_info 만들기 전에 실행해야 UI/저장/전송이 일치함) ----
        bt_front = self._extract_bt(post1)   # Front OCR 결과에서 BT
        bt_canon = bt_front
        bt_source = "front"

        if bt_canon is None:
            bt_back = self._extract_bt(post2)           # Back OCR 결과에서 BT
            bt_canon = self._flip_bt(bt_back) if bt_back else None
            bt_source = "back_flip"

        if bt_canon is not None:
            final_text = self._replace_bt(final_text, bt_canon)
        # ---- [/BT CANONICAL PATCH] ----

        ocr_info = {
            "img1": {
                "text_raw": raw1,
                "text_post": post1,
                "seq_conf": seq_conf1,
                "char_probs": probs1,
            },
            "img2": {
                "text_raw": raw2,
                "text_post": post2,
                "seq_conf": seq_conf2,
                "char_probs": probs2,
            },
            "fused": use_fuse,
            "chosen_seq_conf": chosen_conf,
            "chosen_index": chosen_idx,     # 0: front, 1: back
            "final_text": final_text,       # ✅ BT canonical 반영된 최종
            "display_text": final_text,     # ✅ UI/저장/전송용
            "masked_id": final_text,        # ✅ 기존 호환
            "bt_front": bt_front,
            "bt_canon": bt_canon,
            "bt_source": bt_source,
        }

        quality_info["ocr"] = ocr_info
        return final_text, final_elapsed, chosen_img, quality_info


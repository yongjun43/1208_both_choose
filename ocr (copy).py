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

    # ───────────── 기본 전처리 ─────────────
    def rotate_image(self, img: "np.ndarray", angle: float) -> "np.ndarray":
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h))
        return rotated

    def crop_roi(self, img: "np.ndarray", roi_x: int, roi_y: int, roi_w: int, roi_h: int) -> "np.ndarray":
        h, w = img.shape[:2]
        if roi_x < 0 or roi_y < 0 or roi_x + roi_w > w or roi_y + roi_h > h:
            raise ValueError(f"ROI 범위가 이미지 크기({w}x{h})를 초과하거나 음수입니다.")
        return img[roi_y: roi_y + roi_h, roi_x: roi_x + roi_w]

    # ───────────── 시리얼 정규화 & 슬롯 변환 ─────────────
    # ───── 시리얼 정규화: N-YYYY-MM-B/T-NNN 한 번에 맞추기 ─────
    def _normalize_serial_bt_one(self, txt: str) -> str:
        """
        OCR 결과 문자열을 'N-YYYY-MM-B/T-NNN' 규칙에 최대한 맞춰 정규화.
        - 앞에 이상한 문자 있으면 처음 등장하는 'N'부터 시리얼로 간주
        - O/I/L/G/H, 공백 등은 숫자/하이픈으로 치환
        - 월은 01~12 범위 클램핑
        - B/T 아닌 분류 코드는 8 → B, 나머지는 T로 보정
        - NNN은 3자리로 잘라서 0패딩
        """
        TRANS = str.maketrans({
            "O": "0",
            "I": "1",
            "L": "1",
            "G": "6",
            "H": "4",
            " ": "-",
        })
        PAT = re.compile(r"N-([0-9A-Z]{4})-([0-9A-Z]{1,3})-([BT8])-(\w{1,5})")

        # 1) 대문자 + 문자 치환
        t = txt.strip().upper().translate(TRANS)

        # 2) 첫 'N' 이전은 날리고, 'N-'으로 강제 시작
        t = re.sub(r'^[^N]*N-*', 'N-', t, count=1)

        # 3) 패턴 매칭 안 되면, 여기까지만 적용하고 반환
        m = PAT.match(t)
        if not m:
            return t

        yyyy, mm_raw, bt_raw, nnn_raw = m.groups()

        # 4) 월 보정: 앞의 두 글자 기준으로 01~12 클램핑
        if mm_raw[:2].isdigit():
            mm_int = int(mm_raw[:2])
        else:
            mm_int = 1
        mm_int = max(1, min(mm_int, 12))
        mm = f"{mm_int:02d}"

        # 5) B/T 보정
        if bt_raw in ("B", "T"):
            bt = bt_raw
        else:
            bt = "B" if bt_raw == "8" else "T"

        # 6) NNN 보정: 치환 → 앞 3자리 → 부족하면 0으로 채움
        nnn = nnn_raw.translate(TRANS)[:3].zfill(3)

        return f"N-{yyyy}-{mm}-{bt}-{nnn}"


    def _serial_to_slots11(self, s: str) -> List[str]:
        """
        'N-YYYY-MM-B/T-NNN' 형태의 문자열을 'NYYYYMMBTNNN' 11자리 슬롯 리스트로 변환.
        부족한 자리는 'X'로 패딩하고, 첫 글자는 항상 'N'으로 고정.
        """
        s_norm = self._normalize_serial_bt_one(s) or ""
        core = s_norm.replace("-", "")
        core = (core + "X" * 11)[:11]   # 우측 패딩하여 길이 11 맞춤
        slots = list(core[:11]) if core else ["X"] * 11
        slots[0] = "N"  # 첫 글자는 항상 'N'
        return slots


    def fuse_two_serials(
        self,
        text1: str,
        probs1: List[float],
        text2: str,
        probs2: List[float],
    ) -> str:
        """
        두 OCR 결과(text1, text2)와 각 토큰 확률(probs1, probs2)을 받아
        슬롯 단위로 더 신뢰도 높은 쪽의 글자를 선택해 하이브리드 시리얼을 생성.
        """

        # 0) 디버그용 원문 로그
        print(f"[FUSE] text1(raw)={text1!r}, text2(raw)={text2!r}")

        # 1) 각 문자열을 정규화하고 11자리 슬롯 리스트로 변환
        slots1 = self._serial_to_slots11(text1)
        slots2 = self._serial_to_slots11(text2)
        print(f"[FUSE] slots1={slots1}, slots2={slots2}")

        # 2) 토큰 확률 목록을 11개 슬롯의 신뢰도로 매핑
        def _slot_confs(probs: List[float]) -> List[float]:
            confs = [1.0] + [0.0] * 10  # 0번 슬롯 'N'은 신뢰도 1.0 (고정값)
            for i in range(1, 11):
                if i - 1 < len(probs):
                    try:
                        conf_val = float(probs[i - 1])
                    except Exception:
                        conf_val = 0.0
                    confs[i] = max(0.0, min(1.0, conf_val))
            return confs

        c1 = _slot_confs(probs1 or [])
        c2 = _slot_confs(probs2 or [])

        fused_slots = ["X"] * 11
        fused_slots[0] = "N"  # 첫 글자는 항상 'N'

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

        print(f"[FUSE] fused_slots={fused_slots}")

        # 11개 슬롯을 시리얼 포맷 문자열로 조합
        fused_str = (
            f"N-{''.join(fused_slots[1:5])}-"    # 연도 YYYY
            f"{''.join(fused_slots[5:7])}-"      # 월 MM
            f"{fused_slots[7]}-"                 # B/T 
            f"{''.join(fused_slots[8:11])}"      # NNN
        )
        print(f"[FUSE] fused_str(before post)={fused_str}")

        # 최종 보정: 포맷 규칙에 맞게 post_process 적용 
        fused_norm = self.post_process(fused_str)
        print(f"[FUSE] fused_str(after post)={fused_norm}")
        return fused_norm


    # ───────────── 스트로크 마스크 & 고급 지표 ─────────────
    def _make_stroke_mask(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        글자 스트로크가 있는 부분만 대략적으로 마스크로 뽑는 함수
        - CLAHE → 필요시 invert → Canny → dilation
        - 너무 긴 연결 요소(가로폭이 ROI의 절반 이상이거나 높이가 1픽셀인 경우)는 제거
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 16))
        eq = clahe.apply(gray)

        if float(eq.mean()) < 110.0:
            eq = cv2.bitwise_not(eq)

        edges = cv2.Canny(eq, 30, 120)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(edges, kernel, iterations=1)
        mask = (mask > 0).astype(np.uint8)

        # 연결 요소 분석 후 긴 스트로크 제거
        h, w = mask.shape
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        filtered_mask = np.zeros_like(mask, dtype=np.uint8)
        for i in range(1, num_labels):
            x, y, comp_w, comp_h, area = stats[i]
            # 폭이 ROI의 50% 이상이거나, 높이가 1 픽셀짜리(세로로 긴 선 포함)는 제거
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
        """고주파 / 저주파 에너지 비율"""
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

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

        # 1) 스트로크 마스크 추출 및 긴 스트로크 제거
        eq, mask = self._make_stroke_mask(gray)

        # 2) 마스크 영역이 존재하면 해당 영역의 bounding box만 사용
        if mask.any():
            ys, xs = np.where(mask > 0)
            min_y, max_y = ys.min(), ys.max()
            min_x, max_x = xs.min(), xs.max()
            region = gray[min_y:max_y + 1, min_x:max_x + 1]
            region_eq = eq[min_y:max_y + 1, min_x:max_x + 1]
            region_mask = mask[min_y:max_y + 1, min_x:max_x + 1]
        else:
            region = gray
            region_eq = eq
            region_mask = np.ones_like(eq, dtype=np.uint8)

        # 3) region 기준 지표 계산
        contrast = self.contrast_sigma(region)
        sharpness = self.sharpness_lapvar(region)
        hist = cv2.calcHist([region], [0], None, [256], [0, 256]).flatten()
        nonzero = np.where(hist > 0)[0]
        hist_spread = float(nonzero.ptp()) if nonzero.size > 0 else 0.0
        edge = self.edge_density(region)

        # 4) region_mask 영역 기준 지표
        vals = region_eq[region_mask > 0]
        stroke_rms = float(vals.std())
        stroke_entropy = self._entropy_from_values(vals)
        stroke_edge_density = float(region_mask.mean())
        hf_lf = self._hf_lf_ratio(region_eq, region_mask)

        # 5) 각 지표 정규화
        contrast_n = self._norm_linear(contrast, 5.0, 20.0)
        sharp_n = self._norm_linear(sharpness, 50.0, 200.0)
        stroke_rms_n = self._norm_linear(stroke_rms, 5.0, 20.0)
        stroke_edge_n = self._norm_tri(stroke_edge_density, 0.08, 0.04)  # 중간값/허용폭 조정
        hf_lf_n = self._norm_tri(hf_lf, 0.008, 0.006)
        entropy_n = self._norm_tri(stroke_entropy, 2.5, 0.7)

        # 6) 최종 점수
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

        info1["candidate_index"] = 0   # front
        info2["candidate_index"] = 1   # back

        if info1["score"] >= info2["score"]:
            better_img = img1
            better_info = info1
            better_info["selected_index"] = 0
        else:
            better_img = img2
            better_info = info2
            better_info["selected_index"] = 1

        return better_img, better_info

    # ───────────── OCR 후처리 ─────────────
    def post_process(self, txt: str) -> str:
        """OCR 결과 후처리: 내부 정규화 함수만 사용해서 일관되게."""
        result = self._normalize_serial_bt_one(txt)
        print(f"Post-processed: '{txt}' -> '{result}'")
        return result



    # ───────────── TrOCR 추론 ─────────────
    @torch.inference_mode()
    def run_ocr_with_probs(self, pil_img: Image.Image) -> Tuple[str, List[float], float]:
        """
        TrOCR로 추론 + 토큰별 확률까지 반환
        return: (텍스트(raw), 토큰별 확률 리스트, elapsed_sec)
        """
        px = self.processor(pil_img, return_tensors="pt").pixel_values.to(self.device)

        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()

        # scores까지 뽑기 위해 return_dict_in_generate, output_scores 사용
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

        # 생성된 토큰 시퀀스 (bos, ..., eos 포함)
        seq_ids = outputs.sequences[0]  # shape: [L]

        # 사람이 보는 텍스트 (raw)
        text = self.processor.tokenizer.decode(
            seq_ids,
            skip_special_tokens=True,
        )

        # step별 logits → 해당 step에서 선택된 토큰 확률로 변환
        char_probs: List[float] = []
        if outputs.scores is not None:
            # outputs.scores 길이 = 생성된 토큰 수 (bos 제외)
            for step, logits in enumerate(outputs.scores):
                # 이 step에서 선택된 토큰 id (bos 다음부터 시작)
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
        # 이미지 회전
        rotated = self.rotate_image(image, rotate_angle)

        # ROI 크롭
        roi_x, roi_y, roi_w, roi_h = roi
        cropped = self.crop_roi(rotated, roi_x, roi_y, roi_w, roi_h)

        # OCR 수행
        pil_roi = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
        text, elapsed = self.run_ocr(pil_roi)

        # 후처리 적용
        processed_text = self.post_process(text)

        return processed_text, elapsed, cropped  # 크롭된 이미지도 함께 반환

    # ───────────── 앞/뒷면 하이브리드 OCR ─────────────
    def process_two_images(self, image1: np.ndarray, image2: np.ndarray) -> Tuple[str, float, np.ndarray, Dict]:
        """
        두 이미지를 각각 OCR 수행 후,
        슬롯 기반 하이브리드 결합 결과를 반환.
        기존 시그니처 유지:
            return: (final_text, elapsed, better_img, quality_info)
        - final_text : 하이브리드 최종 시리얼 (N-YYYY-MM-B/T-NNN)
        - elapsed    : 두 면 OCR 중 더 오래 걸린 쪽 시간
        - better_img : quality_score 기준 더 좋은 이미지 (기존과 동일)
        - quality_info : 품질 + OCR 상세 정보 포함 dict
        """

        # 0) 품질 비교 (기존 로직 그대로 유지 – better_img 선택용)
        better_img, quality_info = self.compare_image_quality(image1, image2)

        def _to_pil(img: Optional[np.ndarray]) -> Optional[Image.Image]:
            if img is None:
                return None
            if img.ndim == 2:
                return Image.fromarray(img)
            return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        pil1 = _to_pil(image1)
        pil2 = _to_pil(image2)

        raw1 = raw2 = ""
        post1 = post2 = ""
        probs1: List[float] = []
        probs2: List[float] = []
        elapsed1 = elapsed2 = 0.0
        seq_conf1 = seq_conf2 = 0.0

        # 1) 앞면 OCR
        if pil1 is not None:
            raw1, probs1, elapsed1 = self.run_ocr_with_probs(pil1)
            post1 = self.post_process(raw1)
            if probs1:
                seq_conf1 = float(np.mean(probs1))

        # 2) 뒷면 OCR
        if pil2 is not None:
            raw2, probs2, elapsed2 = self.run_ocr_with_probs(pil2)
            post2 = self.post_process(raw2)
            if probs2:
                seq_conf2 = float(np.mean(probs2))

        # 3) 슬롯 기반 하이브리드 결합 (raw를 넣어도 내부에서 정규화해서 처리)
        fused_text = self.fuse_two_serials(raw1, probs1, raw2, probs2)
        chosen_conf = max(seq_conf1, seq_conf2)

        # 4) elapsed 및 quality_info 확장
        elapsed = max(elapsed1, elapsed2)

        # 기존 quality_info dict 안에 OCR 서브정보를 추가로 넣어줌
        if quality_info is None:
            quality_info = {}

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
            "fused_text": fused_text,
            "fused": True,
            "chosen_seq_conf": chosen_conf,
        }
        quality_info["ocr"] = ocr_info

        # 5) 최종 리턴 (기존 시그니처 유지)
        return fused_text, elapsed, better_img, quality_info


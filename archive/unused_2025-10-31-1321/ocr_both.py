#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TrocrOCR — GUI 드롭인 교체용 (양극성 테스트 + letterbox 적용판)
- 기존 GUI의 사용 방식과 반환값(튜플)을 100% 유지
- 두 크롭 이미지 품질 비교(BGR 원본 기준) → 더 좋은 쪽 선택
- 선택된 이미지에 대해 전처리( CLAHE → letterbox 정방형 패딩 → 384x384 리사이즈 )
- 양극성 테스트: 전처리본과 '반전 전처리본'을 각각 모델에 넣고, 모델 신뢰도(평균 토큰 확률)로 더 좋은 쪽 선택
- 최종 후처리 후 (text, elapsed, better_img, quality_info) 반환
"""

from __future__ import annotations
import os
import re
import time
from pathlib import Path
from typing import Dict, Tuple, Optional

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from transformers.utils import logging as hf_logging


# ------------------------- 전처리 유틸 -------------------------
def _clahe_gray(gray: np.ndarray, clip: float = 2.0, tile=(4, 16)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    return clahe.apply(gray)

def _letterbox_square_rgb(
    rgb: np.ndarray,
    out_size: Optional[int] = None,
    pad_val: int = 128,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h == w:
        sq = rgb
    elif h < w:
        pad = (w - h) // 2
        sq = cv2.copyMakeBorder(rgb, pad, w - h - pad, 0, 0, cv2.BORDER_CONSTANT, value=(pad_val, pad_val, pad_val))
    else:
        pad = (h - w) // 2
        sq = cv2.copyMakeBorder(rgb, 0, 0, pad, h - w - pad, cv2.BORDER_CONSTANT, value=(pad_val, pad_val, pad_val))
    #interp = cv2.INTER_AREA if max(sq.shape[:2]) >= out_size else cv2.INTER_CUBIC
    #return cv2.resize(sq, (out_size, out_size), interpolation=interp)
    if out_size is None:
        return sq
    interp = cv2.INTER_AREA if max(sq.shape[:2]) >= out_size else cv2.INTER_CUBIC
    return cv2.resize(sq, (out_size, out_size), interpolation=interp)

def _preprocess_variants_for_ocr(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    선택된 크롭 BGR → (전처리 RGB, 반전 전처리 RGB) 두 가지를 반환.
    - GRAY → CLAHE → (A: 그대로, B: 반전) → RGB → letterbox 정방형(384x384)
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = _clahe_gray(gray, clip=2.0, tile=(4, 16))
    a_rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    b_rgb = cv2.cvtColor(cv2.bitwise_not(g), cv2.COLOR_GRAY2RGB)
    return a_rgb, b_rgb


# ------------------------- 모델 신뢰도 계산 -------------------------
def _avg_token_prob_from_outputs(outputs, seq_ids: torch.Tensor) -> Optional[float]:
    """
    generate(return_dict_in_generate=True, output_scores=True) 결과에서
    생성 토큰 구간의 평균 토큰 확률(0~1 근사)을 계산.
    """
    try:
        T = len(outputs.scores)
        if T == 0:
            return None
        # seq_ids: [1, L] 또는 [L]일 가능성 → 1D 로 정리
        seq_1d = seq_ids.detach().view(-1)
        gen_tokens = seq_1d[-T:]  # 마지막 T개가 생성 구간
        logps = []
        for i, scores in enumerate(outputs.scores):
            # scores: [B,V]; B=1 가정
            logprob = F.log_softmax(scores[0], dim=-1)[gen_tokens[i]].item()
            logps.append(logprob)
        return float(np.exp(float(np.mean(logps))))
    except Exception:
        return None


# ------------------------- TrocrOCR 본체 -------------------------
class TrocrOCR:
    def __init__(
        self,
        model_dir: Path,
        device: Optional[str] = None,
        num_beams: int = 5,
        max_new_tokens: int = 64,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"[모델 경로 없음] {self.model_dir}")

        self.num_beams = int(num_beams)
        self.max_new_tokens = int(max_new_tokens)

        hf_logging.set_verbosity_error()
        torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = (
            VisionEncoderDecoderModel
            .from_pretrained(self.model_dir, torch_dtype=torch_dtype)
            .to(self.device)
            .eval()
        )
        self.processor = TrOCRProcessor.from_pretrained(self.model_dir, use_fast=True)

    # --------------- 기하/ROI ---------------
    def rotate_image(self, img: np.ndarray, angle: float) -> np.ndarray:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h))

    def crop_roi(self, img: np.ndarray, roi_x: int, roi_y: int, roi_w: int, roi_h: int) -> np.ndarray:
        h, w = img.shape[:2]
        if roi_x < 0 or roi_y < 0 or roi_x + roi_w > w or roi_y + roi_h > h:
            raise ValueError(f"ROI 범위가 이미지 크기({w}x{h})를 초과하거나 음수입니다.")
        return img[roi_y: roi_y + roi_h, roi_x: roi_x + roi_w]

    # --------------- 품질 지표(원본 BGR 기준) ---------------
    def contrast_sigma(self, gray: np.ndarray) -> float:
        return float(gray.std())

    def sharpness_lapvar(self, gray: np.ndarray) -> float:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def histogram_spread(self, gray: np.ndarray) -> float:
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        nonzero = np.where(hist > 0)[0]
        return float((nonzero[-1] - nonzero[0]) if len(nonzero) > 0 else 0)

    def edge_density(self, gray: np.ndarray) -> float:
        edges = cv2.Canny(gray, 100, 200)
        return float(np.mean(edges > 0))

    def quality_score(self, img: np.ndarray) -> Dict[str, float]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        contrast = self.contrast_sigma(gray)
        sharpness = self.sharpness_lapvar(gray)
        spread = self.histogram_spread(gray)
        edge = self.edge_density(gray)
        score = 0.6 * contrast + 0.4 * sharpness
        return {
            "score": float(score),
            "contrast": float(contrast),
            "sharpness": float(sharpness),
            "hist_spread": float(spread),
            "edge_density": float(edge),
        }

    def compare_image_quality(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        info1 = self.quality_score(img1)
        info2 = self.quality_score(img2)
        better_img = img1 if info1["score"] >= info2["score"] else img2
        better_info = info1 if info1["score"] >= info2["score"] else info2
        # (필요 시 로그) print(f"Image1={info1['score']:.2f}, Image2={info2['score']:.2f} → pick {'1' if better_img is img1 else '2'}")
        return better_img, better_info

    # --------------- 후처리 ---------------
    def post_process(self, txt: str) -> str:
        """N-YYYY-MM-B/T-NNN 형태로 정규화."""
        TRANS = str.maketrans({"O": "0", "I": "1", "L": "1", "G": "6", "H": "4", " ": "-"})
        PAT = re.compile(r"N-([0-9A-Z]{4})-([0-9A-Z]{1,3})-([BT8])-(\w{1,5})")
        t = (txt or "").strip().upper().translate(TRANS)
        t = re.sub(r'^[^N]*N-*', 'N-', t, count=1)
        m = PAT.match(t)
        if not m:
            return t
        yyyy, mm_raw, bt_raw, nnn_raw = m.groups()
        mm = f"{max(1, min(int(mm_raw[:2]) if mm_raw[:2].isdigit() else 1, 12)):02d}"
        bt = bt_raw if bt_raw in ("B", "T") else ("B" if bt_raw == "8" else "T")
        nnn = nnn_raw.translate(TRANS)[:3].zfill(3)
        return f"N-{yyyy}-{mm}-{bt}-{nnn}"

    # --------------- 추론(모델 신뢰도 함께 산출) ---------------
    @torch.inference_mode()
    def _infer_with_conf(self, pil_img: Image.Image) -> Tuple[str, float, Optional[float]]:
        """텍스트, 소요시간(s), 평균 토큰확률(0~1 근사)을 반환."""
        px = self.processor(pil_img, return_tensors="pt").pixel_values.to(self.device)

        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()

        if self.device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = self.model.generate(
                    px,
                    num_beams=self.num_beams,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
        else:
            outputs = self.model.generate(
                px,
                num_beams=self.num_beams,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        seq = outputs.sequences[0]  # [L]
        text = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
        # 신뢰도 계산 (sequences_scores 길이정규화 or outputs.scores 평균토큰확률)
        conf: Optional[float] = None
        if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
            scores = outputs.sequences_scores.detach().float().cpu().numpy()  # [1]
            L = len(seq.tolist())
            conf = float(np.exp(scores[0] / max(L, 1)))  # 길이 정규화 후 exp
        if conf is None:
            conf = _avg_token_prob_from_outputs(outputs, seq)

        return text, elapsed, conf

    @torch.inference_mode()
    def run_ocr(self, pil_img: Image.Image) -> Tuple[str, float]:
        """기존 호환용(신뢰도는 내부에서만 사용)."""
        text, elapsed, _ = self._infer_with_conf(pil_img)
        return text, elapsed

    # --------------- 공개 API ---------------
    def _ocr_best_polarity(self, bgr_crop: np.ndarray) -> Tuple[str, float]:
        """
        선택된 크롭에 대해
        - 전처리(CLAHE→RGB→letterbox) A
        - 반전 전처리 B
        두 경우 모두 모델에 넣고 평균 토큰확률 conf가 높은 쪽 채택.
        """
        a_rgb, b_rgb = _preprocess_variants_for_ocr(bgr_crop)

        txt_a, t_a, c_a = self._infer_with_conf(Image.fromarray(a_rgb))
        txt_b, t_b, c_b = self._infer_with_conf(Image.fromarray(b_rgb))

        # None 안전성
        c1 = -1.0 if c_a is None else float(c_a)
        c2 = -1.0 if c_b is None else float(c_b)

        if c2 > c1:
            return txt_b, t_b
        else:
            return txt_a, t_a

    def process_image(self, image: np.ndarray, rotate_angle: float, roi: tuple) -> Tuple[str, float, np.ndarray]:
        """단일 이미지(회전+ROI) 경로도 기존과 동일하게 유지."""
        rotated = self.rotate_image(image, rotate_angle)
        x, y, w, h = roi
        cropped = self.crop_roi(rotated, x, y, w, h)
        text, elapsed = self._ocr_best_polarity(cropped)
        processed_text = self.post_process(text)
        return processed_text, elapsed, cropped

    def process_two_images(self, image1: np.ndarray, image2: np.ndarray) -> Tuple[str, float, np.ndarray, Dict[str, float]]:
        """
        두 이미지를 품질(BGR 원본 기준)로 비교해 better_img를 고르고,
        그 한 장에 대해 '양극성 테스트 + letterbox'로 OCR 수행.
        반환: (processed_text, elapsed, better_img, quality_info)
        """
        better_img, quality_info = self.compare_image_quality(image1, image2)
        text, elapsed = self._ocr_best_polarity(better_img)
        processed_text = self.post_process(text)
        return processed_text, elapsed, better_img, quality_info

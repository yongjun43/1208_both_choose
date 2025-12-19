"""
수동 ROI 설정 + TrOCR OCR 통합 스크립트
-------------------------------------
- OpenCV로 이미지 회전 후 ROI 좌표를 수동으로 설정
- 지정된 ROI를 원본 해상도로 크롭
- PIL 이미지로 변환 후 TrOCR 모델로 텍스트 추론
- 품질 비교 및 후처리 기능 추가
- 추론 시간(ms)과 인식 결과 출력

pip install "pillow==9.5.0" "transformers==4.31.0"
"""

import time
import re
import cv2
import numpy as np
from pathlib import Path

from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from transformers.utils import logging as hf_logging


class TrocrOCR:
    def __init__(self, model_dir: Path, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"[모델 경로 없음] {self.model_dir}")

        hf_logging.set_verbosity_error()
        self.model = (
            VisionEncoderDecoderModel
            .from_pretrained(self.model_dir, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32)
            .to(self.device)
            .eval()
        )
        self.processor = TrOCRProcessor.from_pretrained(self.model_dir, use_fast=True)

    def rotate_image(self, img: "np.ndarray", angle: float) -> "np.ndarray":
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h))
        return rotated

    def crop_roi(self, img: "np.ndarray", roi_x: int, roi_y: int, roi_w: int, roi_h: int) -> "np.ndarray":
        h, w = img.shape[:2]
        if roi_x < 0 or roi_y < 0 or roi_x + roi_w > w or roi_y + roi_h > h:
            raise ValueError(f"ROI 범위가 이미지 크기({w}x{h})를 초과하거나 음수입니다.")
        return img[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]

    # ───── 품질 지표 함수 ─────
    def contrast_sigma(self, gray):
        """대비 표준편차"""
        return gray.std()

    def sharpness_lapvar(self, gray):
        """라플라시안 분산 (선명도)"""
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def histogram_spread(self, gray):
        """히스토그램 확산도"""
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        nonzero_bins = np.where(hist > 0)[0]
        return (nonzero_bins[-1] - nonzero_bins[0]) if len(nonzero_bins) > 0 else 0

    def edge_density(self, gray):
        """엣지 밀도"""
        edges = cv2.Canny(gray, 100, 200)
        return np.sum(edges > 0) / edges.size

    def quality_score(self, img):
        """이미지 품질 점수 계산"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
            
        contrast = self.contrast_sigma(gray)
        sharpness = self.sharpness_lapvar(gray)
        spread = self.histogram_spread(gray)
        edge = self.edge_density(gray)
        score = 0.6 * contrast + 0.4 * sharpness
        
        return {
            "score": score,
            "contrast": contrast,
            "sharpness": sharpness,
            "hist_spread": spread,
            "edge_density": edge
        }

    def compare_image_quality(self, img1, img2):
        """두 이미지의 품질을 비교하여 더 좋은 이미지 선택"""
        try:
            info1 = self.quality_score(img1)
            info2 = self.quality_score(img2)
            
            print(f"Image 1 Quality Score: {info1['score']:.2f} (contrast: {info1['contrast']:.2f}, sharpness: {info1['sharpness']:.2f})")
            print(f"Image 2 Quality Score: {info2['score']:.2f} (contrast: {info2['contrast']:.2f}, sharpness: {info2['sharpness']:.2f})")
            
            better_img = img1 if info1["score"] >= info2["score"] else img2
            better_info = info1 if info1["score"] >= info2["score"] else info2
            
            print(f"Selected better image with score: {better_info['score']:.2f}")
            return better_img, better_info
            
        except Exception as e:
            print(f"Quality comparison failed: {e}")
            # 오류 시 첫 번째 이미지 반환
            return img1, {"score": 0, "contrast": 0, "sharpness": 0, "hist_spread": 0, "edge_density": 0}

    def post_process(self, txt: str) -> str:
        """OCR 결과 후처리"""
        # 문자 변환 테이블
        TRANS = str.maketrans({"O":"0","I":"1","L":"1","G":"6","H":"4"," ":"-"})
        # 패턴 매칭
        PAT = re.compile(r"N-([0-9A-Z]{4})-([0-9A-Z]{1,3})-([BT8])-(\w{1,5})")
        
        # 기본 정규화
        t = txt.strip().upper().translate(TRANS)
        
        # N- 패턴 정규화
        t = re.sub(r'^[^N]*N-*', 'N-', t, count=1)
        # t = re.sub(r'N-*', '-', t[2:])
        
        # 패턴 매칭
        m = PAT.match(t)
        if not m:
            return t
        
        yyyy, mm_raw, bt_raw, nnn_raw = m.groups()
        
        # 월 처리
        mm = f"{max(1, min(int(mm_raw[:2]) if mm_raw[:2].isdigit() else 1, 12)):02d}"
        
        # B/T 처리
        bt = bt_raw if bt_raw in ("B", "T") else ("B" if bt_raw == "8" else "T")
        
        # 번호 처리
        nnn = nnn_raw.translate(TRANS)[:3].zfill(3)
        
        # 최종 결과 조합
        result = f"N-{yyyy}-{mm}-{bt}-{nnn}"
        print(f"Post-processed: '{txt}' -> '{result}'")
        return result

    @torch.inference_mode()
    def run_ocr(self, pil_img: Image.Image) -> (str, float):
        px = self.processor(pil_img, return_tensors="pt").pixel_values.to(self.device)

        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.autocast(device_type=self.device, dtype=torch.float16 if self.device == "cuda" else torch.float32):
            ids = self.model.generate(px, max_new_tokens=64)

        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
        return text, elapsed

    def process_image(self, image: np.ndarray, rotate_angle: float, roi: tuple) -> (str, float, np.ndarray):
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

    def process_two_images(self, image1: np.ndarray, image2: np.ndarray) -> (str, float, np.ndarray, dict):
        """두 이미지를 품질 비교하여 더 좋은 이미지로 OCR 수행"""
        
        # 품질 비교
        better_img, quality_info = self.compare_image_quality(image1, image2)
        
        # 더 좋은 이미지로 OCR 수행
        pil_better = Image.fromarray(cv2.cvtColor(better_img, cv2.COLOR_BGR2RGB))
        text, elapsed = self.run_ocr(pil_better)
        
        # 후처리 적용
        processed_text = self.post_process(text)
        
        return processed_text, elapsed, better_img, quality_info




#!/usr/bin/env python3
# circle_or_rect_roi.py
import cv2
import numpy as np
import argparse

# ---------- 기본값 ---------- #
DEFAULT_IMAGE_PATH   = "./capture3.jpg"
DEFAULT_ROTATE_ANGLE = 0          # 회전 각도 (degree, CCW)
DEFAULT_DISPLAY_SCALE = 0.3       # ROI 선택 창 축소 배율
DEFAULT_MODE = "circle"           # circle | rect

# ---------- ROI 선택 ---------- #
def get_roi(image_path: str,
            rotate_angle: float = 0,
            display_scale: float = 0.5,
            mode: str = "circle"):
    """
    mode == "circle" → (cx, cy, radius)
    mode == "rect"   → (x, y, w, h)
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"[Error] {image_path} 를 읽을 수 없습니다.")
        return None

    h, w = img.shape[:2]
    if rotate_angle != 0:
        M = cv2.getRotationMatrix2D((w/2, h/2), rotate_angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h))

    disp = cv2.resize(img, (0, 0), fx=display_scale, fy=display_scale)
    print("ROI 선택: 드래그 후 Enter/Space (취소 ESC)")
    x_d, y_d, w_d, h_d = cv2.selectROI("Select ROI", disp, False, False)
    cv2.destroyWindow("Select ROI")

    if w_d == 0 or h_d == 0:
        print("ROI가 선택되지 않았습니다.")
        return None

    # 원본 기준 좌표 복원
    x = int(x_d / display_scale)
    y = int(y_d / display_scale)
    w_box = int(w_d / display_scale)
    h_box = int(h_d / display_scale)

    if mode == "rect":
        return x, y, w_box, h_box

    # circle 모드: 가장 짧은 변 기준 원
    radius = min(w_box, h_box) // 2
    cx = x + w_box // 2
    cy = y + h_box // 2
    return cx, cy, radius

# ---------- 메인 ---------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="사각/원 ROI 선택 도구 (OpenCV)"
    )
    ap.add_argument("-i", "--image",  default=DEFAULT_IMAGE_PATH,
                    help="이미지 파일 경로")
    ap.add_argument("-r", "--rotate", type=float,
                    default=DEFAULT_ROTATE_ANGLE,
                    help="회전 각도(시계 반대·degree)")
    ap.add_argument("-s", "--scale",  type=float,
                    default=DEFAULT_DISPLAY_SCALE,
                    help="ROI 선택 창 축소 비율 0.1~1.0")
    ap.add_argument("-m", "--mode",   choices=["circle", "rect"],
                    default=DEFAULT_MODE,
                    help="ROI 모드: circle(원) | rect(사각)")
    args = ap.parse_args()

    roi = get_roi(args.image, args.rotate, args.scale, args.mode)
    if roi is None:
        exit()

    # ---------- 결과 표시 ---------- #
    img_disp = cv2.imread(args.image)
    if args.rotate != 0:
        M = cv2.getRotationMatrix2D(
            (img_disp.shape[1]/2, img_disp.shape[0]/2),
            args.rotate, 1.0)
        img_disp = cv2.warpAffine(img_disp, M,
                                  (img_disp.shape[1], img_disp.shape[0]))

    if args.mode == "rect":
        x, y, w, h = roi
        print(f"\n[Rect ROI] x={x}, y={y}, w={w}, h={h}")
        cv2.rectangle(img_disp, (x, y), (x+w, y+h), (0,255,0), 2)
    else:
        cx, cy, radius = roi
        print(f"\n[Circle ROI] cx={cx}, cy={cy}, radius={radius}")
        cv2.circle(img_disp, (cx, cy), radius, (0,255,0), 2)

    cv2.imshow("ROI", cv2.resize(img_disp, (0,0), fx=0.5, fy=0.5))
    print("아무 키나 누르면 종료합니다.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


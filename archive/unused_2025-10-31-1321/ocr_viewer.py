from PyQt5.QtGui import QImage, QPixmap
import numpy as np
import cv2

from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QLabel
from PyQt5.QtCore import Qt


class OCRDisplay:
    def __init__(self, label_widget):
        self.label = label_widget

    def display_image(self, image_path: str):
        """OCR 결과 이미지를 QLabel(ocr_view)에 표시"""
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            print(f"이미지를 불러올 수 없습니다: {image_path}")
            return

        # QLabel 크기에 맞게 조정
        scaled_pixmap = pixmap.scaled(self.ocr_label.width(), self.ocr_label.height(),
                                      Qt.KeepAspectRatio, Qt.SmoothTransformation)  # Qt.KeepAspectRatio

        # 이미지가 QLabel에 맞춰 중앙에 배치되도록 설정
        self.ocr_label.setPixmap(scaled_pixmap)
        self.ocr_label.setAlignment(Qt.AlignCenter)

    def display_array(self, image: np.ndarray):
        """NumPy 배열(OpenCV 이미지)을 QLabel에 표시"""
        height, width, channel = image.shape
        bytes_per_line = 3 * width
        q_img = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.label.setPixmap(pixmap)
        self.label.setScaledContents(True)
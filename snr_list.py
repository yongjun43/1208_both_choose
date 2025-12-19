from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QLabel
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QComboBox, QLineEdit, QPushButton
)
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtCore import Qt
from PyQt5.QtCore import pyqtSignal

class SNRList:
    def __init__(self, snr_list: QLabel):
        self.snr_list = snr_list

    def display_snr_data(self, snr_data: list):
        """SNR 데이터를 리스트로 받아 QLabel에 표시"""
        # SNR 데이터를 문자열로 변환하여 표시
        snr_text = "\n".join([f"{snr}" for i, snr in enumerate(snr_data)])

        # QLabel의 텍스트 설정
        self.snr_list.setText(snr_text)

        # 텍스트 정렬을 중앙으로 설정
        self.snr_list.setAlignment(Qt.AlignCenter)

        # 폰트 크기 조정 (선택 사항)
        font = self.snr_list.font()
        font.setPointSize(12)
        self.snr_list.setFont(font)

        # 텍스트 색상 설정 (선택 사항)
        self.snr_list.setStyleSheet("color: black;")

    def update_snr_data(self, snr_data: list):
        """SNR 데이터를 업데이트하여 QLabel에 표시"""
        print(f"update_snr_list")
        self.display_snr_data(snr_data)  # display_snr_data 메서드를 재사용




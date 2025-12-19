from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QLabel
from PyQt5.QtCore import Qt

from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QLabel
from PyQt5.QtCore import Qt

class SNRDisplay:
    def __init__(self, snr_label: QLabel):
        """snr_view QLabel을 받아서 시리얼 번호 표시 기능을 관리"""
        self.snr_label = snr_label

    def display_serial_number(self, serial_numbers: str):
        """시리얼 번호 문자열을 받아 QLabel에 표시"""

        # serial_numbers가 문자열인 경우, 이를 ','로 분리하여 리스트로 변환
        serial_list = serial_numbers.split(',')

        # 리스트의 항목들을 문자열로 변환하여 표시
        snr_text = "\n".join([f"{serial.strip()}" for i, serial in enumerate(serial_list)])

        # QLabel의 텍스트 설정
        self.snr_label.setText(snr_text)

        # 텍스트 정렬을 중앙으로 설정
        self.snr_label.setAlignment(Qt.AlignCenter)

        # 폰트 크기 조정
        font = self.snr_label.font()
        font.setPointSize(12)
        self.snr_label.setFont(font)

        # 텍스트 색상 설정 (선택 사항)
        self.snr_label.setStyleSheet("color: black;")

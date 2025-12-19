from PyQt5.QtWidgets import QComboBox
from PyQt5.QtCore import QObject, pyqtSignal
from typing import List

VALID_SNR_KEYS = ["ALL", "Item1", "Item2"]

class SnrSelector(QObject):
    # 시그널: 선택이 변경되었을 때 외부에 알림
    snr_changed = pyqtSignal(str)

    def __init__(self, snr_selector: QComboBox):
        super().__init__()
        self.snr_selector = snr_selector
        self.set_items(VALID_SNR_KEYS)  # Correctly call set_items method

        # 콤보박스 변경 시 시그널 연결
        self.snr_selector.currentTextChanged.connect(self.on_snr_changed)

    def set_items(self, items: List[str]):
        """SNR 리스트 설정"""
        self.snr_selector.clear()
        self.snr_selector.addItems(items)

    def current_snr(self) -> str:
        """현재 선택된 SNR 값"""
        return self.snr_selector.currentText()

    def on_snr_changed(self, value: str):
        """내부 슬롯: 콤보박스 값 변경 시 호출"""
        self.snr_changed.emit(value)  # 외부로 시그널 발신

        

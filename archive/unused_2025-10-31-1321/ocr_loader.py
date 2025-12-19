# ocr_loader.py
from PyQt5.QtCore import QThread, pyqtSignal
from ocr_module import TrOCROCR

class OCRLoader(QThread):
    ocr_ready = pyqtSignal(object)

    def __init__(self, model_dir):
        super().__init__()
        self.model_dir = model_dir

    def run(self):
        engine = TrOCROCR(self.model_dir)
        self.ocr_ready.emit(engine)


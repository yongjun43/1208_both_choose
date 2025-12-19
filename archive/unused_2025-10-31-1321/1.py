from PyQt5.QtWidgets import QApplication, QGraphicsScene, QGraphicsView, QGraphicsProxyWidget
from PyQt5.QtCore import Qt
from PyQt5 import uic
import sys

class ScalableUI(QGraphicsView):
    def __init__(self, ui_path):
        super().__init__()

        # UI 파일 로드
        self.widget = uic.loadUi(ui_path)

        # QGraphicsScene에 삽입
        self.scene = QGraphicsScene(self)
        self.proxy = QGraphicsProxyWidget()
        self.proxy.setWidget(self.widget)
        self.scene.addItem(self.proxy)

        self.setScene(self.scene)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

        self.scale_factor = 1.0

    def wheelEvent(self, event):
        """마우스 휠로 확대/축소"""
        if event.angleDelta().y() > 0:
            factor = 1.1
        else:
            factor = 0.9

        self.scale(factor, factor)
        self.scale_factor *= factor

if __name__ == "__main__":
    app = QApplication(sys.argv)
    view = ScalableUI("carrier_detection.ui")  # UI 파일 경로 지정
    view.setWindowTitle("확대/축소 가능한 UI")
    view.resize(1000, 800)
    view.show()
    sys.exit(app.exec_())


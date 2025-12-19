from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap, QPainter, QFont, QColor, QPen  


class RectangleDrawer:
    def __init__(self, zoom_factor=0.3):
        self.zoom_factor = zoom_factor
        self.rectangles = []
        self.labels = []

    def set_coordinates(self, coords, labels=None):
        self.rectangles = coords
        self.labels = labels if labels else [''] * len(coords)

    def draw_rectangles(self, pixmap):
        painter = QPainter(pixmap)
        painter.setPen(QPen(Qt.red, 2))
        font = QFont()
        font.setPointSize(10)
        painter.setFont(font)

        for i, (x, y, w, h) in enumerate(self.rectangles):
            zx = int(x * self.zoom_factor)
            zy = int(y * self.zoom_factor)
            zw = int(w * self.zoom_factor)
            zh = int(h * self.zoom_factor)

            painter.drawRect(zx, zy, zw, zh)
            label = self.labels[i]
            painter.drawText(zx, zy - 5, label)

        painter.end()



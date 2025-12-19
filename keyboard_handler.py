# keyboard_handler.py

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeyEvent

class KeyboardHandler:
    def __init__(self, app):
        self.app = app  # MainApp 참조

    def handle_key_press(self, event: QKeyEvent):
        print("key event")
        
        # X키를 누르면 최대화/복원 토글
        if event.key() == Qt.Key_X:
            if self.app.isMaximized():
                self.app.showNormal()
                print("Window restored to normal size")
            else:
                self.app.showMaximized()
                print("Window maximized")
            return
        
        if event.modifiers() == Qt.ControlModifier:
            if event.key() == Qt.Key_Plus:
                new_zoom = min(self.app.slider_zoom.value() + 10, self.app.slider_zoom.maximum())
                self.app.set_zoom(new_zoom)
            elif event.key() == Qt.Key_Minus:
                new_zoom = max(self.app.slider_zoom.value() - 10, self.app.slider_zoom.minimum())
                self.app.set_zoom(new_zoom)


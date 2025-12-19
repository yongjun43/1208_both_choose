# information.py
import datetime

# Placeholder Information class (replace with actual information.py)
class Information:
    def __init__(self, widget):
        self.widget = widget
        self.widget.setStyleSheet("color: white; background-color: black;")

    def update_info(self, serial_number, status, count, details=""):
        self.widget.clear()  # 이전 내용 클리어
        text = f"Status: {status} Count: {count} Details: {details}"
        self.widget.setText(text)

    def update_text(self, status):
        self.widget.clear()  # 이전 내용 클리어
        text = f"{status}"
        self.widget.setText(text)

    def clear(self):
        self.widget.clear()  # 이전 내용 클리어



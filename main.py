#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import cv2
import sys
from PyQt5.QtWidgets import QApplication
from main_app import MainApp

# OpenCV 스레드 오버헤드 제거
cv2.setNumThreads(0) 

# 스레드 스위칭 간격 조정 (선택 사항)
sys.setswitchinterval(0.01)



def main():
    app = QApplication(sys.argv)
    win = MainApp()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()

#!/usr/bin/env python3

import sys
import signal

from PyQt5.QtCore import Qt
from PyQt5 import uic
from PyQt5.QtWidgets import QApplication, QMainWindow, QAction, qApp
from PyQt5.QtWidgets import QGraphicsScene, QGraphicsView, QGraphicsProxyWidget
from main_app import MainApp

def handle_sigint(signum, frame):
    print("Ctrl+C pressed. Exit.")
    QApplication.quit()  # PyQt5 애플리케이션 종료

# SIGINT 핸들러 등록
signal.signal(signal.SIGINT, handle_sigint)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 사용자 메인 위젯 
    window = MainApp()
    window.show()

    # 이벤트 루프 실행
    sys.exit(app.exec_()) 



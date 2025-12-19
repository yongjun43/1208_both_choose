# =========================================
#          1. Standard Library
# =========================================
import math
import os
import threading
import time
import warnings
import datetime
import queue
from threading import Lock
from timers import StageTimer
# =========================================
#         2. Third-Party Libraries
# =========================================
import cv2
#from PyQt5.QtWidgets import QProgressDialog
from threading import Thread
from PyQt5.QtCore import QTimer

from PyQt5.QtCore import Qt, QTimer, QSettings, pyqtSignal, pyqtSlot
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPalette, QColor
from PyQt5.QtWidgets import QAbstractItemView
from PyQt5.QtCore import Qt, QTimer, QSettings, pyqtSignal, QMetaObject
from PyQt5.QtWidgets import QApplication, QMessageBox
import numpy as np
from PyQt5 import uic
from PyQt5.QtCore import (
    QEventLoop,
    QObject,
    QPoint,
    QRect,
    QRegExp,
    QSettings,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt5.QtGui import QPainter, QPen, QColor, QImage, QBrush
from PyQt5.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QRegExpValidator,
    QValidator,
)
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

# =========================================
#          3. Local Application
# =========================================
from button_handler import ButtonHandler
from information import Information
from keyboard_handler import KeyboardHandler

# from ocr_viewer import OcrViewer  # Wildcard(*)를 명시적 이름으로 변경 (클래스명 확인 필요)
from snr_list import SNRList

# from snr_selector import * # SnrSelector 제거 주석 유지
# from snr_viewer import SnrViewer # Wildcard(*)를 명시적 이름으로 변경 (클래스명 확인 필요)
from tcp_server import TCPServer
from zoom_manager import ZoomManager

warnings.filterwarnings("ignore", category=FutureWarning)

import torch

# YOLO
from ultralytics import YOLO

# Galaxy Camera
import gxipy as gx

print("CUDA =", torch.cuda.is_available())
print(
    "TYPE =", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU"
)


# OCR
from pathlib import Path

from crack_detector import CrackDetector

# FTP
from ftp_handler import SimpleFTPHandler
from ocr import TrocrOCR

# Snowflake
from snowflake_handler import ReportData, SnowflakeConfig, SnowflakeHandler
import re
# 하드코딩 설정
DEVICE_NUM = "NAI1"  # 기기 번호
PROCESS_NUMBER = "G1000"  # 공정번호
USER_ID = "auto"  # 사용자 ID (고정값)

SNOWFLAKE_USER = os.environ.get("SNOWFLAKE_USER")
SNOWFLAKE_PASS = os.environ.get("SNOWFLAKE_PASS")
FTP_USER = os.environ.get("FTP_USER")
FTP_PASS = os.environ.get("FTP_PASS")

# --- add imports if missing ---
import os
import threading
import time

import cv2
import numpy as np

# (여기: ComparisonSidebar 끝난 직후에 붙여 넣기)
# --- in class MainApp --------------------------------------------------------
# 진행바에서 QEventLoop 사용한다면
from PyQt5.QtCore import (
    QEventLoop,
    QObject,
    QPoint,
    QRect,
    QRegExp,
    QSettings,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPen,
    QRegExpValidator,
    QValidator,
)

# === OnScreenKeyboard & SerialNumberEditor (FIXED) ============================
# ==== DROP-IN REPLACEMENT: styled _BoxEdit & SerialNumberEditor ====
# === OnScreenKeyboard & SerialNumberEditor (CLEAN) ============================
from PyQt5.QtWidgets import (
    QDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
#########################################################################################



######################################################################################3
# contamination scoring
from contamination_scoring import ContamParams, score_contamination


class CameraThread(QThread):
    frame_received = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, update_interval_ms=100):
        super().__init__()
        # --- pipeline gating flags ---
        self.is_running = True
        self.update_interval_ms = update_interval_ms
        self.last_frame_time = time.time()
        self.cam = None
        self.total_get_time = 0.0      # 추가: 누적 시간 변수 초기화
        self.total_to_numpy_time = 0.0 # 추가: 누적 시간 변수 초기화

    def run(self):
        print("Starting CameraThread...")
        T = StageTimer("CAM_INIT")
        try:
            device_manager = gx.DeviceManager()
            dev_num, dev_info_list = device_manager.update_device_list()
            T.lap("enum")
            print(f"Found {dev_num} cameras: {dev_info_list}")

            if dev_num == 0:
                msg = "No GigE cameras found."
                print(msg)
                self.error_occurred.emit(msg)
                return

            self.cam = device_manager.open_device_by_index(1)
            T.lap("open_device")
            # 프레임레이트/트리거 안전셋
            try:
                if hasattr(self.cam, "AcquisitionFrameRateMode"):
                    self.cam.AcquisitionFrameRateMode.set(
                        gx.GxAcquisitionFrameRateMode.ON
                    )
            except Exception:
                pass

            self.cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
            self.cam.ExposureTime.set(15000)
            self.cam.Gain.set(10.0)
            self.cam.AcquisitionFrameRate.set(10.0)
            T.lap("configure")
            self.cam.stream_on()
            T.lap("stream_on")
            print("Camera stream started.")

        except Exception as e:
            emsg = f"Camera init error: {e}"
            print(emsg)
            self.error_occurred.emit(emsg)
            try:
                if self.cam:
                    try:
                        self.cam.close_device()
                    except Exception:
                        pass
            finally:
                self.cam = None
            return

        # 루프 전 초기화
        frames = 0
        LOG_EVERY = 30         # 몇 프레임마다 평균 출력할지
        T2 = StageTimer("CAM_LOOP")

        while self.is_running:
            try:
                t0 = time.perf_counter()
                # ★ 타임아웃으로 CPU/로그 보호
                raw_image = self.cam.data_stream[0].get_image(timeout=100)
                t1 = time.perf_counter()
                if raw_image is None:
                    QThread.msleep(5)
                    continue

                numpy_image = raw_image.get_numpy_array()
                t2 = time.perf_counter()
                if numpy_image is None:
                    QThread.msleep(1)
                    continue

                # 누적
                frames += 1
                self.total_get_time += (t1 - t0) * 1000.0
                self.total_to_numpy_time += (t2 - t1) * 1000.0

                # N프레임마다 평균 출력 + 타이머 Lap
                if frames % LOG_EVERY == 0:
                    avg_get = self.total_get_time / LOG_EVERY
                    avg_np  = self.total_to_numpy_time / LOG_EVERY
                    
                    # ✅ 수정: flush=True 제거 (I/O 블로킹 방지)
                    # 배포 시에는 주석 처리하는 것을 권장합니다.
                    print(f"[CAM] avg get_image={avg_get:.1f} ms, to_numpy={avg_np:.1f} ms over {LOG_EVERY} frames")
                    
                    T2.lap(f"{LOG_EVERY}frames")
                    self.total_get_time = 0.0
                    self.total_to_numpy_time = 0.0

                # emit 간격 제어
                current_time = time.time()
                if current_time - self.last_frame_time >= self.update_interval_ms / 1000.0:
                    self.last_frame_time = current_time
                    self.frame_received.emit(numpy_image)

            except Exception as e:
                print(f"Error in camera loop: {e}")
                QThread.msleep(50)

        # 루프 종료 시 총합 찍기
        T2.end()

        print("Stopping camera stream...")
        try:
            if self.cam:
                try:
                    self.cam.stream_off()
                except Exception:
                    pass
                try:
                    self.cam.close_device()
                except Exception:
                    pass
        finally:
            self.cam = None
            print("Camera closed.")
            T.end()

    def stop(self):
        print("Stopping CameraThread...")
        self.is_running = False
        self.wait(1500)


########################################################################네모박스 구현 / 키보드 구현


# ---------------------------------------------------------------------
# OnScreenKeyboard
# ---------------------------------------------------------------------
class OnScreenKeyboard(QDialog):
    keyPressed = pyqtSignal(str)
    backspaceSig = pyqtSignal()
    leftSig = pyqtSignal()
    rightSig = pyqtSignal()
    clearSig = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(
            parent,
            flags=Qt.Tool
            | Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setObjectName("OnScreenKeyboard")

        # 카드
        card = QFrame(self)
        card.setObjectName("kbCard")
        card.setStyleSheet(
            """
            #kbCard { background: #2C3E50; border-radius: 12px; }
            QPushButton {
                background: #34495E; color: #F0F0F0; border: 1px solid #3E5366;
                border-radius: 8px; padding: 8px 12px; font-size: 16px; font-weight: 600;
            }
            QPushButton:hover { background: #3B556F; }
            QPushButton:pressed { background: #2B3C4F; }
            QPushButton[yellow="true"] { color: #FFC107; border-color: #556B7F; }
            QPushButton[accent="true"] { background: #455A64; }
        """
        )
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, 140))
        card.setGraphicsEffect(shadow)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(card)
        grid = QGridLayout(card)
        grid.setContentsMargins(14, 14, 14, 14)
        grid.setSpacing(8)

        # 버튼 헬퍼 (포커스 금지 & 디버그 로그)
        def add_btn(text, r, c, w=1, h=1, prop=None, cb=None):
            b = QPushButton(text)
            b.setObjectName(f"kb_{text}")
            b.setFocusPolicy(Qt.NoFocus)
            b.setAutoDefault(False)
            b.setDefault(False)
            if prop:
                for k, v in prop.items():
                    b.setProperty(k, v)
            grid.addWidget(b, r, c, h, w)
            if cb:

                def wrapped():
                    print(f"[OSK] {b.objectName()} clicked", flush=True)
                    cb()

                b.clicked.connect(wrapped)
            return b

        # emit 래퍼 (로그)
        def emit_key(ch):
            print(f"[OSK] emit keyPressed '{ch}'", flush=True)
            self.keyPressed.emit(ch)

        # 숫자열
        for i, t in enumerate(["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]):
            add_btn(t, 0, i, cb=lambda t=t: emit_key(t))
        # B/T/X
        add_btn("B", 1, 0, prop={"yellow": True}, cb=lambda: emit_key("B"))
        add_btn("T", 1, 1, prop={"yellow": True}, cb=lambda: emit_key("T"))
        add_btn("X", 1, 2, prop={"yellow": True}, cb=lambda: emit_key("X"))
        # ← → ⌫ Clear Close
        add_btn(
            "←",
            1,
            4,
            cb=lambda: (print("[OSK] emit leftSig", flush=True), self.leftSig.emit()),
        )
        add_btn(
            "→",
            1,
            5,
            cb=lambda: (print("[OSK] emit rightSig", flush=True), self.rightSig.emit()),
        )
        add_btn(
            "⌫",
            1,
            7,
            w=2,
            cb=lambda: (
                print("[OSK] emit backspaceSig", flush=True),
                self.backspaceSig.emit(),
            ),
        )
        add_btn(
            "Clear",
            2,
            0,
            w=3,
            prop={"accent": True},
            cb=lambda: (print("[OSK] emit clearSig", flush=True), self.clearSig.emit()),
        )
        add_btn(
            "Close",
            2,
            7,
            w=2,
            prop={"accent": True},
            cb=lambda: (print("[OSK] close", flush=True), self.close()),
        )

        self._drag_pos = None
        self.resize(card.sizeHint())

    # 드래그 이동
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag_pos = e.globalPos() - self.frameGeometry().topLeft()
            e.accept()

    def mouseMoveEvent(self, e):
        if self._drag_pos and e.buttons() & Qt.LeftButton:
            self.move(e.globalPos() - self._drag_pos)
            e.accept()

    def mouseReleaseEvent(self, e):
        self._drag_pos = None
        super().mouseReleaseEvent(e)


DEBUG_SNE = False


def dlog(msg):
    if DEBUG_SNE:
        print(msg, flush=True)


# Serial Number editor
# ---------------------------------------------------------------------

# Serial Number editor




# ===== [PATCH] AdminSettingsDialog with "Change Password" =====
from PyQt5.QtWidgets import (QDialog, QFormLayout, QComboBox, QDoubleSpinBox,
                             QDialogButtonBox, QPushButton, QHBoxLayout, QWidget)


from PyQt5.QtWidgets import (
    QDialog, QFormLayout, QComboBox, QDoubleSpinBox,
    QWidget, QHBoxLayout, QPushButton, QSizePolicy, QInputDialog, QMessageBox
)
from PyQt5.QtGui import QIcon
from PyQt5.QtCore import Qt, QPoint

from PyQt5.QtCore import Qt, QSize
from PyQt5.QtWidgets import (
    QDialog, QFormLayout, QComboBox, QDoubleSpinBox, QWidget, QHBoxLayout,
    QPushButton, QSizePolicy, QInputDialog, QLineEdit, QMessageBox
)
from PyQt5.QtGui import QIcon


from PyQt5.QtWidgets import (
    QDialog, QFormLayout, QComboBox, QDoubleSpinBox, QWidget, QHBoxLayout,
    QPushButton, QSizePolicy, QListView
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon, QFont
from PyQt5.QtWidgets import QStyle, QGraphicsDropShadowEffect

class AdminSettingsDialog(QDialog):
    def __init__(self, parent, settings):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Admin Settings")
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.setModal(True)
        self.setMinimumWidth(360)

        # ── Base look & feel ─────────────────────────────────────────────
        # (시스템에 있으면 Noto Sans KR, 없으면 기본)
        self.setFont(QFont("Noto Sans KR", 9))

        self.setStyleSheet("""
        /* ===== Dialog container ===== */
        QDialog {
            background: #0F1216;
            border: 1px solid #2A2F36;
            border-radius: 12px;
        }
        /* ===== Labels ===== */
        QLabel {
            color: #E6E9EE;
            font-weight: 600;
            letter-spacing: 0.2px;
        }
        /* ===== Inputs (combo / spin) ===== */
        QComboBox, QDoubleSpinBox {
            background: #181C22;
            color: #E6E9EE;
            border: 1px solid #303640;
            border-radius: 8px;
            padding: 6px 10px;
            selection-background-color: #2F9E44; /* not used for combo popup */
        }
        QComboBox::drop-down {
            width: 26px; border: none; background: transparent;
        }
        QComboBox::down-arrow {
            image: none; /* 기본 화살표 제거 (심플) */
        }
        QComboBox:focus, QDoubleSpinBox:focus {
            border: 1px solid #3F8CFF;
            background: #1A1F26;
        }
        /* ===== Buttons ===== */
        QPushButton {
            background: #232830;
            color: #E6E9EE;
            border: 1px solid #3B414C;
            border-radius: 8px;
            padding: 6px 14px;
            font-weight: 600;
        }
        QPushButton:hover  { background:#2A303A; }
        QPushButton:pressed{ background:#1E232B; }
        QPushButton:default{ border: 1px solid #3F8CFF; }
        """)

        # 드롭 섀도우(은은한 부드러움)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(20)
        shadow.setOffset(0, 8)
        shadow.setColor(Qt.black)
        self.setGraphicsEffect(shadow)

        # ── Form ────────────────────────────────────────────────────────
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignHCenter | Qt.AlignTop)
        form.setContentsMargins(16, 16, 16, 12)
        form.setSpacing(12)

        # 1) Front serial (ANY/T/B) — 팝업은 흰배경/검정글자
        self.cmb_bt = QComboBox(self)
        self.cmb_bt.addItems(["ANY", "T", "B"])

        popup = QListView(self.cmb_bt)              # << 중요: 전용 팝업 뷰 지정
        popup.setStyleSheet("""
            QListView {
                background: #FFFFFF;
                color: #0A0D12;
                border: 1px solid #D5D9E1;
                outline: 0;
                padding: 4px 0;
            }
            QListView::item {
                padding: 6px 10px;
            }
            QListView::item:selected {
                background: #0F62FE;
                color: #FFFFFF;
            }
        """)
        self.cmb_bt.setView(popup)

        # 2) Crack threshold (cm) — 단위 접미사
        # 2) Crack threshold (cm) — 단위 접미사
        from PyQt5.QtWidgets import QDoubleSpinBox, QAbstractSpinBox  # ← 안전하게 지역 import

        self.spin_thr = QDoubleSpinBox(self)  # ← 생성 줄 복구

        # 화살표(Up/Down) 보이도록 강제
        self.spin_thr.setButtonSymbols(QAbstractSpinBox.UpDownArrows)

        # 클릭 영역/가시성 키움
        self.spin_thr.setFixedHeight(40)  # 높이 ↑ (히트 영역 큼)

        self.spin_thr.setStyleSheet("""
        QDoubleSpinBox {
            padding-right: 50px;             /* 버튼 영역 확보 ↑ */
        }
        QDoubleSpinBox::up-button {
            subcontrol-origin: border;
            subcontrol-position: top right;
            width: 30px;                     /* 버튼 폭 ↑ */
            height: 22px;                    /* 버튼 높이 ↑ */
            margin: 0;
        }
        QDoubleSpinBox::down-button {
            subcontrol-origin: border;
            subcontrol-position: bottom right;
            width: 30px;                     /* 버튼 폭 ↑ */
            height: 22px;                    /* 버튼 높이 ↑ */
            margin: 0;
        }
        """)

        self.spin_thr.setRange(0.0, 999.0)
        self.spin_thr.setDecimals(1)
        self.spin_thr.setSingleStep(0.1)
        self.spin_thr.setSuffix("  cm")  # 간격 포함(가독성)


        # 값 로드
        self.cmb_bt.setCurrentText(settings.value("admin/enforce_front_bt", "ANY"))
        try:
            self.spin_thr.setValue(float(settings.value("admin/crack_threshold_cm", 5.0)))
        except Exception:
            self.spin_thr.setValue(5.0)

        form.addRow("Front serial must be", self.cmb_bt)
        form.addRow("Crack threshold", self.spin_thr)

        # ── Buttons row ─────────────────────────────────────────────────
        btn_row = QWidget(self)
        h = QHBoxLayout(btn_row)
        h.setContentsMargins(0, 12, 0, 0)
        h.setSpacing(10)

        self.btn_cancel = QPushButton("Cancel", btn_row)
        self.btn_ok     = QPushButton("OK", btn_row)

        # 아이콘(시스템 기본) + 사이즈
        self.btn_cancel.setIcon(self.style().standardIcon(QStyle.SP_DialogCancelButton))
        self.btn_ok.setIcon(self.style().standardIcon(QStyle.SP_DialogOkButton))
        for b in (self.btn_cancel, self.btn_ok):
            b.setFixedHeight(30)
            b.setMinimumWidth(96)
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        h.addStretch(1)
        h.addWidget(self.btn_cancel, 0, Qt.AlignCenter)
        h.addWidget(self.btn_ok,     0, Qt.AlignCenter)
        h.addStretch(1)

        self.btn_ok.setDefault(True)
        self.btn_ok.setAutoDefault(True)

        # 시그널
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_ok.clicked.connect(self.accept)

        form.addRow(btn_row)

        self.adjustSize()

    def save(self):
        self.settings.setValue("admin/enforce_front_bt", self.cmb_bt.currentText())
        self.settings.setValue("admin/crack_threshold_cm", self.spin_thr.value())
        self.settings.sync()



from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QIntValidator, QRegExpValidator
from PyQt5.QtWidgets import QLineEdit, QGraphicsDropShadowEffect

class _BoxEdit(QLineEdit):
    def __init__(self, idx, owner, validator=None, fixed_char=None,
                 box_w=34, box_h=46, font_px=None, font_pt=24, border_px=2):
        super().__init__()
        self.idx = idx
        self.owner = owner
        self.fixed_char = fixed_char
        self._border_px = border_px
        self._is_bad = False

        # 크기/정렬/폰트
        self.setFixedSize(box_w, box_h)
        self.setMaxLength(1)
        self.setAlignment(Qt.AlignCenter)
        f = self.font()
        px = int(font_px if font_px is not None else round(font_pt * 1.25))
        f.setPixelSize(px)
        self.setFont(f)

        # 내부 여백은 textMargins로만 (스타일시트 padding은 0)
        self.setContentsMargins(0, 0, 0, 0)
        self.setTextMargins(0, 0, 0, 0)

        # 스타일 프리셋
        self._BASE_CSS = (
            f"QLineEdit{{"
            f"  border:{border_px}px solid #A9B4C2;"
            f"  border-radius:6px;"
            f"  padding:0px;"
            f"  background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #FFFFFF, stop:1 #F3F5F7);"
            f"}}"
        )
        self._FOCUS_CSS = (
            f"QLineEdit{{"
            f"  border:{border_px}px solid #22C55E;"
            f"  border-radius:6px;"
            f"  padding:0px;"
            f"  background:#FFFFFF;"
            f"}}"
        )
        self._BAD_CSS = (
            f"QLineEdit{{"
            f"  border:{border_px}px solid #E53935;"
            f"  border-radius:6px;"
            f"  padding:0px;"
            f"  background:#FFFFFF;"
            f"}}"
        )
        self.setStyleSheet(self._BASE_CSS)

        # ⚠️ 여기 있던 self.spin_thr.setStyleSheet(...) 블록은 삭제 (다른 다이얼로그 코드!)

        # 포커스 그림자
        sh = QGraphicsDropShadowEffect(self)
        sh.setBlurRadius(14)
        sh.setOffset(0, 2)
        sh.setColor(QColor(0, 0, 0, 90))
        self.setGraphicsEffect(sh)
        self._shadow = sh

        # 고정 문자/밸리데이터
        if fixed_char:
            self.setText(fixed_char)
            self.setReadOnly(True)
        if validator:
            self.setValidator(validator)

        self.textChanged.connect(self._auto_next)

    # 외부에서 에러 마킹용
    def set_bad(self, bad: bool):
        self._is_bad = bad and not self.isReadOnly()
        self._apply_style()

    # 내부 스타일 적용
    def _apply_style(self):
        if self.hasFocus():
            self.setStyleSheet(self._FOCUS_CSS)
        elif self._is_bad:
            self.setStyleSheet(self._BAD_CSS)
        else:
            self.setStyleSheet(self._BASE_CSS)

    # 포커스 in/out에서 그림자 및 스타일 업데이트
    def focusInEvent(self, e):
        super().focusInEvent(e)
        self._shadow.setBlurRadius(20)
        self._shadow.setOffset(0, 0)
        self._shadow.setColor(QColor(34, 197, 94, 150))
        self._apply_style()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self._shadow.setBlurRadius(14)
        self._shadow.setOffset(0, 2)
        self._shadow.setColor(QColor(0, 0, 0, 90))
        self._apply_style()

    # 백스페이스 시 이전 칸으로
    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Backspace and not self.text():
            # owner가 focus_prev 제공한다고 가정
            try:
                self.owner.focus_prev(self.idx)
                e.accept()
                return
            except Exception:
                pass
        super().keyPressEvent(e)

    # 자동 대문자/다음 칸 이동/X는 bad 표시
    def _auto_next(self, txt):
        if self.fixed_char:
            return
        t = (txt or "").upper()
        if t != txt:
            self.blockSignals(True)
            self.setText(t[:1])
            self.blockSignals(False)
            t = self.text()
        self.set_bad(t == "X")
        if len(t) == 1:
            # owner가 focus_next 제공한다고 가정
            try:
                self.owner.focus_next(self.idx)
            except Exception:
                pass

# ─────────────────────────────────────────────────────────────────────
class SerialNumberEditor(QWidget):
    serialChanged = pyqtSignal(str)
    def attach_ok_button(self, btn_ok: QPushButton):
        # 팝업 총 높이에 맞춰 버튼 높이 고정
        btn_ok.setObjectName("btn_ok")
        btn_ok.setFixedHeight(self.height())    # == total_h
        btn_ok.setMinimumWidth(64)
        # 스타일(가독성↑)
        btn_ok.setStyleSheet("""
            QPushButton#btn_ok {
                background: #2B84FF;
                color: #FFFFFF;
                font-weight: 700;
                border: none;
                border-radius: 12px;
                padding: 6px 14px;
            }
            QPushButton#btn_ok:hover { background: #3A92FF; }
            QPushButton#btn_ok:pressed { background: #2275EA; }
            QPushButton#btn_ok:disabled {
                background: #3A3F47;
                color: #AAB1BD;
                border: 1px solid rgba(255,255,255,0.12);
            }
        """)
    @staticmethod
    def _make_dash(width=14, height=36, char="-"):
        lb = QLabel(char)
        lb.setFixedSize(width, height)            # ← box_h와 동일
        lb.setAlignment(Qt.AlignCenter)
        lb.setContentsMargins(0, 0, 0, 0)         # ← 여백 0
        lb.setStyleSheet("QLabel{padding:0px;margin:0px;color:black;}")
        return lb

class SerialNumberEditor(QWidget):
    serialChanged = pyqtSignal(str)

    @staticmethod
    def _make_dash(width=14, height=36, char="-"):
        lb = QLabel(char)
        lb.setFixedSize(width, height)
        lb.setAlignment(Qt.AlignCenter)
        lb.setContentsMargins(0, 0, 0, 0)
        lb.setStyleSheet("QLabel{padding:0px;margin:0px;color:black;}")
        return lb

    def __init__(self, parent=None, box_w=34, box_h=46, font_pt=24, spacing=8, dash_w=16, border_px=2):
        super().__init__(parent)
        self._allow_initial_emit = False
        self._suppress_emit = False
        self.boxes = []

        # [A] 최상위 레이아웃
        outer = self.layout()
        if outer is None:
            outer = QVBoxLayout(self)
        else:
            while outer.count():
                it = outer.takeAt(0)
                w = it.widget()
                if w:
                    w.setParent(None)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # [B] 캡슐 카드
        capsule = QFrame(self)
        capsule.setObjectName("Capsule")
        capsule.setStyleSheet("""
        QFrame#Capsule{
            background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #F7F9FC, stop:1 #E9EEF5);
            border:1px solid #C7D0DB;
            border-radius:14px;
        }""")
        outer.addWidget(capsule)

        GUTTER = 8
        total_h = box_h + GUTTER * 2

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(total_h + 1)

        capsule.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        capsule.setFixedHeight(total_h + 1)

        sh = QGraphicsDropShadowEffect(self)
        sh.setBlurRadius(20)
        sh.setOffset(0, 0)
        sh.setColor(QColor(0, 0, 0, 70))
        capsule.setGraphicsEffect(sh)

        # [C] 내부 가로 레이아웃
        lay = QHBoxLayout()
        lay.setContentsMargins(GUTTER, GUTTER, GUTTER, GUTTER)
        lay.setSpacing(spacing)
        lay.setAlignment(Qt.AlignVCenter)
        capsule.setLayout(lay)

        # [D] 검증기
        digit = QRegExpValidator(QRegExp("[0-9Xx]"))
        bt    = QRegExpValidator(QRegExp("[bBtTxX]"))
        nonly = QRegExpValidator(QRegExp("[nN]"))

        # [E] 생성 유틸 (★ 여기서 정의)
        def add_boxes(cnt, v=None, fixed_char=None):
            for _ in range(cnt):
                idx = len(self.boxes)
                box = _BoxEdit(
                    idx, self,
                    validator=(v if not fixed_char else None),
                    fixed_char=fixed_char,
                    box_w=box_w, box_h=box_h,
                    font_pt=font_pt, border_px=border_px
                )
                self.boxes.append(box)
                lay.addWidget(box)

        def dash():
            lay.addWidget(self._make_dash(dash_w, box_h, "-"))

        # [F] N-YYYY-MM-B/T-NNN (★ 여기서부터 호출)
        add_boxes(1, nonly)   # N
        self.boxes[0].setText("N")
        self.boxes[0].setReadOnly(True)

        dash()
        add_boxes(4, digit)   # YYYY
        dash()
        add_boxes(2, digit)   # MM
        dash()
        add_boxes(1, bt)      # B/T
        dash()
        add_boxes(3, digit)   # NNN

        if len(self.boxes) > 1:
            self.boxes[1].setFocus()

        for b in self.boxes:
            if not b.isReadOnly():
                b.textChanged.connect(self._emit_serial_changed)


    # ── 시그널 방출
    def _emit_serial_changed(self):
        if getattr(self, "_suppress_emit", False):
            return
        try:
            self.serialChanged.emit(self.to_serial_string())
        except Exception as e:
            print(f"[SNE] _emit_serial_changed error: {e}", flush=True)

    # ── 포커스/네비게이션
    def ensure_focus(self):
        if not self.boxes: return None
        for i,b in enumerate(self.boxes):
            if b.hasFocus() and not b.isReadOnly(): return i
        for i,b in enumerate(self.boxes):
            if not b.isReadOnly() and not b.text():
                b.setFocus(); return i
        for i,b in enumerate(self.boxes):
            if not b.isReadOnly():
                b.setFocus(); return i
        return None

    def _active_box(self):
        if not self.boxes: return None, None
        for i,b in enumerate(self.boxes):
            if b.hasFocus() and not b.isReadOnly(): return i,b
        for i,b in enumerate(self.boxes):
            if not b.isReadOnly() and not b.text(): return i,b
        for i,b in enumerate(self.boxes):
            if not b.isReadOnly(): return i,b
        return None, None

    def focus_next(self, idx):
        j = idx + 1
        while j < len(self.boxes) and self.boxes[j].isReadOnly():
            j += 1
        if j < len(self.boxes): self.boxes[j].setFocus()

    def focus_prev(self, idx):
        j = idx - 1
        while j >= 0 and self.boxes[j].isReadOnly():
            j -= 1
        if j >= 0: self.boxes[j].setFocus()

    def insert_char(self, ch: str):
        self.ensure_focus()
        ch = (ch or "").upper()[:1]
        if not ch or not self.boxes: return
        idx, box = self._active_box()
        if idx is None or box is None: return
        if box.isReadOnly():
            self.focus_prev(idx); idx, box = self._active_box()
            if idx is None or box is None: return
        v = box.validator()
        ok = (not v and not box.isReadOnly())
        if v:
            state, _, _ = v.validate(ch, 0)
            ok = (state == QValidator.Acceptable)
        if ok: box.setText(ch)

    def clear_all(self):
        if not self.boxes: return
        for b in self.boxes:
            if not b.isReadOnly():
                b.clear(); 
                if hasattr(b, "set_bad"): b.set_bad(False)
        idx, box = self._active_box()
        if idx is not None and box is not None: box.setFocus()

    # ── 데이터 I/O
    def set_serial_text(self, s: str, *, focus_first_editable: bool = True):
        s = (s or "").strip().upper()
        print(f"[SNE] set_serial_text '{s}'", flush=True)
        self._suppress_emit = True
        try:
            for i,b in enumerate(self.boxes):
                b.blockSignals(True)
                if i == 0:
                    b.setText("N"); b.setReadOnly(True)
                    if hasattr(b,"set_bad"): b.set_bad(False)
                else:
                    b.clear()
                    if hasattr(b,"set_bad"): b.set_bad(False)

            m = re.match(r"^[A-Z]-(\d{4})-(\d{2})-([BT])-(\d{3})$", s)
            if m:
                seq = list(m.group(1)) + list(m.group(2)) + [m.group(3)] + list(m.group(4))
            else:
                m2 = re.match(r"^[A-Z]-([0-9X]{4})-([0-9X]{2})-([BTX])-([0-9X]{3})$", s)
                if m2:
                    seq = list(m2.group(1)) + list(m2.group(2)) + [m2.group(3)] + list(m2.group(4))
                else:
                    raw = re.sub(r"[^0-9BTX]", "", s)
                    digits, bt = [], ""
                    for ch in raw:
                        up = ch.upper()
                        if up in "BTX" and not bt: bt = up
                        elif up.isdigit() or up == "X": digits.append(up)
                    def take(n):
                        part = digits[:n]; del digits[:n]
                        return part + [""] * (n - len(part))
                    seq = take(4) + take(2) + ([bt or "X"]) + take(3)

            k = 0
            for i in range(1, len(self.boxes)):
                ch = seq[k] if k < len(seq) else ""
                self.boxes[i].setText(ch)
                if hasattr(self.boxes[i], "set_bad"):
                    self.boxes[i].set_bad(ch.upper() == "X")
                k += 1
        finally:
            for i in range(1, len(self.boxes)):
                self.boxes[i].blockSignals(False)
            self._suppress_emit = False

        if focus_first_editable and len(self.boxes) > 1:
            self.boxes[1].setFocus()
        try:
            self.serialChanged.emit(self.to_serial_string())
        except Exception as e:
            print(f"[SNE] set_serial_text emit err: {e}", flush=True)

    def to_serial_string(self) -> str:
        def g(a, b): return "".join(self.boxes[i].text().upper() for i in range(a, b))
        YYYY = g(1, 5)
        MM   = g(5, 7)
        BT   = g(7, 8)
        NNN  = g(8, 11)
        return f"N-{YYYY}-{MM}-{BT}-{NNN}"

    def month_ok(self) -> bool:
        mm = (self.boxes[5].text() + self.boxes[6].text()).strip()
        try:
            v = int(mm); return 1 <= v <= 12
        except: return False    


    # SerialNumberEditor 클래스 내부에 추가 ▼▼▼

    def backspace(self):
        """현재 칸 문자가 있으면 지우고, 없으면 이전 편집 가능 칸으로 이동 후 지움"""
        if not self.boxes:
            return
        # 포커스 확보
        self.ensure_focus()
        idx, box = self._active_box()
        if idx is None or box is None:
            return

        # 읽기전용이면 직전 편집칸으로
        if box.isReadOnly():
            self.focus_prev(idx)
            idx, box = self._active_box()
            if idx is None or box is None:
                return

        # 칸이 비었으면 이전 칸으로 이동 후 그 칸 삭제
        if not box.text():
            self.focus_prev(idx)
            idx, box = self._active_box()
            if idx is None or box is None or box.isReadOnly():
                return

        # 문자 삭제
        box.clear()
        if hasattr(box, "set_bad"):
            box.set_bad(False)

        # 시그널 방출
        try:
            self.serialChanged.emit(self.to_serial_string())
        except Exception:
            pass


    def move_left(self, steps: int = 1):
        """한 칸(또는 steps) 왼쪽으로 포커스 이동"""
        if not self.boxes:
            return
        self.ensure_focus()
        idx, _ = self._active_box()
        if idx is None:
            return
        for _ in range(int(steps)):
            self.focus_prev(idx)
            idx, _ = self._active_box()
            if idx is None:
                break


    def move_right(self, steps: int = 1):
        """한 칸(또는 steps) 오른쪽으로 포커스 이동"""
        if not self.boxes:
            return
        self.ensure_focus()
        idx, _ = self._active_box()
        if idx is None:
            return
        for _ in range(int(steps)):
            self.focus_next(idx)
            idx, _ = self._active_box()
            if idx is None:
                break


    def text(self) -> str:
        """편의용: 현재 시리얼 전체 문자열"""
        return self.to_serial_string()



def canonicalize_carrier_id(cid: str) -> str:
    """
    캐리어 ID를 DB 저장용 규격으로 정규화합니다.
        BT 부분(T/B)을 제거하고 'N-YYYY-MM-NNN' 형태로 만듭니다.
        예: 'N-2019-02-T-144' -> 'N-2019-02-144'
    """
    cid = (cid or "").strip().upper()
    if not cid or cid == "N/A":
        return ""
    return cid.replace("-T-", "-").replace("-B-", "-")


########################################################################네모박스 구현 / 키보드 구현


class _ProcessWorker(QObject):
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)

    # 1) neg_mask_path(str) 대신 neg_mask_arr(np.ndarray)를 받음
    def __init__(self, det_input_bgr, crack_detector, neg_mask_arr=None, coord_meta=None):
        super().__init__()
        self.det_input_bgr = det_input_bgr
        self.crack_detector = crack_detector
        
        # ✅ 지뢰 #2 해결: 매번 imread 하지 않고, 캐시된 배열을 참조만 함 (Copy 없음)
        self.neg_mask_arr = neg_mask_arr 
        
        self.coord_meta = coord_meta or {
            "coord_space": "IMG",
            "roi_origin": (0, 0),
            "scale_x": 1.0,
            "scale_y": 1.0,
            "rot_angle": 0.0,
        }

    def run(self):
        import time, cv2, numpy as np
        # T = StageTimer("CRACK_PIPE") # 타이머 제거 (배포용)
        t0 = time.perf_counter()
        try:
            if self.det_input_bgr is None or self.det_input_bgr.size == 0:
                raise RuntimeError("det_input_bgr is empty")

            det = self.det_input_bgr

            # [형식 보장]
            if det.ndim == 2:
                det = cv2.cvtColor(det, cv2.COLOR_GRAY2BGR)
            elif det.ndim == 3 and det.shape[2] == 4:
                det = cv2.cvtColor(det, cv2.COLOR_BGRA2BGR)
            
            if not det.flags["C_CONTIGUOUS"]:
                det = np.ascontiguousarray(det)

            # ✅ 지뢰 #2 해결: 메모리에 있는 마스크 바로 적용
            if self.neg_mask_arr is not None:
                # 크기가 다를 때만 리사이즈 (NEAREST)
                if self.neg_mask_arr.shape[:2] != det.shape[:2]:
                    # 여기서 리사이즈는 어쩔 수 없으나, 원본 마스크 크기를 미리 맞춰두는게 베스트
                    mask_resize = cv2.resize(self.neg_mask_arr, (det.shape[1], det.shape[0]), interpolation=cv2.INTER_NEAREST)
                    det = cv2.bitwise_and(det, det, mask=mask_resize)
                else:
                    det = cv2.bitwise_and(det, det, mask=self.neg_mask_arr)

            if self.crack_detector is None:
                raise RuntimeError("CrackDetector not initialized")

            # 추론
            results, global_path_mask, global_crack_mask = self.crack_detector.detect(det)

            H, W = det.shape[:2]
            payload = dict(
                results=results,
                global_path_mask=global_path_mask,
                global_crack_mask=global_crack_mask,
                det_input_size=(W, H),
                coord_meta=self.coord_meta,
                elapsed=time.perf_counter() - t0,
            )
            self.finished.emit(payload)
            
        except Exception as e:
            self.failed.emit(str(e))



class _CharacterReadabilityAnalyzer:
    """
    문자단위(Readability) 평가기.
    - 분할: connectedComponentsWithStats → 개수 불일치/엉킴 시 균등 그리드 폴백
    - 지표: LapVar / Contrast / EdgeDensity / InkRatio (+옵션: OCR per-char conf)
    - 정규화: 앵커 기반 [0,1]
    - 종합: WRS = Σ (w_k * norm_k)
    """
    def __init__(self, cfg):
        import copy
        self.cfg = copy.deepcopy(cfg)

    # ── 전처리 (세그/지표용만. OCR 입력은 기존 파이프 유지) ──
    def _preproc_gray(self, bgr):
        import cv2
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # 조명 불균일 보정(지표/세그 전용)
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray = clahe.apply(gray)
        except Exception:
            pass
        return gray

    # ── 문자 슬롯 분할: CCs → 폴백(균등 그리드) ──
    def _segment_slots(self, bgr, expected_len=11):
        import cv2, numpy as np
        H, W = bgr.shape[:2]
        gray = self._preproc_gray(bgr)

        # 이진화(적응형 + Otsu 중 하나 성공)
        try:
            bin_adp = cv2.adaptiveThreshold(gray, 255,
                                            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 21, 5)
        except Exception:
            bin_adp = None
        try:
            _, bin_otsu = cv2.threshold(gray, 0, 255,
                                        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except Exception:
            bin_otsu = None

        bin_img = bin_adp if bin_adp is not None else bin_otsu
        if bin_img is None:
            # 폴백: 그리드
            return self._grid_slots(bgr, expected_len)

        # 문자 닫힘(끊어진 획 연결)
        try:
            import numpy as np
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, k, iterations=1)
        except Exception:
            pass

        # 검정/흰 글씨 모두 대응: 전경이 더 적은 쪽을 전경으로
        fg_is_black = (bin_img == 0).sum() <= (bin_img == 255).sum()
        fg = (bin_img == 0) if fg_is_black else (bin_img == 255)
        fg_u8 = (fg.astype('uint8')) * 255

        # 연결요소
        try:
            num, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        except Exception:
            # 폴백: 그리드
            return self._grid_slots(bgr, expected_len)

        # 후보 박스 필터(너무 작거나 넓은 잡음 제거)
        areas = []
        boxes  = []
        for i in range(1, num):
            x, y, w, h, a = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3], stats[i, 4]
            if a < max(10, 0.0005 * W * H):               # 너무 작은 blob 제거
                continue
            if h < 0.2 * H or h > H:                       # 지나치게 낮거나 큰 것 제거
                continue
            boxes.append((x, y, w, h))
            areas.append(a)

        # 왼→오 정렬
        boxes = sorted(boxes, key=lambda b: b[0])

        # 기대 개수 근처만 취함(개수 초과 시 너비/면적 상위 우선)
        if len(boxes) >= expected_len:
            # 길게 연결된 blob 때문에 과다 검출이면 상위 expected_len개만 선택
            # (너비/높이 스코어로 정렬한 후 좌→우 순서 유지)
            scored = sorted([(b, b[2]*b[3]) for b in boxes], key=lambda t: t[1], reverse=True)[:expected_len]
            xs = sorted(scored, key=lambda t: t[0][0])
            boxes = [t[0] for t in xs]

        if len(boxes) != expected_len:
            # 폴백: 그리드
            return self._grid_slots(bgr, expected_len)

        # 각 박스 주변 약간의 마진 포함하여 크롭
        rois = []
        for (x, y, w, h) in boxes:
            mx = max(0, x - 1)
            my = max(0, y - 1)
            mw = min(W - mx, w + 2)
            mh = min(H - my, h + 2)
            rois.append(bgr[my:my+mh, mx:mx+mw].copy())
        return rois

    def _grid_slots(self, bgr, expected_len):
        import numpy as np
        H, W = bgr.shape[:2]
        margin_x = max(2, int(0.02 * W))
        usable_w = max(1, W - 2*margin_x)
        slot_w   = max(1, int(round(usable_w / expected_len)))
        slots = []
        for i in range(expected_len):
            x0 = margin_x + i * slot_w
            x1 = margin_x + (i+1) * slot_w if i < expected_len-1 else W
            x1 = min(W, x1)
            slots.append(bgr[0:H, x0:x1].copy())
        return slots

    # ── 패치 지표 ──
    def _metrics(self, roi_bgr):
        import cv2, numpy as np
        out = dict(lap=0.0, cont=0.0, edge=0.0, ink=0.0)
        if roi_bgr is None or roi_bgr.size == 0:
            return out
        g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        try:
            gl = cv2.GaussianBlur(g, (3,3), 0)
            out['lap'] = float(cv2.Laplacian(gl, cv2.CV_64F).var())
        except Exception:
            pass
        out['cont'] = float(g.std() / 255.0)
        try:
            e = cv2.Canny(g, 80, 200, L2gradient=True)
            out['edge'] = float((e > 0).sum() / e.size)
        except Exception:
            pass
        try:
            _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            br = float((b == 0).sum() / b.size)
            wr = 1.0 - br
            out['ink'] = min(br, wr)  # 흑/백 글씨 모두 대응
        except Exception:
            pass
        return out

    # ── 지표 정규화(앵커→[0,1]) ──
    @staticmethod
    def _lin_norm(v, v_bad, v_good):
        if v_good == v_bad: return 0.0
        t = (v - v_bad) / (v_good - v_bad)
        return 0.0 if t < 0 else 1.0 if t > 1 else float(t)

    @staticmethod
    def _tri_norm(v, v_mid, v_tol):
        # v_mid±v_tol 영역에서 1, 멀어질수록 0
        if v_tol <= 0: return 0.0
        d = abs(v - v_mid)
        t = max(0.0, 1.0 - d / v_tol)
        return float(t)

    def get_scores(self, bgr, expected_len=11, char_confs=None):
        """
        반환:
          scores: [len=expected_len] 각 문자 WRS
          details: [ { 'm':metrics, 'n':norms, 'wrs':score }, ... ]
          rois: 분할된 ROI 리스트
        """
        cfg = self.cfg
        rois = self._segment_slots(bgr, expected_len=expected_len)
        scores, details = [], []

        char_confs = (char_confs or [])
        if len(char_confs) < expected_len:
            char_confs = list(char_confs) + [None] * (expected_len - len(char_confs))
        char_confs = char_confs[:expected_len]

        for i, r in enumerate(rois):
            m = self._metrics(r)
            n_lap  = self._lin_norm(m['lap'],  cfg['anchors']['lap_bad'],  cfg['anchors']['lap_good'])
            n_cont = self._lin_norm(m['cont'], cfg['anchors']['cont_bad'], cfg['anchors']['cont_good'])
            n_edge = self._lin_norm(m['edge'], cfg['anchors']['edge_bad'], cfg['anchors']['edge_good'])
            n_ink  = self._tri_norm(m['ink'],  cfg['anchors']['ink_mid'],  cfg['anchors']['ink_tol'])
            n_ocr  = char_confs[i] if (char_confs[i] is not None) else cfg['defaults']['ocr_neutral']

            wrs = (cfg['weights']['lap']  * n_lap +
                   cfg['weights']['cont'] * n_cont +
                   cfg['weights']['edge'] * n_edge +
                   cfg['weights']['ink']  * n_ink +
                   cfg['weights']['ocr']  * n_ocr)

            scores.append(float(wrs))
            details.append({'m':m, 'n':{'lap':n_lap,'cont':n_cont,'edge':n_edge,'ink':n_ink,'ocr':n_ocr}, 'wrs':wrs})

        return scores, details, rois
#admin password########################################################################################
from PyQt5.QtCore import Qt, QObject, QSize, QEvent
from PyQt5.QtGui import QPainter, QPen, QColor
from PyQt5.QtWidgets import QWidget, QTableWidget, QHeaderView

class EmptyGridOverlay(QWidget):
    """
    QTableWidget이 비어 있을 때(행=0) 그리드 가이드 라인을 그려주는 반투명 오버레이.
    테이블의 viewport() 위에 얹혀서 동작.
    """
    def __init__(self, table: QTableWidget, color=QColor(255, 255, 255, 72)):
        super().__init__(table.viewport())
        self.table = table
        self.color = color
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAutoFillBackground(False)
        self.hide()  # 초기에는 숨김

        # 뷰포트 리사이즈/스크롤 등 변경 시 오버레이 위치/리페인트
        table.viewport().installEventFilter(self)

        # 모델 변화 시 자동 토글
        if table.model():
            table.model().rowsInserted.connect(self._sync_visibility)
            table.model().rowsRemoved.connect(self._sync_visibility)
            table.model().modelReset.connect(self._sync_visibility)

    from PyQt5.QtCore import QEvent, QTimer

    def eventFilter(self, obj, event):
        # ✅ OCR 팝업 close/hide 캐치 (rejected 안 타는 케이스 대응)
        dlg = getattr(self, "trocr_result_container_dialog", None)
        if dlg is not None and obj is dlg:
            if event.type() in (QEvent.Close, QEvent.Hide):
                if getattr(self, "_start_pending", False):
                    QTimer.singleShot(0, self._cancel_pending_start)
            # 이벤트는 막지 말고 계속 흘려보냄

        # ✅ 기존 테이블 오버레이 로직 유지
        if obj is self.table.viewport():
            if event.type() in (QEvent.Resize, QEvent.UpdateRequest, QEvent.Paint, QEvent.Scroll):
                self.setGeometry(self.table.viewport().rect())
                self.update()

        return super().eventFilter(obj, event)


    def _sync_visibility(self, *args, **kwargs):
        # 행이 0개면 보이고, ≥1개면 숨김
        self.setVisible(self.table.rowCount() == 0)
        self.update()

    def force_sync(self):
        """초기 1회 호출용: 현재 상태에 맞게 가시성 동기화."""
        self._sync_visibility()

    def paintEvent(self, ev):
        # 행이 존재하면 그리지 않음
        if self.table.rowCount() > 0 or not self.isVisible():
            return

        painter = QPainter(self)
        pen = QPen(self.color)
        pen.setCosmetic(True)  # DPI와 무관하게 1px
        painter.setPen(pen)

        w = self.width()
        h = self.height()

        hhdr = self.table.horizontalHeader()
        vhdr = self.table.verticalHeader()

        # 수직 라인: 컬럼 경계
        cols = self.table.columnCount()
        x_off = self.table.horizontalOffset()
        for c in range(cols + 1):
            if c < cols:
                x = hhdr.sectionPosition(c) - x_off
            else:
                x = hhdr.length() - x_off
            if 0 <= x <= w:
                painter.drawLine(x, 0, x, h)

        # 수평 라인: 기본 행 높이 간격으로 가이드
        step = vhdr.defaultSectionSize() or 38
        y = 0
        while y <= h:
            painter.drawLine(0, y, w, y)
            y += step

        painter.end()

# ===== [PATCH] Security helpers (file top-level) =====
import os, hashlib, hmac, time
from PyQt5.QtWidgets import QInputDialog, QMessageBox
from PyQt5.QtCore import QSettings

_PBK_ITER = 120_000
_SALT_LEN = 16

def _pbkdf2_hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBK_ITER)

def _gen_salt() -> bytes:
    return os.urandom(_SALT_LEN)

def _consteq(a: bytes, b: bytes) -> bool:
    return hmac.compare_digest(a, b)

def settings_get_hashed_pw(settings: QSettings):
    """Returns (salt_bytes, hash_bytes) or (None, None) if absent."""
    salt_b64 = settings.value("admin/password_salt", None)
    hash_b64 = settings.value("admin/password_hash", None)
    if not salt_b64 or not hash_b64:
        return None, None
    import base64
    return base64.b64decode(salt_b64), base64.b64decode(hash_b64)

def settings_set_hashed_pw(settings: QSettings, password: str):
    """Set new salt/hash and remove legacy plaintext."""
    import base64
    salt = _gen_salt()
    phash = _pbkdf2_hash(password, salt)
    settings.setValue("admin/password_salt", base64.b64encode(salt).decode("ascii"))
    settings.setValue("admin/password_hash", base64.b64encode(phash).decode("ascii"))
    # remove plaintext if exists
    if settings.value("admin/password", None) is not None:
        settings.remove("admin/password")
    settings.sync()

def settings_verify_password(settings: QSettings, password: str) -> bool:
    salt, phash = settings_get_hashed_pw(settings)
    if salt is None or phash is None:
        # migrate from plaintext on first run
        legacy = settings.value("admin/password", None)
        if legacy is None:
            # no password set at all → default 'admin' then hash it once
            settings_set_hashed_pw(settings, "admin")
            legacy = "admin"
        return _consteq(_pbkdf2_hash(password, settings_get_hashed_pw(settings)[0]),
                        settings_get_hashed_pw(settings)[1])
    return _consteq(_pbkdf2_hash(password, salt), phash)

def is_capslock_on():
    # 플랫폼 독립 간단판: 대문자만 입력된 경우 힌트 정도로 사용
    # (플랫폼별 확정 체크는 생략, UX 힌트용)
    return False


#admin password########################################################################################
# 파일 상단(or 함수 위)에 공통 정의
RED   = (0, 0, 255, 255)   # B,G,R,A  → 빨강
GREEN = (0, 255, 0, 255)   # 초록
GRAY  = (120, 120, 120, 255)
from PyQt5.QtCore import pyqtSignal
from threading import Thread

class MainApp(QMainWindow):
    # ✅ 시그널은 '클래스 속성'으로 유지
    error_occurred   = pyqtSignal(str)
    mesStateReady    = pyqtSignal(int, str, bool)
    histSetId        = pyqtSignal(int)
    scheduleTxDrain  = pyqtSignal(int)
    sendFinished     = pyqtSignal(bool, str)
    ocr_inference_done = pyqtSignal(object)

    def on_btn_start_process_clicked(self):
        """
        Start Process 버튼 핸들러 (이름은 실제 코드에 맞춰서 수정)
        - 1) 현재 프레임 스냅샷
        - 2) OCR 작업 시작
        - 3) 크랙 검출 작업 시작
        """
        # 1) 현재 프레임 스냅샷 확보
        with self.frame_lock:
            frame = None
            if getattr(self, "cached_bgr_clean", None) is not None:
                frame = self.cached_bgr_clean.copy()

        if frame is None:
            print("[START_PROCESS] No cached_bgr_clean available.")
            return

        job_id = getattr(self, "_job_id_counter", 0) + 1
        self._job_id_counter = job_id

        # 2) OCR 작업 시작 (스냅샷 기반)
        self._start_ocr_job(job_id, frame)

        # 3) 크랙 검출 작업 시작 (스냅샷 기반 or 기존 루프)
        self._start_crack_job(job_id, frame)



    def _compose_component_mask_in_roi(self, roi_shape, comp):
            import numpy as np, cv2
            H, W = roi_shape[:2]
            full = np.zeros((H, W), np.uint8)

            pm = comp.get("path_mask")
            if pm is None:
                return full
            if pm.ndim == 3: pm = pm[..., 0]
            if pm.dtype != np.uint8: pm = pm.astype(np.uint8)

            bbox = comp.get("bbox")
            
            # ✅ 지뢰 #1 해결: x,y,w,h 대신 x1,y1,x2,y2 사용
            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = map(int, bbox)
                
                # 좌표 클리핑 (Safety)
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(W, x2); y2 = min(H, y2)
                w, h = x2 - x1, y2 - y1

                if w > 0 and h > 0:
                    # 마스크 크기가 bbox와 다르면 리사이즈 (NEAREST 필수)
                    if (pm.shape[1], pm.shape[0]) != (w, h):
                        pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_NEAREST)
                    full[y1:y2, x1:x2] = pm
            else:
                # bbox 없으면 전체 리사이즈
                if pm.shape[:2] != (H, W):
                    pm = cv2.resize(pm, (W, H), interpolation=cv2.INTER_NEAREST)
                full = pm

            # 딜레이션 (시각적 두께)
            if np.any(full):
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                full = cv2.dilate(full, k, iterations=1)

            return full



    def _show_crack_fallback(self, comp):
        import cv2
        from PyQt5.QtCore import Qt

        roi = getattr(self, "processed_roi_bgr", None)
        if roi is None:
            return None
        if roi.ndim == 2:
            roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        elif roi.ndim == 3 and roi.shape[2] == 4:
            roi = cv2.cvtColor(roi, cv2.COLOR_BGRA2BGR)

        mask_roi = self._compose_component_mask_in_roi(roi.shape, comp)
        overlay = roi.copy()
        overlay[mask_roi > 0] = (0, 0, 255)  # 빨강 경로
        vis = cv2.addWeighted(overlay, 0.35, roi, 0.65, 0)

        pmx = self._convert_numpy_to_pixmap(vis)
        if pmx and not pmx.isNull() and hasattr(self, "crack_view"):
            self._set_crack_view_pixmap_with_vpad(pmx)
            self.crack_view_mirroring_enabled = True
        return vis


    def _pick_longest_crack(self, results):
        if not results:
            return None

        comps = []
        # 결과 구조 유연 처리: list / dict 모두 대응
        if isinstance(results, dict):
            for k in ("components", "comps", "cracks", "items"):
                if k in results and isinstance(results[k], (list, tuple)):
                    comps = list(results[k])
                    break
        elif isinstance(results, (list, tuple)):
            comps = list(results)

        if not comps:
            return None

        mm_per_px = getattr(self, "mm_per_px", None) or getattr(self, "MM_PER_PX", None) or 0.1077

        def _length_score(c):
            # 우선순위: length_mm > (path_len_nodes*mm_per_px) > path_mask 픽셀수
            if isinstance(c, dict):
                if "length_mm" in c and c["length_mm"] is not None:
                    return float(c["length_mm"])
                if "path_len_nodes" in c:
                    return float(c["path_len_nodes"]) * float(mm_per_px)
                if "path_mask" in c and c["path_mask"] is not None:
                    import numpy as np
                    return float(np.count_nonzero(c["path_mask"])) * float(mm_per_px)
            return -1.0

        comps.sort(key=_length_score, reverse=True)
        best = comps[0] if comps else None
        if best:
            try:
                print(f"[AUTOSEL] longest length≈{_length_score(best):.1f} (mm)")
            except Exception:
                pass
        return best


    def _auto_select_and_show_crack(self, comp):
        import cv2
        from PyQt5.QtCore import Qt

        roi = getattr(self, "processed_roi_bgr", None)
        if roi is None:
            print("[AUTOSEL] processed_roi_bgr is None"); return
        if roi.ndim == 2:
            roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        elif roi.ndim == 3 and roi.shape[2] == 4:
            roi = cv2.cvtColor(roi, cv2.COLOR_BGRA2BGR)

        H, W = roi.shape[:2]

        # 1) ROI 풀마스크 생성(bbox 정합)
        mask_roi = self._compose_component_mask_in_roi(roi.shape, comp)

        # 2) 오버레이 렌더
        overlay = roi.copy()
        overlay[mask_roi > 0] = (0, 0, 255)
        vis = cv2.addWeighted(overlay, 0.35, roi, 0.65, 0)

        # 3) ★ 클릭과 동일하게 bbox 기준으로 확대 크롭
        crop = vis
        bbox = comp.get("bbox")
        if bbox and len(bbox) == 4:
            x, y, w, h = map(int, bbox)
            pad = int(round(max(w, h) * 0.30))  # 패딩 30%
            x0 = max(0, x - pad); y0 = max(0, y - pad)
            x1 = min(W, x + w + pad); y1 = min(H, y + h + pad)
            if x1 > x0 and y1 > y0:
                crop = vis[y0:y1, x0:x1]

        pmx = self._convert_numpy_to_pixmap(crop)
        if hasattr(self, "crack_view") and pmx and not pmx.isNull():
            # 미러링 덮어쓰기 방지
            self.crack_view_mirroring_enabled = False
            self._crack_view_locked_until_next_run = True

            self._set_crack_view_pixmap_with_vpad(pmx)
            self._crack_view_last_pixmap = pmx
            print("[AUTOSEL] crack view updated (zoomed & frozen)")
        else:
            print("[AUTOSEL] pixmap convert/display failed")


    def _render_crack_on_roi(self, roi_bgr, path_mask):
        import cv2
        import numpy as np

        if roi_bgr is None or path_mask is None:
            return roi_bgr

        H, W = roi_bgr.shape[:2]

        m = path_mask
        # 3채널 마스크 방어
        if m.ndim == 3:
            m = m[..., 0]
        # dtype/값 범위 방어
        if m.dtype != np.uint8:
            m = m.astype(np.uint8)

        # ✅ ROI 크기에 강제 맞춤 (불일치 시)
        if m.shape[0] != H or m.shape[1] != W:
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

        # 오버레이 칠하기
        overlay = roi_bgr.copy()
        mask_bool = m > 0
        overlay[mask_bool] = (0, 0, 255)

        # (선택) 알파블렌딩
        alpha = 0.35
        vis = cv2.addWeighted(overlay, alpha, roi_bgr, 1 - alpha, 0)
        return vis


    def _wire_crack_signals(self):
        # sig_done 위치 유연 대응 (detector 자체 or 내부 worker)
        target = None
        if hasattr(self.crack_detector, "sig_done"):
            target = self.crack_detector.sig_done
        elif hasattr(self.crack_detector, "worker") and hasattr(self.crack_detector.worker, "sig_done"):
            target = self.crack_detector.worker.sig_done

        if target is None:
            print("[WIRE] sig_done not found on crack_detector")
            return

        try:
            target.disconnect()
        except Exception:
            pass

        # 워커→UI 안전 진입
        target.connect(
            lambda res, gpm, gcm: QTimer.singleShot(0, lambda: self._on_detection_done(res, gpm, gcm)),
            Qt.QueuedConnection,
        )

    def _fix_prev_table_theme(self):
        t = getattr(self, "prev_table", None)
        if not t:
            return

        # 2-1) 흑/암 배경 팔레트 고정(짝수/홀수 행이 모두 어두운 계열)
        pal = t.palette()
        pal.setColor(QPalette.Base, QColor("#121316"))           # 홀수행
        pal.setColor(QPalette.AlternateBase, QColor("#1A1C1F"))  # 짝수행
        pal.setColor(QPalette.Text, QColor("#E6E6E6"))           # 텍스트
        pal.setColor(QPalette.Highlight, QColor("#2F80ED"))      # 선택 배경
        pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))# 선택 텍스트
        t.setPalette(pal)

        # 2-2) QSS로 헤더/그리드/선택시 컬러를 확정 (팔레트와 함께 안정화)
        base_css = """
        QTableWidget#tbl_history {
            background: #121316;
            color: #E6E6E6;
            gridline-color: rgba(255,255,255,0.12);
            alternate-background-color: #1A1C1F;
            selection-background-color: #2F80ED;
            selection-color: #FFFFFF;
            outline: none;                     /* 포커스 외곽선 제거 */
        }
        QTableWidget#tbl_history::item {
            border-bottom: 1px solid rgba(255,255,255,0.08);
        }
        QTableWidget#tbl_history QHeaderView::section {
            background-color: #202225;
            color: #E6E6E6;
            font-weight: 600;
            padding: 6px 10px;
            border-right: 1px solid rgba(255,255,255,0.15);
            border-bottom: 1px solid rgba(255,255,255,0.20);
        }
        QTableWidget#tbl_history QHeaderView::section:last {
            border-right: none;
        }
        """
        t.setStyleSheet((t.styleSheet() or "") + base_css)

        # 2-3) 번갈아행 켜기(팔레트/스타일을 준 뒤에 켭니다)
        t.setAlternatingRowColors(True)

        # 2-4) 행 높이/정렬 기본값 살짝 보정(선택 사항)
        t.verticalHeader().setDefaultSectionSize(28)
        t.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)

    def _install_empty_grid_overlay(self):
        """prev_table이 비어있을 때 그리드 가이드를 그리는 오버레이 장착."""
        t = getattr(self, "prev_table", None)
        if not t:
            return
        if getattr(self, "_empty_grid_overlay", None) is None:   # ← 이름 통일
            self._empty_grid_overlay = EmptyGridOverlay(t, QColor(255, 255, 255, 72))
            self._empty_grid_overlay.force_sync()                 # 초기 가시성 동기화

    def _refresh_empty_grid_overlay(self):
        ov = getattr(self, "_empty_grid_overlay", None)           # ← 이름 통일
        if ov:
            ov.force_sync()
    # =====================[ PASTE INTO MainApp CLASS ]=====================
    # CrackView Mirroring Patch: Detection View 확대/클릭을 Crack View에도 동기화
    # - purityPanel이 켜져 있으면 숨기고 crack_view를 항상 보이게 함
    # - 좌클릭 확대 / PIP 오버레이 / 리셋 / 리드로우 모든 경로에서 미러링
    # =====================================================================
    # =====================[ PATCH: force-enable Crack View & disable Purity panel ]=====================

    def _normalize_results_to_img(self, results, *, coord_meta, det_input_size=None):
        if not results:
            return []

        ox, oy = (coord_meta or {}).get("roi_origin", (0, 0))
        sx = float((coord_meta or {}).get("scale_x", 1.0) or 1.0)
        sy = float((coord_meta or {}).get("scale_y", 1.0) or 1.0)

        out = []
        for r in results:
            try:
                x1, y1, x2, y2 = r["bbox"]  # ← 워커 입력 좌표계(ROI/리사이즈) 기준
                X1 = int(round(x1 * sx + ox)); Y1 = int(round(y1 * sy + oy))
                X2 = int(round(x2 * sx + ox)); Y2 = int(round(y2 * sy + oy))
                nr = dict(r)
                nr["bbox"] = (X1, Y1, X2, Y2)
                nr["bbox_coord_space"] = "IMG"
                out.append(nr)
            except Exception:
                pass
        return out

    def _on_crack_worker_finished(self, payload: dict):
        results = payload.get("results") or []
        coord_meta = payload.get("coord_meta") or {}
        det_input_size = payload.get("det_input_size")
        results = self._normalize_results_to_img(results, coord_meta=coord_meta, det_input_size=det_input_size)

        self.crack_analysis_results = results
        # (필요 시) 마스크도 같은 방식으로 원본 크기로 리맵
        self._redraw_detection_view()

    from PyQt5.QtCore import QThread, Qt

    def _make_detector_input_and_meta(self):
        import cv2
        bgr = self.cached_bgr_clean  # 원본 프레임 (H,W,3)

        # (1) ROI를 잘라서 쓰는 경우
        if getattr(self, "det_roi", None):         # 예: (x,y,w,h)
            x, y, w, h = self.det_roi
            det = bgr[y:y+h, x:x+w]
            coord = {"coord_space":"ROI", "roi_origin":(x,y),
                    "roi_size":(w,h), "scale_x":1.0, "scale_y":1.0, "rot_angle":0.0}
        else:
            det = bgr
            H, W = bgr.shape[:2]
            coord = {"coord_space":"IMG", "roi_origin":(0,0),
                    "roi_size":(W,H), "scale_x":1.0, "scale_y":1.0, "rot_angle":0.0}

        # (2) 모델 입력으로 리사이즈하는 경우
        target = getattr(self, "detector_resize_to", None)  # 예:(2048,2048) 또는 (W,H)
        if target:
            tw, th = target
            H, W = det.shape[:2]
            det = cv2.resize(det, (tw, th), interpolation=cv2.INTER_LINEAR)
            coord["scale_x"] = W / float(tw)   # ← 역스케일 (det→IMG)
            coord["scale_y"] = H / float(th)

        return det, coord

    def _img_rect_to_label_rect(self, rect, *, label=None, pm=None):
        from PyQt5.QtCore import QRect
        label = label or getattr(self, "camera_view", None)
        pm = pm or getattr(self, "current_pixmap", None)
        if label is None or pm is None or pm.isNull():
            return None

        img_w, img_h = pm.width(), pm.height()
        lbl_w, lbl_h = label.width(), label.height()
        pad_factor = float(getattr(self, "fit_view_padding_factor", 1.0))

        if getattr(self, "user_zoom_locked", False):
            factor = max(1e-6, float(getattr(self, "zoom_factor", 1.0)))
            view_w_in_img = int(max(1, lbl_w / factor))
            view_h_in_img = int(max(1, lbl_h / factor))
            ox = int(max(0, min(getattr(self, "offset_x", 0), img_w - view_w_in_img)))
            oy = int(max(0, min(getattr(self, "offset_y", 0), img_h - view_h_in_img)))

            scale = min(lbl_w / view_w_in_img, lbl_h / view_h_in_img) * pad_factor
            disp_w = int(view_w_in_img * scale)
            disp_h = int(view_h_in_img * scale)
            pad_x = (lbl_w - disp_w) // 2
            pad_y = (lbl_h - disp_h) // 2

            x1, y1, x2, y2 = rect
            # 서브뷰로 이동
            x1 -= ox; x2 -= ox; y1 -= oy; y2 -= oy
            # 바깥 박스는 버리고, 교차는 클램프
            if x2 <= 0 or y2 <= 0 or x1 >= view_w_in_img or y1 >= view_h_in_img:
                return None
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(view_w_in_img, x2); y2 = min(view_h_in_img, y2)

            X1 = int(pad_x + x1 * scale); Y1 = int(pad_y + y1 * scale)
            X2 = int(pad_x + x2 * scale); Y2 = int(pad_y + y2 * scale)
            return QRect(X1, Y1, max(1, X2 - X1), max(1, Y2 - Y1))
        else:
            scale = min(lbl_w / img_w, lbl_h / img_h) * pad_factor
            disp_w = int(img_w * scale)
            disp_h = int(img_h * scale)
            pad_x = (lbl_w - disp_w) // 2
            pad_y = (lbl_h - disp_h) // 2

            x1, y1, x2, y2 = rect
            X1 = int(pad_x + x1 * scale); Y1 = int(pad_y + y1 * scale)
            X2 = int(pad_x + x2 * scale); Y2 = int(pad_y + y2 * scale)
            return QRect(X1, Y1, max(1, X2 - X1), max(1, Y2 - Y1))

    def _start_crack_pipeline(self):
        det_input, coord_meta = self._make_detector_input_and_meta()
        th = QThread(self)
        worker = _ProcessWorker(det_input, self.crack_detector,
                                neg_mask_path=self.neg_mask_path,
                                coord_meta=coord_meta)
        worker.moveToThread(th)
        th.started.connect(worker.run)
        worker.finished.connect(self._on_crack_worker_finished, Qt.QueuedConnection)
        worker.failed.connect(self._on_crack_worker_failed, Qt.QueuedConnection)
        worker.finished.connect(th.quit)
        worker.finished.connect(worker.deleteLater)
        th.finished.connect(th.deleteLater)
        th.start()


    def _on_crack_worker_failed(self, msg: str):
        print(f"[CRACK_PIPE][ERROR] {msg}")

    def _draw_crack_crop_frame(self, pm, style: str = "corners"):
        """
        pm(QPixmap)에 절제된 하이라이트 프레임을 그림.
        style: "corners" | "rounded"
        """
        from PyQt5.QtGui import QPainter, QPen, QColor
        from PyQt5.QtCore import QRect

        if pm is None or pm.isNull():
            return

        w, h = pm.width(), pm.height()
        if w < 6 or h < 6:
            return

        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)

        # 공통 색/두께 (반투명 화이트 + 부드러운 섀도 느낌)
        pen_main   = QPen(QColor(255, 255, 255, 220), 2)   # 메인: 거의 흰색 2px
        pen_shadow = QPen(QColor(0,   0,   0,   90),  4)   # 섀도: 검정 알파 4px

        # 내부 여백 1px 줘서 픽셀 경계에 딱 붙지 않게
        r = QRect(1, 1, w - 2, h - 2)

        if style == "rounded":
            # 라운드 사각형: 얇고 고급스러운 프레임
            radius = max(6, int(min(w, h) * 0.04))
            p.setPen(pen_shadow)
            p.drawRoundedRect(r, radius, radius)
            p.setPen(pen_main)
            p.drawRoundedRect(r, radius, radius)

        else:
            # 코너 브래킷: 4모서리만 표시 (가장 깔끔)
            L = max(14, int(min(w, h) * 0.10))  # 코너 길이
            x1, y1 = r.left(),  r.top()
            x2, y2 = r.right(), r.bottom()

            def draw_corners(pen):
                p.setPen(pen)
                # 좌상
                p.drawLine(x1, y1, x1 + L, y1)
                p.drawLine(x1, y1, x1,     y1 + L)
                # 우상
                p.drawLine(x2, y1, x2 - L, y1)
                p.drawLine(x2, y1, x2,     y1 + L)
                # 좌하
                p.drawLine(x1, y2, x1 + L, y2)
                p.drawLine(x1, y2, x1,     y2 - L)
                # 우하
                p.drawLine(x2, y2, x2 - L, y2)
                p.drawLine(x2, y2, x2,     y2 - L)

            # 부드러운 섀도 → 메인 순서로 그려 깊이감
            draw_corners(pen_shadow)
            draw_corners(pen_main)

        # (선택) 아주 약한 글라스 느낌 채움: 필요하면 주석 해제
        # p.fillRect(QRect(2, 2, w-4, h-4), QColor(255,255,255,18))

        p.end()

    def _show_crop_in_crack_view(self, crop_pixmap, *, length_mm: float = 0.0, crack_id=None):
        from PyQt5.QtGui import QPainter, QPen, QColor, QFont, QPixmap
        from PyQt5.QtCore import Qt

        cv = getattr(self, "crack_view", None)
        if cv is None or crop_pixmap is None or crop_pixmap.isNull():
            return

        cw, ch = cv.width(), cv.height()
        if cw <= 0 or ch <= 0:
            return

        # 길이 기반 배율: 2cm(20mm) 이하는 3.0배, 그 외 1.4배
        try:
            L_mm = float(length_mm or 0.0)
        except Exception:
            L_mm = 0.0
        scale = 3.0 if L_mm <= 20.0 else 1.4

        target_w = int(crop_pixmap.width()  * scale)
        target_h = int(crop_pixmap.height() * scale)

        # crack_view 채움 한도(여백 유지)
        MAX_FILL = 0.92
        max_w = int(cw * MAX_FILL)
        max_h = int(ch * MAX_FILL)
        if target_w > max_w or target_h > max_h:
            s = min(max_w / max(1, target_w), max_h / max(1, target_h))
            target_w = max(1, int(target_w * s))
            target_h = max(1, int(target_h * s))

        scaled = crop_pixmap.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        canvas = QPixmap(cw, ch)
        canvas.fill(QColor(0, 0, 0))
        p = QPainter(canvas)
        try:
            ix = (cw - scaled.width()) // 2
            iy = (ch - scaled.height()) // 2
            p.drawPixmap(ix, iy, scaled)

            pen = QPen(QColor(255, 255, 255)); pen.setWidth(2)
            p.setPen(pen); p.setBrush(Qt.NoBrush)
            p.drawRect(ix, iy, scaled.width() - 1, scaled.height() - 1)

            if L_mm > 0:
                f = QFont(); f.setPointSize(12); f.setBold(True); p.setFont(f)
                p.setPen(QPen(QColor(255, 255, 255)))
                label = f"{(L_mm/10.0):.1f}cm" if crack_id is None else f"ID{crack_id}: {(L_mm/10.0):.1f}cm"
                tx = ix + 4
                ty = iy - 8 if (iy - 8) >= 16 else min(ch - 6, iy + scaled.height() + 18)
                p.drawText(tx, ty, label)
        finally:
            p.end()

        cv.setScaledContents(False)
        cv.setAlignment(Qt.AlignCenter)
        cv.setPixmap(canvas)


    def _rect_from_click_or_nearest_bbox(
        self, x: int, y: int, *,
        search_radius: int = 80,
        min_size: int = 120,
        margin: int | None = None,
        margin_ratio: float = 0.06
    ):
        """
        클릭점 (x,y)을 포함하는 bbox가 있으면 그 bbox,
        없으면 search_radius 내 가장 가까운 bbox,
        그래도 없으면 min_size 정사각형을 반환. (x1,y1,x2,y2)
        반환 전에 margin(또는 margin_ratio)로 여백을 더한다.
        """
        pm = getattr(self, "current_pixmap", None)
        if pm is None or pm.isNull():
            return (0, 0, 1, 1)

        iw, ih = pm.width(), pm.height()
        results = getattr(self, "crack_analysis_results", []) or []

        chosen = None

        # 1) 클릭점 포함 bbox 중 가장 긴 크랙 우선
        containing = []
        for c in results:
            try:
                x1, y1, x2, y2 = c.get("bbox", (0, 0, 0, 0))
                if x1 < x2 and y1 < y2 and (x1 <= x <= x2) and (y1 <= y <= y2):
                    containing.append((float(c.get("length_mm", 0.0)), x1, y1, x2, y2))
            except Exception:
                pass
        if containing:
            containing.sort(reverse=True)
            _, x1, y1, x2, y2 = containing[0]
            chosen = (x1, y1, x2, y2)

        # 2) 근접 bbox
        if chosen is None:
            best = None
            best_d2 = float("inf")
            for c in results:
                try:
                    x1, y1, x2, y2 = c.get("bbox", (0, 0, 0, 0))
                    if x1 >= x2 or y1 >= y2:
                        continue
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy)
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (x1, y1, x2, y2)
                except Exception:
                    pass
            if best is not None and best_d2 <= (search_radius * search_radius):
                chosen = best

        # 3) 없으면 min_size 정사각형
        if chosen is None:
            half = max(min_size // 2, search_radius)
            x1 = max(0, x - half)
            y1 = max(0, y - half)
            x2 = min(iw - 1, x + half)
            y2 = min(ih - 1, y + half)
        else:
            x1, y1, x2, y2 = chosen

        # ── margin 적용 (작은 박스 과도 여백 방지)
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        if margin is None:
            margin_px = int(max(4, min(24, round(margin_ratio * max(w, h)))))
        else:
            margin_px = int(max(0, margin))

        x1 = max(0, x1 - margin_px)
        y1 = max(0, y1 - margin_px)
        x2 = min(iw - 1, x2 + margin_px)
        y2 = min(ih - 1, y2 + margin_px)

        if x2 <= x1: x2 = min(iw - 1, x1 + 1)
        if y2 <= y1: y2 = min(ih - 1, y1 + 1)
        return (int(x1), int(y1), int(x2), int(y2))




    def _map_widget_pos_to_image_xy(self, wpos, label, pm):
        """
        QLabel(KeepAspectRatio) 위젯 좌표 → 이미지 좌표. (성공여부, (x,y))
        """
        from PyQt5.QtCore import QRect
        lw, lh = label.width(), label.height()
        iw, ih = pm.width(), pm.height()
        if lw <= 0 or lh <= 0 or iw <= 0 or ih <= 0:
            return False, (0, 0)

        scale = min(lw / iw, lh / ih)
        rw = int(iw * scale)
        rh = int(ih * scale)
        rx = (lw - rw) // 2
        ry = (lh - rh) // 2
        render_rect = QRect(rx, ry, rw, rh)

        if not render_rect.contains(wpos):
            return False, (0, 0)

        x = int((wpos.x() - rx) / scale)
        y = int((wpos.y() - ry) / scale)
        x = max(0, min(iw - 1, x))
        y = max(0, min(ih - 1, y))
        return True, (x, y)


    def _prepare_crack_view_blank(self):
        """처음엔 아무것도 안 보이게(검은 배경, pixmap 해제)."""
        cv = getattr(self, "crack_view", None)
        if not cv:
            return
        cv.setStyleSheet("background:#000;")
        try:
            cv.clear()  # QLabel 텍스트/픽스맵 제거
        except Exception:
            pass
        self._crack_view_pm_cache = None

    def showEvent(self, ev):
        """윈도우가 처음 보여질 때 crack_view 모드 강제 활성화."""
        super(MainApp, self).showEvent(ev)
        if getattr(self, "_crack_mirror_bootstrapped", False):
            return
        try:
            print("[CRACK-MIRROR] showEvent bootstrap...", flush=True)

            # 1) 크랙뷰 오토스케일 훅 설치
            if hasattr(self, "_install_crack_view_autoscale"):
                self._install_crack_view_autoscale()

            # 2) Purity 비활성화 + crack_view 항상 보이도록
            if hasattr(self, "_enable_crack_view_mode"):
                self._enable_crack_view_mode()

            # 3) 초기 미러링/빈화면 정책
            if getattr(self, "crack_view_mirroring_enabled", False):
                pm = getattr(self, "current_pixmap", None)
                if pm is not None and not pm.isNull():
                    try:
                        self._mirror_detection_zoom_to_crack_view()
                    except Exception as e:
                        print(f"[CRACK-MIRROR] initial mirror failed: {e}", flush=True)
            else:
                # 초기에는 빈 화면(블랙)으로
                try:
                    self._prepare_crack_view_blank()
                except Exception:
                    pass

            # 4) 디버그
            cv = getattr(self, "crack_view", None)
            print("[CRACK-MIRROR] crack_view present?:", bool(cv),
                " visible?:", (cv.isVisible() if cv else None),
                " size:", (cv.size() if cv else None), flush=True)
        finally:
            self._crack_mirror_bootstrapped = True



    # Purity 패널 설치 함수 교체본: 더 이상 crack_view를 숨기지 않음.
    def _install_purity_panel_from_ui(self):
        """
        (교체본)
        - purityPanel UI를 만들더라도, crack_view를 절대 숨기지 않음
        - 기본 스타일만 얹고, Panel은 기본적으로 hidden 상태 유지
        - purity 기능 자체는 비활성화 플래그 유지
        """
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget

        target = getattr(self, "crack_view", None)
        if target is None:
            print("[PURITY] crack_view not found (skip panel install)")
            self.purity_enabled = False
            return

        parent = target.parentWidget()
        geom = target.geometry()

        # 이미 만들어져 있다면 재사용
        if hasattr(self, "purityPanel") and self.purityPanel:
            try:
                self.purityPanel.hide()
            except Exception:
                pass
        else:
            self.purityPanel = QWidget(parent)
            self.purityPanel.setGeometry(geom)
            self.purityPanel.setAttribute(Qt.WA_StyledBackground, True)
            self.purityPanel.setStyleSheet("background:#111; border-radius:8px;")
            v = QVBoxLayout(self.purityPanel)
            v.setContentsMargins(8, 8, 8, 8)
            v.setSpacing(8)

            self.lbl_purity_title = QLabel("Carrier Purity Score", self.purityPanel)
            self.lbl_purity_title.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.lbl_purity_title.setStyleSheet("color:#ddd; font-weight:700;")
            self.lbl_purity_image = QLabel(self.purityPanel)
            self.lbl_purity_image.setAlignment(Qt.AlignCenter)
            self.lbl_purity_image.setMinimumHeight(220)
            self.lbl_purity_image.setStyleSheet("background:#000; border-radius:6px;")
            self.pbar_purity = QProgressBar(self.purityPanel)
            self.pbar_purity.setRange(0, 100)
            self.pbar_purity.setTextVisible(True)
            self.pbar_purity.setFormat("%p%")

            v.addWidget(self.lbl_purity_title, 0)
            v.addWidget(self.lbl_purity_image, 1)
            v.addWidget(self.pbar_purity, 0)

        # ✅ 핵심: 더 이상 crack_view를 숨기지 않는다.
        # target.hide()  # ← 제거

        # 기본은 숨김. 필요시 관리자가 임시로 띄워볼 수는 있게.
        try:
            self.purityPanel.hide()
        except Exception:
            pass

        # purity 기능 완전 비활성화
        self.purity_enabled = False
        print("[PURITY] panel installed (hidden). purity_enabled=False. crack_view stays visible.", flush=True)

    # ===============================================================================================

    def _ensure_crack_view_visible(self):
        """Purity 패널은 숨기고, crack_view는 보이도록 보장 + Detection 페이지로 고정."""
        try:
            for name in ("purityPanel", "lbl_purity_title", "lbl_purity_image", "pbar_purity"):
                w = getattr(self, name, None)
                if w:
                    w.hide()
        except Exception:
            pass

        try:
            if getattr(self, "crack_view", None):
                self.crack_view.show()
                self.crack_view.raise_()
        except Exception:
            pass

        # 스택도 감춰질 수 있으니 Detection 페이지로 강제 전환
        sw = getattr(self, "stackedWidget", None)
        pg = getattr(self, "page_detection", None)
        if sw and pg:
            try:
                sw.setCurrentWidget(pg)
            except Exception:
                pass


    # ==== [ADD] 크랙뷰 자동 스케일 설치 ====
    def _install_crack_view_autoscale(self):
        """
        crack_view가 리사이즈될 때 마지막 표시한 pixmap을
        비율 유지로 다시 채우도록 후킹합니다.
        """
        cv = getattr(self, "crack_view", None)
        if not cv or getattr(self, "_crack_view_autoscale_installed", False):
            return

        self._crack_view_pm_cache = getattr(self, "_crack_view_pm_cache", None)
        old_resize = getattr(cv, "resizeEvent", None)

        def _cv_resized(ev):
            try:
                pm = getattr(self, "_crack_view_pm_cache", None)
                if pm and not pm.isNull():
                    # ✅ 리사이즈 시에도 상·하 여백 유지
                    self._set_crack_view_pixmap_with_vpad(pm)
            finally:
                if callable(old_resize):
                    old_resize(ev)

        cv.resizeEvent = _cv_resized
        self._crack_view_autoscale_installed = True


    # ==== [REPLACE] 크랙뷰 이미지 세터(크기 0 가드 + 캐시) ====
    def _set_crack_view_pm(self, pm):
        """Crack view에 pm을 표시(상·하 여백 포함). 크기가 0이면 다음 틱에 재시도."""
        from PyQt5.QtCore import QTimer
        cv = getattr(self, "crack_view", None)
        if not cv or pm is None or (hasattr(pm, "isNull") and pm.isNull()):
            return

        self._ensure_crack_view_visible()
        self._crack_view_pm_cache = pm

        # 크기가 아직 0이면 다음 이벤트 루프로 미룸
        if cv.width() <= 1 or cv.height() <= 1:
            QTimer.singleShot(0, lambda: self._set_crack_view_pm(pm))
            return

        # ✅ 여백 포함 스케일링으로 일원화
        self._set_crack_view_pixmap_with_vpad(pm)
        cv.show(); cv.raise_()



    # ==== [ADD] 부팅 직후 강제 표시(옵션: 초기 최소크기 보장) ====
    def _enable_crack_view_mode(self):
        """Purity 관련 위젯 숨기고 crack_view를 항상 보이게 강제."""
        # Purity 패널/위젯 숨김
        for name in ("purityPanel", "lbl_purity_title", "lbl_purity_image", "pbar_purity"):
            w = getattr(self, name, None)
            if w:
                w.hide()
        # 크랙뷰 표시 + 최소 크기 보장
        cv = getattr(self, "crack_view", None)
        if cv:
            if cv.minimumWidth() < 80 or cv.minimumHeight() < 60:
                cv.setMinimumSize(160, 120)
            cv.show(); cv.raise_()
        # 점수 로직 완전 비활성
        self.purity_enabled = False


    def _mirror_detection_zoom_to_crack_view(self):
        """현재 detection view 확대/이동 상태를 크랙뷰에도 동일 크롭으로 표시."""
        pm = getattr(self, "current_pixmap", None)
        if pm is None or pm.isNull():
            return
        try:
            sub = self._apply_zoom_to_pixmap_for_camera_view(pm)  # 이미 존재하는 함수 재활용
        except Exception:
            # 방어: 문제가 있으면 원본을 그대로
            sub = pm
        self._set_crack_view_pm(sub)

    # -------------------- 기존 메서드 교체본 --------------------


    def _apply_zoom_and_pan(self, factor, ox, oy, *, label=None):
        """줌/패닝을 상태와 ZoomManager(슬라이더)에 동기화."""
        label = label or getattr(self, "camera_view", None)
        self.user_zoom_locked = True
        self.pause_display = True

        self.zoom_factor = float(max(factor, getattr(self, "click_zoom_factor_min", 1.0)))
        self.offset_x = int(max(0, ox))
        self.offset_y = int(max(0, oy))

        zm = getattr(self, "zoom_manager", None)
        if zm and hasattr(zm, "set_current_zoom_factor_externally"):
            if hasattr(zm, "blockSignals"):
                zm.blockSignals(True)
            try:
                if hasattr(zm, "set_min_max_zoom"):
                    try:
                        zm.set_min_max_zoom(max(1.6, getattr(self, "click_zoom_factor_min", 1.6)), 5.0)
                    except Exception:
                        pass
                try:
                    zm.set_current_zoom_factor_externally(self.zoom_factor)
                except TypeError:
                    zm.set_current_zoom_factor_externally(self.zoom_factor, update_slider=True)
            finally:
                if hasattr(zm, "blockSignals"):
                    zm.blockSignals(False)

        # ⬇️ Crack View 미러링 (기본 OFF)
        if getattr(self, "crack_view_mirroring_enabled", False):
            try:
                self._mirror_detection_zoom_to_crack_view()
            except Exception:
                pass


    def _widget_pos_to_image_xy(self, label, pos, pm):
        """QLabel 내부 좌표(pos)를 픽스맵 이미지 좌표(ix,iy)로 변환."""
        if label is None or pm is None or pm.isNull():
            return None
        w, h = label.width(), label.height()
        img_w, img_h = pm.width(), pm.height()
        scale = min(w / img_w, h / img_h)
        drawn_w = int(img_w * scale)
        drawn_h = int(img_h * scale)
        off_x = (w - drawn_w) // 2
        off_y = (h - drawn_h) // 2
        ix = int((pos.x() - off_x) / scale)
        iy = int((pos.y() - off_y) / scale)
        if ix < 0 or iy < 0 or ix >= img_w or iy >= img_h:
            return None
        return ix, iy


    # =====================================================================
    # ===================[ END OF PASTE INTO MainApp ]=====================

    def _make_ocr_preview_image(self, bgr):
        if bgr is None:
            return None
        import cv2
        # 모델 전처리와 100% 동일하진 않지만, 유사 톤/대비를 맞춘 경량 버전
        try:
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            g = clahe.apply(g)
            # 약한 샤픈
            g = cv2.GaussianBlur(g, (0,0), 1.0)
            sharp = cv2.addWeighted(g, 1.7, g, -0.7, 0)
            return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
        except Exception:
            return bgr


#############################################################################################################################################
    def _on_trocr_dialog_rejected(self):
        """OCR 팝업 X/Cancel → Start pending이면 Start Process로 복구."""
        try:
            if getattr(self, "_start_pending", False):
                self._cancel_pending_start()
        except Exception as e:
            print(f"[POPUP] rejected handler warn: {e}")

    from PyQt5.QtCore import QEvent

    def _set_ocr_popup_ok_enabled(self, enabled: bool):
        """OCR 팝업의 OK 버튼(여러 구현)을 enabled/disabled로 통일 제어."""
        en = bool(enabled)
        try:
            # 1) 이 프로젝트의 커스텀 OK 버튼(Validation 팝업)
            b = getattr(self, "dialog_close_checkbox_2", None)
            if b is not None and hasattr(b, "setEnabled"):
                b.setEnabled(en)
        except Exception:
            pass

        dlg = getattr(self, "trocr_result_container_dialog", None)
        if dlg is None:
            return

        try:
            from PyQt5.QtWidgets import QDialogButtonBox, QPushButton

            bb = dlg.findChild(QDialogButtonBox)
            if bb is not None:
                ok_btn = bb.button(QDialogButtonBox.Ok)
                if ok_btn is not None:
                    ok_btn.setEnabled(en)

            # 2) 이름 기반 fallback(혹시 UI가 다른 버전일 때)
            for name in ("btn_ok", "btn_confirm", "btn_apply", "okButton", "pushButton_ok"):
                ok_btn = dlg.findChild(QPushButton, name)
                if ok_btn is not None:
                    ok_btn.setEnabled(en)
        except Exception:
            pass

    def _on_trocr_dialog_finished(self, *args, **kwargs):
        T = getattr(self, "_ocr_timer_waiting_ok", None)
        if T:
            self._ocr_timer_waiting_ok = None
            try:
                wait_ms = T.resume("ui/wait_ok")
                if wait_ms > 0:
                    T.ext("ui/wait_ok", wait_ms)
                T.lap("ui-state/popup_finished")  # cancel/close
                T.end()
            except Exception:
                pass

        # 팝업이 어떤 이유로든 닫히면 Processing → Start 복구
        if getattr(self, "_start_pending", False):
            self._cancel_pending_start()


    def _get_unreadable_thresholds(self):
        """
        Admin(QSettings)에서 임계치 로드. 없으면 안전 기본값.
        (현장 튜닝 반영: ink_min=0.05 권장)
        """
        s = getattr(self, "settings", None)
        getf = (lambda k, v: s.value(k, v, type=float)) if s else (lambda k, v: v)
        geti = (lambda k, v: s.value(k, v, type=int))   if s else (lambda k, v: v)
        getb = (lambda k, v: s.value(k, v, type=bool))  if s else (lambda k, v: v)

        th = {
            "conf_mask_avg_th":  float(getf("ocr/conf_mask_avg_th", 0.98) or 0.98),
            "conf_mask_char_th": float(getf("ocr/conf_mask_char_th", 0.98) or 0.98),
            "lap_var_min":       float(getf("ocr/blur_lap_var_min", 30.0) or 30.0),
            "contrast_min":      float(getf("ocr/contrast_min", 0.06) or 0.06),
            "edge_density_min":  float(getf("ocr/edge_density_min", 0.004) or 0.004),
            "ink_min":           float(getf("ocr/ink_min", 0.05) or 0.05),   # ← 0.01 → 0.05
            "ink_max":           float(getf("ocr/ink_max", 0.45) or 0.45),

            # 히스토그램 보조
            "hist_peak_sep_min":     float(getf("ocr/hist_peak_sep_min", 10.0) or 10.0),
            "hist_valley_ratio_max": float(getf("ocr/hist_valley_ratio_max", 0.95) or 0.95),

            # OCR 신뢰도
            "ocr_quality_min":   float(getf("ocr/quality_min", 0.30) or 0.30),
            "char_conf_min":     float(getf("ocr/char_conf_min", 0.55) or 0.55),
            "avg_conf_min":      float(getf("ocr/avg_conf_min", 0.65) or 0.65),

            # 전역 실패 개수 게이트
            "fail_count_to_mask":   int(geti("ocr/fail_count_to_mask", 3) or 3),

            # 패치 스케일(전역 대비 완화)
            "patch_char_count":      int(geti("ocr/patch_char_count", 11) or 11),
            "patch_scale_lap":       float(getf("ocr/patch_scale_lap",  0.45) or 0.45),
            "patch_scale_cont":      float(getf("ocr/patch_scale_cont", 0.25) or 0.25),
            "patch_scale_edge":      float(getf("ocr/patch_scale_edge", 0.35) or 0.35),
            "patch_fail_to_mask":    int(geti("ocr/patch_fail_to_mask", 2) or 2),
            "patch_fail_ratio_to_mask": float(getf("ocr/patch_fail_ratio_to_mask", 0.35) or 0.35),

            # 강한 불가독 컷
            "strong_lap":        float(getf("ocr/strong_lap", 12.0) or 12.0),
            "strong_edge":       float(getf("ocr/strong_edge", 0.0015) or 0.0015),
            "strong_contrast":   float(getf("ocr/strong_contrast", 0.05) or 0.05),

            "force_mask_when_unreadable": bool(getb("ocr/force_mask_when_unreadable", True) if s else True),
        }

        # 하한 교정
        if th["lap_var_min"] < 5.0: th["lap_var_min"] = 20.0
        if th["contrast_min"] < 0.02: th["contrast_min"] = 0.06
        if th["edge_density_min"] < 0.001: th["edge_density_min"] = 0.003  # 약간 완화 하한
        if th["ink_min"] < 0.02: th["ink_min"] = 0.05
        if th["fail_count_to_mask"] < 2: th["fail_count_to_mask"] = 2
        if th["patch_fail_to_mask"] < 1: th["patch_fail_to_mask"] = 1
        return th


    def _assess_roi_quality_global(self, roi_bgr):
        """
        전역 품질지표: lap_var, contrast, edge_density, ink_ratio, 히스토그램 양봉
        개선:
        - 배경 평탄화(가우시안 대역제거) + CLAHE 후 평가
        - 엣지밀도: 원본/반전 둘 다 평가 후 최대값 사용
        - Canny가 너무 약할 때 Sobel 기반 fallback
        """
        import numpy as np, cv2
        M = {"lap_var":0.0, "contrast":0.0, "edge_density":0.0, "ink_ratio":0.0,
            "hist_peak_sep":0.0, "hist_valley_ratio":1.0}
        if roi_bgr is None:
            return M
        try:
            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        except Exception:
            return M

        h, w = gray.shape[:2]
        if h < 8 or w < 8:
            return M

        # --- 배경 평탄화 → CLAHE ---
        try:
            bg = cv2.GaussianBlur(gray, (0,0), 11)
            flat = cv2.normalize(cv2.subtract(gray, bg), None, 0, 255, cv2.NORM_MINMAX)
            flat = flat.astype('uint8')
        except Exception:
            flat = gray
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            g_for_eval = clahe.apply(flat)
        except Exception:
            g_for_eval = flat

        # --- LapVar / Contrast ---
        try:
            g = cv2.GaussianBlur(g_for_eval, (3,3), 0)
            M["lap_var"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
        except Exception:
            pass
        try:
            M["contrast"] = float(g_for_eval.std() / 255.0)
        except Exception:
            pass

        # --- Edge density (원본/반전 최대) + Sobel fallback ---
        try:
            def _edge_density(img_u8):
                e1 = cv2.Canny(img_u8, 80, 200, L2gradient=True)
                e2 = cv2.Canny(255 - img_u8, 80, 200, L2gradient=True)
                d = max(float((e1 > 0).sum())/e1.size, float((e2 > 0).sum())/e2.size)
                if d < 1e-6:
                    # Sobel fallback
                    sx = cv2.Sobel(img_u8, cv2.CV_32F, 1, 0, ksize=3)
                    sy = cv2.Sobel(img_u8, cv2.CV_32F, 0, 1, ksize=3)
                    mag = cv2.magnitude(sx, sy)
                    thr = float(np.percentile(mag, 70.0))
                    if thr <= 0: thr = float(mag.mean() + 0.5*mag.std())
                    d = float((mag > thr).sum() / max(1, mag.size))
                return d
            M["edge_density"] = _edge_density(g_for_eval)
        except Exception:
            pass

        # --- Ink ratio (Otsu) ---
        try:
            _, bin_img = cv2.threshold(g_for_eval, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            black_ratio = float((bin_img == 0).sum() / bin_img.size)
            white_ratio = 1.0 - black_ratio
            M["ink_ratio"] = min(black_ratio, white_ratio)
        except Exception:
            pass

        # --- Histogram two-peak metrics ---
        try:
            hist, _ = np.histogram(g_for_eval, bins=256, range=(0,255))
            peak_idx = hist.argsort()[-2:][::-1]  # 상위 두 피크
            p0, p1 = int(peak_idx[0]), int(peak_idx[1])
            M["hist_peak_sep"] = abs(p0 - p1)
            low, high = min(p0, p1), max(p0, p1)
            valley = hist[low:high+1].min() if high>low else hist[low]
            peak_mean = (hist[p0] + hist[p1]) / 2.0
            M["hist_valley_ratio"] = float(valley / max(1.0, peak_mean))
        except Exception:
            pass

        return M

    def _soft_char_mask(self, serial_text: str, char_probs_10, th: float = 0.30) -> str:
        ...
        slots = list(serial_text.replace("-", ""))[:11]
        slots = (slots + ["X"] * 11)[:11]
        slots[0] = "N"

        if not isinstance(char_probs_10, (list, tuple)) or len(char_probs_10) == 0:
            return self._mask_serial_strict_BT1(self._format_from_slots_11(slots))

        # 🔹 기존 B/T 문자 백업
        orig_bt = slots[7] if len(slots) > 7 else "T"

        for i, p in enumerate(char_probs_10[:10], start=1):
            try:
                c = float(p)
            except Exception:
                continue

            # 🔸 B/T 슬롯(슬롯 index 7)은 soft mask에서 건드리지 않음
            if i == 7:
                continue

            if c < th:
                slots[i] = "X"

        # 🔹 B/T는 원래 문자가 B/T였으면 그대로 복원
        if orig_bt in ("B", "T"):
            slots[7] = orig_bt

        return self._mask_serial_strict_BT1(self._format_from_slots_11(slots))


    def _should_mask_as_unreadable(self, roi_bgr, quality_info=None, display_text=None, char_confs=None):
        """
        전역/패치 품질 + OCR 신뢰도를 결합해 '읽기불가(전체 X)' 여부 판정(안전/완화 버전).
        - EPS 비교로 경계값 오검 방지
        - q-score는 '경계상황 + conf도 약함'일 때만 보조로 작동
        - presence guard: lap/edge가 충분하면 q-score로 전체 X로 올리지 않음
        반환: (unreadable: bool, detail: dict)
        """
        import math

        EPS = 1e-6

        def _f(v, lo=None, hi=None, default=0.0):
            try:
                x = float(v)
            except Exception:
                x = default
            if math.isnan(x) or math.isinf(x):
                x = default
            if lo is not None and x < lo: x = lo
            if hi is not None and x > hi: x = hi
            return x

        def _in(v, lo, hi):
            return (v is not None) and (lo <= v <= hi)

        th = self._get_unreadable_thresholds() if hasattr(self, "_get_unreadable_thresholds") else {}

        # --- thresholds ---
        lap_min      = _f(th.get("lap_var_min", 30.0),  1.0,  1e6, 30.0)
        contrast_min = _f(th.get("contrast_min", 0.06), 0.0,  1.0,  0.06)
        edge_min     = _f(th.get("edge_density_min", 0.004), 0.0, 1.0, 0.004)
        ink_min      = _f(th.get("ink_min", 0.05), 0.0, 1.0, 0.05)
        ink_max      = _f(th.get("ink_max", 0.45), 0.0, 1.0, 0.45)

        strong_lap   = _f(th.get("strong_lap", 12.0),  0.0, 1e6, 12.0)
        strong_edge  = _f(th.get("strong_edge", 0.0015),0.0, 1.0,  0.0015)
        strong_con   = _f(th.get("strong_contrast", 0.05),0.0, 1.0, 0.05)

        patch_char_count = int(_f(th.get("patch_char_count", 11), 1, 64, 11))
        patch_char_count = max(6, min(11, patch_char_count))
        scale_lap   = _f(th.get("patch_scale_lap",  0.45), 0.1, 5.0, 0.45)
        scale_cont  = _f(th.get("patch_scale_cont", 0.25), 0.05, 5.0, 0.25)
        scale_edge  = _f(th.get("patch_scale_edge", 0.35), 0.05, 5.0, 0.35)

        patch_fail_to_mask       = int(_f(th.get("patch_fail_to_mask", 2), 1, 64, 2))
        patch_fail_ratio_to_mask = _f(th.get("patch_fail_ratio_to_mask", 0.35), 0.0, 1.0, 0.35)

        fail_count_to_mask = int(_f(th.get("fail_count_to_mask", 3), 1, 10, 3))
        force_mask_when_unreadable = bool(th.get("force_mask_when_unreadable", True))

        char_conf_min   = _f(th.get("char_conf_min", 0.55),   0.0, 1.0, 0.55)
        avg_conf_min    = _f(th.get("avg_conf_min", 0.65),    0.0, 1.0, 0.65)

        # --- roi guard ---
        if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
            detail = {"reason": "no_roi_image", "global": {}, "patches": [], "q": None, "conf": []}
            return True, detail

        # --- global metrics ---
        G = self._assess_roi_quality_global(roi_bgr) if hasattr(self, "_assess_roi_quality_global") else {}
        g_lap   = _f(G.get("lap_var", 0.0), 0.0, 1e9, 0.0)
        g_cont  = _f(G.get("contrast", 0.0), 0.0, 1.0, 0.0)
        g_edge  = _f(G.get("edge_density", 0.0), 0.0, 1.0, 0.0)
        g_ink   = _f(G.get("ink_ratio", 0.0), 0.0, 1.0, 0.0)
        g_psep  = _f(G.get("hist_peak_sep", 0.0), 0.0, 255.0, 0.0)
        g_vrat  = _f(G.get("hist_valley_ratio", 1.0), 0.0, 10.0, 1.0)

        # EPS 비교(동등값은 통과)
        fail_lap  = ((g_lap  + EPS) < lap_min)
        fail_cont = ((g_cont + EPS) < contrast_min)
        fail_edge = ((g_edge + EPS) < edge_min)
        fail_ink  = not _in(g_ink, ink_min, ink_max)

        fail_hist_sep = (g_psep < _f(th.get("hist_peak_sep_min", 10.0), 0.0, 255.0, 10.0))
        fail_hist_val = (g_vrat > _f(th.get("hist_valley_ratio_max", 0.95), 0.0, 10.0, 0.95))
        hist_advisory_skip = (g_cont >= contrast_min * 0.90) and (g_edge >= edge_min * 1.50)
        hist_penalty = 0 if hist_advisory_skip else (int(fail_hist_sep) + int(fail_hist_val))

        base_fails = int(fail_lap) + int(fail_cont) + int(fail_edge) + int(fail_ink)
        fails = base_fails + hist_penalty

        # 강불가독 즉시 마스킹
        strong_bad = (g_lap < strong_lap) and (g_edge < strong_edge) and (g_cont < strong_con)
        if strong_bad and force_mask_when_unreadable:
            detail = {
                "reason": "strong_unreadable",
                "global": {"lap_var": g_lap, "contrast": g_cont, "edge_density": g_edge, "ink_ratio": g_ink,
                        "hist_peak_sep": g_psep, "hist_valley_ratio": g_vrat},
                "patches": [], "q": None, "conf": [],
                "global_fails": base_fails, "hist_penalty": hist_penalty, "strong": True
            }
            return True, detail

        # --- patch metrics ---
        char_slots = max(6, min(11, patch_char_count))
        P = self._assess_roi_quality_patches(roi_bgr, char_count=char_slots) if hasattr(self, "_assess_roi_quality_patches") else []
        if not isinstance(P, list): P = []

        patch_fails = 0
        min_patch_lap = float("inf")
        min_patch_con = float("inf")
        min_patch_edge = float("inf")

        lap_min_p  = lap_min      * scale_lap
        cont_min_p = contrast_min * scale_cont
        edge_min_p = edge_min     * scale_edge

        for m in P:
            pl = _f(m.get("lap_var", 0.0), 0.0, 1e9, 0.0)
            pc = _f(m.get("contrast", 0.0), 0.0, 1.0, 0.0)
            pe = _f(m.get("edge_density", 0.0), 0.0, 1.0, 0.0)
            pi = _f(m.get("ink_ratio", 0.0), 0.0, 1.0, 0.0)

            min_patch_lap  = min(min_patch_lap,  pl)
            min_patch_con  = min(min_patch_con,  pc)
            min_patch_edge = min(min_patch_edge, pe)

            bad = ((pl + EPS) < lap_min_p) or ((pc + EPS) < cont_min_p) or ((pe + EPS) < edge_min_p) or (not _in(pi, ink_min, ink_max))
            if bad:
                patch_fails += 1

        if math.isinf(min_patch_lap):
            min_patch_lap = min_patch_con = min_patch_edge = 0.0

        if len(P) > 0:
            need_by_ratio = math.ceil(patch_fail_ratio_to_mask * len(P))
            need_by_count = patch_fail_to_mask
            need_fail_num = max(need_by_ratio, need_by_count)
            if (g_cont >= contrast_min) and (g_edge >= edge_min * 2.0):
                need_fail_num = max(need_fail_num + 2, math.ceil(0.5 * len(P)))
            patch_unreadable = (patch_fails >= need_fail_num)
        else:
            need_fail_num = None
            patch_unreadable = False

        # --- OCR 품질/신뢰도 ---
        q = None
        try:
            q_raw = quality_info.get("score") if isinstance(quality_info, dict) else None
            if q_raw is not None:
                q = _f(q_raw)
                if 1.0 < q <= 100.0: q /= 100.0
                q = _f(q, 0.0, 1.0, None)
        except Exception:
            q = None

        confs = []
        if isinstance(char_confs, (list, tuple)):
            for c in char_confs:
                if c is None: continue
                confs.append(_f(c, 0.0, 1.0, 0.0))
        conf_min_ok = (len(confs) == 0) or (min(confs) >= char_conf_min)
        conf_avg    = (sum(confs) / len(confs)) if confs else None
        conf_avg_ok = (conf_avg is None) or (conf_avg >= avg_conf_min)

        # --- 강양호 즉시 통과 ---
        strong_good = (
            (g_lap >= lap_min * 1.5) and
            (g_cont >= contrast_min * 1.2) and
            (g_edge >= edge_min * 1.5) and
            (confs and (min(confs) >= max(0.60, char_conf_min)) and (conf_avg is not None and conf_avg >= max(0.80, avg_conf_min)))
        )
        if strong_good and not patch_unreadable:
            detail = {
                "reason": "strong_good_bypass",
                "global": {"lap_var": g_lap, "contrast": g_cont, "edge_density": g_edge, "ink_ratio": g_ink,
                        "hist_peak_sep": g_psep, "hist_valley_ratio": g_vrat},
                "patches": P, "q": q, "conf": confs,
                "patch_fails": patch_fails, "patch_need_fail_num": need_fail_num,
                "global_fails": base_fails, "hist_penalty": hist_penalty, "strong": False
            }
            return False, detail

        # 경계선에서만 OCR 보조. 단, presence guard가 강하면 보조 적용 금지.
        presence_guard = (g_edge >= edge_min * 1.25) and (g_lap >= lap_min * 0.90)
        # if not unreadable:
        #     borderline_global = (fails == max(1, fail_count_to_mask - 1))
        #     borderline_patch  = (len(P) > 0 and patch_fails >= max(1, (need_fail_num or 1) - 1))
        #     if (not conf_min_ok) or (not conf_avg_ok):
        #         # conf가 약하면 보수적으로 전체 X
        #         unreadable = True
        #         reason = "low_conf"
        #     elif (q is not None) and (q < ocr_quality_min) and (borderline_global or borderline_patch) and (not presence_guard):
        #         # q가 낮고 경계인데, lap/edge가 충분히 좋지 않을 때만 마스킹
        #         unreadable = True
        #         reason = "low_q_borderline"
        # --- 최종 판정 (품질 기준으로만 결정) ---
        unreadable = False
        reason = None
        if patch_unreadable:
            unreadable = True
            reason = "patch_unreadable"
        elif fails >= fail_count_to_mask:
            unreadable = True
            reason = "global_fails"

        # OCR 신뢰도(conf, q)는 여기서는 full X 트리거로 사용하지 않는다.
        # → conf는 strong_good(강양호 통과) 쪽에서만 사용하고,
        #   허상 방지는 _phantom_guard에서 별도로 처리.

        # --- 로그 & 상세 ---
        conf_min_str = f"{min(confs):.3f}" if confs else "NA"
        conf_avg_str = f"{conf_avg:.3f}" if (conf_avg is not None) else "NA"
        q_str        = f"{q:.3f}" if (q is not None) else "NA"

        print((
            "[UNREADABLE] "
            f"G(lap={g_lap:.1f},cont={g_cont:.3f},edge={g_edge:.4f},ink={g_ink:.3f},"
            f"peak_sep={g_psep:.1f},valley={g_vrat:.2f}) "
            f"fails={fails}(base={base_fails}+hist{'' if hist_penalty==0 else f'={hist_penalty}'}) | "
            f"P(minLap={min_patch_lap:.1f},minCon={min_patch_con:.3f},minEdge={min_patch_edge:.4f},"
            f"patchFails={patch_fails}/{len(P)}"
            f"{'' if need_fail_num is None else f',need>={need_fail_num}'}"
            f",scale(lap={scale_lap:.2f},cont={scale_cont:.2f},edge={scale_edge:.2f})) | "
            f"q={q_str} confMin={conf_min_str} confAvg={conf_avg_str} "
            f" strongBad={bool(strong_bad)} strongGood={bool(strong_good)} -> {unreadable}"
        ), flush=True)

        detail = {
            "reason": reason or ("ok" if not unreadable else "masked"),
            "global": {"lap_var": g_lap, "contrast": g_cont, "edge_density": g_edge, "ink_ratio": g_ink,
                    "hist_peak_sep": g_psep, "hist_valley_ratio": g_vrat},
            "patches": P,
            "q": q,
            "conf": confs,
            "patch_fails": patch_fails,
            "patch_need_fail_num": need_fail_num,
            "patch_ratio_threshold": patch_fail_ratio_to_mask,
            "global_fails": base_fails,
            "hist_penalty": hist_penalty,
            "strong": strong_bad,
            "presence_guard": presence_guard,
        }
        return unreadable, detail



    # =========================
    # Slot/Mask helpers
    # =========================
    def _mask_all_slots(self) -> str:
        """내부 표준(15자, BT 1글자): N-XXXX-XX-X-XXX"""
        return "N-XXXX-XX-X-XXX"

    @staticmethod
    def _normalize_serial_bt_one(code: str) -> str:
        """OCR 문자열을 틀에 맞춰 정렬: N-YYYY-MM-(B/T)-NNN (월 01~12 아니면 XX)"""
        s = (code or "").strip().upper()
        digits = [ch for ch in s if ch.isdigit()]
        bt_char = next((ch for ch in s if ch in ("B", "T")), "X")
        yyyy = "".join(digits[0:4]).ljust(4, "X")
        mm   = "".join(digits[4:6]).ljust(2, "X")
        nnn  = "".join(digits[6:9]).ljust(3, "X")
        out  = f"N-{yyyy}-{mm}-{bt_char}-{nnn}"
        mmv  = out[7:9]
        if not (mmv.isdigit() and 1 <= int(mmv) <= 12):
            out = out[:7] + "XX" + out[9:]
        return out

    @staticmethod
    def _format_from_slots_11(slots_chars):
        """
        11슬롯 [N, Y1,Y2,Y3,Y4, M1,M2, BT, N1,N2,N3] -> 'N-YYYY-MM-B/T-NNN'
        잘못된 위치는 'X' 처리, 월은 01~12만 허용.
        """
        def _dig(ch): return ch if ch and ch.isdigit() else "X"
        buf = (list(slots_chars) + ["X"] * 11)[:11]
        Y   = [_dig(buf[1]), _dig(buf[2]), _dig(buf[3]), _dig(buf[4])]
        M   = [_dig(buf[5]), _dig(buf[6])]
        BT  = buf[7] if buf[7] in ("B", "T") else "X"
        N3  = [_dig(buf[8]), _dig(buf[9]), _dig(buf[10])]
        out = f"N-{''.join(Y)}-{''.join(M)}-{BT}-{''.join(N3)}"
        mm  = out[7:9]
        if not (mm.isdigit() and 1 <= int(mm) <= 12):
            out = out[:7] + "XX" + out[9:]
        return out

    def _mask_serial_strict_BT1(self, code: str) -> str:
        """
        위치 단위 검증/마스킹. 항상 'N-XXXX-XX-X-XXX' 반환.
        (월 범위 01~12, BT 자리 강제 1글자)
        """
        s = (code or "").strip().upper()
        out = list("N-XXXX-XX-X-XXX")  # 길이 15

        def put(i, ch):
            if 0 <= i < len(out):
                out[i] = ch

        # 하이픈 고정 위치: 1, 6, 9, 11
        put(1, '-'); put(6, '-'); put(9, '-'); put(11, '-')

        # 연도 YYYY: 2..5
        for i in range(2, 6):
            if len(s) > i and s[i].isdigit():
                put(i, s[i])

        # 월 MM: 7..8
        for i in range(7, 9):
            if len(s) > i and s[i].isdigit():
                put(i, s[i])

        # BT: 10
        if len(s) > 10 and s[10] in ('B', 'T'):
            put(10, s[10])

        # NNN: 12..14
        for i in (12, 13, 14):
            if len(s) > i and s[i].isdigit():
                put(i, s[i])

        out = "".join(out)

        # 월 범위 보정
        mm = out[7:9]
        if not (mm.isdigit() and 1 <= int(mm) <= 12):
            out = out[:7] + "XX" + out[9:]
        return out

    # =========================
    # Quality thresholds & metrics
    # =========================



    def _split_roi_into_char_patches(self, gray, char_count=11, gutter_px=0):
        """ROI를 11슬롯(균등)으로 분할."""
        patches = []
        if gray is None: return patches
        h, w = gray.shape[:2]
        if w < char_count: return patches
        cw = w // char_count
        for i in range(char_count):
            x0 = i * cw + (gutter_px // 2)
            x1 = min((i+1) * cw - (gutter_px - gutter_px // 2), w)
            if x1 > x0:
                patches.append(gray[:, x0:x1])
        return patches

    def _assess_roi_quality_patches(self, roi_bgr, char_count=11):
        """
        패치별 지표(lap/cont/edge/ink) 리스트 반환.
        - 중앙 세로 밴드(20~80%)만 사용
        - CLAHE 후 계산(평가 전용)
        - Canny(40/120) + Sobel fallback(상위 70% 백분위 임계)
        """
        import numpy as np, cv2
        R = []
        if roi_bgr is None:
            return R
        try:
            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        except Exception:
            return R

        h, w = gray.shape[:2]
        y0, y1 = int(h*0.20), int(h*0.80)
        if y1 <= y0: y0, y1 = 0, h

        patches = self._split_roi_into_char_patches(gray, char_count=char_count, gutter_px=0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

        for p in patches:
            try:
                band = p[y0:y1, :]
                if band.size == 0:
                    raise ValueError("empty band")
                ge = clahe.apply(band)              # eval 전용
                g  = cv2.GaussianBlur(ge, (3, 3), 0)

                lap_var  = float(cv2.Laplacian(g, cv2.CV_64F).var())
                contrast = float(ge.std() / 255.0)

                edges = cv2.Canny(g, 40, 120, L2gradient=True)
                edge_density = float((edges > 0).sum() / max(1, edges.size))

                if edge_density < 1e-6:
                    sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
                    sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
                    mag = cv2.magnitude(sx, sy)
                    thr = float(np.percentile(mag, 70.0))  # 상위 70% 임계
                    if thr <= 0:
                        thr = float(mag.mean() + 0.5*mag.std())
                    edge_density = float((mag > thr).sum() / max(1, mag.size))

                _, b = cv2.threshold(ge, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                br = float((b == 0).sum() / max(1, b.size))
                ink_ratio = min(br, 1.0 - br)

            except Exception:
                lap_var = contrast = edge_density = ink_ratio = 0.0

            R.append({
                "lap_var": lap_var,
                "contrast": contrast,
                "edge_density": edge_density,
                "ink_ratio": ink_ratio
            })
        return R

    # =========================
    # Phantom guard
    # =========================
    def _phantom_guard(self, display_text, roi_metrics, char_confs):
        """
        매우 저품질 + 낮은 conf인데 긴 숫자열이 나오면 허상(hallucination) 가드.
        """
        import numpy as np
        text = (display_text or "").strip().upper()
        if not text:
            return False
        digits = sum(ch.isdigit() for ch in text)
        low_quality = (
            roi_metrics.get('lap_var', 0.0)  < 10.0 and
            roi_metrics.get('edge_density',0.0) < 0.0015 and
            roi_metrics.get('contrast', 0.0) < 0.05
        )
        conf_med = None
        try:
            cc = [float(c) for c in (char_confs or []) if c is not None]
            if cc:
                conf_med = float(np.median(cc))
        except Exception:
            pass
        very_low_conf = (conf_med is not None and conf_med < 0.35)

        if not hasattr(self, "_phantom_last"): self._phantom_last = ""
        if not hasattr(self, "_phantom_streak"): self._phantom_streak = 0
        if text == self._phantom_last:
            self._phantom_streak += 1
        else:
            self._phantom_streak = 1
            self._phantom_last = text

        return bool(low_quality and digits >= 8 and (very_low_conf or not char_confs) and self._phantom_streak >= 2)

    def _is_phantom_read(self, display_text, roi_bgr, quality_info=None, char_confs=None):
        """기존 호출 호환용 래퍼"""
        roi_metrics = self._assess_roi_quality_global(roi_bgr)
        if char_confs is None:
            try:
                char_confs = list((quality_info or {}).get("char_confs", []))
            except Exception:
                char_confs = []
        return self._phantom_guard(display_text, roi_metrics, char_confs)


# ─────────────────────────────────────────────────────────────────────────────
# 기존 ROI 품질 함수(Whole ROI 게이트) 사용: _assess_roi_quality / _should_mask_as_unreadable
# -> 그대로 두되, display_text/char_confs를 받아도 무해하게 사용하도록 시그니처 확장했으면 동일 호출로 OK
# ─────────────────────────────────────────────────────────────────────────────


    def _apply_bt_from_front(self, front_post: str, chosen_post: str) -> str:
        """
        최종 표시 문자열(chosen_post)의 B/T 자리를
        항상 'Front에서 읽힌 B/T'로 강제로 맞춰준다.

        두 문자열 모두 N-YYYY-MM-B/T-NNN 포맷일 때만 동작하고,
        아니면 chosen_post를 그대로 반환.
        """
        if not (isinstance(front_post, str) and isinstance(chosen_post, str)):
            return chosen_post

        pat = re.compile(r"^(N-\d{4}-\d{2}-)([BT])(-\d{3})$")

        m_front  = pat.match(front_post.strip())
        m_chosen = pat.match(chosen_post.strip())
        if not (m_front and m_chosen):
            # 패턴 안 맞으면 손대지 않음
            return chosen_post

        # front에서 읽힌 B/T만 끌어와서 chosen_post에 심기
        prefix, _, suffix = m_chosen.groups()      # YYYY/MM/NNN은 chosen 기준
        _, front_bt, _     = m_front.groups()      # B/T만 front 기준

        return f"{prefix}{front_bt}{suffix}"

    def _apply_bt_with_orientation(
        self,
        front_post: str | None,
        back_post: str | None,
        chosen_post: str,
        chosen_idx: int | None = None,
    ) -> str:
        """
        front_post / back_post / chosen_post 모두 N-YYYY-MM-B/T-NNN 포맷이라고 가정하고,
        Front 우선 + Back일 때 B/T 반전(B<->T) 규칙으로 최종 B/T를 결정한다.
        """
        import re

        if not isinstance(chosen_post, str):
            return chosen_post

        # 기본 패턴: N-YYYY-MM-B/T-NNN
        pat = re.compile(r"^(N-\d{4}-\d{2}-)([BT])(-\d{3})$")

        def _normalize_safe(s: str | None) -> str | None:
            if not s:
                return None
            try:
                # 너가 이미 쓰고 있는 정규화 함수
                return self._normalize_serial_bt_one(str(s))
            except Exception:
                return str(s).strip().upper()

        def _extract_bt(s: str | None) -> str | None:
            if not s:
                return None
            m = pat.match(s.strip())
            return m.group(2) if m else None

        def _inject_bt(base: str, new_bt: str) -> str:
            m = pat.match(base.strip())
            if not m or new_bt not in ("B", "T"):
                return base
            prefix, _, suffix = m.groups()
            return f"{prefix}{new_bt}{suffix}"

        def _invert_bt(bt: str) -> str:
            if bt == "B":
                return "T"
            if bt == "T":
                return "B"
            return bt

        # ----- 정규화 -----
        base = _normalize_safe(chosen_post) or chosen_post

        front_norm = _normalize_safe(front_post)
        back_norm  = _normalize_safe(back_post)

        front_bt = _extract_bt(front_norm)
        back_bt  = _extract_bt(back_norm)
        chosen_bt = _extract_bt(base)

        # ----- 선택 인덱스 기준으로 B/T 결정 -----
        # None, 2, 기타 값은 다 "Back 관점"으로 본다고 가정
        if chosen_idx == 1:
            # Front에서 읽힌 게 있으면 그대로
            if front_bt in ("B", "T"):
                new_bt = front_bt
            elif back_bt in ("B", "T"):
                # Front는 없는데 Back만 있을 때 → Back 읽힌 B/T 뒤집기
                new_bt = _invert_bt(back_bt)
            else:
                new_bt = chosen_bt
        else:
            # Back이 선택된 경우
            if back_bt in ("B", "T"):
                # 요구사항: Back에서 B 읽히면 T, T 읽히면 B
                new_bt = _invert_bt(back_bt)
            elif front_bt in ("B", "T"):
                # Back은 못 읽었지만 Front는 읽힌 경우 → Front 기준 그대로
                new_bt = front_bt
            else:
                new_bt = chosen_bt

        if not new_bt or new_bt not in ("B", "T"):
            return base

        fixed = _inject_bt(base, new_bt)
        print(
            f"[BT_ORIENT] chosen_idx={chosen_idx} "
            f"front={front_norm} back={back_norm} "
            f"{base} -> {fixed}"
        )
        return fixed


    def _start_ocr_inference_thread(
        self,
        T,
        ocr_btn,
        alerts,
        cropped1,
        back_bgr,
    ):
        """
        cropped1 / back_bgr 준비된 상태에서
        TrOCR.process_two_images만 별도 스레드에서 돌리고,
        끝나면 ocr_inference_done 시그널로 메인 스레드에게 결과 전달.
        """
        def worker():
            try:
                text_result, elapsed_time, better_img, ocr_info = self.ocr_model.process_two_images(
                    image1=cropped1,
                    image2=back_bgr,
                )
                error = None
            except Exception as e:
                text_result = None
                elapsed_time = 0.0
                better_img = None
                ocr_info = {}
                error = e

            payload = {
                "T": T,
                "ocr_btn": ocr_btn,
                "alerts": alerts,
                "cropped1": cropped1,
                "back_bgr": back_bgr,
                "text_result": text_result,
                "elapsed_time": elapsed_time,
                "better_img": better_img,
                "ocr_info": ocr_info,
                "error": error,
            }
            self.ocr_inference_done.emit(payload)

        Thread(target=worker, daemon=True).start()

    def _on_ocr_inference_done(self, payload):
        """
        백그라운드 스레드에서 process_two_images가 끝난 뒤,
        메인 스레드에서 나머지 품질 게이트 / 마스킹 / 팝업 / 상태 업데이트를 처리.
        """
        T          = payload["T"]
        ocr_btn    = payload["ocr_btn"]
        alerts     = payload["alerts"]
        cropped1   = payload["cropped1"]
        back_bgr   = payload["back_bgr"]
        text_result = payload["text_result"]
        elapsed_time = payload["elapsed_time"]
        better_img = payload["better_img"]
        ocr_info   = payload["ocr_info"]
        error      = payload["error"]

        """
        백그라운드 스레드에서 process_two_images가 끝난 뒤,
        메인 스레드에서 나머지 품질 게이트 / 마스킹 / 팝업 / 상태 업데이트를 처리.
        """
        print("[DEBUG] _on_ocr_inference_done CALLED")
        # ── 에러 처리: 기존 except 블록 로직 그대로 ──
        if error is not None:
            print(f"[OCR] inference error: {error}")
            masked_id = "N-XXXX-XX-X-XXX"
            self._populate_and_open_ocr_popup(masked_id, timer=T)

            # 🔵 예외일 때도 팝업을 바로 띄우기
            try:
                d = getattr(self, "trocr_result_container_dialog", None)
                if d is not None:
                    if getattr(self, "_ocr_dlg_use_fixed_start", False):
                        d.move(self._ocr_dlg_start_pos)
                    if not d.isVisible():
                        self._ocr_popup_open = True
                        d.show()
            except Exception as e2:
                print(f"[OCR_POPUP] show-on-error warn: {e2}")

            self.ui_carrier_id = masked_id
            self.verified_carrier_id = None
            self.carrier_id_verified = False
            self.carrier_id_similarity = None
            if ocr_btn and hasattr(ocr_btn, "setEnabled"):
                ocr_btn.setEnabled(True)

            try:
                self._set_ocr_popup_ok_enabled(True)  # ✅ 준비 완료: 이제 OK 가능
                T.lap("ui-state/pipeline_ready_for_ok")
                T.pause("ui/wait_ok")
                self._ocr_timer_waiting_ok = T
            except Exception as e:
                print(f"[OCR_TIMER] pause failed: {e}", flush=True)

            print("[OCR_DETECT] finish", flush=True)
            return
        # 여기서부터는 기존 함수에서
        #   T.lap("ocr/inference")
        #   ...
        #   마지막 "[OCR_DETECT] finish" 까지
        # 전체 코드를 그대로 옮기면 된다.
        # (단, self.ocr_model.process_two_images(...) 부분은 이미 위에서 실행했으니 삭제)

        T.lap("ocr/inference")

        # --- info dict 보정 ---
        if not isinstance(ocr_info, dict):
            ocr_info = {}

        # 이하 내용은 네가 올린 함수에서
        #   "# --- info dict 보정 ---" 부터
        #   맨 마지막 "print('[OCR_DETECT] finish')" 까지
        # 그대로 복붙하면 됨.
        #
        # 예시로 앞부분만 다시 붙이면:

        quality_info, meta = {}, {}
        char_probs_10 = None
        better_img_local = better_img
        is_first_image_selected = True
        # 분기 플래그/변수 초기화
        masked_id = None
        skip_quality_gates = False
        goto_finalize = False
        char_confs = []
        force_serial = None

        # --- 어떤 이미지가 대표로 선택됐는지 (인디케이터용) ---
        try:
            chosen_idx = int(ocr_info.get("chosen_index", 1) or 1)
        except Exception:
            chosen_idx = 1

        is_first_image_selected = chosen_idx == 1
        self.is_first_image_selected = is_first_image_selected


        # --- 품질 정보(Info창 + 1차 게이트용) ---
        quality_info = {}
        try:
            conf = float(ocr_info.get("confidence", 0.0) or 0.0)
            avg_prob = ocr_info.get("avg_prob", None)
            quality_info["score"] = conf
            if avg_prob is not None:
                quality_info["avg_prob"] = float(avg_prob)
        except Exception as _qe:
            print(f"[OCR] failed to extract quality_info: {_qe}")
            quality_info = {}

        # --- 문자별 확률(슬롯 11개 기준) 추출 → char_probs_10 채움 ---
        char_probs_10 = None
        try:
            cps = ocr_info.get("char_probs_11") or ocr_info.get("char_probs")
            if cps is not None:
                # len==11 이면 [1:]가 YYYYMMBTNNN (앞의 'N' 제거)
                if len(cps) == 11:
                    char_probs_10 = list(cps[1:])
                else:
                    char_probs_10 = list(cps[:10])
        except Exception as e:
            print(f"[OCR] char_probs parse warn: {e}")
            char_probs_10 = None

        # 디버그용 전체 info 보관
        self.last_ocr_info = ocr_info

        # 선택 로직 로그
        try:
            s1 = ocr_info.get("score1", None)
            s2 = ocr_info.get("score2", None)
            method = ocr_info.get("method", "unknown")
            print(
                f"[OCR_SELECT] method={method} "
                f"chosen_idx={chosen_idx} score1={s1} score2={s2} "
                f"conf={ocr_info.get('confidence')}"
            )
        except Exception:
            pass

        # --- ROI 선택 (대표 이미지) ---
        best_img = better_img if better_img is not None else (
            cropped1 if cropped1 is not None else back_bgr
        )
        if best_img is None:
            print("[OCR] Both crops are None. Forcing full mask.", flush=True)
            masked_id = "N-XXXX-XX-X-XXX"
            self._populate_and_open_ocr_popup(masked_id, timer=T)
            self.ui_carrier_id = masked_id
            self.verified_carrier_id = None
            self.carrier_id_verified = False
            self.carrier_id_similarity = None
            if ocr_btn and hasattr(ocr_btn, "setEnabled"):
                ocr_btn.setEnabled(True)
            try:
                self._set_ocr_popup_ok_enabled(True)  # ✅ 준비 완료: 이제 OK 가능
                T.lap("ui-state/pipeline_ready_for_ok")
                T.pause("ui/wait_ok")
                self._ocr_timer_waiting_ok = T
            except Exception as e:
                print(f"[OCR_TIMER] pause failed: {e}", flush=True)
            print("[OCR_DETECT] finish")
            return

        # --- 디스플레이 텍스트 ---
        orig_text = (text_result or "").strip().upper()
        display_text = orig_text

        # ── 문장 평균 신뢰도 계산 ──
        SENT_PASS_TH = 0#0.99
        SENT_CHAR_TH = 0#0.98
        avg_sent = None

        # 1순위: process_two_images에서 내려준 avg_prob
        try:
            if isinstance(ocr_info, dict) and ocr_info.get("avg_prob") is not None:
                avg_sent = float(ocr_info["avg_prob"])
            # 2순위: quality_info에 저장된 avg_prob
            elif isinstance(quality_info, dict) and quality_info.get("avg_prob") is not None:
                avg_sent = float(quality_info["avg_prob"])
        except Exception:
            avg_sent = None

        # 3순위: char_probs_10 평균
        if avg_sent is None and isinstance(char_probs_10, (list, tuple)) and len(char_probs_10) > 0:
            try:
                vals = [float(x) for x in char_probs_10 if x is not None]
                if len(vals) > 0:
                    avg_sent = sum(vals) / len(vals)
            except Exception:
                avg_sent = None

        # 그래도 None/NaN이면 보수적으로 낮은 값 or 기본값
        if avg_sent is None or math.isnan(avg_sent):
            # TrOCR에서 별도 정보를 안 주는 현재 버전에서는
            # 품질/패치 기반 게이트가 실제로 동작하도록 기본값을 낮게 둠
            avg_sent = 0.95

        print(f"[CONF] avg_sent={avg_sent:.3f} (pass@{SENT_PASS_TH}, char@{SENT_CHAR_TH})")
        # ── PASS / CHAR / MID 분기 ──
        if avg_sent >= SENT_PASS_TH:
            # ✅ 신뢰도 충분히 높을 때는 모델이 준 canonical 결과(display_text)를 그대로 사용
            masked_id = display_text
            force_serial = display_text          # ✅ 이후 어떤 마스킹이 있더라도 최종적으로 이 값으로 고정
            skip_quality_gates = True            # 품질 게이트 / WRS 건너뜀
            goto_finalize = True

        elif avg_sent <= SENT_CHAR_TH:
            # char_probs_10 → char_confs 만드는 부분은 그대로 두고
            masked_id = self._soft_char_mask(display_text, char_probs_10, th=0.30)
            display_text = masked_id  # 이후 로직에서 동일하게 사용
            skip_quality_gates = True
            char_confs = []
            if isinstance(char_probs_10, (list, tuple)):
                for c in char_probs_10:
                    try:
                        if c is None:
                            continue
                        char_confs.append(max(0.0, min(1.0, float(c))))
                    except Exception:
                        pass

            # 모델 결과(display_text)는 그대로 두고, 품질 게이트를 태움
            masked_id = None
            skip_quality_gates = False

        else:
            # MID: 기존 품질 게이트 / 팬텀가드 수행
            skip_quality_gates = False


        # ── 1차 게이트: Whole-ROI 품질 + 팬텀가드 ──
        if not goto_finalize and not skip_quality_gates:
            unreadable, roi_m = self._should_mask_as_unreadable(
                best_img,
                quality_info=quality_info,
                display_text=display_text,
                char_confs=char_confs,
            )
            th_map = (
                self._get_unreadable_thresholds()
                if hasattr(self, "_get_unreadable_thresholds")
                else {"force_mask_when_unreadable": True}
            )
            force_mask = bool(
                th_map.get(
                    "force_mask_when_unreadable",
                    th_map.get("force_mask_when_unreadable_even_if_mes_exists", True),
                )
            )

            if unreadable and force_mask:
                masked_id = "N-XXXX-XX-X-XXX"
                print("[MASK] unreadable → full mask (forced)", flush=True)
            else:
                try:
                    G = (roi_m or {}).get("global", {}) or {}
                    is_phantom = self._phantom_guard(
                        display_text,
                        {
                            "lap_var": float(G.get("lap_var", 0.0) or 0.0),
                            "edge_density": float(G.get("edge_density", 0.0) or 0.0),
                            "contrast": float(G.get("contrast", 0.0) or 0.0),
                        },
                        char_confs,
                    )
                except Exception as _e:
                    print(f"[PHANTOM] guard warn: {_e}")
                    is_phantom = False

                if is_phantom:
                    masked_id = "N-XXXX-XX-X-XXX"
                    print("[MASK] phantom guard → full mask", flush=True)
                elif masked_id is None:
                    masked_id = None  # keep

        # ── 2차: 문자단위 WRS 마스킹 ──
        # ── 2차: 문자단위 WRS 마스킹 ──
        USE_WRS_MASK = False  # 🔥 기본은 끔. 필요하면 True로 바꿔서 실험.

        if USE_WRS_MASK and (masked_id is None) and (display_text or "").strip():
            try:
                def _get_wrs_config():
                    s = getattr(self, "settings", None)
                    getf = (lambda k, v: s.value(k, v, type=float)) if s else (lambda k, v: v)
                    geti = (lambda k, v: s.value(k, v, type=int)) if s else (lambda k, v: v)
                    return {
                        "w": {
                            "lap": getf("wrs/weights/lap", 0.30),
                            "cont": getf("wrs/weights/cont", 0.25),
                            "edge": getf("wrs/weights/edge", 0.20),
                            "ink": getf("wrs/weights/ink", 0.15),
                            "ocr": getf("wrs/weights/ocr", 0.10),
                        },
                        "a": {
                            "lap_bad": getf("wrs/anchors/lap_bad", 8.0),
                            "lap_good": getf("wrs/anchors/lap_good", 40.0),
                            "cont_bad": getf("wrs/anchors/cont_bad", 0.03),
                            "cont_good": getf("wrs/anchors/cont_good", 0.12),
                            "edge_bad": getf("wrs/anchors/edge_bad", 0.0008),
                            "edge_good": getf("wrs/anchors/edge_good", 0.0060),
                            "ink_mid": getf("wrs/anchors/ink_mid", 0.18),
                            "ink_tol": getf("wrs/anchors/ink_tol", 0.12),
                        },
                        "t": {
                            "char": getf("wrs/thresholds/char", 0.55),
                            "escalate_slots": geti("wrs/thresholds/escalate_slots", 4),
                        },
                        "ocr_neutral": getf("wrs/defaults/ocr_neutral", 0.5),
                    }

                cfg = _get_wrs_config()
                w, a, t = cfg["w"], cfg["a"], cfg["t"]

                patches = self._assess_roi_quality_patches(best_img, char_count=11)

                lin = lambda v, v0, v1: 0.0 if v1 == v0 else max(
                    0.0,
                    min(1.0, (v - v0) / (v1 - v0)),
                )
                tri = lambda v, m, tol: 0.0 if tol <= 0 else max(
                    0.0,
                    1.0 - abs(v - m) / tol,
                )

                # per-char OCR conf → 11 슬롯 정렬 (선행 'N'은 None)
                cc11 = [None] + [float(max(0.0, min(1.0, c))) for c in char_confs][:10]
                cc11 = (cc11 + [None] * 11)[:11]

                raw11 = list((display_text.replace("-", ""))[:11].ljust(11, "X"))
                if not raw11:
                    masked_id = self._mask_all_slots()
                else:
                    x_cnt = 0
                    for i in range(1, 11):  # 1..10만 평가
                        m = patches[i] if i < len(patches) else {}
                        n_lap = lin(m.get("lap_var", 0.0), a["lap_bad"], a["lap_good"])
                        n_cont = lin(m.get("contrast", 0.0), a["cont_bad"], a["cont_good"])
                        n_edge = lin(
                            m.get("edge_density", 0.0),
                            a["edge_bad"],
                            a["edge_good"],
                        )
                        n_ink = tri(m.get("ink_ratio", 0.0), a["ink_mid"], a["ink_tol"])
                        n_ocr = cc11[i] if cc11[i] is not None else cfg["ocr_neutral"]

                        wrs = (
                            w["lap"] * n_lap
                            + w["cont"] * n_cont
                            + w["edge"] * n_edge
                            + w["ink"] * n_ink
                            + w["ocr"] * n_ocr
                        )
                        if wrs < t["char"]:
                            raw11[i] = "X"
                            x_cnt += 1

                    raw11[0] = "N"
                    if x_cnt >= int(t["escalate_slots"]):
                        masked_id = self._mask_all_slots()
                        print(f"[MASK] escalate full: X_slots={x_cnt}", flush=True)
                    else:
                        fmt = (
                            f"N-{''.join(raw11[1:5])}-"
                            f"{''.join(raw11[5:7])}-"
                            f"{raw11[7]}-"
                            f"{''.join(raw11[8:11])}"
                        )
                        masked_id = self._mask_serial_strict_BT1(fmt)

            except Exception as _e:
                print(f"[WRS_MASK] fallback due to error: {_e}")
                candidate_id = self._normalize_serial_bt_one(display_text)
                masked_id = self._mask_serial_strict_BT1(candidate_id)

 
        # 1) PASS 케이스: force_serial 우선
        if force_serial is not None:
            if masked_id != force_serial:
                print(f"[OCR] FORCE_SERIAL override: masked_id={masked_id} -> {force_serial}")
            masked_id = force_serial

        # 2) masked_id 비어 있으면 display_text로 대체 (예전 OCR_FINAL_FALLBACK 그대로 유지)
        if masked_id is None or not str(masked_id).strip():
            if display_text and str(display_text).strip():
                try:
                    masked_id = self._normalize_serial_bt_one(display_text)
                except Exception as e:
                    print(f"[OCR_FINAL_FALLBACK] normalize error: {e}")
                    masked_id = display_text.strip()
                print(f"[OCR_FINAL_FALLBACK] masked_id <- display_text = '{masked_id}'")
            else:
                masked_id = "N-XXXX-XX-X-XXX"
                print("[OCR_FINAL_FALLBACK] both masked_id/display_text empty → full mask")

        # 3) 🔵 Front/Back 개별 결과 기반으로 B/T 재계산 (Front 우선 + Back일 때 반전)
        try:
            front_raw = None
            back_raw  = None
            if isinstance(ocr_info, dict):
                front_raw = (
                    ocr_info.get("front_post")
                    or ocr_info.get("front_text")
                    or ocr_info.get("raw_front")
                )
                back_raw = (
                    ocr_info.get("back_post")
                    or ocr_info.get("back_text")
                    or ocr_info.get("raw_back")
                )

            if masked_id and (front_raw or back_raw):
                masked_id_fixed = self._apply_bt_with_orientation(
                    front_post=front_raw,
                    back_post=back_raw,
                    chosen_post=masked_id,
                    chosen_idx=chosen_idx,
                )
                if masked_id_fixed != masked_id:
                    print(
                        f"[BT_ORIENT] masked_id {masked_id} -> {masked_id_fixed} "
                        f"(chosen_idx={chosen_idx})"
                    )
                masked_id = masked_id_fixed
        except Exception as e:
            print(f"[BT_ORIENT] warn: {e}")



        # ── BT 정책 경고(완전한 값에만) ──
        try:
            enforce_bt = (
                self._get_enforce_front_bt()
                if hasattr(self, "_get_enforce_front_bt")
                else "ANY"
            )
            if masked_id and "X" not in masked_id:
                parts = masked_id.split("-")
                detected_bt = parts[3][:1] if len(parts) >= 4 and parts[3] else ""
                if enforce_bt == "B" and detected_bt == "T":
                    alerts.append(
                        lambda: QMessageBox.warning(
                            self,
                            "Front BT Mismatch",
                            "Admin setting expects Front='B', but the carrier appears to be placed with the 'T' side facing front.",
                        )
                    )
                elif enforce_bt == "T" and detected_bt == "B":
                    alerts.append(
                        lambda: QMessageBox.warning(
                            self,
                            "Front BT Mismatch",
                            "Admin setting expects Front='T', but the carrier appears to be placed with the 'B' side facing front.",
                        )
                    )
        except Exception as e:
            print(f"[BT_POLICY] check failed: {e}")

        # ── 에디터/상태 반영 ──
        if masked_id and masked_id.strip():
            self._populate_and_open_ocr_popup(masked_id, timer=T)
            self.ui_carrier_id = masked_id

            if "X" in masked_id:
                self.verified_carrier_id = None
                self.carrier_id_verified = False
                self.carrier_id_similarity = None
            else:
                try:
                    self.verified_carrier_id = canonicalize_carrier_id(masked_id)  # 'N-YYYY-MM-NNN'
                except Exception:
                    self.verified_carrier_id = None
                self.carrier_id_verified = False
                self.carrier_id_similarity = None
        else:
            self._populate_and_open_ocr_popup("", timer=T)
            self.ui_carrier_id = ""
            self.verified_carrier_id = None
            self.carrier_id_verified = False
            self.carrier_id_similarity = None
        T.lap("ui-state/ui_apply_results")

        # 정보창
        self.last_ocr_result = text_result if text_result else "N/A"
        try:
            if hasattr(self, "info_Carrier") and hasattr(self, "Information"):
                q = float((quality_info or {}).get("score", 0.0) or 0.0)
                Information(self.info_Carrier).update_text(
                    f"{masked_id if masked_id else 'No text detected'} (Q:{q:.1f})"
                )
        except Exception as e:
            print(f"[INFO] warn: {e}")
        T.lap("ocr/ui-info")

        # 선택 이미지 인디케이터
        try:
            self._bind_ocr_dialog_views()
            if hasattr(self, "_remove_green_circle_overlay"):
                if getattr(self, "_ocr_front_view", None):
                    self._remove_green_circle_overlay(self._ocr_front_view)
                if getattr(self, "_ocr_back_view", None):
                    self._remove_green_circle_overlay(self._ocr_back_view)
            if hasattr(self, "_add_green_circle_overlay"):
                if is_first_image_selected and getattr(self, "_ocr_front_view", None):
                    self._add_green_circle_overlay(self._ocr_front_view)
                elif (not is_first_image_selected) and getattr(self, "_ocr_back_view", None):
                    self._add_green_circle_overlay(self._ocr_back_view)
        except Exception as e:
            print(f"[OCR OVERLAY] warn: {e}")
        T.lap("ocr/ui-overlay")

        # 팝업 새로고침
        try:
            d = self.trocr_result_container_dialog
            if getattr(self, "_ocr_dlg_use_fixed_start", False):
                d.move(self._ocr_dlg_start_pos)
            if not (getattr(self, "_ocr_popup_open", False) and d.isVisible()):
                self._ocr_popup_open = True
                self._ensure_ocr_popup(timer=T)
            self.serial_editor.ensure_focus()
            T.lap("ocr/ui-popup")
            from PyQt5.QtCore import QTimer

            QTimer.singleShot(
                0,
                lambda: (
                    self._set_label_image_safe(self._ocr_front_view, self._ocr_front_img_bgr)
                    if getattr(self, "_ocr_front_view", None) is not None
                    and self._ocr_front_img_bgr is not None
                    else None
                ),
            )
            QTimer.singleShot(
                0,
                lambda: (
                    self._set_label_image_safe(self._ocr_back_view, self._ocr_back_img_bgr)
                    if getattr(self, "_ocr_back_view", None) is not None
                    and self._ocr_back_img_bgr is not None
                    else None
                ),
            )
            T.lap("ocr/ui-images")
        except Exception as e:
            print(f"[OCR_POPUP] show warn: {e}")

        # 버튼 복구 + 알림
        if ocr_btn and hasattr(ocr_btn, "setEnabled"):
            ocr_btn.setEnabled(True)
        try:
            if hasattr(self, "_run_alerts_in_order"):
                self._run_alerts_in_order(alerts)
            else:
                for fn in alerts:
                    try:
                        fn()
                    except Exception as e:
                        print(f"[ALERT] run error: {e}")
        except Exception as e:
            print(f"[ALERT_FLOW] failed: {e}")
        T.lap("ocr/ui-alerts")

        try:
            self._set_ocr_popup_ok_enabled(True)  # ✅ 준비 완료: 이제 OK 가능
            T.lap("ui-state/pipeline_ready_for_ok")
            T.pause("ui/wait_ok")
            self._ocr_timer_waiting_ok = T
        except Exception as e:
            print(f"[OCR_TIMER] pause failed: {e}", flush=True)
        print("[OCR_DETECT] finish")


    def ocr_detect_serial(self):
        """
        1) Front/Back 회전+ROI 크롭(원본에서 패치만 샘플링)
        2) TrOCR 추론 → front/back 모두 OCR, TextPresence/legacy 기반 선택
        3) 1차: Whole-ROI 품질 게이트(+팬텀가드) → 전체 X 여부
        4) 2차: 문자단위 세그+WRS 마스킹 → 부분 X 반영
        5) 포맷/월 보정/BT 정책 경고 → 에디터 반영
        """
        T = StageTimer("OCR_PIPELINE")
        T.lap("ocr/start")
        alerts = []

        # ── OCR 버튼 비활성 ──
        ocr_btn = getattr(self, "btn_ocr_detect_serial", None)
        if ocr_btn and hasattr(ocr_btn, "setEnabled"):
            ocr_btn.setEnabled(False)

        def _early_fail(msg):
            print(msg)
            if ocr_btn and hasattr(ocr_btn, "setEnabled"):
                ocr_btn.setEnabled(True)
            return False

        # ── 모델/프레임 체크 ──
        if not getattr(self, "ocr_model", None):
            if hasattr(self, "info_Carrier") and hasattr(self, "Information"):
                Information(self.info_Carrier).update_text("OCR model unavailable")
            return _early_fail("[OCR_DETECT] no TrocrOCR model.")

        with self.frame_lock:
            base_bgr = (
                self.cached_bgr_clean.copy()
                if getattr(self, "cached_bgr_clean", None) is not None
                else None
            )
        if base_bgr is None:
            if hasattr(self, "info_Carrier") and hasattr(self, "Information"):
                Information(self.info_Carrier).update_text("No frame for OCR")
            return _early_fail("[OCR_DETECT] no cached_bgr_clean for OCR.")
        print(f"[OCR_DETECT] use cached_bgr_clean: {base_bgr.shape}")
        T.lap("ui/prepare")

        # ── ROI/회전 설정 ──
        ROTATE_ANGLE_FOR_MODEL = 343.5
        ROI_RECT_FOR_MODEL = (1790, 2832, 400, 60)  # (x, y, w, h)
        ROTATE_ANGLE_FOR_MODEL_2 = 16.5
        ROI_RECT_FOR_MODEL_2 = (1800, 2850, 400, 60)

        # ── 전체 프레임 회전 후 ROI 크롭 ──
        rotated1 = self.ocr_model.rotate_image(base_bgr, ROTATE_ANGLE_FOR_MODEL)
        rotated2 = self.ocr_model.rotate_image(base_bgr, ROTATE_ANGLE_FOR_MODEL_2)

        cropped1 = self.ocr_model.crop_roi(rotated1, *ROI_RECT_FOR_MODEL)
        cropped2 = self.ocr_model.crop_roi(rotated2, *ROI_RECT_FOR_MODEL_2)

        # Back 이미지는 좌우 반전(기존 동작 유지)
        back_bgr = cv2.flip(cropped2, 1) if cropped2 is not None else None

        T.lap("ocr/roi+crop")
        print(
            f"[OCR IMG] front={None if cropped1 is None else cropped1.shape}, "
            f"back={None if back_bgr is None else back_bgr.shape}",
            flush=True,
        )

        # ── 팝업 라벨 업데이트(있으면) ──
        try:
            self._bind_ocr_dialog_views()

            front_preview = self._make_ocr_preview_image(cropped1)
            back_preview = self._make_ocr_preview_image(back_bgr)

            self._ocr_front_img_bgr = front_preview
            self._ocr_back_img_bgr = back_preview

            if getattr(self, "_ocr_front_view", None) is not None and front_preview is not None:
                self._set_label_image_safe(self._ocr_front_view, front_preview)
            if getattr(self, "_ocr_back_view", None) is not None and back_preview is not None:
                self._set_label_image_safe(self._ocr_back_view, back_preview)
        except Exception as e:
            print(f"[OCR VIEW] prepare failed: {e}")

        # ── 여기서 비동기 inference 시작 ──
        self._start_ocr_inference_thread(
            T=T,
            ocr_btn=ocr_btn,
            alerts=alerts,
            cropped1=cropped1,
            back_bgr=back_bgr,
        )
        return



    def _patch_styles_minimal(self):
        base = self.styleSheet() or ""
        base += """
    /* === Start Process 버튼: 테두리 가시성 강화 === */
    QPushButton#btn_start_process, QPushButton#btn_start {
        border: 2px solid rgba(255,255,255,0.65);
        border-radius: 8px;
        padding: 6px 12px;
    }
    QPushButton#btn_start_process:hover, QPushButton#btn_start:hover {
        border: 2px solid rgba(255,255,255,0.90);
    }
    QPushButton#btn_start_process:pressed, QPushButton#btn_start:pressed {
        border: 2px solid rgba(255,255,255,1.00);
    }
    QPushButton#btn_start_process:focus, QPushButton#btn_start:focus,
    QPushButton#btn_start_process:default, QPushButton#btn_start:default {
        border: 2px solid #66CCFF; /* 포커스/디폴트 시 하이라이트 */
    }
    """
        self.setStyleSheet(base)


#신뢰도 기반 마스킹
#############################################################################################################################################
    def _run_segmentation_and_purity_once(self):
        """
        현재 프레임 기준으로 균열 세그멘테이션 -> 경로 머지 -> 오염도/순도 산출을 '한 번' 실행
        기존에 update_display 등에서 하던 본문을 함수로 뽑아와서 여기서 재사용하세요.
        """
        # 1) 현재 사용할 BGR 확보
        with self.frame_lock:
            bgr = self.processed_roi_bgr if self.processed_roi_bgr is not None else self.cached_bgr_clean
            if bgr is None:
                print("[SEG_ONCE] no frame"); return

        # 2) 기존 세그멘테이션 파이프라인 본문을 여기로 옮기거나, 기존 함수를 직접 호출
        # 예) self._do_crack_segmentation_and_merge(bgr)  # <- 여러분 코드에 있는 함수명으로 교체

        # 3) 기존 코드에서 [CrackGraph] ... [PURITY] 로그가 나오던 그 흐름을 여기서 호출/실행
        #    (필요시 UI 갱신까지 포함)

        # (C) 이제 세그멘테이션+Purity를 딱 1회 돌림
        self._auto_seg_blocked = False
        QTimer.singleShot(0, self._run_segmentation_and_purity_once)



    def _processing_popup_update(self, text):
        try:
            if getattr(self, "_processing_lbl", None):
                self._processing_lbl.setText(text)
                self._processing_lbl.repaint()
        except Exception:
            pass

    def _processing_popup_done(self, final_text=None):
        try:
            if final_text and getattr(self, "_processing_lbl", None):
                self._processing_lbl.setText(final_text)
                self._processing_lbl.repaint()
            if getattr(self, "_processing_dlg", None):
                self._processing_dlg.close()
        except Exception:
            pass
        finally:
            self._processing_dlg = None
            self._processing_lbl = None


    def _wire_event_filters(self, force: bool = True):
        """이벤트 필터를 한 번만, 항상 remove 후 install로 안전하게 연결."""
        targets = [
            getattr(self, "camera_view", None),
            getattr(self, "crack_view", None),
            getattr(self, "trocr_result_container_dialog", None),
            getattr(self, "serial_editor", None),
            getattr(self, "osk", None),
        ]

        # idempotent: 매번 remove→install 해도 중복 이벤트 안 생김
        for w in targets:
            if not w:
                continue
            try:
                w.removeEventFilter(self)
            except Exception:
                pass
            w.installEventFilter(self)

        # (옵션) 깔렸다고 마킹 — 필요시 재호출 판단용
        self._filters_wired = True

    def _extract_carrier_crop(
        self, bgr, wafer_circle, *, margin_px=0, mask_outside=True
    ):
        """
        웨이퍼 원을 포함하는 최소 사각 크롭을 반환.
        반환: (crop_bgr, local_circle)  # local_circle=(cx,cy,r) in crop coords
        """
        import cv2
        import numpy as np

        if bgr is None or wafer_circle is None:
            return None, None

        H, W = bgr.shape[:2]
        cx, cy, r = map(int, wafer_circle)

        x1 = max(0, cx - r - margin_px)
        y1 = max(0, cy - r - margin_px)
        x2 = min(W, cx + r + margin_px)
        y2 = min(H, cy + r + margin_px)
        if x2 <= x1 or y2 <= y1:
            return None, None

        crop = bgr[y1:y2, x1:x2].copy()
        lcx, lcy, lr = cx - x1, cy - y1, r

        if mask_outside:
            mask = np.zeros(crop.shape[:2], np.uint8)
            cv2.circle(mask, (lcx, lcy), lr, 255, -1)
            bg = np.zeros_like(crop)
            crop = np.where(mask[..., None] == 255, crop, bg)

        return crop, (lcx, lcy, lr)

    # MainApp 내부(다른 헬퍼들 근처)에 추가
    def _is_np_img(self, x):
        """NumPy 이미지/마스크 유효성 안전 체크"""
        try:
            import numpy as np

            return isinstance(x, np.ndarray) and x.ndim in (2, 3) and x.size > 0
        except Exception:
            return False

    def _f32(self, v, default=0.0):
        """numpy 스칼라/파이썬 숫자 모두 부드럽게 float으로"""
        try:
            import numpy as np

            if isinstance(v, (np.floating, np.integer)):
                return float(v)
            return float(v)
        except Exception:
            return float(default)

    def _compose_carrier_overlay_thumbnail(
        self, base_bgr, *, overlay_bgr=None, wafer_circle=None, out_size=None
    ):
        import cv2
        import numpy as np

        if base_bgr is None:
            return None
        canvas = base_bgr.copy()
        H, W = canvas.shape[:2]

        # 웨이퍼 원 밖은 0으로 마스킹 (있으면)
        if wafer_circle and len(wafer_circle) == 3:
            cx, cy, r = map(int, wafer_circle)
            mask = np.zeros((H, W), np.uint8)
            cv2.circle(mask, (cx, cy), r, 255, -1)
            bg = np.zeros_like(canvas)
            canvas = np.where(mask[..., None] == 255, canvas, bg)

        # 오염 overlay 알파 합성(있으면)
        if overlay_bgr is not None:
            ov = overlay_bgr
            if ov.shape[:2] != (H, W):
                ov = cv2.resize(ov, (W, H), interpolation=cv2.INTER_NEAREST)
            alpha = 0.55
            canvas = cv2.addWeighted(ov, alpha, canvas, 1.0 - alpha, 0)

        if out_size and out_size[0] > 0 and out_size[1] > 0:
            canvas = cv2.resize(canvas, out_size, interpolation=cv2.INTER_AREA)
        return canvas

    def _purity_grade_info(self, p: float):
        p = max(0.0, min(100.0, float(p)))
        # 색상: [바 채움색, 배지 BG, 배지 글자, 배지 보더]
        if p >= 75:
            return ("A", "75–100", "#2E7D32", "#E8F5E9", "#1B5E20", "#A5D6A7")
        if p >= 50:
            return ("B", "50–75", "#43A047", "#E8F5E9", "#1B5E20", "#A5D6A7")
        if p >= 25:
            return ("C", "25–50", "#F9A825", "#FFF8E1", "#E65100", "#FFCC80")
        return ("D", "0–25", "#C62828", "#FFEBEE", "#B71C1C", "#EF9A9A")

    def _draw_purity_bar_on_pixmap(self, pm_in, score: float):
        """pm 하단에 4분할 바 + 지시선 + 텍스트를 덧그린 후 반환"""
        from PyQt5.QtCore import QRectF
        from PyQt5.QtGui import QColor, QFont, QPainter, QPen

        pm = QPixmap(pm_in)  # 복제
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)

        W, H = pm.width(), pm.height()
        margin = 12
        bar_h = 16
        bar_w = min(int(W * 0.86), W - margin * 2)
        x0 = (W - bar_w) // 2
        y0 = H - bar_h - margin

        # 반투명 배경
        p.fillRect(QRectF(x0 - 6, y0 - 8, bar_w + 12, bar_h + 16), QColor(0, 0, 0, 110))

        # 4분할 채우기
        seg_w = bar_w / 4.0
        colors = [
            QColor("#C62828"),
            QColor("#F9A825"),
            QColor("#43A047"),
            QColor("#2E7D32"),
        ]
        for i in range(4):
            p.fillRect(QRectF(x0 + i * seg_w, y0, seg_w - 0.5, bar_h), colors[i])

        # 경계선
        p.setPen(QPen(QColor(255, 255, 255, 140), 1))
        p.drawRect(x0, y0, bar_w, bar_h)
        for i in range(1, 4):
            xi = int(x0 + i * seg_w)
            p.drawLine(xi, y0, xi, y0 + bar_h)

        # 지시선
        sx = x0 + (bar_w * (max(0.0, min(100.0, score)) / 100.0))
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(int(sx), y0 - 4, int(sx), y0 + bar_h + 4)

        # 텍스트
        grade, band, *_ = self._purity_grade_info(score)
        txt = f"Purity {score:.1f}% · Grade {grade}"
        f = QFont()
        f.setBold(True)
        f.setPointSize(10)
        p.setFont(f)

        # 텍스트 배경
        metrics = p.fontMetrics()
        tw = metrics.width(txt) + 10
        th = metrics.height() + 6
        tx = max(margin, min(W - tw - margin, int(sx - tw / 2)))
        ty = y0 - th - 10
        p.fillRect(QRectF(tx, ty, tw, th), QColor(0, 0, 0, 160))
        p.setPen(QPen(QColor(255, 255, 255), 1))
        p.drawText(int(tx + 5), int(ty + th - 6), txt)

        p.end()
        return pm

    # --- [ADD] ESC로 오버레이 닫기 / 확대 해제 ---------------------------------
    def _install_global_esc(self):
        """ESC를 앱 어디서나 눌러도 동작하게 등록"""
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QKeySequence
        from PyQt5.QtWidgets import QShortcut

        if getattr(self, "_esc_shortcut", None):
            return
        sc = QShortcut(QKeySequence(Qt.Key_Escape), self)
        sc.setContext(Qt.ApplicationShortcut)  # 포커스 상관없이 동작
        sc.activated.connect(self._on_escape_pressed)
        self._esc_shortcut = sc

    def _on_escape_pressed(self):
        """우선순위: 오버레이 닫기 → 확대락 해제"""
        try:
            pip = getattr(self, "_zoom_overlay_panel", None)
            if pip and pip.isVisible():
                self._hide_zoom_overlay()
                return
        except Exception:
            pass

        if getattr(self, "user_zoom_locked", False):
            self.reset_click_zoom()

    # ---------------------------------------------------------------------------

    # ----- Crack 확대 기능 시작 -----
    def _apply_zoom_and_pan(self, factor, ox, oy, *, label=None):
        """줌/패닝을 상태와 ZoomManager(슬라이더)에 동기화."""
        label = label or getattr(self, "camera_view", None)
        self.user_zoom_locked = True  # fit 자동 복귀 금지
        self.pause_display = True  # 라이브 프레임 고정

        self.zoom_factor = float(
            max(factor, getattr(self, "click_zoom_factor_min", 1.0))
        )
        self.offset_x = int(max(0, ox))
        self.offset_y = int(max(0, oy))

        zm = getattr(self, "zoom_manager", None)
        if zm and hasattr(zm, "set_current_zoom_factor_externally"):
            # 신호 루프 차단 (zoom_updated → 다시 그리기 덮어쓰기 방지)
            if hasattr(zm, "blockSignals"):
                zm.blockSignals(True)
            try:
                # 필요하면 최소/최대 배율도 갱신
                if hasattr(zm, "set_min_max_zoom"):
                    try:
                        zm.set_min_max_zoom(
                            max(1.6, getattr(self, "click_zoom_factor_min", 1.6)), 5.0
                        )
                    except Exception:
                        pass
                zm.set_current_zoom_factor_externally(self.zoom_factor)
            except TypeError:
                try:
                    zm.set_current_zoom_factor_externally(
                        self.zoom_factor, update_slider=True
                    )
                except Exception:
                    pass
            finally:
                if hasattr(zm, "blockSignals"):
                    zm.blockSignals(False)

    def _map_widget_to_image(self, wpos, *, label=None):
        import numpy as np

        label = label or getattr(self, "camera_view", None)
        pm = getattr(self, "current_pixmap", None)
        if label is None or pm is None or pm.isNull():
            return None

        img_w, img_h = pm.width(), pm.height()
        lbl_w, lbl_h = label.width(), label.height()
        if img_w <= 0 or img_h <= 0 or lbl_w <= 0 or lbl_h <= 0:
            return None

        pad_factor = float(getattr(self, "fit_view_padding_factor", 1.0))

        if getattr(self, "user_zoom_locked", False):
            # 현재 확대(크롭)된 서브뷰의 실제 이미지 폭/높이
            factor = max(1e-6, float(getattr(self, "zoom_factor", 1.0)))
            view_w_in_img = int(max(1, lbl_w / factor))
            view_h_in_img = int(max(1, lbl_h / factor))
            ox = int(max(0, min(getattr(self, "offset_x", 0), img_w - view_w_in_img)))
            oy = int(max(0, min(getattr(self, "offset_y", 0), img_h - view_h_in_img)))

            # 라벨 안에서 이 서브뷰가 그려진 실제 크기
            scale = min(lbl_w / view_w_in_img, lbl_h / view_h_in_img) * pad_factor
            disp_w = int(view_w_in_img * scale)
            disp_h = int(view_h_in_img * scale)
            pad_x = (lbl_w - disp_w) // 2
            pad_y = (lbl_h - disp_h) // 2

            if not (
                pad_x <= wpos.x() < pad_x + disp_w
                and pad_y <= wpos.y() < pad_y + disp_h
            ):
                return None

            x = ox + (wpos.x() - pad_x) / scale
            y = oy + (wpos.y() - pad_y) / scale
        else:
            # 미확대(전체 이미지가 라벨에 맞춰 그려진 경우)
            scale = min(lbl_w / img_w, lbl_h / img_h) * pad_factor
            disp_w = int(img_w * scale)
            disp_h = int(img_h * scale)
            pad_x = (lbl_w - disp_w) // 2
            pad_y = (lbl_h - disp_h) // 2

            if not (
                pad_x <= wpos.x() < pad_x + disp_w
                and pad_y <= wpos.y() < pad_y + disp_h
            ):
                return None

            x = (wpos.x() - pad_x) / scale
            y = (wpos.y() - pad_y) / scale

        x = int(np.clip(x, 0, img_w - 1))
        y = int(np.clip(y, 0, img_h - 1))
        return x, y

    def _find_crack_at(self, xi, yi, *, tol=6):
        items = getattr(self, "crack_analysis_results", []) or []
        pick = None
        best_area = 0
        for c in items:
            try:
                x1, y1, x2, y2 = c["bbox"]
                if (
                    xi >= x1 - tol
                    and xi <= x2 + tol
                    and yi >= y1 - tol
                    and yi <= y2 + tol
                ):
                    area = max(1, (x2 - x1) * (y2 - y1))
                    if area > best_area:
                        pick = (x1, y1, x2, y2)
                        best_area = area
            except Exception:
                pass
        return pick

    def _best_k_for_size(self, rel_size: float) -> float:
        """
        rel_size: bbox가 이미지에서 차지하는 비율(0~1)
        작을수록 k↑ (더 확대), 클수록 k↓ (덜 확대)
        """
        # 튜닝 포인트: 취향에 맞게 커브 조정
        if rel_size < 0.06:  # 아주 작다
            return 2.4
        if rel_size < 0.12:  # 작다
            return 1.8
        if rel_size < 0.25:  # 보통
            return 1.35
        if rel_size < 0.45:  # 좀 큼
            return 1.15
        return 1.05  # 매우 큼(거의 화면 채움) → 살짝만 키움

    def _cap_by_min_patch(self, factor, vw, vh, *, min_w_img=220, min_h_img=180):
        """
        factor가 너무 커서(=이미지에서 잘라오는 패치가 너무 작아져서)
        디테일이 깨지면 상한을 둔다.
        - 라벨 픽셀 vw, vh와 factor 관계:
        이미지에서 잘라오는 폭 = vw / factor, 높이 = vh / factor
        - 이를 min_w_img, min_h_img 이상으로 보장 → factor 상한 계산
        """
        max_by_w = vw / float(min_w_img)
        max_by_h = vh / float(min_h_img)
        return min(factor, max_by_w, max_by_h)

    def _rect_from_path_mask(self, rect):
        """
        results 안에서 rect와 제일 많이 겹치는 항목을 찾고,
        그 항목의 path_mask의 nonzero bbox를 꺼내 rect를 조여서 반환.
        길쭉(ar>3) & 길이(mm)>15 같은 경우에만 적용. 못 찾으면 None.
        """
        import numpy as np

        items = getattr(self, "crack_analysis_results", []) or []
        if not items:
            return None
        x1, y1, x2, y2 = rect
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        # 가장 IoU 높은 결과 선택
        def iou(a, b):
            ax1, ay1, ax2, ay2 = a
            bx1, by1, bx2, by2 = b
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
            return inter / ua if ua > 0 else 0.0

        best = None
        best_iou = 0.0
        for c in items:
            bb = tuple(c.get("bbox", (0, 0, 0, 0)))
            ii = iou(rect, bb)
            if ii > best_iou:
                best, best_iou = c, ii

        if not best or best_iou < 0.1:
            return None

        L = float(best.get("length_mm", 0.0))
        if L <= 15.0:
            return None

        pm = best.get("path_mask", None)
        if pm is None:
            return None

        bx1, by1, bx2, by2 = best["bbox"]
        # path_mask는 bbox 크기라고 가정
        nz = np.argwhere(pm > 0)
        if nz.size == 0:
            return None
        (py1, px1) = nz.min(axis=0)  # (row, col)
        (py2, px2) = nz.max(axis=0)
        # 전체 이미지 좌표로 변환
        rx1 = bx1 + int(px1)
        ry1 = by1 + int(py1)
        rx2 = bx1 + int(px2)
        ry2 = by1 + int(py2)

        # 너무 작으면 의미가 없으니 원 rect의 일부와 합치기
        rx1 = max(x1, min(rx1, x2 - 1))
        ry1 = max(y1, min(ry1, y2 - 1))
        rx2 = max(rx1 + 1, min(rx2, x2))
        ry2 = max(ry1 + 1, min(ry2, y2))

        # 아주 길쭉할 때만 채택 (aspect > 3)
        ar = max((rx2 - rx1), 1) / max((ry2 - ry1), 1)
        if ar < 3 and ar > (1 / 3):
            return None

        return (rx1, ry1, rx2, ry2)

    def _zoom_to_rect(self, rect, *, label=None, use_path_box=True):
        """
        클릭된 크랙 bbox를 '보기 좋은' 확대 상태로 맞춘다.
        - 크랙이 작을수록 더 크게(occupancy↑), 클수록 덜 크게(occupancy↓)
        - 라벨 종횡비 유지(fit) 후 가변 배율 k를 곱해 미세 조정
        - 아주 길쭉한 크랙은 path_mask 박스로 bbox를 조여 빈 공간 감소
        - 최소 뷰 패치(이미지 픽셀) 보장으로 과도 확대 제한
        """

        label = label or getattr(self, "camera_view", None)
        pm = getattr(self, "current_pixmap", None)
        if not rect or label is None or pm is None or pm.isNull():
            return

        img_w, img_h = pm.width(), pm.height()
        vw, vh = label.width(), label.height()
        if vw <= 0 or vh <= 0 or img_w <= 0 or img_h <= 0:
            return

        # ── 입력 bbox 클램프
        x1, y1, x2, y2 = rect
        x1 = max(0, min(x1, img_w - 1))
        x2 = max(0, min(x2, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        y2 = max(0, min(y2, img_h - 1))
        if x2 <= x1 or y2 <= y1:
            return

        # ── 0) path_mask로 더 날씬하게 조이기(아주 길쭉한 크랙만)
        if use_path_box:
            rect2 = self._rect_from_path_mask((x1, y1, x2, y2))
            if rect2 is not None:
                x1, y1, x2, y2 = rect2

        # ★ k 계산은 '여백/레터박스 적용 전' 원본 크기 기준
        bw0 = x2 - x1
        bh0 = y2 - y1
        if bw0 <= 0 or bh0 <= 0:
            return

        # ── 1) bbox 크기에 따라 가변 마진(px)
        bigger = max(bw0, bh0)
        margin = int(max(12, min(96, bigger * 0.18)))  # 18% (12~96 사이)
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(img_w - 1, x2 + margin)
        y2 = min(img_h - 1, y2 + margin)

        # ── 2) 라벨 종횡비에 맞춰 letterbox 확장
        bw = x2 - x1
        bh = y2 - y1
        target_ar = vw / float(max(1, vh))
        box_ar = bw / float(max(1, bh))
        if box_ar > target_ar:
            new_bh = int(max(1, bw / target_ar))
            add = (new_bh - bh) // 2
            y1 = max(0, y1 - add)
            y2 = min(img_h - 1, y2 + add)
        else:
            new_bw = int(max(1, bh * target_ar))
            add = (new_bw - bw) // 2
            x1 = max(0, x1 - add)
            x2 = min(img_w - 1, x2 + add)
        bw = x2 - x1
        bh = y2 - y1

        # ── 3) fit 배율 + 크기별 가변 배율 k
        fit_factor = min(vw / float(max(1, bw)), vh / float(max(1, bh)))
        # ★ rel은 원본 bbox 대비(마진/레터박스 적용 前)
        rel = max(bw0 / float(img_w), bh0 / float(img_h))
        k = self._best_k_for_size(rel)  # 작은 크랙일수록 k↑
        target_factor = fit_factor * k

        # ── 4) 최소 뷰 패치(이미지 픽셀) 보장 → 과도확대 상한
        target_factor = self._cap_by_min_patch(
            target_factor, vw, vh, min_w_img=220, min_h_img=180
        )

        # ── 5) 배율 클램프(최소 배율은 동적으로 완화)
        #     - click_zoom_factor_min(기본 1.2)과 fit_factor*0.95 중 더 낮은 값을 채택,
        #       다만 1.0 이하는 방지
        base_min = float(getattr(self, "click_zoom_factor_min", 1.2))
        dynamic_min = min(base_min, fit_factor * 0.95)
        min_factor = max(1.0, dynamic_min)
        max_factor = 5.0
        target_factor = max(min_factor, min(target_factor, max_factor))

        # ── 6) 오프셋 산출(뷰 중심을 크랙 중심으로)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        view_w_in_img = vw / float(target_factor)
        view_h_in_img = vh / float(target_factor)
        ox = int(cx - view_w_in_img / 2)
        oy = int(cy - view_h_in_img / 2)
        ox = max(0, min(ox, img_w - int(view_w_in_img)))
        oy = max(0, min(oy, img_h - int(view_h_in_img)))

        # (선택) 디버깅 로그
        # print(f"[CLICK-ZOOM] rel={rel:.3f} k={k:.2f} fit={fit_factor:.3f} "
        #       f"min={min_factor:.3f} -> factor={target_factor:.3f}")

        self._apply_zoom_and_pan(target_factor, ox, oy, label=label)

    def _apply_zoom_to_pixmap_for_camera_view(self, pm, *, label=None):
        """current_pixmap(pm)에서 확대/이동 상태대로 사각형을 잘라 반환."""
        label = label or getattr(self, "camera_view", None)
        if not label or pm is None or pm.isNull():
            return pm
        if not getattr(self, "user_zoom_locked", False):
            return pm

        vw, vh = label.width(), label.height()
        if vw <= 0 or vh <= 0:
            return pm

        img_w, img_h = pm.width(), pm.height()
        factor = max(1e-6, float(getattr(self, "zoom_factor", 1.0)))

        # "라벨 픽셀 수 / 배율" 만큼 원본에서 잘라온다
        view_w_in_img = max(1, int(vw / factor))
        view_h_in_img = max(1, int(vh / factor))

        ox = int(max(0, min(getattr(self, "offset_x", 0), img_w - view_w_in_img)))
        oy = int(max(0, min(getattr(self, "offset_y", 0), img_h - view_h_in_img)))

        # QPixmap 그대로 크롭
        sub = pm.copy(ox, oy, view_w_in_img, view_h_in_img)
        return sub

    def _redraw_detection_view(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QPainter, QPen, QColor, QPixmap

        pm = getattr(self, "current_pixmap", None)
        label = getattr(self, "camera_view", None)
        if pm is None or pm.isNull() or label is None:
            return

        # 라벨 크기만한 캔버스 생성
        canvas = QPixmap(label.size())
        canvas.fill(Qt.transparent)

        p = QPainter(canvas)
        p.setRenderHint(QPainter.Antialiasing)

        # 1) 먼저 이미지 그리기 (줌락 상태에 맞춰 서브뷰를 라벨에 fit)
        sub = self._apply_zoom_to_pixmap_for_camera_view(pm, label=label)
        # sub은 이미지 좌표. 라벨에 들어갈 사각형 계산
        img_w, img_h = pm.width(), pm.height()
        lbl_w, lbl_h = label.width(), label.height()
        pad_factor = float(getattr(self, "fit_view_padding_factor", 1.0))
        if getattr(self, "user_zoom_locked", False):
            factor = max(1e-6, float(getattr(self, "zoom_factor", 1.0)))
            view_w_in_img = int(max(1, lbl_w / factor))
            view_h_in_img = int(max(1, lbl_h / factor))
            scale = min(lbl_w / view_w_in_img, lbl_h / view_h_in_img) * pad_factor
            disp_w = int(view_w_in_img * scale)
            disp_h = int(view_h_in_img * scale)
        else:
            scale = min(lbl_w / img_w, lbl_h / img_h) * pad_factor
            disp_w = int(img_w * scale)
            disp_h = int(img_h * scale)

        pad_x = (lbl_w - disp_w) // 2
        pad_y = (lbl_h - disp_h) // 2
        p.drawPixmap(pad_x, pad_y, disp_w, disp_h, sub)

        # 2) Detection 결과 박스(이미 IMG 좌표라고 가정)
        pen = QPen(QColor(80, 220, 60), 2)  # 깔끔한 그린
        p.setPen(pen)
        for r in getattr(self, "crack_analysis_results", []) or []:
            rect = r.get("bbox")
            if not rect:
                continue
            qrect = self._img_rect_to_label_rect(rect, label=label, pm=pm)
            if qrect:
                p.drawRect(qrect)

        p.end()
        label.setPixmap(canvas)


    def _position_zoom_overlay_at(self, click_wpos, src_label):
        """클릭한 위젯(src_label)의 로컬 좌표(click_wpos)를 기준으로
        PIP 패널을 (가능하면) 클릭 지점에 중앙 정렬해서 놓는다."""
        panel = getattr(self, "_zoom_overlay_panel", None)
        if not panel or not src_label:
            return

        from PyQt5.QtCore import QRect

        host = panel.parentWidget() or self
        W = int(getattr(self, "click_overlay_width", 480))
        H = int(getattr(self, "click_overlay_height", 360))
        m = 6  # 바깥 여백

        # 클릭 위치를 host 좌표로 변환 (src_label 로컬 → host)
        anchor_host = src_label.mapTo(host, click_wpos)

        # 클릭 지점을 중심으로 두도록 배치
        x = anchor_host.x() - W // 2
        y = anchor_host.y() - H // 2

        # host 경계 내로 클램프
        rect = QRect(m, m, max(1, host.width() - 2 * m), max(1, host.height() - 2 * m))
        x = max(rect.left(), min(x, rect.right() - W))
        y = max(rect.top(), min(y, rect.bottom() - H))

        panel.resize(W, H)
        panel.move(x, y)
        panel.raise_()

        # 리사이즈 시 재배치할 수 있도록 앵커 저장(라벨 로컬 좌표 그대로 저장)
        self._zoom_overlay_anchor = (click_wpos, src_label)

    def _reposition_zoom_overlay(self):
        """host가 리사이즈될 때 기존 앵커(클릭 포인트)에 맞춰 재배치"""
        panel = getattr(self, "_zoom_overlay_panel", None)
        if not panel or not panel.isVisible():
            return
        anchor = getattr(self, "_zoom_overlay_anchor", None)
        if not anchor:
            return
        click_wpos, src_label = anchor
        if not src_label:
            return
        self._position_zoom_overlay_at(click_wpos, src_label)

    def _rect_roi_to_img(self, rect):
        """rect: (x1,y1,x2,y2) in ROI → IMG 좌표로 변환"""
        # segmentation 시 저장해둔 메타
        meta = getattr(self, "_seg_meta", None) or {}
        # ROI 사각형(원본 기준): (rx, ry, rw, rh)
        rx, ry, rw, rh = (meta.get("roi_rect") or (0, 0, 0, 0))
        # 세그 입력 전에 리사이즈했다면(예: 0.5배) 스케일을 되돌림
        sx, sy = (meta.get("scale") or (1.0, 1.0))
        # 회전이 있다면(보통 균열엔 0도) 역회전 처리(옵션)
        rot_deg = float(meta.get("rot_deg") or 0.0)
        rot_ctr = meta.get("rot_center")  # (cx, cy) in ROI

        x1, y1, x2, y2 = map(float, rect)
        # 1) 리사이즈 되돌리기
        if sx != 0 and sy != 0:
            x1 /= sx; x2 /= sx; y1 /= sy; y2 /= sy

        # 2) (옵션) 역회전
        if abs(rot_deg) > 1e-3 and rot_ctr:
            import cv2, numpy as np
            M = cv2.getRotationMatrix2D(rot_ctr, rot_deg, 1.0)
            Minv = cv2.invertAffineTransform(M)
            pts = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], np.float32)[None, ...]
            pts = cv2.transform(pts, Minv)[0]
            x1, y1 = float(pts[:,0].min()), float(pts[:,1].min())
            x2, y2 = float(pts[:,0].max()), float(pts[:,1].max())

        # 3) ROI 오프셋 더하기
        x1 += rx; x2 += rx; y1 += ry; y2 += ry

        return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

    def on_detection_view_clicked(self, wpos, label=None):
        """
        Detection view(예: camera_view)에서 사용자가 클릭했을 때 호출되는 핸들러.
        - 위젯 좌표(wpos)를 이미지 좌표로 변환
        - 클릭 근처 bbox를 찾고(필요 시 path 기반 보정)
        - 공통 렌더링 함수(_render_crack_crop_for_rect)를 통해 crack_view에 표시
        """
        label = label or getattr(self, "camera_view", None)
        pm = getattr(self, "current_pixmap", None)
        if label is None or pm is None or pm.isNull():
            return

        # 1) 위젯→이미지 좌표
        pos = self._map_widget_to_image(wpos, label=label)
        if not pos:
            return
        x, y = pos  # 이미지 좌표계

        # 2) 클릭점 기준 bbox
        try:
            rect = self._rect_from_click_or_nearest_bbox(x, y, search_radius=120, min_size=160)
        except TypeError:
            # 예전 시그니처(인자 2개) 대응
            rect = self._rect_from_click_or_nearest_bbox(x, y)

        if not rect:
            return

        # (옵션) path 기반 보정
        if hasattr(self, "_rect_from_path_mask"):
            try:
                r2 = self._rect_from_path_mask(rect)
                if r2:
                    rect = r2
            except Exception:
                pass

        # 3) 공통 렌더링 루틴 사용 → 수동 클릭 / 자동 선택 모두 동일한 표현
        self._render_crack_crop_for_rect(rect, click_x=x, click_y=y)

    def _render_crack_crop_for_rect(self, rect, click_x=None, click_y=None):
        """
        공통 크랙 뷰 렌더링 루틴.
        - rect: 이미지 좌표계의 (x1, y1, x2, y2)
        - click_x, click_y: 선택 기준 점(없으면 rect 중앙 사용)
        on_detection_view_clicked / _auto_select_and_show_longest_crack 양쪽에서 공통 호출.
        """
        from PyQt5.QtGui import QPainter, QPen, QColor, QFont, QPixmap
        from PyQt5.QtCore import Qt

        pm = getattr(self, "current_pixmap", None)
        if pm is None or pm.isNull() or not rect:
            return

        # 기본 rect / 클릭 위치 설정
        x1, y1, x2, y2 = map(int, rect)
        iw, ih = pm.width(), pm.height()

        if click_x is None or click_y is None:
            click_x = (x1 + x2) / 2.0
            click_y = (y1 + y2) / 2.0

        x = float(click_x)
        y = float(click_y)

        # 2.5) 동적 패딩(작은 박스 과도 여백 방지) – 기존 on_detection_view_clicked 로직 그대로
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad = int(max(4, min(24, round(max(bw, bh) * 0.06))))
        if max(bw, bh) < 64:  # 아주 작은 박스는 더 줄임
            pad = int(max(2, min(12, round(max(bw, bh) * 0.04))))

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(iw, x2 + pad)
        y2 = min(ih, y2 + pad)
        if x2 <= x1 or y2 <= y1:
            return

        # 3) 크롭
        crop = pm.copy(x1, y1, x2 - x1, y2 - y1)
        # 필요 시 코너 프레임 그리는 헬퍼가 있다면 여기에서 사용 가능
        # try:
        #     self._draw_crack_crop_frame(crop, style="corners")
        # except Exception:
        #     pass

        # 4) PIP 끄기 & 수동선택 모드(자동/수동 공통)
        try:
            self._hide_zoom_overlay()
        except Exception:
            pass
        self._crack_view_locked_until_next_run = False
        self.crack_view_mirroring_enabled = False

        # 5) crack view에 표시 (≤2cm: 3.0배, 그 외: 1.4배) – 기존 로직 그대로
        cv = getattr(self, "crack_view_label", None) or getattr(self, "crack_view", None)
        if not cv:
            return
        cw, ch = cv.width(), cv.height()
        if cw <= 0 or ch <= 0:
            return

        # 클릭된 bbox의 길이(mm) 가져와 스케일 결정
        length_mm = 0.0
        crack_id = None
        for c in (getattr(self, "crack_analysis_results", []) or []):
            try:
                bx1, by1, bx2, by2 = map(int, c.get("bbox", (0, 0, 0, 0)))
                # 클릭점 포함 우선
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    length_mm = float(c.get("length_mm") or 0.0)
                    crack_id = c.get("crack_id", None)
                    break
                # 교차하는 박스가 있으면 후보로
                if not (bx2 < x1 or by2 < y1 or bx1 > x2 or by1 > y2):
                    length_mm = max(length_mm, float(c.get("length_mm") or 0.0))
            except Exception:
                pass

        # 2cm(20mm) 이하 300%, 그 외 140%
        scale = 3.0 if length_mm <= 20.0 else 1.4

        target_w = int(crop.width() * scale)
        target_h = int(crop.height() * scale)

        # crack view 채움 한도(여백 유지)
        max_w, max_h = int(cw * 0.90), int(ch * 0.90)
        if target_w > max_w or target_h > max_h:
            s = min(max_w / max(1, target_w), max_h / max(1, target_h))
            target_w = max(1, int(target_w * s))
            target_h = max(1, int(target_h * s))

        # 너무 작게 보이면 최소 표시 크기 보장(가독성)
        MIN_DISP = 180
        if target_w < MIN_DISP and target_h < MIN_DISP:
            s = max(MIN_DISP / max(1, target_w), MIN_DISP / max(1, target_h))
            target_w = int(target_w * s)
            target_h = int(target_h * s)

        scaled = crop.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        # 검정 캔버스에 중앙 배치
        canvas = QPixmap(cw, ch)
        canvas.fill(QColor(0, 0, 0))
        p = QPainter(canvas)
        try:
            ix = (cw - scaled.width()) // 2
            iy = (ch - scaled.height()) // 2
            p.drawPixmap(ix, iy, scaled)

            # 2px 테두리
            pen = QPen(QColor(255, 255, 255))
            pen.setWidth(2)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRect(ix, iy, scaled.width() - 1, scaled.height() - 1)

            # (선택) 길이 라벨
            if length_mm > 0:
                f = QFont()
                f.setPointSize(12)
                f.setBold(True)
                p.setFont(f)
                p.setPen(QPen(QColor(255, 255, 255)))
                label_txt = (
                    f"{(length_mm / 10.0):.1f}cm"
                    if crack_id is None
                    else f"ID{crack_id}: {(length_mm / 10.0):.1f}cm"
                )
                tx = ix + 4
                ty = iy - 8 if (iy - 8) >= 16 else min(ch - 6, iy + scaled.height() + 18)
                p.drawText(tx, ty, label_txt)
        finally:
            p.end()

        cv.setScaledContents(False)
        cv.setAlignment(Qt.AlignCenter)
        cv.setPixmap(canvas)


    def _ensure_zoom_overlay_widgets(self):
        if getattr(self, "_zoom_overlay_panel", None):
            return
        self._install_global_esc()

        host = self.camera_view.parentWidget() if hasattr(self, "camera_view") else self
        panel = QFrame(host)
        panel.setObjectName("zoomPip")
        panel.setAttribute(Qt.WA_StyledBackground, True)
        panel.setStyleSheet("""
            QFrame#zoomPip {
                background: rgba(0,0,0,220);
                border: 1px solid rgba(255,255,255,90);
                border-radius: 8px;
            }
            QLabel#pipLabel { background: transparent; }
        """)
        panel.setVisible(False)

        lay = QVBoxLayout(panel)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        lbl = QLabel(panel)
        lbl.setObjectName("pipLabel")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setMinimumSize(80, 60)
        lay.addWidget(lbl, 1)

        # ✅ 여기서 마우스 이벤트 투명 처리 (lbl 먼저 만든 뒤)
        panel.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        self._zoom_overlay_panel = panel
        self._zoom_overlay_label = lbl

        old_resize = host.resizeEvent
        def _host_resized(ev):
            try:
                self._update_zoom_overlay_position()
            finally:
                if callable(old_resize):
                    old_resize(ev)
        host.resizeEvent = _host_resized

    def _update_zoom_overlay_position(self):
        """PIP를 camera_view의 우상단에 고정"""
        panel = getattr(self, "_zoom_overlay_panel", None)
        cam = getattr(self, "camera_view", None)
        if not panel or not cam:
            return
        W = int(getattr(self, "click_overlay_width", 480))
        H = int(getattr(self, "click_overlay_height", 360))
        m = 10  # margin

        panel.resize(W, H)
        # panel 부모는 camera_view의 부모이므로, camera_view의 좌상단을 그 부모 좌표로 변환
        top_left_in_parent = cam.pos()
        x = top_left_in_parent.x() + cam.width() - W - m
        y = top_left_in_parent.y() + m
        panel.move(x, y)
        panel.raise_()

    def _show_zoom_overlay(
        self, rect, *, click_wpos=None, src_label=None, use_path_box=True
    ):
        """검출 bbox(필요시 path_box) 전체를 여백과 비율 맞춰 PIP에 표시한다."""
        pm = getattr(self, "current_pixmap", None)
        if pm is None or pm.isNull():
            return

        self._ensure_zoom_overlay_widgets()

        img_w, img_h = pm.width(), pm.height()
        x1, y1, x2, y2 = rect
        x1 = max(0, min(x1, img_w - 1))
        x2 = max(0, min(x2, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        y2 = max(0, min(y2, img_h - 1))
        if x2 <= x1 or y2 <= y1:
            return

        # 1) 아주 길쭉한 크랙이면 path_mask로 bbox를 조여서 빈 공간 최소화
        if use_path_box and hasattr(self, "_rect_from_path_mask"):
            rect2 = self._rect_from_path_mask((x1, y1, x2, y2))
            if rect2:
                x1, y1, x2, y2 = rect2

        bw, bh = (x2 - x1), (y2 - y1)
        if bw <= 0 or bh <= 0:
            return

        # 2) 크기 비례 여백(너무 과하지 않게 클램프)
        bigger = max(bw, bh)
        margin = int(max(8, min(64, bigger * 0.15)))
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(img_w - 1, x2 + margin)
        y2 = min(img_h - 1, y2 + margin)
        bw, bh = (x2 - x1), (y2 - y1)
        if bw <= 0 or bh <= 0:
            return

        # 3) 크롭 & 오버레이 라벨에 비율 유지로 채우기
        crop = pm.copy(x1, y1, bw, bh)

        W = int(getattr(self, "click_overlay_width", 480))
        H = int(getattr(self, "click_overlay_height", 360))
        lbl = getattr(self, "_zoom_overlay_label", None)
        pip = getattr(self, "_zoom_overlay_panel", None)
        if not lbl or not pip:
            return

        inner_w = max(1, W - 12)  # 좌우/상하 패딩 감안
        inner_h = max(1, H - 12)
        lbl.setPixmap(
            crop.scaled(inner_w, inner_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

        # 4) 오버레이 보이기 & 위치(클릭 지점 기준 배치만)
        pip.setVisible(True)
        if click_wpos is not None and src_label is not None:
            self._position_zoom_overlay_at(click_wpos, src_label)
        else:
            self._reposition_zoom_overlay()
        pip.raise_()

    def _hide_zoom_overlay(self):
        p = getattr(self, "_zoom_overlay_panel", None)
        if p and p.isVisible():
            p.hide()

    def reset_view_to_fit(self):
        """줌 해제 후 보통의 전체보기로."""
        self.user_zoom_locked = False
        self.pause_display = False
        if getattr(self, "current_pixmap", None) and getattr(self, "camera_view", None):
            self.camera_view.setPixmap(
                self.current_pixmap.scaled(self.camera_view.size(),
                                        Qt.KeepAspectRatio,
                                        Qt.SmoothTransformation)
            )

    def reset_click_zoom(self):
        self.user_zoom_locked = False
        self.pause_display = False
        # 기본 상태로
        self.zoom_factor = 1.0
        self.offset_x = self.offset_y = 0

        # 오버레이도 끔
        try:
            self._hide_zoom_overlay()
        except Exception:
            pass

        # 안전하게 화면 갱신
        try:
            if hasattr(self, "reset_view_to_fit"):
                # 문제가 있어도 죽지 않게
                try:
                    self.reset_view_to_fit()
                    return
                except Exception as e:
                    print(f"[CLICK-ZOOM] reset_view_to_fit warn: {e}")
            # fallback
            if hasattr(self, "_redraw_detection_view"):
                self._redraw_detection_view()
            elif hasattr(self, "update_display"):
                self.update_display()
        except Exception as e:
            print(f"[CLICK-ZOOM] safe reset warn: {e}")

    # ----- Crack 확대 기능 끝 -----

    # main_app.py의 MainApp 클래스 내부에 추가

    def _bind_ocr_dialog_views(self):
        # ensure serial editor is attached into dialog layout
        try:
            dlg = getattr(self, "trocr_dialog", None)
            sne = getattr(self, "serial_editor", None)
            if dlg and sne:
                if dlg.layout() is None:
                    from PyQt5.QtWidgets import QVBoxLayout
                    L = QVBoxLayout(dlg); L.setContentsMargins(10,10,10,10); L.setSpacing(8)
                else:
                    L = dlg.layout()
                if sne.parent() is not dlg:
                    sne.setParent(dlg)
                # 중복 추가 방지: 레이아웃 안에 없으면 addWidget
                present=False
                for i2 in range(L.count()):
                    if L.itemAt(i2) and L.itemAt(i2).widget() is sne:
                        present=True; break
                if not present:
                    L.addWidget(sne)
        except Exception as e:
            print(f"[SNE] layout attach fail: {e}", flush=True)
        from PyQt5.QtWidgets import QLabel

        d = self.trocr_result_container_dialog
        self._ocr_front_view = d.findChild(QLabel, "ocr_view")
        self._ocr_back_view = d.findChild(QLabel, "ocr_view_2")

        if not self._ocr_front_view or not self._ocr_back_view:
            print("[WARN] Could not bind one or both OCR dialog views.")

        # (추가) 라벨 기본 속성 보장: 최소 크기/스케일/정렬
        for lab in (self._ocr_front_view, self._ocr_back_view):
            if lab:
                # 너무 작게 나오면 넉넉히 확보 (필요 시 조정 가능)
                lab.setMinimumSize(320, 100)
                lab.setScaledContents(True)  # 0크기 → 이후 크기 확정 시 자동 채움
                lab.setAlignment(Qt.AlignCenter)

    def _set_label_image(self, label, bgr):
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QImage, QPixmap

        if label is None or bgr is None:
            return
        try:
            h, w = bgr.shape[:2]
            # BGR 이미지를 QImage로 변환
            qimg = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format_BGR888)
            pixmap = QPixmap.fromImage(qimg)
            # 라벨 크기에 맞춰 비율을 유지하며 스케일링
            scaled_pixmap = pixmap.scaled(
                label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            label.setPixmap(scaled_pixmap)
        except Exception as e:
            print(f"Failed to set label image: {e}")

    def _set_label_image_safe(self, label, bgr):
        """라벨 크기가 0일 때/환경에 따라 BGR888 문제를 피하기 위해 RGB888로 안전 표시"""
        import cv2
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QImage, QPixmap

        if label is None or bgr is None:
            return
        if not hasattr(bgr, "shape"):
            return

        h, w = bgr.shape[:2]
        if h == 0 or w == 0:
            print("[OCR IMG] empty bgr", flush=True)
            return

        # 환경 호환을 위해 RGB로 변환
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
        pm = QPixmap.fromImage(qimg)

        # 라벨이 아직 0크기일 수 있으므로 방어적으로 처리
        if label.width() <= 1 or label.height() <= 1:
            label.setScaledContents(True)
            label.setPixmap(pm)
        else:
            label.setPixmap(
                pm.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )

        label.setVisible(True)
        label.update()

    def _safe_crop(self, img, x, y, w, h):
        if img is None:
            return None
        H, W = img.shape[:2]
        x1 = max(0, min(int(x), W))
        y1 = max(0, min(int(y), H))
        x2 = max(0, min(int(x + w), W))
        y2 = max(0, min(int(y + h), H))
        if x2 <= x1 or y2 <= y1:
            return None
        return img[y1:y2, x1:x2].copy()

    def compute_and_update_purity(self, use_overlay: bool = True):
        # 완전 비활성화
        self.last_purity_score = None
        if not getattr(self, "purity_enabled", False):
            return

    def _set_camera_preview(self, on: bool):
        """좌하단 'Camera View' 프리뷰 보이기/숨기기"""
        self.camera_preview_enabled = bool(on)
        if self.preview_view:
            self.preview_view.setVisible(self.camera_preview_enabled)
        if self.preview_title:
            self.preview_title.setVisible(self.camera_preview_enabled)

    def _display_in_camera_preview(self, frame_bgr):
        """받은 BGR 프레임을 좌하단 프리뷰(크랙뷰2)에만 출력"""
        if not (
            self.camera_preview_enabled and self.preview_view and frame_bgr is not None
        ):
            return
        try:
            import cv2
            from PyQt5.QtGui import QImage, QPixmap

            h, w = frame_bgr.shape[:2]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            pm = QPixmap.fromImage(qimg)
            self.preview_view.setPixmap(
                pm.scaled(
                    self.preview_view.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        except Exception as e:
            print(f"[PREVIEW] display error: {e}")

    def _titlebar_doubleclick_maximize(self, widget):
        from PyQt5.QtCore import Qt

        getattr(widget, "mouseDoubleClickEvent", None)

        def dbl(ev):
            if ev.button() == Qt.LeftButton:
                if self.isMaximized():
                    self.showNormal()
                    if hasattr(self, "btn_max"):
                        self.btn_max.setText("▢")
                else:
                    self.showMaximized()
                    if hasattr(self, "btn_max"):
                        self.btn_max.setText("❐")
                ev.accept()

        widget.mouseDoubleClickEvent = dbl

    # setup_ui 마지막에 호출:
    # self._titlebar_doubleclick_maximize(self.nepes_logo)

    def _titlebar_drag_enable(self, widget):
        from PyQt5.QtCore import QPoint, Qt

        self._drag_active = False
        self._drag_pos = QPoint()

        def mousePressEvent(ev):
            if ev.button() == Qt.LeftButton:
                self._drag_active = True
                self._drag_pos = ev.globalPos() - self.frameGeometry().topLeft()
                ev.accept()

        def mouseMoveEvent(ev):
            if self._drag_active and ev.buttons() & Qt.LeftButton:
                self.move(ev.globalPos() - self._drag_pos)
                ev.accept()

        def mouseReleaseEvent(ev):
            self._drag_active = False
            ev.accept()

        widget.mousePressEvent = mousePressEvent
        widget.mouseMoveEvent = mouseMoveEvent
        widget.mouseReleaseEvent = mouseReleaseEvent

    def _install_purity_panel_from_ui(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget

        # ── Purity 비활성화: 패널 만들지 않고 Crack View만 활성 ──
        if not getattr(self, "purity_enabled", False):
            # 남아있을 수 있는 Purity 위젯/패널 숨김
            p = getattr(self, "purityPanel", None)
            if p: p.hide()
            for name in ("lbl_purity_title", "lbl_purity_image", "pbar_purity"):
                w = getattr(self, name, None)
                if w: w.hide()

            cv = getattr(self, "crack_view", None)
            if cv:
                cv.show()
                cv.raise_()
            return

        # ── (Purity가 켜진 경우에만) 패널 생성 ──
        target = getattr(self, "crack_view", None)
        if target is None:
            print("[PURITY] crack_view not found")
            return

        parent = target.parentWidget()
        geom = target.geometry()

        self.purityPanel = QWidget(parent)
        self.purityPanel.setGeometry(geom)
        self.purityPanel.setAttribute(Qt.WA_StyledBackground, True)
        self.purityPanel.setStyleSheet("background:#111; border-radius:8px;")
        self.purityPanel.show()
        self.purityPanel.raise_()

        v = QVBoxLayout(self.purityPanel)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)

        self.lbl_purity_title = QLabel("Carrier Purity Score", self.purityPanel)
        self.lbl_purity_title.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.lbl_purity_title.setStyleSheet("color:#ddd; font-weight:700;")

        self.lbl_purity_image = QLabel(self.purityPanel)
        self.lbl_purity_image.setAlignment(Qt.AlignCenter)
        self.lbl_purity_image.setMinimumHeight(220)
        self.lbl_purity_image.setStyleSheet("background:#000; border-radius:6px;")

        self.pbar_purity = QProgressBar(self.purityPanel)
        self.pbar_purity.setRange(0, 100)
        self.pbar_purity.setTextVisible(True)
        self.pbar_purity.setFormat("%p%")

        v.addWidget(self.lbl_purity_title, 0)
        v.addWidget(self.lbl_purity_image, 1)
        v.addWidget(self.pbar_purity, 0)

        # ⛔️ 더 이상 crack_view를 숨기지 않습니다.
        # target.hide()  # ← 제거!

    def _update_purity_panel(
        self, score: float, overlay_bgr=None, *, base_bgr=None, wafer_circle=None
    ):
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QImage, QPainter, QPixmap

        if not hasattr(self, "pbar_purity"):
            self._install_purity_panel_from_ui()

        grade, band, bar_color, badge_bg, badge_fg, border_c = self._purity_grade_info(
            score
        )
        v = int(max(0, min(100, self._f32(score, 0.0))))
        self.pbar_purity.setValue(v)
        self.pbar_purity.setFormat(f"{v}% · Grade {grade}")
        self.pbar_purity.setStyleSheet(
            f"""
            QProgressBar {{
                background:#232629; color:#e6e6e6; border:1px solid #3a3f44;
                border-radius:8px; text-align:center; padding:2px;
            }}
            QProgressBar::chunk {{ background:{bar_color}; border-radius:8px; }}
        """
        )

        # 썸네일 소스: 오버레이가 있으면 오버레이, 없으면 클린 베이스
        show_bgr = None
        if self._is_np_img(overlay_bgr):
            show_bgr = overlay_bgr
        elif self._is_np_img(base_bgr):
            show_bgr = base_bgr
        elif self._is_np_img(getattr(self, "last_contam_overlay", None)):
            show_bgr = self.last_contam_overlay
        elif self._is_np_img(getattr(self, "cached_bgr_clean", None)):
            show_bgr = self.cached_bgr_clean
        else:
            return

        # (옵션) 웨이퍼 원 밖 블랙 마스킹
        try:
            if wafer_circle:
                show_bgr = (
                    self._compose_carrier_overlay_thumbnail(
                        show_bgr,
                        overlay_bgr=None,
                        wafer_circle=wafer_circle,
                        out_size=None,
                    )
                    or show_bgr
                )
        except Exception as e:
            print(f"[PURITY] compose thumb warn: {e}")

        # 라벨에 레터박스 중앙 배치
        try:
            import cv2

            Lw, Lh = self.lbl_purity_image.width(), self.lbl_purity_image.height()
            if Lw <= 0 or Lh <= 0:
                Lw, Lh = 640, 240
            rgb = cv2.cvtColor(show_bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
            src_pm = QPixmap.fromImage(qimg)
            scaled = src_pm.scaled(Lw, Lh, Qt.KeepAspectRatio, Qt.SmoothTransformation)

            canvas = QPixmap(Lw, Lh)
            canvas.fill(Qt.black)
            p = QPainter(canvas)
            p.drawPixmap(
                (Lw - scaled.width()) // 2, (Lh - scaled.height()) // 2, scaled
            )
            p.end()
            self.lbl_purity_image.setPixmap(canvas)
        except Exception as e:
            print(f"[PURITY] thumbnail warn: {e}")

    def _ensure_purity_panel(self):
        self._install_purity_panel_from_ui()

    # ===== [PATCH] _on_toggle_admin_mode (inside MainApp) =====
    def _on_toggle_admin_mode(self, checked: bool):
        # 단순 권한 버튼 enable/disable만 유지
        self.act_admin_settings.setEnabled(bool(checked))
        # 즉시 반영 로직은 유지
        if checked:
            try: self._apply_admin_settings_now()
            except Exception: pass


    def _open_admin_settings_dialog(self):
        d = AdminSettingsDialog(self, self.settings)
        if d.exec_() == QDialog.Accepted:
            d.save()
            self._apply_admin_settings_now()  # 변경사항 즉시 반영

    # === 설정 값 접근/반영 Helper ===
    def _get_enforce_front_bt(self) -> str:
        return (self.settings.value("admin/enforce_front_bt", "ANY") or "ANY").upper()

    def _get_crack_threshold_cm(self) -> float:
        try:
            return float(self.settings.value("admin/crack_threshold_cm", 5.0))
        except Exception:
            return 5.0

    def _apply_admin_settings_now(self):
        # 기존 로직 유지
        try:
            self.update_final_decision()
        except Exception:
            pass
        # contam params 반영
        try:
            self.contam_params.z_thresh = float(
                self.settings.value("contam/z_thresh", self.contam_params.z_thresh)
            )
            self.contam_params.min_defect_d_mm = float(
                self.settings.value(
                    "contam/min_defect_d_mm", self.contam_params.min_defect_d_mm
                )
            )
        except Exception:
            pass
        self._refresh_bbox_colors_and_redraw()

    # ===== [PATCH] ensure defaults (inside MainApp) =====
    def _ensure_admin_defaults(self):
        s = self.settings
        if s.value("admin/enforce_front_bt", None) is None:
            s.setValue("admin/enforce_front_bt", "ANY")
        if s.value("admin/crack_threshold_cm", None) is None:
            s.setValue("admin/crack_threshold_cm", 5.0)
        # migrate plaintext → hashed (once)
        salt, phash = settings_get_hashed_pw(s)
        if salt is None or phash is None:
            legacy = s.value("admin/password", None)
            settings_set_hashed_pw(s, (legacy if legacy else "admin"))
        s.sync()
    # ===== [PATCH] unified secured opener (inside MainApp) =====
    def request_admin_and_open_settings(self):
        print("[ADMIN] request_admin_and_open_settings()", flush=True)
        """Password-gated opening of AdminSettingsDialog from anywhere."""
        # 잠금(오입력) 관리: 메모리 베이스
        if not hasattr(self, "_pw_fail_count"):
            self._pw_fail_count = 0
        if not hasattr(self, "_pw_lock_until"):
            self._pw_lock_until = 0.0

        now = time.time()
        if now < self._pw_lock_until:
            wait = int(self._pw_lock_until - now)
            QMessageBox.warning(self, "Locked",
                                f"Too many failed attempts. Try again in {wait} sec.")
            return

        pw, ok = QInputDialog.getText(self, "Admin Login", "Password:",
                                    echo=QLineEdit.Password)
        if not ok:
            try: self._toast("취소되었습니다.", ok=False, msec=900)
            except Exception: pass
            return

        if is_capslock_on():
            # 참고 안내(플랫폼 확정 판별은 생략)
            QMessageBox.information(self, "Notice",
                                    "CapsLock이 켜져 있을 수 있습니다. 비밀번호를 다시 확인하세요.")

        if not settings_verify_password(self.settings, pw):
            self._pw_fail_count += 1
            remain = max(0, 3 - self._pw_fail_count)
            if remain == 0:
                self._pw_lock_until = time.time() + 60  # 60초 잠금
                self._pw_fail_count = 0
                QMessageBox.warning(self, "Access denied",
                                    "Wrong password. Login locked for 60 seconds.")
            else:
                QMessageBox.warning(self, "Access denied",
                                    f"Wrong password. {remain} attempt(s) left.")
            return

        # 성공
        self._pw_fail_count = 0
        self._pw_lock_until = 0.0
        d = AdminSettingsDialog(self, self.settings)
        if d.exec_() == QDialog.Accepted:
            d.save()
            self._apply_admin_settings_now()
            try: self._toast("설정을 저장했습니다.", ok=True, msec=900)
            except Exception: pass


    ################################################## --- Admin 기본값 심기 ---

    def _restore_start_button_after_close(self):
        # OSK 숨김 등 기존 처리 유지
        self._hide_osk()
        self._ocr_popup_shown = False
        # 버튼을 'Start Process'로 복구
        if hasattr(self, "btn_toggle_yolo"):
            try:
                self.btn_toggle_yolo.blockSignals(True)
                self.btn_toggle_yolo.setEnabled(True)
                self.btn_toggle_yolo.setChecked(False)
                self.btn_toggle_yolo.setText("Start Process")
            finally:
                self.btn_toggle_yolo.blockSignals(False)

        # 메인 Detection View는 결과 오버레이를 '그대로 유지' (정지)
        # [추가] 내부 상태를 '대기'로 확정 (핵심)
        self._pipeline_running = False
        self.yolo_enabled = False
        self._auto_seg_blocked = True   # Start 전에는 세그 금지

        self.pause_display = True
        self._set_camera_preview(True)

    # ===== Topbar font to Sans Bold ==========================================
    def _apply_topbar_sans_bold(self):
        from PyQt5.QtGui import QFontDatabase, QFont
        from PyQt5.QtWidgets import QLabel, QPushButton, QToolButton, QWidget

        families = QFontDatabase().families()
        # 'Sans' 계열 우선 탐색(환경별 폴백 포함)
        cand = ("Noto Sans KR", "Noto Sans", "Apple SD Gothic Neo", "Malgun Gothic",
                "NanumGothic", "DejaVu Sans", "Sans")
        family = next((f for f in cand if f in families), "Sans")

        # Title(크게), 버튼/칩(조금 작게)
        f_title = QFont(family); f_title.setBold(True); f_title.setPointSizeF(18.0)
        f_chip  = QFont(family); f_chip.setBold(True);  f_chip.setPointSizeF(14.0)

        # ① Title
        targets = []
        # 우선 objectName 우회(있으면 가장 정확)
        for name in ("lbl_title", "_topbar_title_label", "titleLabel"):
            w = self.findChild(QWidget, name)
            if w: targets.append(("title", w))
        # 없으면 텍스트 매칭
        if not targets:
            for w in self.findChildren(QLabel):
                if "AI Detection of Carrier Crack" in (w.text() or ""):
                    targets.append(("title", w)); break

        # ② Setting 버튼
        for name in ("btn_settings", "_settings_button"):
            w = self.findChild(QWidget, name)
            if w: targets.append(("chip", w))
        if not any(t for t,_ in targets if t == "chip"):
            for w in list(self.findChildren(QPushButton)) + list(self.findChildren(QToolButton)):
                if (w.text() or "").strip().lower() in ("setting", "settings"):
                    targets.append(("chip", w)); break

        # ③ 12" Carrier 배지/칩
        for name in ("chip_carrier", "btn_carrier_chip", "lbl_carrier_chip"):
            w = self.findChild(QWidget, name)
            if w: targets.append(("chip", w))
        if not any(t for t,_ in targets if t == "chip"):
            for w in list(self.findChildren(QLabel)) + list(self.findChildren(QPushButton)) + list(self.findChildren(QToolButton)):
                if '12"' in getattr(w, "text", lambda: "")():
                    targets.append(("chip", w)); break

        # 폰트 적용
        for kind, w in targets:
            try:
                w.setFont(f_title if kind == "title" else f_chip)
            except Exception:
                pass

        # Topbar 컨테이너가 있으면 전체 굵기 맞춤(아이콘/메뉴 대비)
        for name in ("topbar", "_topbar"):
            tb = self.findChild(QWidget, name)
            if tb:
                g = QFont(family); g.setBold(True)
                tb.setFont(g)
                break

    def _normalize_serial_prefix(self, s: str) -> str:
        """
        어떤 문자열이 들어와도 항상 'N-YYYY-MM-B/T-NNN' 꼴의
        'N-' prefix로 맞추도록 강제 정규화.
        """
        s = (s or "").strip().upper()
        if not s:
            return ""

        # 이미 N-으로 시작하면 그대로 사용
        if s.startswith("N-"):
            return s

        # 앞 블록은 버리고 N-로 교체
        parts = s.split("-", 1)
        if len(parts) == 2:
            # 'X-2019-11-B-021' 같은 경우 → 'N-2019-11-B-021'
            return "N-" + parts[1]

        # 하이픈이 전혀 없는 이상 케이스면 그냥 앞에 N- 붙여줌
        # (이 케이스는 거의 없겠지만 방어 코딩)
        return "N-" + s

    def get_serial_text(self) -> str:
        if hasattr(self, "serial_editor"):
            s = self.serial_editor.to_serial_string()
        elif hasattr(self, "dialog_ocr_text_edit_2"):
            s = self.dialog_ocr_text_edit_2.toPlainText().strip()
        else:
            s = ""
        # ★ 항상 N- prefix 강제
        return self._normalize_serial_prefix(s)

    # MainApp 내부: 기존 _extract_slots10_from_text_and_confs 전체 교체

    def setup_table_colors(self):
        """prev_table 설정 - 편집 가능, 폰트 크기 조정, 첫 번째 행 색상 구분, 중앙 정렬, 행 번호 오름차순"""
        from PyQt5.QtGui import QColor  # FIX: 로컬 import
        from PyQt5.QtWidgets import QAbstractItemView  # FIX: 로컬 import

        if hasattr(self, "prev_table"):
            self.prev_table.setEditTriggers(
                QAbstractItemView.EditTrigger.DoubleClicked
                | QAbstractItemView.EditTrigger.EditKeyPressed
            )
            font = self.prev_table.font()
            font.setPointSize(font.pointSize() + 1)
            self.prev_table.setFont(font)
            self.prev_table.verticalHeader().setDefaultAlignment(
                Qt.AlignmentFlag.AlignCenter
            )
            for row in range(self.prev_table.rowCount()):
                for col in range(self.prev_table.columnCount()):
                    item = self.prev_table.item(row, col)
                    if item:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            final_decision_item = self.prev_table.item(0, 4)
            if final_decision_item:
                decision_text = final_decision_item.text().upper()
                color = (
                    QColor(144, 238, 144)
                    if decision_text == "PASS"
                    else QColor(255, 165, 0)
                )
                for col in range(self.prev_table.columnCount()):
                    item = self.prev_table.item(0, col)
                    if item:
                        item.setBackground(color)


    def _set_mes_state(
        self, state: str, cid_hint: str = "", *, force_refresh: bool = False
    ) -> None:
        """
        state: {"checking", "yes", "no", "unknown"}
        - 라벨( lbl_mes_chip ) 텍스트/스타일/툴팁 갱신
        - OK 버튼( dialog_close_checkbox_2 ) 활성화/비활성
        - force_refresh=True 면 즉시 repaint/processEvents
        """
        chip = getattr(self, "lbl_mes_chip", None)
        okbtn = getattr(self, "dialog_close_checkbox_2", None)
        if chip is None:
            return

        if getattr(self, "_mes_verified_cycle", False) and not force_refresh:
            return

        if not isinstance(cid_hint, str):
            cid_hint = str(cid_hint) if cid_hint is not None else ""

        if state == "checking":
            txt = "MES:조회중"
            css = (
                "QLabel{ padding:2px 8px; border-radius:6px;"
                "background:#E3F2FD; color:#0D47A1; font-weight:700;"
                "border:1px solid #90CAF9; }"
            )
            tip = "서버 조회 중"
            ok_enabled = False

        elif state == "yes":
            txt = "MES: 있음"
            css = (
                "QLabel{ padding:2px 8px; border-radius:6px;"
                "background:#E8F5E9; color:#1B5E20; font-weight:700;"
                "border:1px solid #A5D6A7; }"
            )
            tip = f"서버 확인됨 (키: {cid_hint})" if cid_hint else ""
            ok_enabled = True

        elif state == "no":
            txt = "MES: 없음"
            css = (
                "QLabel{ padding:2px 8px; border-radius:6px;"
                "background:#FFEBEE; color:#B71C1C; font-weight:700;"
                "border:1px solid #EF9A9A; }"
            )
            tip = "서버에 동일한 ID(숫자부) 없음"
            ok_enabled = False

        else:  # "unknown"
            txt = "MES: —"
            css = (
                "QLabel{ padding:2px 8px; border-radius:6px;"
                "background:#ECEFF1; color:#455A64; font-weight:700;"
                "border:1px solid #CFD8DC; }"
            )
            tip = "MES 연결 만료/일시 오류. 잠시 후 자동 재시도."
            ok_enabled = False

        if chip.text() != txt:
            chip.setText(txt)
        chip.setStyleSheet(css)
        chip.setToolTip(tip)
        if okbtn is not None:
            okbtn.setEnabled(ok_enabled)

        try:
            chip.raise_()
            if hasattr(self, "mesPanel") and self.mesPanel is not None:
                self.mesPanel.raise_()
        except Exception:
            pass

        if force_refresh:
                    # repaint()만 해도 충분하지만, 사실 이것도 없어도 함수 리턴 후 즉시 반영됩니다.
                    chip.repaint() 
                    # processEvents()는 절대 삭제!

    def _toast(self, text: str, ok: bool = True, msec: int = 1200, parent=None):

        p = parent or getattr(self, "trocr_result_container_dialog", self)
        box = QFrame(p)
        box.setObjectName("toastBox")
        box.setStyleSheet(
            """
            #toastBox { background: rgba(30,30,30,210); border-radius: 8px; }
            #toastBox QLabel { color: white; padding: 10px 14px; font-weight: 600; }
        """
        )
        lab = QLabel(("✅ " if ok else "⚠️ ") + text, box)
        lab.adjustSize()

        m = lab.contentsMargins()
        w = lab.sizeHint().width() + m.left() + m.right()
        h = lab.sizeHint().height() + m.top() + m.bottom()
        box.resize(w, h)

        try:
            pr = p.rect()
            box.move((pr.width() - box.width()) // 2, 12)
        except Exception:
            pass

        box.show()
        box.raise_()
        QTimer.singleShot(int(msec), box.close)

    # === [REPLACE] 기존 _persist_and_send =========================================
    # === [REPLACE] 기존 _persist_and_send =========================================
    def _persist_and_send(self, serial: str):
        """
        - UI 히스토리만 즉시 반영
        - 서버 전송은 '단일 루트': Snowflake(동기/스레드 내) → FTP(jpeg_bytes 큐) 로만 진행
        """
        from PyQt5.QtCore import Qt, QTimer
        from PyQt5.QtWidgets import QTableWidgetItem
        import datetime
        import numpy as np
        import cv2

        # 0) 표시용 직전 값/페이로드 준비(필요시 유지)
        payload = self._build_tx_payload(serial) if hasattr(self, "_build_tx_payload") else {}
        # 표시용 필드
        dt_local = payload.get("report_datetime_local", "")
        serial   = (payload.get("serial_number", "") or serial or "").strip().upper()
        proc_no  = payload.get("process_number", "-")
        try:
            length  = f"{float(payload.get('longest_crack_cm', 0.0)):.1f}"
        except Exception:
            length  = "0.0"

        # 1) 히스토리 테이블 반영 (UI 스레드 내)
        t = getattr(self, "prev_table", None)
        if t:
            self._ensure_history_table_ready()
            display_id = str(self._display_seq_counter)
            self._display_seq_counter += 1

            t.insertRow(0)
            cells = [display_id, dt_local, serial, proc_no, length]
            for c, val in enumerate(cells):
                it = QTableWidgetItem(str(val))
                it.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
                t.setItem(0, c, it)

            if t.rowCount() > 1:
                self._style_history_row(1, latest=False)
            self._style_history_row(0, latest=True)
            t.clearSelection(); t.selectRow(0); t.scrollToTop()
            try:
                if hasattr(self, "_empty_grid_overlay"):
                    self._empty_grid_overlay.setEnabled(t.rowCount() == 0)
            except Exception:
                pass
            # ✅ 이벤트 루프 한 턴 뒤 파란 하이라이트를 다시 강제 적용
            QTimer.singleShot(0, self._apply_history_latest_highlight)

        # 2) 공통 ID 생성 (파일명·참조키)
        ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
        common_id = f"{DEVICE_NUM}{ts}"
        self.current_run_id = common_id  # 필요 시 UI/GUID 갱신용

        # 3) Snowflake 전송 (예외는 로그만)
        try:
            ok_sf = self._send_data_to_snowflake_with_common_id(common_id)
            print("[TX] Snowflake 전송", "성공" if ok_sf else "실패")
        except Exception as e:
            print(f"[TX] Snowflake 예외: {e}")

        # 4) JPEG bytes 생성 (processed_roi_bgr → .jpg bytes)
        jpeg_bytes = None
        try:
            bgr = getattr(self, "processed_roi_bgr", None)
            if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
                print("[JPEG] processed_roi_bgr is empty")
            else:
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    jpeg_bytes = buf.tobytes()
                else:
                    print("[JPEG] imencode failed")
        except Exception as e:
            print(f"[JPEG] build error: {e}")

        # 5) FTP 큐 적재 (jpeg_bytes 필수) → 드레인 시작
        if jpeg_bytes and getattr(self, "ftp_handler", None):
            self.server_transmission_queue.append({
                "rec_id": common_id,
                "jpeg_bytes": jpeg_bytes,
                "filename": f"{common_id}.jpg",
            })
            print(f"[TX-QUEUE] enqueue jpeg_bytes ({len(jpeg_bytes)} bytes), size={len(self.server_transmission_queue)}")
            if not self.server_transmission_in_progress:
                QTimer.singleShot(0, self._process_next_request)
        else:
            print("[FTP] handler 미초기화 또는 jpeg_bytes 없음 → 큐 적재 스킵")

        # 6) 사용자 알림
        self._toast(
            "기록 완료 (서버 전송 중…)", ok=True, msec=900,
            parent=getattr(self, "trocr_result_container_dialog", None)
        )


    # === [ADD] 전송용 페이로드 빌더/유틸 ==========================================
    def _build_tx_payload(self, serial: str) -> dict:
        """
        Snowflake/FTP 공용 전송 페이로드 구성.
        - UI 표준형(serial_number) + DB 포맷(carrier_id) 동시 포함
        - longest_crack_cm, model_carrier_id, sw_version 포함
        """
        from datetime import datetime
        import time, hashlib, os

        ui_serial  = self._normalize_serial(serial or "")
        mes_serial = self._serial_to_mes(ui_serial)

        dt_local   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dt_utc_iso = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

        # 길이(cm)
        try:
            max_mm = 0.0
            if getattr(self, "crack_analysis_results", None):
                mm_vals = [float(c.get("length_mm", 0.0)) for c in self.crack_analysis_results]
                if mm_vals: max_mm = max(mm_vals)
            if max_mm <= 0.0:
                max_mm = float(getattr(self, "latest_crack_length_mm", 0.0) or 0.0)
            length_cm = round(max_mm / 10.0, 2)
        except Exception:
            length_cm = 0.0

        proc_no = getattr(self, "current_process_no", None)
        proc_no = str(proc_no) if proc_no is not None else PROCESS_NUMBER

        # 멱등키
        rec_id = getattr(self, "last_record_id", "") or getattr(self, "record_seq", "") or getattr(self, "record_id", "")
        if not rec_id:
            key = f"{mes_serial}|{dt_utc_iso}"
            rec_id = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]

        save_path = getattr(self, "_last_save_path", None)
        if save_path and (not os.path.isfile(save_path)):
            save_path = None

        model_carrier_id = getattr(self, "last_ocr_result", None)
        if isinstance(model_carrier_id, str):
            model_carrier_id = model_carrier_id.strip() or None
        sw_ver = getattr(self, "sw_version_str", None) or "ver0.2"

        return {
            "record_id": rec_id,
            "report_datetime_local": dt_local,
            "report_datetime_utc": dt_utc_iso,

            # ★ 핵심: UI vs DB 이원화
            "serial_number": ui_serial,   # UI용
            "carrier_id": mes_serial,     # DB용

            "process_number": proc_no,
            "device_num": getattr(self, "device_num", None) or getattr(self, "DEVICE_NUM", None) or DEVICE_NUM,
            "longest_crack_cm": float(length_cm),

            # ReportData 확장 필드
            "model_carrier_id": model_carrier_id,
            "sw_version": sw_ver,

            "save_path": save_path,
        }

    # ---- History ID helpers (minimal) ------------------------------------
    def _alloc_history_id(self) -> int:
        try:
            self.history_next_id = int(getattr(self, "history_next_id", 1))
        except Exception:
            self.history_next_id = 1
        v = self.history_next_id
        self.history_next_id = v + 1
        return v
    def _hist_tbl(self):
        return (getattr(self, "tbl_history", None)
                or getattr(self, "history_table", None)
                or getattr(self, "prev_table", None))

    def _hist_col_idx(self, header_key: str = "ID"):
        """헤더 텍스트로 컬럼 찾기(대/소문자·언더스코어·공백 무시, 접두 매칭)."""
        import re
        tbl = self._hist_tbl()
        if not tbl:
            return None
        want = re.sub(r"[^a-z0-9]", "", (header_key or "").lower())
        for c in range(tbl.columnCount()):
            hi = tbl.horizontalHeaderItem(c)
            if not hi:
                continue
            got = re.sub(r"[^a-z0-9]", "", (hi.text() or "").lower())
            if got.startswith(want):
                return c
        return 0  # 폴백

    def _hist_running_row(self):
        """실행중 프리-행 있으면 그 인덱스, 없으면 맨 윗행(있다면)"""
        tbl = self._hist_tbl()
        if not tbl:
            return None
        r = getattr(self, "history_running_row", None)
        if isinstance(r, int) and r >= 0 and r < tbl.rowCount():
            return r
        return 0 if tbl.rowCount() > 0 else None

    def _hist_current_id(self):
        """현재 실행중/최상단 행의 ID 값을 int로 읽어오기(없으면 None)."""
        tbl = self._hist_tbl()
        row = self._hist_running_row()
        if tbl is None or row is None:
            return None
        col = self._hist_col_idx("ID") or 0
        it = tbl.item(row, col)
        if not it:
            return None
        try:
            return int(str(it.text()).strip())
        except Exception:
            return None

    def _hist_set_id_only(self, ui_id: int):
        """현재 행의 ID 칸만 갱신(굵게/센터 정렬). 다른 컬럼은 손대지 않음."""
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QTableWidgetItem
        tbl = self._hist_tbl()
        row = self._hist_running_row()
        if tbl is None or row is None:
            return
        col = self._hist_col_idx("ID") or 0
        it = QTableWidgetItem(str(ui_id))
        it.setTextAlignment(Qt.AlignCenter)
        f = it.font(); f.setBold(True); it.setFont(f)
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
        tbl.setItem(row, col, it)


    # === [DEPRECATE] 레거시 직접 FTP 경로 사용 금지 ===============================
    def _send_to_ftp_once(self, payload: dict) -> bool:
        raise NotImplementedError("Use jpeg_bytes queue + _process_next_request() only")


    # === [ADD] 재시도 큐/드레인 ====================================================
    def _queue_server_tx(self, payload: dict, reason: str = ""):
        try:
            self.server_transmission_queue.append(payload)
            print(f"[TX-QUEUE] queued ({reason}) size={len(self.server_transmission_queue)}")
            # ❗️타이머는 메인스레드 보유. 스레드 안전하게 시그널로 요청
            self.scheduleTxDrain.emit(1000)  # 1초 후 드레인
        except Exception as e:
            print(f"[TX-QUEUE] enqueue error: {e}")

    def _send_to_snowflake_once(self, payload: dict) -> bool:
        """
        ✅ 단일 전송 루트
        - DB PK(ID)는 payload["common_id"]를 무조건 사용한다. (절대 ui_id로 덮어쓰지 않음)
        - ui_id(히스토리 표시용)는 별도로 계산/emit만 한다.
        """
        sf = getattr(self, "snowflake_handler", None)
        if not sf:
            print("[TX][SF] no snowflake_handler")
            return False

        # ------------------------------------------------------------------
        # 0) common_id는 '무조건' payload에서 가져와 DB PK로 사용
        # ------------------------------------------------------------------
        common_id = str(payload.get("common_id") or "").strip()
        if not common_id:
            print("[TX][SF] missing common_id in payload -> abort")
            return False

        print(f"[DEBUG][SF] _send_to_snowflake_once common_id(payload)={common_id}")

        # ------------------------------------------------------------------
        # 1) UI 표시용 ui_id (있으면 emit만)  ※ DB키와 절대 섞지 말 것
        # ------------------------------------------------------------------
        ui_id = None
        for k in ("ui_id", "history_id", "row_id", "run_id"):
            v = payload.get(k, None)
            if v not in (None, ""):
                try:
                    ui_id = int(str(v).strip())
                    break
                except Exception:
                    pass
        if ui_id is None:
            # 이미 begin_run에서 id가 잡혀있는 경우가 많음
            for attr in ("current_run_id", "_current_run_id", "history_current_id"):
                v = getattr(self, attr, None)
                if v not in (None, ""):
                    try:
                        ui_id = int(v)
                        break
                    except Exception:
                        pass

        # ------------------------------------------------------------------
        # 2) ReportData 구성 (snowflake_handler의 dataclass 사용)
        # ------------------------------------------------------------------
        try:
            from snowflake_handler import ReportData, CrackData, PolygonData  # 네 모듈 기준
        except Exception as e:
            print(f"[TX][SF] import snowflake_handler dataclasses failed: {e}")
            ReportData = None
            CrackData = None
            PolygonData = None

        import datetime as _dt

        def _pick(*keys, default=None):
            for kk in keys:
                if kk in payload and payload[kk] is not None:
                    return payload[kk]
            return default

        # report_datetime: datetime 권장 / 문자열이면 최대한 파싱 시도
        report_dt = _pick("report_datetime", "datetime", "timestamp", "dt", default=_dt.datetime.now())
        if isinstance(report_dt, str):
            # "2025-12-18 09:47:20" 류 대응 (안되면 now)
            try:
                report_dt = _dt.datetime.fromisoformat(report_dt.replace("Z", ""))
            except Exception:
                report_dt = _dt.datetime.now()

        carrier_id = _pick("carrier_id", "serial_number", "sn", default="N-XXXX-XX-X-XXX")
        process_no = _pick("process_number", "process", "proc",
                        default=getattr(self, "current_process_no", None) or "G1000")
        device_num = _pick("device_num", "device", "device_id",
                        default=getattr(self, "device_num", None) or getattr(self, "DEVICE_NUM", None) or "0")

        # 추가 필드 (있으면 넣고 없으면 None)
        model_carrier_id = _pick("model_carrier_id", "model_raw", "model_raw_serial", default=None)
        sw_version = _pick("sw_version", "sw", "version", default=None)

        if ReportData is not None:
            report_data_obj = ReportData(
                carrier_id=str(carrier_id),
                process_number=str(process_no),
                device_num=str(device_num),
                report_datetime=report_dt,
                model_carrier_id=(str(model_carrier_id) if model_carrier_id not in (None, "") else None),
                sw_version=(str(sw_version) if sw_version not in (None, "") else None),
            )
        else:
            # 최후 폴백: dict라도 넘겨보기 (insert_report가 dict 허용이면 동작)
            report_data_obj = {
                "carrier_id": str(carrier_id),
                "process_number": str(process_no),
                "device_num": str(device_num),
                "report_datetime": report_dt,
                "model_carrier_id": model_carrier_id,
                "sw_version": sw_version,
            }

        # ------------------------------------------------------------------
        # 3) cracks / polygons (있으면 변환)
        # ------------------------------------------------------------------
        cracks_in = payload.get("cracks") or []
        polys_in  = payload.get("polygons") or []

        cracks = []
        if CrackData is not None and cracks_in:
            for i, c in enumerate(cracks_in):
                try:
                    if isinstance(c, CrackData):
                        cracks.append(c)
                    elif isinstance(c, dict):
                        cracks.append(CrackData(
                            box_id=str(c.get("box_id", i)),
                            box_x1=float(c.get("box_x1", 0)),
                            box_y1=float(c.get("box_y1", 0)),
                            box_x2=float(c.get("box_x2", 0)),
                            box_y2=float(c.get("box_y2", 0)),
                            length=float(c.get("length", 0.0)),
                        ))
                except Exception:
                    pass

        polygons = []
        if PolygonData is not None and polys_in:
            for p in polys_in:
                try:
                    if isinstance(p, PolygonData):
                        polygons.append(p)
                    elif isinstance(p, dict):
                        polygons.append(PolygonData(
                            poly_x=float(p.get("poly_x", 0)),
                            poly_y=float(p.get("poly_y", 0)),
                        ))
                except Exception:
                    pass

        # ------------------------------------------------------------------
        # 4) Snowflake INSERT (✅ 공통ID = common_id 고정)
        # ------------------------------------------------------------------
        try:
            if hasattr(sf, "insert_all_data_with_id"):
                ok = sf.insert_all_data_with_id(report_data_obj, cracks, polygons, common_id)
            else:
                ok = sf.insert_report(report_data_obj, common_id)
                if ok and cracks and hasattr(sf, "insert_cracks"):
                    sf.insert_cracks(common_id, cracks)
                if ok and polygons and hasattr(sf, "insert_polygons"):
                    sf.insert_polygons(common_id, polygons)

            if not ok:
                print(f"[TX][SF] insert failed common_id={common_id}")
                return False

        except Exception as e:
            print(f"[TX][SF] send error: {e}")
            return False

        # ------------------------------------------------------------------
        # 5) UI: ID 칸 갱신은 메인스레드 시그널로 위임 (ui_id가 있을 때만)
        # ------------------------------------------------------------------
        if ui_id is not None:
            try:
                self.histSetId.emit(ui_id)
            except Exception as e:
                print(f"[HIST] emit set-id-only warn: {e}")

        return True


    def _drain_server_tx_queue(self):
        # 구 루트에서 큐를 직접 비우지 말고, 신 루트로 위임
        if getattr(self, "server_transmission_in_progress", False):
            return
        if not self.server_transmission_queue:
            return
        # 신 루트로 즉시 위임
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(0, self._process_next_request)


    def _close_ocr_dialog_immediately(self):
        dlg = getattr(self, "trocr_result_container_dialog", None)
        if dlg is None:
            return
        try:
            dlg.accept()  # 이게 실패하면 대부분 이미 닫혔거나 삭제된 상황
        except Exception:
            try:
                dlg.close()
            except Exception as e:
                print(f"[POPUP] fast-close warn: {e}")



    def _after_validation_ok_and_send(self, final_serial: str):
        # ✅ 사이클당 1회만
        if getattr(self, "_history_committed_this_cycle", False):
            return

        serial = self._normalize_serial_prefix(final_serial) if final_serial else ""

        payload = self._build_tx_payload_from_serial(serial)

        # ✅ 히스토리 확정 기록(OK에서만)
        self._history_finalize_current_from_payload(payload)

        # ✅ 커밋 완료 플래그 (중복 기록 방지)
        self._history_committed_this_cycle = True

        # ✅ 전송 작업은 큐로
        self._enqueue_mes_tx_job(payload)


    def _history_finalize_current_from_payload(self, payload: dict):
        """payload에 담긴 값으로 히스토리 테이블만 갱신(UI 스레드)."""
        try:
            serial = payload.get("carrier_id", "") or ""
            crack_cm = payload.get("crack_cm", 0.0)
            mes_ok = bool(payload.get("mes_ok", False))
            self._history_finalize_current(serial=serial, crack_cm=crack_cm, mes_ok=mes_ok)
        except Exception as e:
            print(f"[HIST] finalize from payload warn: {e}")

    def _apply_history_latest_highlight(self):
        t = self._get_history_tbl()
        if not t or t.rowCount() == 0:
            return

        # 최신행은 0번이라고 가정(지금 로직이 insertRow(0) 사용)
        self._style_history_row(0, latest=True)
        for r in range(1, t.rowCount()):
            self._style_history_row(r, latest=False)


    def _get_history_table(self):
        return (
            getattr(self, "tbl_history", None)
            or getattr(self, "prev_table", None)
            or getattr(self, "detection_history_table", None)
        )

    def _history_has_pending_row(self) -> bool:
        t = self._get_history_table()
        if t is None:
            return False
        row = getattr(self, "_history_pending_row", None)
        return (row is not None) and (0 <= int(row) < t.rowCount())

    def _release_pending_start_ui_only(self):
        """Start pending 해제 + 버튼 UI(텍스트/체크상태)만 Idle로 복구. (STOP 로직/뷰 클리어 금지)"""
        self._start_pending = False
        self._yolo_started_this_cycle = False   # ✅ 토글 상태 꼬임 방지용(안전)
        self._pipeline_running = False          # ✅ Start 대기였던 흐름이면 false가 맞음(뷰 건드리진 않음)

        btn = getattr(self, "btn_toggle_yolo", None)
        if btn is None:
            return

        try:
            btn.setEnabled(True)
            btn.setText("Start Process")

            # ✅ 중요: 토글 버튼 체크 상태도 Start(Idle=Unchecked)로 맞춰야 다음 클릭이 Start로 동작함
            if btn.isCheckable():
                btn.blockSignals(True)   # stop/start 슬롯 실행 방지
                btn.setChecked(False)
                btn.blockSignals(False)
        except Exception:
            try:
                btn.blockSignals(False)
            except Exception:
                pass

    def handle_trocr_dialog_close_checkbox(self, *args, **kwargs):
        """
        OCR 팝업 OK 핸들러 (dialog_close_checkbox_2).
        - 체크박스 토글 상태에 의존하지 않고 'OK 액션'으로 처리
        - final_serial 추출 → _after_validation_ok_and_send() → 팝업 닫기
        """
        
        # 1. [UI] OK 클릭 순간 바로 disable (연타 방지 / Debounce)
        self._set_ocr_popup_ok_enabled(False)

        # 2. [Timer] 타이머 재개 및 랩 기록
        T = getattr(self, "_ocr_timer_waiting_ok", None)
        if T:
            try:
                wait_ms = T.resume("ui/wait_ok")
                if wait_ms > 0:
                    T.ext("ui/wait_ok", wait_ms)
                T.lap("ui-state/ok_clicked")
            except Exception as e:
                print(f"[OCR_OK] Timer error: {e}")

        print(f"[OCR_OK] args={args}")

        # 3. [Data] final_serial 추출
        final_serial = ""
        try:
            # 우선순위: self.get_serial_text() > serial_editor > lineEdit_serial
            if hasattr(self, "get_serial_text"):
                final_serial = (self.get_serial_text() or "").strip()
            elif hasattr(self, "serial_editor") and hasattr(self.serial_editor, "get_serial_text"):
                final_serial = (self.serial_editor.get_serial_text() or "").strip()
            else:
                le = getattr(self, "lineEdit_serial", None)
                if le is not None:
                    final_serial = (le.text() or "").strip()
        except Exception as e:
            print(f"[OCR_OK] get serial failed: {e}")
            final_serial = ""

        print(f"[OCR_OK] final_serial='{final_serial}'")

        # 4. [Validation] 시리얼 번호 유효성 검사
        if not final_serial:
            try:
                QMessageBox.warning(self, "OCR", "Serial Number가 비어 있습니다.")
            except Exception:
                pass
            
            # 입력 오류 시 복구 절차: 버튼 활성화 + 타이머 일시정지(대기 모드)
            self._set_ocr_popup_ok_enabled(True)
            if T:
                try:
                    T.pause("ui/wait_ok")
                    # self._ocr_timer_waiting_ok는 이미 T이므로 재할당 불필요하지만 명시적 유지
                except Exception:
                    pass
            return

        # 5. [History] Pending Row 확인 및 생성
        # (finalize가 실패하지 않도록 미리 행을 만들어둠)
        try:
            # getattr의 기본값을 False로 주면 굳이 lambda를 쓰지 않아도 됩니다.
            if not getattr(self, "_history_has_pending_row", False):
                print("[HIST] no pending row → begin_run()")
                self._history_begin_run()
        except Exception as e:
            print(f"[HIST] begin_run warn: {e}")

        # 6. [Business Logic] OK → Validate → Finalize → Send
        try:
            self._after_validation_ok_and_send(final_serial)
        except Exception as e:
            print(f"[OCR_OK] _after_validation_ok_and_send failed: {e}")
            # 여기서 실패했다면 UI를 닫아야 할지 말아야 할지 정책 결정 필요
            # (현재 로직은 실패해도 아래에서 닫기를 시도함)

        # 7. [UI Cleanup] 팝업 닫기 및 플래그 정리
        try:
            d = getattr(self, "trocr_result_container_dialog", None)
            if d is not None:
                d.hide()

            # 시작 버튼 관련 UI만 복구 (취소 리셋과 다름)
            if getattr(self, "_start_pending", False):
                self._release_pending_start_ui_only()

            self._ocr_popup_open = False
            self._ocr_popup_visible = False
        except Exception as e:
            print(f"[OCR_OK] dialog close warn: {e}")

        # 8. [Timer End] 타이머 종료 처리
        if T:
            try:
                T.lap("tx/done")
                T.end()
            except Exception as e:
                print(f"[OCR_OK] Timer end failed: {e}")
            self._ocr_timer_waiting_ok = None

    def _apply_final_serial_to_main_ui(self, serial: str):
        """시리얼을 메인 UI 상태/라벨에 즉시 반영."""
        try:
            self.ui_carrier_id = serial
        except Exception:
            pass

        lbl = getattr(self, "lbl_carrier_id", None)
        try:
            if lbl:
                lbl.setText(serial or "N/A")
        except Exception:
            pass

    def _update_status_label(self, msg: str):
        """상태 라벨이 있으면 텍스트를 갱신."""
        try:
            lbl = getattr(self, "lbl_status", None)
            if lbl:
                lbl.setText(msg)
        except Exception:
            pass

    def _build_tx_payload_from_serial(self, serial: str) -> dict:
        # ✅ crack_cm 무조건 float (없으면 0.0)
        try:
            curr_max_mm = float(self._get_current_max_mm() or 0.0)
        except Exception:
            curr_max_mm = 0.0

        crack_cm = round(curr_max_mm / 10.0, 1)   # mm -> cm, 소수 2자리

        payload = {
            "carrier_id": serial,
            "crack_cm": crack_cm,
            "mes_ok": "있음" in (
                getattr(self, "lbl_mes_chip", None).text()
                if getattr(self, "lbl_mes_chip", None) else ""
            ),
        }
        return payload


    def _enqueue_mes_tx_job(self, payload: dict):
        """
        MES 검증/전송을 백그라운드 워커로 보내는 진입점.
        내부에서 기존 전송 루트를 재사용한다.
        """
        # 큐/워커 초기화(지연 생성)
        if not hasattr(self, "_tx_queue"):
            self._tx_queue = queue.Queue()
        if not hasattr(self, "_tx_thread_running"):
            self._tx_thread_running = False

        self._tx_queue.put(payload)
        if not getattr(self, "_tx_thread_running", False):
            self._start_tx_worker_thread()

    def _start_tx_worker_thread(self):
        def _worker():
            self._tx_thread_running = True
            try:
                while True:
                    try:
                        job = self._tx_queue.get(timeout=1.0)
                    except queue.Empty:
                        if self._should_stop_tx_worker():
                            break
                        continue

                    try:
                        self._process_tx_job(job)
                    finally:
                        self._tx_queue.task_done()
            finally:
                self._tx_thread_running = False

        t = threading.Thread(target=_worker, daemon=True)
        self._tx_thread = t
        t.start()

    def _should_stop_tx_worker(self) -> bool:
        # 계속 돌릴 경우 False 유지
        return False

    def _process_tx_job(self, job: dict):
        """큐에서 꺼낸 TX job을 동기 처리(MES/Snowflake/FTP 포함)."""
        try:
            serial = job.get("carrier_id", "") or ""
            self._validated_serial = serial
            self._tx_serial = serial
            self._tx_crack_cm = job.get("crack_cm", 0.0)
            # MES 검증을 워커에서 수행
            self._tx_mes_ok = self._run_mes_verify(serial)
            self._send_data_to_servers_async()
            print(f"[TX_WORKER] done for carrier_id={serial}")
        except Exception as e:
            print(f"[TX_WORKER] error: {e}")

    def _run_mes_verify(self, carrier_id: str) -> bool:
        """MES 조회를 워커 스레드에서 동기 실행."""
        try:
            exists, _, cid = self._exists_in_mes_ignore_bt(carrier_id or "")
            print(f"[MES_VERIFY] id={carrier_id} exists={exists} cid={cid}")
            return bool(exists)
        except Exception as e:
            print(f"[MES_VERIFY] error: {e}")
            return False
    from PyQt5.QtWidgets import QDialogButtonBox, QPushButton
    from PyQt5.QtCore import QTimer

    def _force_trocr_ok_to_accept(self, dlg):
        """OK 버튼이 눌릴 때 반드시 dlg.accept() 경로를 타게 강제."""
        if dlg is None:
            return

        # 1) 가장 흔한 케이스: QDialogButtonBox 사용
        box = dlg.findChild(QDialogButtonBox)
        if box is not None:
            ok_btn = box.button(QDialogButtonBox.Ok)
            if ok_btn is not None:
                try:
                    ok_btn.clicked.disconnect()
                except Exception:
                    pass
                ok_btn.clicked.connect(dlg.accept)  # ✅ 핵심
                return

        # 2) 커스텀 OK 버튼(이름이 btn_ok / btn_confirm 같은 경우)
        for name in ("btn_ok", "btn_confirm", "btn_apply", "okButton", "pushButton_ok"):
            b = dlg.findChild(QPushButton, name)
            if b is not None:
                try:
                    b.clicked.disconnect()
                except Exception:
                    pass
                b.clicked.connect(dlg.accept)  # ✅ 핵심
                return

    def _on_trocr_dialog_done(self):
        # 0) accepted 중복(2번 클릭/시그널 2번) 방지
        if getattr(self, "_mes_verified_cycle", False):
            # 필요 시 안전복구(선택)
            try:
                self._cancel_pending_start()
            except Exception:
                pass
            return
        self._mes_verified_cycle = True

        # ✅ OK 클릭 순간 바로 disable(연타 방지)
        self._set_ocr_popup_ok_enabled(False)

        # 1) accepted 시그널 중복 연결 방지(있으면 유지)
        dlg = getattr(self, "trocr_result_container_dialog", None)
        if dlg is not None:
            try:
                dlg.accepted.disconnect(self._on_trocr_dialog_done)
            except Exception:
                pass

        # 2) ✅ OK 대기시간 종료 처리: pause 해제 → ext 기록 → ok 클릭 lap
        T = getattr(self, "_ocr_timer_waiting_ok", None)
        if T is not None:
            try:
                wait_ms = T.resume("ui/wait_ok")          # pause 구간 종료
                T.ext("ui/wait_ok", wait_ms)             # 대기시간은 EXT로만 남김
            except Exception:
                pass
            try:
                T.lap("ui-state/ok_clicked")
            except Exception:
                pass

        try:
            serial = (self.get_serial_text() or "").strip().upper()
            curr_max_mm = float(self._get_current_max_mm() or 0.0)
            crack_cm = round(curr_max_mm) / 10.0
            mes_ok = (getattr(self, "_last_mes_exists", None) is True)

            self._tx_serial   = serial
            self._tx_crack_cm = crack_cm
            self._tx_mes_ok   = mes_ok

            # ✅ OK에서만 진짜 시작
            self._commit_pending_start()

            import threading
            threading.Thread(target=self._send_data_to_servers_async, daemon=True).start()

            try:
                self._toast("기록 전송을 시작했습니다.", ok=True, msec=1100)
            except Exception:
                from PyQt5.QtWidgets import QMessageBox
                QMessageBox.information(self, "알림", "기록 전송을 시작했습니다.")

            # (선택) UI에서 OK 처리 완료 지점
            if T is not None:
                try:
                    T.lap("tx/dispatch_thread")
                except Exception:
                    pass

        except Exception as e:
            print(f"[OK_FLOW] error before enqueue: {e}")
            try:
                self._toast("전송 준비 중 오류가 발생했습니다.", ok=False, msec=1600)
            except Exception:
                from PyQt5.QtWidgets import QMessageBox
                QMessageBox.warning(self, "오류", "전송 준비 중 오류가 발생했습니다.")

        finally:
            # ✅ 팝업 닫힘/정리(너 기존 정책 유지)
            try:
                self._cancel_pending_start()
            except Exception:
                pass

            # ✅ 타이머 종료 + 누수 방지
            if T is not None:
                try:
                    T.lap("ui-state/ok_flow_exit")
                    T.end()
                except Exception:
                    pass
            self._ocr_timer_waiting_ok = None


    def handle_camera_error(self, error_message):
        print(f"Camera error: {error_message}")
        # 아래 메서드가 없으면 만들어 두세요 (No-op이라도)
        self.handle_camera_disconnect()

# orig
    # def _on_processing_done(self, payload: dict):
    #     """워커 종료 후: 오버레이 합성, bbox/라벨, 디스플레이 갱신, 진행창 종료"""
    #     import cv2
    #     import numpy as np

    #     try:
    #         self.crack_analysis_results = payload.get("results") or []
    #         self.global_path_mask  = payload.get("global_path_mask")
    #         self.global_crack_mask = payload.get("global_crack_mask")
    #         elapsed = float(payload.get("elapsed") or 0.0)

    #         # ── 배경 보존: self.annotated_roi_bgra (BGRA) 위에만 그린다 ──
    #         if self.global_crack_mask is not None and self.annotated_roi_bgra is not None:
    #             H, W = self.global_crack_mask.shape[:2]
    #             # 사이즈 안전 가드
    #             if (self.annotated_roi_bgra.shape[0] != H) or (self.annotated_roi_bgra.shape[1] != W):
    #                 self.annotated_roi_bgra = cv2.resize(self.annotated_roi_bgra, (W, H), interpolation=cv2.INTER_NEAREST)

    #             # ── 임계값: 설정(cm) → mm ──
    #             threshold_cm = self._get_crack_threshold_cm()
    #             thr_mm = float(threshold_cm) * 10.0
    #             ONE_CM = 10.0  # mm

    #             # 커널
    #             gray_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    #             red_kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    #             # ── [변경] 3-way 마스크 ──
    #             tiny_mask = np.zeros_like(self.global_crack_mask, np.uint8)  # < 10mm → 회색
    #             mid_mask  = np.zeros_like(self.global_crack_mask, np.uint8)  # 10mm~임계 미만 → 초록
    #             long_mask = np.zeros_like(self.global_crack_mask, np.uint8)  # ≥ 임계 → 빨강 경로

    #             for c in self.crack_analysis_results:
    #                 x1, y1, x2, y2 = c["bbox"]
    #                 L_mm = float(c.get("length_mm", 0.0))
    #                 if x2 > x1 and y2 > y1:
    #                     src = self.global_crack_mask[y1:y2, x1:x2]
    #                     if L_mm >= thr_mm:
    #                         long_mask[y1:y2, x1:x2] |= src
    #                     elif L_mm >= ONE_CM:
    #                         mid_mask[y1:y2, x1:x2]  |= src
    #                     else:
    #                         tiny_mask[y1:y2, x1:x2] |= src

    #             dil_tiny = cv2.dilate(tiny_mask, gray_kernel)
    #             dil_mid  = cv2.dilate(mid_mask,  gray_kernel)
    #             dil_long = cv2.dilate(long_mask, gray_kernel)

    #             # (A) 1cm 미만: 회색(연)
    #             if np.any(dil_tiny):
    #                 b = dil_tiny.astype(bool)
    #                 overlay = np.full_like(self.annotated_roi_bgra[b], GRAY)
    #                 self.annotated_roi_bgra[b] = cv2.addWeighted(overlay, 0.50, self.annotated_roi_bgra[b], 0.50, 0)

    #             # (B) 1cm 이상 ~ 임계 미만: [변경] 초록
    #             if np.any(dil_mid):
    #                 b = dil_mid.astype(bool)
    #                 overlay = np.full_like(self.annotated_roi_bgra[b], GREEN)
    #                 self.annotated_roi_bgra[b] = cv2.addWeighted(overlay, 0.40, self.annotated_roi_bgra[b], 0.60, 0)

    #             # (C) 임계 이상: 회색 바탕 + 최장경로 빨강(기존 유지)
    #             if np.any(dil_long):
    #                 long_path_mask = np.zeros_like(self.global_crack_mask, np.uint8)
    #                 for c in self.crack_analysis_results:
    #                     L_mm = float(c.get("length_mm", 0.0))
    #                     if L_mm >= thr_mm:
    #                         x1, y1, x2, y2 = c["bbox"]
    #                         if x2 > x1 and y2 > y1:
    #                             pm = c.get("path_mask")
    #                             if pm is not None:
    #                                 long_path_mask[y1:y2, x1:x2] |= pm.astype(np.uint8)
    #                             elif self.global_path_mask is not None:
    #                                 long_path_mask[y1:y2, x1:x2] |= self.global_path_mask[y1:y2, x1:x2]

    #                 dil_path = cv2.dilate(long_path_mask.astype(np.uint8), red_kernel)

    #                 # 경로 아닌 부분은 회색
    #                 gray_only = cv2.bitwise_and(dil_long, cv2.bitwise_not(dil_path))
    #                 if np.any(gray_only):
    #                     b = gray_only.astype(bool)
    #                     overlay = np.full_like(self.annotated_roi_bgra[b], GRAY)
    #                     self.annotated_roi_bgra[b] = cv2.addWeighted(overlay, 0.30, self.annotated_roi_bgra[b], 0.70, 0)

    #                 # 경로는 빨강
    #                 if np.any(dil_path):
    #                     b = dil_path.astype(bool)
    #                     overlay = np.full_like(self.annotated_roi_bgra[b], RED)
    #                     self.annotated_roi_bgra[b] = cv2.addWeighted(overlay, 0.40, self.annotated_roi_bgra[b], 0.60, 0)

    #             # ── [변경] BBox & Label 색 결정 ──
    #             for c in self.crack_analysis_results:
    #                 x1, y1, x2, y2 = c["bbox"]
    #                 length_mm = float(c.get("length_mm", 0.0))
    #                 length_cm = length_mm / 10.0

    #                 # 바운딩박스 색 규칙(요청사항 반영):
    #                 # - L < 1cm       : BBox는 항상 초록(GREEN)  ← ★ 여기 핵심
    #                 # - 1cm ≤ L < thr : 초록(GREEN)
    #                 # - L ≥ thr       : 빨강(RED)
    #                 if length_mm >= thr_mm:
    #                     bbox_color = RED                 # 임계 이상
    #                 elif length_mm >= ONE_CM:
    #                     bbox_color = GREEN               # 1cm 이상 ~ 임계 미만
    #                 else:
    #                     bbox_color = GREEN               # 1cm 미만도 BBox는 초록 유지 (요청 반영)

    #                 cv2.rectangle(self.annotated_roi_bgra, (x1, y1), (x2, y2), bbox_color, 2)
    #                 label = f"{length_cm:.1f}cm"
    #                 ty = y1 - 10 if (y1 - 10) > 0 else (y1 + 15)
    #                 cv2.putText(
    #                     self.annotated_roi_bgra, label, (x1, ty),
    #                     cv2.FONT_HERSHEY_SIMPLEX, 1.0, bbox_color, 2, cv2.LINE_AA
    #                 )
    #             self._auto_select_and_show_longest_crack()

    #         # 디스플레이
    #         pm = self._convert_numpy_to_pixmap(self.annotated_roi_bgra)
    #         if not pm.isNull():
    #             self.current_pixmap = pm
    #             self.process_and_display_frame(self.current_pixmap)

    #         # 판정/순서 유지
    #         self.update_final_decision()
    #         self.compute_and_update_purity(use_overlay=True)
    #         self._progress_end(actual_seconds=elapsed)

    #         self.btn_toggle_yolo.setEnabled(True)
    #         self.pause_display = True

    #     except Exception as e:
    #         self._on_processing_failed(str(e))
    def ocr_ok(self, *args, **kwargs):
        """OCR 팝업 OK(확인) 처리 엔트리."""
        # 1) 실제 OK 버튼 핸들러(프로젝트 커스텀 OK) 우선
        try:
            self.handle_trocr_dialog_close_checkbox(*args, **kwargs)
            return True
        except Exception:
            pass

        # 2) fallback: 다이얼로그 accept 경로(있으면)
        try:
            d = getattr(self, "trocr_result_container_dialog", None)
            if d is not None and hasattr(d, "accept"):
                d.accept()
                return True
        except Exception:
            pass
        return False

    def _on_processing_failed(self, msg: str):
        print(f"[PROCESS] failed: {msg}")
        try:
            self._progress_end()
        except Exception:
            pass
        # 버튼 상태 복구
        try:
            self.btn_toggle_yolo.setEnabled(True)
            self.btn_toggle_yolo.setChecked(False)
            self.btn_toggle_yolo.setText("Start Process")
        except Exception:
            pass
        self.yolo_enabled = False
        self.pause_display = False
        self._toast("탐지 중 오류가 발생했습니다.", ok=False, msec=1500)

    # MainApp 클래스 안에 추가
    def _mask_by_confidence_only(self, raw_text: str, char_scores_10, digit_th: float, bt_th: float):
        # 팝업 디바운스 정책: 여기서는 문자열 가공 금지, 정규형만 반환
        return self._normalize_serial(raw_text or "")

    def _digits_only_id(self, s: str) -> str:
        return canonicalize_carrier_id(self._normalize_serial(s or ""))




    def _update_mes_chip(self, ui_serial: str):
        """UI 스레드에서는 동기 MES 조회를 수행하지 않는다."""
        if not hasattr(self, "lbl_mes_chip") or self.lbl_mes_chip is None:
            return
        try:
            self.lbl_mes_chip.setText("MES: —")
            self.lbl_mes_chip.setStyleSheet(
                "QLabel{ padding:2px 8px; border-radius:6px;"
                "background:#ECEFF1; color:#455A64; font-weight:700;"
                "border:1px solid #CFD8DC; }"
            )
            self.lbl_mes_chip.setToolTip("비동기 검증 대기 중")
            self.lbl_mes_chip.raise_()
            if getattr(self, "serial_editor", None):
                self.serial_editor.raise_()
            if getattr(self, "btn_toggle_osk", None):
                self.btn_toggle_osk.raise_()
        except Exception:
            pass




    def _prepare_ocr_popup_basics(self):
        # --- MES 상태/타이머/토큰 초기화 ---
        # 타이머 (디바운스) 준비
        if not hasattr(self, "_mes_query_timer"):
            from PyQt5.QtCore import QTimer
            self._mes_query_timer = QTimer(self)
            self._mes_query_timer.setSingleShot(True)
            self._mes_query_timer.timeout.connect(self._fire_mes_query_safe)

        # 이전 타이머/쿼리 무효화
        self._mes_query_timer.stop()
        self._mes_query_nonce = getattr(self, "_mes_query_nonce", 0) + 1
        self._mes_query_serial = None

        # ★ 사이클/캐시 초기화
        self._mes_verified_cycle = False
        self._mes_popup_cache = {}

        # UI 리셋
        self._set_mes_state("unknown", force_refresh=True)

        # serialChanged 연결(한 번만)
        try:
            self.serial_editor.serialChanged.disconnect(self._on_serial_changed_from_editor)
        except Exception:
            pass
        self.serial_editor.serialChanged.connect(self._on_serial_changed_from_editor)

    def _on_serial_changed_from_editor(self, serial: str):
        import re
        serial = self._normalize_serial(serial)

        if not re.match(r"^N-\d{4}-\d{2}-[BT]-\d{3}$", serial):
            self._set_mes_state("unknown", force_refresh=False)
            if hasattr(self, "_mes_query_timer"):
                self._mes_query_timer.stop()
            return
    def _schedule_mes_query(self, serial: str, *, immediate: bool = False, timer=None):
        serial = (serial or "").strip().upper()

        # ✅ 캐시 우선: 이전에 '있음' 확정된 같은 시리얼이면 즉시 yes 표시 후 종료
        c = getattr(self, "_mes_popup_cache", None) or {}
        if (c.get("serial") == serial) and c.get("exists") is True:
            self._set_mes_state("yes", cid_hint=c.get("canonical", ""), force_refresh=True)
            return

        # 이미 같은 시리얼로 예약된 상태인데,
        # 수동 입력 디바운스(= immediate=False)인 경우에는 재예약하지 않음
        if (not immediate) and getattr(self, "_mes_query_serial", None) == serial:
            return

        self._mes_query_serial = serial
        self._set_mes_state("checking", force_refresh=True)

        # 🔑 여기서 "이번 조회"에 대한 nonce를 하나로 관리
        self._mes_query_nonce = getattr(self, "_mes_query_nonce", 0) + 1
        nonce = self._mes_query_nonce

        if immediate:
            # ▶ 디바운스 없이 바로 비동기 Snowflake 조회
            try:
                if hasattr(self, "_mes_query_timer"):
                    self._mes_query_timer.stop()
            except Exception:
                pass

            self._mes_query_timer_ctx = None
            # ✅ _mes_nonce 쓰지 말고, 위에서 만든 nonce 사용
            self._run_mes_query_async(serial, nonce, timer=timer)
        else:
            # ▶ 기존처럼 200ms 디바운스 타이머 사용
            if timer:
                self._mes_query_timer_ctx = {"nonce": nonce, "timer": timer}
            else:
                self._mes_query_timer_ctx = None
            if hasattr(self, "_mes_query_timer"):
                self._mes_query_timer.start(200)


    def _fire_mes_query_safe(self):
        """디바운스 타이머 만료 시 MES 조회를 실제로 실행하는 함수."""
        serial = getattr(self, "_mes_query_serial", None)
        if not serial:
            return

        # 🔥 nonce를 안전하게 가져오기
        nonce = getattr(self, "_mes_query_nonce", None)
        if nonce is None:
            # 이 상황이면 논리적으로 뭔가 꼬인 거라, 조회는 스킵하고 상태만 초기화
            print("[MES] fire called but _mes_query_nonce is None → skip", flush=True)
            self._set_mes_state("unknown", force_refresh=True)
            return

        ctx = getattr(self, "_mes_query_timer_ctx", None) or {}
        timer = ctx.get("timer") if ctx.get("nonce") == nonce else None
        self._mes_query_timer_ctx = None

        try:
            self._run_mes_query_async(serial, nonce, timer=timer)
        except Exception as e:
            print(f"[MES] fire error: {e}", flush=True)
            # 실패 시라도 상태를 풀어주기
            self._set_mes_state("unknown", force_refresh=True)


    def _on_mes_state_ready(self, nonce: int, canonical: str, exists: bool):
        cur = getattr(self, "_mes_query_nonce", None)
        if nonce != cur:
            print(f"[MES] DROP (stale) nonce={nonce} current={cur}", flush=True)
            return

        ui_serial = (self.get_serial_text() or "").strip().upper()
        self._mes_popup_cache = {
            "nonce": nonce,
            "serial": ui_serial,
            "exists": bool(exists),
            "canonical": canonical or "",
            "ts": time.time(),
        }

        self._set_mes_state("yes" if exists else "no", cid_hint=canonical, force_refresh=True)


    # === [공통 헬퍼] MES exact-exists 조회 (BT 무시 옵션) ==========================
    def _mes_exists_exact(self, canonical: str, *, ignore_bt: bool = True, timer=None) -> (bool, str, float):
        """
        Snowflake 핸들러의 '정확 일치' 존재여부만 확인.
        우선순위(일관화): verify_carrier_id_ignore_bt -> carrier_id_exists_ignore_bt -> verify_carrier_id -> carrier_id_exists
        반환: (exists, api_name, dt_ms)
        """
        import time
        sf = getattr(self, "snowflake_handler", None)
        if not sf or not canonical:
            return False, "N/A", 0.0

        t0 = time.perf_counter()
        exists = False
        api_name = "N/A"

        try:
            if ignore_bt and hasattr(sf, "verify_carrier_id_ignore_bt"):
                _v, exact, _sim = sf.verify_carrier_id_ignore_bt(canonical, fuzzy_threshold=1.0)
                exists = bool(exact); api_name = "verify_carrier_id_ignore_bt"
            elif ignore_bt and hasattr(sf, "carrier_id_exists_ignore_bt"):
                exists = bool(sf.carrier_id_exists_ignore_bt(canonical)); api_name = "carrier_id_exists_ignore_bt"
            elif hasattr(sf, "verify_carrier_id"):
                _v, exact, _sim = sf.verify_carrier_id(canonical, fuzzy_threshold=1.0)
                exists = bool(exact); api_name = "verify_carrier_id"
            elif hasattr(sf, "carrier_id_exists"):
                exists = bool(sf.carrier_id_exists(canonical)); api_name = "carrier_id_exists"
            else:
                exists = False; api_name = "N/A"
        except Exception as e:
            print(f"[MES] exact-exists error: {e}")
            exists = False


        # main_app.py : _mes_exists_exact 내부
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[MES][IO] {api_name} '{canonical}' -> {exists}  ({dt_ms:.1f} ms)", flush=True)

        # 이동평균(EMA) 업데이트
        try:
            last = float(self.settings.value("mes/avg_query_ms", 160.0))
        except Exception:
            last = 160.0
        self.settings.setValue("mes/avg_query_ms", 0.7 * last + 0.3 * dt_ms)


        if timer:
            try:
                # ✅ 기존: timer.lap_external("ui-state/mes_verify", dt_ms)
                timer.ext("mes/io", dt_ms)
            except Exception:
                pass


        return exists, api_name, dt_ms


    # === [정리본] 팝업용: 캐시 고려 + exact-only + BT 무시 =========================
    def _exists_in_mes_ignore_bt(self, ui_serial: str) -> (bool, float, str):
        import time
        sf = getattr(self, "snowflake_handler", None)

        norm = self._normalize_serial(ui_serial or "")
        cid  = canonicalize_carrier_id(norm)

        # ① 캐시 우선
        cache = getattr(self, "_mes_popup_cache", {}) or {}
        if cache.get("serial") == norm and cache.get("canonical") == cid:
            return bool(cache.get("exists", False)), (1.0 if cache.get("exists") else 0.0), cid

        if not sf:
            return False, 0.0, cid

        # ② 통일된 exact 조회
        try:
            exists, api_name, dt_ms = self._mes_exists_exact(cid, ignore_bt=True)
            # ③ 캐시 갱신
            self._mes_popup_cache = {
                "nonce": getattr(self, "_mes_query_nonce", None),
                "serial": norm,
                "canonical": cid,
                "exists": bool(exists),
                "ts": time.time(),
            }
            return bool(exists), (1.0 if exists else 0.0), cid
        except Exception as e:
            print(f"[MES] exists error: {e}")
            return False, 0.0, cid


    def _mes_exists_for_ui_serial(self, ui_serial: str):
        """
        Validation 창 문자열 정규화 후, MES exact 존재 여부(BT 무시).
        반환: (exists: bool, canonical_id: str)
        """
        import time
        canonical = ""
        try:
            norm = self._normalize_serial(ui_serial or "")
            canonical = canonicalize_carrier_id(norm)

            # 캐시 우선
            cache = getattr(self, "_mes_popup_cache", {}) or {}
            if cache.get("serial") == norm and cache.get("canonical") == canonical:
                return bool(cache.get("exists")), canonical

            sf = getattr(self, "snowflake_handler", None)
            if not sf:
                print("[MES] snowflake_handler unavailable")
                return False, canonical

            exists, api_name, dt_ms = self._mes_exists_exact(canonical, ignore_bt=True)
            # 캐시 갱신
            self._mes_popup_cache = {
                "nonce": getattr(self, "_mes_query_nonce", None),
                "serial": norm,
                "canonical": canonical,
                "exists": bool(exists),
                "ts": time.time(),
            }
            return bool(exists), canonical

        except Exception as e:
            print(f"[MES] exists check error: {e}")
            return False, canonical


    # === [정리본] 비동기 조회(타이머 → 스레드) ====================================
    def _run_mes_query_async(self, serial: str, nonce_at_submit: int, *, timer=None):
            import threading
            
            # 1. 메인 스레드에서는 아무런 계산도 하지 않음 (즉시 리턴 보장)
            def _do_query():
                # [Canonicalize 이동] 스레드 내부에서 수행 (메인 스레드 부하 0)
                try:
                    # self._normalize_serial 등이 스레드 안전한지 확인(문자열 처리는 보통 안전)
                    canonical = canonicalize_carrier_id(self._normalize_serial(serial or ""))
                except Exception as e:
                    print(f"[MES] canonicalize error: {e}", flush=True)
                    canonical = ""

                if not canonical:
                    self.mesStateReady.emit(nonce_at_submit, "", False)
                    return
                try:
                    exists, api_name, dt_ms = self._mes_exists_exact(
                        canonical,
                        ignore_bt=True,
                        timer=timer,
                    )
                except Exception as e:
                    print(f"[MES] query error: {e}", flush=True)
                    self.mesStateReady.emit(nonce_at_submit, canonical, False)
                    return

                self.mesStateReady.emit(nonce_at_submit, canonical, bool(exists))

            # 2. 스레드 시작
            threading.Thread(target=_do_query, daemon=True).start()


    # --- Progress HUD helpers -------------------------------------------------
    def _progress_begin(self, dlg, expected_ms=None):
        from PyQt5.QtCore import QTimer, QEventLoop
        from PyQt5.QtWidgets import QApplication
        import time

        self._progress_dialog = dlg
        try:
            dlg.setRange(0, 100)
            dlg.setValue(0)
        except:
            pass

        if expected_ms is None:
            try:
                expected_ms = float(self.settings.value("ui/avg_processing_ms", 2500.0))
            except Exception:
                expected_ms = 2500.0
        self._progress_expected_ms = max(500.0, min(10000.0, float(expected_ms)))
        self._progress_start = time.perf_counter()

        if not hasattr(self, "_progress_timer") or self._progress_timer is None:
            self._progress_timer = QTimer(self)
            self._progress_timer.timeout.connect(self._progress_tick)
        else:
            try:
                if self._progress_timer.isActive():
                    self._progress_timer.stop()
            except Exception:
                pass

        self._progress_timer.start(50)
        # UI 이벤트 펌프
        QApplication.processEvents(QEventLoop.AllEvents, 3)


    def _progress_tick(self):
        from PyQt5.QtCore import QEventLoop
        from PyQt5.QtWidgets import QApplication
        import time

        d = getattr(self, "_progress_dialog", None)
        if not d:
            return
        try:
            elapsed_ms = (time.perf_counter() - getattr(self, "_progress_start", time.perf_counter())) * 1000.0
            expect_ms  = max(1.0, float(getattr(self, "_progress_expected_ms", 2500.0)))
            pct = max(0, min(99, int((elapsed_ms / expect_ms) * 100.0)))
            d.setValue(pct)
            # 강제 페인트(살짝만)
            QApplication.processEvents(QEventLoop.AllEvents, 1)
        except Exception as e:
            print(f"[PROG] tick error: {e}")



    def _progress_end(self, actual_seconds=None):
        """작업 종료: 100%로 채우고 닫기, 그리고 이동평균으로 예상시간 갱신."""
        from PyQt5.QtWidgets import QApplication

        # 타이머 정지
        try:
            if (
                hasattr(self, "_progress_timer")
                and self._progress_timer
                and self._progress_timer.isActive()
            ):
                self._progress_timer.stop()
        except Exception:
            pass

        # 100% 찍고 닫기
        d = getattr(self, "_progress_dialog", None)
        try:
            if d:
                d.setRange(0, 100)
                d.setValue(100)
                QApplication.processEvents()
                try:
                    d.close()
                except:
                    pass

        except Exception:
            pass

        # 예상시간 이동평균 업데이트 (70% 기존 + 30% 이번)
        try:
            if actual_seconds is not None:
                last_ms = float(self.settings.value("ui/avg_processing_ms", 2500.0))
                new_ms = float(actual_seconds) * 1000.0
                avg_ms = 0.7 * last_ms + 0.3 * new_ms
                self.settings.setValue("ui/avg_processing_ms", avg_ms)
        except Exception as e:
            print(f"[HUD] failed to update avg: {e}")

        # 핸들 정리
        self._progress_dialog = None

    ########################################################################processing
    # === ADD: 퍼지매칭 알림 1회만 띄우는 헬퍼 ===
    def _notify_fuzzy_match(self, ocr_ui: str, verified: str, sim: float):
        try:
            # 중복 방지: 같은 OCR 사이클에서 이미 알림했는지 체크
            token = f"{ocr_ui}=>{verified}:{sim:.3f}"
            if getattr(self, "_last_fuzzy_token", "") == token:
                return
            self._last_fuzzy_token = token

            msg = f"Serial number '{ocr_ui}' matched to '{verified}' (similarity {sim*100:.0f}%)"
            # 가벼운 알림(Information 패널이 있다면 거기에, 없으면 메시지박스)
            if hasattr(self, "info_Carrier") and hasattr(self, "Information"):
                Information(self.info_Carrier).update_text(msg)
            else:
                from PyQt5.QtWidgets import QMessageBox

                QMessageBox.information(self, "Fuzzy Match", msg)
        except Exception as e:
            print(f"[FUZZY_NOTIFY] error: {e}")

    def _check_front_bt(self):
        """관리자 설정에 따라 Front BT 값이 맞는지 검사하고 알림."""
        enforce = self._get_enforce_front_bt()  # 'ANY', 'T', 'B' 중 하나
        if enforce == "ANY":
            return
        # serial_editor에서 BT 자리(7번째)의 값 가져오기
        serial = self.get_serial_text().strip().upper()
        # 예: N-YYYY-MM-B/T-NNN 형식이라면 세 번째 하이픈 뒤 문자가 BT
        bt = ""
        parts = serial.split("-")
        if len(parts) >= 4:
            bt = parts[3][:1]  # B 혹은 T
        if bt and bt != enforce:
            QMessageBox.warning(
                self,
                "Front BT Mismatch",
                f"Front serial must be '{enforce}', but detected '{bt}'.",
            )

    def _refresh_bbox_colors_and_redraw(self):
        try:
            # Prev 뷰가 Lock이면 그대로 유지, 아니면 일반 업데이트
            if getattr(self, "prev_view_locked", False) and getattr(
                self, "prev_view_pixmap", None
            ):
                self._set_crack_view_pixmap_with_vpad(self.prev_view_pixmap)
            else:
                # 프로젝트의 실제 갱신 루틴에 맞게 호출
                if hasattr(self, "update_display"):
                    self.update_display()
                elif hasattr(self, "update_view"):
                    self.update_view()
        except Exception as e:
            print(f"[ADMIN REFRESH] {e}")



    # MainApp 내부에 추가
    def _safe_float(self, v, default=0.0):
        try:
            if v is None:
                return default
            x = float(v)
            if math.isnan(x) or math.isinf(x):
                return default
            return x
        except:
            return default

    def _normalize_serial(self, s: str) -> str:
        import re, unicodedata
        s = unicodedata.normalize("NFKC", (s or "").strip()).upper()
        s = re.sub(r"[^\w\-]", "", s)   # 공백 등 제거(필요 시 보정)
        # 하이픈 통일(− — ‐ → -)
        s = s.replace("−", "-").replace("—", "-").replace("‐", "-")
        s = s.strip().upper()

        # 완형이면 그대로
        if re.match(r"^N-\d{4}-\d{2}-[BT]-\d{3}$", s):
            return s

        # 숫자/BT 추출해서 보정
        digits = re.findall(r"\d", s)
        bt = None
        for ch in s:
            if ch in ("B", "T"):
                bt = ch; break

        yyyy = "".join(digits[0:4]).ljust(4, "X")
        mm   = "".join(digits[4:6]).ljust(2, "X")
        nnn  = "".join(digits[6:9]).ljust(3, "X")
        bt   = bt or "X"
        return f"N-{yyyy}-{mm}-{bt}-{nnn}"



    ###############################각 토큰 별 신뢰도 기반 x 표시 #########################################
    def _move_to_top_right_of(self, parent_widget, w, margin: int = 8):
        """
        parent_widget(보통 self=메인창)의 '클라이언트 영역' 우측 상단 기준으로
        자식/팝업 w(QDialog 등)를 이동.
        """
        try:
            # 부모의 클라이언트 rect 우측상단 → 전역 좌표
            tr_global = parent_widget.mapToGlobal(parent_widget.rect().topRight())

            # 레이아웃으로 크기가 확정되도록
            w.adjustSize()
            if w.width() == 0 or w.height() == 0:
                w.resize(w.sizeHint())

            x = tr_global.x() - w.width() - margin
            y = tr_global.y() + margin
            w.move(x, y)
        except Exception as e:
            print(f"[move_top_right] error: {e}")

    # --- OSK helpers -----------------------------------------------------
    def _toggle_osk(self, checked):
        if not getattr(self, "osk", None):
            return
        if checked:
            self.osk.show()
            # 절대좌표(None 아님)이면 그대로, 아니면 재배치 로직 사용
            try:
                pos = getattr(self, "_osk_target_abs", None)
                if pos is not None:
                    # QPoint 또는 (x, y) 둘 다 허용
                    if hasattr(pos, "x"):   # QPoint
                        self.osk.move(pos)
                    else:                   # tuple/list
                        self.osk.move(int(pos[0]), int(pos[1]))
                else:
                    self._reposition_osk()  # ← 핵심: 자동 배치 사용
            except Exception as e:
                print(f"[OSK] toggle move warn: {e}", flush=True)
                self._reposition_osk()
        else:
            self.osk.hide()


    def _reposition_osk(self):
        try:
            if not getattr(self, "osk", None) or not getattr(self, "serial_editor", None):
                return

            self.osk.adjustSize()
            osk_sz = self.osk.size()

            scr = self.trocr_result_container_dialog.screen()
            screen_geo = (
                scr.availableGeometry()
                if scr
                else QApplication.primaryScreen().availableGeometry()
            )

            # --- [A] 절대 고정 모드: 항상 같은 최종 좌표로 ---
            if getattr(self, "_osk_target_abs", None):
                x = max(
                    screen_geo.left(),
                    min(self._osk_target_abs.x(), screen_geo.right() - osk_sz.width()),
                )
                y = max(
                    screen_geo.top(),
                    min(self._osk_target_abs.y(), screen_geo.bottom() - osk_sz.height()),
                )
                self.osk.move(x, y)
                print(f"[OSK][fixed] final={x},{y}", flush=True)
                return
            # --------------------------------------------------

            # 모드 가져오기 (기본값: 다이얼로그 오른쪽-하단)
            mode = getattr(self, "_osk_mode", "dlg_br")

            # --- [B] 다이얼로그 오른쪽-하단 정렬 모드 ---
            if mode == "dlg_br":
                dlg = self.trocr_result_container_dialog
                dlg_geo = dlg.frameGeometry()

                margin_x = getattr(self, "_osk_margin_x", 16)
                margin_y = getattr(self, "_osk_margin_y", 12)

                x = dlg_geo.right() - osk_sz.width() - margin_x
                y = dlg_geo.bottom() + margin_y

                # 화면 경계 보호
                x = max(screen_geo.left(), min(x, screen_geo.right() - osk_sz.width()))
                y = max(screen_geo.top(),  min(y, screen_geo.bottom() - osk_sz.height()))

                self.osk.move(x, y)
                print(f"[OSK][dlg_br] final={x},{y}", flush=True)
                return
            # --------------------------------------------------

            # --- [C] (기존) 앵커+오프셋 모드 ---
            anchor = self.serial_editor.mapToGlobal(
                self.serial_editor.rect().bottomLeft()
            )
            offset = getattr(self, "_osk_offset", QPoint(0, 12))
            target = anchor + offset

            x = max(screen_geo.left(), min(target.x(), screen_geo.right() - osk_sz.width()))
            y = max(screen_geo.top(),  min(target.y(), screen_geo.bottom() - osk_sz.height()))

            self.osk.move(x, y)
            print(
                f"[OSK][anchor] anchor={anchor.x()},{anchor.y()}  "
                f"offset={offset.x()},{offset.y()}  target={target.x()},{target.y()}  "
                f"final={x},{y}",
                flush=True,
            )
        except Exception as e:
            print(f"[OSK] reposition error: {e}", flush=True)


    def _hide_osk(self):
        """OSK 숨기기 + 버튼 상태 동기화"""
        if hasattr(self, "osk") and self.osk.isVisible():
            self.osk.hide()

        if hasattr(self, "btn_toggle_osk") and self.btn_toggle_osk.isChecked():
            # 시그널 루프 피하려고 블록
            try:
                self.btn_toggle_osk.blockSignals(True)
                self.btn_toggle_osk.setChecked(False)
            finally:
                self.btn_toggle_osk.blockSignals(False)


    def eventFilter(self, obj, ev):
        from PyQt5.QtCore import QEvent, Qt

        cam = getattr(self, "camera_view", None)
        crv = getattr(self, "crack_view", None)

        # === 클릭-줌(Detection View) 처리: ✅ 이제 camera_view 에서만 동작 ===
        if obj is cam:
            et = ev.type()
            if et == QEvent.MouseButtonPress:
                if ev.button() == Qt.LeftButton:
                    try:
                        # 디버그 로그로 어떤 라벨에서 받았는지 확인
                        print(
                            "[CLICK-ZOOM] left click on camera_view",
                            ev.pos(),
                        )
                        # 🔹 클릭 좌표 기준으로 bbox 찾고 crack_view에 크롭/확대 표시
                        self.on_detection_view_clicked(ev.pos(), label=cam)

                    except Exception as e:
                        print(f"[CLICK-ZOOM] on_detection_view_clicked failed: {e}")
                    return True

                elif ev.button() == Qt.RightButton:
                    try:
                        print("[CLICK-ZOOM] right click reset on camera_view")
                        self._hide_zoom_overlay()
                        self.reset_click_zoom()
                    except Exception as e:
                        print(f"[CLICK-ZOOM] reset failed: {e}")
                    return True

            elif et == QEvent.MouseButtonDblClick:
                # 더블클릭은 아무 동작도 하지 않음(초기화 방지)
                ev.accept()
                return True

        # ❌ crack_view 에서는 클릭-줌/리셋 아무 동작도 하지 않게 됨
        #    (obj is crv 인 경우 위 if 블록에 안 걸리므로, super().eventFilter 로 넘어감)

        # === OCR 다이얼로그 / OSK 처리 (기존 그대로) ===
        try:
            trocr = getattr(self, "trocr_result_container_dialog", None)
            sne = getattr(self, "serial_editor", None)
            osk = getattr(self, "osk", None)

            if obj in (trocr, sne, osk):
                et = ev.type()

                if et in (QEvent.Move, QEvent.Resize, QEvent.Show):
                    if (
                        osk
                        and osk.isVisible()
                        and getattr(self, "_osk_reposition_enabled", True)
                    ):
                        try:
                            self._reposition_osk()
                        except Exception as e:
                            print(f"[OSK] reposition failed: {e}")

                    if obj is trocr and et in (QEvent.Show, QEvent.Resize):
                        try:
                            if getattr(
                                self, "_ocr_front_img_bgr", None
                            ) is not None and getattr(self, "_ocr_front_view", None):
                                self._set_label_image_safe(
                                    self._ocr_front_view, self._ocr_front_img_bgr
                                )
                            if getattr(
                                self, "_ocr_back_img_bgr", None
                            ) is not None and getattr(self, "_ocr_back_view", None):
                                self._set_label_image_safe(
                                    self._ocr_back_view, self._ocr_back_img_bgr
                                )
                        except Exception as e:
                            print(
                                f"[OCR IMG] refresh after show/resize failed: {e}",
                                flush=True,
                            )

                elif et in (QEvent.Hide, QEvent.Close) and obj is trocr:
                    try:
                        self._hide_osk()
                    except Exception:
                        pass

        except Exception as e:
            print(f"[eventFilter] guard: {e}")

        # 표준 super 호출
        return QMainWindow.eventFilter(self, obj, ev)


    def handle_general_error(self, error_message):
        print(f"General error: {error_message}")

    def _ema_update(self, idx: int, v: float):
        a = float(getattr(self, "_ema_alpha", 0.6))
        self._conf_ema_10[idx] = (a * float(v)) + ((1.0 - a) * self._conf_ema_10[idx])

    def _pos_thresholds(
        self, base_digit_th: float, base_bt_th: float, seq_score: float = None
    ):
        # 월 자리는 더 엄격
        tY = base_digit_th
        tM1 = max(base_digit_th, 0.70)
        tM2 = max(base_digit_th, 0.65)
        tBT = base_bt_th
        tN = base_digit_th
        th = [tY, tY, tY, tY, tM1, tM2, tBT, tN, tN, tN]

        # 시퀀스 품질로 미세튜닝
        if seq_score is not None:
            try:
                s = float(seq_score)
            except (TypeError, ValueError):
                s = None
            if s is not None:
                if s >= 0.80:
                    th = [max(0.10, x - 0.05) for x in th]
                elif s <= 0.40:
                    th = [min(0.95, x + 0.05) for x in th]

        return th
    @pyqtSlot(int)
    def _schedule_tx_drain(self, delay_ms: int = 1000):
        """메인스레드 타이머로 전송 큐 드레인을 스케줄링"""
        try:
            self._tx_timer.start(int(delay_ms))
        except Exception as e:
            print(f"[TX] schedule timer error: {e}")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)   # ← 이제 제자리
        from PyQt5.QtCore import QPoint
        self._pipeline_running = False
        self._auto_seg_blocked = True
        self._measure_proc_t0 = None

        self.ocr_inference_done.connect(self._on_ocr_inference_done)
        self.mesStateReady.connect(self._on_mes_state_ready)

        # 전송 큐 드레인용 타이머 (메인스레드 소유)
        self._tx_timer = QTimer(self)
        self._tx_timer.setSingleShot(True)
        self._tx_timer.timeout.connect(self._drain_server_tx_queue)

        # UI 갱신 시그널 연결
        self.histSetId.connect(self._hist_set_id_only)
        self.scheduleTxDrain.connect(self._schedule_tx_drain)

        # -------------------- Settings / Admin defaults --------------------
        self.settings = QSettings("nepes", "CarrierDetection")
        self._ensure_admin_defaults()

        # -------------------- ID / ROI / View basics -----------------------
        self.last_displayed_crop_rect_on_scaled_image = QRect(0, 0, 0, 0)
        self.id_counter = 1

        # ROI (원본 이미지 기준, 회전 없음)
        self.roi_cx = 1990
        self.roi_cy = 1515
        self.roi_radius = 1415

        # 확대/이동 상태
        self.zoom_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self._view_reset_scheduled = False
        self._last_view_reset_size = QSize()

        # 클릭-줌 기본 옵션
        self.user_zoom_locked = False       # fit 복귀 방지 플래그
        self.click_zoom_enabled = True      # 좌클릭 확대
        self.inset_zoom_enabled = True      # PIP(오버레이) 사용
        self.click_overlay_width = 480
        self.click_overlay_height = 360
        self.click_zoom_factor_min = 1.20
        self.fit_view_padding_factor = 0.99

        # ESC 전역 단축키 준비 (오버레이 닫기/줌해제)
        try:
            self._install_global_esc()
        except Exception:
            pass

        # OSK 배치/상태
        self._osk_offset = QPoint(70, 8)
        self._osk_target_abs = None           # 절대고정 모드 쓰려면 QPoint로 지정
        self._osk_first_show_done = False
        self._osk_reposition_enabled = True
        self.osk = None                       # 다이얼로그 생성 후 붙임
        self.serial_editor = None             # 다이얼로그 생성 후 붙임

        # -------------------- Detector / Scoring params --------------------
        # 반드시 동일한 mm_per_px 사용!
        MM_PER_PX = 0.1077
        self.mm_per_px = MM_PER_PX          # 🔸헬퍼에서 참조 쉽게

        try:
            self.crack_detector = CrackDetector(
                model_path="./yolo_seg/0715_seg.engine",
                mm_per_px=MM_PER_PX,
            )
            print("[MainApp] CrackDetector initialized successfully.")
            self._wire_crack_signals()      # ✅ 여기서 '한 번만' 연결
        except Exception as e:
            self.crack_detector = None
            print(f"[MainApp ERROR] Failed to initialize CrackDetector: {e}")

        # Contamination scoring 파라미터
        self.contam_params = ContamParams(
            render_style="earth",      # 지구풍 켜기
            heat_colormap="turbo",
            heat_mask_mode="wafer",    # 웨이퍼 전체 발색(지구 느낌)
            heat_quantile=98.0,
            heat_alpha=0.80,            
            mm_per_px=MM_PER_PX,
            use_auto_wafer_circle=False,   # ROI 원 직접 전달
            diff_mode="auto",              # 자동 극성
            eval_rim_ratio=0.92,           # 림 억제
            center_exclude_ratio=0.00,     # 중앙 글레어 있으면 0.08~0.12로
            z_thresh_low=4.5,
            z_thresh_high=6.0,
            min_defect_d_mm=2.0,
            close_k_mm=2.0,
            open_k_mm=1.0,
            rim_ignore_ratio=0.90,
            rim_dominance_frac=0.70,
            force_A_area_pct=0.30,
        )
        self.last_purity_score = None       # 0~100 (높을수록 깨끗)
        self.last_contam_overlay = None     # 디버그용 오버레이 BGR

        # -------------------- Segmentation result buffers ------------------
        self.crack_analysis_results = []    # 병합된 균열 정보 리스트
        self.global_path_mask = None        # uint8
        self.global_crack_mask = None       # uint8
        self.annotated_roi_bgra = None      # 시각화 BGRA

        # -------------------- Image caches ---------------------------------
        self.current_pixmap = QPixmap()     # 화면 표시용(회전 없음)
        self.processed_roi_bgr = None       # YOLO/표시용 BGR(원형마스크 적용)
        self.cached_bgr_clean = None        # OCR용 원본 BGR(원형마스크 적용)
        self.det_input_bgr = None 


        # (기존 변수들 유지 - 필요 시 제거 검토)
        self.base_pixmap_for_zoom_manager = QPixmap()
        self.pixmap_for_current_view = QPixmap()

        # -------------------- UI -------------------------------------------

        # 기존 mouse_handler 필터 제거 (우린 eventFilter로 직접 처리)
        try:
            if hasattr(self, "mouse_handler") and self.mouse_handler:
                self.camera_view.removeEventFilter(self.mouse_handler)
        except Exception:
            pass

        # OCR 다이얼로그 라벨 바인딩(없으면 내부에서 경고만)
        try:
            self._bind_ocr_dialog_views()
        except Exception:
            pass

        # -------------------- Concurrency / Threads ------------------------
        from threading import Lock as _PyLock
        self.frame_lock = _PyLock()
        self.model_lock = _PyLock()

        # 카메라 스레드
        self.camera_thread = CameraThread()

        # (기존) 메인 디스플레이 갱신용 연결
        self.camera_thread.frame_received.connect(self.update_frame)

        # 🔹(추가) crack_view_2 프리뷰 슬롯에 '시작 전' 연결

        self.camera_thread.frame_received.connect(
            self._on_camera_frame_for_preview, Qt.QueuedConnection
        )

        # 🔸(선택) 안전망: UI 로드 후에도 한 번 더 바인딩 시도
        QTimer.singleShot(0, self._bind_camera_to_preview)

        # (기존) 에러 핸들러
        if hasattr(self, "handle_camera_error"):
            self.camera_thread.error_occurred.connect(self.handle_camera_error)

        # (기존) 카메라 시작 — 반드시 '연결 후'에!
        self.camera_thread.start()


        # -------------------- Models / OCR / YOLO placeholders -------------
        self.image_mode = False
        self.yolo_model = None
        self.sahi_model = None
        self.yolo_enabled = False
        self.target_classes = None

        self.ocr_model = None
        try:
            MODEL_DIR = Path("./trocr0430-test1")
            self.ocr_model = TrocrOCR(MODEL_DIR)
            print("TrocrOCR model loaded successfully.")
        except Exception as e:
            print(f"Failed to load TrocrOCR model: {e}")
            self.ocr_model = None

        # -------------------- External services ----------------------------
        # Snowflake
        self.snowflake_handler = None
        try:
            snowflake_config = SnowflakeConfig(
                account="NEPES-CORP",
                user=SNOWFLAKE_USER,
                password=SNOWFLAKE_PASS,
                warehouse="SEMI_WH",
                database="SEMI_DATALAKE",
                schema="EQUIPMENT",
            )
            self.snowflake_handler = SnowflakeHandler(snowflake_config)
            print("Snowflake handler initialized successfully.")
        except Exception as e:
            print(f"Failed to initialize Snowflake handler: {e}")
            self.snowflake_handler = None

        # FTP
        self.ftp_handler = None
        try:
            self.ftp_handler = SimpleFTPHandler(
                host="10.101.102.57",
                username=FTP_USER,
                password=FTP_PASS,
            )
            print("FTP handler initialized successfully.")
        except Exception as e:
            print(f"Failed to initialize FTP handler: {e}")
            self.ftp_handler = None

        # -------------------- Runtime state / timers ------------------------
        self.frame_count = 0
        self.last_ocr_result = "N/A"
        self.pause_display = False
        self.latest_frame = None
        self.detected_boxes = []
        self.purity_enabled = False
        self.frame_update_timer = QTimer(self)
        self.frame_update_timer.timeout.connect(self.update_display)


        # Purity/Camera preview 토글(기본 표시 여부)
        self.camera_preview_enabled = True
        self.setup_ui()
        QTimer.singleShot(0, self._enter_detection_ui)
        self._remember_crack_view_slot()     # 원래 자리 기억
        self._ensure_crack_view_visible()    # Purity 숨기고 Crack view 보이기
        self._install_crack_view_autoscale()
        # 클릭-줌 PIP 핸들
        self._zoom_overlay_panel = None
        self._zoom_overlay_label = None
        self._zoom_overlay_anchor = None

        # OCR 이미지 캐시(다이얼로그 리사이즈 시 재세팅용)
        self._ocr_front_img_bgr = None
        self._ocr_back_img_bgr = None

        # 신뢰도 EMA/히스테리시스 (YYYYMMBTNNN 10 슬롯)
        self._conf_ema_10 = [0.0] * 10
        self._mask_prev_10 = ["X"] * 10
        self._ema_alpha = 0.60
        self._hyst_margin_digit = 0.06
        self._hyst_margin_bt = 0.08

        # -------------------- Networking / etc. -----------------------------
        self.server_transmission_queue = []
        self.server_transmission_in_progress = False

        # -------------------- Misc UI niceties ------------------------------
        try:
            if hasattr(self, "nepes_logo"):
                self._titlebar_doubleclick_maximize(self.nepes_logo)
                self._titlebar_drag_enable(self.nepes_logo)
        except Exception:
            pass

        # MES 칩 초기 상태
        try:
            self._set_mes_state("unknown")
        except Exception:
            pass

        # 1) 팝업 캐시/사이클 초기화(부팅 시 1회)
        self._mes_popup_cache = {}        # {"nonce":int, "serial":str, "canonical":str, "exists":bool, "ts":float}
        self._mes_verified_cycle = False  # 팝업 OK~전송/History 동안 판정 고정

        # 2) 조회 결과 시그널 -> 슬롯 연결 (중복 방지)
        try:
            self.mesStateReady.disconnect(self._on_mes_state_ready)
        except Exception:
            pass
        self.mesStateReady.connect(self._on_mes_state_ready)

        # TCP 서버
        self.setup_tcp_server()

        print("[INIT] MainApp initialization complete. ROI Cfg for ORIGINAL Img (No Rotation in Pipe).")


    def _install_topbar_and_migrate_admin(self):
        # hotkey: Ctrl+,
        try:
            from PyQt5.QtWidgets import QShortcut
            from PyQt5.QtGui import QKeySequence
            sc = QShortcut(QKeySequence("Ctrl+,"), self)
            sc.activated.connect(self.request_admin_and_open_settings)
        except Exception:
            pass
        # --- SAFEGUARD: ensure Admin Settings QAction exists and is connected ---
        from PyQt5.QtWidgets import QAction
        try:
            _ = self.act_admin_settings  # check existence
        except AttributeError:
            self.act_admin_settings = None
        if self.act_admin_settings is None:
            try:
                self.act_admin_settings = self.findChild(QAction, "act_admin_settings")
            except Exception:
                self.act_admin_settings = None
        if self.act_admin_settings is None:
            self.act_admin_settings = QAction("Admin Settings", self)
            self.act_admin_settings.setObjectName("act_admin_settings")
        try:
            self.act_admin_settings.triggered.disconnect()
        except Exception:
            pass
        self.act_admin_settings.triggered.connect(self.request_admin_and_open_settings)

        from PyQt5.QtCore import QPoint, QSize, Qt
        from PyQt5.QtGui import QColor, QFont, QPixmap
        from PyQt5.QtWidgets import QFrame
        from PyQt5.QtWidgets import QFrame as QDiv
        from PyQt5.QtWidgets import (
            QGraphicsDropShadowEffect,
            QHBoxLayout,
            QLabel,
            QPushButton,
            QSizePolicy,
        )

        if getattr(self, "topBar", None):
            return

        # 기존 메뉴바 숨김
        try:
            mb = self.menuBar()
            if mb:
                for act in list(mb.actions()):
                    t = (act.text() or "").strip().lower()
                    if t in ("file", "camera image", "admin", "camera", "carrier image"):
                        act.setVisible(False)
                mb.setVisible(False)
        except Exception as e:
            print(f"[TOPBAR] hide menubar warn: {e}")

        # ===== TopBar =====
        self.topBar = QFrame(self)
        self.topBar.setObjectName("topBar")
        self.topBar.setAttribute(Qt.WA_StyledBackground, True)
        self.topBar.setFixedHeight(60)
        self.topBar.setStyleSheet("""
        /* ===== Lux Mono TopBar ================================================ */
        #topBar {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                                    stop:0 #17191B, stop:1 #1E2124);
        border-bottom: 1px solid rgba(255,255,255,0.08);
        }
        QLabel#logo {
        color: #FFC83D;
        font-weight: 900;
        letter-spacing: .3px;
        }
        QLabel#title {
        color: #EDEFF2;
        font-weight: 600;
        letter-spacing: .2px;
        font-size: 16pt;
        }
        QPushButton[pill="1"] {
        min-height: 26px;
        padding: 2px 8px;
        border-radius: 12px;
        background: rgba(255,255,255,0.10);
        color: #E3E6EA;
        border: 1px solid rgba(255,255,255,0.18);
        font-weight: 600;
        font-size: 11pt;
        }
        QPushButton[pill="1"]:hover   { background: rgba(255,255,255,0.16); }
        QPushButton[pill="1"]:pressed { background: rgba(255,255,255,0.22); }
        QLabel#chip {
        background: rgba(255,255,255,0.10);
        color: #D5D9DF;
        border: 1px solid rgba(255,255,255,0.18);
        border-radius: 12px;
        padding: 5px 12px;
        font-weight: 700;
        font-size: 13pt;
        }
        QFrame#vline { background: rgba(255,255,255,0.14); }
        QPushButton[role="win"] {
        background: transparent;
        color: #C7CCD3;
        border: none;
        padding: 6px 12px;
        font-size: 15px;
        border-radius: 6px;
        }
        QPushButton[role="win"]:hover { background: rgba(255,255,255,0.12); }
        QPushButton#closeBtn[role="win"]:hover { background: #E53935; color: #fff; }
        #accent {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                                    stop:0 #5E6368, stop:0.5 #6E7378, stop:1 #7A8086);
        }
        """)

        root = QHBoxLayout(self.topBar)
        root.setContentsMargins(16, 6, 16, 6)
        root.setSpacing(12)

        # ---- 좌측: nepes + Title + Setting ----
        leftWrap = QFrame(self.topBar)
        leftWrap.setAttribute(Qt.WA_StyledBackground, True)
        l = QHBoxLayout(leftWrap)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(8)

        # 로고
        logo_path_png = "icons/nepes_logo.png"
        logo_path_svg = "icons/nepes_logo.svg"

        def _make_logo_label():
            SHIFT = 6  # px 만큼 아래로

            lbl = QLabel(leftWrap)
            lbl.setObjectName("logoImg")
            lbl.setAttribute(Qt.WA_TranslucentBackground, True)
            lbl.setMinimumHeight(28 + SHIFT)
            lbl.setMaximumHeight(32 + SHIFT)
            lbl.setStyleSheet("#logoImg { padding-top: %dpx; }" % SHIFT)

            pix = QPixmap()
            if pix.load(logo_path_png):
                target_h = 28
                scaled = pix.scaledToHeight(target_h, Qt.SmoothTransformation)
                lbl.setPixmap(scaled)
                return lbl

            try:
                from PyQt5.QtSvg import QSvgWidget
                import os
                if os.path.exists(logo_path_svg):
                    svg = QSvgWidget(logo_path_svg, leftWrap)
                    svg.setObjectName("logoImg")
                    svg.setFixedHeight(28)
                    svg.setFixedWidth(int(28 * 3.6))
                    return svg
            except Exception:
                pass

            txt = QLabel("nepes", leftWrap)
            txt.setObjectName("logo")
            f_logo = QFont()
            f_logo.setPointSize(26)
            f_logo.setBold(True)
            txt.setFont(f_logo)
            return txt

        self.logo = _make_logo_label()
        try:
            logoShadow = QGraphicsDropShadowEffect(self.logo)
            logoShadow.setBlurRadius(14)
            logoShadow.setOffset(0, 1)
            logoShadow.setColor(QColor(0, 0, 0, 120))
            self.logo.setGraphicsEffect(logoShadow)
        except Exception:
            pass

        # 타이틀
        self.titleLabel = QLabel("AI Detection of Carrier Crack", leftWrap)
        self.titleLabel.setObjectName("title")
        f_title = QFont()
        f_title.setPointSize(16)
        f_title.setWeight(QFont.DemiBold)
        self.titleLabel.setFont(f_title)

        logo_h = 26
        try:
            if isinstance(self.logo, QLabel) and self.logo.pixmap():
                logo_h = max(22, min(32, self.logo.pixmap().height()))
        except Exception:
            pass
        self.titleLabel.setFixedHeight(logo_h)
        self.titleLabel.setAlignment(Qt.AlignVCenter)
        self.titleLabel.setContentsMargins(0, 0, 0, 0)

        # Setting 버튼
        self.btn_title_settings = QPushButton("Setting", leftWrap)
        self.btn_title_settings.setObjectName("btn_title_settings")
        self.btn_title_settings.setProperty("pill", "1")
        self.btn_title_settings.setCursor(Qt.PointingHandCursor)
        self.btn_title_settings.setFixedHeight(28)
        pillShadow = QGraphicsDropShadowEffect(self.btn_title_settings)
        pillShadow.setBlurRadius(16)
        pillShadow.setOffset(0, 2)
        pillShadow.setColor(QColor(0, 0, 0, 90))
        self.btn_title_settings.setGraphicsEffect(pillShadow)
        self.btn_title_settings.setShortcut("Alt+S")
        self.btn_title_settings.setFocusPolicy(Qt.StrongFocus)
        # 위젯 단위로 폰트-가족/볼드 강제 (QSS에 의해 덮어써지는 것을 방지)
        try:
            self.btn_title_settings.setFont(QFont("Noto Sans", 12, QFont.Bold))
        except Exception:
            pass
        # 더 확실하게 우선 적용하려면 인라인 스타일로도 설정
        self.btn_title_settings.setStyleSheet(
            'font-family: "Noto Sans", "DejaVu Sans", Sans-serif; font-weight: 700; font-size: 12pt;'
        )
        l.addWidget(self.logo, 0, Qt.AlignVCenter)
        l.addWidget(self.titleLabel, 0, Qt.AlignVCenter)
        idx_logo = l.indexOf(self.logo)
        if idx_logo >= 0:
            l.insertSpacing(idx_logo + 1, 14)        
        l.addWidget(self.btn_title_settings, 0, Qt.AlignVCenter)

        root.addWidget(leftWrap, 0, Qt.AlignLeft | Qt.AlignVCenter)
        root.addStretch(1)

        # ---- 우측: 칩 + 구분선 + 윈도우 버튼 ----
        try:
            self.wafer_chip
        except AttributeError:
            self.wafer_chip = QLabel('12" Carrier', self.topBar)
            self.wafer_chip.setObjectName("chip")
            self.wafer_chip.setFixedHeight(34)
        root.addWidget(self.wafer_chip, 0, Qt.AlignVCenter)

        vline = QDiv(self.topBar)
        vline.setObjectName("vline")
        vline.setFixedWidth(1)
        vline.setFixedHeight(22)
        root.addWidget(vline, 0, Qt.AlignVCenter)

        self.btn_min = QPushButton("–", self.topBar)
        self.btn_min.setObjectName("minBtn")
        self.btn_min.setProperty("role", "win")
        self.btn_max = QPushButton("▢", self.topBar)
        self.btn_max.setObjectName("maxBtn")
        self.btn_max.setProperty("role", "win")
        self.btn_close = QPushButton("×", self.topBar)
        self.btn_close.setObjectName("closeBtn")
        self.btn_close.setProperty("role", "win")
        for b in (self.btn_min, self.btn_max, self.btn_close):
            b.setFixedSize(QSize(40, 36))
            b.setCursor(Qt.PointingHandCursor)
            root.addWidget(b, 0, Qt.AlignRight | Qt.AlignVCenter)

        # ---- 하단 얇은 액센트 바 ----
        self._topbar_accent = QDiv(self.topBar)
        self._topbar_accent.setFixedHeight(2)
        self._topbar_accent.setObjectName("accent")
        self._topbar_accent.setStyleSheet("""
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                                        stop:0 #5E5E5E, stop:0.5 #6B6B6B, stop:1 #7A7A7A);
        """)

        def _place_accent():
            self._topbar_accent.setParent(self.topBar)
            self._topbar_accent.move(0, self.topBar.height() - 2)
            self._topbar_accent.resize(self.topBar.width(), 2)
            self._topbar_accent.show()
            self._topbar_accent.raise_()

        # ★ 핵심: content 영역에 삽입하지 말고 메뉴 영역으로 올린다
        try:
            self.setMenuWidget(self.topBar)
        except Exception as e:
            # 드문 환경에서의 폴백
            print(f"[TOPBAR] setMenuWidget warn: {e}")
            cw = self.centralWidget()
            if cw and cw.layout():
                cw.layout().insertWidget(0, self.topBar)
            else:
                self.topBar.setParent(cw or self)
                self.topBar.move(0, 0)
                self.topBar.raise_()
                self.topBar.show()

        _place_accent()

        # 안전한 리사이즈 후킹
        old_resize = getattr(self.topBar, "resizeEvent", None)

        def _resize_fix(e):
            try:
                _place_accent()
            finally:
                if callable(old_resize):
                    old_resize(e)

        self.topBar.resizeEvent = _resize_fix

        # 윈도우 컨트롤
        self.btn_min.clicked.connect(self.showMinimized)

        def _toggle_max():
            if self.isMaximized():
                self.showNormal()
                self.btn_max.setText("▢")
            else:
                self.showMaximized()
                self.btn_max.setText("❐")

        self.btn_max.clicked.connect(_toggle_max)
        self.btn_close.clicked.connect(self.close)
        self.btn_title_settings.clicked.connect(self._open_settings_from_titlebar)

        # 프레임리스 드래그(프레임리스가 아닐 땐 무시)
        if bool(self.windowFlags() & Qt.FramelessWindowHint):
            def _drag_start(e):
                if e.button() == Qt.LeftButton:
                    self._drag_pos = e.globalPos() - self.frameGeometry().topLeft()
            def _drag_move(e):
                if e.buttons() & Qt.LeftButton:
                    self.move(e.globalPos() - getattr(self, "_drag_pos", QPoint()))
            self.topBar.mousePressEvent = _drag_start
            self.topBar.mouseMoveEvent = _drag_move

        # 상태바 숨김
        try:
            sb = self.statusBar()
            if sb:
                sb.setVisible(False)
        except Exception:
            pass


    # ===== [PATCH] titlebar handler (inside MainApp) =====
    def _open_settings_from_titlebar(self):
        try:
            self.request_admin_and_open_settings()
        except Exception as e:
            print(f"[SETTINGS] open error: {e}")

    def _ensure_purity_panel(self):
        from PyQt5.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget

        if hasattr(self, "pbar_purity"):
            return
        self.purityPanel = QWidget(self)
        pv = QVBoxLayout(self.purityPanel)
        pv.setContentsMargins(6, 6, 6, 6)
        self.lbl_purity_title = QLabel(
            "Purity Score (0~100, 높을수록 깨끗)", self.purityPanel
        )
        self.lbl_purity_title.setStyleSheet("font-weight:700;")
        self.pbar_purity = QProgressBar(self.purityPanel)
        self.pbar_purity.setRange(0, 100)
        pv.addWidget(self.lbl_purity_title)
        pv.addWidget(self.pbar_purity)

        # try:
        #     host = self.crack_view.parentWidget()
        #     lay = host.layout()
        #     lay.replaceWidget(self.crack_view, self.purityPanel)
        #     self.crack_view.setParent(None)
        # except Exception as e:
        #     print(f"[PURITY] fallback attach warn: {e}")
        #     # TODO: 필요 시 우측 패널 컨테이너에 addWidget 하세요.
    def _remember_crack_view_slot(self):
        """크랙뷰의 원래 부모/레이아웃/인덱스를 저장."""
        cv = getattr(self, "crack_view", None)
        if not cv:
            return
        par = cv.parentWidget()
        lay = par.layout() if par else None
        self._crv_slot = {
            "parent": par,
            "layout": lay,
            "index": (lay.indexOf(cv) if lay else -1),
        }

    def _ensure_crack_view_in_layout(self):
        """크랙뷰가 레이아웃에서 떨어져 있으면 원 위치로 복귀."""
        cv = getattr(self, "crack_view", None)
        slot = getattr(self, "_crv_slot", None)
        if not cv or not slot:
            return
        # 이미 부모가 있고 보이면 OK
        if cv.parentWidget() and cv.isVisible():
            return
        par = slot["parent"]
        lay = slot["layout"]
        idx = slot["index"]
        if par and lay:
            # parent 없으면 되돌려놓기
            if cv.parentWidget() is None:
                cv.setParent(par)
            if lay.indexOf(cv) < 0:
                if 0 <= idx < (lay.count() + 1):
                    lay.insertWidget(idx, cv)
                else:
                    lay.addWidget(cv)
            cv.show()
            cv.raise_()


    def _get_history_tbl(self):
        return (
            getattr(self, "tbl_history", None)
            or getattr(self, "prev_table", None)
            or getattr(self, "history_table", None)
        )

    def _ensure_history_schema(self, tbl):
        """히스토리 컬럼 스키마(5컬럼) 강제: MES/Status 제거"""
        if not tbl:
            return
        headers = ["ID", "Date Time", "Serial", "Process", "Crack(cm)"]  # ✅ 5컬럼
        if tbl.columnCount() < len(headers):
            tbl.setColumnCount(len(headers))

        from PyQt5.QtWidgets import QTableWidgetItem
        from PyQt5.QtCore import Qt

        for i, h in enumerate(headers):
            it = tbl.horizontalHeaderItem(i)
            if it is None:
                it = QTableWidgetItem(h)
                tbl.setHorizontalHeaderItem(i, it)
            else:
                it.setText(h)
            try:
                it.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
            except Exception:
                pass


    def setup_history_table_ux(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QHeaderView

        t = getattr(self, "prev_table", None)
        if not t:
            return

        t.setShowGrid(True)
        t.setAlternatingRowColors(True)
        t.setWordWrap(False)
        t.setSortingEnabled(False)

        hh = t.horizontalHeader()
        # ▶ 중앙 정렬
        try:
            hh.setDefaultAlignment(Qt.AlignCenter)
        except Exception:
            # 구버전 호환
            for i in range(t.columnCount()):
                it = t.horizontalHeaderItem(i)
                if it:
                    it.setTextAlignment(Qt.AlignCenter)

        # Stretch는 일단 걸어두되, 아래 tune_prev_table_basic()에서 최종 정책으로 덮어쓴다
        hh.setSectionResizeMode(QHeaderView.Stretch)

        vh = t.verticalHeader()
        vh.setVisible(False)
        vh.setDefaultSectionSize(38)



    def init_history_table(self, tbl):
        # 동작/모양
        tbl.setAlternatingRowColors(True)
        tbl.setShowGrid(True)
        tbl.setGridStyle(Qt.SolidLine)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        tbl.setWordWrap(False)
        tbl.setFocusPolicy(Qt.NoFocus)

        # 헤더
        hh, vh = tbl.horizontalHeader(), tbl.verticalHeader()
        vh.setVisible(False)
        vh.setDefaultSectionSize(28)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hh.setStretchLastSection(True)

        # 다크 테마 팔레트(흰 줄무늬 제거)
        pal = tbl.palette()
        pal.setColor(QPalette.Base,           QColor("#121418"))  # 기본 행
        pal.setColor(QPalette.AlternateBase,  QColor("#171a20"))  # 번갈아 행(짙은 회색)
        pal.setColor(QPalette.Text,           QColor("#E8EAED"))
        pal.setColor(QPalette.Highlight,      QColor("#2a3b6b"))
        pal.setColor(QPalette.HighlightedText,QColor("#FFFFFF"))
        pal.setColor(QPalette.Button,         QColor("#121418"))
        pal.setColor(QPalette.ButtonText,     QColor("#E8EAED"))
        tbl.setPalette(pal)

        # 세부 스타일(그리드/헤더/선택색)
        tbl.setStyleSheet("""
        QTableView {
            background: #121418;
            alternate-background-color: #171a20;
            color: #E8EAED;
            gridline-color: #2b2f38;
        }
        QTableView::item:selected {
            background: #2a3b6b;
            color: #ffffff;
        }
        QHeaderView::section {
            background: #1a1d23;
            color: #E8EAED;
            padding: 6px 8px;
            border: 0px;
            border-right: 1px solid #2b2f38;
        }
        QTableCornerButton::section { background: #1a1d23; border: 0; }
        """)

    def _history_begin_run(self):
        tbl = self._get_history_tbl()
        if not tbl:
            print("[HIST] begin_run: table missing")
            return

        self._ensure_history_schema(tbl)

        row = 0
        tbl.insertRow(row)

        run_id = int(getattr(self, "history_next_id", 1))
        self.history_next_id = run_id + 1
        self.current_run_id = run_id
        self.history_running_row = row

        from PyQt5.QtWidgets import QTableWidgetItem
        from PyQt5.QtCore import Qt
        from datetime import datetime

        tbl.blockSignals(True)
        try:
            def _set(r, c, text):
                it = tbl.item(r, c)
                if it is None:
                    it = QTableWidgetItem("")
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    it.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
                    tbl.setItem(r, c, it)  # ✅ 생성 시에만 setItem

                it.setText("" if text is None else str(text))
                it.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)

            _set(row, 0, run_id)
            _set(row, 1, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

            try:
                cur_serial = (self.get_serial_text() or "").strip().upper()
            except Exception:
                cur_serial = ""
            _set(row, 2, cur_serial or "-")
            _set(row, 3, "G1000")
            _set(row, 4, "...")  # Crack(cm) 프리 표시

        finally:
            tbl.blockSignals(False)

        tbl.scrollToTop()
        self._apply_history_latest_highlight()

        print(f"[HIST] begin_run: row=0 id={run_id}")

    def _history_finalize_current(self, *, serial: str, crack_cm: float, mes_ok: bool = None):
        """✅ MES/Status 컬럼 제거 버전: mes_ok는 받아도 무시(호출부 호환)"""
        tbl = self._get_history_tbl()
        if not tbl:
            print("[HIST] finalize: table missing")
            return

        self._ensure_history_schema(tbl)

        row = getattr(self, "history_running_row", None)
        if row is None or row < 0 or row >= tbl.rowCount():
            row = 0
            tbl.insertRow(row)

            run_id = int(getattr(self, "current_run_id", None) or getattr(self, "history_next_id", 1))
            if getattr(self, "current_run_id", None) is None:
                self.current_run_id = run_id
                self.history_next_id = max(int(getattr(self, "history_next_id", 1)), run_id + 1)

            from PyQt5.QtWidgets import QTableWidgetItem
            from PyQt5.QtCore import Qt
            from datetime import datetime

            def _set_new(r, c, text):
                it = QTableWidgetItem("" if text is None else str(text))
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                it.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
                tbl.setItem(r, c, it)

            _set_new(row, 0, run_id)
            _set_new(row, 1, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            _set_new(row, 3, "G1000")

        from PyQt5.QtWidgets import QTableWidgetItem
        from PyQt5.QtCore import Qt

        tbl.blockSignals(True)
        try:
            def _set(r, c, text):
                it = tbl.item(r, c)
                if it is None:
                    it = QTableWidgetItem("")
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    it.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
                    tbl.setItem(r, c, it)   # ✅ 생성 시에만 setItem

                it.setText("" if text is None else str(text))
                it.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)

            _set(row, 2, (serial or "").strip().upper())
            try:
                _set(row, 4, f"{float(crack_cm):.2f}")
            except Exception:
                _set(row, 4, "-")

        finally:
            tbl.blockSignals(False)

        self.history_running_row = None
        tbl.scrollToTop()
        self._apply_history_latest_highlight()

        print(f"[HIST] finalize: row={row} serial={serial} crack_cm={crack_cm}")




    def _history_install_id_guard(self):
        tbl = self._get_history_tbl()
        if not tbl:
            return
        self._ensure_history_schema(tbl)

        if not hasattr(self, "_hist_guard_busy"):
            self._hist_guard_busy = False
        try:
            tbl.itemChanged.disconnect(self._on_history_item_changed)
        except Exception:
            pass
        tbl.itemChanged.connect(self._on_history_item_changed)


    def _on_history_item_changed(self, item):
        """0번 열(ID)에 UUID 비슷한 문자열이 들어오면 강제로 정수 ID로 교정."""
        from PyQt5.QtCore import Qt

        if self._hist_guard_busy or item is None:
            return
        if item.column() != 0:
            return
        txt = (item.text() or "").strip()
        if not txt:
            return

        if self._looks_like_uuid(txt):
            self._hist_guard_busy = True
            try:
                # 1) 사이클 중이면 그 ID로 고정
                ui_id = getattr(self, "current_run_id", None)
                if ui_id is None:
                    # 2) 아니면 현재 테이블의 최대 정수 ID + 1 로 지정
                    ui_id = self._history_next_seq_from_table()

                # 표시값은 연속 번호, UUID는 숨김 데이터(UserRole)로 보관
                item.setText(str(int(ui_id)))
                try:
                    item.setData(Qt.UserRole, txt)  # DB UUID는 여기 숨김 저장
                except Exception:
                    pass
            finally:
                self._hist_guard_busy = False

    def _looks_like_uuid(self, s: str) -> bool:
        """단순 휴리스틱: 하이픈 포함/16자 이상/hex 문자 위주면 UUID로 간주."""
        if len(s) < 16:
            return False
        hyphen = '-' in s
        hexish = all(c.isdigit() or c.lower() in 'abcdef-' for c in s)
        return hyphen and hexish

    def _history_next_seq_from_table(self) -> int:
        """히스토리 표의 0번 열에서 가장 큰 정수값+1 반환. 없으면 self.history_next_id 사용."""
        tbl = getattr(self, "tbl_history", None)
        if not tbl:
            return max(1, int(getattr(self, "history_next_id", 1)))
        mx = 0
        for r in range(tbl.rowCount()):
            it = tbl.item(r, 0)
            if not it:
                continue
            t = (it.text() or "").strip()
            try:
                v = int(t)
                if v > mx:
                    mx = v
            except Exception:
                # 숫자가 아니면 무시(이미 가드가 정리할 것)
                pass
        # self.history_next_id도 함께 진도 맞춤(선택 사항)
        try:
            if hasattr(self, "history_next_id"):
                self.history_next_id = max(self.history_next_id, mx + 1)
        except Exception:
            pass
        return mx + 1 if mx > 0 else max(1, int(getattr(self, "history_next_id", 1)))

    def _style_history_table(self):
        tbl = getattr(self, "tbl_history", None)
        if not tbl:
            return

        # 2-1) 헤더/그리드 스타일(QSS): 컬럼 구분선, 하단선, 그리드 색
        tbl.setStyleSheet("""
    /* 히스토리 테이블 헤더 구분선/가독성 */
    QTableWidget#tbl_history QHeaderView::section {
        background-color: #202225;
        color: #E6E6E6;
        font-weight: 600;
        padding: 6px 10px;
        border-right: 1px solid rgba(255,255,255,0.15);
        border-bottom: 1px solid rgba(255,255,255,0.20);
    }
    QTableWidget#tbl_history QHeaderView::section:last {
        border-right: none;
    }
    /* 그리드/행 구분선 */
    QTableWidget#tbl_history {
        gridline-color: rgba(255,255,255,0.12);
    }
    QTableWidget#tbl_history::item {
        border-bottom: 1px solid rgba(255,255,255,0.08);
    }
    """)

        # 2-2) 그리드/정렬/하이라이트
        tbl.setShowGrid(True)
        tbl.setGridStyle(Qt.SolidLine)
        hh = tbl.horizontalHeader()
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hh.setHighlightSections(False)                 # 선택 시 헤더 배경 튀는 것 완화
        hh.setTextElideMode(Qt.ElideRight)             # 긴 제목은 … 처리
        hh.setStretchLastSection(True)                 # 마지막 컬럼은 남는 공간 채움
        hh.setMinimumSectionSize(80)

        # 2-3) 컬럼 리사이즈 정책(예: ID/날짜는 내용기준, 나머지는 자동)
        #     필요시 컬럼 인덱스 조정: 0:ID, 1:Report_datetime, 2:Serial, 3:Process, 4:Longest_crack ...
        try:
            hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # ID
            hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)  # Report_datetime
            hh.setSectionResizeMode(2, QHeaderView.Stretch)           # Serial_number
            hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)  # Process_number
            hh.setSectionResizeMode(4, QHeaderView.ResizeToContents)  # Longest_crack
        except Exception:
            pass

        # 2-4) 긴 헤더 원문은 툴팁으로 전체 노출
        for c in range(tbl.columnCount()):
            it = tbl.horizontalHeaderItem(c)
            if it is None:
                it = QTableWidgetItem(tbl.model().headerData(c, Qt.Horizontal) or "")
                tbl.setHorizontalHeaderItem(c, it)
            it.setToolTip(it.text())

    def _enforce_header_min_widths(self):
        if not getattr(self, "prev_table", None):
            return
        t = self.prev_table
        hh = t.horizontalHeader()
        fm = hh.fontMetrics()
        # 표기와 인덱스가 다르면 텍스트만 바꾸세요.
        headers = [
            ("ID", 0),
            ("Report_datetime", 1),
            ("Serial_number", 2),
            ("Process_number", 3),
            ("Longest_crack", 4),
        ]
        pad = 24  # QSS padding 고려
        for text, i in headers:
            w = fm.horizontalAdvance(text) + pad
            # 현재 힌트/최소폭과 비교해 더 큰 값으로 리사이즈
            target = max(hh.sectionSizeHint(i), w, hh.minimumSectionSize())
            hh.resizeSection(i, target)
        # 말줄임 금지(헤더)
        hh.setTextElideMode(Qt.ElideNone)

    def _apply_hotfix_now(self):
        # 0) Admin 기본값/해시 보장(최초 1회 성격이지만 안전하게 호출)
        try:
            if hasattr(self, "_ensure_admin_defaults"):
                self._ensure_admin_defaults()
        except Exception:
            pass

        # 1) [설정] 액션을 비번 게이트로 확실히 연결
        try:
            self.act_admin_settings.triggered.disconnect()
        except Exception:
            pass
        try:
            self.act_admin_settings.setEnabled(True)
            self.act_admin_settings.triggered.connect(self.request_admin_and_open_settings)
        except Exception as e:
            print(f"[HOTFIX] connect settings action warn: {e}")

        # 2) [스타일] 실제 시작 버튼 객체명 맞추기 + 인라인 스타일 제거 후 상위-QSS 적용
        btn_selectors = []
        for name in ("btn_toggle_yolo", "btn_start_process", "btn_start"):
            b = getattr(self, name, None)
            if b:
                try:
                    # 버튼 자체에 걸린 인라인 스타일이 있으면 상위 QSS가 안 먹음 → 비움
                    if b.styleSheet():
                        b.setStyleSheet("")
                    # 필요하면 기본 버튼으로도 취급(포커스 테두리 보이게)
                    b.setAutoDefault(True)
                except Exception:
                    pass
                btn_selectors.append(f"QPushButton#{b.objectName()}")

        if btn_selectors:
            sel = ", ".join(btn_selectors)
            sel_hover = ", ".join(s + ":hover" for s in btn_selectors)
            sel_pressed = ", ".join(s + ":pressed" for s in btn_selectors)
            sel_focus = ", ".join(s + ":focus" for s in btn_selectors)
            sel_default = ", ".join(s + ":default" for s in btn_selectors)

            css = f"""
    /* === Start Process 버튼: 테두리 가시성 강화 (덮어쓰기 안전) === */
    {sel} {{
        border: 2px solid rgba(255,255,255,0.65);
        border-radius: 8px;
        padding: 6px 12px;
    }}
    {sel_hover} {{
        border: 2px solid rgba(255,255,255,0.90);
    }}
    {sel_pressed} {{
        border: 2px solid rgba(255,255,255,1.00);
    }}
    {sel_focus}, {sel_default} {{
        border: 2px solid #66CCFF; /* 포커스/디폴트 하이라이트 */
    }}
    """
            try:
                self.setStyleSheet((self.styleSheet() or "") + "\n" + css)
            except Exception as e:
                print(f"[HOTFIX] setStyleSheet warn: {e}")

        # 3) [히스토리 표] 그리드/가시성 강화
        tbl = getattr(self, "tbl_history", None) or getattr(self, "history_table", None) or getattr(self, "prev_table", None)
        if tbl:
            try:
                tbl.setShowGrid(True)
                tbl.setAlternatingRowColors(True)
                # 헤더/셀 라인 얇게 표시
                tcss = """
    QTableView { gridline-color: rgba(255,255,255,70); }
    QHeaderView::section { border: 1px solid rgba(255,255,255,80); }
    QTableView::item { border-bottom: 1px solid rgba(255,255,255,40); }
    """
                tbl.setStyleSheet((tbl.styleSheet() or "") + tcss)
            except Exception as e:
                print(f"[HOTFIX] table grid warn: {e}")

    def tune_prev_table_basic(self):
        t = self.prev_table
        hdr = t.horizontalHeader()
        hdr.setVisible(True)
        hdr.setTextElideMode(Qt.ElideNone)          # 헤더 말줄임 방지
        hdr.setMinimumSectionSize(60)
        t.setWordWrap(False)

        # ID/길이/공정번호: 내용폭 기준, 나머지: 가용폭 스트레치
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # ID
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)  # Report_datetime (헤더/값 잘리지 않도록)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)           # Serial_number
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)  # Process_number
        hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)  # Longest_crack

        hdr.setStretchLastSection(False)  # (마지막만 과도하게 늘어나는 것 방지)

    def _on_send_finished_feedback(self, success: bool, message: str):
        """전송 완료 신호 수신 → UI/알림 정리"""
        try:
            # Start/Stop 버튼 텍스트/상태 복구(이중보호)
            if hasattr(self, "btn_toggle_yolo"):
                self.btn_toggle_yolo.setEnabled(True)
                if self.btn_toggle_yolo.isChecked():
                    self.btn_toggle_yolo.setText("Stop Process")
                else:
                    self.btn_toggle_yolo.setText("Start Process")
        except Exception:
            pass

        # 사용자 메시지
        try:
            self._toast(message, ok=bool(success), msec=1500)
        except Exception:
            from PyQt5.QtWidgets import QMessageBox
            if success:
                QMessageBox.information(self, "알림", message)
            else:
                QMessageBox.warning(self, "오류", message)

        # 다음 사이클에서 다시 OK 허용
        self._mes_verified_cycle = False

    def _init_history_table(self):
        t = self._get_history_tbl()
        if not t:
            return
        self._ensure_history_schema(t)

        t.setSelectionBehavior(t.SelectRows)
        t.setSelectionMode(t.SingleSelection)
        t.setSortingEnabled(False)

        try:
            if t.objectName() != "tbl_history":
                t.setObjectName("tbl_history")
        except Exception:
            pass

    def _enter_detection_ui(self):
        """검출 UI(History 포함)가 보이도록 페이지/위젯 상태를 맞춘다."""
        # 1) History 테이블 초기화/스타일은 항상 보장
        tbl = self._get_history_tbl()
        if tbl:
            self._ensure_history_schema(tbl)
            tbl.setVisible(True)

        # 2) 여기에서 '검출 버튼 눌렀을 때 바뀌는 UI'를 그대로 옮겨
        # 예: stackedWidget 페이지 변경 / groupbox show / splitter sizes 등
        sw = getattr(self, "stackedWidget", None)
        page = getattr(self, "page_detection", None)
        if sw and page:
            sw.setCurrentWidget(page)

        # (필요 시) 특정 프레임/그룹 박스가 숨겨져 있으면 show
        w = getattr(self, "history_panel", None)  # 실제 이름에 맞게
        if w:
            w.setVisible(True)


    def _bind_camera_to_preview(self):
        """카메라 프레임 시그널을 crack_view_2로 연결"""
        from PyQt5.QtCore import Qt

        cam = getattr(self, "camera_thread", None) or getattr(self, "cameraThread", None) \
            or getattr(self, "camera", None)
        if cam is None:
            print("[PREVIEW] camera thread/obj not found")
            return

        # 이미 한번 연결했다면 재연결 방지
        if getattr(self, "_preview_cam_bound", False):
            return

        for sig_name in ("frameReady", "frame", "new_frame", "newFrame"):
            sig = getattr(cam, sig_name, None)
            if sig:
                try:
                    sig.connect(self._on_camera_frame_for_preview, Qt.QueuedConnection)
                    self._preview_cam_bound = True
                    print(f"[PREVIEW] bound to camera signal: {sig_name}")
                    break
                except Exception as e:
                    print(f"[PREVIEW] failed to bind {sig_name}: {e}")
        if not getattr(self, "_preview_cam_bound", False):
            print("[PREVIEW] no suitable camera frame signal found")


    def _bgr_to_qpixmap(self, bgr):
        import cv2
        from PyQt5.QtGui import QImage, QPixmap
        if bgr is None:
            return None
        if len(bgr.shape) == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
        return QPixmap.fromImage(qimg)

    @pyqtSlot(object)
    def _on_camera_frame_for_preview(self, frame_bgr):
        """카메라 원본 프레임을 crack_view_2에 '채워 넣기(cover)' 방식으로 표출"""
        from PyQt5.QtCore import Qt
        if self.preview_view is None or frame_bgr is None:
            return

        pm = self._bgr_to_qpixmap(frame_bgr)
        if pm is None:
            return

        # 라벨 사이즈
        w, h = self.preview_view.width(), self.preview_view.height()
        if w <= 0 or h <= 0:
            return

        # ✅ 핵심: 레터박스 제거용 - 세로 기준으로 확대 → 가로는 넘친 부분 크롭
        #    (CSS의 object-fit: cover와 동일한 동작)
        scaled = pm.scaled(w, h, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)

        # QLabel은 기본적으로 영역을 넘는 픽스맵을 클리핑함.
        # 가운데 정렬하면 좌우가 균등하게 잘림 → 레터박스 제거 + 캐리어 확대
        self.preview_view.setScaledContents(False)     # 왜곡 방지(추가 스케일 금지)
        self.preview_view.setAlignment(Qt.AlignCenter) # 중앙 클리핑
        self.preview_view.setPixmap(scaled)

        self.preview_view = self.findChild(QLabel, "crack_view_2")
        if self.preview_view:
            self.preview_view.setStyleSheet("""
                QLabel#crack_view_2 {
                    border: 1px solid rgba(255,255,255,0.9);
                    border-radius: 6px;      /* 모서리 살짝 라운드 (선택) */
                }
            """)



    def setup_ui(self):
        # 필요한 위젯 임포트
        from PyQt5.QtWidgets import QLabel, QTableWidget, QHeaderView
        from PyQt5.QtCore import Qt

        try:
            uic.loadUi("carrier_detection.ui", self)
        except Exception as e:
            print(f"Failed to load UI: {e}")
            return


        btn = self.dialog_close_checkbox_2

        # ① 상태/기본 설정
        btn.setEnabled(True)            # 비활성 상태면 텍스트가 흐려집니다
        btn.setFlat(False)              # Flat이면 라이트 배경에서 더 흐릿하게 보일 수 있음
        btn.setAutoDefault(False)
        btn.setDefault(False)
        #btn.setMinimumWidth(72)

        # ② 높이 줄이기 (SerialNumberEditor 높이에 맞추고 싶으면 editor.height() 쓰세요)
        #btn.setFixedHeight(36)          # 원하는 값(예: 32~40px)로 조정

        # ③ 부모 팔레트/스타일의 '흐린 글자색' 초기화
        from PyQt5.QtWidgets import QApplication
        btn.setPalette(QApplication.palette())

        # ④ 이름 기반 QSS로 강제 오버라이드 (objectName에 1:1로 매칭)
        btn.setStyleSheet("""
        QPushButton#dialog_close_checkbox_2 {
            background-color: #3A3F44;      /* 뉴트럴 그레이 */
            color: #FFFFFF;
            font-weight: 700;
            border: 1px solid #2E3338;
            border-radius: 12px;
            padding: 6px 14px;
        }
        QPushButton#dialog_close_checkbox_2:hover {
            background-color: #464C52;      /* +10% 밝게 */
        }
        QPushButton#dialog_close_checkbox_2:pressed {
            background-color: #2E3338;      /* -10% 어둡게 */
        }
        QPushButton#dialog_close_checkbox_2:disabled {
            background-color: #2B2F33;
            color: rgba(255,255,255,0.45);
            border-color: #23272B;
        }
        """)

        # 1) 실제 테이블을 self.prev_table로 통일 (QSS/함수들이 이걸 참조)
        self.prev_table = (
            self.findChild(QTableWidget, "prev_table")
            or self.findChild(QTableWidget, "tbl_history")
            or self.findChild(QTableWidget, "history_table")
        )
        if self.prev_table:
            if self.prev_table.objectName() != "tbl_history":
                self.prev_table.setObjectName("tbl_history")
            self._fix_prev_table_theme()    # ★ 여기 추가

        # 2) 스타일/QSS(헤더/그리드) → UX 기본 세팅
        self._style_history_table()
        self._patch_styles_minimal()
        self.setup_history_table_ux()   # ⚠️ 여기서 전체 Stretch를 주지 않는 게 좋음(아래 참고)

        # 3) (중요) 칼럼 폭 정책을 '마지막에' 적용해서 위 설정들에 덮이지 않게
        self.tune_prev_table_basic()            # 또는 self.tune_prev_table_ratio()
        self._enforce_header_min_widths()

        # 4) 빈 그리드 오버레이
        self._install_empty_grid_overlay()
        self._refresh_empty_grid_overlay()

        # 5) 윈도우 플래그/프레임리스
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Window)
        self.setAttribute(Qt.WA_StyledBackground, True)

        # 6) 상단바/어드민 이관
        self._install_topbar_and_migrate_admin()

        # 7) 좌하단 프리뷰 라벨 바인딩
        self.preview_view = self.findChild(QLabel, "crack_view_2")
        if self.preview_view:
            self.preview_view.setText("")
            self.preview_view.setAlignment(Qt.AlignCenter)
        self.preview_title = self.findChild(QLabel, "top_label_10")

        # 8) OCR 팝업 속성
        d = self.trocr_result_container_dialog
        d.accepted.connect(self._on_trocr_dialog_done)   # OK → 기록/전송 + self._commit_pending_start() 호출
        d.rejected.connect(self._cancel_pending_start)   #
        if d.parent() is not None:
            d.setParent(None)
        d.setWindowFlags(
            Qt.Dialog
            | Qt.WindowTitleHint
            | Qt.WindowSystemMenuHint
            | Qt.WindowCloseButtonHint
            | Qt.WindowStaysOnTopHint
        )
        d.setWindowModality(Qt.ApplicationModal)
        self._ocr_popup_open = False
        d.hide()
        self._ocr_popup_shown = False


        # --- 신호 연결 정리 ---
        # OK(accepted) 시 히스토리에 '한 번만' 기록
        try:
            d.accepted.disconnect(self._on_trocr_dialog_done)
        except Exception:
            pass
        d.accepted.connect(self._on_trocr_dialog_done)  # 히스토리 추가는 여기서만!

        # 닫힘 후 버튼 복구 (accepted/rejected/finished)
        try:
            try:
                d.accepted.disconnect(self._restore_start_button_after_close)
            except Exception:
                pass
            try:
                d.rejected.disconnect(self._restore_start_button_after_close)
            except Exception:
                pass
            d.accepted.connect(self._restore_start_button_after_close)
            d.rejected.connect(self._restore_start_button_after_close)
            d.finished.connect(lambda _=None: self._restore_start_button_after_close())
        except Exception:
            pass
        # NOTE: 아래에 또 있던 d.rejected.connect(...)는 제거함  # FIX: 중복 연결 제거

        # OCR 라벨 바인딩 + 별칭 연결
        self._bind_ocr_dialog_views()
        self.ocr_view = getattr(self, "_ocr_front_view", None)
        self.ocr_view_2 = getattr(self, "_ocr_back_view", None)
        if self.ocr_view:
            self.ocr_view.setScaledContents(True)
        if self.ocr_view_2:
            self.ocr_view_2.setScaledContents(True)

        # 5) 버튼/핸들러
        self.keyboard_handler = KeyboardHandler(self)
        self.btn_capture.setText("Capture")
        self.btn_capture.setIcon(QIcon("icons/cam_btn.png"))

        # [PREVIEW BIND] crack_view_2 / top_label_10 바인딩
        self.preview_view  = self.findChild(QLabel, "crack_view_2")
        self.preview_title = self.findChild(QLabel, "top_label_10")

        if self.preview_view:
            self.preview_view.setText("LIVE")
            self.preview_view.setAlignment(Qt.AlignCenter)
            self.preview_view.setScaledContents(False)
            self.preview_view.installEventFilter(self)  # HOOK 3에서 씀
        # 1022 임시 테스트
        # self.btn_capture.raise_()
        # self.btn_capture.show()
        # self.btn_capture.move(100, 100)  
        # 1022 임시 테스트


        self.btn_toggle_yolo.setText("Start Process")
        self.btn_toggle_yolo.setCheckable(True)
        self.btn_toggle_yolo.setChecked(False)
        try:
            self.btn_toggle_yolo.clicked.disconnect(self.toggle_yolo_detection)
        except TypeError:
            pass
        try:
            self.btn_toggle_yolo.clicked.disconnect(self.ocr_detect_serial)
        except TypeError:
            pass
        self.btn_toggle_yolo.clicked.connect(self._on_toggle_button_clicked)

        self.button_handler = ButtonHandler(self)
        self.btn_capture.clicked.connect(self.button_handler.capture_image)

        # (중복 로고 방지)
        try:
            if hasattr(self, "nepes_logo"):
                self.nepes_logo.hide()
        except Exception:
            pass

        # 6) OCR 결과창 → SerialNumberEditor로 교체
        self.trocr_result_container_dialog.setWindowTitle("Validation")
        self.trocr_result_container_dialog.setWindowModality(Qt.ApplicationModal)

        # 체크박스는 '자동닫기 설정'만 처리 (히스토리 X)
        # 기존 lambda는 유지해도 되지만, bool을 그대로 받게 단순화 권장
        try:
            self.dialog_close_checkbox_2.clicked.disconnect()
        except Exception:
            pass
        self.dialog_close_checkbox_2.clicked.connect(
            lambda _checked=False: self.handle_trocr_dialog_close_checkbox()
        )
        # 반드시 handle_trocr_dialog_close_checkbox() 안에서
        # update_prev_table(...) 호출이 없도록 확인!            # FIX: 중복기록 원인 제거

        # SerialNumberEditor 장착
        self.dialog_ocr_text_edit_2.setPlainText("")
        host = self.dialog_ocr_text_edit_2.parentWidget()
        self.serial_editor = SerialNumberEditor(host)
        self.serial_editor.setObjectName("serial_editor")
        lay = host.layout()
        if lay:
            lay.replaceWidget(self.dialog_ocr_text_edit_2, self.serial_editor)
        else:
            self.serial_editor.setGeometry(self.dialog_ocr_text_edit_2.geometry())
        self.dialog_ocr_text_edit_2.setParent(None)
        self.serial_editor.show()
        self.serial_editor.raise_()
        try:
            self.serial_editor.serialChanged.disconnect(
                self._on_serial_changed_from_editor
            )
        except Exception:
            pass
        self.serial_editor.serialChanged.connect(self._on_serial_changed_from_editor)

        print(
            "[UI] Serial editor installed.",
            "parent=",
            type(host).__name__,
            "in_layout=",
            bool(lay),
            "geom=",
            self.serial_editor.geometry(),
        )

        # MES chip 붙이기
        from PyQt5.QtWidgets import (
            QFormLayout,
            QGridLayout,
            QHBoxLayout,
            QLabel,
            QVBoxLayout,
            QWidget,
        )

        host = self.serial_editor.parentWidget()
        lay = host.layout()
        chip_ui = getattr(
            self, "lbl_mes_chip", None
        ) or self.trocr_result_container_dialog.findChild(QLabel, "lbl_mes_chip")
        if chip_ui is not None:
            self.lbl_mes_chip = chip_ui
            self.lbl_mes_chip.setFixedHeight(24)
            self.lbl_mes_chip.setAlignment(Qt.AlignCenter)
            self.lbl_mes_chip.setStyleSheet(
                """
                QLabel{
                    padding: 2px 8px; border-radius: 6px;
                    background:#ECEFF1; color:#455A64; font-weight:600;
                    border:1px solid #CFD8DC;
                }
            """
            )
        else:
            chip_row = QWidget(host)
            row = QHBoxLayout(chip_row)
            row.setContentsMargins(0, 6, 0, 0)
            row.setSpacing(8)
            self.lbl_mes_chip = QLabel("MES: —", chip_row)
            self.lbl_mes_chip.setFixedHeight(24)
            self.lbl_mes_chip.setAlignment(Qt.AlignCenter)
            self.lbl_mes_chip.setStyleSheet(
                """
                QLabel{
                    padding: 2px 8px; border-radius: 6px;
                    background:#ECEFF1; color:#455A64; font-weight:600;
                    border:1px solid #CFD8DC;
                }
            """
            )
            row.addWidget(self.lbl_mes_chip)
            row.addStretch(1)
            if isinstance(lay, QGridLayout):
                idx = lay.indexOf(self.serial_editor)
                r, c, rs, cs = lay.getItemPosition(idx)
                lay.addWidget(chip_row, r + 1, c, 1, cs)
            elif isinstance(lay, (QVBoxLayout, QFormLayout, QHBoxLayout)):
                pos = lay.indexOf(self.serial_editor)
                lay.insertWidget(pos + 1, chip_row)
            else:
                g = self.serial_editor.geometry()
                chip_row.setGeometry(
                    g.x(), g.y() + g.height() + 6, max(220, g.width()), 28
                )
            chip_row.show()
            chip_row.raise_()
        try:
            self._set_mes_state("unknown", force_refresh=True)
        except Exception:
            pass

        # 팝업 좌표/키보드
        # OCR 팝업 고정 위치(그대로 유지)
        self._ocr_dlg_use_fixed_start = True
        self._ocr_dlg_start_pos = QPoint(1190, 130)

        # ✅ OSK는 절대 좌표 모드 끔 → 자동 재배치 사용
        self._osk_target_abs = None     # ← 여기만 None으로 바꿔줘
        self._osk_offset = QPoint(0, 12)  # (앵커 기준 살짝 아래로)
        self._osk_first_show_done = False
        self._osk_reposition_enabled = True
        self.serial_editor.raise_()


        # 줌/기타 초기화
        self.setup_zoom_manager()
        self.offset_x = 0
        self.offset_y = 0
        self.dragging = False
        self.last_mouse_x = 0
        self.last_mouse_y = 0

        info = Information(self.info_Carrier)
        info.clear()
        if hasattr(self, "final_decision"):
            self.final_decision.setText("")
            self.final_decision.setStyleSheet("")

        snr_list = SNRList(self.snr_list)
        snr_list.display_snr_data(["None", "", "", "", ""])

        self.image_folder = "./carrier_img"
        self.image_mode = False
        self.image_files = []
        self.current_image_index = 0

        print(
            f"camera_view size: {self.camera_view.width()}x{self.camera_view.height()}"
        )
        print(f"camera_view visible: {self.camera_view.isVisible()}")

        # 테이블/뷰/오버레이 준비
        self.setup_table_colors()
        if hasattr(self, "_setup_ocr_views"):
            try:
                self._setup_ocr_views()
            except Exception as e:
                print(f"[INIT] _setup_ocr_views warn: {e}")

        # OSK
        self.osk = OnScreenKeyboard(self.trocr_result_container_dialog)
        self._osk_target_abs = None
        self._osk_mode = "dlg_br"      # 다이얼로그 오른쪽-하단 정렬 모드
        self._osk_margin_x, self._osk_margin_y = 16, 12   # 살짝 오른쪽/아래로
        self._osk_initial_applied = False
        self.osk.keyPressed.connect(
            lambda ch: (
                self.serial_editor.ensure_focus(),
                self.serial_editor.insert_char(ch),
            )
        )
        self.osk.backspaceSig.connect(
            lambda: (self.serial_editor.ensure_focus(), self.serial_editor.backspace())
        )
        self.osk.leftSig.connect(
            lambda: (self.serial_editor.ensure_focus(), self.serial_editor.move_left())
        )
        self.osk.rightSig.connect(
            lambda: (self.serial_editor.ensure_focus(), self.serial_editor.move_right())
        )
        self.osk.clearSig.connect(
            lambda: (self.serial_editor.ensure_focus(), self.serial_editor.clear_all())
        )
        self.osk.hide()

        self.btn_toggle_osk = QPushButton(
            "⌨ Keyboard", self.trocr_result_container_dialog
        )
        self.btn_toggle_osk.setCheckable(True)
        self.btn_toggle_osk.setToolTip("On-Screen Keyboard")
        self.btn_toggle_osk.setFixedHeight(28)
        self.btn_toggle_osk.setStyleSheet(
            """
            QPushButton { background:#455A64; color:#F0F0F0; border:1px solid #3E5366; border-radius:6px; padding:4px 10px; font-weight:600; }
            QPushButton:checked { background:#2E7D32; }
        """
        )

        def _place_osk_button():
            d = self.trocr_result_container_dialog
            m = 10
            try:
                self.btn_toggle_osk.adjustSize()
            except Exception:
                pass
            self.btn_toggle_osk.move(d.width() - self.btn_toggle_osk.width() - m, m)

        _place_osk_button()
        self.btn_toggle_osk.raise_()
        self.btn_toggle_osk.toggled.connect(self._toggle_osk)

        # 이벤트 필터
        self.trocr_result_container_dialog.installEventFilter(self)
        self.serial_editor.installEventFilter(self)
        self.osk.installEventFilter(self)
        self.osk.finished.connect(lambda _=None: self.btn_toggle_osk.setChecked(False))
        # 아래 라인은 위에서 이미 연결했으므로 제거  # FIX: 중복 연결 제거
        # d.rejected.connect(self._restore_start_button_after_close)

        # 카메라뷰 가시성, 스택 초기 페이지
        # --- (여기까지 OSK 생성/토글 연결 완료) ---

        # 카메라뷰 가시성, 스택 초기 페이지
        try:
            if hasattr(self, "camera_view"):
                self.camera_view.show()  # 명시적으로 show
            if hasattr(self, "stackedWidget") and hasattr(self, "page_detection"):
                self.stackedWidget.setCurrentWidget(self.page_detection)
        except Exception as e:
            print(f"[INIT] camera view visibility warn: {e}")

        # crack_view 모드 활성화(순서: 패널설치 → 오토스케일 → 모드활성)
        self._install_purity_panel_from_ui()
        self._install_crack_view_autoscale()
        self._enable_crack_view_mode()
        # 자동 미러링 끄기(기본 동작: 클릭 때만 crack_view 갱신)
        self.crack_view_mirroring_enabled = False

        # 초기 crack view는 빈 화면(블랙)
        self._prepare_crack_view_blank()
                # (레거시 필터 제거: mouse_handler를 더 이상 쓰지 않음)
        try:
            if hasattr(self, "mouse_handler") and hasattr(self, "camera_view") and self.camera_view:
                self.camera_view.removeEventFilter(self.mouse_handler)
        except Exception:
            pass

        # === [여기가 '이벤트 필터 설치'의 단 하나의 위치입니다] =================
        targets = [
            getattr(self, "camera_view", None),
            getattr(self, "crack_view", None),
            getattr(self, "trocr_result_container_dialog", None),
            getattr(self, "serial_editor", None),
            getattr(self, "osk", None),
        ]
        for w in targets:
            if not w:
                continue
            try:
                w.removeEventFilter(self)  # 혹시 이전에 깔렸다면 제거
            except Exception:
                pass
            w.installEventFilter(self)

        # 라벨 기본 속성(정렬/마우스)
        for lbl in (getattr(self, "camera_view", None), getattr(self, "crack_view", None)):
            if not lbl:
                continue
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setAttribute(Qt.WA_TransparentForMouseEvents, False)
            lbl.setMouseTracking(True)
        # ===================================================================

        # 창 리사이즈/이동 시 오버레이(PIP)와 OSK 재배치
        if not hasattr(self, "_main_resize_hook_installed"):
            self._main_resize_hook_installed = True
            _old_resize = getattr(self, "resizeEvent", None)
            def _resize_ev(ev):
                try:
                    self._reposition_zoom_overlay()
                    if getattr(self, "_osk_reposition_enabled", True):
                        self._reposition_osk()
                finally:
                    if callable(_old_resize):
                        _old_resize(ev)
            self.resizeEvent = _resize_ev

        # 스택 페이지 전환 시에도 위치 보정
        try:
            if hasattr(self, "stackedWidget") and self.stackedWidget:
                self.stackedWidget.currentChanged.connect(
                    lambda _=None: (self._reposition_zoom_overlay(),
                                    self._reposition_osk())
                )
        except Exception:
            pass

        # 카메라 프리뷰 on/off 적용
        try:
            self._set_camera_preview(self.camera_preview_enabled)
        except Exception:
            pass

        # MES 칩은 중립 상태로 시작
        try:
            self._set_mes_state("unknown", force_refresh=True)
        except Exception:
            pass

        # 디버그: 현재 주요 위젯 상태 출력
        print("[WIRE] camera_view vis:", getattr(self.camera_view, "isVisible", lambda: None)())
        print("[WIRE] crack_view  vis:", getattr(self.crack_view, "isVisible", lambda: None)())
        print("[WIRE] preview on?:", getattr(self, "camera_preview_enabled", None))


        self._wire_event_filters(force=True)
        self.purity_enabled = False 
        # === [WIRING ONLY — keep at the very end of setup_ui()] ===
        try:
            self._wire_event_filters(force=True)
        except Exception:
            pass

        self._apply_topbar_sans_bold()
        self._apply_topbar_typo_qss()


    def _apply_topbar_typo_qss(self):
        """Topbar: Title / Setting / 12\" Carrier를 Sans Bold로 강제(QSS가 setFont를 이김)."""
        from PyQt5.QtWidgets import QLabel, QPushButton, QToolButton, QWidget
        from PyQt5.QtGui import QFontDatabase

        # ① 사용 가능한 산세리프 선택 (환경별 폰트 편차 대비)
        pref = [
            "Noto Sans KR", "Noto Sans", "Inter", "Pretendard",
            "Segoe UI", "Malgun Gothic", "Apple SD Gothic Neo",
            "Arial"
        ]
        fams = set(QFontDatabase().families())
        family = next((f for f in pref if f in fams), "Sans-Serif")

        # ② 실제 objectName 확인(프로젝트별 상이) → 존재하는 이름으로 셀렉터 구성
        def _pick(*names):
            for n in names:
                if self.findChild(QWidget, n): return n
            return names[0]  # 아무거나

        title_id   = _pick("titleLabel", "label_title", "title")
        setting_id = _pick("btnTopSetting", "btn_title_settings", "btn_settings", "_settings_button")
        chip_id    = _pick("wafer_chip", "chip_carrier", "lbl_carrier_chip", "chip")

        # ③ 최우선 적용을 위해 objectName 기반의 '더 구체적인' 셀렉터로 추가
        qss = f'''
        QLabel#{title_id} {{
            font-family: "{family}"; font-weight: 700; font-size: 18pt;
        }}
        QPushButton#{setting_id}, QToolButton#{setting_id} {{
            font-family: "{family}"; font-weight: 700; font-size: 14pt;
        }}
        QWidget#{chip_id}, QLabel#{chip_id}, QPushButton#{chip_id}, QToolButton#{chip_id} {{
            font-family: "{family}"; font-weight: 700; font-size: 14pt;
        }}
        '''
        # 기존 테마 QSS 뒤에 붙여서 '마지막 규칙 승리' 보장
        self.setStyleSheet((self.styleSheet() or "") + qss)


    def _ensure_history_table_ready(self):
        t = getattr(self, "prev_table", None)
        if not t:
            return
        t.setSortingEnabled(False)  # 수동 순서 유지
        t.setSelectionBehavior(t.SelectRows)
        t.setSelectionMode(t.SingleSelection)
        # 표시용 ID 시퀀스(최초 1부터). 이미 숫자 ID가 있으면 그 다음 번호부터 시작
        if not hasattr(self, "_display_seq_counter"):
            max_id = 0
            for r in range(t.rowCount()):
                it = t.item(r, 0)
                if it:
                    try: max_id = max(max_id, int(it.text()))
                    except: pass
            self._display_seq_counter = max_id + 1


    def _style_history_row(self, row: int, *, latest: bool):
        t = self._get_history_tbl()
        if not t:
            return
        if row < 0 or row >= t.rowCount():
            return

        from PyQt5.QtGui import QBrush, QColor
        from PyQt5.QtCore import Qt

        # ✅ 클릭 선택색과 동일하게(네 QSS: #2a3b6b)
        latest_bg = QBrush(QColor("#2a3b6b"))
        latest_fg = QBrush(QColor("#ffffff"))

        for c in range(t.columnCount()):
            it = t.item(row, c)
            if not it:
                continue

            f = it.font()
            f.setBold(latest)
            it.setFont(f)

            if latest:
                it.setBackground(latest_bg)
                it.setForeground(latest_fg)
            else:
                # ✅ 기본(QSS/팔레트)로 복원
                it.setBackground(QBrush())
                it.setForeground(QBrush())

    # YOLO 웜업코드
    def warm_up_yolo(self):
        with self.model_lock:
            try:
                if self.yolo_model:
                    if torch.cuda.is_available():
                        dummy = torch.zeros((1, 3, 1024, 1024), device="cuda").half()
                    else:
                        dummy = torch.zeros(
                            (1, 3, 1024, 1024), device="cpu"
                        )  # ★ CPU 폴백
                    _ = self.yolo_model(dummy)
                    return True
            except Exception as e:
                print(f"YOLO warm-up 실패: {e}")
            return False

    def load_yolo_model(self):
        try:
            # crack_detector와 동일한 TensorRT 엔진 사용
            model_path = os.path.join(os.getcwd(), "yolo_seg", "0715_seg.engine")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"TensorRT engine not found at {model_path}")

            device = "cuda:0" if torch.cuda.is_available() else "cpu"

            # SAHI 모델은 TensorRT 엔진과 호환성 문제가 있을 수 있으므로 제거
            with self.model_lock:
                self.yolo_model = model
                self.sahi_model = None  # SAHI 모델 비활성화
                self.yolo_model.eval()

            # TensorRT 엔진은 warm-up이 불필요하므로 건너뜀
            print("TensorRT engine loaded successfully.")

        except Exception as e:
            print(f"Failed to load TensorRT engine: {e}")
            with self.model_lock:
                self.yolo_model = None
                self.sahi_model = None
            if hasattr(self, "error_occurred"):
                self.error_occurred.emit(f"TensorRT loading failed: {str(e)}")

    def _get_current_max_mm(self) -> float:
        res = getattr(self, "crack_analysis_results", None) or []
        mx = 0.0
        for c in res:
            if not isinstance(c, dict):
                continue
            v = c.get("length_mm", 0)
            try:
                fv = float(v)
            except Exception:
                continue
            if fv > mx:
                mx = fv
        return float(mx)



    def _check_growth_and_alert(
        self, carrier_id: str, curr_max_mm: float, delta_threshold: float = 0.5
    ):
        """
        Compare the current maximum crack length with the latest session’s maximum.
        If the current length exceeds the previous maximum by delta_threshold (in mm),
        show an alert to the user.  Requires an up‑to‑date SnowflakeHandler.
        """
        sf = getattr(self, "snowflake_handler", None)
        if not sf:
            return
        try:
            prev_max_mm = sf.get_latest_max_crack_len_mm(carrier_id)
            if prev_max_mm is None:
                print(
                    f"[GROWTH] no history for '{carrier_id}'. curr={curr_max_mm:.1f}mm"
                )
                return
            # Show alert if growth exceeds threshold
            # if curr_max_mm > prev_max_mm + delta_threshold:
            #    QMessageBox.warning(
            #        self,
            #        "Crack Growth Detected",
            #        f"Crack length increased: previous {prev_max_mm:.1f} mm → current {curr_max_mm:.1f} mm"
            #    )
            # else:
            #    print(f"[GROWTH] no significant growth: prev {prev_max_mm:.1f} mm, curr {curr_max_mm:.1f} mm")
        except Exception as e:
            print(f"[GROWTH] error during growth check: {e}")

    def update_view(self):
        # YOLO 결과가 표시 중일 때는 바운딩 박스가 그려진 QPixmap,
        # 실시간 영상 중일 때는 (마스크만 적용된) 깨끗한 QPixmap.
        if (
            hasattr(self, "current_pixmap")
            and self.current_pixmap
            and not self.current_pixmap.isNull()
        ):
            self.process_and_display_frame(self.current_pixmap)

    def setup_tcp_server(self):
        self.tcp_server = TCPServer(port=5000)
        self.tcp_server.message_received.connect(self.handle_tcp_message)
        self.tcp_server.start_server()

    # =========================
    # MainApp 내부: ocr_detect_serial (중복 폴백/경고 제거, 한 곳에서만 보정)
    # =========================
    # --- 알림/팝업 순차 실행 헬퍼 -------------------------------------------------
    def _run_alerts_in_order(self, alert_callables, final_callable=None):
        """
        alert_callables: [lambda: QMessageBox...., ...]
        모든 알림을 모달로 순차 실행. 종료 후 final_callable 실행.
        """

        if not alert_callables:
            if callable(final_callable):
                final_callable()
            return

        def _next():
            if not alert_callables:
                if callable(final_callable):
                    final_callable()
                return
            cb = alert_callables.pop(0)
            try:
                cb()  # 모달 호출
            finally:
                QApplication.processEvents()
                _next()

        _next()


# 함수 인자에 img(표시할 이미지)를 추가하는 것을 권장합니다.
    def _populate_and_open_ocr_popup(self, display_text: str, img=None, *, timer=None):
            """
            OCR 결과를 팝업에 채우고, '모든 준비가 끝난 뒤에' 표시하는 함수
            """
            # 1. 팝업 객체 준비 (Hidden 상태)
            self._ensure_ocr_popup(timer=timer)
            
            if timer: timer.lap("ui-state/popup_ensure")

            dlg = getattr(self, "trocr_result_container_dialog", None)
            if dlg is None: return

            # 2. UI 상태 설정
            self._set_ocr_popup_ok_enabled(False)

            # 3. 시그널 연결
            if dlg is not None:
                # ... (기존 시그널 연결 코드 유지) ...
                try:
                    dlg.accepted.disconnect(self._on_trocr_dialog_done)
                    dlg.rejected.disconnect(self._on_trocr_dialog_rejected)
                    dlg.finished.disconnect(self._on_trocr_dialog_finished)
                except TypeError: pass
                dlg.accepted.connect(self._on_trocr_dialog_done)
                dlg.rejected.connect(self._on_trocr_dialog_rejected)
                dlg.finished.connect(self._on_trocr_dialog_finished)
            
            if timer: timer.lap("ui-state/popup_signals")

            # 4. 프로그레스 바 종료
            try:
                self._progress_end()
            except Exception as e:
                print(f"[PROGRESS] end error: {e}")
            
            if timer: timer.lap("ui-state/popup_prog_end")

            # 5. 텍스트 세팅
            if getattr(self, "serial_editor", None):
                self.serial_editor.set_serial_text(display_text, focus_first_editable=True)
                self.serial_editor.ensure_focus()
                
                ui_serial = self.serial_editor.to_serial_string()
                self._schedule_mes_query(ui_serial, immediate=True, timer=timer)

            # ★ [핵심 추가] 6. 이미지 세팅 (Show 하기 전에!)
            # 인자로 img를 받거나, self.current_display_img 등을 사용하세요.
            if img is not None:
                # 타이머 없이 즉시 실행
                self._set_label_image_safe(dlg, img)
            
            # 혹은 self._set_label_image_safe(dlg, self.latest_frame) 등 적절한 이미지 변수 사용

            # 7. YOLO 자동 시작 로직
            if getattr(self, "_start_pending", False) and not getattr(self, "_yolo_started_this_cycle", False):
                self._yolo_started_this_cycle = True
                self._pipeline_running = True
                self._auto_seg_blocked = False
                if timer:
                    self._ui_state_yolo_timer = timer
                    self._ui_state_yolo_pending = True
                try:
                    print("[START_FLOW] YOLO seg START (popup opened)", flush=True)
                    self._call_toggle_yolo(True)
                except Exception as e:
                    self._ui_state_yolo_pending = False
                    self._ui_state_yolo_timer = None
                    print(f"[START_FLOW] YOLO start error: {e}", flush=True)

            # ★ [핵심] 8. 모든 데이터가 준비되었으니 이제 보여줌 (검은 화면 방지)
            dlg.show()
            dlg.raise_()
            dlg.activateWindow()

            if timer: timer.lap("ui-state/show_step_3_render_done")


    def _show_ocr_popup(self, timer=None):
        """OCR 결과 편집/확인 다이얼로그 '보이기'를 단일 책임으로 수행"""
        try:
            dlg = getattr(self, "trocr_result_container_dialog", None)
            if not dlg:
                print("[POPUP] dialog handle missing")
                return

            # 이미 떠 있으면 앞으로 가져오기만 하고 리턴
            if getattr(self, "_ocr_popup_open", False) and dlg.isVisible():
                try:
                    dlg.raise_()
                    dlg.activateWindow()
                except Exception:
                    pass
                return

            # [측정 구간 1] MES/기초 준비 로직 (여기가 용의자 1번)
            if timer: timer.lap("ui-state/show_step_1_prepare_start")
            try:
                self._prepare_ocr_popup_basics()
            except Exception as e:
                print(f"[MES] prepare warn: {e}")
            if timer: timer.lap("ui-state/show_step_2_prepare_done")

            self._ocr_popup_open = True

            # 위치 보정
            if getattr(self, "_ocr_dlg_use_fixed_start", False):
                try:
                    dlg.move(self._ocr_dlg_start_pos)
                except Exception: pass

            # # [측정 구간 2] 실제 렌더링 비용 (여기가 용의자 2번)
            # dlg.show()
            # dlg.raise_()
            # dlg.activateWindow()
            
            # if timer: timer.lap("ui-state/show_step_3_render_done")

        except Exception as e:
            print(f"[POPUP] show error: {e}")


    def _ensure_ocr_popup(self, bring_to_front=True, timer=None):
        """팝업이 떠 있으면 포커스만, 아니면 _show_ocr_popup() 호출"""
        d = getattr(self, "trocr_result_container_dialog", None)
        if not d:
            # 객체가 없으면 여기서 생성 로직을 넣거나, 에러 처리를 해야 함
            return

        if getattr(self, "_ocr_popup_open", False) and d.isVisible():
            if bring_to_front:
                try:
                    d.raise_()
                    d.activateWindow()
                except Exception:
                    pass
            return

        # 아직 안 떠 있으면 단일 진입점 호출 (timer 전달 중요!)
        self._show_ocr_popup(timer=timer)



    def handle_tcp_message(self, message, client_socket):
        print(f"TCP 메시지 수신: {message}")
        response = f"Echo: {message}"
        try:
            client_socket.sendall(response.encode("utf-8"))
        except Exception as e:
            print(f"에코 전송 실패: {e}")

    def _add_green_circle_overlay(self, lbl):
        """
        [비활성화] OCR 팝업에서 초록색 원(좋은 쪽 표시) 기능 끔.
        """
        # 예전에는 lbl.show_green_circle = True 후 update() 했음
        # 지금은 아무 것도 하지 않아서, paintEvent에서 그릴 일이 없음
        return


    def _remove_green_circle_overlay(self, lbl):
        """
        [비활성화] show_green_circle 플래그를 더 이상 사용하지 않음.
        """
        # 예전에는 lbl.show_green_circle = False 후 update() 했음
        # 하지만 add도 아무 것도 안 하므로 여기서도 패스
        return


    # def _add_green_circle_overlay(self, label):
    #     """QLabel에 연두색 동그라미 표시 상태 설정"""
    #     try:
    #         label.show_green_circle = True
    #         label.update()  # paintEvent 호출하여 다시 그리기
    #     except Exception as e:
    #         print(f"연두색 동그라미 추가 실패: {e}")

    # def _remove_green_circle_overlay(self, label):
    #     """QLabel에서 연두색 동그라미 표시 상태 해제"""
    #     try:
    #         label.show_green_circle = False
    #         label.update()  # paintEvent 호출하여 다시 그리기
    #     except Exception as e:
    #         print(f"연두색 동그라미 제거 실패: {e}")

    # from PyQt5.QtGui import QColor, QPainter, QPen

    def _setup_ocr_views(self):
        """OCR 뷰에 paintEvent 오버라이드 및 연두색 원 표시 속성 추가"""
        try:
            # ocr_view와 ocr_view_2에 연두색 원 표시 속성 추가
            if hasattr(self, "ocr_view") and self.ocr_view is not None:
                self.ocr_view.show_green_circle = False

                # paintEvent 오버라이드
                original_paint_event = self.ocr_view.paintEvent

                def paint_event_with_green_circle(event):
                    original_paint_event(event)
                    if (
                        hasattr(self.ocr_view, "show_green_circle")
                        and self.ocr_view.show_green_circle
                    ):
                        painter = QPainter(self.ocr_view)
                        painter.setRenderHint(QPainter.Antialiasing)
                        painter.setPen(QPen(QColor(0, 255, 0), 2))
                        painter.setBrush(QColor(0, 255, 0, 180))
                        painter.drawEllipse(self.ocr_view.width() - 22, 8, 16, 16)

                self.ocr_view.paintEvent = paint_event_with_green_circle

            if hasattr(self, "ocr_view_2") and self.ocr_view_2 is not None:
                self.ocr_view_2.show_green_circle = False

                # paintEvent 오버라이드
                original_paint_event_2 = self.ocr_view_2.paintEvent

                def paint_event_with_green_circle_2(event):
                    original_paint_event_2(event)
                    if (
                        hasattr(self.ocr_view_2, "show_green_circle")
                        and self.ocr_view_2.show_green_circle
                    ):
                        painter = QPainter(self.ocr_view_2)
                        painter.setRenderHint(QPainter.Antialiasing)
                        painter.setPen(QPen(QColor(0, 255, 0), 2))
                        painter.setBrush(QColor(0, 255, 0, 180))
                        painter.drawEllipse(self.ocr_view_2.width() - 22, 8, 16, 16)

                self.ocr_view_2.paintEvent = paint_event_with_green_circle_2

        except Exception as e:
            print(f"OCR 뷰 설정 실패: {e}")

    def setup_zoom_manager(self):
        self.zoom_manager = ZoomManager(self.slider_zoom, self.camera_view)
        self.zoom_manager.zoom_updated.connect(
            self.handle_zoom_level_change_from_zoom_manager
        )  # 핸들러 이름 변경
        if self.zoom_manager:
            self.zoom_manager.set_current_zoom_factor_externally(self.zoom_factor)

    def _reset_view_once(self):
        """
        update_frame() 에서 QTimer.singleShot(0, ...)으로 호출되는 헬퍼.
        - 현재 프레임 해상도에 맞춰 한번 'Fit' 리셋
        - 끝나면 _view_reset_scheduled 플래그를 내려서
          다음에 해상도가 바뀌었을 때 다시 한 번만 동작하게 함.
        """
        # 안전장치: 플래그 안 만들어져 있으면 기본값
        if not hasattr(self, "_view_reset_scheduled"):
            self._view_reset_scheduled = False

        # 호출되었으니, 예약 플래그 해제 (다음 사이즈 변경 때 다시 쓸 수 있게)
        self._view_reset_scheduled = False

        try:
            # 실제 뷰 리셋
            print("[VIEW_RESET_ONCE] resetting view (fit to ROI)")
            self.reset_all_view_transformations()
        except Exception as e:
            print(f"[VIEW_RESET_ONCE] error: {e}")


    def handle_zoom_level_change_from_zoom_manager(
        self, new_zoom_factor_from_slider, prev_zoom_factor_in_zm
    ):
        actual_prev_main_app_zoom = self.zoom_factor
        self.zoom_factor = new_zoom_factor_from_slider

        # "Fit to ROI BBox" 배율 (패딩 적용됨)을 현재 기준으로 다시 계산
        fit_zoom_with_padding = self._calculate_fit_roi_bbox_zoom_factor()

        if abs(self.zoom_factor - fit_zoom_with_padding) < 0.01:
            self.offset_x = 0
            self.offset_y = 0

            if abs(self.zoom_factor - fit_zoom_with_padding) > 1e-5:
                self.zoom_factor = fit_zoom_with_padding
                if self.zoom_manager:
                    self.zoom_manager.set_current_zoom_factor_externally(
                        self.zoom_factor
                    )
        else:
            if (
                self.camera_view
                and self.camera_view.width() > 0
                and self.camera_view.height() > 0
            ):
                anchor_x_view = self.camera_view.width() / 2.0
                anchor_y_view = self.camera_view.height() / 2.0
                if abs(actual_prev_main_app_zoom) > 1e-5:
                    scale_ratio = self.zoom_factor / actual_prev_main_app_zoom
                    self.offset_x = int(
                        (self.offset_x + anchor_x_view) * scale_ratio - anchor_x_view
                    )
                    self.offset_y = int(
                        (self.offset_y + anchor_y_view) * scale_ratio - anchor_y_view
                    )

        self.update_view()

    def keyPressEvent(self, event):
        self.keyboard_handler.handle_key_press(event)

    def update_display(self, *args, **kwargs):
        if getattr(self, "_auto_seg_blocked", False):
            return  # OCR 끝나기 전엔 세그 금지
        self.process_and_display_frame(None)

    def update_frame(self, numpy_image_from_cam=None):
        if self.image_mode or numpy_image_from_cam is None:
            return

        # 1. 순수 원본 BGR NumPy 준비
        temp_clean_bgr = None
        if len(numpy_image_from_cam.shape) == 2:  # GRAY
            temp_clean_bgr = cv2.cvtColor(numpy_image_from_cam, cv2.COLOR_GRAY2BGR)
        elif len(numpy_image_from_cam.shape) == 3 and numpy_image_from_cam.shape[2] == 1:  # GRAY (3채널이지만 실제론 1채널)
            temp_clean_bgr = cv2.cvtColor(numpy_image_from_cam, cv2.COLOR_GRAY2BGR)
        elif len(numpy_image_from_cam.shape) == 3 and numpy_image_from_cam.shape[2] == 3:  # BGR or RGB
            temp_clean_bgr = numpy_image_from_cam  # .copy() 제거, 직접 사용

        with self.frame_lock:
            self.cached_bgr_clean = temp_clean_bgr  # OCR용 순수 원본 저장

        # 2. ROI 처리 및 마스킹
        processed_roi_bgr_numpy = self._create_cropped_roi_with_circular_mask(self.cached_bgr_clean)

        if processed_roi_bgr_numpy is None:
            if hasattr(self, 'camera_view'):
                self.camera_view.setText("ROI Processing Error")
            return

        with self.frame_lock:
            self.processed_roi_bgr = processed_roi_bgr_numpy  # .copy() 제거
            self.latest_frame = processed_roi_bgr_numpy  # .copy() 제거

        if self.pause_display:
            return

        temp_new_pixmap = self._convert_numpy_to_pixmap(self.processed_roi_bgr)
        if temp_new_pixmap.isNull():
            if hasattr(self, 'camera_view'):
                self.camera_view.setText("Frame conv error (masked ROI)")
            return

        self.current_pixmap = temp_new_pixmap

        if hasattr(self, 'zoom_manager') and self.zoom_manager:
            self.zoom_manager.update_pixmap(self.current_pixmap)

        # 첫 프레임도 무조건 그리기
        self.process_and_display_frame(self.current_pixmap)

        # ---- 여기부터 수정된 부분 ----
        # 뷰 리셋은 "해상도 바뀔 때, 한 번만" 수행
        try:
            new_size = self.current_pixmap.size()
        except Exception:
            return

        # 안전장치: 플래그가 없으면 기본값 세팅
        if not hasattr(self, "_last_view_reset_size"):
            from PyQt5.QtCore import QSize
            self._last_view_reset_size = QSize()
            self._view_reset_scheduled = False

        # 아직 리셋 예약 안 돼 있고, 사이즈가 이전과 다를 때만 실행
        if (not self._view_reset_scheduled) and (new_size != self._last_view_reset_size):
            self._last_view_reset_size = new_size
            self._view_reset_scheduled = True

            from PyQt5.QtCore import QTimer
            QTimer.singleShot(0, self._reset_view_once)
        # ---- 여기까지 ----



    def _extract_components(self, results):
        """results에서 크랙 컴포넌트 리스트만 안전하게 뽑아 반환."""
        if results is None:
            return []
        if isinstance(results, list):
            return results
        if isinstance(results, dict):
            for key in ("components", "comps", "items", "cracks", "paths", "segments", "objects"):
                v = results.get(key)
                if isinstance(v, list):
                    return v
            # 단일 객체(dict)에 length나 mask가 있으면 리스트로 싸서 반환
            if any(k in results for k in ("length_mm", "path_mask", "path_len_nodes", "bbox")):
                return [results]
        return []


    def _on_detection_done(self, results, global_path_mask, global_crack_mask, *args):
        """[호환용 래퍼] 기존 경로를 _on_processing_done 하나로 통일"""
        try:
            payload = {
                "results": results,
                "global_path_mask": global_path_mask,
                "global_crack_mask": global_crack_mask,
                "elapsed": 0.0,
            }
            self._on_processing_done(payload)
        except Exception as e:
            print(f"[DONE WRAP] fail: {e}")

    def _auto_select_and_show_longest_crack(self):
        """
        crack_analysis_results에서 length_mm 최대 1개를 골라,
        '사용자가 detection view에서 그 크랙 중앙을 클릭한 것과 동일한' 경로로
        crack_view에 표시한다.
        (결과 없으면 crack_view를 비움)
        """
        try:
            results = getattr(self, "crack_analysis_results", None) or []
            if not results:
                self._prepare_crack_view_blank()
                return

            # 1) 가장 긴 crack 선택
            best = max(results, key=lambda c: float(c.get("length_mm", 0.0) or 0.0))

            bbox = best.get("bbox") or best.get("rect")
            if not bbox or len(bbox) != 4:
                self._prepare_crack_view_blank()
                return

            x1, y1, x2, y2 = map(int, bbox)
            if x2 <= x1 or y2 <= y1:
                self._prepare_crack_view_blank()
                return

            # 2) bbox 중앙을 "클릭 포인트"로 사용
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            # 3) current_pixmap이 준비된 경우에만 자동 표시
            pm = getattr(self, "current_pixmap", None)
            if pm is None or pm.isNull():
                print("[AUTO LONGEST] no current_pixmap; skip auto crop")
                return

            # 4) 수동 클릭과 동일한 렌더링 경로 사용
            self._render_crack_crop_for_rect((x1, y1, x2, y2), click_x=cx, click_y=cy)

        except Exception as e:
            print(f"[AUTO LONGEST] fail: {e}")
            self._prepare_crack_view_blank()


    def _set_crack_view_pixmap_with_vpad(self, pm):
        """Crack View에 상하 여백을 둔 상태로 픽스맵 표시"""
        from PyQt5.QtCore import Qt
        if not pm or pm.isNull() or not hasattr(self, "crack_view") or self.crack_view is None:
            return

        w = self.crack_view.width()
        h = self.crack_view.height()

        # 여백 비율(총 10% = 위 5% + 아래 5%) — 필요하면 0.08~0.12로 조절
        vpad_pct = getattr(self, "crack_vpad_pct", 0.10)
        vh = max(1, int(h * (1.0 - vpad_pct)))   # 스케일에 사용할 "유효 높이"

        # 유효 높이로만 제한해서 스케일 → 위/아래 여백 생김
        scaled = pm.scaled(w, vh, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        self.crack_view.setScaledContents(False)
        self.crack_view.setAlignment(Qt.AlignCenter)
        self.crack_view.setPixmap(scaled)

    def _render_selected_crack_to_crack_view(self, crack_item: dict):
        from PyQt5.QtCore import Qt, QRect

        view = getattr(self, "crack_view", None)
        pm   = getattr(self, "current_pixmap", None)
        if view is None or pm is None or pm.isNull():
            self._prepare_crack_view_blank()
            return

        try:
            x1, y1, x2, y2 = map(int, crack_item.get("bbox", (0, 0, 0, 0)))
        except Exception:
            self._prepare_crack_view_blank()
            return

        if x2 <= x1 or y2 <= y1:
            self._prepare_crack_view_blank()
            return

        try:
            crop = pm.copy(QRect(x1, y1, x2 - x1, y2 - y1))  # QPixmap
        except Exception:
            self._prepare_crack_view_blank()
            return

        # ⬇️ 여기서 세로 여백을 두고 표시
        self._set_crack_view_pixmap_with_vpad(crop)


    def _convert_numpy_to_pixmap(self, img):
        import numpy as np
        import cv2
        from PyQt5.QtGui import QImage, QPixmap

        if img is None:
            return QPixmap()
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)

        h, w = img.shape[:2]

        # 4채널: **BGRA로 가정** → Qt는 메모리상 ARGB32(=BGRA little-endian) 포맷 사용
        if img.ndim == 3 and img.shape[2] == 4:
            qimg = QImage(img.data, w, h, img.strides[0], QImage.Format_ARGB32)
            return QPixmap.fromImage(qimg.copy())

        # 3채널: 대부분 **BGR**이므로 RGB로 변환 후 전달
        if img.ndim == 3 and img.shape[2] == 3:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
            return QPixmap.fromImage(qimg.copy())

        # 1채널(그레이) 대응(선택)
        if img.ndim == 2:
            qimg = QImage(img.data, w, h, img.strides[0], QImage.Format_Grayscale8)
            return QPixmap.fromImage(qimg.copy())

        return QPixmap()


    # MainApp 내부 교체
    def process_and_display_frame(self, pm=None, *, label=None):
        """현재 프레임(pm)을 라벨에 표시. 라벨 크기 0이면 다음 틱으로 미뤄서 꼭 보이게 함."""
        from PyQt5.QtCore import Qt, QTimer
        from PyQt5.QtGui import QPixmap

        label = label or getattr(self, "camera_view", None)
        if label is None:
            return

        # 표시할 원본 픽스맵 선택
        src_pm = (pm if isinstance(pm, QPixmap) else getattr(self, "current_pixmap", None))
        if src_pm is None or src_pm.isNull():
            # 소스가 없으면 아무 것도 하지 않음(혹은 label.clear()를 원하면 여기서)
            return

        # === ⬇️ 핵심: 라벨 크기 0 가드 (레이아웃 잡힌 다음 틱에 다시 시도) ===
        if label.width() <= 1 or label.height() <= 1:
            QTimer.singleShot(0, lambda: self.process_and_display_frame(src_pm, label=label))
            return
        # ======================================================================

        # 줌 잠금이면 크롭 적용, 아니면 원본 그대로
        try:
            if getattr(self, "user_zoom_locked", False):
                pixmap_to_display = (
                    self._apply_zoom_to_pixmap_for_camera_view(src_pm, label=label) or src_pm
                )
            else:
                pixmap_to_display = src_pm
        except Exception as e:
            print(f"[DISPLAY] zoom apply failed: {e}")
            pixmap_to_display = src_pm

        # 방어: 여전히 None/Null이면 원본 사용
        if pixmap_to_display is None or pixmap_to_display.isNull():
            pixmap_to_display = src_pm

        # 라벨 크기에 맞춰 스케일링 후 표시
        label.setPixmap(
            pixmap_to_display.scaled(
                label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

        # crack_view를 자동 선택 결과로 '고정'해둔 동안은 미러링 스킵
        if getattr(self, "_crack_view_locked_until_next_run", False):
            return



    def _reset_views_for_new_run(self):
        # 지난 결과/마스크/오버레이 리셋
        self.crack_analysis_results = []
        self.global_path_mask = None
        self.global_crack_mask = None
        self.annotated_roi_bgra = None
        self.detected_boxes = []
        # 오버레이/락 플래그 초기화(사용 중이면)
        self.show_detection_overlay = False
        self.prev_view_locked = False
        self.prev_view_pixmap = None

        # 왼쪽 뷰를 '깨끗한 ROI'로 돌려 놓음
        try:
            if getattr(self, "processed_roi_bgr", None) is not None:
                base = self.processed_roi_bgr.copy()
                pm = self._convert_numpy_to_pixmap(base)
                if not pm.isNull():
                    self.current_pixmap = pm
                    self.process_and_display_frame(self.current_pixmap)
            else:
                # 프레임이 없다면 그냥 비움
                if hasattr(self, "crack_view"):
                    self.crack_view.clear()
            # 추가 갱신
            if hasattr(self, "update_display"):
                self.update_display()
            else:
                self.update_view()
        except Exception as e:
            print(f"[_reset_views_for_new_run] error: {e}")

    def _stop_detection_and_reset_views(self):
        """탐지 중지 + 오버레이/마스크/뷰 초기화."""
        # 내부 상태
        self.yolo_enabled = False
        self.pause_display = False

        # 결과/마스크 정리
        self.crack_analysis_results = []
        self.global_path_mask = None
        self.global_crack_mask = None
        self.annotated_roi_bgra = None
        self.detected_boxes = []

        # crack 뷰/오버레이 지우기
        try:
            if hasattr(self, "crack_view"):
                self.crack_view.clear()
                print("[PROCESS_STOP] Crack view cleared.")
        except Exception:
            pass

        # 원래의 ROI 화면으로 복귀
        base = None
        with self.frame_lock:
            if getattr(self, "processed_roi_bgr", None) is not None:
                base = self.processed_roi_bgr.copy()

        if base is not None:
            pm = self._convert_numpy_to_pixmap(base)
            if not pm.isNull():
                self.current_pixmap = pm
                with self.frame_lock:
                    self.latest_frame = base
                self.process_and_display_frame(self.current_pixmap)

        # 최종판정 갱신
        try:
            self.update_final_decision()
        except Exception:
            pass

    # 도우미: 토글 API가 (bool) 또는 () 시그니처를 모두 커버
    def _call_toggle_yolo(self, enable: bool):
        # 버튼 상태만 맞춰두고, 실제 토글은 '무인자' 버전으로 호출
        try:
            self.btn_toggle_yolo.blockSignals(True)
            self.btn_toggle_yolo.setChecked(bool(enable))
        finally:
            self.btn_toggle_yolo.blockSignals(False)

        # ✅ 인자 주지 말고 항상 무인자 함수만 호출
        self.toggle_yolo_detection()


    def _on_toggle_button_clicked(self, checked: bool = None):
        if checked is None:
            try:
                checked = bool(self.btn_toggle_yolo.isChecked())
            except Exception:
                checked = False

        # ===== START =====
        if checked:
            # 이미 동작중이면 무시
            if getattr(self, "_pipeline_running", False) or getattr(self, "_start_pending", False):
                return

            # ✅ START는 "대기 상태"로만 진입 (팝업 뜰 때 YOLO를 켤 거임)
            self._pipeline_running = False
            self._start_pending = True
            self._yolo_started_this_cycle = False

            self.crack_view_mirroring_enabled = True
            self._auto_seg_blocked = True  # 팝업 뜨기 전까지는 막아둠(팝업에서 해제)

            # 사이클 초기화
            self._history_committed_this_cycle = False
            self._mes_verified_cycle = False
            self.history_running_row = None
            self.current_run_id = None

            # 버튼 UI
            try:
                self.btn_toggle_yolo.setEnabled(False)
                self.btn_toggle_yolo.setText("Processing...")
                self.btn_toggle_yolo.blockSignals(True)
                self.btn_toggle_yolo.setChecked(False)   # ✅ 아직 시작 아님
                self.btn_toggle_yolo.blockSignals(False)
                QApplication.processEvents()
            except Exception:
                pass

            # OCR 팝업만 띄우고 종료 (여기서 세그 시작 금지)
            try:
                self.ocr_detect_serial()
            except Exception as e:
                print(f"[START_FLOW] OCR error: {e}")
                self._cancel_pending_start()
            return

        # ===== STOP =====
        self._start_pending = False
        self._pipeline_running = False
        self.crack_view_mirroring_enabled = False
        self._auto_seg_blocked = True

        try:
            self._call_toggle_yolo(False)
        except Exception:
            pass

        try:
            self.btn_toggle_yolo.blockSignals(True)
            self.btn_toggle_yolo.setChecked(False)
            self.btn_toggle_yolo.blockSignals(False)
            self.btn_toggle_yolo.setText("Start Process")
            self.btn_toggle_yolo.setEnabled(True)
        except Exception:
            pass

        try:
            if hasattr(self, "_set_camera_preview"):
                self._set_camera_preview(True)
        except Exception:
            pass
        try:
            self._prepare_crack_view_blank()
        except Exception:
            pass


    # ====== START 대기 취소 (OCR 팝업 X/Cancel/에러) ======
    def _cancel_pending_start(self):
        """OCR 실패/Cancel 등으로 START 대기 상태를 취소하고 UI를 복구."""
        try:
            if getattr(self, "_yolo_started_this_cycle", False):
                try:
                    print("[START_FLOW] YOLO seg STOP (cancel)", flush=True)
                    self._call_toggle_yolo(False)
                except Exception:
                    pass
        finally:
            self._yolo_started_this_cycle = False
            self._start_pending = False
            self._pipeline_running = False
            self._auto_seg_blocked = True
            self.crack_view_mirroring_enabled = False

            try:
                self.btn_toggle_yolo.setEnabled(True)
                self.btn_toggle_yolo.setText("Start Process")
                self.btn_toggle_yolo.blockSignals(True)
                self.btn_toggle_yolo.setChecked(False)
                self.btn_toggle_yolo.blockSignals(False)
            except Exception:
                pass


    def _on_trocr_dialog_rejected(self):
        """OCR 팝업 X/Cancel"""
        self._cancel_pending_start()



    # ====== OCR OK에서만 "진짜 시작" ======
    def _commit_pending_start(self):
        # OCR OK가 아니라면 시작하지 않음
        if not getattr(self, "_start_pending", False):
            return

        self._start_pending = False
        self._pipeline_running = True

        # 세그 시작
        try:
            self._call_toggle_yolo(True)
        except Exception as e:
            print(f"[TOGGLE] start warn: {e}")
            self._cancel_pending_start()
            return

        # UI: Stop Process로 전환
        try:
            self.btn_toggle_yolo.setEnabled(True)
            self.btn_toggle_yolo.blockSignals(True)
            self.btn_toggle_yolo.setChecked(True)
            self.btn_toggle_yolo.blockSignals(False)
            self.btn_toggle_yolo.setText("Stop Process")
        except Exception:
            pass



    def _run_ocr_then_enable_yolo(self):
        # (C) 이제 세그멘테이션 허용하고, YOLO/루프 시작
        self._auto_seg_blocked = False
        # YOLO 켜기 (여기서만 호출! Start 버튼 누르자마자 부르면 안 됨)
        try:
            if not self.btn_toggle_yolo.isChecked():
                self.btn_toggle_yolo.blockSignals(True)
                self.btn_toggle_yolo.setChecked(True)
            self.toggle_yolo_detection()  # start branch 실행
        finally:
            self.btn_toggle_yolo.blockSignals(False)

        # 버튼/텍스트 복구
        self.btn_toggle_yolo.setEnabled(True)

    # --- in class MainApp --------------------------------------------------------
    def toggle_yolo_detection(self):
        self.yolo_enabled = self.btn_toggle_yolo.isChecked()
        print(f"Detection process toggled. Enabled: {self.yolo_enabled}")

        if self.yolo_enabled:  # === Start ===
            ui_timer = None
            if getattr(self, "_ui_state_yolo_pending", False):
                ui_timer = getattr(self, "_ui_state_yolo_timer", None)
                self._ui_state_yolo_pending = False
                self._ui_state_yolo_timer = None

            # 0) 입력 프레임 가드
            frame = getattr(self, "processed_roi_bgr", None)
            if frame is None:
                self._toast(
                    "카메라 프레임이 아직 준비되지 않았습니다.", ok=False, msec=1200
                )
                self.btn_toggle_yolo.setChecked(False)
                self.yolo_enabled = False
                return

            import os

            import cv2

            # === [A] 탐지 입력(3채널 BGR) ===
            if frame.ndim == 3 and frame.shape[2] == 4:
                det_input_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            else:
                det_input_bgr = frame.copy()

            # === [B] 시각화 베이스(BGRA) = 화면 원본 (연회색 배경 그대로 유지) ===
            if frame.ndim == 3 and frame.shape[2] == 4:
                self.annotated_roi_bgra = frame.copy()
            else:
                self.annotated_roi_bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)

            # 1) UI 상태 전환
            # 1) UI 상태 전환
            try:
                self.reset_all_view_transformations()
            except Exception:
                pass

            self.pause_display = True

            # ✅ 파이프라인이 아닐 때만 버튼 텍스트/상태 건드리기
            if not getattr(self, "_pipeline_running", False):
                self.btn_toggle_yolo.setEnabled(False)
                self.btn_toggle_yolo.setText("Processing...")

            # 워커 시작 직전, 최신 프레임 스냅샷 확보
            with self.frame_lock:
                src = self.processed_roi_bgr if self.processed_roi_bgr is not None else self.cached_bgr_clean
                if src is None:
                    print("[CRACK] No frame available for detection.")
                    return
                self.det_input_bgr = src.copy()

            # ======================================================================
            # [SYNC DETECT — 임시 핫픽스] 스레드 쓰지 않고 즉시 detect → 결과 그리기
            # ======================================================================
            try:
                if ui_timer:
                    ui_timer.lap("ui-state/yolo_dispatch")
                from time import perf_counter
                t0 = perf_counter()
                results, gpm, gcm = self.crack_detector.detect(det_input_bgr)
                dt_ms = (perf_counter() - t0) * 1000.0
                if ui_timer:
                    ui_timer.ext("yolo/detect", dt_ms)
                if ui_timer:
                    ui_timer.lap("ui-state/crack_analyze")

                # 기존 파이프라인과 최대한 동일하게 처리하려면
                # _on_processing_done() 경로를 이용해 오버레이/라벨/판정까지 한 번에:
                self._on_processing_done({
                    "results": results,
                    "global_path_mask": gpm,
                    "global_crack_mask": gcm,
                    "elapsed": 0.0,
                })

                # 동기 경로이므로 여기서 바로 종료(아래 워커 기동은 타지 않게)
                return
            except Exception as e:
                self._on_processing_failed(str(e))
                return



            # self._proc_thread = QThread(self)
            # self._proc_worker = _ProcessWorker(
            #     det_input_bgr=self.det_input_bgr,    # ← 방금 만든 스냅샷
            #     crack_detector=self.crack_detector,   # ← 이미 __init__에서 생성된 단일 인스턴스
            #     neg_mask_path=neg_mask_path,          # ← 지역변수로 넘김 (경로 일치)
            #  )
            # self._proc_worker.moveToThread(self._proc_thread)

            # self._proc_thread.started.connect(self._proc_worker.run)
            # self._proc_worker.finished.connect(self._on_processing_done)
            # self._proc_worker.failed.connect(self._on_processing_failed)
            # self._proc_worker.finished.connect(self._proc_thread.quit)
            # self._proc_worker.failed.connect(self._proc_thread.quit)
            # self._proc_thread.finished.connect(self._proc_worker.deleteLater)
            # self._proc_thread.finished.connect(
            #     lambda: setattr(self, "_proc_thread", None)
            # )

            # self._proc_thread.start()

        else:  # === Stop ===
            self.btn_toggle_yolo.setText("Start Process")
            self.pause_display = False
            print(
                "[PROCESS_STOP] Display unpaused. Clearing detections and restoring view."
            )

            self.crack_analysis_results = []
            self.global_path_mask = None
            self.global_crack_mask = None
            self.annotated_roi_bgra = None

            self.update_final_decision()

            if hasattr(self, "crack_view"):
                self.crack_view.clear()
                print("[PROCESS_STOP] Crack view cleared.")

            base = None
            with self.frame_lock:
                src = self.processed_roi_bgr if self.processed_roi_bgr is not None else self.cached_bgr_clean
                if src is None:
                    print("[CRACK] No frame available for detection.")
                    return

                # ★★★ 채널 강제 정규화: 4채널(BGRA) 또는 GRAY → 3채널(BGR)
                if src.ndim == 3 and src.shape[2] == 4:
                    src = cv2.cvtColor(src, cv2.COLOR_BGRA2BGR)
                elif src.ndim == 2:
                    src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)

                self.det_input_bgr = src.copy()
                base = src.copy()
            if base is not None:
                restored = self._convert_numpy_to_pixmap(base)
                if not restored.isNull():
                    self.current_pixmap = restored
                    if hasattr(self, "latest_frame"):
                        with self.frame_lock:
                            self.latest_frame = base.copy()
                    self.process_and_display_frame(self.current_pixmap)

            if hasattr(self, "info_Carrier") and hasattr(self, "Information"):
                info = Information(self.info_Carrier)
                info.update_text(
                    "Analysis Stopped."
                    if getattr(self, "processed_roi_bgr", None) is not None
                    else "Ready"
                )

    def extract_crops(self, image, object_predictions):
        crops = []
        for obj in object_predictions:
            x1, y1, x2, y2 = map(
                int, [obj.bbox.minx, obj.bbox.miny, obj.bbox.maxx, obj.bbox.maxy]
            )
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image.shape[1], x2)
            y2 = min(image.shape[0], y2)
            if x2 > x1 and y2 > y1:
                crop = image[y1:y2, x1:x2]
                crops.append(crop)
        return crops

    def start_camera(self):
        print("Starting camera...")
        self.btn_Prev.hide()
        self.btn_Next.hide()
        self.image_mode = False
        self.update_display()

    # YOLO 동작 시 정지 이미지 보여주기 위해
    def view_carrier_image(self):
        print("View carrier...")
        self.btn_Prev.show()
        self.btn_Next.show()
        self.image_mode = True
        if not os.path.exists(self.image_folder):
            self.image_files = []
        else:
            self.image_files = [
                f
                for f in os.listdir(self.image_folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            self.image_files.sort()
        self.current_image_index = 0 if self.image_files else -1
        self.zoom_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.slider_zoom.setValue(100)
        if self.image_files:
            self.display_current_image()
        else:
            self.camera_view.clear()
            self.camera_view.setText("No images found")

    def display_current_image(self):
        if not self.image_files or not (
            0 <= self.current_image_index < len(self.image_files)
        ):
            self.current_pixmap = QPixmap()
            if hasattr(self, "camera_view"):
                self.camera_view.setText("No image / Index out of bounds")
            # print("DISPLAY_CURRENT_IMAGE: No valid image to display or index error.")
            if hasattr(self, "update_view"):
                self.update_view()  # 빈 화면이라도 갱신
            return

        image_path = os.path.join(
            self.image_folder, self.image_files[self.current_image_index]
        )
        loaded_original_pixmap = QPixmap(image_path)  # 파일에서 QPixmap 로드

        if loaded_original_pixmap.isNull():
            print(f"DISPLAY_CURRENT_IMAGE: Failed to load image: {image_path}")
            self.current_pixmap = QPixmap()
            if hasattr(self, "camera_view"):
                self.camera_view.setText("Load error")
            if hasattr(self, "update_view"):
                self.update_view()
            return

        # QPixmap -> RGB NumPy -> BGR NumPy (OpenCV 처리용)
        original_numpy_rgb = self.convert_pixmap_to_array(loaded_original_pixmap)
        if original_numpy_rgb is None:
            print(
                f"DISPLAY_CURRENT_IMAGE: Failed to convert loaded QPixmap to NumPy array."
            )
            self.current_pixmap = loaded_original_pixmap
            with self.frame_lock:
                self.cached_bgr_clean = None
                self.processed_roi_bgr = None
            if hasattr(self, "zoom_manager") and self.zoom_manager:
                self.zoom_manager.update_pixmap(self.current_pixmap)
            self.reset_all_view_transformations()
            return

        # BGR 변환 (필요한 변환)
        original_numpy_bgr = cv2.cvtColor(original_numpy_rgb, cv2.COLOR_RGB2BGR)

        with self.frame_lock:
            # 직접 참조 사용
            self.cached_bgr_clean = original_numpy_bgr

            # ROI 처리
            processed_roi_bgr = self._create_cropped_roi_with_circular_mask(
                original_numpy_bgr,  # 직접 참조 사용
                self.roi_cx,
                self.roi_cy,
                self.roi_radius,
            )

            if processed_roi_bgr is None:
                print(
                    "DISPLAY_CURRENT_IMAGE: _create_cropped_and_circular_masked_roi 실패. 원본 BGR 사용."
                )
                self.processed_roi_bgr = original_numpy_bgr  # 직접 참조 사용
            else:
                self.processed_roi_bgr = processed_roi_bgr

            # latest_frame도 동일한 참조 사용
            self.latest_frame = self.processed_roi_bgr

        # 화면 표시용 QPixmap 생성 (마지막 변환)
        self.current_pixmap = self._convert_numpy_to_pixmap(self.processed_roi_bgr)

        if self.current_pixmap.isNull():
            print("DISPLAY_CURRENT_IMAGE: Fallback due to QPixmap conversion error.")
            temp_clean_pixmap = self._convert_numpy_to_pixmap(original_numpy_bgr)
            if not temp_clean_pixmap.isNull():
                self.current_pixmap = temp_clean_pixmap
            else:
                self.current_pixmap = loaded_original_pixmap
                print(
                    "DISPLAY_CURRENT_IMAGE: Ultimate fallback to loaded_original_pixmap."
                )

        print(
            f"DISPLAY_CURRENT_IMAGE: current_pixmap is now 'Cropped & Masked ROI'. Applying 'Fit to this ROI'."
        )

        if hasattr(self, "zoom_manager") and self.zoom_manager:
            self.zoom_manager.update_pixmap(
                self.current_pixmap
            )  # ZoomManager에도 새 기준 이미지 전달

        self.reset_all_view_transformations()  # "Fit to ROI" 및 오프셋 0으로 리셋

    def update_image_display(self):
        if not self.current_pixmap or not self.image_mode:
            print("Skipping update_image_display: no pixmap or not in image mode")
            return

        image_array = self.convert_pixmap_to_array(self.current_pixmap)
        if image_array is None:
            print("Failed to convert pixmap to array")
            return

        with self.frame_lock:
            self.latest_frame = image_array.copy()

        pixmap = self.current_pixmap

        label_width = self.camera_view.width()
        label_height = self.camera_view.height()
        if pixmap.width() > label_width or pixmap.height() > label_height:
            pixmap = pixmap.scaled(
                label_width, label_height, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )

        cropped_pixmap = self.crop_image(pixmap)

        self.camera_view.setPixmap(cropped_pixmap)
        self.camera_view.repaint()

    def convert_pixmap_to_array(self, pixmap):
        try:
            image = pixmap.toImage()
            # QImage.Format_RGB888은 픽셀 데이터가 R, G, B 순서임을 의미
            image_rgb = image.convertToFormat(QImage.Format_RGB888)
            width = image_rgb.width()
            height = image_rgb.height()
            ptr = image_rgb.bits()
            ptr.setsize(image_rgb.byteCount())  # byteCount()는 실제 데이터 크기
            # reshape 시 채널이 3개 (RGB)라고 가정
            return np.array(ptr).reshape((height, width, 3))  # RGB NumPy 배열 반환
        except Exception as e:
            print(f"Error in convert_pixmap_to_array: {e}")
            return None

    def scale_image(self, original_pixmap):
        if original_pixmap.isNull() or self.zoom_factor <= 0:
            return original_pixmap if not original_pixmap.isNull() else QPixmap()

        scaled_width = int(original_pixmap.width() * self.zoom_factor)
        scaled_height = int(original_pixmap.height() * self.zoom_factor)

        if scaled_width <= 0 or scaled_height <= 0:
            return original_pixmap

        # IgnoreAspectRatio를 사용하여 정확한 줌 크기로 만듭니다.
        scaled_image = original_pixmap.scaled(
            scaled_width, scaled_height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
        )
        return scaled_image

    # main_app.py 의 MainApp 클래스 내부에 있는 함수입니다.

    def crop_image(self, scaled_full_image):
        if scaled_full_image.isNull():
            print("[CROP_IMAGE_RV] Input scaled_full_image is null. 반환.")
            return QPixmap()

        lbl_w, lbl_h = self.camera_view.width(), self.camera_view.height()
        scaled_w, scaled_h = scaled_full_image.width(), scaled_full_image.height()

        # print(f"[CROP_IMAGE_RV] zoom={self.zoom_factor:.2f}, MainApp.offset_xy=({self.offset_x},{self.offset_y})")
        # print(f"[CROP_IMAGE_RV] scaled_wh=({scaled_w},{scaled_h}), view_wh=({lbl_w},{lbl_h})")

        # Y축 오프셋 (crop_sy: crop start y)
        max_crop_start_y = max(0, scaled_h - lbl_h)
        crop_sy = self.offset_y

        if crop_sy < 0:
            crop_sy = 0
        elif crop_sy > max_crop_start_y:
            crop_sy = max_crop_start_y

        # X축 오프셋 (crop_sx: crop start x)
        max_crop_start_x = max(0, scaled_w - lbl_w)
        crop_sx = self.offset_x
        if crop_sx < 0:
            crop_sx = 0
        elif crop_sx > max_crop_start_x:
            crop_sx = max_crop_start_x

        if scaled_w <= lbl_w:
            crop_sx = 0
        if scaled_h <= lbl_h:
            crop_sy = 0

        crop_view_w = min(lbl_w, scaled_w)
        crop_view_h = min(lbl_h, scaled_h)

        if crop_view_w <= 0 or crop_view_h <= 0:
            print(
                f"[CROP_IMAGE_RV] Error - Invalid crop_view_wh W={crop_view_w}, H={crop_view_h}. 반환."
            )
            return QPixmap()  # 이 return은 if 블록 안에 올바르게 위치합니다.

        # final_crop_rect 변수를 try 블록 바깥에서 None 또는 기본값으로 초기화
        final_crop_rect = None
        try:
            crop_x_int = int(crop_sx)
            crop_y_int = int(crop_sy)
            crop_view_w_int = int(crop_view_w)
            crop_view_h_int = int(crop_view_h)

            # QRect를 사용하기 위해 from PyQt5.QtCore import QRect 가 파일 상단에 있어야 합니다.
            final_crop_rect = QRect(
                crop_x_int, crop_y_int, crop_view_w_int, crop_view_h_int
            )
            self.last_displayed_crop_rect_on_scaled_image = final_crop_rect
            # --- 여기까지 ---
            # print(f"[CROP_IMAGE_RV] Attempting copy with QRect: {final_crop_rect}")

            # 유효성 검사
            if not (
                0 <= final_crop_rect.x()
                and (final_crop_rect.x() + final_crop_rect.width()) <= scaled_w + 0.5
                and 0 <= final_crop_rect.y()
                and (final_crop_rect.y() + final_crop_rect.height()) <= scaled_h + 0.5
            ):
                print(
                    f"[CROP_IMAGE_RV] Error: Crop rectangle out of bounds. CropRect: {final_crop_rect}. ScaledSize: ({scaled_w},{scaled_h})."
                )
                return QPixmap()

            return scaled_full_image.copy(final_crop_rect)  # 정상적인 경우의 return
        except AttributeError as e_attr:
            print(
                f"[CROP_IMAGE_RV] AttributeError (likely QRect): {e_attr}. CropRect attempt: {final_crop_rect}"
            )
            return QPixmap()
        except Exception as e_copy:
            rect_info_str = str(final_crop_rect) if final_crop_rect else "Not defined"
            print(
                f"[CROP_IMAGE_RV] Exception during copy: {e_copy}. CropRect: {rect_info_str}"
            )
            return QPixmap()

    def show_cropped_images(self, crops, box_info=None):
        if not crops:
            self.crack_view.clear()
            return
        self.current_crops = crops
        self.current_crop_index = 0
        self.current_box_info = box_info if box_info else []  # 색상 정보 저장
        self.display_crop(self.current_crop_index)

    def display_crop(self, index):
        if not self.current_crops or index >= len(self.current_crops):
            return

        crop = self.current_crops[index]
        pixmap = self._convert_numpy_to_pixmap(crop)
        if pixmap.isNull():
            print("Failed to convert crop to pixmap")
            return

        label_width, label_height = self.crack_view.width(), self.crack_view.height()

        if label_width > 0 and label_height > 0:
            # 1. 고정된 검은색 도화지 생성 (crack_view 크기)
            canvas = QPixmap(label_width, label_height)
            canvas.fill(QColor(0, 0, 0))  # 검은색 배경

            # 2. 균열 길이에 따른 크기 조정 (final_decision과 동일한 로직)
            length_mm = 0
            if (
                hasattr(self, "current_box_info")
                and self.current_box_info
                and index < len(self.current_box_info)
            ):
                box_info = self.current_box_info[index]
                length_mm = box_info.get("length_mm", 0)

            # mm에서 정수로 반올림 후 cm로 변환
            rounded_mm = round(length_mm)
            length_cm = rounded_mm / 10.0

            if length_cm < 1.5:
                # 1.5cm 미만 균열: 4배 확대
                target_width = int(pixmap.width() * 4)
                target_height = int(pixmap.height() * 4)
            else:
                # 1.5cm 이상 균열: 기존처럼 75% 크기로 조정
                target_width = int(label_width * 0.75)
                target_height = int(label_height * 0.75)

            scaled_pixmap = pixmap.scaled(
                target_width, target_height, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )

            # 3. 텍스트 정보 준비
            text_info = None
            if (
                hasattr(self, "current_box_info")
                and self.current_box_info
                and index < len(self.current_box_info)
            ):
                box_info = self.current_box_info[index]
                text_info = {
                    "length_mm": box_info.get("length_mm"),
                    "crack_id": box_info.get("crack_id"),
                    "color": box_info.get("color", "green"),
                }

            # 4. 도화지에 이미지와 텍스트를 그리기
            final_pixmap = self._draw_on_canvas(canvas, scaled_pixmap, text_info)

            self._set_crack_view_pixmap_with_vpad(final_pixmap)
            if getattr(self, "_crack_view_locked_until_next_run", False):
                return  # 자동선택 고정 중에는 미러링/덮어쓰기 금지


    def _draw_on_canvas(self, canvas, image_pixmap, text_info=None):
        """검은색 도화지에 이미지와 텍스트를 그리는 메서드"""
        if canvas.isNull():
            return canvas

        # 색상 매핑
        color_map = {
            "red": (255, 0, 0),  # 빨간색 (RGB)
            "green": (0, 255, 0),  # 밝은 연두색 (RGB) - Light Green
            "blue": (0, 0, 255),  # 파란색 (RGB)
            "yellow": (255, 255, 0),  # 노란색 (RGB)
        }

        painter = QPainter(canvas)

        # 1. 이미지를 도화지 중앙에 배치
        canvas_width = canvas.width()
        canvas_height = canvas.height()
        image_width = image_pixmap.width()
        image_height = image_pixmap.height()

        # 이미지 위치 계산 (중앙 정렬)
        image_x = (canvas_width - image_width) // 2
        image_y = (canvas_height - image_height) // 2

        # 2. 이미지에 테두리 추가
        border_color = (0, 255, 0)  # 기본값: 초록색
        if text_info and text_info.get("color"):
            border_color = color_map.get(text_info["color"], (0, 255, 0))

        # 테두리가 있는 이미지 생성
        bordered_image = QPixmap(image_width + 4, image_height + 4)  # 테두리 공간 추가
        bordered_image.fill(QColor(*border_color))  # 테두리 색상으로 채우기

        temp_painter = QPainter(bordered_image)
        temp_painter.drawPixmap(2, 2, image_pixmap)  # 테두리 안쪽에 이미지 그리기
        temp_painter.end()

        # 3. 테두리가 있는 이미지를 도화지에 그리기
        painter.drawPixmap(image_x - 2, image_y - 2, bordered_image)

        # 4. 텍스트를 이미지 bounding box 외부 좌상단에 표시
        if text_info and text_info.get("length_mm") is not None:
            font = QFont()
            font.setPointSize(20)  # 16pt에서 20pt로 4pt 증가
            font.setBold(True)
            painter.setFont(font)

            length_mm = text_info["length_mm"]
            # final_decision과 동일한 로직으로 cm 계산
            rounded_mm = round(length_mm)
            length_cm = rounded_mm / 10.0
            crack_id = text_info.get("crack_id")

            if crack_id is not None:
                text = f"ID{crack_id}: {length_cm:.1f}cm"
            else:
                text = f"{length_cm:.1f}cm"

            # 텍스트 위치: 이미지 bounding box 외부 좌상단
            text_x = image_x
            text_y = image_y - 10  # 이미지 위쪽에 약간의 여백

            # 텍스트 색상
            text_color = QColor(*border_color)
            painter.setPen(QPen(text_color, 1))

            # 텍스트 그리기
            painter.drawText(text_x, text_y, text)

        painter.end()
        return canvas

    def closeEvent(self, event):
        # FTP 연결 해제
        if hasattr(self, "ftp_handler") and self.ftp_handler:
            self.ftp_handler.disconnect()

        # Snowflake 연결 해제
        if hasattr(self, "snowflake_handler") and self.snowflake_handler:
            self.snowflake_handler.disconnect()

        # 기존 정리 작업
        if hasattr(self, "camera_thread"):
            self.camera_thread.stop()
            self.camera_thread.wait()
        if hasattr(self, "tcp_server"):
            self.tcp_server.stop_server()
        if hasattr(self, "yolo_thread") and self.yolo_thread.is_alive():
            print("Waiting for YOLO thread to finish...")
            self.yolo_thread.join(timeout=2.0)
            if self.yolo_thread.is_alive():
                print("Warning: YOLO thread did not finish within timeout.")
        super().closeEvent(event)

    def reset_all_view_transformations(self):
        print(
            "[MAIN_APP_RESET] Resetting view to 'Fit Square ROI to Window (Keep AspectRatio, Padded)'."
        )

        fit_zoom = self._calculate_fit_roi_bbox_zoom_factor()
        self.zoom_factor = fit_zoom

        self.offset_x = 0
        self.offset_y = 0

        if hasattr(self, "zoom_manager") and self.zoom_manager:
            self.zoom_manager.update_slider_minimum(fit_zoom)
            self.zoom_manager.set_current_zoom_factor_externally(self.zoom_factor)

        self.update_view()

    def _calculate_fit_roi_bbox_zoom_factor(
        self,
    ):  # 입력 self.current_pixmap은 이미 정사각형 ROI라고 가정
        if not hasattr(self, "current_pixmap") or self.current_pixmap.isNull():
            print(
                "[FIT_ZOOM_CALC] current_pixmap (cropped square ROI) is null. Returning 1.0."
            )
            return 1.0

        # current_pixmap은 이미 정사각형 ROI의 QPixmap 버전
        content_w = self.current_pixmap.width()
        content_h = (
            self.current_pixmap.height()
        )  # content_w와 content_h는 거의 같거나, ROI 정의에 따름

        if content_w <= 0 or content_h <= 0:
            print(
                f"[FIT_ZOOM_CALC] Invalid current_pixmap (cropped square ROI) dimensions: {content_w}x{content_h}. Returning 1.0."
            )
            return 1.0

        if (
            not hasattr(self, "camera_view")
            or self.camera_view.width() <= 0
            or self.camera_view.height() <= 0
        ):
            print("[FIT_ZOOM_CALC] Camera view size invalid. Returning 1.0.")
            return 1.0

        view_w = self.camera_view.width()
        view_h = self.camera_view.height()

        if view_w <= 0 or view_h <= 0:
            print(
                "[FIT_ZOOM_CALC] Viewport dimensions are zero or negative. Returning 1.0."
            )
            return 1.0

        ratio_w = view_w / content_w
        ratio_h = view_h / content_h
        perfect_fit_zoom_factor = min(ratio_w, ratio_h)

        padding_factor_to_apply = (
            self.fit_view_padding_factor
            if hasattr(self, "fit_view_padding_factor")
            else 1.0
        )
        padded_fit_zoom_factor = perfect_fit_zoom_factor * padding_factor_to_apply
        return padded_fit_zoom_factor

    # 이미지 편집 관련 코드
    # 원형 crop하고, 거기에 맞는 직사각형 사이즈 계산하고, 원형 crop의 나머지 부분을 직사각형 사이즈에 맞게 검은색은 칠한다.

    def _create_cropped_roi_with_circular_mask(self, original_bgr_image):
        if original_bgr_image is None:
            print("[CROP_MASK_ROI] Input original_bgr_image is None.")
            return None

        h_orig, w_orig = original_bgr_image.shape[:2]
        cx, cy, radius = self.roi_cx, self.roi_cy, self.roi_radius

        radius = int(min(radius, cx, cy, w_orig - cx, h_orig - cy))
        cx = int(min(max(cx, radius), w_orig - radius))
        cy = int(min(max(cy, radius), h_orig - radius))
        self.roi_cx, self.roi_cy, self.roi_radius = cx, cy, radius  # 보정값 저장(선택)

        # 1. 바운딩 박스 계산
        x1 = max(0, int(cx - radius))
        y1 = max(0, int(cy - radius))
        x2 = min(w_orig, int(cx + radius))
        y2 = min(h_orig, int(cy + radius))

        roi_bbox_w = x2 - x1
        roi_bbox_h = y2 - y1

        if roi_bbox_w <= 0 or roi_bbox_h <= 0:
            print(f"[CROP_MASK_ROI] Invalid ROI bounding box dimensions: W={roi_bbox_w}, H={roi_bbox_h}")
            return np.zeros((100, 100, 3), dtype=original_bgr_image.dtype) if original_bgr_image is not None else None

        # 2. ROI 영역 추출
        cropped_square_roi_bgr = original_bgr_image[y1:y2, x1:x2]

        # 3. 마스크 생성
        h_crop, w_crop = cropped_square_roi_bgr.shape[:2]
        center_x_in_cropped_roi = cx - x1
        center_y_in_cropped_roi = cy - y1

        mask_for_cropped_roi = np.zeros((h_crop, w_crop), dtype=np.uint8)
        cv2.circle(mask_for_cropped_roi,
                (int(center_x_in_cropped_roi), int(center_y_in_cropped_roi)),
                int(radius),
                (255),
                thickness=-1)

        # 4. BGR을 BGRA로 변환하고 마스크 영역 외의 부분을 투명하게 설정
        cropped_square_roi_bgra = cv2.cvtColor(cropped_square_roi_bgr, cv2.COLOR_BGR2BGRA)
        cropped_square_roi_bgra[mask_for_cropped_roi == 0] = [0, 0, 0, 0]  # 투명 배경

        return cropped_square_roi_bgra

    def update_crack_view(self):
        """crack_view를 초기화 (클릭 시에만 사용)"""
        if hasattr(self, "crack_view"):
            self.crack_view.clear()
        return

    def update_final_decision(self):
        if not self.crack_analysis_results:
            self.final_decision.setText("")
            self.final_decision.setStyleSheet("")
            return

        # 최장 균열 길이(cm) 계산
        max_mm = max(c.get("length_mm", 0) for c in self.crack_analysis_results)
        rounded_mm = round(max_mm)
        max_cm = rounded_mm / 10.0

        # 관리자 설정에서 임계치 읽기 (기본값 5.0cm)
        threshold_cm = self._get_crack_threshold_cm()

        self.final_decision.setText(f"{max_cm:.1f}cm")
        # 임계치 이상이면 빨간색, 미만이면 연두색
        if max_cm >= threshold_cm:
            self.final_decision.setStyleSheet(
                """
                QLabel {
                    background-color: rgba(0, 0, 0, 150);
                    color: red;
                    font-weight: bold;
                    font-size: 24pt;
                    padding: 5px;
                    border-radius: 4px;
                }
            """
            )
        else:
            self.final_decision.setStyleSheet(
                """
                QLabel {
                    background-color: rgba(0, 0, 0, 150);
                    color: #00FF00;
                    font-weight: bold;
                    font-size: 24pt;
                    padding: 5px;
                    border-radius: 4px;
                }
            """
            )

        # prev_table 업데이트는 OCR 결과창 OK 버튼 클릭 시에만 수행
        # if max_length > 0:
        #     self.update_prev_table(max_length)

    def renumber_history_from_oldest(self):
        from datetime import datetime
        t = getattr(self, "prev_table", None)
        if not t or t.rowCount() == 0:
            return
        def _p(s):
            try: return datetime.strptime(s.strip(), "%Y-%m-%d %H:%M:%S")
            except: return datetime.min
        rows = [(r, _p(t.item(r,1).text() if t.item(r,1) else "")) for r in range(t.rowCount())]
        rows.sort(key=lambda x: x[1])  # 오래된→최신
        for i, (r, _) in enumerate(rows, start=1):
            it = t.item(r, 0)
            if it: it.setText(str(i))
        # 화면은 최신이 위로 보이게 정렬
        t.setSortingEnabled(True)
        t.sortByColumn(1, Qt.DescendingOrder)
        t.setSortingEnabled(False)
        # 하이라이트 재적용
        if t.rowCount() > 0:
            self._style_history_row(0, latest=True)
            for r in range(1, t.rowCount()):
                self._style_history_row(r, latest=False)
        self._display_seq_counter = t.rowCount() + 1



    def update_prev_table(self, max_crack_length):
        # 사용 중단: _persist_and_send()에서만 테이블을 갱신합니다.
        return

    def _convert_pixmap_to_numpy(self, pixmap):
        """QPixmap을 numpy array로 변환"""
        try:
            image = pixmap.toImage()
            width = image.width()
            height = image.height()
            ptr = image.bits()
            ptr.setsize(height * width * 4)
            arr = np.frombuffer(ptr, np.uint8).reshape((height, width, 4))
            # RGBA를 BGR로 변환
            bgr_image = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            return bgr_image
        except Exception as e:
            print(f"Error converting pixmap to numpy: {e}")
            return None

    # 닫기 버튼 핸들러 등에서
    def handle_close_button_click(self):
        print("Close button 클릭됨 - TROCR 결과 컨테이너 숨김 처리")
        self._ocr_popup_open = False
        self.trocr_result_container_dialog.hide()


    def disable_gui(self):
        # 메인 윈도우 비활성화
        self.setEnabled(False)
        print("GUI 비활성화됨")

    def enable_gui(self):
        # UI 전체를 다시 활성화 (trocr_result_container_frame이 닫힐 때)
        self.setEnabled(True)
        print("GUI 활성화됨")

    def _send_data_to_servers_async(self):
        try:
            ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
            common_id = f"{DEVICE_NUM}{ts}"
            print(f"[TX] 공통 ID: {common_id}")

            # 1) Snowflake
            print("[TX] Snowflake 전송 시작")
            snowflake_success = self._send_data_to_snowflake_with_common_id(common_id)
            print("[TX] Snowflake 전송", "성공" if snowflake_success else "실패")

            # 2) JPEG 바이트 생성
            print("[TX] FTP 전송 준비(jpeg_bytes 생성)")
            jpeg_bytes = self._build_jpeg_bytes_for_report()
            if not jpeg_bytes:
                print("[FTP] JPEG 바이트 없음(빌드 실패)")
                return
            if not self.ftp_handler:
                print("[FTP] handler 미초기화")
                return

            # 3) 큐 적재 — ★ 키 이름은 꼭 'jpeg_bytes' ★
            self.server_transmission_queue.append({
                "rec_id": common_id,
                "jpeg_bytes": jpeg_bytes,
                "filename": f"{common_id}.jpg",
            })
            print(f"[TX-QUEUE] enqueue jpeg_bytes ({len(jpeg_bytes)} bytes), "
                f"size={len(self.server_transmission_queue)}")

            # 4) 드레인 시작
            if not self.server_transmission_in_progress:
                from PyQt5.QtCore import QTimer
                QTimer.singleShot(0, self._process_next_request)

        except Exception as e:
            print(f"[TX] 서버 전송 중 오류: {e}")


    def _process_next_request(self):
        if self.server_transmission_in_progress:
            return
        if not self.server_transmission_queue:
            return

        self.server_transmission_in_progress = True

        payload = self.server_transmission_queue.pop(0)
        rec_id = payload.get("rec_id")
        retry = int(payload.get("retry", 0))
        print(f"[TX] process payload keys={list(payload.keys())} rec_id={rec_id}")

        # 🚧 방어: FTP 전송 가능한 키가 하나도 없으면 바로 드롭
        if not any(k in payload for k in ("jpeg_bytes", "pixmap", "save_path")):
            print(f"[TX] drop non-FTP payload keys={list(payload.keys())} rec_id={rec_id}")
            self.server_transmission_in_progress = False
            if self.server_transmission_queue:
                QTimer.singleShot(0, self._process_next_request)
            return
        ftp_ok = False
        try:
            if not self.ftp_handler:
                print("[FTP] handler not initialized")

            # ✅ 신규 포맷: jpeg_bytes 우선 처리
            elif payload.get("jpeg_bytes"):
                ftp_ok = self.ftp_handler.upload_jpeg_bytes(
                    payload["jpeg_bytes"],
                    payload.get("filename") or f"{rec_id}.jpg"
                )

            # ⬇️ (레거시) 하위호환 분기
            elif payload.get("pixmap"):
                ftp_ok = self.ftp_handler.upload_pixmap(payload["pixmap"], rec_id)

            elif payload.get("save_path"):
                ftp_ok = self.ftp_handler.upload_file(
                    payload["save_path"],
                    payload.get("filename") or os.path.basename(payload["save_path"])
                )
            else:
                print("[FTP] payload missing jpeg_bytes/pixmap/save_path")

        except Exception as e:
            print(f"[FTP] 처리 중 예외: {e}")
            ftp_ok = False

        # 결과/재시도
        if ftp_ok:
            print(f"[TX] FTP success rec_id={rec_id}")
            self.server_transmission_in_progress = False
            if self.server_transmission_queue:
                QTimer.singleShot(0, self._process_next_request)
        else:
            retry += 1
            if retry <= 3:
                payload["retry"] = retry
                self.server_transmission_in_progress = False
                delay_ms = min(1000 * (2 ** (retry - 1)), 8000)
                print(f"[TX] retry plan rec_id={rec_id} n={retry} delay={delay_ms}ms")
                QTimer.singleShot(delay_ms, lambda: (self.server_transmission_queue.append(payload),
                                                    self._process_next_request()))
            else:
                print(f"[TX] give up rec_id={rec_id} after {retry} tries")
                self.server_transmission_in_progress = False
                if self.server_transmission_queue:
                    QTimer.singleShot(0, self._process_next_request)



    def insert_report(self, report_data: ReportData, common_id: str) -> bool:
        logger.info(f"[DEBUG][SF] insert_report got common_id={common_id}")
        if not self._ensure_conn():
            logger.error("Snowflake 연결이 없습니다")
            return False
        cur = self.connection.cursor()
        try:
            insert_query = f"""
            INSERT INTO {self.T('SF_CARRIER_CRACK_AI_REPORT')}
            (ID, REPORT_DATETIME, CARRIER_ID, PROCESS_NUMBER, DEVICE_NUM, USER_ID, TRANS_TIME,
            MODEL_CARRIER_ID, SW_VERSION)
            VALUES (%s, %s, %s, %s, %s, %s, %s,
                    %s, %s)
            """
            cur.execute(
                insert_query,
                (
                    common_id,
                    report_data.report_datetime,
                    report_data.carrier_id,
                    report_data.process_number,
                    report_data.device_num,
                    "auto",
                    report_data.report_datetime,
                    report_data.model_carrier_id,  # 추가
                    report_data.sw_version,  # 추가
                ),
            )
            self.connection.commit()
            logger.info(f"REPORT 테이블 삽입 성공: {common_id}")
            return True
        except Exception as e:
            logger.error(f"REPORT 테이블 삽입 실패: {e}")
            return False
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def _serial_to_mes(self, ui_serial: str) -> str:
        """
        UI 표준형(예: N-2018-10-T-302) → MES/DB 포맷(N-2018-10-302)
        - B/T 슬롯 제거
        - 하이픈 정규화
        - 유효성 없으면 'N/A'
        """
        import re
        s = (ui_serial or "").strip().upper()
        if not s:
            return "N/A"
        # 허용문자만 남기고 하이픈 정리
        s = re.sub(r"[^0-9NBT\-]", "", s)
        s = s.replace("−", "-").replace("—", "-").replace("‐", "-")
        s = re.sub(r"-+", "-", s).strip("-")
        if not s:
            return "N/A"
        # 'N-YYYY-MM-[B/T]-NNN' → 'N-YYYY-MM-NNN'
        s = re.sub(r"^(N-\d{4}-\d{2})-([BT])-(\d{3})$", r"\1-\3", s)
        # 'N-YYYY-MM-NNN' 완형 체크
        if re.match(r"^N-\d{4}-\d{2}-\d{3}$", s):
            return s
        # 숫자만 끌어모아 포맷 시도
        digits = re.findall(r"\d", s)
        if len(digits) >= 9:
            yyyy = "".join(digits[0:4])
            mm   = "".join(digits[4:6])
            nnn  = "".join(digits[6:9])
            return f"N-{yyyy}-{mm}-{nnn}"
        return "N/A"


    def _send_data_to_snowflake_with_common_id(self, common_id: str):
        print(f"[DEBUG][SF] common_id(arg) = {common_id}")
        """
        [정리 버전] 전송 로직 단일화:
        - 최종 직렬번호(UI 표준형) 결정
        - _build_tx_payload()로 payload 생성
        - common_id 세팅 후 _send_to_snowflake_once() 호출
        """
        try:
            # 1) 최종 직렬번호(UI 표준형) 우선순위: user_override → dialog 입력 → verified → last_ocr_result
            user_modified = ""
            if hasattr(self, "dialog_ocr_text_edit_2") and self.dialog_ocr_text_edit_2:
                if hasattr(self.dialog_ocr_text_edit_2, "text"):
                    user_modified = (self.dialog_ocr_text_edit_2.text() or "").strip()
                elif hasattr(self.dialog_ocr_text_edit_2, "toPlainText"):
                    user_modified = (self.dialog_ocr_text_edit_2.toPlainText() or "").strip()

            cached = (getattr(self, "user_override_carrier_id", "") or "").strip()
            verified = getattr(self, "verified_carrier_id", None)
            model_raw = getattr(self, "last_ocr_result", None)

            ui_serial = ""
            if cached:
                ui_serial = self._normalize_serial(cached)
            elif user_modified:
                ui_serial = self._normalize_serial(user_modified)
            elif isinstance(verified, str) and verified.strip():
                ui_serial = self._normalize_serial(verified)
            elif isinstance(model_raw, str) and model_raw.strip():
                ui_serial = self._normalize_serial(model_raw)
            else:
                ui_serial = "N-XXXX-XX-X-XXX"  # 최소 폴백

            # 2) payload 구성 + common_id 지정
            payload = self._build_tx_payload(ui_serial)
            payload["common_id"] = common_id

            # 3) 단일 경로 호출
            ok = self._send_to_snowflake_once(payload)
            if not ok:
                print("REPORT 저장 실패")
                return False

            # (디버그) 핵심 필드 추적
            print(
                f"[DEBUG][TX] ui_serial='{ui_serial}' "
                f"carrier_id='{payload.get('carrier_id')}' "
                f"model_raw='{getattr(self, 'last_ocr_result', None)}' "
                f"sw='{payload.get('sw_version')}' "
                f"len_cm={payload.get('longest_crack_cm')}"
            )
            print(f"서버 전송 완료 - 공통 ID: {common_id}")
            return True

        except Exception as e:
            print(f"Snowflake 데이터 전송 중 오류: {e}")
            return False

            print(f"[DEBUG][SF] calling insert_all_data_with_id common_id = {common_id}")
            ok = self.snowflake_handler.insert_all_data_with_id(report_data, cracks, polygons, common_id)
            return ok

    # 기존: 픽스맵 변환 → 버퍼 저장 → BytesIO → storbinary
    # 변경: NumPy BGR → cv2.imencode(".jpg") → tobytes() → storbinary

    def _send_image_to_ftp_with_common_id(self, common_id: str):
        """공통 ID를 사용하여 FTP 이미지 전송 (워커 스레드 안전)"""
        try:
            if not self.ftp_handler:
                print("FTP handler가 초기화되지 않았습니다.")
                return False
            if self.processed_roi_bgr is None:
                print("YOLO 입력 원본 이미지를 가져올 수 없습니다.")
                return False

            # --- 좌우대칭 판단(기존 로직 유지) ---
            need_mirror = False
            bt_detected = None
            if self.last_ocr_result:
                t = self.last_ocr_result
                if '-B-' in t: bt_detected = 'B'
                elif '-T-' in t: bt_detected = 'T'
            is_first_image_selected = getattr(self, 'is_first_image_selected', True)
            if bt_detected:
                if (is_first_image_selected and bt_detected == 'B') or \
                (not is_first_image_selected and bt_detected == 'T'):
                    need_mirror = True

            img_bgr = self.processed_roi_bgr.copy()
            if need_mirror:
                import cv2
                img_bgr = cv2.flip(img_bgr, 1)
                print("이미지 좌우대칭 적용됨")

            # --- OpenCV로 JPEG 인코딩 ---
            import cv2
            ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                print("JPEG 인코딩 실패")
                return False

            # --- 업로드 ---
            success = self.ftp_handler.upload_jpeg_bytes(buf.tobytes(), f"{common_id}.jpg")
            if success:
                print(f"FTP 이미지 전송 성공: {common_id}")
            else:
                print("FTP 이미지 전송 실패")

            return success

        except Exception as e:
            print(f"FTP 이미지 전송 중 오류: {e}")
            return False

    def _build_jpeg_bytes_for_report(self, quality: int = 90) -> bytes | None:
        try:
            bgr = getattr(self, "processed_roi_bgr", None)
            if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
                print("[JPEG] processed_roi_bgr is empty")
                return None
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if not ok:
                print("[JPEG] imencode failed")
                return None
            return buf.tobytes()
        except Exception as e:
            print(f"[JPEG] build error: {e}")
            return None



    def _ftp_send_from_payload(self, payload: dict) -> bool:
        # 신경로: jpeg_bytes 지원
        if 'jpeg_bytes' in payload and 'filename' in payload:
            return self.ftp_handler.upload_jpeg_bytes(payload['jpeg_bytes'], payload['filename'])

        # 레거시 호환 (가능하면 삭제 권장)
        if 'pixmap' in payload:
            print("[FTP][LEGACY] pixmap 경로는 더 이상 권장하지 않습니다.")
            # 필요 시 변환 로직…
            return False
        if 'save_path' in payload:
            try:
                with open(payload['save_path'], 'rb') as f:
                    data = f.read()
                fname = payload.get('filename') or os.path.basename(payload['save_path'])
                return self.ftp_handler.upload_jpeg_bytes(data, fname)
            except Exception as e:
                print(f"[FTP] save_path 읽기 실패: {e}")
                return False

        print("[FTP] no jpeg_bytes/pixmap/save_path in payload (신경로로 이관 필요)")
        return False

# [이 코드를 MainApp 클래스의 가장 맨 마지막 부분에 붙여넣으세요]
    # 그래야 위에 있는 옛날 코드들을 다 무시하고 이게 실행됩니다.

    def _on_processing_done(self, payload: dict):
        """워커 종료 후: 오버레이, UI 갱신 + [벤치마크 자동 클릭]"""
        import cv2
        import numpy as np
        from PyQt5.QtCore import QTimer
        
        # ▼ 이 로그가 터미널에 나와야 진짜 바뀐 겁니다.
        print("[CHECK] !!! NEW CODE IS RUNNING !!!") 

        # ─────────────────────────────────────────────────────────────
        # [기존 로직] 오버레이 및 UI 갱신
        # ─────────────────────────────────────────────────────────────
        RED   = (0, 0, 255, 255)
        GREEN = (0, 255, 0, 255)
        GRAY  = (160, 160, 160, 255)

        try:
            self.crack_analysis_results = payload.get("results") or []
            self.global_path_mask  = payload.get("global_path_mask")
            self.global_crack_mask = payload.get("global_crack_mask")
            elapsed = float(payload.get("elapsed") or 0.0)

            if self.global_crack_mask is not None and self.annotated_roi_bgra is not None:
                H, W = self.global_crack_mask.shape[:2]
                if (self.annotated_roi_bgra.shape[0] != H) or (self.annotated_roi_bgra.shape[1] != W):
                    self.annotated_roi_bgra = cv2.resize(self.annotated_roi_bgra, (W, H), interpolation=cv2.INTER_NEAREST)

                threshold_cm = self._get_crack_threshold_cm()
                thr_mm = float(threshold_cm) * 10.0
                ONE_CM = 10.0

                gray_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                red_kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

                tiny_mask = np.zeros_like(self.global_crack_mask, np.uint8)
                mid_mask  = np.zeros_like(self.global_crack_mask, np.uint8)
                long_mask = np.zeros_like(self.global_crack_mask, np.uint8)

                for c in self.crack_analysis_results:
                    x1, y1, x2, y2 = c["bbox"]
                    L_mm = float(c.get("length_mm", 0.0))
                    if x2 > x1 and y2 > y1:
                        src = self.global_crack_mask[y1:y2, x1:x2]
                        if L_mm >= thr_mm:
                            long_mask[y1:y2, x1:x2] |= src
                        elif L_mm >= ONE_CM:
                            mid_mask[y1:y2, x1:x2]  |= src
                        else:
                            tiny_mask[y1:y2, x1:x2] |= src

                dil_tiny = cv2.dilate(tiny_mask, gray_kernel)
                dil_mid  = cv2.dilate(mid_mask,  gray_kernel)
                dil_long = cv2.dilate(long_mask, gray_kernel)

                if np.any(dil_tiny):
                    b = dil_tiny.astype(bool)
                    overlay = np.full_like(self.annotated_roi_bgra[b], GRAY)
                    self.annotated_roi_bgra[b] = cv2.addWeighted(overlay, 0.50, self.annotated_roi_bgra[b], 0.50, 0)

                if np.any(dil_mid):
                    b = dil_mid.astype(bool)
                    overlay = np.full_like(self.annotated_roi_bgra[b], GREEN)
                    self.annotated_roi_bgra[b] = cv2.addWeighted(overlay, 0.40, self.annotated_roi_bgra[b], 0.60, 0)

                if np.any(dil_long):
                    long_path_mask = np.zeros_like(self.global_crack_mask, np.uint8)
                    for c in self.crack_analysis_results:
                        L_mm = float(c.get("length_mm", 0.0))
                        if L_mm >= thr_mm:
                            x1, y1, x2, y2 = c["bbox"]
                            if x2 > x1 and y2 > y1:
                                pm = c.get("path_mask")
                                if pm is not None:
                                    long_path_mask[y1:y2, x1:x2] |= pm.astype(np.uint8)
                                elif self.global_path_mask is not None:
                                    long_path_mask[y1:y2, x1:x2] |= self.global_path_mask[y1:y2, x1:x2]

                    dil_path = cv2.dilate(long_path_mask.astype(np.uint8), red_kernel)
                    gray_only = cv2.bitwise_and(dil_long, cv2.bitwise_not(dil_path))
                    
                    if np.any(gray_only):
                        b = gray_only.astype(bool)
                        overlay = np.full_like(self.annotated_roi_bgra[b], GRAY)
                        self.annotated_roi_bgra[b] = cv2.addWeighted(overlay, 0.30, self.annotated_roi_bgra[b], 0.70, 0)

                    if np.any(dil_path):
                        b = dil_path.astype(bool)
                        overlay = np.full_like(self.annotated_roi_bgra[b], RED)
                        self.annotated_roi_bgra[b] = cv2.addWeighted(overlay, 0.40, self.annotated_roi_bgra[b], 0.60, 0)

                for c in self.crack_analysis_results:
                    x1, y1, x2, y2 = c["bbox"]
                    length_mm = float(c.get("length_mm", 0.0))
                    length_cm = length_mm / 10.0

                    if length_mm >= thr_mm:   bbox_color = RED
                    elif length_mm >= ONE_CM: bbox_color = GREEN
                    else:                     bbox_color = GREEN

                    cv2.rectangle(self.annotated_roi_bgra, (x1, y1), (x2, y2), bbox_color, 2)
                    label = f"{length_cm:.1f}cm"
                    ty = y1 - 10 if (y1 - 10) > 0 else (y1 + 15)
                    cv2.putText(self.annotated_roi_bgra, label, (x1, ty),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, bbox_color, 2, cv2.LINE_AA)
                
                self._auto_select_and_show_longest_crack()

            pm = self._convert_numpy_to_pixmap(self.annotated_roi_bgra)
            if not pm.isNull():
                self.current_pixmap = pm
                self.process_and_display_frame(self.current_pixmap)

            self.update_final_decision()
            self.compute_and_update_purity(use_overlay=True)
            self._progress_end(actual_seconds=elapsed)
            self.btn_toggle_yolo.setEnabled(True)
            self.pause_display = True

        except Exception as e:
            self._on_processing_failed(str(e))

import sys
import cv2
import os
import datetime
from datetime import datetime
import subprocess
import queue
import threading
import numpy as np
import time
from PIL import Image
import math
from PyQt5.QtWidgets import QShortcut
from PyQt5.QtGui import QKeySequence

from PyQt5 import uic
from PyQt5.QtCore import QTimer, Qt, QEvent, QThread, pyqtSignal, QRunnable, QThreadPool,QRect
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QSlider, QPushButton, QCheckBox,QVBoxLayout, QWidget, QMenuBar, QAction, QComboBox, QAbstractItemView, QTableWidgetItem)
from PyQt5.QtWidgets import QDialog
from PyQt5.QtGui import QImage, QPixmap, QCursor, QIcon, QPainter, QFont, QColor, QPen, QPalette

from threading import Lock

from ocr_viewer import *
from snr_viewer import *
from snr_list import *
# from snr_selector import *  # SnrSelector 제거
from information import *
from menu_manager import MenuManager
from button_handler import ButtonHandler
from keyboard_handler import KeyboardHandler
from zoom_manager import ZoomManager
from tcp_server import TCPServer
from mouse_handler import MouseHandler
from rect_drawer import RectangleDrawer

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Galaxy Camera
try:
    import gxipy as gx
except Exception:
    gx = None  # 카메라 없는 환경에서도 App 실행을 허용

# YOLO
from ultralytics import YOLO
import torch
print("CUDA =",torch.cuda.is_available())
print("TYPE =", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from crack_detector import CrackDetector

# OCR
from pathlib import Path
from ocr import TrocrOCR

# Snowflake
from snowflake_handler import SnowflakeHandler, SnowflakeConfig, CrackData, PolygonData, ReportData

# FTP
from ftp_handler import SimpleFTPHandler

# 기본 이미지 폴더 / 테스트 파일
DEFAULT_IMAGE_FOLDER = "/home/nepes/test/nepes_Carrier_Detector_Python_v1.0/ftp_image"
DEFAULT_TEST_FILENAME = "NAI120250724175301966.jpg"


# 하드코딩 설정
DEVICE_NUM = "NAI1"              # 기기 번호
PROCESS_NUMBER = "G1000"         # 공정번호
USER_ID = "auto"                 # 사용자 ID (고정값)

SNOWFLAKE_USER = os.environ.get("SNOWFLAKE_USER")
SNOWFLAKE_PASS = os.environ.get("SNOWFLAKE_PASS")
FTP_USER = os.environ.get("FTP_USER")
FTP_PASS = os.environ.get("FTP_PASS")


class CameraThread(QThread):
    frame_received = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, update_interval_ms=100):
        super().__init__()
        self.is_running = True
        self.update_interval_ms = update_interval_ms
        self.last_frame_time = time.time()

    def run(self):
        print("Starting CameraThread...")
        device_manager = gx.DeviceManager()
        dev_num, dev_info_list = device_manager.update_device_list()
        print(f"Found {dev_num} cameras: {dev_info_list}")

        if dev_num == 0:
            print("No Gige cameras found.")
            return

        try:
            self.cam = device_manager.open_device_by_index(1)

            self.cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
            self.cam.ExposureTime.set(15000)
            self.cam.Gain.set(10.0)
            self.cam.AcquisitionFrameRate.set(10.0)
            self.cam.stream_on()
            print("Camera stream started.")
        except Exception as e:
            print(f"Camera init error: {e}")
            self.error_occurred.emit(str(e))
            if hasattr(self, 'cam'):
                try:
                    self.cam.close_device()
                except:
                    pass
            return

        while self.is_running:
            try:
                raw_image = self.cam.data_stream[0].get_image()
                if raw_image is None:
                    print("Failed to get image from camera.")
                    continue
                numpy_image = raw_image.get_numpy_array()
                if numpy_image is None:
                    print("Failed to convert image to numpy array.")
                    continue
                current_time = time.time()
                if current_time - self.last_frame_time >= self.update_interval_ms / 1000.0:
                    self.last_frame_time = current_time
                    #print(f"Emitting frame with shape: {numpy_image.shape}")
                    self.frame_received.emit(numpy_image)
            except Exception as e:
                print(f"Error in camera loop: {e}")
                time.sleep(0.1)

        print("Stopping camera stream...")
        self.cam.stream_off()
        self.cam.close_device()
        print("Camera closed.")

    def stop(self):
        print("Stopping CameraThread...")
        self.is_running = False
        self.wait()

class MainApp(QMainWindow):
    error_occurred = pyqtSignal(str)

    # ---- 이미지 파일 유틸 ----
    def _scan_images_in_folder(self, folder_path):
        """폴더에서 이미지 목록 스캔(테스트 파일 우선)."""
        if not folder_path or not os.path.isdir(folder_path):
            print(f"[IMG] invalid folder: {folder_path}")
            return []

        files = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))
        ]
        files.sort()

        pref = getattr(self, 'prefer_test_filename', None)
        if pref in files:
            idx = files.index(pref)
            files.insert(0, files.pop(idx))
        return files

    def _rescan_images_if_needed(self):
        files = self._scan_images_in_folder(self.image_folder)
        if files != getattr(self, "image_files", []):
            self.image_files = files
            self.current_image_index = 0 if self.image_files else -1

    def _rerun_if_processing(self):
        if hasattr(self, 'btn_toggle_yolo') and self.btn_toggle_yolo.isChecked():
            self.btn_toggle_yolo.setChecked(False)
            self.toggle_yolo_detection()
            self.btn_toggle_yolo.setChecked(True)
            self.toggle_yolo_detection()

    def next_image(self):
        if not getattr(self, "image_mode", False):
            self.view_carrier_image()
        self._rescan_images_if_needed()
        if not self.image_files:
            print("[IMG] No images to step next.")
            return
        self.current_image_index = (self.current_image_index + 1) % len(self.image_files)
        print(f"[IMG] Next -> {self.image_files[self.current_image_index]}")
        self.display_current_image()
        self._rerun_if_processing()

    def prev_image(self):
        if not getattr(self, "image_mode", False):
            self.view_carrier_image()
        self._rescan_images_if_needed()
        if not self.image_files:
            print("[IMG] No images to step prev.")
            return
        self.current_image_index = (self.current_image_index - 1) % len(self.image_files)
        print(f"[IMG] Prev -> {self.image_files[self.current_image_index]}")
        self.display_current_image()
        self._rerun_if_processing()


        self.current_image_index = (self.current_image_index - 1) % len(self.image_files)
        print(f"[IMG] Prev -> {self.image_files[self.current_image_index]}")
        self.display_current_image()
        self._rerun_if_processing()

    def _ensure_gt_dialog(self):
        # OCR 다이얼로그가 반드시 있어야 함
        if not hasattr(self, 'trocr_result_container_dialog') or self.trocr_result_container_dialog is None:
            return
        # 이미 있고, 부모가 OCR 다이얼로그면 재생성 불필요
        if getattr(self, 'gt_dialog', None) and self.gt_dialog.parent() is self.trocr_result_container_dialog:
            return

        parent = self.trocr_result_container_dialog
        # 부모 = OCR 다이얼로그, 툴 창(항상 위), 프레임리스
        self.gt_dialog = QWidget(parent, flags=Qt.Tool | Qt.FramelessWindowHint)
        self.gt_dialog.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.gt_dialog.setFixedSize(360, 90)
        self.gt_dialog.setWindowTitle("Ground Truth")

        layout = QVBoxLayout(self.gt_dialog)
        self.gt_label_widget = QLabel("GT : (없음)", self.gt_dialog)
        f = self.gt_label_widget.font()
        f.setPointSize(22); f.setBold(True)
        self.gt_label_widget.setFont(f)
        self.gt_label_widget.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.gt_label_widget)

    def _screen_geom_for_widget(self, w):
        scr = w.screen() if hasattr(w, "screen") and w.screen() else QApplication.primaryScreen()
        return scr.availableGeometry() if scr else QApplication.desktop().availableGeometry()

    def _reposition_gt_above_ocr(self, gap=8):
        if not hasattr(self, 'trocr_result_container_dialog') or self.trocr_result_container_dialog is None:
            return
        if not getattr(self, 'gt_dialog', None):
            return

        d = self.trocr_result_container_dialog
        dgeo = d.frameGeometry()  # 화면좌표
        gw, gh = self.gt_dialog.width(), self.gt_dialog.height()

        # 기본: 다이얼로그 "바로 위" 중앙
        x = dgeo.x() + (dgeo.width() - gw) // 2
        y = dgeo.y() - gh - gap

        # 화면 밖이면 아래로 붙이기 + 좌우 클램프
        sgeo = self._screen_geom_for_widget(d)
        if y < sgeo.top():
            y = dgeo.y() + dgeo.height() + gap
        if x < sgeo.left():
            x = sgeo.left()
        if x + gw > sgeo.right():
            x = sgeo.right() - gw

        self.gt_dialog.move(x, y)
        # 디버깅 원하면 주석 해제
        # print(f"[GT] pos={self.gt_dialog.pos()} over OCR={dgeo}")

    def show_gt_above_ocr(self, text="GT : (없음)", gap=8):
        self._ensure_gt_dialog()
        if not getattr(self, 'gt_dialog', None):
            return
        self.gt_label_widget.setText(text)
        self._reposition_gt_above_ocr(gap)
        self.gt_dialog.show()
        self.gt_dialog.raise_()

    def hide_gt_window(self):
        if getattr(self, "gt_dialog", None):
            self.gt_dialog.hide()


    def hide_gt_window(self):
        if getattr(self, "gt_dialog", None):
            self.gt_dialog.hide()

    def handle_general_error(self, error_message):
        print(f"General error: {error_message}")

    def _auto_fit_roi_for_image(self, img):
        h, w = img.shape[:2]
        self.roi_cx = w // 2
        self.roi_cy = h // 2
        # 여유 조금 두고 가장 작은 반지름
        self.roi_radius = int(min(w, h) // 2)  # 필요하면 -2 같은 마진 추가
        print(f"[AUTO_ROI] set cx={self.roi_cx}, cy={self.roi_cy}, r={self.roi_radius}, img={w}x{h}")

    def __init__(self, *args,
                mode="image",
                image_folder="/home/nepes/test/nepes_Carrier_Detector_Python_v1.0/ftp_image",
                autorun=True, **kwargs):

        super().__init__(*args, **kwargs)

        # ▼ 실행 인자 없이도 이미지 모드 + 지정 폴더 사용
        self.image_folder = image_folder
        self.image_mode = (mode == "image")
        self.prefer_test_filename = "NAI120250724175301966.jpg"  # 우선 선택

        self.last_displayed_crop_rect_on_scaled_image = QRect(0, 0, 0, 0)

        # ID 카운터 추가 (N-1, N-2 형식용)
        self.id_counter = 1
        # 외곽 여백 조정 팩터
        self.fit_view_padding_factor = 0.99
        # --- 사용자가 설정할 ROI 파라미터 (회전 전 원본 이미지 기준) ---
        self.roi_cx = 1990       # 원본 이미지 기준 CX
        self.roi_cy = 1515       # 원본 이미지 기준 CY
        self.roi_radius = 1415   # 반지름

        self.zoom_factor = 1
        self.offset_x = 0
        self.offset_y = 0

        try:
            self.crack_detector = CrackDetector(
                model_path="./yolo_seg/0715_seg.engine",  # MODEL_PATH
                mm_per_px=0.107                           # MM_PER_PX
            )
            print("[MainApp] CrackDetector initialized successfully.")
        except Exception as e:
            self.crack_detector = None
            print(f"[MainApp ERROR] Failed to initialize CrackDetector: {e}")

        # Seg 결과 저장
        self.crack_analysis_results = []   # 병합된 균열 정보 리스트
        self.global_path_mask = None       # 시각화용 전체 마스크 (uint8)
        self.global_crack_mask = None      # 시각화용 전체 마스크 (uint8)
        self.annotated_roi_bgra = None     # 마스크가 적용된 이미지

        self.current_pixmap = QPixmap()    # 화면 표시용 (원형마스크 완료된 QPixmap, 회전 안 함)

        # 이미지 전처리 버퍼
        self.processed_roi_bgr = None      # NumPy BGR (YOLO/표시용)
        self.cached_bgr_clean = None       # NumPy BGR (OCR용)

        self.base_pixmap_for_zoom_manager = QPixmap()
        self.pixmap_for_current_view = QPixmap()

        # UI 먼저 구성
        self.setup_ui()

        # 마우스/락 등 초기화
        self.mouse_handler = MouseHandler(self, self.update_view)
        if hasattr(self, 'camera_view') and self.camera_view:
            self.camera_view.installEventFilter(self.mouse_handler)
        else:
            print("CRITICAL ERROR: __init__에서 camera_view를 찾을 수 없거나 None입니다.")

        self.frame_lock = Lock()
        self.model_lock = Lock()

        if self.image_mode:
            # 이미지 모드: 폴더 스캔 -> 테스트 파일 우선 표시
            self.view_carrier_image()
            if autorun:
                QTimer.singleShot(0, self._autorun_image_mode)
        else:
            # 카메라 모드
            self.camera_thread = CameraThread()
            self.camera_thread.frame_received.connect(self.update_frame)
            self.camera_thread.start()
            if hasattr(self, 'handle_camera_error'):
                self.camera_thread.error_occurred.connect(self.handle_camera_error)

        # (YOLO 엔진을 여기선 따로 로드 안 함 - crack_detector 내부에서 처리)
        self.yolo_model = None
        self.sahi_model = None
        self.yolo_enabled = False
        self.target_classes = None

        # OCR 모델
        self.ocr_model = None
        try:
            MODEL_DIR = Path("./trocr0430-test1")
            self.ocr_model = TrocrOCR(MODEL_DIR)
            print("TrocrOCR model loaded successfully.")
        except Exception as e:
            print(f"Failed to load TrocrOCR model: {e}")
            self.ocr_model = None

        # Snowflake 핸들러 초기화
        self.snowflake_handler = None
        try:
            snowflake_config = SnowflakeConfig(
                account="NEPES-CORP",
                user=SNOWFLAKE_USER,
                password=SNOWFLAKE_PASS,
                warehouse="SEMI_WH",
                database="SEMI_DATALAKE",
                schema="EQUIPMENT"
            )
            self.snowflake_handler = SnowflakeHandler(snowflake_config)
            print("Snowflake handler initialized successfully.")
        except Exception as e:
            print(f"Failed to initialize Snowflake handler: {e}")
            self.snowflake_handler = None

        # FTP 핸들러 초기화
        self.ftp_handler = None
        try:
            self.ftp_handler = SimpleFTPHandler(
                host="10.101.102.57",
                username=FTP_USER,
                password=FTP_PASS
            )
            print("FTP handler initialized successfully.")
        except Exception as e:
            print(f"Failed to initialize FTP handler: {e}")
            self.ftp_handler = None

        self.frame_count = 0
        self.last_ocr_result = "N/A"  # 최근 OCR 결과 저장
        self.pause_display = False
        self.latest_frame = None
        self.detected_boxes = []

        self.frame_update_timer = QTimer(self)
        self.frame_update_timer.timeout.connect(self.update_display)

        # 서버 전송 큐
        self.server_transmission_queue = []
        self.server_transmission_in_progress = False

        self.setup_tcp_server()
        print("[INIT] MainApp initialization complete. ROI Cfg for ORIGINAL Img (No Rotation in Pipe).")


    def on_start_process_clicked(self, checked: bool):
    # 이미지 모드면 먼저 프레임/ROI 버퍼 보장
        if self.image_mode and (self.processed_roi_bgr is None or self.cached_bgr_clean is None):
            self.display_current_image()
            QApplication.processEvents()

        if checked:
        # 1) YOLO (동기적으로 끝남)
            self.toggle_yolo_detection()
        # 2) 바로 이어서 OCR
            self.ocr_detect_serial()
        else:
        # 정지 동작만
            self.toggle_yolo_detection()

    def setup_ui(self):
        try:
            uic.loadUi("carrier_detection.ui", self)
        except Exception as e:
            print(f"Failed to load UI: {e}")
            return

        self.menu_manager = MenuManager(self)
        self.menuBar().setVisible(False)
        self.keyboard_handler = KeyboardHandler(self)

        self.btn_capture.setText("Capture")
        self.btn_capture.setIcon(QIcon("icons/cam_btn.png"))

        self.btn_toggle_yolo.setText("Start Process")
        self.btn_toggle_yolo.setCheckable(True)
        self.btn_toggle_yolo.setChecked(False)
        self.btn_toggle_yolo.clicked.connect(self.on_start_process_clicked)

        self.button_handler = ButtonHandler(self)
        self.btn_capture.clicked.connect(self.button_handler.capture_image)
        self.nepes_logo.setPixmap(QPixmap("./top_bar_yellow.svg"))

        # OCR 결과창
        self.trocr_result_container_dialog.hide()
        self.trocr_result_container_dialog.setWindowTitle("Validation")
        self.trocr_result_container_dialog.setWindowModality(Qt.ApplicationModal)
        self.dialog_close_checkbox_2.clicked.connect(self.handle_trocr_dialog_close_checkbox)
        self.dialog_ocr_text_edit_2.setPlainText("")

        self.setup_zoom_manager()

        self.offset_x = 0
        self.offset_y = 0
        self.dragging = False
        self.last_mouse_x = 0
        self.last_mouse_y = 0

        info = Information(self.info_Carrier)
        info.clear()

        if hasattr(self, 'final_decision'):
            self.final_decision.setText("")
            self.final_decision.setStyleSheet("")

        snr_list = SNRList(self.snr_list)
        snr_list.display_snr_data(["None", "", "", "", ""])

        # ✅ 여기서 더 이상 image_folder / image_mode 를 덮어쓰지 않습니다.
        # self.image_folder = "./carrier_img"   # (삭제)
        # self.image_mode = False               # (삭제)
        self.image_files = []
        self.current_image_index = 0

        # 디버그
        print(f"camera_view size: {self.camera_view.width()}x{self.camera_view.height()}")
        print(f"camera_view visible: {self.camera_view.isVisible()}")
        print(f"[DEBUG] setup_ui: image_mode={getattr(self,'image_mode',None)}, image_folder={getattr(self,'image_folder',None)}")

        self.setup_table_colors()
        self._setup_ocr_views()

        # --- 이미지 넘김 버튼/단축키 연결 ---
        if hasattr(self, "btn_Next"):
            self.btn_Next.clicked.connect(self.next_image)
        if hasattr(self, "btn_Prev"):
            self.btn_Prev.clicked.connect(self.prev_image)

        # 키보드 단축키: → 다음, ← 이전
        try:
            QShortcut(QKeySequence(Qt.Key_Right), self, activated=self.next_image)
            QShortcut(QKeySequence(Qt.Key_Left), self, activated=self.prev_image)
        except Exception as e:
            print(f"[IMG] Shortcut bind failed: {e}")


        # GT 미리보기 (함수 이름 주의)
        QTimer.singleShot(500, lambda: self.show_gt_above_ocr("GT : (테스트)"))
        # --- 이미지 넘김 버튼/단축키 연결 ---
        if hasattr(self, "btn_Next"): self.btn_Next.clicked.connect(self.next_image)
        if hasattr(self, "btn_Prev"): self.btn_Prev.clicked.connect(self.prev_image)
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=self.next_image)
        QShortcut(QKeySequence(Qt.Key_Left),  self, activated=self.prev_image)


    def setup_table_colors(self):
        """prev_table 설정 - 편집 가능, 폰트 크기 조정, 첫 번째 행 색상 구분, 중앙 정렬, 행 번호 오름차순"""
        if hasattr(self, 'prev_table'):
            # 테이블을 편집 가능하게 설정
            self.prev_table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed)

            # 폰트 크기를 1pt 늘리기
            font = self.prev_table.font()
            font.setPointSize(font.pointSize() + 1)
            self.prev_table.setFont(font)

            # 행 번호를 오름차순으로 표시 (1, 2, 3, ...)
            self.prev_table.verticalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)

            # 모든 항목을 중앙 정렬로 설정
            for row in range(self.prev_table.rowCount()):
                for col in range(self.prev_table.columnCount()):
                    item = self.prev_table.item(row, col)
                    if item:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            # 첫 번째 행을 Final_decision에 따라 색상 설정
            final_decision_item = self.prev_table.item(0, 4)  # 첫 번째 행의 Final_decision 열
            if final_decision_item:
                decision_text = final_decision_item.text().upper()
                if decision_text == "PASS":
                    # PASS면 연두색
                    color = QColor(144, 238, 144)  # 연두색
                else:
                    # PASS가 아니면 주황색
                    color = QColor(255, 165, 0)  # 주황색

                # 첫 번째 행의 모든 열에 색상 적용
                for col in range(self.prev_table.columnCount()):
                    item = self.prev_table.item(0, col)
                    if item:
                        item.setBackground(color)

    def handle_trocr_dialog_close_checkbox(self): # 'state' 인자 제거
        print("확인 버튼 클릭됨 - TROCR 결과 컨테이너 숨김 처리 시작") # 디버깅용 print

        self.trocr_result_container_dialog.hide() # 컨테이너 숨기기

        # prev_table 업데이트 (즉시 실행 - UI 업데이트)
        if hasattr(self, 'crack_analysis_results') and self.crack_analysis_results:
            max_length = 0.0
            for crack in self.crack_analysis_results:
                length_mm = crack.get("length_mm", 0)
                if length_mm > max_length:
                    max_length = length_mm

            if max_length > 0:
                self.update_prev_table(max_length)
                print(f"prev_table 업데이트 완료 - 최장 균열 길이: {max_length:.1f}mm")
            else:
                print("균열이 검출되지 않아 prev_table 업데이트를 건너뜁니다.")
        else:
            print("crack_analysis_results가 없어 prev_table 업데이트를 건너뜁니다.")

        # 현재 요청을 큐에 추가
        self.server_transmission_queue.append({
            'timestamp': time.time(),
            'crack_results': self.crack_analysis_results.copy() if hasattr(self, 'crack_analysis_results') and self.crack_analysis_results else None
        })
        print(f"요청이 큐에 추가됨. 현재 큐 크기: {len(self.server_transmission_queue)}")

        # 서버 전송이 진행 중이지 않으면 시작
        if not self.server_transmission_in_progress:
            self._process_next_request()

    def handle_camera_error(self, error_message):
        print(f"Camera error: {error_message}")
        self.handle_camera_disconnect()




# YOLO 웜업코드
    def warm_up_yolo(self):
        with self.model_lock:
            try:
                if self.yolo_model:
                    # TensorRT 엔진은 1024x1024로 훈련되었으므로 해당 크기로 warm-up
                    dummy = torch.zeros((1, 3, 1024, 1024)).half().to('cuda')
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

            model = self.crack_detector.model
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
            if hasattr(self, 'error_occurred'):
                self.error_occurred.emit(f"TensorRT loading failed: {str(e)}")





    def update_view(self):
        # YOLO 결과가 표시 중일 때는 바운딩 박스가 그려진 QPixmap,
        # 실시간 영상 중일 때는 (마스크만 적용된) 깨끗한 QPixmap.
        if hasattr(self, 'current_pixmap') and self.current_pixmap and not self.current_pixmap.isNull():
            self.process_and_display_frame(self.current_pixmap)

    def setup_tcp_server(self):
        self.tcp_server = TCPServer(port=5000)
        self.tcp_server.message_received.connect(self.handle_tcp_message)
        self.tcp_server.start_server()


    # OCR
    def ocr_detect_serial(self):
        print("[OCR_DETECT] OCR process started.")

        ocr_button_to_re_enable = None
        if hasattr(self, 'btn_ocr_detect_serial'):
            ocr_button_to_re_enable = self.btn_ocr_detect_serial
            if hasattr(ocr_button_to_re_enable, 'setEnabled'):
                ocr_button_to_re_enable.setEnabled(False)

        if not self.yolo_enabled:
            print("DEBUG: ocr_detect_serial - OCR 건너뜀 (yolo_enabled is False).")
            if ocr_button_to_re_enable and hasattr(ocr_button_to_re_enable, 'setEnabled'):
                ocr_button_to_re_enable.setEnabled(True)
            return False

        if not self.ocr_model:
            print("TrocrOCR model not loaded.")
            if hasattr(self, 'info_Carrier') and hasattr(self, 'Information'):
                info = Information(self.info_Carrier)
                info.update_text("OCR model unavailable")
            if ocr_button_to_re_enable:
                if hasattr(ocr_button_to_re_enable, 'setCheckable'): ocr_button_to_re_enable.setCheckable(True)
                if hasattr(ocr_button_to_re_enable, 'setEnabled'): ocr_button_to_re_enable.setEnabled(True)
            return

        frame_for_ocr_model_input_bgr = None
        with self.frame_lock:
            if hasattr(self, 'cached_bgr_clean') and self.cached_bgr_clean is not None:
                frame_for_ocr_model_input_bgr = self.cached_bgr_clean.copy()
                print(f"[OCR_DETECT] Using self.cached_bgr_clean for OCR. Shape: {frame_for_ocr_model_input_bgr.shape}")
            else:
                print("[OCR_DETECT] No cached_bgr_clean available for OCR.")
                if hasattr(self, 'info_Carrier') and hasattr(self, 'Information'):
                    info = Information(self.info_Carrier)
                    info.update_text("No frame for OCR")
                if ocr_button_to_re_enable:
                    if hasattr(ocr_button_to_re_enable, 'setCheckable'): ocr_button_to_re_enable.setCheckable(True)
                    if hasattr(ocr_button_to_re_enable, 'setEnabled'): ocr_button_to_re_enable.setEnabled(True)
                return

        if frame_for_ocr_model_input_bgr is None:
            print("[OCR_DETECT] frame_for_ocr_model_input_bgr is None after lock. Aborting.")
            if ocr_button_to_re_enable and hasattr(ocr_button_to_re_enable, 'setEnabled'):
                ocr_button_to_re_enable.setEnabled(True)
            return

        text_result = ""
        elapsed_time = 0.0


        # 설정된 ROI (수정필요)
        try:
            ROTATE_ANGLE_FOR_MODEL = 165.5
            ROI_RECT_FOR_MODEL = (1260, 2730, 410, 70)

            # 두 번째 ROI 설정
            ROTATE_ANGLE_FOR_MODEL_2 = 197
            ROI_RECT_FOR_MODEL_2 = (1200, 2730, 410, 70)

            # 두 이미지 생성
            # 첫 번째 이미지 (기존 방식)
            rotated1 = self.ocr_model.rotate_image(frame_for_ocr_model_input_bgr, ROTATE_ANGLE_FOR_MODEL)
            cropped1 = self.ocr_model.crop_roi(rotated1, *ROI_RECT_FOR_MODEL)

            # 두 번째 이미지 (107도 회전 + 좌우대칭)
            rotated2 = self.ocr_model.rotate_image(frame_for_ocr_model_input_bgr, ROTATE_ANGLE_FOR_MODEL_2)
            cropped2 = self.ocr_model.crop_roi(rotated2, *ROI_RECT_FOR_MODEL_2)
            flipped_cropped2 = cv2.flip(cropped2, 1)  # 좌우대칭

            # 품질 비교하여 더 좋은 이미지로 OCR 수행
            text_result, elapsed_time, cropped_image, quality_info = self.ocr_model.process_two_images(
                image1=cropped1,
                image2=flipped_cropped2
            )

            # 품질 비교 결과에 따라 어떤 이미지가 선택되었는지 확인
            is_first_image_selected = np.array_equal(cropped_image, cropped1)

            # Snowflake 좌표 변환을 위해 이미지 선택 정보 저장
            self.is_first_image_selected = is_first_image_selected

            print(f"OCR Result: '{text_result}', Time: {elapsed_time:.3f}s")
            print(f"Quality Info: Score={quality_info['score']:.2f}, Contrast={quality_info['contrast']:.2f}, Sharpness={quality_info['sharpness']:.2f}")
            print(f"Selected Image: {'1번' if is_first_image_selected else '2번'}")

            # 2번 이미지 사용 시 B/T 거울상 보정
            display_text = text_result
            print(f"OCR 표시(보정 없음): '{display_text}'")
            #if not is_first_image_selected and text_result:
            #    # 문자열에서 B나 T를 찾아서 바꾸기
            #    if 'B' in text_result:
            #        display_text = text_result.replace('B', 'T')
            #    elif 'T' in text_result:
            #        display_text = text_result.replace('T', 'B')
            #    print(f"2번 이미지 사용: '{text_result}' → '{display_text}' (거울상 보정)")
            #else:
            #    print(f"1번 이미지 사용: '{text_result}' (그대로 표시)")
            
            # OCR 결과 저장 (원본 결과 저장)
            self.last_ocr_result = text_result if text_result else 'N/A'

            if hasattr(self, 'info_Carrier') and hasattr(self, 'Information'):
                info = Information(self.info_Carrier)
                quality_text = f"Q:{quality_info['score']:.1f}"
                info.update_text(f"{display_text if display_text else 'No text detected'} ({quality_text})")

            if hasattr(self, 'dialog_ocr_text_edit_2'):
                font = self.dialog_ocr_text_edit_2.font()
                font.setPointSize(22)
                self.dialog_ocr_text_edit_2.setFont(font)
                self.dialog_ocr_text_edit_2.setPlainText(display_text if display_text else "")
                self.dialog_ocr_text_edit_2.setAlignment(Qt.AlignmentFlag.AlignCenter)

            # OCR 뷰 업데이트 (두 이미지 모두 표시, 품질 좋은 쪽에 연두색 공)
            # ocr_view 업데이트
            if hasattr(self, 'ocr_view') and self.ocr_view is not None:
                print(f"[DEBUG] ocr_view found: {self.ocr_view}")
                # 첫 번째 이미지 (기존 방식) 표시
                brightness_value = 50
                matrix = cropped1.astype(np.int16)
                matrix += brightness_value
                brightened_cropped1 = np.clip(matrix, 0, 255).astype(np.uint8)
                # QPixmap으로 변환하여 표시
                pixmap_for_ocr_view = self._convert_numpy_to_pixmap(brightened_cropped1)
                print(f"[DEBUG] ocr_view pixmap isNull: {pixmap_for_ocr_view.isNull()}, size: {pixmap_for_ocr_view.size()}")
                if not pixmap_for_ocr_view.isNull():
                    self.ocr_view.setPixmap(pixmap_for_ocr_view)
                    self.ocr_view.setScaledContents(True)
                    print(f"[DEBUG] ocr_view pixmap set successfully")
                else:
                    self.ocr_view.clear()
                    print(f"[DEBUG] ocr_view pixmap is null, cleared")
            else:
                print(f"[DEBUG] ocr_view not found or None")

            # ocr_view_2 업데이트 (두 번째 이미지 표시)
            if hasattr(self, 'ocr_view_2') and self.ocr_view_2 is not None:
                print(f"[DEBUG] ocr_view_2nd: {self.ocr_view_2}")
                try:
                    brightness_value = 50
                    matrix = flipped_cropped2.astype(np.int16)
                    matrix += brightness_value
                    brightened_flipped_cropped2 = np.clip(matrix, 0, 255).astype(np.uint8)
                    pixmap_for_ocr_view_2 = self._convert_numpy_to_pixmap(brightened_flipped_cropped2)
                    print(f"[DEBUG] ocr_view_2 pixmap isNull: {pixmap_for_ocr_view_2.isNull()}, size: {pixmap_for_ocr_view_2.size()}")
                    if not pixmap_for_ocr_view_2.isNull():
                        self.ocr_view_2.setPixmap(pixmap_for_ocr_view_2)
                        self.ocr_view_2.setScaledContents(True)
                        print(f"[DEBUG] ocr_view_2 pixmap set successfully")
                    else:
                        self.ocr_view_2.clear()
                        print(f"[DEBUG] ocr_view_2 pixmap is null, cleared")
                except Exception as e:
                    print(f"ocr_view_2 업데이트 중 오류: {e}")
                    self.ocr_view_2.clear()
            else:
                print(f"[DEBUG] ocr_view_2 not found or None")

            # 두 뷰 모두에서 연두색 공 제거 후, 품질이 좋은 이미지가 표시된 뷰에만 연두색 공 추가
            if hasattr(self, 'ocr_view') and self.ocr_view is not None:
                self._remove_green_circle_overlay(self.ocr_view)
            if hasattr(self, 'ocr_view_2') and self.ocr_view_2 is not None:
                self._remove_green_circle_overlay(self.ocr_view_2)

            # 품질이 좋은 이미지가 표시된 뷰에만 연두색 공 추가
            if is_first_image_selected:
                if hasattr(self, 'ocr_view') and self.ocr_view is not None:
                    self._add_green_circle_overlay(self.ocr_view)  # 1번 이미지 선택됨
            else:
                if hasattr(self, 'ocr_view_2') and self.ocr_view_2 is not None:
                    self._add_green_circle_overlay(self.ocr_view_2)  # 2번 이미지 선택됨
            # 이벤트 루프가 이미지 업데이트를 처리할 수 있도록 강제로 처리
            from PyQt5.QtWidgets import QApplication
            QApplication.processEvents()
            if hasattr(self, 'trocr_result_container_dialog'):
                print("DEBUG: OCR 결과창을 보여줍니다.")
                # 다이얼로그를 메인 윈도우 중앙에 위치시키기
                dialog_rect = self.trocr_result_container_dialog.geometry()
                main_rect = self.geometry()
                x = main_rect.x() + (main_rect.width() - dialog_rect.width()) // 2
                y = main_rect.y() + (main_rect.height() - dialog_rect.height()) // 2
                self.trocr_result_container_dialog.move(x, y)
                self.trocr_result_container_dialog.exec_()
                if hasattr(self, 'dialog_close_checkbox_2'):
                    self.dialog_close_checkbox_2.setChecked(False)
        except Exception as e:
            print(f"OCR error in try block: {e}")
            if hasattr(self, 'info_Carrier') and hasattr(self, 'Information'):
                info = Information(self.info_Carrier); info.update_text(f"OCR process failed: {e}")
        finally:
            if ocr_button_to_re_enable and hasattr(ocr_button_to_re_enable, 'setEnabled'):
                ocr_button_to_re_enable.setEnabled(True)
            print("[OCR_DETECT] OCR process finished.")



    def handle_tcp_message(self, message, client_socket):
        print(f"TCP 메시지 수신: {message}")
        response = f"Echo: {message}"
        try:
            client_socket.sendall(response.encode('utf-8'))
        except Exception as e:
            print(f"에코 전송 실패: {e}")

    def _add_green_circle_overlay(self, label):
        """QLabel에 연두색 동그라미 표시 상태 설정"""
        try:
            label.show_green_circle = True
            label.update()  # paintEvent 호출하여 다시 그리기
        except Exception as e:
            print(f"연두색 동그라미 추가 실패: {e}")

    def _remove_green_circle_overlay(self, label):
        """QLabel에서 연두색 동그라미 표시 상태 해제"""
        try:
            label.show_green_circle = False
            label.update()  # paintEvent 호출하여 다시 그리기
        except Exception as e:
            print(f"연두색 동그라미 제거 실패: {e}")

    def _setup_ocr_views(self):
        """OCR 뷰에 paintEvent 오버라이드 및 연두색 원 표시 속성 추가"""
        try:
            # ocr_view와 ocr_view_2에 연두색 원 표시 속성 추가
            if hasattr(self, 'ocr_view') and self.ocr_view is not None:
                self.ocr_view.show_green_circle = False

                # paintEvent 오버라이드
                original_paint_event = self.ocr_view.paintEvent
                def paint_event_with_green_circle(event):
                    original_paint_event(event)
                    if hasattr(self.ocr_view, 'show_green_circle') and self.ocr_view.show_green_circle:
                        painter = QPainter(self.ocr_view)
                        painter.setRenderHint(QPainter.Antialiasing)
                        painter.setPen(QPen(QColor(0, 255, 0), 2))
                        painter.setBrush(QColor(0, 255, 0, 180))
                        painter.drawEllipse(self.ocr_view.width() - 22, 8, 16, 16)

                self.ocr_view.paintEvent = paint_event_with_green_circle

            if hasattr(self, 'ocr_view_2') and self.ocr_view_2 is not None:
                self.ocr_view_2.show_green_circle = False

                # paintEvent 오버라이드
                original_paint_event_2 = self.ocr_view_2.paintEvent
                def paint_event_with_green_circle_2(event):
                    original_paint_event_2(event)
                    if hasattr(self.ocr_view_2, 'show_green_circle') and self.ocr_view_2.show_green_circle:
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
        self.zoom_manager.zoom_updated.connect(self.handle_zoom_level_change_from_zoom_manager) # 핸들러 이름 변경
        if self.zoom_manager :
            self.zoom_manager.set_current_zoom_factor_externally(self.zoom_factor)


    def handle_zoom_level_change_from_zoom_manager(self, new_zoom_factor_from_slider, prev_zoom_factor_in_zm):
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
                    self.zoom_manager.set_current_zoom_factor_externally(self.zoom_factor)
        else:
            if self.camera_view and self.camera_view.width() > 0 and self.camera_view.height() > 0:
                anchor_x_view = self.camera_view.width() / 2.0
                anchor_y_view = self.camera_view.height() / 2.0
                if abs(actual_prev_main_app_zoom) > 1e-5:
                    scale_ratio = self.zoom_factor / actual_prev_main_app_zoom
                    self.offset_x = int((self.offset_x + anchor_x_view) * scale_ratio - anchor_x_view)
                    self.offset_y = int((self.offset_y + anchor_y_view) * scale_ratio - anchor_y_view)

        self.update_view()


    def keyPressEvent(self, event):
        self.keyboard_handler.handle_key_press(event)




    # 임시 prev data 값들.. ( 나중에 여기다가 MES 연동해서 table 넣어야 함 )
    def get_snr_data(self, snr_value):
        # 이 함수는 더 이상 사용되지 않으므로 제거 가능하지만, 혹시 다른 곳에서 호출될 수 있으므로 남겨둠
        snr_data_map = {
            "ALL": ["N-2022-02-B-007", "N-2022-02-B-008", "N-2022-02-B-009", "N-2019-22-B-010", "N-2022-02-B-011"],
            "Item1": ["N-2022-02-B-007", "N-2022-02-B-008"],
            "Item2": ["N-2022-02-B-009", "N-2019-22-B-010"]
        }
        return snr_data_map.get(snr_value, ["None"])


    def update_display(self):
        if self.image_mode or self.pause_display:
            return

        frame_to_display_numpy = None
        with self.frame_lock:
            if self.latest_frame is not None:
                frame_to_display_numpy = self.latest_frame  # .copy() 제거
            else:
                return

        pixmap = self._convert_numpy_to_pixmap(frame_to_display_numpy)
        if pixmap.isNull():
            return

        self.process_and_display_frame(pixmap)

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

        is_first_displayable_frame = self.current_pixmap.isNull()

        # 화면 표시용 QPixmap 생성
        temp_new_pixmap = self._convert_numpy_to_pixmap(self.processed_roi_bgr)
        if temp_new_pixmap.isNull():
            if hasattr(self, 'camera_view'):
                self.camera_view.setText("Frame conv error (masked ROI)")
            return

        self.current_pixmap = temp_new_pixmap

        if hasattr(self, 'zoom_manager') and self.zoom_manager:
            self.zoom_manager.update_pixmap(self.current_pixmap)

        if is_first_displayable_frame:
            self.reset_all_view_transformations()
        else:
            self.process_and_display_frame(self.current_pixmap)

    def _convert_numpy_to_pixmap(self, image_numpy):
        """
        NumPy(OpenCV) → QPixmap 변환
        - 3채널(BGR): BGR→RGB 변환 후 QImage 생성
        - 4채널(BGRA): BGRA→RGBA 변환 후 QImage 생성
        """
        try:
            if image_numpy is None:
                return QPixmap()

            if image_numpy.ndim != 3:
                return QPixmap()

            h, w, c = image_numpy.shape

            # 메모리 연속성 보장
            if not image_numpy.flags['C_CONTIGUOUS']:
                image_numpy = np.ascontiguousarray(image_numpy)

            if c == 4:
                # OpenCV는 BGRA, QImage는 RGBA 필요
                rgba = cv2.cvtColor(image_numpy, cv2.COLOR_BGRA2RGBA)
                if not rgba.flags['C_CONTIGUOUS']:
                    rgba = np.ascontiguousarray(rgba)
                q_image = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)

            elif c == 3:
                # OpenCV는 BGR, QImage는 RGB 필요
                rgb = cv2.cvtColor(image_numpy, cv2.COLOR_BGR2RGB)
                if not rgb.flags['C_CONTIGUOUS']:
                    rgb = np.ascontiguousarray(rgb)
                q_image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)

            else:
                return QPixmap()

            if q_image.isNull():
                print("_convert_numpy_to_pixmap: QImage creation failed.")
                return QPixmap()

            return QPixmap.fromImage(q_image)

        except Exception as e:
            print(f"_convert_numpy_to_pixmap: Exception: {e}")
            return QPixmap()



    def process_and_display_frame(self, pixmap_to_display):  # self.current_pixmap 표시
        # 0) 뷰 존재/크기 체크
        if not hasattr(self, 'camera_view') or self.camera_view is None:
            print("[PROCESS_FRAME] camera_view missing.")
            return
        lbl_w, lbl_h = self.camera_view.width(), self.camera_view.height()
        if lbl_w <= 0 or lbl_h <= 0:
            print(f"[PROCESS_FRAME] Invalid view size: {lbl_w}x{lbl_h}")
            self.camera_view.setText("View size error")
            return

        # 1) 입력 pixmap 검사
        if pixmap_to_display is None or pixmap_to_display.isNull():
            print("[PROCESS_FRAME] Input pixmap_to_display is null.")
            self.camera_view.setText("No valid pixmap to display")
            return

        # 2) 스케일 → 크롭
        scaled_roi_image = self.scale_image(pixmap_to_display)
        if scaled_roi_image.isNull():
            print("[PROCESS_FRAME] scale_image returned null. Using original pixmap as fallback.")
            scaled_roi_image = pixmap_to_display

        final_pixmap_to_set = self.crop_image(scaled_roi_image)
        if final_pixmap_to_set.isNull():
            print("[PROCESS_FRAME] crop_image returned null. Using scaled pixmap as fallback.")
            final_pixmap_to_set = scaled_roi_image

        # 3) 최종 세팅
        self.camera_view.setPixmap(final_pixmap_to_set)
        self.camera_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_view.update()

        # 4) 디버그 로그
        print(f"[PROCESS_FRAME] set pixmap: input={pixmap_to_display.size()} "
            f"scaled={scaled_roi_image.size()} final={final_pixmap_to_set.size()} "
            f"view={lbl_w}x{lbl_h}")


    def _autorun_image_mode(self):
    # ROI/버퍼 보장
        self.display_current_image()
        QApplication.processEvents()

    # YOLO ON
        if hasattr(self, 'btn_toggle_yolo') and not self.btn_toggle_yolo.isChecked():
            self.btn_toggle_yolo.setChecked(True)
        self.toggle_yolo_detection()

    # 이미지 모드에서는 YOLO on/off와 무관하게 OCR 허용
        self.ocr_detect_serial()


    def toggle_yolo_detection(self):
        self.yolo_enabled = self.btn_toggle_yolo.isChecked()


        print(f"Detection process toggled. Enabled: {self.yolo_enabled}")

        if self.yolo_enabled: # "Start Process" 눌렀을 때
               # 이미지 모드에선 시작 전에 프레임 보장
            if self.image_mode:
                need_prepare = False
                with self.frame_lock:
                    need_prepare = (self.processed_roi_bgr is None) or (self.cached_bgr_clean is None)
                if need_prepare:
                    self.display_current_image()
                    QApplication.processEvents()
                    with self.frame_lock:
                        if self.processed_roi_bgr is None:
                            print("[PROCESS_START] Still no processed ROI after prepare.")
                            if hasattr(self, 'camera_view'): self.camera_view.setText("No frame for detection")
                            self.btn_toggle_yolo.setChecked(False); self.yolo_enabled=False; self.pause_display=False
                            return
            # YOLO 연산 시작 전에 확대 상태 초기화
            self.reset_all_view_transformations()

            # 강제로 화면 업데이트
            from PyQt5.QtWidgets import QApplication
            QApplication.processEvents()

            # 시작 시간 측정
            process_start_time = time.perf_counter()

            self.btn_toggle_yolo.setText("Stop process")
            self.pause_display = True
            print("[PROCESS_START] Display paused. Starting detection.")

            # 1. 모델 입력으로 사용할 이미지 가져오기
            model_input_bgr_numpy = None
            with self.frame_lock:
                if hasattr(self, 'processed_roi_bgr') and self.processed_roi_bgr is not None:
                    model_input_bgr_numpy = self.processed_roi_bgr.copy()
                    print(f"[PROCESS_START] Using self.processed_roi_bgr as model input. Shape: {model_input_bgr_numpy.shape}")
                else:
                    print("[PROCESS_START] No self.processed_roi_bgr available for detection.")
                    self.btn_toggle_yolo.setChecked(False); self.yolo_enabled = False; self.pause_display = False
                    if hasattr(self, 'camera_view'): self.camera_view.setText("No frame for detection")
                    return

            if model_input_bgr_numpy is None:
                self.btn_toggle_yolo.setChecked(False); self.yolo_enabled = False; self.pause_display = False; return

            # 2. 결과를 그릴 대상 이미지 (RGBA로 변환)
            #annotated_roi_bgra = cv2.cvtColor(model_input_bgr_numpy, cv2.COLOR_BGR2BGRA)
            if model_input_bgr_numpy.ndim == 3 and model_input_bgr_numpy.shape[2] == 3:
                annotated_roi_bgra = cv2.cvtColor(model_input_bgr_numpy, cv2.COLOR_BGR2BGRA)
            elif model_input_bgr_numpy.ndim == 3 and model_input_bgr_numpy.shape[2] == 4:
                annotated_roi_bgra = model_input_bgr_numpy.copy()
            else:
                print("[PROCESS_START] Unexpected channel count for model_input_bgr_numpy.")
                self.btn_toggle_yolo.setChecked(False); self.yolo_enabled = False; self.pause_display = False
                if hasattr(self, 'camera_view'): self.camera_view.setText("Unexpected channel count")
                return
            # 클래스 변수로 저장하여 crack_view에서 사용
            self.annotated_roi_bgra = annotated_roi_bgra

            try:
                print(f"[PROCESS_START] Running detection on model_input_bgr_numpy (cropped ROI)...")

                # CrackDetector를 사용한 분석
                self.crack_analysis_results = []
                self.global_path_mask = None
                self.global_crack_mask = None
                self.annotated_roi_bgra = None

                if hasattr(self, 'crack_detector') and self.crack_detector:
                    # YOLO 모델에는 RGB 채널만 사용
                    self.crack_analysis_results, self.global_path_mask, self.global_crack_mask = \
                        self.crack_detector.detect(model_input_bgr_numpy[:, :, :3])
                    print(f"[PROCESS_START] Crack detection complete. Found {len(self.crack_analysis_results)} cracks.")
                else:
                    print("[PROCESS_START] CrackDetector not available or not initialized.")
                    self.btn_toggle_yolo.setChecked(False); self.yolo_enabled = False; self.pause_display = False
                    return

                # 3. 결과 시각화
                # 디버깅: 마스크 정보 출력
                print(f"[DEBUG] Total cracks: {len(self.crack_analysis_results)}")
                for i, crack in enumerate(self.crack_analysis_results):
                    print(f"[DEBUG] Crack {i+1}: length={crack['length_mm']:.1f}mm, bbox={crack['bbox']}")

                print(f"[DEBUG] global_crack_mask shape: {self.global_crack_mask.shape if self.global_crack_mask is not None else 'None'}")
                print(f"[DEBUG] global_path_mask shape: {self.global_path_mask.shape if self.global_path_mask is not None else 'None'}")

                if self.global_crack_mask is not None:
                    print(f"[DEBUG] global_crack_mask sum: {np.sum(self.global_crack_mask)}")
                if self.global_path_mask is not None:
                    print(f"[DEBUG] global_path_mask sum: {np.sum(self.global_path_mask)}")

                # 마스크를 dilate하여 더 굵게 만들기
                gray_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))  # 회색 선용 (얇게)
                red_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))  # 빨간색 선용 (기존 굵기)

                # 15mm 이하 균열과 15mm 초과 균열을 분리하여 처리
                short_crack_mask = np.zeros_like(self.global_crack_mask)
                long_crack_mask = np.zeros_like(self.global_crack_mask)

                for crack_item in self.crack_analysis_results:
                    x1, y1, x2, y2 = crack_item["bbox"]
                    length_mm = crack_item["length_mm"]

                    if x2 > x1 and y2 > y1:
                        if length_mm <= 15.0:
                            # 15mm 이하 균열은 연한 회색 마스크에 추가
                            short_crack_mask[y1:y2, x1:x2] = self.global_crack_mask[y1:y2, x1:x2]
                        else:
                            # 15mm 초과 균열은 기존 마스크에 추가
                            long_crack_mask[y1:y2, x1:x2] = self.global_crack_mask[y1:y2, x1:x2]

                # 각 마스크를 dilate (회색은 얇게, 빨간색은 기존대로)
                dilated_short_crack_mask = cv2.dilate(short_crack_mask, gray_kernel)
                dilated_long_crack_mask = cv2.dilate(long_crack_mask, gray_kernel)

                # 15mm 이하 균열을 어두운 회색으로 표시 (최장 경로 표시 없음)
                if np.any(dilated_short_crack_mask):
                    bool_short_mask = dilated_short_crack_mask.astype(bool)
                    print(f"[DEBUG] Applying dark gray mask to {np.sum(bool_short_mask)} pixels (short cracks)")
                    mask_color_bgra = (120, 120, 120, 255)  # BGRA: 어두운 회색
                    alpha = 0.5  # 적당한 투명도 (15mm 초과와 동일)

                    original_pixels_in_short_area = annotated_roi_bgra[bool_short_mask]
                    mask_color_layer = np.full_like(original_pixels_in_short_area, mask_color_bgra)
                    blended_pixels = cv2.addWeighted(
                        mask_color_layer, alpha,
                        original_pixels_in_short_area, 1 - alpha,
                        0
                    )
                    annotated_roi_bgra[bool_short_mask] = blended_pixels
                    print(f"[DEBUG] Gray mask applied successfully for short cracks")

                # 15mm 초과 균열 처리 (최장 경로 표시 포함)
                if np.any(dilated_long_crack_mask):
                    # 15mm 초과 균열의 최장 경로 마스크만 추출
                    long_path_mask = np.zeros_like(self.global_path_mask)
                    for crack_item in self.crack_analysis_results:
                        x1, y1, x2, y2 = crack_item["bbox"]
                        length_mm = crack_item["length_mm"]

                        if length_mm > 15.0 and x2 > x1 and y2 > y1:
                            # 개별 crack의 path_mask 사용
                            path_mask = crack_item.get("path_mask")
                            if path_mask is not None:
                                long_path_mask[y1:y2, x1:x2] |= path_mask.astype(np.uint8)
                            else:
                                # fallback: global_path_mask 사용
                                long_path_mask[y1:y2, x1:x2] |= self.global_path_mask[y1:y2, x1:x2]

                    # 최장 경로 마스크를 dilate (빨간색은 기존 굵기 유지)
                    if np.any(long_path_mask):
                        dilated_path_mask = cv2.dilate(long_path_mask.astype(np.uint8), red_kernel)

                        # 빨간색이 칠해지지 않은 부분만 연한 회색으로 칠하기
                        gray_mask = dilated_long_crack_mask & ~dilated_path_mask

                        # 어두운 회색 마스크 적용 (빨간색이 칠해지지 않은 부분만)
                        bool_gray_mask = gray_mask.astype(bool)
                        if np.any(bool_gray_mask):
                            print(f"[DEBUG] Applying dark gray mask to {np.sum(bool_gray_mask)} pixels")
                            mask_color_bgra = (120, 120, 120, 255)  # BGRA: 어두운 회색
                            alpha = 0.3  # 적당한 투명도

                            original_pixels_in_gray_area = annotated_roi_bgra[bool_gray_mask]
                            mask_color_layer = np.full_like(original_pixels_in_gray_area, mask_color_bgra)
                            blended_pixels = cv2.addWeighted(
                                mask_color_layer, alpha,
                                original_pixels_in_gray_area, 1 - alpha,
                                0
                            )
                            annotated_roi_bgra[bool_gray_mask] = blended_pixels
                            print(f"[DEBUG] Light gray mask applied successfully")
                        else:
                            print("[DEBUG] No pixels in light gray mask")

                        # 최장 경로 마스크를 빨간색으로 덮어씌우기 (15mm 초과 균열에만)
                        mask_color_bgra = (255, 0, 0, 255)  # BGRA: 빨간색
                        alpha = 0.4  # 강한 표시
                        bool_path_mask = dilated_path_mask.astype(bool)

                        if np.any(bool_path_mask):
                            print(f"[DEBUG] Applying red mask to {np.sum(bool_path_mask)} pixels")
                            original_pixels_in_path_area = annotated_roi_bgra[bool_path_mask]
                            mask_color_layer_for_path = np.full_like(original_pixels_in_path_area, mask_color_bgra)
                            blended_pixels_for_path = cv2.addWeighted(
                                mask_color_layer_for_path, alpha,
                                original_pixels_in_path_area, 1 - alpha,
                                0
                            )
                            annotated_roi_bgra[bool_path_mask] = blended_pixels_for_path
                            print(f"[DEBUG] Red mask applied successfully")
                        else:
                            print("[DEBUG] No pixels in red mask")
                    else:
                        # 최장 경로 마스크가 없는 경우 15mm 초과 균열 전체를 어두운 회색으로 표시
                        bool_long_mask = dilated_long_crack_mask.astype(bool)
                        if np.any(bool_long_mask):
                            print(f"[DEBUG] Applying dark gray mask to {np.sum(bool_long_mask)} pixels (no path mask)")
                            mask_color_bgra = (120, 120, 120, 255)  # BGRA: 어두운 회색
                            alpha = 0.3  # 적당한 투명도

                            original_pixels_in_long_area = annotated_roi_bgra[bool_long_mask]
                            mask_color_layer = np.full_like(original_pixels_in_long_area, mask_color_bgra)
                            blended_pixels = cv2.addWeighted(
                                mask_color_layer, alpha,
                                original_pixels_in_long_area, 1 - alpha,
                                0
                            )
                            annotated_roi_bgra[bool_long_mask] = blended_pixels
                            print(f"[DEBUG] Light gray mask applied successfully for long cracks")
                else:
                    print("[DEBUG] No long cracks to process")

                if self.crack_analysis_results:
                    for crack_item in self.crack_analysis_results:
                        x1, y1, x2, y2 = crack_item["bbox"]
                        length_mm = crack_item["length_mm"]
                        crack_id = crack_item.get("id", 0)

                        # 균열 길이에 따른 BBox 색상 변경 (final_decision과 동일한 로직)
                        # mm에서 정수로 반올림 후 cm로 변환
                        rounded_mm = round(length_mm)
                        length_cm = rounded_mm / 10.0
                        box_color = (0, 255, 0, 255) # 기본값: 연두색 (BGRA)
                        if length_cm >= 5.0:
                            box_color = (255, 0, 0, 255) # 5.0cm 이상이면 빨간색 (BGRA)

                        cv2.rectangle(annotated_roi_bgra, (x1, y1), (x2, y2), box_color, 2)
                        # final_decision과 동일한 로직으로 cm 계산
                        rounded_mm = round(length_mm)
                        length_cm = rounded_mm / 10.0
                        label = f"ID{crack_id}: {length_cm:.1f}cm"
                        text_y_pos = y1 - 10 if y1 - 10 > 0 else y1 + 15
                        cv2.putText(annotated_roi_bgra, label, (x1, text_y_pos),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, box_color, 2)
                else:
                    print("[PROCESS_START] No crack analysis results to draw (bboxes/text).")

            except Exception as e:
                print(f"[PROCESS_START] Detection/Visualization process error: {e}")
                self.btn_toggle_yolo.setChecked(False); self.yolo_enabled = False; self.pause_display = False; return

            # 4. 화면 표시용 QPixmap 변환 및 업데이트
            pixmap_with_detections = self._convert_numpy_to_pixmap(annotated_roi_bgra)
            if pixmap_with_detections.isNull():
                print("[PROCESS_END] Conversion of annotated_roi_bgra to QPixmap failed.")
                self.btn_toggle_yolo.setChecked(False); self.yolo_enabled=False; self.pause_display=False; return

            self.current_pixmap = pixmap_with_detections
            self.process_and_display_frame(self.current_pixmap)

            # GUI 업데이트 완료 확인을 위한 타이머 설정
            def check_gui_update():
                process_end_time = time.perf_counter()
                total_process_time = process_end_time - process_start_time
                print(f"[PROCESS_END] Total GUI processing time: {total_process_time:.2f} seconds")

                # 정보창 업데이트
                if hasattr(self, 'info_Carrier') and hasattr(self, 'Information'):
                    info = Information(self.info_Carrier)
                    if self.crack_analysis_results:
                        num_cracks = len(self.crack_analysis_results)
                        total_len_cracks = sum(c.get("length_mm", 0) for c in self.crack_analysis_results)
                        info.update_text(f"Cracks: {num_cracks}, Total Len: {total_len_cracks:.1f}mm (Process time: {total_process_time:.2f}s)")

                # final_decision 업데이트
                self.update_final_decision()

                # crack_view 업데이트 - 자동 호출 제거
                # self.update_crack_view()

            # GUI 업데이트가 완료된 후 시간 측정
            QTimer.singleShot(1, check_gui_update)

        else: # "Stop Process" 눌렀을 때
            self.btn_toggle_yolo.setText("Start Process")
            self.pause_display = False
            print("[PROCESS_STOP] Display unpaused. Clearing detections and restoring view.")

            self.crack_analysis_results = []
            self.global_path_mask = None
            self.global_crack_mask = None
            self.annotated_roi_bgra = None

            # final_decision 초기화
            self.update_final_decision()

            # crack_view 지우기
            if hasattr(self, 'crack_view'):
                self.crack_view.clear()
                print("[PROCESS_STOP] Crack view cleared.")

            # 화면 복원 로직
            base_bgr_for_restoration = None
            with self.frame_lock:
                if hasattr(self, 'processed_roi_bgr') and self.processed_roi_bgr is not None:
                    base_bgr_for_restoration = self.processed_roi_bgr.copy()

            if base_bgr_for_restoration is not None:
                restored_clean_pixmap = self._convert_numpy_to_pixmap(base_bgr_for_restoration)
                if not restored_clean_pixmap.isNull():
                    self.current_pixmap = restored_clean_pixmap
                    if hasattr(self, 'latest_frame'):
                        with self.frame_lock:
                            self.latest_frame = base_bgr_for_restoration.copy()
                    self.process_and_display_frame(self.current_pixmap)

            if hasattr(self, 'info_Carrier') and hasattr(self, 'Information'):
                info = Information(self.info_Carrier)
                info.update_text("Analysis Stopped." if hasattr(self, 'processed_roi_bgr') and self.processed_roi_bgr is not None else "Ready")

    def extract_crops(self, image, object_predictions):
        crops = []
        for obj in object_predictions:
            x1, y1, x2, y2 = map(int, [obj.bbox.minx, obj.bbox.miny, obj.bbox.maxx, obj.bbox.maxy])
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
#        self.btn_Prev.hide()
#        self.btn_Next.hide()
        if hasattr(self, "btn_Prev"): self.btn_Prev.hide()
        if hasattr(self, "btn_Next"): self.btn_Next.hide()
        self.image_mode = False
        self.update_display()



    # YOLO 동작 시 정지 이미지 보여주기 위해
    def view_carrier_image(self):
        print("View carrier...")
        #self.btn_Prev.show()
        #self.btn_Next.show()
        if hasattr(self, "btn_Prev"): self.btn_Prev.show()
        if hasattr(self, "btn_Next"): self.btn_Next.show()
        self.image_mode = True
        if not os.path.exists(self.image_folder):
            self.image_files = []
        else:
            self.image_files = [
                f for f in os.listdir(self.image_folder)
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


    def view_carrier_image(self):
        print("View carrier...")
        if hasattr(self, "btn_Prev"): self.btn_Prev.show()
        if hasattr(self, "btn_Next"): self.btn_Next.show()
        self.image_mode = True

        # 지정 폴더 스캔
        self.image_files = self._scan_images_in_folder(self.image_folder)
        if not self.image_files:
            self.current_image_index = -1
            self.camera_view.clear()
            self.camera_view.setText(f"No images in\n{self.image_folder}")
            return

        # 테스트 파일 우선 선택
        self.prefer_test_filename = "NAI120250724175301966.jpg"
        if self.prefer_test_filename in self.image_files:
            self.current_image_index = self.image_files.index(self.prefer_test_filename)
            print(f"[IMG] Select test image: {self.prefer_test_filename}")
        else:
            self.current_image_index = 0
            print(f"[IMG] Select first image: {self.image_files[0]}")

        self.zoom_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        if hasattr(self, 'slider_zoom') and self.slider_zoom:
            self.slider_zoom.setValue(100)

        self.display_current_image()

    def display_current_image(self):
        if not self.image_files:
            self.current_pixmap = QPixmap()
            if hasattr(self, 'camera_view'):
                self.camera_view.setText(f"No images in\n{self.image_folder}")
            return

        if not (0 <= self.current_image_index < len(self.image_files)):
            print("[IMG] Index OOB. Reset to 0.")
            self.current_image_index = 0

        image_path = os.path.join(self.image_folder, self.image_files[self.current_image_index])
        if not os.path.isfile(image_path):
            print(f"[IMG] Missing file: {image_path}")
            self.camera_view.setText(f"Missing file:\n{image_path}")
            return

        loaded_original_pixmap = QPixmap(image_path)
        if loaded_original_pixmap.isNull():
            print(f"DISPLAY_CURRENT_IMAGE: Failed to load image: {image_path}")
            if hasattr(self, 'camera_view'):
                self.camera_view.setText(f"Load error:\n{image_path}")
            return

        # QPixmap -> RGB NumPy -> BGR NumPy
        original_numpy_rgb = self.convert_pixmap_to_array(loaded_original_pixmap)
        if original_numpy_rgb is None:
            print("DISPLAY_CURRENT_IMAGE: Failed to convert loaded QPixmap to NumPy array.")
            self.current_pixmap = loaded_original_pixmap
            with self.frame_lock:
                self.cached_bgr_clean = None
                self.processed_roi_bgr = None
            if hasattr(self, 'zoom_manager') and self.zoom_manager:
                self.zoom_manager.update_pixmap(self.current_pixmap)
            self.reset_all_view_transformations()
            return

        original_numpy_bgr = cv2.cvtColor(original_numpy_rgb, cv2.COLOR_RGB2BGR)

        # 이미지 모드일 땐 ROI를 중앙/최대 반지름으로 자동 맞춤
        if self.image_mode:
            self._auto_fit_roi_for_image(original_numpy_bgr)

        with self.frame_lock:
            self.cached_bgr_clean = original_numpy_bgr
            processed_roi_bgr = self._create_cropped_roi_with_circular_mask(original_numpy_bgr)
            self.processed_roi_bgr = processed_roi_bgr if processed_roi_bgr is not None else original_numpy_bgr
            self.latest_frame = self.processed_roi_bgr

        self.current_pixmap = self._convert_numpy_to_pixmap(self.processed_roi_bgr)
        if self.current_pixmap.isNull():
            print("DISPLAY_CURRENT_IMAGE: Fallback due to QPixmap conversion error.")
            temp_clean_pixmap = self._convert_numpy_to_pixmap(original_numpy_bgr)
            self.current_pixmap = temp_clean_pixmap if not temp_clean_pixmap.isNull() else loaded_original_pixmap

        print("DISPLAY_CURRENT_IMAGE: current_pixmap is now 'Cropped & Masked ROI'. Applying 'Fit to this ROI'.")
        if hasattr(self, 'zoom_manager') and self.zoom_manager:
            self.zoom_manager.update_pixmap(self.current_pixmap)
        self.reset_all_view_transformations()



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
            pixmap = pixmap.scaled(label_width, label_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        cropped_pixmap = self.crop_image(pixmap)

        self.camera_view.setPixmap(cropped_pixmap)
        self.camera_view.repaint()

    def convert_pixmap_to_array(self, pixmap):
        try:
            # QImage를 RGBA8888로 변환 (행 패딩이 있어도 bytesPerLine로 처리)
            img = pixmap.toImage().convertToFormat(QImage.Format_RGBA8888)
            w, h = img.width(), img.height()
            bpl = img.bytesPerLine()  # 행당 바이트(패딩 포함)
            ptr = img.bits()
            ptr.setsize(img.byteCount())  # 전체 버퍼 크기

            # (h, bpl)로 먼저 펼친 뒤, 4채널 기준으로 슬라이스
            arr = np.frombuffer(ptr, np.uint8).reshape(h, bpl)
            arr = arr[:, :w * 4]                 # 패딩 제거
            arr = arr.reshape(h, w, 4)           # RGBA

            # 최종적으로 3채널 RGB로 변환
            rgb = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
            return rgb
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
        scaled_image = original_pixmap.scaled(scaled_width, scaled_height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        return scaled_image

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
            print(f"[CROP_IMAGE_RV] Error - Invalid crop_view_wh W={crop_view_w}, H={crop_view_h}. 반환.")
            return QPixmap() # 이 return은 if 블록 안에 올바르게 위치합니다.

        # final_crop_rect 변수를 try 블록 바깥에서 None 또는 기본값으로 초기화
        final_crop_rect = None
        try:
            crop_x_int = int(crop_sx)
            crop_y_int = int(crop_sy)
            crop_view_w_int = int(crop_view_w)
            crop_view_h_int = int(crop_view_h)

            # QRect를 사용하기 위해 from PyQt5.QtCore import QRect 가 파일 상단에 있어야 합니다.
            final_crop_rect = QRect(crop_x_int, crop_y_int, crop_view_w_int, crop_view_h_int)
            self.last_displayed_crop_rect_on_scaled_image = final_crop_rect
        # --- 여기까지 ---
            # print(f"[CROP_IMAGE_RV] Attempting copy with QRect: {final_crop_rect}")

            # 유효성 검사
            if not (0 <= final_crop_rect.x() and \
                (final_crop_rect.x() + final_crop_rect.width()) <= scaled_w + 0.5 and \
                0 <= final_crop_rect.y() and \
                (final_crop_rect.y() + final_crop_rect.height()) <= scaled_h + 0.5):
                print(f"[CROP_IMAGE_RV] Error: Crop rectangle out of bounds. CropRect: {final_crop_rect}. ScaledSize: ({scaled_w},{scaled_h}).")
                return QPixmap()

            return scaled_full_image.copy(final_crop_rect) # 정상적인 경우의 return
        except AttributeError as e_attr:
            print(f"[CROP_IMAGE_RV] AttributeError (likely QRect): {e_attr}. CropRect attempt: {final_crop_rect}")
            return QPixmap()
        except Exception as e_copy:
            rect_info_str = str(final_crop_rect) if final_crop_rect else "Not defined"
            print(f"[CROP_IMAGE_RV] Exception during copy: {e_copy}. CropRect: {rect_info_str}")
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
                if hasattr(self, 'current_box_info') and self.current_box_info and index < len(self.current_box_info):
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

                scaled_pixmap = pixmap.scaled(target_width, target_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)

                # 3. 텍스트 정보 준비
                text_info = None
                if hasattr(self, 'current_box_info') and self.current_box_info and index < len(self.current_box_info):
                    box_info = self.current_box_info[index]
                    text_info = {
                        "length_mm": box_info.get("length_mm"),
                        "crack_id": box_info.get("crack_id"),
                        "color": box_info.get("color", "green")
                    }

                # 4. 도화지에 이미지와 텍스트를 그리기
                final_pixmap = self._draw_on_canvas(canvas, scaled_pixmap, text_info)

                self.crack_view.setPixmap(final_pixmap)
                self.crack_view.setAlignment(Qt.AlignCenter)

    def _draw_on_canvas(self, canvas, image_pixmap, text_info=None):
        """검은색 도화지에 이미지와 텍스트를 그리는 메서드"""
        if canvas.isNull():
            return canvas

        # 색상 매핑
        color_map = {
            "red": (255, 0, 0),      # 빨간색 (RGB)
            "green": (0, 255, 0),    # 밝은 연두색 (RGB) - Light Green
            "blue": (0, 0, 255),     # 파란색 (RGB)
            "yellow": (255, 255, 0), # 노란색 (RGB)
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
            if hasattr(self, 'ftp_handler') and self.ftp_handler:
                self.ftp_handler.disconnect()

            # Snowflake 연결 해제
            if hasattr(self, 'snowflake_handler') and self.snowflake_handler:
                self.snowflake_handler.disconnect()

            # 기존 정리 작업
            if hasattr(self, 'camera_thread'):
                self.camera_thread.stop()
                self.camera_thread.wait()
            if hasattr(self, 'tcp_server'):
                self.tcp_server.stop_server()
            if hasattr(self, 'yolo_thread') and self.yolo_thread.is_alive():
                print("Waiting for YOLO thread to finish...")
                self.yolo_thread.join(timeout=2.0)
                if self.yolo_thread.is_alive():
                    print("Warning: YOLO thread did not finish within timeout.")
            super().closeEvent(event)

    def reset_all_view_transformations(self):
        print("[MAIN_APP_RESET] Resetting view to 'Fit Square ROI to Window (Keep AspectRatio, Padded)'.")

        fit_zoom = self._calculate_fit_roi_bbox_zoom_factor()
        self.zoom_factor = fit_zoom

        self.offset_x = 0
        self.offset_y = 0


        if hasattr(self, 'zoom_manager') and self.zoom_manager:
            self.zoom_manager.update_slider_minimum(fit_zoom)
            self.zoom_manager.set_current_zoom_factor_externally(self.zoom_factor)

        self.update_view()

    def _calculate_fit_roi_bbox_zoom_factor(self): # 입력 self.current_pixmap은 이미 정사각형 ROI라고 가정
        if not hasattr(self, 'current_pixmap') or self.current_pixmap.isNull():
            print("[FIT_ZOOM_CALC] current_pixmap (cropped square ROI) is null. Returning 1.0.")
            return 1.0

        # current_pixmap은 이미 정사각형 ROI의 QPixmap 버전
        content_w = self.current_pixmap.width()
        content_h = self.current_pixmap.height() # content_w와 content_h는 거의 같거나, ROI 정의에 따름

        if content_w <= 0 or content_h <= 0:
            print(f"[FIT_ZOOM_CALC] Invalid current_pixmap (cropped square ROI) dimensions: {content_w}x{content_h}. Returning 1.0.")
            return 1.0

        if not hasattr(self, 'camera_view') or self.camera_view.width() <= 0 or self.camera_view.height() <= 0:
            print("[FIT_ZOOM_CALC] Camera view size invalid. Returning 1.0.")
            return 1.0

        view_w = self.camera_view.width()
        view_h = self.camera_view.height()

        if view_w <=0 or view_h <=0:
            print("[FIT_ZOOM_CALC] Viewport dimensions are zero or negative. Returning 1.0.")
            return 1.0

        ratio_w = view_w / content_w
        ratio_h = view_h / content_h
        perfect_fit_zoom_factor = min(ratio_w, ratio_h)

        padding_factor_to_apply = self.fit_view_padding_factor if hasattr(self, 'fit_view_padding_factor') else 1.0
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
        if hasattr(self, 'crack_view'):
            self.crack_view.clear()
        return



    def update_final_decision(self):
        """최장 균열 길이를 final_decision 라벨에 표시"""
        if not hasattr(self, 'final_decision'):
            print("final_decision 라벨을 찾을 수 없습니다.")
            return

        if not self.crack_analysis_results:
            self.final_decision.setText("")
            self.final_decision.setStyleSheet("")
            return

        # 최장 균열 길이 찾기
        max_length = 0.0
        for crack in self.crack_analysis_results:
            length_mm = crack.get("length_mm", 0)
            if length_mm > max_length:
                max_length = length_mm

        # mm에서 정수로 반올림
        rounded_mm = round(max_length)
        # cm로 변환 (소수 첫째 자리까지)
        max_length_cm = rounded_mm / 10.0
        display_text = f"{max_length_cm:.1f}cm"

        # 색상: (반올림된 mm / 10) >= 5.0이면 빨간색, 미만이면 연두색(기존 색상)
        if max_length_cm >= 5.0:
            self.final_decision.setText(display_text)
            self.final_decision.setStyleSheet("""
                QLabel {
                    background-color: rgba(0, 0, 0, 150);
                    color: red;
                    font-weight: bold;
                    font-size: 24pt;
                    padding: 5px;
                    border-radius: 4px;
                }
            """)
        else:
            self.final_decision.setText(display_text)
            self.final_decision.setStyleSheet("""
                QLabel {
                    background-color: rgba(0, 0, 0, 150);
                    color: #00FF00;
                    font-weight: bold;
                    font-size: 24pt;
                    padding: 5px;
                    border-radius: 4px;
                }
            """)

        # prev_table 업데이트는 OCR 결과창 OK 버튼 클릭 시에만 수행
        # if max_length > 0:
        #     self.update_prev_table(max_length)

    def update_prev_table(self, max_crack_length):
        # prev_table에 새로운 측정 결과를 추가 (최신순으로 1열부터)
        if not hasattr(self, 'prev_table'):
            print("prev_table을 찾을 수 없습니다.")
            return

        # 현재 시간 가져오기
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # dialog_ocr_text_edit_2에서 사용자가 수정한 시리얼 넘버 가져오기
        serial_number = 'N/A'
        if hasattr(self, 'dialog_ocr_text_edit_2'):
            text = self.dialog_ocr_text_edit_2.toPlainText().strip()
            if text:
                serial_number = text

        # ID를 N-1, N-2형식으로 설정
        id_value = f"N-{self.id_counter}"
        # 테이블에 새 행 추가 (맨 위에 - 최신순)
        self.prev_table.insertRow(0)

        # 각 컬럼에 데이터 설정
        max_crack_length_cm = max_crack_length / 10
        items = [
            id_value,                    # ID
            current_time,                # Report_datetime
            serial_number,               # Serial_number
            PROCESS_NUMBER,              # Process_number
            f"{max_crack_length_cm:0.1f}"    # Longest_crack(cm)
        ]

        # 새로 추가된 첫 행(최신)에 데이터 및 스타일 적용
        for col, text in enumerate(items):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            item.setBackground(QColor(255, 200, 0))  # 주황색
            self.prev_table.setItem(0, col, item)

        # 기존 행들의 스타일 재설정 (첫 번째 행 제외)
        for row in range(1, self.prev_table.rowCount()):
            for col in range(self.prev_table.columnCount()):
                item = self.prev_table.item(row, col)
                if item:
                    font = item.font()
                    font.setBold(False)
                    item.setFont(font)
                    item.setBackground(QColor(255, 255, 255))  # 흰색

        # 테이블이 100행을 초과하면 맨 아래 행 삭제
        if self.prev_table.rowCount() > 100:
            self.prev_table.removeRow(100)

        # 행 번호를 내림차순으로 표시 (최신이 큰 번호)
        total_rows = self.prev_table.rowCount()
        for row in range(total_rows):
            row_number = total_rows - row  # 맨 위(최신)부터 큰 번호
            self.prev_table.setVerticalHeaderItem(row, QTableWidgetItem(str(row_number)))

        # ID 카운터 증가
        self.id_counter += 1
        print(f"prev_table 업데이트 완료 - ID:{id_value}, 최장 균열 길이:{max_crack_length_cm:.1f}cm")

def _convert_numpy_to_pixmap(self, image_numpy):
    """
    NumPy(OpenCV) → QPixmap 변환
    - 3채널(BGR): BGR→RGB 변환 후 QImage 생성
    - 4채널(BGRA): BGRA→RGBA 변환 후 QImage 생성
    """
    try:
        if image_numpy is None:
            return QPixmap()

        if image_numpy.ndim != 3:
            # 1채널/이상한 포맷 방지
            return QPixmap()

        h, w, c = image_numpy.shape

        # 메모리 연속성 보장
        if not image_numpy.flags['C_CONTIGUOUS']:
            image_numpy = np.ascontiguousarray(image_numpy)

        if c == 4:
            # OpenCV는 BGRA → QImage는 RGBA
            rgba = cv2.cvtColor(image_numpy, cv2.COLOR_BGRA2RGBA)
            q_image = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)

        elif c == 3:
            # OpenCV는 BGR → QImage는 RGB
            rgb = cv2.cvtColor(image_numpy, cv2.COLOR_BGR2RGB)
            if not rgb.flags['C_CONTIGUOUS']:
                rgb = np.ascontiguousarray(rgb)
            q_image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)

        else:
            # 지원하지 않는 채널수
            return QPixmap()

        if q_image.isNull():
            print("_convert_numpy_to_pixmap: QImage creation failed.")
            return QPixmap()

        return QPixmap.fromImage(q_image)

    except Exception as e:
        print(f"_convert_numpy_to_pixmap: Exception: {e}")
        return QPixmap()

    def handle_close_button_click(self):
        print("Close button 클릭됨 - TROCR 결과 컨테이너 숨김 처리")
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
        """백그라운드에서 Snowflake와 FTP 전송을 병렬로 실행"""
        try:
            # 공통 ID 생성 (Snowflake와 FTP에서 동일한 ID 사용)
            timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]  # 밀리초까지
            common_id = f"{DEVICE_NUM}{timestamp}"
            print(f"공통 ID 생성: {common_id}")

            # Snowflake 데이터 전송 (공통 ID 사용)
            print("Snowflake 데이터 전송 시작...")
            snowflake_success = self._send_data_to_snowflake_with_common_id(common_id)
            if snowflake_success:
                print("Snowflake 데이터 전송 성공")
            else:
                print("Snowflake 데이터 전송 실패")

            # FTP 이미지 전송 (공통 ID 사용)
            print("FTP 이미지 전송 시작...")
            ftp_success = self._send_image_to_ftp_with_common_id(common_id)
            if ftp_success:
                print("FTP 이미지 전송 성공")
            else:
                print("FTP 이미지 전송 실패")

        except Exception as e:
            print(f"서버 전송 중 오류: {e}")
        finally:
            # 전송 완료 후 상태를 False로 설정 (다음 요청 처리 가능)
            self.server_transmission_in_progress = False
            print("서버 전송 완료 - 새로운 요청 처리 가능")

            # 큐에 남은 요청이 있으면 다음 요청 처리
            if self.server_transmission_queue:
                print(f"큐에 {len(self.server_transmission_queue)}개 요청이 남아있습니다. 다음 요청 처리...")
                self._process_next_request()

    def _process_next_request(self):
        """큐에서 다음 요청을 처리"""
        if not self.server_transmission_queue:
            return

        # 큐에서 첫 번째 요청 가져오기
        request = self.server_transmission_queue.pop(0)
        print(f"큐에서 요청 처리 시작. 남은 요청: {len(self.server_transmission_queue)}개")

        # 전송 상태를 True로 설정
        self.server_transmission_in_progress = True

        # 백그라운드에서 전송 실행
        server_thread = threading.Thread(
            target=self._send_data_to_servers_async
        )
        server_thread.daemon = True
        server_thread.start()

    def _send_data_to_snowflake_with_common_id(self, common_id: str):
        """공통 ID를 사용하여 Snowflake에 크랙 데이터 전송"""
        if not self.snowflake_handler:
            print("Snowflake handler가 초기화되지 않았습니다.")
            return False

        try:
            # Snowflake 연결
            if not self.snowflake_handler.connect():
                print("Snowflake 연결에 실패했습니다.")
                return False

            # 사용자가 수정한 OCR 결과 가져오기 (CARRIER_ID용)
            user_modified_ocr_text = ''
            if hasattr(self, 'dialog_ocr_text_edit_2'):
                user_modified_ocr_text = self.dialog_ocr_text_edit_2.toPlainText().strip()

            # 서버에 전송할 CARRIER_ID (모든 알파벳 제거, N-숫자-숫자-숫자 형식으로 정규화)
            carrier_id = 'N/A'
            if user_modified_ocr_text:
                import re
                # N으로 시작하는지 확인
                if user_modified_ocr_text.upper().startswith('N'):
                    # N 이후 부분에서 모든 알파벳 제거, 숫자와 하이픈만 유지
                    cleaned_text = 'N' + re.sub(r'[A-Z]', '', user_modified_ocr_text[1:])
                    # 연속된 하이픈을 하나로 통합
                    cleaned_text = re.sub(r'-+', '-', cleaned_text)
                    # 시작과 끝의 하이픈 제거
                    cleaned_text = cleaned_text.strip('-')
                    # N-숫자-숫자-숫자 형식으로 분할
                    parts = cleaned_text.split('-')
                    if len(parts) >= 4:
                        # N-YYYY-MM-NNN 형식으로 구성
                        carrier_id = f"N-{parts[1][:4]}-{parts[2][:2]}-{parts[3][:3]}"
                    else:
                        carrier_id = cleaned_text
                else:
                    # N으로 시작하지 않으면 N-숫자-숫자-숫자 형식으로 강제 변환
                    numbers_only = re.sub(r'[^0-9]', '', user_modified_ocr_text)
                    if len(numbers_only) >= 9:
                        carrier_id = f"N-{numbers_only[:4]}-{numbers_only[4:6]}-{numbers_only[6:9]}"
                    else:
                        carrier_id = f"N-{numbers_only}"

            # TrOCR 모델 원본 결과에서 B/T 추출 (좌표 변환 판단용)
            bt_detected = None
            if hasattr(self, 'last_ocr_result') and self.last_ocr_result:
                original_trocr_result = self.last_ocr_result
                if '-B-' in original_trocr_result:
                    bt_detected = 'B'
                elif '-T-' in original_trocr_result:
                    bt_detected = 'T'
                print(f"TrOCR 원본 결과: {original_trocr_result}, B/T 검출: {bt_detected}")

            # 이미지 선택 방식 확인 (OCR에서 어떤 이미지가 선택되었는지)
            # is_first_image_selected 변수가 OCR 과정에서 설정되어야 함
            is_first_image_selected = getattr(self, 'is_first_image_selected', True)  # 기본값 True

            # 좌표 변환 여부 결정
            need_mirror = False
            if bt_detected:
                if (is_first_image_selected and bt_detected == 'B') or \
                   (not is_first_image_selected and bt_detected == 'T'):
                    need_mirror = True
                    print(f"좌표 거울상 변환 적용: 이미지{'1' if is_first_image_selected else '2'} + {bt_detected} 검출")

            # 현재 시간 (밀리초 제거)
            current_time = datetime.datetime.now().replace(microsecond=0)

            # Report 데이터 생성
            report_data = ReportData(
                carrier_id=carrier_id,
                process_number=PROCESS_NUMBER,
                device_num=DEVICE_NUM,
                report_datetime=current_time
            )

            # 이미지 크기 (좌우대칭 변환용)
            image_width = 2830

            # Crack 데이터 변환
            cracks = []
            if hasattr(self, 'crack_analysis_results') and self.crack_analysis_results:
                for i, crack in enumerate(self.crack_analysis_results):
                    x1, y1, x2, y2 = crack['bbox']
                    length_mm = crack['length_mm']

                    # 좌표 변환 적용
                    if need_mirror:
                        x1 = image_width - x1
                        x2 = image_width - x2
                        # x1, x2 순서가 바뀔 수 있으므로 정렬
                        x1, x2 = min(x1, x2), max(x1, x2)

                    crack_data = CrackData(
                        box_id=f"ID{i+1}",
                        box_x1=float(x1),
                        box_y1=float(y1),
                        box_x2=float(x2),
                        box_y2=float(y2),
                        length=float(length_mm)
                    )
                    cracks.append(crack_data)

            # Polygon 데이터 변환 (global_crack_mask에서 추출 - 모든 크랙 영역)
            polygons = []
            if hasattr(self, 'global_crack_mask') and self.global_crack_mask is not None:
                # global_crack_mask는 모든 크랙의 전체 영역이 포함된 것
                crack_coords = np.where(self.global_crack_mask > 0)
                for y, x in zip(crack_coords[0], crack_coords[1]):
                    # 좌표 변환 적용
                    if need_mirror:
                        x = image_width - x

                    polygon_data = PolygonData(
                        poly_x=float(x),
                        poly_y=float(y)
                    )
                    polygons.append(polygon_data)

            # Snowflake에 데이터 삽입 (공통 ID 사용)
            success = self.snowflake_handler.insert_all_data_with_id(
                report_data=report_data,
                cracks=cracks,
                polygons=polygons,
                common_id=common_id
            )

            if success:
                print(f"Snowflake 데이터 삽입 성공: {len(cracks)}개 크랙, {len(polygons)}개 폴리곤 좌표")
                if need_mirror:
                    print("좌표 거울상 변환이 적용되었습니다.")
            else:
                print("Snowflake 데이터 삽입 실패")

            # 연결 해제
            self.snowflake_handler.disconnect()

            return success

        except Exception as e:
            print(f"Snowflake 데이터 전송 중 오류: {e}")
            if self.snowflake_handler:
                self.snowflake_handler.disconnect()
            return False

    def _send_image_to_ftp_with_common_id(self, common_id: str):
        """공통 ID를 사용하여 FTP 이미지 전송"""
        try:
            if not self.ftp_handler:
                print("FTP handler가 초기화되지 않았습니다.")
                return False

            # processed_roi_bgr (YOLO 입력 원본 이미지) 확인
            if not hasattr(self, "processed_roi_bgr") or self.processed_roi_bgr is None:
                print("YOLO 입력 원본 이미지를 가져올 수 없습니다.")
                return False

            # YOLO 입력 원본 이미지를 QPixmap으로 변환
            original_pixmap = self._convert_numpy_to_pixmap(self.processed_roi_bgr)

            # 이미지 좌우대칭 (필요한 경우) - Snowflake와 동일한 로직 사용
            need_mirror = False
            bt_detected = None
            if hasattr(self, 'last_ocr_result') and self.last_ocr_result:
                original_trocr_result = self.last_ocr_result
                if '-B-' in original_trocr_result:
                    bt_detected = 'B'
                elif '-T-' in original_trocr_result:
                    bt_detected = 'T'

            is_first_image_selected = getattr(self, 'is_first_image_selected', True)
            if bt_detected:
                if (is_first_image_selected and bt_detected == 'B') or \
                   (not is_first_image_selected and bt_detected == 'T'):
                    need_mirror = True

            pixmap_to_send = original_pixmap
            if need_mirror:
                # QPixmap을 QImage로 변환하여 좌우대칭
                image = pixmap_to_send.toImage()
                mirrored_image = image.mirrored(True, False)  # 좌우대칭
                pixmap_to_send = QPixmap.fromImage(mirrored_image)
                print("이미지 좌우대칭 적용됨")

            # FTP 업로드 (공통 ID 사용)
            success = self.ftp_handler.upload_pixmap(
                pixmap=pixmap_to_send,
                report_id=common_id
            )

            if success:
                print(f"FTP 이미지 전송 성공: {common_id}")
                if need_mirror:
                    print("좌우대칭 변환이 적용되었습니다.")
            else:
                print("FTP 이미지 전송 실패")

            return success

        except Exception as e:
            print(f"FTP 이미지 전송 중 오류: {e}")
            return False








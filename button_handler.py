import cv2
import datetime
import os
# button_handler.py

class ButtonHandler:
    def __init__(self, app):
        self.app = app  # MainApp 인스턴스를 참조

    def prev_image(self):
        if not self.app.image_files:
            return
        self.app.current_image_index = (self.app.current_image_index - 1) % len(self.app.image_files)
        self.app.zoom_manager.reset_zoom()
        self.app.display_current_image()

    def next_image(self):
        if not self.app.image_files:
            return
        self.app.current_image_index = (self.app.current_image_index + 1) % len(self.app.image_files)
        self.app.zoom_manager.reset_zoom()
        self.app.display_current_image()

    def detect_crack(self):
        print("Crack pressed!")
        # 향후 detect_crack(self.app) 등의 함수로 확장 가능

    def label_data(self):
        print("label pressed!")
        # 향후 label_data(self.app) 연결 가능

    def load_previous_data(self):
        print("prev pressed!")
        # 향후 load_previous_data(self.app) 연결 가능

    def capture_image(self):
        """현재 화면의 프레임을 저장"""
        # 저장 경로 설정
        save_dir = "./captured_images"
        os.makedirs(save_dir, exist_ok=True)

        # 캡처 이미지 파일명 (예: capture_20250512_153000.jpg)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"capture_{timestamp}.jpg"
        save_path = os.path.join(save_dir, filename)

        if hasattr(self.app, "current_pixmap") and self.app.current_pixmap:
            self.app.current_pixmap.save(save_path, "JPG")
            print(f"이미지 캡처 완료: {save_path}")
        else:
            print("캡처할 이미지가 없습니다.")

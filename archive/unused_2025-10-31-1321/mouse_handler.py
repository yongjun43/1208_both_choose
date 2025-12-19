# mouse_handler.py

from PyQt5.QtCore import QObject, Qt, QEvent, QRect # QRect를 사용하므로 import (또는 PyQt5.QtGui.QRect)
import numpy as np # np.round 등을 사용하기 위해 추가 (만약 필요하다면)
import cv2

class MouseHandler(QObject):
    def __init__(self, parent, update_callback):
        super().__init__()
        self.parent = parent # MainApp 인스턴스
        self.update_callback = update_callback
        self.dragging = False
        self.last_x = 0
        self.last_y = 0

    def eventFilter(self, obj, event):
        if obj == self.parent.camera_view:
            if event.type() == QEvent.MouseButtonPress:
                if event.button() == Qt.LeftButton:
                    # yolo_enabled 및 pause_display 상태일 때만 박스 클릭 확인
                    # (사용자님의 기존 조건 유지)
                    if hasattr(self.parent, 'yolo_enabled') and self.parent.yolo_enabled and \
                       hasattr(self.parent, 'pause_display') and self.parent.pause_display:
                        
                        view_x = event.pos().x() 
                        view_y = event.pos().y()
                        
                        # print(f"[MOUSE_HANDLER] Left click at ({view_x}, {view_y}) while display paused. Checking box.")
                        if self.check_click_on_box(view_x, view_y): # check_click_on_box 내부에서 좌표 변환
                            # print("[MOUSE_HANDLER] Click was on a detected box. Event handled.")
                            return True # 이벤트 처리 완료, 드래그 시작 안 함
                    
                    # 일반 패닝 시작
                    # print(f"[MOUSE_HANDLER] Starting drag. Paused: {self.parent.pause_display if hasattr(self.parent, 'pause_display') else 'N/A'}")
                    self.dragging = True
                    self.last_x = event.x()
                    self.last_y = event.y()
                    if hasattr(self.parent, 'setCursor'): self.parent.setCursor(Qt.ClosedHandCursor)
                    return True
                
                elif event.button() == Qt.RightButton:
                    if hasattr(self.parent, 'reset_all_view_transformations'):
                        self.parent.reset_all_view_transformations()
                    return True
            
            elif event.type() == QEvent.MouseButtonRelease:
                if event.button() == Qt.LeftButton:
                    if self.dragging: # 드래그 중이었을 때만
                        self.dragging = False
                        if hasattr(self.parent, 'setCursor'): self.parent.setCursor(Qt.ArrowCursor)
                        return True
            
            elif event.type() == QEvent.MouseMove:
                if self.dragging: # 패닝은 항상 가능
                    dx = event.x() - self.last_x
                    dy = event.y() - self.last_y
                    
                    # MainApp의 offset 직접 변경
                    self.parent.offset_x -= dx
                    self.parent.offset_y -= dy
                    
                    self.last_x = event.x()
                    self.last_y = event.y()
                    self.update_callback() 
                    return True
            
            elif event.type() == QEvent.Wheel: # 휠 줌은 항상 가능
                if hasattr(self.parent, 'zoom_factor') and \
                   hasattr(self.parent, '_calculate_fit_roi_bbox_zoom_factor') and \
                   hasattr(self.parent, 'zoom_manager') and self.parent.zoom_manager and \
                   hasattr(self.parent.zoom_manager, 'slider_zoom'): # slider_zoom 존재 확인

                    current_zoom_mainapp = self.parent.zoom_factor
                    delta = event.angleDelta().y()
                    zoom_step = 0.1 

                    new_zoom_calculated = current_zoom_mainapp + zoom_step if delta > 0 else current_zoom_mainapp - zoom_step
                    
                    min_zoom_allowed = self.parent._calculate_fit_roi_bbox_zoom_factor()
                    
                    max_zoom_absolute_limit = 5.0 
                    max_zoom_absolute_limit = self.parent.zoom_manager.slider_zoom.maximum() / 100.0

                    final_new_zoom = max(min_zoom_allowed, min(max_zoom_absolute_limit, new_zoom_calculated))
                    
                    if abs(final_new_zoom - current_zoom_mainapp) > 1e-5: 
                        target_slider_val = int(final_new_zoom * 100)
                        # 슬라이더 값 설정 전후로 blockSignals는 필요에 따라 추가/제거
                        self.parent.zoom_manager.slider_zoom.setValue(target_slider_val)
                    return True # Wheel 이벤트 처리됨
                else:
                    # 필요한 속성이 없어도 이벤트를 소비하여 상위로 전달되지 않게 할 수 있음
                    # print("[MouseHandler] Wheel event skipped due to missing attributes in parent.")
                    return True 
        return super().eventFilter(obj, event)

    def check_click_on_box(self, view_x, view_y):
        # --- 좌표 변환 및 속성 확인 로직 (사용자님 코드 그대로 유지) ---
        required_attrs = ['processed_roi_bgr', 'crack_analysis_results', 'zoom_factor', 
                        'last_displayed_crop_rect_on_scaled_image', 'camera_view']
        for attr in required_attrs:
            if not hasattr(self.parent, attr): return False
            attr_value = getattr(self.parent, attr)
            if attr in ['processed_roi_bgr', 'crack_analysis_results'] and attr_value is None: return False
            if attr == 'last_displayed_crop_rect_on_scaled_image' and (attr_value is None or not isinstance(attr_value, QRect)): return False
        
        base_image_for_cropping_np = self.parent.processed_roi_bgr
        if not self.parent.crack_analysis_results: return False
        current_zoom = self.parent.zoom_factor
        last_crop_qrect = self.parent.last_displayed_crop_rect_on_scaled_image
        if last_crop_qrect.isNull() or last_crop_qrect.width() <= 0 or last_crop_qrect.height() <= 0: return False
        displayed_pixmap_w = last_crop_qrect.width(); displayed_pixmap_h = last_crop_qrect.height()
        cv_width = self.parent.camera_view.width(); cv_height = self.parent.camera_view.height()
        margin_x = (cv_width - displayed_pixmap_w) / 2.0; margin_y = (cv_height - displayed_pixmap_h) / 2.0
        click_x_on_displayed_pixmap = view_x - margin_x; click_y_on_displayed_pixmap = view_y - margin_y
        if not (0 <= click_x_on_displayed_pixmap < displayed_pixmap_w and 0 <= click_y_on_displayed_pixmap < displayed_pixmap_h): return False
        crop_start_x_on_scaled_roi = last_crop_qrect.x(); crop_start_y_on_scaled_roi = last_crop_qrect.y()
        x_on_scaled_roi_image = crop_start_x_on_scaled_roi + click_x_on_displayed_pixmap
        y_on_scaled_roi_image = crop_start_y_on_scaled_roi + click_y_on_displayed_pixmap
        if current_zoom == 0: return False
        x_on_base_roi_image = x_on_scaled_roi_image / current_zoom
        y_on_base_roi_image = y_on_scaled_roi_image / current_zoom
        # --- 좌표 변환 로직 끝 ---

        clicked_box_crops_to_display_np = []
        clicked_box_info = []  # 색상 정보를 저장할 리스트
        
        if hasattr(self.parent, 'crack_analysis_results') and self.parent.crack_analysis_results:
            for idx, crack_item in enumerate(self.parent.crack_analysis_results):
                box_coords_tuple = crack_item.get("bbox")
                local_crack_mask_bool = crack_item.get("mask")
                length_mm = crack_item.get("length_mm", 0)  # 균열 길이 가져오기

                if not box_coords_tuple or len(box_coords_tuple) != 4 or local_crack_mask_bool is None:
                    continue

                try:
                    box_x1, box_y1, box_x2, box_y2 = map(float, box_coords_tuple)
                except (ValueError, TypeError):
                    continue
                
                if box_x1 <= x_on_base_roi_image <= box_x2 and \
                   box_y1 <= y_on_base_roi_image <= box_y2:
                    
                    # ▼▼▼ [핵심 수정] 원본 이미지에서 해당 부분만 crop ▼▼▼
                    # processed_roi_bgr (YOLO 입력용 원본 이미지)에서 crop
                    if base_image_for_cropping_np is not None:
                        roi_h_base, roi_w_base = base_image_for_cropping_np.shape[:2]
                        
                        # 바운딩 박스 영역을 정확히 crop (여백 없음)
                        x1_expanded = max(0, int(round(box_x1)))
                        y1_expanded = max(0, int(round(box_y1)))
                        x2_expanded = min(roi_w_base, int(round(box_x2)))
                        y2_expanded = min(roi_h_base, int(round(box_y2)))
                        
                        if x2_expanded > x1_expanded and y2_expanded > y1_expanded:
                            # 확장된 영역 crop (원본 이미지에서)
                            image_to_append = base_image_for_cropping_np[
                                y1_expanded:y2_expanded, 
                                x1_expanded:x2_expanded
                            ].copy()
                            
                            # ▼▼▼ [새로운 기능] 해당 균열의 segmentation mask만 적용 ▼▼▼
                            if local_crack_mask_bool is not None:
                                # crop 영역 내에서의 상대 좌표로 mask 변환
                                mask_x1 = int(round(box_x1)) - x1_expanded
                                mask_y1 = int(round(box_y1)) - y1_expanded
                                mask_x2 = int(round(box_x2)) - x1_expanded
                                mask_y2 = int(round(box_y2)) - y1_expanded
                                
                                # mask 범위 클램핑
                                mask_x1 = max(0, mask_x1)
                                mask_y1 = max(0, mask_y1)
                                mask_x2 = min(image_to_append.shape[1], mask_x2)
                                mask_y2 = min(image_to_append.shape[0], mask_y2)
                                
                                if mask_x2 > mask_x1 and mask_y2 > mask_y1:
                                    # crop된 이미지 크기에 맞게 mask 조정
                                    crop_h, crop_w = image_to_append.shape[:2]
                                    crop_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
                                    
                                    # 원본 mask에서 해당 영역만 추출하여 crop_mask에 복사
                                    mask_h, mask_w = local_crack_mask_bool.shape
                                    mask_start_y = max(0, mask_y1)
                                    mask_start_x = max(0, mask_x1)
                                    mask_end_y = min(mask_h, mask_y2)
                                    mask_end_x = min(mask_w, mask_x2)
                                    
                                    if mask_end_y > mask_start_y and mask_end_x > mask_start_x:
                                        # 원본 mask에서 해당 부분 추출
                                        extracted_mask = local_crack_mask_bool[mask_start_y:mask_end_y, mask_start_x:mask_end_x]
                                        
                                        # crop_mask에 복사할 위치 계산
                                        crop_start_y = max(0, -mask_y1)
                                        crop_start_x = max(0, -mask_x1)
                                        crop_end_y = crop_start_y + extracted_mask.shape[0]
                                        crop_end_x = crop_start_x + extracted_mask.shape[1]
                                        
                                        if crop_end_y <= crop_h and crop_end_x <= crop_w:
                                            crop_mask[crop_start_y:crop_end_y, crop_start_x:crop_end_x] = extracted_mask
                                            
                                            # mask를 dilate하여 더 굵게 만들기 (main_app과 동일)
                                            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
                                            dilated_mask = cv2.dilate(crop_mask, kernel)
                                            
                                            # 균열 길이에 따른 색상 결정
                                            # main_app.py와 동일한 로직 사용
                                            
                                            # BGRA로 변환
                                            image_bgra = cv2.cvtColor(image_to_append, cv2.COLOR_BGR2BGRA)
                                            
                                            # 1. 15mm 초과 균열에만 빨간색 경로 추가 (개별 path_mask 사용) - 먼저 그리기
                                            print(f"[DEBUG] mouse_handler: length_mm={length_mm}, checking if > 15.0")
                                            if length_mm > 15.0:
                                                # 개별 crack의 path_mask 사용 (crack_item은 상위 스코프에서 정의됨)
                                                path_mask = crack_item.get("path_mask")
                                                print(f"[DEBUG] mouse_handler: path_mask exists: {path_mask is not None}")
                                                if path_mask is not None:
                                                    # crop 영역에 해당하는 path_mask 부분만 추출
                                                    path_mask_x1 = int(round(box_x1)) - x1_expanded
                                                    path_mask_y1 = int(round(box_y1)) - y1_expanded
                                                    path_mask_x2 = int(round(box_x2)) - x1_expanded
                                                    path_mask_y2 = int(round(box_y2)) - y1_expanded
                                                    
                                                    # path_mask 범위 클램핑
                                                    path_mask_x1 = max(0, path_mask_x1)
                                                    path_mask_y1 = max(0, path_mask_y1)
                                                    path_mask_x2 = min(image_to_append.shape[1], path_mask_x2)
                                                    path_mask_y2 = min(image_to_append.shape[0], path_mask_y2)
                                                    
                                                    print(f"[DEBUG] mouse_handler: path_mask bounds: x1={path_mask_x1}, y1={path_mask_y1}, x2={path_mask_x2}, y2={path_mask_y2}")
                                                    if path_mask_x2 > path_mask_x1 and path_mask_y2 > path_mask_y1:
                                                        # 개별 path_mask에서 해당 영역 추출
                                                        path_h, path_w = path_mask.shape
                                                        print(f"[DEBUG] mouse_handler: path_mask shape=({path_h}, {path_w})")
                                                        
                                                        # path_mask는 bbox 크기와 동일하므로 전체 영역 사용
                                                        orig_path_x1 = 0
                                                        orig_path_y1 = 0
                                                        orig_path_x2 = path_w
                                                        orig_path_y2 = path_h
                                                        
                                                        print(f"[DEBUG] mouse_handler: orig_path bounds: x1={orig_path_x1}, y1={orig_path_y1}, x2={orig_path_x2}, y2={orig_path_y2}")
                                                        if orig_path_x2 > orig_path_x1 and orig_path_y2 > orig_path_y1:
                                                            # 개별 path_mask에서 해당 부분 추출
                                                            extracted_path_mask = path_mask[orig_path_y1:orig_path_y2, orig_path_x1:orig_path_x2]
                                                            print(f"[DEBUG] mouse_handler: extracted_path_mask shape={extracted_path_mask.shape}, sum={extracted_path_mask.sum()}")
                                                            
                                                            # crop된 이미지 크기에 맞게 path_mask 조정
                                                            crop_path_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
                                                            
                                                            # path_mask를 crop_mask에 복사할 위치 계산
                                                            crop_path_start_y = max(0, -path_mask_y1)
                                                            crop_path_start_x = max(0, -path_mask_x1)
                                                            crop_path_end_y = crop_path_start_y + extracted_path_mask.shape[0]
                                                            crop_path_end_x = crop_path_start_x + extracted_path_mask.shape[1]
                                                            
                                                            if crop_path_end_y <= crop_h and crop_path_end_x <= crop_w:
                                                                crop_path_mask[crop_path_start_y:crop_path_end_y, crop_path_start_x:crop_path_end_x] = extracted_path_mask
                                                                print(f"[DEBUG] mouse_handler: crop_path_mask sum after copy={crop_path_mask.sum()}")
                                                                
                                                                # path_mask를 dilate (더 굵게)
                                                                path_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))  # 5,5에서 7,7로 증가
                                                                dilated_path_mask = cv2.dilate(crop_path_mask, path_kernel)
                                                                
                                                                # 빨간색 경로 적용
                                                                red_mask_color_bgra = (255, 0, 0, 255)  # BGRA: 빨간색
                                                                red_alpha = 0.5
                                                                
                                                                bool_path_mask = dilated_path_mask.astype(bool)
                                                                print(f"[DEBUG] mouse_handler: path_mask pixels: {np.sum(bool_path_mask)}")
                                                                if np.any(bool_path_mask):
                                                                    path_pixels = image_bgra[bool_path_mask]
                                                                    red_color_layer = np.full_like(path_pixels, red_mask_color_bgra)
                                                                    red_blended_pixels = cv2.addWeighted(
                                                                        red_color_layer, red_alpha,
                                                                        path_pixels, 1 - red_alpha,
                                                                        0
                                                                    )
                                                                    image_bgra[bool_path_mask] = red_blended_pixels
                                                                    print(f"[DEBUG] mouse_handler: Red path applied successfully")
                                                                else:
                                                                    print(f"[DEBUG] mouse_handler: No pixels in path_mask")
                                            
                                            # 2. 모든 균열에 연한 회색 적용 (global_crack_mask 사용) - 나중에 그리기
                                            if hasattr(self.parent, 'global_crack_mask') and self.parent.global_crack_mask is not None:
                                                # crop 영역에 해당하는 crack_mask 부분만 추출
                                                crack_mask_x1 = int(round(box_x1)) - x1_expanded
                                                crack_mask_y1 = int(round(box_y1)) - y1_expanded
                                                crack_mask_x2 = int(round(box_x2)) - x1_expanded
                                                crack_mask_y2 = int(round(box_y2)) - y1_expanded
                                                
                                                # crack_mask 범위 클램핑
                                                crack_mask_x1 = max(0, crack_mask_x1)
                                                crack_mask_y1 = max(0, crack_mask_y1)
                                                crack_mask_x2 = min(image_to_append.shape[1], crack_mask_x2)
                                                crack_mask_y2 = min(image_to_append.shape[0], crack_mask_y2)
                                                
                                                if crack_mask_x2 > crack_mask_x1 and crack_mask_y2 > crack_mask_y1:
                                                    # global_crack_mask에서 해당 영역 추출
                                                    global_crack_mask = self.parent.global_crack_mask
                                                    crack_h, crack_w = global_crack_mask.shape
                                                    
                                                    # 원본 좌표에서 crack_mask 영역 계산
                                                    orig_crack_x1 = max(0, int(round(box_x1)))
                                                    orig_crack_y1 = max(0, int(round(box_y1)))
                                                    orig_crack_x2 = min(crack_w, int(round(box_x2)))
                                                    orig_crack_y2 = min(crack_h, int(round(box_y2)))
                                                    
                                                    if orig_crack_x2 > orig_crack_x1 and orig_crack_y2 > orig_crack_y1:
                                                        # global_crack_mask에서 해당 부분 추출
                                                        extracted_crack_mask = global_crack_mask[orig_crack_y1:orig_crack_y2, orig_crack_x1:orig_crack_x2]
                                                        
                                                        # crop된 이미지 크기에 맞게 crack_mask 조정
                                                        crop_crack_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
                                                        
                                                        # crack_mask를 crop_mask에 복사할 위치 계산
                                                        crop_crack_start_y = max(0, -crack_mask_y1)
                                                        crop_crack_start_x = max(0, -crack_mask_x1)
                                                        crop_crack_end_y = crop_crack_start_y + extracted_crack_mask.shape[0]
                                                        crop_crack_end_x = crop_crack_start_x + extracted_crack_mask.shape[1]
                                                        
                                                        if crop_crack_end_y <= crop_h and crop_crack_end_x <= crop_w:
                                                            crop_crack_mask[crop_crack_start_y:crop_crack_end_y, crop_crack_start_x:crop_crack_end_x] = extracted_crack_mask
                                                            
                                                            # crack_mask를 dilate
                                                            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
                                                            dilated_crack_mask = cv2.dilate(crop_crack_mask, kernel)
                                                            
                                                            # 연한 회색 적용
                                                            gray_mask_color_bgra = (120, 120, 120, 255)  # BGRA: 연한 회색
                                                            gray_alpha = 0.5
                                                            
                                                            bool_crack_mask = dilated_crack_mask.astype(bool)
                                                            if np.any(bool_crack_mask):
                                                                crack_pixels = image_bgra[bool_crack_mask]
                                                                gray_color_layer = np.full_like(crack_pixels, gray_mask_color_bgra)
                                                                gray_blended_pixels = cv2.addWeighted(
                                                                    gray_color_layer, gray_alpha,
                                                                    crack_pixels, 1 - gray_alpha,
                                                                    0
                                                                )
                                                                image_bgra[bool_crack_mask] = gray_blended_pixels
                                            

                                            
                                            # BGR로 다시 변환
                                            image_to_append = cv2.cvtColor(image_bgra, cv2.COLOR_BGRA2BGR)
                        else:
                            # 확장이 불가능한 경우 원본 크기로 crop
                            b_x1_clamped = max(0, int(round(box_x1)))
                            b_y1_clamped = max(0, int(round(box_y1)))
                            b_x2_clamped = min(roi_w_base, int(round(box_x2)))
                            b_y2_clamped = min(roi_h_base, int(round(box_y2)))
                            
                            if b_x2_clamped > b_x1_clamped and b_y2_clamped > b_y1_clamped:
                                image_to_append = base_image_for_cropping_np[
                                    b_y1_clamped:b_y2_clamped, 
                                    b_x1_clamped:b_x2_clamped
                                ].copy()
                            else:
                                continue
                    else:
                        # fallback: 원본 이미지가 없는 경우
                        continue
                    # ▲▲▲ [핵심 수정] ▲▲▲
                    
                    clicked_box_crops_to_display_np.append(image_to_append)
                    
                    # 색상 정보 저장 (final_decision과 동일한 로직)
                    rounded_mm = round(length_mm)
                    length_cm = rounded_mm / 10.0
                    box_color = "red" if length_cm >= 5.0 else "green"
                    clicked_box_info.append({
                        "length_mm": length_mm,
                        "color": box_color,
                        "crack_id": crack_item.get("id", 0),
                        # 시각화를 위한 추가 정보
                        "bbox": (box_x1, box_y1, box_x2, box_y2),
                        "mask": local_crack_mask_bool,
                        "crop_region": (x1_expanded, y1_expanded, x2_expanded, y2_expanded)
                    })
                    
                    # 모든 매칭된 박스를 처리 (break 제거)
        
        if clicked_box_crops_to_display_np:
            if hasattr(self.parent, 'show_cropped_images'):
                self.parent.show_cropped_images(clicked_box_crops_to_display_np, clicked_box_info)
            return True 
        return False

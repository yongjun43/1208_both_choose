from PyQt5.QtCore import QObject, pyqtSignal

class ZoomManager(QObject):
    zoom_updated = pyqtSignal(float, float)  # zoom_factor (new), prev_zoom_factor

    def __init__(self, slider_zoom, camera_view):
        super().__init__()
        self.slider_zoom = slider_zoom
        self.camera_view = camera_view # MainApp에서 참조 가능성은 있지만, ZoomManager가 직접 사용 안 함
        self.zoom_factor = 1.0  # ZoomManager 내부의 현재 줌 배율 상태
        self.current_pixmap = None
        
        # 슬라이더의 실제 표시 최소/최대값 (예: 0.1x ~ 5.0x)
        # 이 값은 MainApp의 fit_zoom에 따라 동적으로 변경될 수 있음
        self.practical_min_zoom_factor = 0.1 # 예시: 최소 0.1배율
        self.default_max_zoom_factor = 5.0 # 예시: 최대 5.0배율

        self.setup_zoom_slider()

    def setup_zoom_slider(self):
        """줌 슬라이더 초기 설정.
           최소/최대값은 update_slider_minimum을 통해 MainApp에서 조정될 수 있습니다.
           여기서는 매우 일반적인 초기 범위를 설정합니다.
        """
        initial_min_slider_val = int(self.practical_min_zoom_factor * 100)
        initial_max_slider_val = int(self.default_max_zoom_factor * 100)
        initial_value = 100 # 기본값 1.0x (슬라이더 값 100)

        self.slider_zoom.setMinimum(initial_min_slider_val)
        self.slider_zoom.setMaximum(initial_max_slider_val)
        
        # setValue는 min/max 범위 내로 자동 클램핑됨.
        # 만약 initial_value(100)가 initial_min_slider_val보다 작으면 min으로 설정됨.
        if initial_value < initial_min_slider_val:
            self.slider_zoom.setValue(initial_min_slider_val)
            self.zoom_factor = initial_min_slider_val / 100.0
        elif initial_value > initial_max_slider_val:
            self.slider_zoom.setValue(initial_max_slider_val)
            self.zoom_factor = initial_max_slider_val / 100.0
        else:
            self.slider_zoom.setValue(initial_value)
            self.zoom_factor = initial_value / 100.0
        
        print(f"[ZOOM_MANAGER_INIT] Slider Min/Max/Value: {self.slider_zoom.minimum()}/{self.slider_zoom.maximum()}/{self.slider_zoom.value()}")
        print(f"[ZOOM_MANAGER_INIT] Initial internal zoom_factor: {self.zoom_factor}")

        self.slider_zoom.valueChanged.connect(self.handle_zoom_change)

    def handle_zoom_change(self, value):
        """슬라이더 값 변경 처리 - MainApp에 새 줌 레벨과 이전 줌 레벨을 알립니다."""
        new_zoom_factor = value / 100.0
        prev_zoom_factor = self.zoom_factor 

        if abs(new_zoom_factor - prev_zoom_factor) > 0.001:
            self.zoom_factor = new_zoom_factor
            print(f"[ZOOM_MANAGER] Slider changed. New factor: {self.zoom_factor:.3f}, Prev factor: {prev_zoom_factor:.3f}. Emitting zoom_updated.")
            self.zoom_updated.emit(self.zoom_factor, prev_zoom_factor)
        # else:
            # print(f"[ZOOM_MANAGER] Slider changed, but new factor {new_zoom_factor:.3f} is too close to current {self.zoom_factor:.3f}. No signal.")


    def reset_zoom(self):
        """
        줌 슬라이더를 특정 값(여기서는 100, 즉 1.0x 배율)으로 설정하려고 시도합니다.
        실제 "Fit to Window" 리셋은 MainApp의 reset_all_view_transformations에서 주도하며,
        이 메서드는 그 과정에서 set_current_zoom_factor_externally를 통해 호출될 수 있습니다.
        이 메서드가 직접 호출될 경우, 슬라이더를 1.0x로 맞추는 역할을 합니다.
        """
        target_slider_value = 100 # 1.0x 배율에 해당하는 슬라이더 값
        print(f"[ZOOM_MANAGER] reset_zoom called. Attempting to set slider to {target_slider_value}.")
        if self.slider_zoom.value() != target_slider_value:
            # setValue는 현재 min/max 범위에 맞게 자동으로 클램핑됩니다.
            # 예를 들어, update_slider_minimum에 의해 min이 50 (0.5x)으로 설정된 상태에서
            # slider.value가 50이었는데, 여기서 100으로 설정하면 정상적으로 100이 됩니다.
            # 만약 min이 120으로 설정된 상태에서 100으로 설정하려고 하면 120이 됩니다.
            self.slider_zoom.setValue(target_slider_value) 
            # setValue가 valueChanged 시그널을 발생시켜 handle_zoom_change가 호출되고,
            # 여기서 zoom_factor 업데이트 및 zoom_updated 시그널이 발생합니다.
        else:
            # 이미 target_slider_value라면, 그래도 현재 zoom_factor와 일치하는지 확인하고
            # 필요하면 MainApp에 알릴 수 있도록 강제로 시그널을 발생시킬 수도 있습니다.
            # 하지만 여기서는 슬라이더 값 변경이 없을 시 추가 동작은 하지 않습니다.
            # MainApp의 reset_all_view_transformations에서 포괄적으로 처리합니다.
            print(f"[ZOOM_MANAGER] Slider already at {target_slider_value}. No valueChange signal from setValue.")


    def update_pixmap(self, pixmap):
        self.current_pixmap = pixmap
        # print(f"[ZOOM_MANAGER] Pixmap updated in ZoomManager. Size: {pixmap.width()}x{pixmap.height() if pixmap else 'None'}")


    def set_current_zoom_factor_externally(self, factor):
        """MainApp 등 외부에서 ZoomManager의 내부 zoom_factor와 슬라이더 값을 동기화합니다.
           이 메서드 자체는 zoom_updated 시그널을 발생시키지 않습니다."""
        
        # 입력된 factor가 현재 슬라이더의 min/max zoom factor 범위 내로 클램핑될 수 있음을 인지.
        min_allowed_factor = self.slider_zoom.minimum() / 100.0
        max_allowed_factor = self.slider_zoom.maximum() / 100.0
        
        clamped_factor = max(min_allowed_factor, min(float(factor), max_allowed_factor))

        print(f"[ZOOM_MANAGER] set_current_zoom_factor_externally: input_factor={factor:.3f}, min_allowed={min_allowed_factor:.3f}, max_allowed={max_allowed_factor:.3f}, clamped_factor={clamped_factor:.3f}")
        
        # 내부 zoom_factor는 클램핑된 값으로 업데이트
        self.zoom_factor = clamped_factor 
        
        target_slider_value = int(self.zoom_factor * 100)
        
        # 슬라이더 값도 동기화 (blockSignals 사용)
        # setValue는 min/max 범위 내로 자동 클램핑되므로, target_slider_value가 범위를 벗어나도 괜찮습니다.
        # 예를 들어, min=50, max=500일 때 setValue(30)을 하면 50이 되고, setValue(600)을 하면 500이 됩니다.
        print(f"[ZOOM_MANAGER] Setting slider value (blocked) to: {target_slider_value} (from factor {self.zoom_factor:.3f})")
        self.slider_zoom.blockSignals(True)
        self.slider_zoom.setValue(target_slider_value)
        self.slider_zoom.blockSignals(False)
        print(f"[ZOOM_MANAGER] Slider value is now: {self.slider_zoom.value()}")

    # 새로 추가된 메서드
    def update_slider_minimum(self, min_fit_zoom_factor):
        """MainApp에서 계산된 'Fit to Window' 배율을 기반으로 슬라이더의 최소값을 업데이트합니다."""
        # 슬라이더가 표시할 수 있는 실질적인 최소값 (예: 0.1x 줌 = 슬라이더 값 10)
        # 너무 작은 fit_zoom_factor로 인해 슬라이더 최소값이 거의 0이 되는 것을 방지
        practical_min_slider_display_value = 10 
        
        new_min_slider_val = int(min_fit_zoom_factor * 100)
        effective_min_slider_val = max(practical_min_slider_display_value, new_min_slider_val)

        current_max_slider_val = self.slider_zoom.maximum()

        # 새로운 최소값이 현재 최대값보다 커지지 않도록 보정 (일반적으로 발생하지 않음)
        if effective_min_slider_val > current_max_slider_val:
            print(f"[ZOOM_MANAGER] Warning: New min slider value ({effective_min_slider_val}) for fit_zoom ({min_fit_zoom_factor:.3f}) is greater than current max ({current_max_slider_val}). This should not happen.")
            # 이 경우 최대값도 함께 조정하거나, min_fit_zoom_factor가 잘못 계산된 것일 수 있습니다.
            # 우선은 최소값을 최대값 이하로 강제합니다.
            effective_min_slider_val = current_max_slider_val 
        
        print(f"[ZOOM_MANAGER] Updating slider MINIMUM to: {effective_min_slider_val} (based on fit_zoom_factor: {min_fit_zoom_factor:.3f})")
        self.slider_zoom.setMinimum(effective_min_slider_val)

        # 현재 슬라이더 값이 새로운 최소값보다 작다면, 최소값으로 조정
        # (set_current_zoom_factor_externally에서 setValue 시 자동으로 처리되지만, 여기서도 명시 가능)
        if self.slider_zoom.value() < self.slider_zoom.minimum():
            print(f"[ZOOM_MANAGER] Current slider value ({self.slider_zoom.value()}) is less than new min ({self.slider_zoom.minimum()}). Adjusting slider value.")
            # setValue로 인해 handle_zoom_change 및 시그널이 발생할 수 있으므로 주의.
            # MainApp의 reset_all_view_transformations에서 이 메서드 호출 후
            # set_current_zoom_factor_externally를 호출하므로, 거기서 최종적으로 값이 설정됩니다.
            # 여기서는 단순히 minimum만 설정하는 것이 더 깔끔할 수 있습니다.
            # self.slider_zoom.setValue(self.slider_zoom.minimum()) # 필요시 MainApp에서 제어
            pass
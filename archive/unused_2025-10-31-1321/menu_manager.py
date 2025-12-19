from PyQt5.QtWidgets import QMenuBar, QAction

class MenuManager:
    def __init__(self, parent):
        self.parent = parent  # MainApp 참조
        self.menubar = parent.menuBar()
        self.create_menus()

    def create_menus(self):
        # File 메뉴
        file_menu = self.menubar.addMenu('File')
        exit_action = QAction('Exit', self.parent)
        exit_action.setShortcut('Ctrl+Q')
        exit_action.triggered.connect(self.parent.close)
        file_menu.addAction(exit_action)

        # Camera 메뉴
        camera_menu = self.menubar.addMenu('Camera')
        camera_action = QAction('Start Camera', self.parent)
        camera_action.triggered.connect(self.parent.start_camera)
        camera_menu.addAction(camera_action)

        # Carrier Image 메뉴
        carrier_image_menu = self.menubar.addMenu('Carrier Image')
        carrier_action = QAction('View Image', self.parent)
        carrier_action.triggered.connect(self.parent.view_carrier_image)
        carrier_image_menu.addAction(carrier_action)


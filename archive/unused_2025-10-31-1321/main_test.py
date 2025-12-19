#!/usr/bin/env python3
import sys, signal, argparse
from PyQt5.QtWidgets import QApplication
from main_app import MainApp

def handle_sigint(signum, frame):
    print("Ctrl+C pressed. Exit.")
    QApplication.quit()

signal.signal(signal.SIGINT, handle_sigint)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["camera","image"], default="image")
    parser.add_argument("--image-dir", default="./ftp_img")
    parser.add_argument("--autorun", action="store_true")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    window = MainApp(mode=args.mode, image_folder=args.image_dir, autorun=args.autorun)
    window.show()
    sys.exit(app.exec_())



"""
간단한 FTP 이미지 전송 핸들러
"""

import os
import ftplib
import datetime
import cv2
import numpy as np
from PyQt5.QtCore import QByteArray, QBuffer, QIODevice

import ftplib
from io import BytesIO

class SimpleFTPHandler:
    def __init__(self, host: str, username: str, password: str, port: int = 21):
        self.host = host          # ✅ 하드코딩 제거
        self.username = username
        self.password = password
        self.port = port
        self.ftp = None

    def connect(self) -> bool:
        try:
            self.ftp = ftplib.FTP()
            self.ftp.connect(self.host, self.port, timeout=10)
            self.ftp.login(self.username, self.password)
            print(f"FTP 연결 성공: {self.host}")
            return True
        except Exception as e:
            print(f"FTP 연결 실패: {e}")
            return False

    def disconnect(self):
        if self.ftp:
            try:
                self.ftp.quit()
            except:
                pass
            finally:
                self.ftp = None
            print("FTP 연결 해제")

    def upload_jpeg_bytes(self, jpeg_bytes: bytes, filename: str) -> bool:
        try:
            if not jpeg_bytes:
                print("[FTP] empty jpeg_bytes")
                return False
            if not self.connect():
                return False

            remote_dir = "/home/mes_test/AI_CRACK"
            try:
                self.ftp.cwd(remote_dir)
            except Exception as e:
                print(f"[FTP] cwd fail: {remote_dir} ({e})")
                self.disconnect()
                return False

            from io import BytesIO
            bio = BytesIO(jpeg_bytes)
            self.ftp.storbinary(f"STOR {filename}", bio)
            print(f"[FTP] storbinary ok: {remote_dir}/{filename}")
            self.disconnect()
            return True
        except Exception as e:
            print(f"[FTP] upload_jpeg_bytes failed: {e}")
            self.disconnect()
            return False


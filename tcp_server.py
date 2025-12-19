import socket
import threading
from PyQt5.QtCore import QObject, pyqtSignal

class TCPServer(QObject):
    # Update the signal to accept both message and client_socket
    message_received = pyqtSignal(str, socket.socket)

    def __init__(self, host='127.0.0.1', port=5000):
        super().__init__()
        self.host = host
        self.port = port
        self.server_socket = None
        self.is_running = False
        self.thread = None

    def start_server(self):
        if self.is_running:
            return

        self.is_running = True
        self.thread = threading.Thread(target=self.run_server, daemon=True)
        self.thread.start()
        print(f"TCP Server Start")

    def run_server(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(1)
        print(f"TCP Server running on {self.host}:{self.port}")

        while self.is_running:
            try:
                client_socket, addr = self.server_socket.accept()
                print(f"Connection from {addr}")
                threading.Thread(target=self.handle_client, args=(client_socket,), daemon=True).start()
            except Exception as e:
                print(f"Server error: {e}")
                break

    def handle_client(self, client_socket):
        with client_socket:
            while True:
                try:
                    data = client_socket.recv(1024)
                    if not data:
                        break
                    message = data.decode("utf-8").strip()
                    print(f"Received: {message}")

                    # Emit both the message and the client socket
                    self.message_received.emit(message, client_socket)
                except Exception as e:
                    print(f"Client handling error: {e}")
                    break

    def stop_server(self):
        self.is_running = False
        if self.server_socket:
            self.server_socket.close()
            self.server_socket = None




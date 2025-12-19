import socket

# 설정값 분리
HOST_IP = '127.0.0.1'
#HOST_IP = '0.0.0.0'
HOST_PORT = 5000

class TcpClient:
    def __init__(self, host=HOST_IP, port=HOST_PORT):
        self.host = host
        self.port = port
        self.client_socket = None

    def connect(self):
        """서버에 연결"""
        self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.client_socket.connect((self.host, self.port))
        print(f"{self.host}:{self.port} 에 연결됨.")

    def run(self):
        """메시지 전송 루프"""
        try:
            while True:
                message = input("서버에 보낼 메시지 (종료하려면 'exit'): ")
                if message.lower() == 'exit':
                    break

                self.send_message(message)
                response = self.receive_response()
                print(f"서버 응답: {response}")
        finally:
            self.close()

    def send_message(self, message: str):
        self.client_socket.sendall(message.encode())

    def receive_response(self) -> str:
        data = self.client_socket.recv(1024)
        return data.decode()

    def close(self):
        if self.client_socket:
            self.client_socket.close()
            print("연결 종료.")

if __name__ == '__main__':
    client = TcpClient()  # 또는 TcpClient(host='192.168.0.10', port=12345)
    client.connect()
    client.run()




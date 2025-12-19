class SNRHandler:
    def __init__(self, snr_list_label):
        self.snr_list_label = snr_list_label  # QLabel 등 snr_list를 표시할 위젯

    def handle_snr_changed(self, snr_value):
        print(f"선택된 SNR: {snr_value}")
        
        if snr_value not in ["ALL", "Item1", "Item2"]:
            print(f"Error: Invalid SNR value: {snr_value}")
            return

        # 예시 SNR 리스트 데이터
        if snr_value == "ALL":
            snr_list_data = [
                "N-2022-02-B-007", "N-2022-02-B-008", "N-2022-02-B-009", 
                "N-2019-22-B-010", "N-2022-02-B-011"
            ]
        elif snr_value == "Item1":
            snr_list_data = ["N-2022-02-B-007", "N-2022-02-B-008"]
        elif snr_value == "Item2":
            snr_list_data = ["N-2022-02-B-009", "N-2019-22-B-010"]
        else:
            snr_list_data = ["None"]

        # QLabel 등 위젯에 데이터 표시 (SNRList 클래스가 처리)
        snr_list = SNRList(self.snr_list_label)
        snr_list.display_snr_data(snr_list_data)


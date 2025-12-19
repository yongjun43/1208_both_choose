"""
Snowflake 연결 설정
"""

from snowflake_handler import SnowflakeConfig

# Snowflake 연결 설정
# 실제 사용 시에는 환경변수나 보안 파일에서 읽어오는 것을 권장합니다
SNOWFLAKE_CONFIG = SnowflakeConfig(
    account="your_account",      # 예: "xy12345.us-east-1"
    user="your_username",        # 예: "your_user"
    password="your_password",    # 예: "your_password"
    warehouse="your_warehouse",  # 예: "COMPUTE_WH"
    database="SEMI_DATALAKE",    # 고정값
    schema="EQUIPMENT"           # 고정값
)

# 하드코딩 설정
DEVICE_NUM = "NAI1"              # 기기 번호
PROCESS_NUMBER = "G1000"         # 공정번호
USER_ID = "auto"                 # 사용자 ID (고정값) 
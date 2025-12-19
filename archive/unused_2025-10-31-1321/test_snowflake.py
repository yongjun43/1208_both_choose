#!/usr/bin/env python3

"""
Snowflake 연결 테스트 스크립트
"""

import datetime
from snowflake_handler import SnowflakeHandler, SnowflakeConfig, CrackData, PolygonData, ReportData

def test_snowflake_connection():
    """Snowflake 연결 테스트"""
    
    # Snowflake 설정 (실제 값으로 변경하세요)
    config = SnowflakeConfig(
        account="NEPES-CORP",      # 예: "xy12345.us-east-1"
        user="cjy1009",        # 예: "your_user"
        password="Cjy100902!@#!@#",    # 예: "your_password"
        warehouse="SEMI_WH",  # 예: "COMPUTE_WH"
        database="SEMI_DATALAKE",    # 고정값
        schema="EQUIPMENT"           # 고정값
    )
    
    # Snowflake 핸들러 생성
    handler = SnowflakeHandler(config)
    
    try:
        # 연결 테스트
        print("Snowflake 연결 시도...")
        if not handler.connect():
            print("연결 실패")
            return False
        
        print("연결 성공!")
        
        # 테스트 데이터 생성
        current_time = datetime.datetime.now()
        
        # Report 데이터
        report_data = ReportData(
            carrier_id="N-2020-05-003",
            process_number="G1000",
            device_num="NAI1",
            report_datetime=current_time
        )
        
        # Crack 데이터 (테스트용) - bbox는 (x1, y1, x2, y2) 대각선 꼭지점 좌표
        cracks = [
            CrackData(
                box_id="ID1",
                box_x1=1282.0,  # 좌상단 x
                box_y1=586.0,   # 좌상단 y
                box_x2=1353.0,  # 우하단 x
                box_y2=656.0,   # 우하단 y
                length=52.0
            ),
            CrackData(
                box_id="ID2",
                box_x1=1400.0,  # 좌상단 x
                box_y1=700.0,   # 좌상단 y
                box_x2=1500.0,  # 우하단 x
                box_y2=800.0,   # 우하단 y
                length=75.0
            )
        ]
        
        # Polygon 데이터 (테스트용) - 각 좌표점을 개별 레코드로 저장
        polygons = [
            PolygonData(poly_x=1288.0, poly_y=797.0),  # 폴리곤 좌표점 1
            PolygonData(poly_x=1290.0, poly_y=800.0),  # 폴리곤 좌표점 2
            PolygonData(poly_x=1295.0, poly_y=805.0),  # 폴리곤 좌표점 3
            PolygonData(poly_x=1300.0, poly_y=810.0)   # 폴리곤 좌표점 4
        ]
        
        # 데이터 삽입 테스트
        print("데이터 삽입 테스트...")
        success = handler.insert_all_data(
            report_data=report_data,
            cracks=cracks,
            polygons=polygons
        )
        
        if success:
            print("데이터 삽입 성공!")
            print("모든 테이블에 동일한 ID가 삽입되었습니다.")
        else:
            print("데이터 삽입 실패!")
        
        return success
        
    except Exception as e:
        print(f"테스트 중 오류 발생: {e}")
        return False
    
    finally:
        # 연결 해제
        handler.disconnect()
        print("연결 해제됨")

if __name__ == "__main__":
    print("Snowflake 연결 테스트 시작...")
    result = test_snowflake_connection()
    if result:
        print("테스트 성공!")
    else:
        print("테스트 실패!") 

"""
크랙 분석 툴 - Snowflake 데이터 시각화
"""

import cv2
import numpy as np
import datetime
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon as MplPolygon
import snowflake.connector

from snowflake_handler import SnowflakeHandler, SnowflakeConfig

class CrackAnalyzer:
    """크랙 데이터 분석 및 시각화 툴"""
    
    def __init__(self, snowflake_config: SnowflakeConfig):
        self.snowflake_handler = SnowflakeHandler(snowflake_config)
        
    def connect(self) -> bool:
        """Snowflake 연결"""
        try:
            # SSL 인증서 검증 비활성화 옵션 추가
            self.snowflake_handler.connection = snowflake.connector.connect(
                account=self.snowflake_handler.config.account,
                user=self.snowflake_handler.config.user,
                password=self.snowflake_handler.config.password,
                warehouse=self.snowflake_handler.config.warehouse,
                database=self.snowflake_handler.config.database,
                schema=self.snowflake_handler.config.schema,
                insecure_mode=True  # SSL 인증서 검증 비활성화
            )
            print("Snowflake 연결 성공")
            return True
        except Exception as e:
            print(f"Snowflake 연결 실패: {e}")
            return False
    
    def disconnect(self):
        """Snowflake 연결 해제"""
        self.snowflake_handler.disconnect()
    
    def get_report_data(self, report_id: str = None, limit: int = 10) -> List[Dict]:
        """리포트 데이터 조회"""
        if not self.snowflake_handler.connection:
            print("Snowflake 연결이 없습니다.")
            return []
        
        try:
            cursor = self.snowflake_handler.connection.cursor()
            
            if report_id:
                # 특정 리포트 조회
                query = """
                SELECT ID, REPORT_DATETIME, CARRIER_ID, PROCESS_NUMBER, DEVICE_NUM, USER_ID, TRANS_TIME
                FROM SF_CARRIER_CRACK_AI_REPORT 
                WHERE ID = %s
                ORDER BY REPORT_DATETIME DESC
                """
                cursor.execute(query, (report_id,))
            else:
                # 최근 리포트 조회
                query = """
                SELECT ID, REPORT_DATETIME, CARRIER_ID, PROCESS_NUMBER, DEVICE_NUM, USER_ID, TRANS_TIME
                FROM SF_CARRIER_CRACK_AI_REPORT 
                ORDER BY REPORT_DATETIME DESC
                LIMIT %s
                """
                cursor.execute(query, (limit,))
            
            results = cursor.fetchall()
            reports = []
            
            for row in results:
                reports.append({
                    'id': row[0],
                    'report_datetime': row[1],
                    'carrier_id': row[2],
                    'process_number': row[3],
                    'device_num': row[4],
                    'user_id': row[5],
                    'trans_time': row[6]
                })
            
            return reports
            
        except Exception as e:
            print(f"리포트 데이터 조회 실패: {e}")
            return []
    
    def get_crack_data(self, report_id: str) -> List[Dict]:
        """크랙 데이터 조회"""
        if not self.snowflake_handler.connection:
            print("Snowflake 연결이 없습니다.")
            return []
        
        try:
            cursor = self.snowflake_handler.connection.cursor()
            
            query = """
            SELECT ID, BOX_ID, BOX_X1, BOX_Y1, BOX_X2, BOX_Y2, LENGTH, USER_ID, TRANS_TIME
            FROM SF_CARRIER_CRACK_AI_CRACK 
            WHERE ID = %s
            ORDER BY BOX_ID
            """
            cursor.execute(query, (report_id,))
            
            results = cursor.fetchall()
            cracks = []
            
            for row in results:
                cracks.append({
                    'id': row[0],
                    'box_id': row[1],
                    'box_x1': float(row[2]),
                    'box_y1': float(row[3]),
                    'box_x2': float(row[4]),
                    'box_y2': float(row[5]),
                    'length': float(row[6]),
                    'user_id': row[7],
                    'trans_time': row[8]
                })
            
            return cracks
            
        except Exception as e:
            print(f"크랙 데이터 조회 실패: {e}")
            return []
    
    def get_polygon_data(self, report_id: str) -> List[Dict]:
        """폴리곤 데이터 조회"""
        if not self.snowflake_handler.connection:
            print("Snowflake 연결이 없습니다.")
            return []
        
        try:
            cursor = self.snowflake_handler.connection.cursor()
            
            query = """
            SELECT ID, POLY_X, POLY_Y, USER_ID, TRANS_TIME
            FROM SF_CARRIER_CRACK_AI_POLYGON 
            WHERE ID = %s
            ORDER BY POLY_X, POLY_Y
            """
            cursor.execute(query, (report_id,))
            
            results = cursor.fetchall()
            polygons = []
            
            for row in results:
                polygons.append({
                    'id': row[0],
                    'poly_x': float(row[1]),
                    'poly_y': float(row[2]),
                    'user_id': row[3],
                    'trans_time': row[4]
                })
            
            print(f"폴리곤 데이터 로드 완료: {len(polygons)}개")
            return polygons
            
        except Exception as e:
            print(f"폴리곤 데이터 조회 실패: {e}")
            return []
    
    def visualize_cracks_on_image(self, image_path: str, report_id: str, output_path: str = None):
        """이미지에 크랙 데이터 시각화"""
        
        # 이미지 로드
        if not Path(image_path).exists():
            print(f"이미지 파일을 찾을 수 없습니다: {image_path}")
            return
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"이미지를 로드할 수 없습니다: {image_path}")
            return
        
        height, width = image.shape[:2]
        print(f"이미지 크기: {width}x{height}")
        
        # 크랙 데이터 조회
        cracks = self.get_crack_data(report_id)
        if not cracks:
            print(f"크랙 데이터가 없습니다: {report_id}")
            return
        
        # 폴리곤 데이터 조회
        polygons = self.get_polygon_data(report_id)
        if not polygons:
            print(f"폴리곤 데이터가 없습니다: {report_id}")
            return
        
        # 이미지 복사 (원본 보존)
        result_image = image.copy()
        
        # 폴리곤 좌표를 마스크로 변환 (개별 점들 처리)
        if len(polygons) > 0:
            # 개별 점들을 마스크에 표시
            polygon_mask = np.zeros((height, width), dtype=np.uint8)
            
            for polygon in polygons:
                x, y = int(polygon['poly_x']), int(polygon['poly_y'])
                if 0 <= x < width and 0 <= y < height:
                    polygon_mask[y, x] = 255
            
            # 마스크를 dilate하여 연결된 선처럼 보이게 만들기
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            polygon_mask = cv2.dilate(polygon_mask, kernel, iterations=2)
            
            # 반투명 오버레이 적용
            overlay = result_image.copy()
            overlay[polygon_mask > 0] = [0, 255, 0]  # 녹색
            cv2.addWeighted(overlay, 0.3, result_image, 0.7, 0, result_image)
        
        # 크랙 바운딩 박스 그리기
        for crack in cracks:
            x1, y1, x2, y2 = int(crack['box_x1']), int(crack['box_y1']), int(crack['box_x2']), int(crack['box_y2'])
            length = crack['length']
            box_id = crack['box_id']
            
            # 바운딩 박스 그리기
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            # 라벨 그리기
            label = f"{box_id}: {length:.1f}mm"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # 라벨 배경
            cv2.rectangle(result_image, 
                         (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), 
                         (0, 0, 255), -1)
            
            # 라벨 텍스트
            cv2.putText(result_image, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # 결과 이미지 저장
        if output_path:
            cv2.imwrite(output_path, result_image)
            print(f"결과 이미지 저장: {output_path}")
        else:
            # 기본 출력 경로
            output_path = f"crack_analysis_{report_id}.jpg"
            cv2.imwrite(output_path, result_image)
            print(f"결과 이미지 저장: {output_path}")
        
        # 통계 정보 출력
        print(f"\n=== 크랙 분석 결과 ===")
        print(f"리포트 ID: {report_id}")
        print(f"크랙 개수: {len(cracks)}")
        print(f"폴리곤 좌표 개수: {len(polygons)}")
        
        total_length = sum(crack['length'] for crack in cracks)
        max_length = max(crack['length'] for crack in cracks) if cracks else 0
        print(f"총 크랙 길이: {total_length:.1f}mm")
        print(f"최대 크랙 길이: {max_length:.1f}mm")
        
        return result_image
    
    def list_recent_reports(self, limit: int = 10):
        """최근 리포트 목록 출력"""
        reports = self.get_report_data(limit=limit)
        
        if not reports:
            print("리포트가 없습니다.")
            return
        
        print(f"\n=== 최근 {len(reports)}개 리포트 ===")
        for i, report in enumerate(reports, 1):
            print(f"{i}. ID: {report['id']}")
            print(f"   시간: {report['report_datetime']}")
            print(f"   Carrier: {report['carrier_id']}")
            print(f"   공정: {report['process_number']}")
            print(f"   기기: {report['device_num']}")
            print()

def main():
    parser = argparse.ArgumentParser(description='크랙 분석 툴')
    parser.add_argument('--account', required=True, help='Snowflake 계정')
    parser.add_argument('--user', required=True, help='사용자명')
    parser.add_argument('--password', required=True, help='비밀번호')
    parser.add_argument('--warehouse', required=True, help='웨어하우스')
    parser.add_argument('--database', default='SEMI_DATALAKE', help='데이터베이스')
    parser.add_argument('--schema', default='EQUIPMENT', help='스키마')
    
    subparsers = parser.add_subparsers(dest='command', help='명령어')
    
    # 리포트 목록 조회
    list_parser = subparsers.add_parser('list', help='리포트 목록 조회')
    list_parser.add_argument('--limit', type=int, default=10, help='조회 개수')
    
    # 크랙 시각화
    visualize_parser = subparsers.add_parser('visualize', help='크랙 시각화')
    visualize_parser.add_argument('--image', required=True, help='이미지 파일 경로')
    visualize_parser.add_argument('--report-id', required=True, help='리포트 ID')
    visualize_parser.add_argument('--output', help='출력 파일 경로')
    
    args = parser.parse_args()
    
    # Snowflake 설정
    config = SnowflakeConfig(
        account=args.account,
        user=args.user,
        password=args.password,
        warehouse=args.warehouse,
        database=args.database,
        schema=args.schema
    )
    
    # 분석기 생성
    analyzer = CrackAnalyzer(config)
    
    if not analyzer.connect():
        print("Snowflake 연결에 실패했습니다.")
        return
    
    try:
        if args.command == 'list':
            analyzer.list_recent_reports(args.limit)
        elif args.command == 'visualize':
            analyzer.visualize_cracks_on_image(args.image, args.report_id, args.output)
        else:
            parser.print_help()
    
    finally:
        analyzer.disconnect()

if __name__ == "__main__":
    main() 

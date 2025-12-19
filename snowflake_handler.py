import logging
logging.getLogger("snowflake").setLevel(logging.WARNING)
logging.getLogger("snowflake.connector").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
"""
Snowflake 데이터베이스 연결 및 데이터 삽입/조회 핸들러 (개선판)
- 범용 쿼리 헬퍼(query_one/query_all/execute) 추가
- 캐리어ID 검증(정확/퍼지) 유틸 추가
- 성장 비교용 최신 리포트/최대 크랙 길이 조회 유틸 추가
- ✅ MODEL_CARRIER_ID, SW_VERSION 컬럼 삽입 지원 (ReportData/insert_report 확장)
"""

import datetime
import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple, Union
from snowflake.connector.errors import DatabaseError
import re

import snowflake.connector

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SnowflakeConfig:
    """Snowflake 연결 설정"""
    account: str
    user: str
    password: str
    warehouse: str
    database: str
    schema: str


@dataclass
class CrackData:
    """크랙 데이터 구조"""
    box_id: str
    box_x1: float
    box_y1: float
    box_x2: float
    box_y2: float
    length: float


@dataclass
class PolygonData:
    """폴리곤 데이터 구조"""
    poly_x: float
    poly_y: float


@dataclass
class ReportData:
    carrier_id: str
    process_number: str
    device_num: str
    report_datetime: datetime.datetime
    # ↓↓↓ 추가 필드
    model_carrier_id: Optional[str] = None
    sw_version: Optional[str] = None


class SnowflakeHandler:
    """Snowflake 데이터베이스 핸들러"""

    # -------------------------------------------------
    # 생성/연결/해제
    # -------------------------------------------------
    def __init__(self, config: SnowflakeConfig):
        self.config = config
        self.connection = None

    def connect(self) -> bool:
        """Snowflake에 연결 (지속 연결)"""
        try:
            self.connection = snowflake.connector.connect(
                account=self.config.account,
                user=self.config.user,
                password=self.config.password,
                warehouse=self.config.warehouse,
                database=self.config.database,
                schema=self.config.schema,
            )
            logger.info("Snowflake 연결 성공")
            return True
        except Exception as e:
            logger.error(f"Snowflake 연결 실패: {e}")
            self.connection = None
            return False

    def _ensure_conn(self) -> bool:
        """내부용: 연결 보장"""
        if self.connection:
            try:
                # 간단한 ping 대체: 커서 열고 닫기
                cur = self.connection.cursor()
                cur.close()
                return True
            except Exception:
                self.connection = None
        return self.connect()

    def disconnect(self):
        """연결 해제"""
        if self.connection:
            try:
                self.connection.close()
            except Exception:
                pass
            finally:
                self.connection = None
            logger.info("Snowflake 연결 해제")

    # -------------------------------------------------
    # (선택) 테이블 정규화 헬퍼
    # 필요하면 f"{self.config.database}.{self.config.schema}.{name}" 사용
    # -------------------------------------------------
    def T(self, name: str) -> str:
        # 기본적으로 connect에서 DB/Schema를 지정하므로, 보통은 원래 이름을 그대로 써도 됨.
        # 완전 수식이 필요하면 아래 return으로 교체:
        # return f'{self.config.database}.{self.config.schema}.{name}'
        return name

    # -------------------------------------------------
    # 레거시 호환용 쿼리 ( :1 플레이스홀더 → %s 변환 )
    # -------------------------------------------------
    def run_query(self, sql: str, params: Optional[Union[tuple, list]] = None):
        """
        레거시 코드 호환을 위한 헬퍼 (:1, :2 → %s)
        결과는 list[tuple] 반환
        """
        if not self._ensure_conn():
            raise RuntimeError("Snowflake connection not available")
        cur = self.connection.cursor()
        try:
            q = sql
            if params:
                import re
                q = re.sub(r":\d+", "%s", q)  # :1,:2 → %s
                cur.execute(q, tuple(params))
            else:
                cur.execute(q)
            return cur.fetchall()
        finally:
            try:
                cur.close()
            except Exception:
                pass

    # -------------------------------------------------
    # 범용 쿼리 헬퍼
    # -------------------------------------------------
    def query_all(self, sql: str, params: Optional[Union[dict, tuple, list]] = None) -> List[Dict[str, Any]]:
        """
        SELECT 다건 결과 → dict 리스트
        - snowflake-connector는 %s 바인딩을 지원
        """
        if not self._ensure_conn():
            return []
        cur = self.connection.cursor()
        try:
            cur.execute(sql, params if params is not None else ())
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
            return [dict(zip(cols, r)) for r in rows] if cols else []
        except Exception as e:
            logger.error(f"query_all error: {e} | SQL={sql} | params={params}")
            return []
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def query_one(self, sql: str, params: Optional[Union[dict, tuple, list]] = None) -> Optional[Dict[str, Any]]:
        """SELECT 단건 결과 → dict 또는 None"""
        rows = self.query_all(sql, params)
        return rows[0] if rows else None

    def execute(self, sql: str, params: Optional[Union[dict, tuple, list]] = None) -> bool:
        """DML/DDL 실행"""
        if not self._ensure_conn():
            return False
        cur = self.connection.cursor()
        try:
            cur.execute(sql, params if params is not None else ())
            self.connection.commit()
            return True
        except Exception as e:
            logger.error(f"execute error: {e} | SQL={sql} | params={params}")
            return False
        finally:
            try:
                cur.close()
            except Exception:
                pass

    # -------------------------------------------------
    # 조회 유틸
    # -------------------------------------------------
    def fetch_latest_report_id_by_carrier(self, carrier_id: str) -> Optional[str]:
        """해당 CARRIER_ID의 최신 리포트 ID 1건"""
        if not self._ensure_conn():
            return None
        cur = self.connection.cursor()
        try:
            q = f"""
                SELECT ID
                  FROM {self.T('SF_CARRIER_CRACK_AI_REPORT')}
                 WHERE CARRIER_ID = %s
              ORDER BY REPORT_DATETIME DESC
                 LIMIT 1
            """
            cur.execute(q, (carrier_id,))
            row = cur.fetchone()
            return row[0] if row else None
        except Exception as e:
            logger.error(f"fetch_latest_report_id_by_carrier error: {e}")
            return None
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def fetch_cracks_by_id(self, report_id: str) -> List[CrackData]:
        """CRACK 테이블에서 해당 리포트의 박스들"""
        if not self._ensure_conn():
            return []
        cur = self.connection.cursor()
        try:
            q = f"""
                SELECT BOX_ID, BOX_X1, BOX_Y1, BOX_X2, BOX_Y2, LENGTH
                  FROM {self.T('SF_CARRIER_CRACK_AI_CRACK')}
                 WHERE ID = %s
            """
            cur.execute(q, (report_id,))
            out: List[CrackData] = []
            for BOX_ID, X1, Y1, X2, Y2, L in cur.fetchall():
                out.append(CrackData(
                    box_id=str(BOX_ID),
                    box_x1=float(X1), box_y1=float(Y1),
                    box_x2=float(X2), box_y2=float(Y2),
                    length=float(L)
                ))
            return out
        except Exception as e:
            logger.error(f"fetch_cracks_by_id error: {e}")
            return []
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def fetch_polygons_by_id(self, report_id: str, max_points: int = 300000) -> List[PolygonData]:
        """POLYGON 테이블은 포인트 수가 많을 수 있으므로 LIMIT 적용"""
        if not self._ensure_conn():
            return []
        cur = self.connection.cursor()
        try:
            q = f"""
                SELECT POLY_X, POLY_Y
                  FROM {self.T('SF_CARRIER_CRACK_AI_POLYGON')}
                 WHERE ID = %s
                 LIMIT {int(max_points)}
            """
            cur.execute(q, (report_id,))
            out: List[PolygonData] = []
            for X, Y in cur.fetchall():
                out.append(PolygonData(poly_x=float(X), poly_y=float(Y)))
            return out
        except Exception as e:
            logger.error(f"fetch_polygons_by_id error: {e}")
            return []
        finally:
            try:
                cur.close()
            except Exception:
                pass

    # -------------------------------------------------
    # 캐리어 ID 검증(정확/퍼지)
    # -------------------------------------------------
    def verify_carrier_id(self, normalized_id: str, fuzzy_threshold: float = 0.90
                          ) -> Tuple[str, bool, float]:
        """
        SF_CARRIER_CRACK_AI_CARRIERID 테이블을 이용해 OCR 결과를 검증/보정
        반환: (verified_id, is_exact, similarity)
          - exact 매칭이면 (normalized_id, True, 1.0)
          - fuzzy 매칭이면 (candidate, False, similarity[0~1])
          - 미발견이면 (normalized_id, False, 0.0)
        """
        # 1) Exact
        row = self.query_one(
            f"""
            SELECT CARRIER_ID
              FROM {self.T('SF_CARRIER_CRACK_AI_CARRIERID')}
             WHERE CARRIER_ID = %s
             LIMIT 1
            """,
            (normalized_id,)
        )
        if row:
            logger.info(f"[VERIFY] exact match: {normalized_id}")
            return normalized_id, True, 1.0

        # 2) Fuzzy (JAROWINKLER_SIMILARITY 0~1 또는 0~100 환경 모두 대응)
        cand = self.query_one(
            f"""
            SELECT C.CARRIER_ID, C.SIM
            FROM (
                SELECT
                    CARRIER_ID,
                    IFF(JAROWINKLER_SIMILARITY(CARRIER_ID, %s) > 1,
                        JAROWINKLER_SIMILARITY(CARRIER_ID, %s) / 100,
                        JAROWINKLER_SIMILARITY(CARRIER_ID, %s)
                    ) AS SIM
                FROM {self.T('SF_CARRIER_CRACK_AI_CARRIERID')}
            ) AS C
            WHERE C.SIM >= %s
            ORDER BY C.SIM DESC
            LIMIT 1
            """,
            (normalized_id, normalized_id, normalized_id, fuzzy_threshold)
        )
        if cand:
            sim = float(cand.get("SIM", 0.0))
            logger.info(f"[VERIFY] fuzzy match: {cand['CARRIER_ID']} (sim={sim:.3f})")
            return cand["CARRIER_ID"], False, sim

        logger.info("[VERIFY] not found")
        return normalized_id, False, 0.0

    # -------------------------------------------------
    # 성장 비교(직전 대비 최대 길이)
    # -------------------------------------------------
    def get_latest_report_id_by_carrier(self, carrier_id: str) -> Optional[str]:
        """최신 리포트 ID 1건 (REPORT_DATETIME 기준)"""
        return self.fetch_latest_report_id_by_carrier(carrier_id)

    def get_latest_max_crack_len_mm(self, carrier_id: str) -> float:
        """
        해당 캐리어의 '직전 리포트'에서 최대 크랙 길이(mm)를 반환
        - REPORT → 최신 ID → CRACK MAX(LENGTH)
        """
        report_id = self.get_latest_report_id_by_carrier(carrier_id)
        if not report_id:
            return 0.0
        row = self.query_one(
            f"""
            SELECT COALESCE(MAX(LENGTH), 0) AS MAX_LEN
              FROM {self.T('SF_CARRIER_CRACK_AI_CRACK')}
             WHERE ID = %s
            """,
            (report_id,)
        )
        try:
            return float(row["MAX_LEN"]) if row and row.get("MAX_LEN") is not None else 0.0
        except Exception:
            return 0.0

    # -------------------------------------------------
    # INSERT
    # -------------------------------------------------
    def insert_report(self, report_data: ReportData, common_id: str) -> bool:
        """REPORT 테이블에 데이터 삽입"""
        if not self._ensure_conn():
            logger.error("Snowflake 연결이 없습니다")
            return False
        cur = self.connection.cursor()
        try:
            # ✅ MODEL_CARRIER_ID, SW_VERSION 포함하여 9컬럼 INSERT
            insert_query = f"""
            INSERT INTO {self.T('SF_CARRIER_CRACK_AI_REPORT')}
            (ID, REPORT_DATETIME, CARRIER_ID, PROCESS_NUMBER, DEVICE_NUM, USER_ID, TRANS_TIME,
            MODEL_CARRIER_ID, SW_VERSION)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            cur.execute(insert_query, (
                common_id,
                report_data.report_datetime,
                report_data.carrier_id,
                report_data.process_number,
                report_data.device_num,
                'auto',
                report_data.report_datetime,
                report_data.model_carrier_id,
                report_data.sw_version
            ))
            self.connection.commit()
            logger.info(f"REPORT 테이블 삽입 성공: {common_id}")
            return True
        except Exception as e:
            logger.error(f"REPORT 테이블 삽입 실패: {e}")
            return False
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def insert_cracks(self, report_id: str, cracks: List[CrackData]) -> bool:
        """CRACK 테이블에 데이터 삽입 (BATCH INSERT 사용)"""
        if not self._ensure_conn():
            logger.error("Snowflake 연결이 없습니다")
            return False
        if not cracks:
            return True
        cur = self.connection.cursor()
        try:
            current_time = datetime.datetime.now().replace(microsecond=0)
            batch_data = []
            for crack in cracks:
                batch_data.append((
                    report_id,
                    crack.box_id,
                    crack.box_x1,
                    crack.box_y1,
                    crack.box_x2,
                    crack.box_y2,
                    crack.length,
                    'auto',
                    current_time
                ))
            insert_query = f"""
            INSERT INTO {self.T('SF_CARRIER_CRACK_AI_CRACK')}
            (ID, BOX_ID, BOX_X1, BOX_Y1, BOX_X2, BOX_Y2, LENGTH, USER_ID, TRANS_TIME)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            cur.executemany(insert_query, batch_data)
            self.connection.commit()
            logger.info(f"CRACK 테이블 BATCH 삽입 성공: {len(cracks)}개 크랙")
            return True
        except Exception as e:
            logger.error(f"CRACK 테이블 삽입 실패: {e}")
            return False
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def insert_polygons(self, report_id: str, polygons: List[PolygonData]) -> bool:
        """POLYGON 테이블에 데이터 삽입 (BATCH INSERT 사용)"""
        if not self._ensure_conn():
            logger.error("Snowflake 연결이 없습니다")
            return False
        if not polygons:
            return True
        cur = self.connection.cursor()
        try:
            current_time = datetime.datetime.now().replace(microsecond=0)
            batch_data = []
            for polygon in polygons:
                batch_data.append((
                    report_id,
                    polygon.poly_x,
                    polygon.poly_y,
                    'auto',
                    current_time
                ))
            insert_query = f"""
            INSERT INTO {self.T('SF_CARRIER_CRACK_AI_POLYGON')}
            (ID, POLY_X, POLY_Y, USER_ID, TRANS_TIME)
            VALUES (%s, %s, %s, %s, %s)
            """
            cur.executemany(insert_query, batch_data)
            self.connection.commit()
            logger.info(f"POLYGON 테이블 BATCH 삽입 성공: {len(polygons)}개 좌표점")
            return True
        except Exception as e:
            logger.error(f"POLYGON 테이블 삽입 실패: {e}")
            return False
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def insert_all_data_with_id(
        self,
        report_data: ReportData,
        cracks: List[CrackData],
        polygons: List[PolygonData],
        common_id: str
    ) -> bool:
        """공통 ID를 사용하여 모든 데이터를 한 번에 삽입"""
        try:
            logger.info(f"공통 ID 사용: {common_id}")
            if not self.insert_report(report_data, common_id):
                return False
            if cracks and not self.insert_cracks(common_id, cracks):
                return False
            if polygons and not self.insert_polygons(common_id, polygons):
                return False
            logger.info(f"모든 데이터 삽입 완료 - 공통 ID: {common_id}")
            return True
        except Exception as e:
            logger.error(f"데이터 삽입 중 오류: {e}")
            return False

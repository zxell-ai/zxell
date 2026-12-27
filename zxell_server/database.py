from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from config import settings

# SQLite はスモークテスト専用(本番は PostgreSQL)。ラウンド締めの集約中に書き込みロックを数秒持つので、
# 他リクエストが "database is locked" で落ちないよう待ち時間を長めにとる
_connect_args = {"timeout": 60} if settings.db_url.startswith("sqlite") else {}
engine = create_engine(settings.db_url, pool_pre_ping=True, connect_args=_connect_args)

if settings.db_url.startswith("sqlite"):
    # 読み取りで始めたトランザクションを後から書き込みに昇格すると、他の接続が先に書いていた場合
    # SQLite は待たずに "database is locked" を返す(ラウンド締めの集約中に A のポーリングが書くと再現)。
    # 全トランザクションを BEGIN IMMEDIATE で始めて、書き手を最初から直列化する(SQLAlchemy 公式の手順)。
    from sqlalchemy import event

    @event.listens_for(engine, "connect")
    def _sqlite_connect(dbapi_conn, _record):
        dbapi_conn.isolation_level = None  # pysqlite の暗黙 BEGIN を止め、下で自前に発行する

    @event.listens_for(engine, "begin")
    def _sqlite_begin(conn):
        conn.exec_driver_sql("BEGIN IMMEDIATE")
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

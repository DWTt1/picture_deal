from contextlib import contextmanager
from pathlib import Path
import sqlite3

# Older databases recorded some usable detection results with the status "review".
DETECTION_RESULTS = ("detected", "cleaned", "review")

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    path TEXT PRIMARY KEY,
    file_hash TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    channels INTEGER,
    ocr_count INTEGER,
    telemetry_count INTEGER,
    red_box_count INTEGER,
    mask_ratio REAL,
    mask_sha256 TEXT,
    algorithm TEXT,
    elapsed_s REAL,
    status TEXT NOT NULL CHECK (status IN ('pending','detected','review','cleaned','failed')),
    error TEXT,
    notes TEXT,
    config_hash TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""
REPAIR_SCHEMA = """
CREATE TABLE IF NOT EXISTS repairs (
    path TEXT PRIMARY KEY,
    signature TEXT,
    source_hash TEXT,
    mask_hash TEXT,
    detector_hash TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending','cleaned','review','failed')),
    algorithm TEXT,
    device TEXT,
    elapsed_s REAL,
    notes TEXT,
    artifacts TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


@contextmanager
def writer_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=0)
    try:
        try:
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise RuntimeError(f"另一个检测进程正在使用 {path.parent}") from error
        yield
    finally:
        connection.close()


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute(SCHEMA)
        self.connection.execute(REPAIR_SCHEMA)
        columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(tasks)")}
        if "mask_sha256" not in columns:
            with self.connection:
                self.connection.execute("ALTER TABLE tasks ADD COLUMN mask_sha256 TEXT")
                self.connection.execute(
                    """UPDATE tasks SET mask_sha256 = (
                        SELECT repairs.mask_hash FROM repairs WHERE repairs.path=tasks.path
                        AND repairs.source_hash=tasks.file_hash AND repairs.detector_hash=tasks.config_hash
                    ) WHERE status IN ('detected','cleaned','review')"""
                )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()

    def rows(self):
        return {row["path"]: dict(row) for row in self.connection.execute("SELECT * FROM tasks")}

    def repair_rows(self):
        return {row["path"]: dict(row) for row in self.connection.execute("SELECT * FROM repairs")}

    def attest_mask(self, path, mask_hash):
        with self.connection:
            self.connection.execute(
                "UPDATE tasks SET mask_sha256=? WHERE path=? AND mask_sha256 IS NULL",
                (mask_hash, path)
            )

    def begin_repair(self, path, signature, source_hash, mask_hash, detector_hash, artifacts):
        with self.connection:
            self.connection.execute(
                """INSERT OR REPLACE INTO repairs(path, signature, source_hash, mask_hash,
                detector_hash, artifacts, status) VALUES (?, ?, ?, ?, ?, ?, 'pending')""",
                (path, signature, source_hash, mask_hash, detector_hash, artifacts)
            )
            self.connection.execute(
                "UPDATE tasks SET status='detected', algorithm=NULL WHERE path=? AND status='cleaned'",
                (path,)
            )

    def finish_repair(self, path, status, elapsed, notes, algorithm=None, device=None):
        with self.connection:
            self.connection.execute(
                """UPDATE repairs SET status=?, elapsed_s=?, notes=?, algorithm=?, device=?,
                updated_at=CURRENT_TIMESTAMP WHERE path=?""",
                (status, elapsed, notes, algorithm, device, path)
            )
            if status == "cleaned":
                self.connection.execute(
                    """UPDATE tasks SET status='cleaned', algorithm=?, updated_at=CURRENT_TIMESTAMP
                    WHERE path=? AND status IN ('detected','cleaned','review')""", (algorithm, path)
                )

    def begin(self, path, file_hash, size, config_hash):
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO tasks(path,file_hash,file_size,config_hash,status) "
                "VALUES (?,?,?,?,'pending')", (path, file_hash, size, config_hash)
            )

    def finish(self, path, status, elapsed, *, error=None, notes=None, stats=None):
        stats = stats or {}
        with self.connection:
            self.connection.execute(
                """UPDATE tasks SET status=?, elapsed_s=?, error=?, notes=?, width=?,
                height=?, channels=?, ocr_count=?, telemetry_count=?, red_box_count=?,
                mask_ratio=?, mask_sha256=?, updated_at=CURRENT_TIMESTAMP WHERE path=?""",
                (status, elapsed, error, notes, *(stats.get(key) for key in (
                    "width", "height", "channels", "ocr_count", "telemetry_count",
                    "red_box_count", "mask_ratio", "mask_sha256"
                )), path)
            )

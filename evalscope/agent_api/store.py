"""Durable SQLite snapshots for unified Agent API jobs.

The store keeps lifecycle snapshots, idempotency mappings, per-unit results,
execution attempts, and leases without persisting resolved secret values.
"""

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional


class IdempotencyConflictError(ValueError):
    """Raised when one key is reused with a different normalized request."""


class JobStore:
    """Small transactional store for job, request, and benchmark snapshots."""

    SCHEMA_VERSION = 4

    def __init__(self, path: str):
        self.path = Path(path).expanduser()
        parent_existed = self.path.parent.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not parent_existed:
            try:
                self.path.parent.chmod(0o700)
            except OSError:
                pass
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA foreign_keys = ON')
        connection.execute('PRAGMA busy_timeout = 30000')
        try:
            yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute('PRAGMA journal_mode = WAL')
            connection.execute('PRAGMA synchronous = FULL')
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    job_json TEXT NOT NULL,
                    run_root TEXT NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_units (
                    job_id TEXT NOT NULL,
                    benchmark_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (job_id, benchmark_id),
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_status
                    ON jobs(json_extract(job_json, '$.status'));

                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    caller_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (caller_id, idempotency_key),
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS job_attempts (
                    job_id TEXT NOT NULL, attempt INTEGER NOT NULL, owner_id TEXT NOT NULL,
                    status TEXT NOT NULL, started_at TEXT NOT NULL, heartbeat_at REAL NOT NULL,
                    ended_at TEXT, reason TEXT, PRIMARY KEY (job_id, attempt),
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS job_leases (
                    job_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL,
                    expires_at REAL NOT NULL, updated_at REAL NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS job_unit_results (
                    job_id TEXT NOT NULL, benchmark_id TEXT NOT NULL,
                    result_json TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY (job_id, benchmark_id),
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );
                """
            )
            connection.execute(f'PRAGMA user_version = {self.SCHEMA_VERSION}')
            connection.commit()
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def create_job(
        self,
        *,
        job: dict,
        request: dict,
        run_root: str,
        caller_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        request_hash: Optional[str] = None,
    ) -> tuple[str, bool]:
        """Persist a new job and all of its benchmark units atomically."""

        idempotency_values = (caller_id, idempotency_key, request_hash)
        if any(value is not None for value in idempotency_values) and not all(
            value is not None for value in idempotency_values
        ):
            raise ValueError('caller_id, idempotency_key, and request_hash must be provided together')

        job_json = json.dumps(job, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        request_json = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        with self._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            if idempotency_key is not None:
                existing = connection.execute(
                    """
                    SELECT job_id, request_hash FROM idempotency_keys
                    WHERE caller_id = ? AND idempotency_key = ?
                    """,
                    (caller_id, idempotency_key),
                ).fetchone()
                if existing is not None:
                    if existing['request_hash'] != request_hash:
                        raise IdempotencyConflictError(
                            f'idempotency key {idempotency_key!r} was already used for a different request'
                        )
                    return existing['job_id'], False
            connection.execute(
                """
                INSERT INTO jobs (
                    job_id, task_type, request_json, job_json, run_root,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job['job_id'],
                    job['task_type'],
                    request_json,
                    job_json,
                    run_root,
                    job['created_at'],
                    job['updated_at'],
                ),
            )
            for state in job.get('benchmarks', []):
                connection.execute(
                    """
                    INSERT INTO job_units (
                        job_id, benchmark_id, state_json, updated_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        job['job_id'],
                        state['benchmark_id'],
                        json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(',', ':')),
                        job['updated_at'],
                    ),
                )
            if idempotency_key is not None:
                connection.execute(
                    """
                    INSERT INTO idempotency_keys (
                        caller_id, idempotency_key, request_hash, job_id, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (caller_id, idempotency_key, request_hash, job['job_id'], job['created_at']),
                )
            connection.commit()
        return job['job_id'], True

    def save_job(self, job: dict) -> None:
        """Replace one lifecycle snapshot and its benchmark states atomically."""

        job_json = json.dumps(job, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        with self._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            cursor = connection.execute(
                'UPDATE jobs SET job_json = ?, updated_at = ? WHERE job_id = ?',
                (job_json, job['updated_at'], job['job_id']),
            )
            if cursor.rowcount != 1:
                raise KeyError(f'unknown job_id: {job["job_id"]}')
            for state in job.get('benchmarks', []):
                connection.execute(
                    """
                    INSERT INTO job_units (job_id, benchmark_id, state_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(job_id, benchmark_id) DO UPDATE SET
                        state_json = excluded.state_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        job['job_id'],
                        state['benchmark_id'],
                        json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(',', ':')),
                        job['updated_at'],
                    ),
                )
            connection.commit()

    def set_cancel_requested(self, job_id: str, requested: bool = True) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                'UPDATE jobs SET cancel_requested = ? WHERE job_id = ?',
                (int(requested), job_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f'unknown job_id: {job_id}')
            connection.commit()

    def set_unit_cancel_requested(self, job_id: str, benchmark_id: str, requested: bool = True) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE job_units SET cancel_requested = ?
                WHERE job_id = ? AND benchmark_id = ?
                """,
                (int(requested), job_id, benchmark_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f'unknown benchmark {benchmark_id!r} for job {job_id}')
            connection.commit()

    def load_jobs(self) -> list[dict]:
        """Return durable records needed to rebuild an in-memory manager."""

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT job_id, task_type, request_json, job_json, run_root,
                       cancel_requested
                FROM jobs ORDER BY created_at, job_id
                """
            ).fetchall()
            records = []
            for row in rows:
                cancelled_units = connection.execute(
                    """
                    SELECT benchmark_id FROM job_units
                    WHERE job_id = ? AND cancel_requested = 1
                    ORDER BY benchmark_id
                    """,
                    (row['job_id'],),
                ).fetchall()
                records.append(
                    {
                        'job_id': row['job_id'],
                        'task_type': row['task_type'],
                        'request': json.loads(row['request_json']),
                        'job': json.loads(row['job_json']),
                        'run_root': row['run_root'],
                        'cancel_requested': bool(row['cancel_requested']),
                        'cancelled_units': [item['benchmark_id'] for item in cancelled_units],
                        'unit_results': self.load_unit_results(row['job_id'], connection=connection),
                    }
                )
            return records

    def get_record(self, job_id: str) -> Optional[dict]:
        return next((record for record in self.load_jobs() if record['job_id'] == job_id), None)

    def lookup_idempotency_key(self, caller_id: str, idempotency_key: str) -> Optional[str]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT job_id FROM idempotency_keys
                WHERE caller_id = ? AND idempotency_key = ?
                """,
                (caller_id, idempotency_key),
            ).fetchone()
        return row['job_id'] if row is not None else None

    def resolve_idempotency_key(
        self,
        caller_id: str,
        idempotency_key: str,
        request_hash: str,
    ) -> Optional[str]:
        """Return a compatible prior job or reject incompatible key reuse."""

        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT job_id, request_hash FROM idempotency_keys
                WHERE caller_id = ? AND idempotency_key = ?
                """,
                (caller_id, idempotency_key),
            ).fetchone()
        if row is None:
            return None
        if row['request_hash'] != request_hash:
            raise IdempotencyConflictError(
                f'idempotency key {idempotency_key!r} was already used for a different request'
            )
        return row['job_id']

    def save_unit_result(self, job_id: str, benchmark_id: str, result: dict, updated_at: str) -> None:
        payload = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO job_unit_results (job_id, benchmark_id, result_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id, benchmark_id) DO UPDATE SET
                    result_json=excluded.result_json, updated_at=excluded.updated_at""",
                (job_id, benchmark_id, payload, updated_at),
            )
            connection.commit()

    def load_unit_results(self, job_id: str, *, connection=None) -> dict[str, dict]:
        owns_connection = connection is None
        if owns_connection:
            context = self._connection()
            connection = context.__enter__()
        try:
            rows = connection.execute(
                'SELECT benchmark_id, result_json FROM job_unit_results WHERE job_id = ? ORDER BY benchmark_id',
                (job_id,),
            ).fetchall()
            return {row['benchmark_id']: json.loads(row['result_json']) for row in rows}
        finally:
            if owns_connection:
                context.__exit__(None, None, None)

    def acquire_lease(self, job_id: str, owner_id: str, ttl_seconds: float) -> bool:
        """Atomically acquire an absent, expired, or already-owned job lease."""
        now = time.time()
        with self._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            row = connection.execute(
                'SELECT owner_id, expires_at FROM job_leases WHERE job_id = ?', (job_id,)
            ).fetchone()
            if row is not None and row['owner_id'] != owner_id and row['expires_at'] > now:
                return False
            connection.execute(
                """INSERT INTO job_leases (job_id, owner_id, expires_at, updated_at) VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET owner_id=excluded.owner_id, expires_at=excluded.expires_at, updated_at=excluded.updated_at""",
                (job_id, owner_id, now + ttl_seconds, now),
            )
            connection.commit()
        return True

    def renew_lease(self, job_id: str, owner_id: str, ttl_seconds: float) -> bool:
        now = time.time()
        with self._connection() as connection:
            cursor = connection.execute(
                """UPDATE job_leases SET expires_at = ?, updated_at = ?
                WHERE job_id = ? AND owner_id = ? AND expires_at > ?""",
                (now + ttl_seconds, now, job_id, owner_id, now),
            )
            connection.commit()
        return cursor.rowcount == 1

    def release_lease(self, job_id: str, owner_id: str) -> None:
        with self._connection() as connection:
            connection.execute('DELETE FROM job_leases WHERE job_id = ? AND owner_id = ?', (job_id, owner_id))
            connection.commit()

    def lease_seconds_remaining(self, job_id: str) -> float:
        with self._connection() as connection:
            row = connection.execute('SELECT expires_at FROM job_leases WHERE job_id = ?', (job_id,)).fetchone()
        return max(0.0, float(row['expires_at']) - time.time()) if row is not None else 0.0

    def start_attempt(self, job_id: str, owner_id: str, started_at: str) -> int:
        with self._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            row = connection.execute(
                'SELECT COALESCE(MAX(attempt), 0) AS value FROM job_attempts WHERE job_id = ?', (job_id,)
            ).fetchone()
            attempt = int(row['value']) + 1
            connection.execute(
                """INSERT INTO job_attempts (job_id, attempt, owner_id, status, started_at, heartbeat_at)
                VALUES (?, ?, ?, 'running', ?, ?)""",
                (job_id, attempt, owner_id, started_at, time.time()),
            )
            connection.commit()
        return attempt

    def heartbeat_attempt(self, job_id: str, attempt: int, owner_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                """UPDATE job_attempts SET heartbeat_at = ?
                WHERE job_id = ? AND attempt = ? AND owner_id = ? AND status = 'running'""",
                (time.time(), job_id, attempt, owner_id),
            )
            connection.commit()
        return cursor.rowcount == 1

    def finish_attempt(
        self, job_id: str, attempt: int, owner_id: str, status: str, ended_at: str, reason: Optional[str] = None
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """UPDATE job_attempts SET status = ?, ended_at = ?, reason = ?, heartbeat_at = ?
                WHERE job_id = ? AND attempt = ? AND owner_id = ?""",
                (status, ended_at, reason, time.time(), job_id, attempt, owner_id),
            )
            connection.commit()

    def interrupt_running_attempts(self, job_id: str, ended_at: str, reason: str) -> None:
        with self._connection() as connection:
            connection.execute(
                """UPDATE job_attempts SET status = 'interrupted', ended_at = ?, reason = ?
                WHERE job_id = ? AND status = 'running'""",
                (ended_at, reason, job_id),
            )
            connection.commit()

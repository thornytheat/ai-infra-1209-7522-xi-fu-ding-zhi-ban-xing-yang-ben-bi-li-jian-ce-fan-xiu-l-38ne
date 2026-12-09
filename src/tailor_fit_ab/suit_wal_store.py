"""SQLite WAL storage with BEGIN IMMEDIATE optimistic locking and fallback recovery."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


class RevisionConflictError(RuntimeError):
    """Raised when an experiment state mutation supplies a stale expected_rev."""


class StorageContractError(ValueError):
    """Raised when persisted record arguments fail validation."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SuitWalStore:
    """Thread-safe SQLite WAL backend for experiment states and hash-chained ledger frames."""

    def __init__(self, db_path: str | Path) -> None:
        self.requested_db_path = Path(db_path)
        self.active_db_path: Path = self.requested_db_path
        self.degraded_storage: bool = False
        self.fallback_reason: str = ""
        self._init_storage_target()
        self._bootstrap_schema()

    def _connect(self, target: Path) -> sqlite3.Connection:
        conn = sqlite3.connect(str(target), timeout=10.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_storage_target(self) -> None:
        try:
            self.requested_db_path.parent.mkdir(parents=True, exist_ok=True)
            probe = self._connect(self.requested_db_path)
            probe.execute("SELECT 1;")
            probe.close()
            self.active_db_path = self.requested_db_path
        except (OSError, sqlite3.Error) as exc:
            digest = hashlib.sha256(str(self.requested_db_path).encode("utf-8")).hexdigest()[:12]
            fallback_dir = Path(tempfile.gettempdir()) / "tailor_fit_ab_fallback"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            fallback_file = fallback_dir / f"suit_store_{digest}.sqlite3"
            probe = self._connect(fallback_file)
            probe.execute("SELECT 1;")
            probe.close()
            self.active_db_path = fallback_file
            self.degraded_storage = True
            self.fallback_reason = f"{type(exc).__name__}: {exc}"

    def _bootstrap_schema(self) -> None:
        conn = self._connect(self.active_db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS suit_exp_catalog (
                    exp_id TEXT PRIMARY KEY,
                    layer_id TEXT NOT NULL,
                    exclusivity_domain TEXT NOT NULL,
                    status TEXT NOT NULL,
                    rev_no INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    active_block TEXT NOT NULL,
                    guardrail_cap REAL NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS suit_state_mutations (
                    mutation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    exp_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    prev_rev INTEGER NOT NULL,
                    new_rev INTEGER NOT NULL,
                    prev_status TEXT NOT NULL,
                    new_status TEXT NOT NULL,
                    prev_config_hash TEXT NOT NULL,
                    new_config_hash TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    mutated_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS suit_ledger_frames (
                    seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    order_id TEXT NOT NULL,
                    exp_id TEXT NOT NULL,
                    block_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS suit_runtime_meta (
                    meta_key TEXT PRIMARY KEY,
                    meta_value TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS suit_ledger_vouchers (
                    voucher TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    seq_no INTEGER NOT NULL,
                    entry_hash TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL
                );
                """
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def seed_experiments(self, rows: Sequence[dict[str, Any]], config_hash: str) -> None:
        now = utc_now_iso()
        conn = self._connect(self.active_db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            for item in rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO suit_exp_catalog (
                        exp_id, layer_id, exclusivity_domain, status, rev_no,
                        config_hash, active_block, guardrail_cap, updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        str(item["exp_id"]),
                        str(item["layer_id"]),
                        str(item["exclusivity_domain"]),
                        str(item.get("status", "ACTIVE")),
                        int(item.get("rev_no", 1)),
                        config_hash,
                        str(item["pattern_block"]),
                        float(item.get("guardrail_cap", 0.085)),
                        now,
                    ),
                )
            conn.execute(
                """
                INSERT OR IGNORE INTO suit_runtime_meta (meta_key, meta_value, updated_utc)
                VALUES ('global_config_hash', ?, ?);
                """,
                (config_hash, now),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_global_config_hash(self) -> str:
        conn = self._connect(self.active_db_path)
        try:
            row = conn.execute(
                "SELECT meta_value FROM suit_runtime_meta WHERE meta_key = 'global_config_hash';"
            ).fetchone()
            return str(row["meta_value"]) if row else "seed"
        finally:
            conn.close()

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        conn = self._connect(self.active_db_path)
        try:
            row = conn.execute(
                "SELECT * FROM suit_exp_catalog WHERE exp_id = ?;",
                (exp_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_experiments(self) -> list[dict[str, Any]]:
        conn = self._connect(self.active_db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM suit_exp_catalog ORDER BY layer_id ASC, exp_id ASC;"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def transition_experiment_atomic(
        self,
        exp_id: str,
        action: str,
        expected_rev: int,
        new_status: str,
        new_block: str,
        new_guardrail_cap: float | None,
        actor: str,
        reason: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        conn = self._connect(self.active_db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT * FROM suit_exp_catalog WHERE exp_id = ?;",
                (exp_id,),
            ).fetchone()
            if row is None:
                raise StorageContractError(f"Unknown experiment exp_id: {exp_id}")

            current_rev = int(row["rev_no"])
            if current_rev != expected_rev:
                raise RevisionConflictError(
                    f"Stale revision for {exp_id}: expected_rev={expected_rev}, current_rev={current_rev}"
                )

            meta_row = conn.execute(
                "SELECT meta_value FROM suit_runtime_meta WHERE meta_key = 'global_config_hash';"
            ).fetchone()
            prev_global_hash = str(meta_row["meta_value"]) if meta_row else str(row["config_hash"])
            next_rev = current_rev + 1
            eff_cap = float(row["guardrail_cap"]) if new_guardrail_cap is None else float(new_guardrail_cap)

            digest_seed = json.dumps(
                {
                    "prev_hash": prev_global_hash,
                    "exp_id": exp_id,
                    "action": action,
                    "rev_no": next_rev,
                    "status": new_status,
                    "active_block": new_block,
                    "guardrail_cap": round(eff_cap, 6),
                },
                sort_keys=True,
            )
            next_global_hash = hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()[:24]

            conn.execute(
                """
                UPDATE suit_exp_catalog
                SET status = ?, rev_no = ?, config_hash = ?, active_block = ?,
                    guardrail_cap = ?, updated_utc = ?
                WHERE exp_id = ?;
                """,
                (new_status, next_rev, next_global_hash, new_block, eff_cap, now, exp_id),
            )
            conn.execute(
                """
                INSERT INTO suit_state_mutations (
                    exp_id, action, prev_rev, new_rev, prev_status, new_status,
                    prev_config_hash, new_config_hash, actor, reason, mutated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    exp_id,
                    action,
                    current_rev,
                    next_rev,
                    str(row["status"]),
                    new_status,
                    prev_global_hash,
                    next_global_hash,
                    actor,
                    reason,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO suit_runtime_meta (meta_key, meta_value, updated_utc)
                VALUES ('global_config_hash', ?, ?)
                ON CONFLICT(meta_key) DO UPDATE SET
                    meta_value = excluded.meta_value,
                    updated_utc = excluded.updated_utc;
                """,
                (next_global_hash, now),
            )
            conn.execute("COMMIT;")
            return {
                "exp_id": exp_id,
                "previous_status": str(row["status"]),
                "new_status": new_status,
                "previous_rev": current_rev,
                "new_rev": next_rev,
                "previous_config_hash": prev_global_hash,
                "new_config_hash": next_global_hash,
                "active_block": new_block,
                "guardrail_cap": eff_cap,
            }
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def append_ledger_frame(
        self,
        event_type: str,
        order_id: str,
        exp_id: str,
        block_id: str,
        config_hash: str,
        payload_dict: dict[str, Any],
        voucher: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Append one hash-chained ledger frame, optionally with an idempotency voucher.

        A retried submission that reuses the same ``voucher`` resolves to the
        originally recorded frame instead of appending a duplicate, so a
        timed-out batch retry takes effect exactly once.
        """
        now = utc_now_iso()
        payload_json = json.dumps(payload_dict, sort_keys=True, ensure_ascii=False)
        conn = self._connect(self.active_db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            if voucher is not None:
                existing = conn.execute(
                    "SELECT seq_no, entry_hash FROM suit_ledger_vouchers WHERE voucher = ?;",
                    (voucher,),
                ).fetchone()
                if existing is not None:
                    replay = conn.execute(
                        "SELECT * FROM suit_ledger_frames WHERE seq_no = ?;",
                        (int(existing["seq_no"]),),
                    ).fetchone()
                    conn.execute("COMMIT;")
                    if replay is None:
                        raise StorageContractError(
                            f"Voucher {voucher} references a missing ledger frame"
                        )
                    frame = dict(replay)
                    frame["idempotent_replay"] = True
                    frame["voucher"] = voucher
                    return frame

            last = conn.execute(
                "SELECT seq_no, entry_hash FROM suit_ledger_frames ORDER BY seq_no DESC LIMIT 1;"
            ).fetchone()
            prev_hash = str(last["entry_hash"]) if last else "GENESIS_0000000000000000"
            next_seq = (int(last["seq_no"]) + 1) if last else 1

            hash_body = json.dumps(
                {
                    "seq_no": next_seq,
                    "event_type": event_type,
                    "order_id": order_id,
                    "exp_id": exp_id,
                    "block_id": block_id,
                    "config_hash": config_hash,
                    "payload_json": payload_json,
                    "recorded_utc": now,
                    "prev_hash": prev_hash,
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            entry_hash = hashlib.sha256(hash_body.encode("utf-8")).hexdigest()

            conn.execute(
                """
                INSERT INTO suit_ledger_frames (
                    seq_no, event_type, order_id, exp_id, block_id,
                    config_hash, payload_json, recorded_utc, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    next_seq,
                    event_type,
                    order_id,
                    exp_id,
                    block_id,
                    config_hash,
                    payload_json,
                    now,
                    prev_hash,
                    entry_hash,
                ),
            )
            if voucher is not None:
                conn.execute(
                    """
                    INSERT INTO suit_ledger_vouchers (
                        voucher, batch_id, seq_no, entry_hash, recorded_utc
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (voucher, batch_id or "", next_seq, entry_hash, now),
                )
            conn.execute("COMMIT;")
            return {
                "seq_no": next_seq,
                "event_type": event_type,
                "order_id": order_id,
                "exp_id": exp_id,
                "block_id": block_id,
                "config_hash": config_hash,
                "payload_json": payload_json,
                "recorded_utc": now,
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
                "idempotent_replay": False,
                "voucher": voucher,
            }
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def fetch_ledger_frames(self, limit: int = 500) -> list[dict[str, Any]]:
        conn = self._connect(self.active_db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM suit_ledger_frames ORDER BY seq_no ASC LIMIT ?;",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

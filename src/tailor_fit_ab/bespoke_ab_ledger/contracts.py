"""Contracts for hash-chained bespoke assignment and breaker-trip ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


GENESIS_ANCHOR = "GENESIS_0000000000000000"


class LedgerIntegrityError(RuntimeError):
    """Raised when ledger hash-chain verification or atomic export fails."""


@dataclass(frozen=True)
class LedgerRecord:
    seq_no: int
    event_type: str
    order_id: str
    exp_id: str
    block_id: str
    config_hash: str
    payload: dict[str, Any]
    recorded_utc: str
    prev_hash: str
    entry_hash: str
    voucher: str | None = None
    idempotent_replay: bool = False
    stale_fenced: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_no": self.seq_no,
            "event_type": self.event_type,
            "order_id": self.order_id,
            "exp_id": self.exp_id,
            "block_id": self.block_id,
            "config_hash": self.config_hash,
            "payload": dict(self.payload),
            "recorded_utc": self.recorded_utc,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "voucher": self.voucher,
            "idempotent_replay": self.idempotent_replay,
            "stale_fenced": self.stale_fenced,
        }


@dataclass(frozen=True)
class ChainAuditResult:
    valid: bool
    total_records: int
    broken_seq: int | None
    head_hash: str
    config_hash: str
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_records": self.total_records,
            "broken_seq": self.broken_seq,
            "head_hash": self.head_hash,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
        }


@dataclass(frozen=True)
class ExportSnapshotReceipt:
    output_path: str
    record_count: int
    snapshot_sha256: str
    config_hash: str
    atomic_verified: bool
    chain_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "record_count": self.record_count,
            "snapshot_sha256": self.snapshot_sha256,
            "config_hash": self.config_hash,
            "atomic_verified": self.atomic_verified,
            "chain_valid": self.chain_valid,
        }

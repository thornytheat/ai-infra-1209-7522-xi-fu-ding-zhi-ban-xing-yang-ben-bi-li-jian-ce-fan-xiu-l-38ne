"""Hash-chained A-B assignment & breaker-trip ledger with atomic fsync + os.replace export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from tailor_fit_ab.bespoke_ab_ledger.contracts import (
    GENESIS_ANCHOR,
    ChainAuditResult,
    ExportSnapshotReceipt,
    LedgerIntegrityError,
    LedgerRecord,
)


class LedgerBackingStore(Protocol):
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
    ) -> dict[str, Any]: ...

    def fetch_ledger_frames(self, limit: int = 500) -> list[dict[str, Any]]: ...


def compute_voucher_id(batch_id: str, order_id: str, event_type: str) -> str:
    """Stable idempotency voucher for a batch submission retried after a timeout."""
    body = json.dumps(
        {"batch_id": batch_id, "order_id": order_id, "event_type": event_type},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]


def compute_frame_hash(
    seq_no: int,
    event_type: str,
    order_id: str,
    exp_id: str,
    block_id: str,
    config_hash: str,
    payload_json: str,
    recorded_utc: str,
    prev_hash: str,
) -> str:
    body = json.dumps(
        {
            "seq_no": seq_no,
            "event_type": event_type,
            "order_id": order_id,
            "exp_id": exp_id,
            "block_id": block_id,
            "config_hash": config_hash,
            "payload_json": payload_json,
            "recorded_utc": recorded_utc,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class BespokeAbLedger:
    """Appends, verifies, caches, and atomically exports SHA-256 chained audit records."""

    def __init__(self, store: LedgerBackingStore | None = None) -> None:
        self._store = store
        self._memory_frames: list[dict[str, Any]] = []
        self._memory_vouchers: dict[str, dict[str, Any]] = {}
        self._summary_cache: dict[str, ChainAuditResult] = {}
        self._active_config_hash: str = ""
        self._invalidation_count: int = 0

    @property
    def cache_size(self) -> int:
        return len(self._summary_cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        cleared = len(self._summary_cache)
        self._summary_cache.clear()
        if new_config_hash is not None:
            self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return cleared

    def record_event(
        self,
        event_type: str,
        order_id: str,
        exp_id: str,
        block_id: str,
        config_hash: str,
        payload: dict[str, Any],
        voucher: str | None = None,
        batch_id: str | None = None,
    ) -> LedgerRecord:
        """Append a chained record; a retried ``voucher`` replays the original record.

        The voucher keeps a timed-out batch retry idempotent: the second
        submission returns the first record (same seq_no/entry_hash) rather than
        appending a duplicate frame.
        """
        if not event_type.strip() or not order_id.strip():
            raise LedgerIntegrityError("event_type and order_id must be non-empty")

        self._summary_cache.clear()
        self._active_config_hash = config_hash

        if voucher is not None and self._store is None:
            replay = self._memory_vouchers.get(voucher)
            if replay is not None:
                parsed_payload = json.loads(replay["payload_json"])
                return LedgerRecord(
                    seq_no=int(replay["seq_no"]),
                    event_type=str(replay["event_type"]),
                    order_id=str(replay["order_id"]),
                    exp_id=str(replay["exp_id"]),
                    block_id=str(replay["block_id"]),
                    config_hash=str(replay["config_hash"]),
                    payload=parsed_payload,
                    recorded_utc=str(replay["recorded_utc"]),
                    prev_hash=str(replay["prev_hash"]),
                    entry_hash=str(replay["entry_hash"]),
                    voucher=voucher,
                    idempotent_replay=True,
                )

        if self._store is not None:
            raw = self._store.append_ledger_frame(
                event_type=event_type,
                order_id=order_id,
                exp_id=exp_id,
                block_id=block_id,
                config_hash=config_hash,
                payload_dict=payload,
                voucher=voucher,
                batch_id=batch_id,
            )
            parsed_payload = json.loads(raw["payload_json"])
            replayed = bool(raw.get("idempotent_replay", False))
        else:
            prev_hash = self._memory_frames[-1]["entry_hash"] if self._memory_frames else GENESIS_ANCHOR
            seq_no = len(self._memory_frames) + 1
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            entry_hash = compute_frame_hash(
                seq_no=seq_no,
                event_type=event_type,
                order_id=order_id,
                exp_id=exp_id,
                block_id=block_id,
                config_hash=config_hash,
                payload_json=payload_json,
                recorded_utc=now,
                prev_hash=prev_hash,
            )
            raw = {
                "seq_no": seq_no,
                "event_type": event_type,
                "order_id": order_id,
                "exp_id": exp_id,
                "block_id": block_id,
                "config_hash": config_hash,
                "payload_json": payload_json,
                "recorded_utc": now,
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
            }
            self._memory_frames.append(raw)
            if voucher is not None:
                self._memory_vouchers[voucher] = raw
            parsed_payload = dict(payload)
            replayed = False

        return LedgerRecord(
            seq_no=int(raw["seq_no"]),
            event_type=str(raw["event_type"]),
            order_id=str(raw["order_id"]),
            exp_id=str(raw["exp_id"]),
            block_id=str(raw["block_id"]),
            config_hash=str(raw["config_hash"]),
            payload=parsed_payload,
            recorded_utc=str(raw["recorded_utc"]),
            prev_hash=str(raw["prev_hash"]),
            entry_hash=str(raw["entry_hash"]),
            voucher=voucher,
            idempotent_replay=replayed,
            stale_fenced=bool(parsed_payload.get("stale_fenced", False)),
        )

    def _raw_frames(self, limit: int = 1000) -> list[dict[str, Any]]:
        if self._store is not None:
            return self._store.fetch_ledger_frames(limit=limit)
        return list(self._memory_frames[:limit])

    def list_records(self, limit: int = 500) -> list[LedgerRecord]:
        records: list[LedgerRecord] = []
        for raw in self._raw_frames(limit=limit):
            records.append(
                LedgerRecord(
                    seq_no=int(raw["seq_no"]),
                    event_type=str(raw["event_type"]),
                    order_id=str(raw["order_id"]),
                    exp_id=str(raw["exp_id"]),
                    block_id=str(raw["block_id"]),
                    config_hash=str(raw["config_hash"]),
                    payload=json.loads(raw["payload_json"]),
                    recorded_utc=str(raw["recorded_utc"]),
                    prev_hash=str(raw["prev_hash"]),
                    entry_hash=str(raw["entry_hash"]),
                    voucher=raw.get("voucher"),
                    stale_fenced=bool(raw.get("stale_fenced", False)),
                )
            )
        return records

    def verify_chain(self, config_hash: str = "seed") -> ChainAuditResult:
        if self._active_config_hash and self._active_config_hash != config_hash:
            self._summary_cache.clear()
        self._active_config_hash = config_hash

        cached = self._summary_cache.get(config_hash)
        if cached is not None:
            return ChainAuditResult(
                valid=cached.valid,
                total_records=cached.total_records,
                broken_seq=cached.broken_seq,
                head_hash=cached.head_hash,
                config_hash=cached.config_hash,
                cache_hit=True,
            )

        frames = self._raw_frames(limit=5000)
        expected_prev = GENESIS_ANCHOR
        broken_seq: int | None = None
        head_hash = GENESIS_ANCHOR
        for raw in frames:
            seq_no = int(raw["seq_no"])
            if str(raw["prev_hash"]) != expected_prev:
                broken_seq = seq_no
                break
            recomputed = compute_frame_hash(
                seq_no=seq_no,
                event_type=str(raw["event_type"]),
                order_id=str(raw["order_id"]),
                exp_id=str(raw["exp_id"]),
                block_id=str(raw["block_id"]),
                config_hash=str(raw["config_hash"]),
                payload_json=str(raw["payload_json"]),
                recorded_utc=str(raw["recorded_utc"]),
                prev_hash=str(raw["prev_hash"]),
            )
            if recomputed != str(raw["entry_hash"]):
                broken_seq = seq_no
                break
            expected_prev = recomputed
            head_hash = recomputed

        result = ChainAuditResult(
            valid=(broken_seq is None),
            total_records=len(frames),
            broken_seq=broken_seq,
            head_hash=head_hash,
            config_hash=config_hash,
            cache_hit=False,
        )
        self._summary_cache[config_hash] = result
        return result

    def export_atomic_json(self, output_path: str | Path, config_hash: str = "seed") -> ExportSnapshotReceipt:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        audit = self.verify_chain(config_hash=config_hash)
        records = [rec.to_dict() for rec in self.list_records(limit=5000)]

        document = {
            "schema": "tailor_fit_ab.ledger_snapshot.v1",
            "config_hash": config_hash,
            "chain_audit": audit.to_dict(),
            "records": records,
        }
        serialized = json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        encoded = serialized.encode("utf-8")
        snapshot_sha256 = hashlib.sha256(encoded).hexdigest()

        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_name = tmp_file.name
                tmp_file.write(encoded)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_name, target)
            tmp_name = None
        finally:
            if tmp_name is not None and os.path.exists(tmp_name):
                os.unlink(tmp_name)

        return ExportSnapshotReceipt(
            output_path=str(target),
            record_count=len(records),
            snapshot_sha256=snapshot_sha256,
            config_hash=config_hash,
            atomic_verified=True,
            chain_valid=audit.valid,
        )

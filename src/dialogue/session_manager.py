"""SQLite-backed multi-turn dialogue state and session manager."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from pydantic import BaseModel

from .state_schema import DialogueState, SafetySlots, TurnRecord

# Canonical mapping from extracted entity keys (including common aliases) to stored fields.
_ENTITY_FIELD_ALIASES: dict[str, str] = {
    "charger_id": "active_charger_id",
    "active_charger_id": "active_charger_id",
    "fault_code": "active_fault_code",
    "active_fault_code": "active_fault_code",
    "insulation_resistance_megohm": "insulation_resistance_megohm",
    "rcd_ground_fault_test": "rcd_ground_fault_test",
    "connector_thermal_check": "connector_thermal_check",
}

_SAFETY_SLOT_FIELDS: tuple[str, ...] = (
    "insulation_resistance_megohm",
    "rcd_ground_fault_test",
    "connector_thermal_check",
)

_SAFETY_SLOT_PROMPTS: dict[str, str] = {
    "insulation_resistance_megohm": "insulation resistance measurement (in MΩ)",
    "rcd_ground_fault_test": "RCD ground fault test result (PASSED/FAILED)",
    "connector_thermal_check": "connector thermal check result (PASSED/FAILED)",
}

# Intents that do not target a specific charger.
_CHARGER_AGNOSTIC_INTENTS: frozenset[str] = frozenset(
    {
        "greeting",
        "help",
        "chitchat",
        "general_inquiry",
        "general_question",
        "list_chargers",
        "fleet_summary",
        "fleet_status",
        "list_faults",
    }
)

# Exact intent names or substrings indicating a safety-gated operational transition.
_SAFETY_GATED_INTENTS: frozenset[str] = frozenset(
    {
        "mark_operational",
        "set_operational",
        "transition_operational",
        "approve_operational",
        "return_to_service",
        "restore_service",
        "resume_operation",
        "resume_service",
        "recommission",
        "clear_fault",
        "safety_clearance",
        "safety_gate_check",
        "enable_charger",
    }
)

_SAFETY_GATED_KEYWORDS: tuple[str, ...] = (
    "operational",
    "return_to_service",
    "restore",
    "recommission",
    "clear_fault",
    "safety_clearance",
    "safety_gate",
    "resume_service",
    "resume_operation",
    "bring_online",
)


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _is_non_empty(value: Any) -> bool:
    """Return True if value is neither None nor a blank string."""
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def _format_list(items: list[str]) -> str:
    """Format a list of strings as a natural English list."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _is_safety_gated_intent(normalized_intent: str) -> bool:
    """Return True if the intent requires all safety verification slots."""
    if normalized_intent in _SAFETY_GATED_INTENTS:
        return True
    return any(keyword in normalized_intent for keyword in _SAFETY_GATED_KEYWORDS)


class SessionManager:
    """Manages persistent multi-turn dialogue state in SQLite."""

    def __init__(self, db_path: str | os.PathLike[str]) -> None:
        if not db_path or not str(db_path).strip():
            raise ValueError("db_path must be a non-empty SQLite database path or ':memory:'.")
        self.db_path = str(db_path)
        self._memory_conn: Optional[sqlite3.Connection] = None

        if self.db_path != ":memory:":
            parent = Path(self.db_path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_conn = sqlite3.connect(":memory:")
            self._memory_conn.row_factory = sqlite3.Row

        self._init_db()

    def close(self) -> None:
        """Close the persistent in-memory SQLite connection, if one is open."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._memory_conn is not None:
            conn = self._memory_conn
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Create sessions and turns tables if they do not already exist."""
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    active_charger_id TEXT,
                    active_fault_code TEXT,
                    insulation_resistance_megohm REAL,
                    rcd_ground_fault_test TEXT,
                    connector_thermal_check TEXT,
                    pending_clarification TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    detected_intent TEXT,
                    tool_status TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_turns_session_id
                    ON turns(session_id, id);
                """
            )

    def _validate_session_id(self, session_id: str) -> str:
        cleaned = session_id.strip() if isinstance(session_id, str) else ""
        if not cleaned:
            raise ValueError("session_id must be a non-empty string.")
        return cleaned

    def _load_session(self, conn: sqlite3.Connection, session_id: str) -> Optional[DialogueState]:
        row = conn.execute(
            """
            SELECT
                session_id,
                active_charger_id,
                active_fault_code,
                insulation_resistance_megohm,
                rcd_ground_fault_test,
                connector_thermal_check,
                pending_clarification,
                updated_at
            FROM sessions
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()

        if row is None:
            return None

        turn_rows = conn.execute(
            """
            SELECT role, content, timestamp, detected_intent, tool_status
            FROM turns
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

        history = [
            TurnRecord(
                role=t["role"],
                content=t["content"],
                timestamp=t["timestamp"],
                detected_intent=t["detected_intent"],
                tool_status=t["tool_status"],
            )
            for t in turn_rows
        ]

        return DialogueState(
            session_id=row["session_id"],
            active_charger_id=row["active_charger_id"],
            active_fault_code=row["active_fault_code"],
            slots=SafetySlots(
                insulation_resistance_megohm=row["insulation_resistance_megohm"],
                rcd_ground_fault_test=row["rcd_ground_fault_test"],
                connector_thermal_check=row["connector_thermal_check"],
            ),
            pending_clarification=row["pending_clarification"],
            history=history,
            updated_at=row["updated_at"],
        )

    def _ensure_session(self, conn: sqlite3.Connection, session_id: str) -> DialogueState:
        existing = self._load_session(conn, session_id)
        if existing is not None:
            return existing

        now = _utc_now()
        state = DialogueState(session_id=session_id, updated_at=now)
        conn.execute(
            """
            INSERT INTO sessions (
                session_id,
                active_charger_id,
                active_fault_code,
                insulation_resistance_megohm,
                rcd_ground_fault_test,
                connector_thermal_check,
                pending_clarification,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                state.session_id,
                state.active_charger_id,
                state.active_fault_code,
                state.slots.insulation_resistance_megohm,
                state.slots.rcd_ground_fault_test,
                state.slots.connector_thermal_check,
                state.pending_clarification,
                state.updated_at.isoformat(),
            ),
        )
        return state

    def get_or_create_session(self, session_id: str) -> DialogueState:
        """Fetch an existing session from SQLite or create a fresh one if absent."""
        cleaned_id = self._validate_session_id(session_id)
        with self._connection() as conn:
            return self._ensure_session(conn, cleaned_id)

    def update_slots(
        self,
        session_id: str,
        extracted_entities: Mapping[str, Any] | BaseModel,
        *,
        explicit_correction: bool = False,
    ) -> DialogueState:
        """Merge non-null extracted entities into the session state.

        Previously supplied slot values are retained and never overwritten unless
        explicitly corrected via ``explicit_correction=True`` (as a keyword arg or
        boolean flag in ``extracted_entities``) or listed in
        ``extracted_entities["corrected_fields"]``.
        """
        cleaned_id = self._validate_session_id(session_id)
        raw_entities: dict[str, Any]
        if isinstance(extracted_entities, BaseModel):
            raw_entities = extracted_entities.model_dump()
        elif isinstance(extracted_entities, Mapping):
            raw_entities = dict(extracted_entities)
        else:
            raise TypeError("extracted_entities must be a Mapping or Pydantic BaseModel.")

        # Support optional nested `slots` dictionary or SafetySlots object.
        nested_slots = raw_entities.get("slots")
        if isinstance(nested_slots, BaseModel):
            nested_slots = nested_slots.model_dump()
        if isinstance(nested_slots, Mapping):
            for slot_key, slot_val in nested_slots.items():
                if slot_key not in raw_entities or raw_entities[slot_key] is None:
                    raw_entities[slot_key] = slot_val

        allow_all_overwrites = bool(
            explicit_correction
            or raw_entities.get("explicit_correction") is True
            or raw_entities.get("is_correction") is True
        )

        raw_corrected_fields = raw_entities.get("corrected_fields") or ()
        corrected_canonical_fields: set[str] = set()
        for field_name in raw_corrected_fields:
            canonical = _ENTITY_FIELD_ALIASES.get(str(field_name))
            if canonical is not None:
                corrected_canonical_fields.add(canonical)

        # Normalize incoming candidate updates keyed by canonical field name.
        candidates: dict[str, Any] = {}
        for key, value in raw_entities.items():
            canonical = _ENTITY_FIELD_ALIASES.get(key)
            if canonical is None or not _is_non_empty(value):
                continue
            candidates[canonical] = value

        with self._connection() as conn:
            state = self._ensure_session(conn, cleaned_id)

            current_values: dict[str, Any] = {
                "active_charger_id": state.active_charger_id,
                "active_fault_code": state.active_fault_code,
                "insulation_resistance_megohm": state.slots.insulation_resistance_megohm,
                "rcd_ground_fault_test": state.slots.rcd_ground_fault_test,
                "connector_thermal_check": state.slots.connector_thermal_check,
            }

            merged = dict(current_values)
            updated_any = False

            for field_name, new_value in candidates.items():
                existing_value = current_values[field_name]
                can_overwrite = (
                    existing_value is None
                    or allow_all_overwrites
                    or field_name in corrected_canonical_fields
                )
                if can_overwrite:
                    merged[field_name] = new_value
                    if merged[field_name] != existing_value:
                        updated_any = True

            now = _utc_now()
            updated_state = DialogueState(
                session_id=state.session_id,
                active_charger_id=merged["active_charger_id"],
                active_fault_code=merged["active_fault_code"],
                slots=SafetySlots(
                    insulation_resistance_megohm=merged["insulation_resistance_megohm"],
                    rcd_ground_fault_test=merged["rcd_ground_fault_test"],
                    connector_thermal_check=merged["connector_thermal_check"],
                ),
                pending_clarification=None if updated_any else state.pending_clarification,
                history=state.history,
                updated_at=now,
            )

            conn.execute(
                """
                UPDATE sessions
                SET
                    active_charger_id = ?,
                    active_fault_code = ?,
                    insulation_resistance_megohm = ?,
                    rcd_ground_fault_test = ?,
                    connector_thermal_check = ?,
                    pending_clarification = ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    updated_state.active_charger_id,
                    updated_state.active_fault_code,
                    updated_state.slots.insulation_resistance_megohm,
                    updated_state.slots.rcd_ground_fault_test,
                    updated_state.slots.connector_thermal_check,
                    updated_state.pending_clarification,
                    updated_state.updated_at.isoformat(),
                    updated_state.session_id,
                ),
            )
            return updated_state

    def check_missing_context(
        self,
        session_id: str,
        intent: Optional[str],
    ) -> Optional[str]:
        """Return a targeted clarification question if required context is missing.

        Persists the resulting ``pending_clarification`` (or clears it to ``None``)
        on the session record in SQLite.
        """
        cleaned_id = self._validate_session_id(session_id)
        normalized_intent = (intent or "").strip().lower()

        with self._connection() as conn:
            state = self._ensure_session(conn, cleaned_id)
            clarification: Optional[str] = None

            if normalized_intent in _CHARGER_AGNOSTIC_INTENTS:
                clarification = None
            elif _is_safety_gated_intent(normalized_intent):
                missing_safety = state.slots.missing_fields()
                missing_prompts = [_SAFETY_SLOT_PROMPTS[f] for f in missing_safety]

                if state.active_charger_id is None and missing_prompts:
                    clarification = (
                        "Which charger ID would you like to mark OPERATIONAL (for example, "
                        "CHG-PUN-01)? Please also provide the remaining required safety "
                        f"verification results: {_format_list(missing_prompts)}."
                    )
                elif state.active_charger_id is None:
                    clarification = (
                        "Which charger ID would you like to mark OPERATIONAL "
                        "(for example, CHG-PUN-01)?"
                    )
                elif missing_prompts:
                    clarification = (
                        f"Before charger {state.active_charger_id} can transition to "
                        "OPERATIONAL, please provide the missing safety verification "
                        f"result(s): {_format_list(missing_prompts)}."
                    )
            else:
                # Charger-specific or ambiguous request requires an active charger_id.
                if state.active_charger_id is None:
                    clarification = (
                        "Which charger ID are you referring to (for example, CHG-PUN-01)? "
                        "Please specify the charger ID so I can look up its status and fault details."
                    )

            now = _utc_now()
            conn.execute(
                """
                UPDATE sessions
                SET pending_clarification = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (clarification, now.isoformat(), cleaned_id),
            )
            return clarification

    def append_turn(
        self,
        session_id: str,
        turn_record: TurnRecord | Mapping[str, Any],
    ) -> DialogueState:
        """Append a turn to the session history in SQLite and return the updated state."""
        cleaned_id = self._validate_session_id(session_id)
        record = (
            turn_record
            if isinstance(turn_record, TurnRecord)
            else TurnRecord.model_validate(turn_record)
        )

        with self._connection() as conn:
            self._ensure_session(conn, cleaned_id)
            now = _utc_now()

            conn.execute(
                """
                INSERT INTO turns (
                    session_id,
                    role,
                    content,
                    timestamp,
                    detected_intent,
                    tool_status
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    cleaned_id,
                    record.role,
                    record.content,
                    record.timestamp.isoformat(),
                    record.detected_intent,
                    record.tool_status,
                ),
            )

            conn.execute(
                """
                UPDATE sessions
                SET updated_at = ?
                WHERE session_id = ?
                """,
                (now.isoformat(), cleaned_id),
            )

            updated = self._load_session(conn, cleaned_id)
            assert updated is not None
            return updated

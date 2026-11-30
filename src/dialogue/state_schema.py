"""Pydantic v2 schemas for EV charger fault-triage dialogue state and memory."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

ToolStatus = Literal["SUCCESS", "SIMULATED", "FAILED", "PENDING_APPROVAL"]
TurnRole = Literal["user", "assistant", "system", "tool"]

MIN_INSULATION_RESISTANCE_MEGOHM: float = 100.0
REQUIRED_SAFETY_PASS_VALUE: str = "PASSED"


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _strip_or_none(value: Optional[str]) -> Optional[str]:
    """Normalize blank strings to None and strip surrounding whitespace."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class TurnRecord(BaseModel):
    """Single conversational turn persisted in session history."""

    model_config = ConfigDict(extra="forbid")

    role: TurnRole
    content: str
    timestamp: datetime = Field(default_factory=_utc_now)
    detected_intent: Optional[str] = None
    tool_status: Optional[ToolStatus] = None

    @field_validator("detected_intent", mode="before")
    @classmethod
    def _normalize_intent(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            return _strip_or_none(value)
        return value


class SafetySlots(BaseModel):
    """Safety verification measurements required before marking a charger OPERATIONAL."""

    model_config = ConfigDict(extra="forbid")

    insulation_resistance_megohm: Optional[float] = Field(default=None, ge=0.0)
    rcd_ground_fault_test: Optional[str] = None
    connector_thermal_check: Optional[str] = None

    @field_validator("rcd_ground_fault_test", "connector_thermal_check", mode="before")
    @classmethod
    def _normalize_check_status(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            cleaned = _strip_or_none(value)
            return cleaned.upper() if cleaned is not None else None
        return value

    def missing_fields(self) -> list[str]:
        """Return safety slot field names that have not yet been supplied."""
        missing: list[str] = []
        if self.insulation_resistance_megohm is None:
            missing.append("insulation_resistance_megohm")
        if self.rcd_ground_fault_test is None:
            missing.append("rcd_ground_fault_test")
        if self.connector_thermal_check is None:
            missing.append("connector_thermal_check")
        return missing

    def passes_safety_gate(self) -> bool:
        """Check whether all safety gate criteria for OPERATIONAL transition are met."""
        return (
            self.insulation_resistance_megohm is not None
            and self.insulation_resistance_megohm >= MIN_INSULATION_RESISTANCE_MEGOHM
            and self.rcd_ground_fault_test == REQUIRED_SAFETY_PASS_VALUE
            and self.connector_thermal_check == REQUIRED_SAFETY_PASS_VALUE
        )


class DialogueState(BaseModel):
    """Full multi-turn dialogue state persisted per session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    active_charger_id: Optional[str] = None
    active_fault_code: Optional[str] = None
    slots: SafetySlots = Field(default_factory=SafetySlots)
    pending_clarification: Optional[str] = None
    history: list[TurnRecord] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=_utc_now)

    @field_validator(
        "session_id",
        "active_charger_id",
        "active_fault_code",
        "pending_clarification",
        mode="before",
    )
    @classmethod
    def _normalize_optional_strings(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            return _strip_or_none(value)
        return value

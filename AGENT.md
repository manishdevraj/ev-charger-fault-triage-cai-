# Workspace Rules — S1-26_AIMLCZG521 Phase I (EV Charger Fault-Triage)

## Project & Architecture Constraints
- Stack: Python 3.11+, FastAPI, Streamlit, SQLite (`data/state.db`), Pydantic v2, OpenAI-compatible SDK (`openai`).
- Seed data lives in `data/seed_chargers.json` (synthetic OCPP records only; do not add real PII or real credentials).
- Configuration must come from environment variables loaded via `.env` (matching `.env.example`). Do not hardcode API keys, model IDs, or file paths.

## Mandatory Conversational & Tool Behavior
1. **Multi-Turn Slot Retention:** Persist dialogue state in SQLite keyed by `session_id`. Once a user provides `charger_id`, `fault_code`, `insulation_resistance_megohm`, `rcd_ground_fault_test`, or `connector_thermal_check`, retain it across turns and do not re-ask for it.
2. **Clarification on Ambiguity:** If a user refers to "the charger" or gives an incomplete/ambiguous request without a `charger_id` in context, ask a targeted clarification question instead of guessing.
3. **Strict Tool Status Envelopes:** Every backend tool call must return a structured envelope with `status` restricted to `SUCCESS`, `SIMULATED`, `FAILED`, or `PENDING_APPROVAL`. Do not report an operation as completed if it failed, was blocked by a safety rule, or is only simulated.
4. **Safety Gate Rule:** A charger cannot transition to `OPERATIONAL` unless `insulation_resistance_megohm >= 100.0`, `rcd_ground_fault_test == "PASSED"`, and `connector_thermal_check == "PASSED"`.

## Module Ownership Boundaries
- Member 1: `src/dialogue/`
- Member 2: `src/nlu_llm/`
- Member 3: `src/domain/`
- Member 4: `src/app/` and `tests/`
Only modify files inside the requested module unless explicitly instructed.

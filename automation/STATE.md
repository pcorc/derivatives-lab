# Automation state

STATUS: HANDOFF-PENDING

The owner's local session is still running Phase 6, so a cloud run that sees this status must stop without
committing. When the local session hands off, it replaces this file with a full state (status `READY`, plus Done, Next
and Log sections).

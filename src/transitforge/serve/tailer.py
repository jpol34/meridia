"""Polls `state_events`/`evaluation_events` for rows newer than a client's cursor and turns them
into the WS message contract. Stateless across polls except for `_synthesized_evaluating` -- the
one candidate-lifecycle transition (`pending` -> `evaluating`) that has no backing `state_events`
row (see evolution/state.py's module docstring) and so must be synthesized here, the first time a
still-pending candidate's `evaluation_events` are observed.

A fresh `Tailer` per (db_path, run_id) is fine -- `_synthesized_evaluating` only needs to survive
for the lifetime of one WS connection; a reconnect re-synthesizes from scratch, which is harmless
(the client already applied the transition once, and a duplicate `synthesized: true` message for a
still-pending candidate is a no-op state change on the client side).
"""

from __future__ import annotations

import json

from transitforge.serve import queries


class Tailer:
    def __init__(self, db_path, run_id: str) -> None:
        self.db_path = db_path
        self.run_id = run_id
        self._synthesized_evaluating: set[int] = set()

    def poll_once(self, after_state_id: int, after_eval_id: int) -> tuple[list[dict], int, int]:
        """Returns (messages, new_after_state_id, new_after_eval_id)."""
        messages: list[dict] = []

        state_rows = queries.get_new_state_events(self.db_path, self.run_id, after_state_id)
        for row in state_rows:
            messages.append(self._state_event_to_message(row))
        if state_rows:
            after_state_id = state_rows[-1]["id"]

        eval_rows = queries.get_new_evaluation_events(self.db_path, self.run_id, after_eval_id)
        if eval_rows:
            for row in eval_rows:
                candidate_id = row["candidate_id"]
                if candidate_id not in self._synthesized_evaluating:
                    self._synthesized_evaluating.add(candidate_id)
                    messages.append(
                        {
                            "type": "candidate_state",
                            "candidate_id": candidate_id,
                            "from_state": "pending",
                            "to_state": "evaluating",
                            "stage": row["stage"],
                            "created_at": row["created_at"],
                            "synthesized": True,
                        }
                    )
            messages.append({"type": "evaluation_events", "events": eval_rows})
            after_eval_id = eval_rows[-1]["id"]

        return messages, after_state_id, after_eval_id

    @staticmethod
    def _state_event_to_message(row: dict) -> dict:
        payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
        if row["entity_type"] == "candidate":
            return {
                "type": "candidate_state",
                "id": row["id"],
                "candidate_id": int(row["entity_id"]),
                "generation": row["generation"],
                "from_state": row["from_state"],
                "to_state": row["to_state"],
                "stage": row["stage"],
                "created_at": row["created_at"],
            }
        if row["entity_type"] == "generation":
            return {
                "type": "generation_complete",
                "id": row["id"],
                "generation": row["generation"],
                "champion_candidate_id": payload.get("champion_candidate_id"),
                "promoted": payload.get("promoted"),
                "created_at": row["created_at"],
            }
        if row["entity_type"] == "promotion":
            return {
                "type": "promotion_attempt",
                "id": row["id"],
                "generation": row["generation"],
                "candidate_id": payload.get("candidate_id"),
                "promoted": row["to_state"] == "promoted",
                "margin": payload.get("margin"),
                "created_at": row["created_at"],
            }
        raise ValueError(f"unrecognized state_events entity_type: {row['entity_type']!r}")

import json
import os
import sys


REQUIRED_ARTIFACTS = [
    "tickets.json",
    "triage_config.json",
    "normalized_tickets.json",
    "triage_predictions.json",
    "llm_calls.jsonl",
    "escalations.json",
    "review_overrides.json",
    "final_queue.json",
    "queue_summary.md",
]


def load_json_file(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl_file(path: str) -> list[dict]:
    entries: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def count_words(text: str) -> int:
    return len([chunk for chunk in text.strip().split() if chunk])


def check_artifacts_exist(base_dir: str) -> list[str]:
    missing = []
    for name in REQUIRED_ARTIFACTS:
        path = os.path.join(base_dir, name)
        if not os.path.exists(path):
            missing.append(name)
    if missing:
        raise AssertionError(f"Missing required artifacts: {missing}")
    return [os.path.join(base_dir, name) for name in REQUIRED_ARTIFACTS]


def check_json_validity(base_dir: str) -> dict:
    data = {}
    try:
        data["tickets"] = load_json_file(os.path.join(base_dir, "tickets.json"))
        data["config"] = load_json_file(os.path.join(base_dir, "triage_config.json"))
        data["normalized_tickets"] = load_json_file(
            os.path.join(base_dir, "normalized_tickets.json")
        )
        data["predictions"] = load_json_file(
            os.path.join(base_dir, "triage_predictions.json")
        )
        data["escalations"] = load_json_file(
            os.path.join(base_dir, "escalations.json")
        )
        data["overrides"] = load_json_file(
            os.path.join(base_dir, "review_overrides.json")
        )
        data["final_queue"] = load_json_file(
            os.path.join(base_dir, "final_queue.json")
        )
        data["llm_calls"] = load_jsonl_file(
            os.path.join(base_dir, "llm_calls.jsonl")
        )
    except Exception as exc:
        raise AssertionError(f"Failed to parse JSON artifacts: {exc}")

    return data


def validate_normalization(
    raw_tickets: list[dict],
    normalized_tickets: list[dict],
) -> None:
    if len(raw_tickets) != len(normalized_tickets):
        raise AssertionError("Normalized ticket count does not match raw tickets")

    for ticket in normalized_tickets:
        text_for_model = ticket.get("text_for_model")
        if not isinstance(text_for_model, str) or not text_for_model.strip():
            raise AssertionError("Normalized ticket missing text_for_model")

        char_count = ticket.get("char_count")
        if char_count != len(text_for_model):
            raise AssertionError("char_count does not match text_for_model length")


def validate_predictions(
    predictions: list[dict],
    config: dict,
    normalized_count: int,
) -> None:
    allowed_categories = config.get("allowed_categories", [])
    allowed_priorities = config.get("allowed_priorities", [])
    max_words = int(config.get("reply_style", {}).get("max_words", 0))

    if len(predictions) != normalized_count:
        raise AssertionError("Prediction count does not match normalized tickets")

    for item in predictions:
        category = item.get("category")
        priority = item.get("priority")
        suggested_reply = item.get("suggested_reply", "")

        if category not in allowed_categories:
            raise AssertionError(f"Invalid category in predictions: {category}")
        if priority not in allowed_priorities:
            raise AssertionError(f"Invalid priority in predictions: {priority}")
        if count_words(suggested_reply) > max_words:
            raise AssertionError("Suggested reply exceeds max_words")


def validate_final_queue(
    final_queue: list[dict],
    overrides: list[dict],
    config: dict,
) -> None:
    allowed_categories = config.get("allowed_categories", [])
    allowed_priorities = config.get("allowed_priorities", [])
    routing_rules = config.get("routing_rules", {})
    max_words = int(config.get("reply_style", {}).get("max_words", 0))

    overrides_by_id = {item.get("ticket_id"): item for item in overrides}

    for item in final_queue:
        final_category = item.get("final_category", item.get("category"))
        final_priority = item.get("final_priority", item.get("priority"))
        final_route = item.get("final_route_to")
        suggested_reply = item.get("suggested_reply", "")
        ticket_id = item.get("ticket_id")

        if final_category not in allowed_categories:
            raise AssertionError(f"Invalid category in final queue: {final_category}")
        if final_priority not in allowed_priorities:
            raise AssertionError(f"Invalid priority in final queue: {final_priority}")
        if routing_rules.get(final_category) != final_route:
            raise AssertionError(
                "Final route does not match routing_rules "
                f"for category {final_category}"
            )
        if count_words(suggested_reply) > max_words:
            raise AssertionError("Suggested reply exceeds max_words")

        override = overrides_by_id.get(ticket_id)
        if override is not None:
            if item.get("was_overridden") is not True:
                raise AssertionError("Override present but was_overridden is not True")
            if final_category != override.get("new_category"):
                raise AssertionError("final_category does not match override new_category")
            if final_priority != override.get("new_priority"):
                raise AssertionError("final_priority does not match override new_priority")


def validate_overrides(
    overrides: list[dict],
    config: dict,
) -> None:
    allowed_categories = config.get("allowed_categories", [])
    allowed_priorities = config.get("allowed_priorities", [])

    for item in overrides:
        new_category = item.get("new_category")
        new_priority = item.get("new_priority")
        old_category = item.get("old_category")
        old_priority = item.get("old_priority")

        if new_category not in allowed_categories:
            raise AssertionError(f"Invalid override new_category: {new_category}")
        if old_category not in allowed_categories:
            raise AssertionError(f"Invalid override old_category: {old_category}")
        if new_priority not in allowed_priorities:
            raise AssertionError(f"Invalid override new_priority: {new_priority}")
        if old_priority not in allowed_priorities:
            raise AssertionError(f"Invalid override old_priority: {old_priority}")


def validate_escalations(
    predictions: list[dict],
    escalations: list[dict],
) -> None:
    expected_ids = [
        item.get("ticket_id")
        for item in predictions
        if item.get("category") == "other" or item.get("confidence", 0.0) < 0.60
    ]
    actual_ids = [item.get("ticket_id") for item in escalations]

    if expected_ids != actual_ids:
        raise AssertionError("Escalations do not match expected ticket IDs")


if __name__ == "__main__":
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        check_artifacts_exist(base_dir)
        data = check_json_validity(base_dir)

        validate_normalization(
            data["tickets"],
            data["normalized_tickets"],
        )
        validate_predictions(
            data["predictions"].get("predictions", []),
            data["config"],
            len(data["normalized_tickets"]),
        )
        validate_final_queue(
            data["final_queue"],
            data["overrides"],
            data["config"],
        )
        validate_escalations(
            data["predictions"].get("predictions", []),
            data["escalations"],
        )
        validate_overrides(data["overrides"], data["config"])

        print("✅ ALL VALIDATION CHECKS PASSED: Pipeline")
    except AssertionError as exc:
        print(f"VALIDATION FAILED: {exc}")
        sys.exit(1)

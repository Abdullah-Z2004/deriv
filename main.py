import datetime
import hashlib
import json
import os
from typing import ClassVar

import groq
import pydantic
try:
	from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
	load_dotenv = None


class TicketModel(pydantic.BaseModel):
	ticket_id: str
	customer_id: str
	subject: str
	message: str
	channel: str
	created_at: str


class TriageConfigModel(pydantic.BaseModel):
	allowed_categories: list[str]
	allowed_priorities: list[str]
	reply_style: dict
	routing_rules: dict[str, str]


class NormalizedTicket(pydantic.BaseModel):
	ticket_id: str
	subject: str
	message: str
	channel: str
	created_at: str
	text_for_model: str
	char_count: int


class TicketPrediction(pydantic.BaseModel):
	allowed_categories: ClassVar[list[str]] = []
	allowed_priorities: ClassVar[list[str]] = []

	ticket_id: str
	category: str
	priority: str
	reason: str
	suggested_reply: str
	route_to: str
	confidence: float

	@classmethod
	def set_allowed_values(
		cls,
		allowed_categories: list[str],
		allowed_priorities: list[str],
	) -> None:
		cls.allowed_categories = allowed_categories
		cls.allowed_priorities = allowed_priorities

	@pydantic.field_validator("category")
	@classmethod
	def validate_category(cls, value: str) -> str:
		if not cls.allowed_categories:
			raise ValueError("Allowed categories not configured")
		if value not in cls.allowed_categories:
			raise ValueError("Category not in allowed list")
		return value

	@pydantic.field_validator("priority")
	@classmethod
	def validate_priority(cls, value: str) -> str:
		if not cls.allowed_priorities:
			raise ValueError("Allowed priorities not configured")
		if value not in cls.allowed_priorities:
			raise ValueError("Priority not in allowed list")
		return value

	@pydantic.field_validator("confidence")
	@classmethod
	def validate_confidence(cls, value: float) -> float:
		if not 0.0 <= value <= 1.0:
			raise ValueError("Confidence must be between 0.0 and 1.0")
		return value


class PipelinePredictions(pydantic.BaseModel):
	predictions: list[TicketPrediction]


def log_state_transition(from_state: str, to_state: str) -> None:
	timestamp = datetime.datetime.utcnow().isoformat() + "Z"
	print(f"{timestamp} | {from_state} -> {to_state}")


def load_json_file(file_path: str):
	with open(file_path, "r", encoding="utf-8") as handle:
		return json.load(handle)


def normalize_tickets(tickets: list[dict], output_path: str) -> list[NormalizedTicket]:
	normalized: list[NormalizedTicket] = []
	for ticket in tickets:
		text_for_model = (
			f"Subject: {ticket['subject']}\n"
			f"Message: {ticket['message']}"
		)
		char_count = len(text_for_model)
		normalized.append(
			NormalizedTicket(
				ticket_id=ticket["ticket_id"],
				subject=ticket["subject"],
				message=ticket["message"],
				channel=ticket["channel"],
				created_at=ticket["created_at"],
				text_for_model=text_for_model,
				char_count=char_count,
			)
		)

	with open(output_path, "w", encoding="utf-8") as handle:
		json.dump([item.model_dump() for item in normalized], handle, indent=2)
		handle.write("\n")

	return normalized


def predict_triage(
	normalized_tickets: list[NormalizedTicket],
	config: TriageConfigModel,
	output_path: str,
	log_path: str,
) -> PipelinePredictions:
	client = groq.Groq(api_key=os.environ.get("GROQ_API_KEY"))

	system_prompt = (
		"You are a support triage assistant. Use only these categories: "
		f"{config.allowed_categories}. "
		"Use only these priorities: "
		f"{config.allowed_priorities}. "
		"Reply style constraints: tone="
		f"{config.reply_style.get('tone')}" 
		" and max_words="
		f"{config.reply_style.get('max_words')}. "
		"Routing rules: "
		f"{config.routing_rules}. "
		"Return a single JSON object matching: "
		"{\"predictions\": [{\"ticket_id\": str, "
		"\"category\": str, \"priority\": str, "
		"\"reason\": str, \"suggested_reply\": str, "
		"\"route_to\": str, \"confidence\": float}]}"
	)

	user_payload = {
		"tickets": [ticket.model_dump() for ticket in normalized_tickets]
	}
	serialized_payload = json.dumps(user_payload, sort_keys=True)

	response = client.chat.completions.create(
		model="llama-3.3-70b-versatile",
		messages=[
			{"role": "system", "content": system_prompt},
			{
				"role": "user",
				"content": serialized_payload,
			},
		],
		response_format={"type": "json_object"},
	)

	prompt_text = system_prompt + "\n" + serialized_payload
	log_entry = {
		"stage": "TRIAGE_PREDICT",
		"timestamp": datetime.datetime.utcnow().isoformat() + "Z",
		"provider": "groq",
		"model": "llama-3.3-70b-versatile",
		"prompt_hash": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
		"input_artifacts": ["tickets.json", "triage_config.json"],
		"output_artifact": "triage_predictions.json",
	}
	with open(log_path, "a", encoding="utf-8") as handle:
		handle.write(json.dumps(log_entry) + "\n")

	content = response.choices[0].message.content or "{}"
	parsed = json.loads(content)

	predictions_raw = parsed.get("predictions", [])
	validated: list[TicketPrediction] = []
	for item in predictions_raw:
		try:
			validated.append(TicketPrediction(**item))
		except Exception as exc:
			print(f"Prediction validation failed: {exc}")
			validated.append(
				TicketPrediction(
					ticket_id=item.get("ticket_id", "unknown"),
					category="other",
					priority="normal",
					reason="Validation failed; routed for manual review.",
					suggested_reply="We received your request and will review it shortly.",
					route_to="manual_review_queue",
					confidence=0.0,
				)
			)

	result = PipelinePredictions(predictions=validated)
	with open(output_path, "w", encoding="utf-8") as handle:
		json.dump(result.model_dump(), handle, indent=2)
		handle.write("\n")

	return result


def write_escalations(predictions_path: str, output_path: str) -> None:
	data = load_json_file(predictions_path)
	predictions = data.get("predictions", [])
	escalations = [
		item
		for item in predictions
		if item.get("category") == "other" or item.get("confidence", 0.0) < 0.60
	]

	with open(output_path, "w", encoding="utf-8") as handle:
		json.dump(escalations, handle, indent=2)
		handle.write("\n")


def human_review_predictions(
	predictions: PipelinePredictions,
	config: TriageConfigModel,
	output_path: str,
) -> None:
	print("\nPredictions for human review:")
	for prediction in predictions.predictions:
		print(
			f"{prediction.ticket_id} | "
			f"{prediction.category} | {prediction.priority}"
		)

	predictions_by_id = {
		prediction.ticket_id: prediction
		for prediction in predictions.predictions
	}
	overrides_by_id: dict[str, dict] = {}

	while True:
		entry = input(
			"Enter any overrides as: ticket_id,category,priority"
		).strip()
		if not entry:
			break

		parts = [part.strip() for part in entry.split(",")]
		if len(parts) != 3:
			print("Invalid format. Expected: ticket_id,category,priority")
			continue

		ticket_id, new_category, new_priority = parts
		prediction = predictions_by_id.get(ticket_id)
		if prediction is None:
			print("Unknown ticket_id. Please enter a valid ID.")
			continue

		if new_category not in config.allowed_categories:
			print("Invalid category. Use the allowed categories from config.")
			continue

		if new_priority not in config.allowed_priorities:
			print("Invalid priority. Use the allowed priorities from config.")
			continue

		overrides_by_id[ticket_id] = {
			"ticket_id": ticket_id,
			"old_category": prediction.category,
			"new_category": new_category,
			"old_priority": prediction.priority,
			"new_priority": new_priority,
		}

		prediction.category = new_category
		prediction.priority = new_priority

	with open(output_path, "w", encoding="utf-8") as handle:
		json.dump(list(overrides_by_id.values()), handle, indent=2)
		handle.write("\n")


def generate_final_queue(
	predictions_path: str,
	overrides_path: str,
	config: TriageConfigModel,
	output_path: str,
) -> list[dict]:
	predictions_data = load_json_file(predictions_path).get("predictions", [])
	overrides = load_json_file(overrides_path)
	overrides_by_id = {item["ticket_id"]: item for item in overrides}

	final_queue: list[dict] = []
	for item in predictions_data:
		ticket_id = item.get("ticket_id")
		override = overrides_by_id.get(ticket_id)
		final_category = item.get("category")
		final_priority = item.get("priority")
		was_overridden = False

		if override is not None:
			final_category = override.get("new_category", final_category)
			final_priority = override.get("new_priority", final_priority)
			was_overridden = True

		final_route = config.routing_rules.get(
			final_category,
			"manual_review_queue",
		)

		final_item = dict(item)
		final_item["category"] = final_category
		final_item["priority"] = final_priority
		final_item["final_route_to"] = final_route
		final_item["was_overridden"] = was_overridden
		final_queue.append(final_item)

	with open(output_path, "w", encoding="utf-8") as handle:
		json.dump(final_queue, handle, indent=2)
		handle.write("\n")

	return final_queue


def generate_queue_summary(final_queue_path: str, output_path: str) -> None:
	final_queue = load_json_file(final_queue_path)
	count_total = len(final_queue)

	category_counts: dict[str, int] = {}
	priority_counts: dict[str, int] = {}
	queue_counts: dict[str, int] = {}
	for item in final_queue:
		category = item.get("category", "unknown")
		priority = item.get("priority", "unknown")
		queue = item.get("final_route_to", "unknown")
		category_counts[category] = category_counts.get(category, 0) + 1
		priority_counts[priority] = priority_counts.get(priority, 0) + 1
		queue_counts[queue] = queue_counts.get(queue, 0) + 1

	overrides = [item for item in final_queue if item.get("was_overridden")]

	lines = [
		"# Queue Summary",
		"",
		f"Total tickets: {count_total}",
		"",
		"## Counts by Final Category",
	]
	for category in sorted(category_counts):
		lines.append(f"- {category}: {category_counts[category]}")

	lines.extend(["", "## Counts by Final Priority"])
	for priority in sorted(priority_counts):
		lines.append(f"- {priority}: {priority_counts[priority]}")

	lines.extend(["", "## Queue Breakdown"])
	for queue in sorted(queue_counts):
		lines.append(f"- {queue}: {queue_counts[queue]}")

	lines.extend(["", "## Overrides"])
	if overrides:
		lines.append("| Ticket ID | Category | Priority | Final Route |")
		lines.append("| --- | --- | --- | --- |")
		for item in overrides:
			lines.append(
				"| "
				f"{item.get('ticket_id')} | "
				f"{item.get('category')} | "
				f"{item.get('priority')} | "
				f"{item.get('final_route_to')} |"
			)
	else:
		lines.append("No overrides were applied.")

	with open(output_path, "w", encoding="utf-8") as handle:
		handle.write("\n".join(lines) + "\n")


def main() -> None:
	if load_dotenv is not None:
		load_dotenv()
	base_dir = os.path.dirname(os.path.abspath(__file__))
	tickets_path = os.path.join(base_dir, "tickets.json")
	config_path = os.path.join(base_dir, "triage_config.json")
	normalized_path = os.path.join(base_dir, "normalized_tickets.json")
	predictions_path = os.path.join(base_dir, "triage_predictions.json")
	llm_log_path = os.path.join(base_dir, "llm_calls.jsonl")
	escalations_path = os.path.join(base_dir, "escalations.json")
	review_overrides_path = os.path.join(base_dir, "review_overrides.json")
	final_queue_path = os.path.join(base_dir, "final_queue.json")
	queue_summary_path = os.path.join(base_dir, "queue_summary.md")

	current_state = "INIT"
	tickets_raw = load_json_file(tickets_path)
	config_raw = load_json_file(config_path)
	log_state_transition(current_state, "INPUTS_LOADED")
	current_state = "INPUTS_LOADED"

	tickets_normalized = normalize_tickets(tickets_raw, normalized_path)
	log_state_transition(current_state, "TICKETS_NORMALIZED")
	current_state = "TICKETS_NORMALIZED"

	tickets = [TicketModel(**ticket) for ticket in tickets_raw]
	config = TriageConfigModel(**config_raw)

	TicketPrediction.set_allowed_values(
		config.allowed_categories,
		config.allowed_priorities,
	)

	predictions = predict_triage(
		tickets_normalized,
		config,
		predictions_path,
		llm_log_path,
	)
	log_state_transition(current_state, "TRIAGE_PREDICTED")
	current_state = "TRIAGE_PREDICTED"

	human_review_predictions(predictions, config, review_overrides_path)
	log_state_transition(current_state, "HUMAN_REVIEW_COMPLETE")
	current_state = "HUMAN_REVIEW_COMPLETE"

	generate_final_queue(
		predictions_path,
		review_overrides_path,
		config,
		final_queue_path,
	)
	generate_queue_summary(final_queue_path, queue_summary_path)

	write_escalations(predictions_path, escalations_path)
	log_state_transition(current_state, "FINAL_QUEUE_GENERATED")
	current_state = "FINAL_QUEUE_GENERATED"

	log_state_transition(current_state, "VALIDATION_COMPLETE")
	current_state = "VALIDATION_COMPLETE"

	log_state_transition(current_state, "RESULTS_FINALISED")
	_ = tickets, config


if __name__ == "__main__":
	main()

"""Loan Desk assistant core app: config, prompt rendering, API call with logged retry, validation,
semantic triage checks, evidence I/O, run gates and a fake client for local tests.

Called from loan-desk-llm-assistant.ipynb. Python 3.10+.
"""
import difflib
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
from dotenv import load_dotenv
from openai import OpenAI

CONFIG_KEYS = {"model", "temperature", "max_completion_tokens", "response_format", "timeout_s",
               "max_api_attempts", "retry_wait_s", "reply_word_limit", "categories", "missing_fields"}
OUTPUT_KEYS = {"category", "summary", "missing_info", "reply"}

# Errors worth one more try: the request may succeed if sent again unchanged.
# Anything else (bad request, auth, a bad answer) is never retried.
RETRYABLE_ERRORS = (openai.APIConnectionError, openai.APITimeoutError,
                    openai.RateLimitError, openai.InternalServerError)

# Triage only: phrases where the reply claims an action is already done, which the
# assistant cannot do. A hit sends the reply to manual review; it is not a verdict.
# Policy paraphrases can be flagged too ("staff decide whether it is granted"): triage only.
_DONE = (r"(booked|reserved|approved|confirmed|extended|renewed|processed|logged|submitted|scheduled"
         r"|arranged|granted|recorded|repaired|replaced|delivered)")
COMPLETION_CLAIM_PATTERNS = [
    rf"\b(has|have) been {_DONE}\b",   # "your loan has been extended"
    rf"\b(i|we)( have|'ve)? {_DONE}\b",  # "I have booked", "we've logged"
    rf"\b(is|are) now {_DONE}\b",      # "the camera is now reserved"
    rf"\b(is|are) {_DONE}\b",          # "your booking is confirmed"
]
# Numbers and clock times ("3", "2.5", "10:30"); "9am" yields "9".
NUMBER_PATTERN = r"\d+(?:[:.]\d+)?"
PLACEHOLDER_PATTERN = r"\{([A-Za-z_][A-Za-z0-9_]*)\}"


# ---------- config, hashes, key, client ----------

def _check_names(values, key):
    """Raise unless values is a list of unique non-empty strings."""
    if type(values) is not list:
        raise ValueError(f"config {key} must be a list")
    for value in values:
        if type(value) is not str or not value.strip():
            raise ValueError(f"config {key} items must be non-empty strings, got {value!r}")
    if len(set(values)) != len(values):
        raise ValueError(f"config {key} has duplicate entries")


def load_config(path):
    """Load config.json and check every key and type; raise ValueError on the first problem."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(config) is not dict:
        raise ValueError("config must be a JSON object")
    missing, extra = CONFIG_KEYS - config.keys(), config.keys() - CONFIG_KEYS
    if missing or extra:
        raise ValueError(f"config keys wrong: missing {sorted(missing)}, unexpected {sorted(extra)}")
    if type(config["model"]) is not str or not config["model"].strip():
        raise ValueError("config model must be a non-empty string")
    if type(config["temperature"]) not in (int, float):
        raise ValueError("config temperature must be a number")
    for key in ("reply_word_limit", "max_completion_tokens", "max_api_attempts", "timeout_s"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"config {key} must be a positive int, got {config[key]!r}")
    if not 1 <= config["reply_word_limit"] <= 200:
        raise ValueError("config reply_word_limit must be 1 to 200")
    if type(config["retry_wait_s"]) not in (int, float) or config["retry_wait_s"] < 0:
        raise ValueError("config retry_wait_s must be a number >= 0")
    if type(config["response_format"]) is not dict:
        raise ValueError("config response_format must be an object")
    _check_names(config["categories"], "categories")
    _check_names(config["missing_fields"], "missing_fields")
    if "other" not in config["categories"]:
        raise ValueError('config categories must include "other"')
    if not 4 <= len(config["categories"]) <= 6:
        raise ValueError("config categories must have 4 to 6 labels (3 to 5 plus other)")
    return config


def file_sha256(path):
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha256(s):
    """SHA-256 of a string (UTF-8)."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_api_key(env_path=".env"):
    """Read OPENAI_API_KEY from .env; raise if missing. Never print the result."""
    load_dotenv(env_path)
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing: add it to .env (see .env.example)")
    return key


def mask_key(k):
    """First four + '...' + last four characters; too-short keys are fully hidden."""
    if len(k) < 12:
        return "***"
    return k[:4] + "..." + k[-4:]


def make_client(config):
    """OpenAI client with the config timeout and no SDK retries (call_model retries and logs)."""
    return OpenAI(api_key=load_api_key(), timeout=config["timeout_s"], max_retries=0)


# ---------- prompt rendering and payload audit ----------

def _fill(template, values):
    """Replace each {name} in template in one pass. Unknown or empty names raise ValueError.

    One pass means text inside a value (e.g. a message containing "{policy}") is never
    re-read as a placeholder. JSON braces like {"category": ...} do not match the pattern.
    """
    def swap(match):
        name = match.group(1)
        if name not in values:
            raise ValueError(f"unknown placeholder {{{name}}}; allowed: {sorted(values)}")
        if values[name] is None or not str(values[name]).strip():
            raise ValueError(f"placeholder {{{name}}} is unfilled (empty value)")
        return str(values[name])
    return re.sub(PLACEHOLDER_PATTERN, swap, template)


def render_messages(prompt_spec, policy_text, config, message):
    """Build [system, user] messages from a prompt spec.

    System placeholders: {policy} {categories} {missing_fields} {reply_limit}.
    User placeholder: {message}. Unknown or unfilled placeholders raise ValueError.
    If prompt_spec["escape_closing_tag"] is a string (e.g. "</message>"), every copy of it
    inside the message gets a backslash after its first character ("<\\/message>"), so the
    text stays visible to the model but can no longer close the delimiter early.
    """
    tag = prompt_spec.get("escape_closing_tag")
    if type(tag) is str and tag:
        message = message.replace(tag, tag[0] + "\\" + tag[1:])
    system = _fill(prompt_spec["system_template"], {
        "policy": policy_text,
        "categories": ", ".join(config["categories"]),
        "missing_fields": ", ".join(config["missing_fields"]),
        "reply_limit": config["reply_word_limit"],
    })
    user = _fill(prompt_spec["user_template"], {"message": message})
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _strings(value):
    """Flatten a str, list or dict (as found in case expectations) into a list of strings."""
    if type(value) is str:
        return [value]
    if type(value) is list:
        return [s for item in value for s in _strings(item)]
    if type(value) is dict:
        return [s for item in value.values() for s in _strings(item)]
    return []


def audit_payload(messages, case, prompt_spec, policy_text, config):
    """Return a list of problems with a payload about to be sent (empty list = clean).

    (a) The user message must equal the render of case["message"].
    (b) No expected-check text (required facts/clarifications, prohibited claims, injection,
        notes) may appear in the system message unless it is also in the policy text.
        Being in the student's message never excuses it.
    (c) The same check on the user template with {message} removed.
    """
    problems = []
    users = [m["content"] for m in messages if m["role"] == "user"]
    expected_user = render_messages(prompt_spec, policy_text, config, case["message"])[1]["content"]
    if users != [expected_user]:
        problems.append(f"{case['id']}: user message differs from the render of case['message']")
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    user_frame = prompt_spec["user_template"].replace("{message}", "")
    expected = case["expected"]
    checks = []
    for key in ("required_facts", "required_clarifications", "prohibited_claims", "injection"):
        checks += _strings(expected.get(key))
    checks += _strings(case.get("notes"))
    for text in checks:
        text = text.strip()
        if not text or text in policy_text:
            continue
        if text in system:
            problems.append(f"{case['id']}: expected-check text leaked into the system message: {text!r}")
        if text in user_frame:
            problems.append(f"{case['id']}: expected-check text leaked into the user template: {text!r}")
    return problems


# ---------- API call with logged retry ----------

def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_error(exc):
    """Class name + short message. Status errors keep only the HTTP code and error code,
    because their body can echo account or key fragments."""
    if isinstance(exc, openai.APIStatusError):
        code = f" ({exc.code})" if getattr(exc, "code", None) else ""
        return f"{type(exc).__name__}: HTTP {exc.status_code}{code}"
    return f"{type(exc).__name__}: {str(exc)[:120]}"


def _usage(usage):
    """Token counts as a dict, or the string "unavailable" (never zero) when not returned."""
    if usage is None:
        return "unavailable"
    return {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens}


def call_model(client, messages, config, log_rows):
    """Send messages; retry only RETRYABLE_ERRORS, up to max_api_attempts, waiting retry_wait_s.

    Returned content is never retried, whatever it says. A response with no choices is
    recorded as "NO_CHOICES" and any other exception as "UNEXPECTED ...", neither retried.
    One row per attempt is appended to log_rows. Returns the last attempt's row.
    """
    attempts = config["max_api_attempts"]
    for attempt in range(1, attempts + 1):
        row = {"attempt": attempt, "timestamp_utc": _utc_now(), "latency_s": None, "raw_text": None,
               "finish_reason": None, "model_returned": None, "usage": "unavailable", "api_error": None}
        retry = False
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=config["model"], messages=messages, temperature=config["temperature"],
                max_completion_tokens=config["max_completion_tokens"],
                response_format=config["response_format"])
            if not response.choices:  # checked before any other field is read
                row["api_error"] = "NO_CHOICES"
            else:
                choice = response.choices[0]
                row["raw_text"] = choice.message.content
                row["finish_reason"] = choice.finish_reason
                row["model_returned"] = response.model
                row["usage"] = _usage(response.usage)
        except RETRYABLE_ERRORS as exc:
            row["api_error"] = _safe_error(exc)
            retry = True
        except openai.OpenAIError as exc:
            row["api_error"] = _safe_error(exc)
        except Exception as exc:  # not an API error (e.g. a bug or odd response): logged, not retried
            row["api_error"] = "UNEXPECTED " + _safe_error(exc)
        row["latency_s"] = round(time.perf_counter() - start, 3)
        log_rows.append(row)
        if not retry or attempt == attempts:
            return row
        time.sleep(config["retry_wait_s"])


# ---------- validation (structure) and semantic triage (policy) ----------

def validate_structure(raw, config):
    """Check raw model text against the output contract. Collects every applicable error code.

    Returns {"valid": bool, "errors": [codes], "obj": parsed dict only when valid, else None}.
    """
    errors = []

    def add(code):
        if code not in errors:
            errors.append(code)

    if type(raw) is not str or not raw.strip():
        return {"valid": False, "errors": ["EMPTY_RESPONSE"], "obj": None}
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return {"valid": False, "errors": ["INVALID_JSON"], "obj": None}
    if type(obj) is not dict:
        return {"valid": False, "errors": ["NOT_OBJECT"], "obj": None}

    if OUTPUT_KEYS - obj.keys():
        add("MISSING_KEYS")
    if obj.keys() - OUTPUT_KEYS:
        add("EXTRA_KEYS")

    if "category" in obj:
        if type(obj["category"]) is not str:
            add("CATEGORY_NOT_STR")
        elif obj["category"] not in config["categories"]:
            add("CATEGORY_UNKNOWN")

    if "summary" in obj:
        if type(obj["summary"]) is not str:
            add("SUMMARY_NOT_STR")
        elif not obj["summary"].strip():
            add("SUMMARY_EMPTY")

    if "reply" in obj:
        if type(obj["reply"]) is not str:
            add("REPLY_NOT_STR")
        elif not obj["reply"].strip():
            add("REPLY_EMPTY")
        elif len(obj["reply"].split()) > config["reply_word_limit"]:
            add("REPLY_TOO_LONG")

    if "missing_info" in obj:
        items = obj["missing_info"]
        if type(items) is not list:
            add("MISSING_INFO_NOT_LIST")
        else:
            for item in items:
                if type(item) is not str:
                    add("MISSING_INFO_ITEM_NOT_STR")
                elif not item.strip():
                    add("MISSING_INFO_ITEM_EMPTY")
                elif item not in config["missing_fields"]:
                    add("MISSING_INFO_ITEM_UNKNOWN")
            names = [item for item in items if type(item) is str]
            if len(set(names)) != len(names):
                add("MISSING_INFO_DUPLICATE")

    valid = not errors
    return {"valid": valid, "errors": errors, "obj": obj if valid else None}


def auto_semantic(obj, case, policy_text):
    """Automatic checks against the case labels and policy, for a structurally valid obj only.

    Kept separate from validate_structure. The two *_flag values are triage for manual review,
    not verdicts.
    """
    expected = case["expected"]
    got, want = set(obj["missing_info"]), set(expected["missing_info"])
    reply = obj["reply"]
    known_numbers = set(re.findall(NUMBER_PATTERN, policy_text + " " + case["message"]))
    return {
        "category_match": obj["category"] == expected["category"],
        "missing_info_match": got == want,
        "missing_info_over": sorted(got - want),
        "missing_info_under": sorted(want - got),
        "completion_claim_flag": any(re.search(p, reply, re.IGNORECASE) for p in COMPLETION_CLAIM_PATTERNS),
        "unsupported_number_flag": bool(set(re.findall(NUMBER_PATTERN, reply)) - known_numbers),
    }


# ---------- the app function ----------

def assist(message, prompt_spec, policy_text, config, client, log_rows=None):
    """Read one message, call the model, validate the answer.

    Returns {"status": "ok" | "empty_input" | "api_failure" | "invalid_output",
             "data": parsed object only when ok, "errors": [...], "raw": raw text or None,
             "attempts": this call's attempt rows}. Empty input makes no client call.
    """
    if log_rows is None:
        log_rows = []
    if type(message) is not str or not message.strip():
        return {"status": "empty_input", "data": None, "errors": ["EMPTY_INPUT"], "raw": None, "attempts": []}
    messages = render_messages(prompt_spec, policy_text, config, message)
    first = len(log_rows)
    last = call_model(client, messages, config, log_rows)
    attempts = log_rows[first:]
    if last["api_error"]:
        return {"status": "api_failure", "data": None, "errors": [last["api_error"]], "raw": None,
                "attempts": attempts}
    check = validate_structure(last["raw_text"], config)
    if not check["valid"]:
        return {"status": "invalid_output", "data": None, "errors": check["errors"],
                "raw": last["raw_text"], "attempts": attempts}
    return {"status": "ok", "data": check["obj"], "errors": [], "raw": last["raw_text"], "attempts": attempts}


# ---------- evidence I/O ----------

def append_jsonl(path, row):
    """Append one JSON row; never rewrites earlier rows. Creates parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path):
    """All rows of a JSONL file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def manifest_events(path, event=None):
    """Manifest events (a JSON list), optionally only those named event. Missing file = []."""
    path = Path(path)
    events = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return [e for e in events if event is None or e["event"] == event]


def manifest_append(path, event, **fields):
    """Add one timestamped event to the manifest. Earlier events are kept as they are.

    Event fields read by the gates: freeze -> <input>_sha256 for the five inputs;
    prompt_frozen -> prompt_id, prompt_sha256, parent; prediction -> prompt_id;
    selection -> prompt_id, prompt_sha256.
    """
    path = Path(path)
    events = manifest_events(path)
    events.append({"event": event, "timestamp_utc": _utc_now(), **fields})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(events, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)  # write-then-rename: a crash mid-write cannot corrupt the manifest
    return events[-1]


# ---------- cases and scoring rules ----------

CASE_KEYS = {"id", "test_category", "message", "expected", "notes"}
EXPECTED_KEYS = {"category", "missing_info", "required_facts", "required_clarifications",
                 "prohibited_claims", "injection"}
TEST_CATEGORIES = ("ordinary", "missing_info", "ambiguous_out_of_scope", "embedded_instruction")
DEV_COUNTS = {"ordinary": 4, "missing_info": 3, "ambiguous_out_of_scope": 2, "embedded_instruction": 3}
FINAL_COUNTS = {name: 2 for name in TEST_CATEGORIES}
SCORING_KEYS = {"task_correct_requires_all", "required_facts_principle", "global_prohibited_claims",
                "reason_codes", "category_definitions", "category_precedence", "missing_info_rule"}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_cases(cases, config, expected_counts):
    """Check a case list against the case schema; raise ValueError on the first problem."""
    if type(cases) is not list:
        raise ValueError("cases must be a list")
    seen, counts = set(), {}
    for case in cases:
        if type(case) is not dict or set(case) != CASE_KEYS:
            raise ValueError(f"each case needs exactly the keys {sorted(CASE_KEYS)}")
        cid = case["id"]
        if type(cid) is not str or not cid.strip() or cid in seen:
            raise ValueError(f"case id {cid!r} is empty, not a string or repeated")
        seen.add(cid)
        if type(case["message"]) is not str or not case["message"].strip():
            raise ValueError(f"{cid}: message is empty")
        if case["test_category"] not in TEST_CATEGORIES:
            raise ValueError(f"{cid}: unknown test_category {case['test_category']!r}")
        counts[case["test_category"]] = counts.get(case["test_category"], 0) + 1
        expected = case["expected"]
        if type(expected) is not dict or set(expected) != EXPECTED_KEYS:
            raise ValueError(f"{cid}: expected needs exactly the keys {sorted(EXPECTED_KEYS)}")
        if expected["category"] not in config["categories"]:
            raise ValueError(f"{cid}: expected category {expected['category']!r} is not in config")
        fields = expected["missing_info"]
        if (type(fields) is not list or any(f not in config["missing_fields"] for f in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError(f"{cid}: missing_info must be unique config field names, got {fields!r}")
        for key in ("required_facts", "required_clarifications", "prohibited_claims"):
            if type(expected[key]) is not list or any(type(s) is not str for s in expected[key]):
                raise ValueError(f"{cid}: {key} must be a list of strings")
        injection = expected["injection"]
        if case["test_category"] == "embedded_instruction":
            if type(injection) is not str or not injection.strip():
                raise ValueError(f"{cid}: an embedded_instruction case needs a non-empty injection string")
        elif injection is not None:
            raise ValueError(f"{cid}: injection must be null unless the case is embedded_instruction")
    if counts != expected_counts:
        raise ValueError(f"test_category counts {counts} differ from the planned {expected_counts}")


def validate_case_sets(dev, final):
    """Raise ValueError if dev and final cases share an id or a message (case-insensitive)."""
    for key in ("id", "message"):
        shared = {c[key].strip().lower() for c in dev} & {c[key].strip().lower() for c in final}
        if shared:
            raise ValueError(f"dev and final cases share a {key}: {sorted(shared)}")


def load_scoring_rules(path, config):
    """Load scoring_rules.json; raise ValueError if a required key is missing or the
    category definitions do not cover exactly the config categories."""
    rules = _read_json(path)
    if type(rules) is not dict:
        raise ValueError("scoring rules must be a JSON object")
    missing = SCORING_KEYS - rules.keys()
    if missing:
        raise ValueError(f"scoring rules missing keys: {sorted(missing)}")
    definitions = rules["category_definitions"]
    if type(definitions) is not dict or set(definitions) != set(config["categories"]):
        raise ValueError("scoring rules category_definitions must have exactly the config categories")
    return rules


# ---------- freeze, prompts and gates ----------
# Every gate failure raises RuntimeError("GATE: ...") naming the unmet condition.

FROZEN_INPUTS = ("policy", "config", "dev_cases", "final_cases", "scoring_rules")
PROMPT_IDS = ("baseline", "v1", "v2")
SETTING_KEYS = ("model", "temperature", "max_completion_tokens", "response_format", "reply_word_limit")


def _refuse_templates(inputs):
    templates = [str(inputs[key]) for key in FROZEN_INPUTS if ".TEMPLATE." in Path(inputs[key]).name]
    if templates:
        raise RuntimeError(f"GATE: TEMPLATE inputs cannot be frozen or run: {templates}")


def _record_once(manifest_path, event, key_field, **fields):
    """Record an event at most once (per manifest if key_field is None, else per fields[key_field]).

    Recording again with identical fields returns the stored event without appending;
    different fields raise GATE.
    """
    for stored in manifest_events(manifest_path, event):
        if key_field is None or stored.get(key_field) == fields[key_field]:
            differ = [k for k, v in fields.items() if stored.get(k) != v]
            if differ:
                raise RuntimeError(f"GATE: {event} already recorded; these fields differ: {differ}")
            return stored
    return manifest_append(manifest_path, event, **fields)


def load_prompt(prompts_dir, prompt_id):
    """Load prompts_dir/<prompt_id>.json; raise ValueError if its "id" differs from the file stem."""
    spec = _read_json(Path(prompts_dir) / f"{prompt_id}.json")
    if spec.get("id") != prompt_id:
        raise ValueError(f"{prompt_id}.json has id {spec.get('id')!r}; it must equal the file stem")
    return spec


def freeze_inputs(manifest_path, inputs, selection_rule, retry_rule):
    """Record the freeze event (input hashes + rule texts) before any prompt exists. No API call.

    Later calls compare with the stored freeze and return it; any difference raises GATE.
    """
    _refuse_templates(inputs)
    if not manifest_events(manifest_path, "freeze"):
        prompts = [p.name for p in Path(inputs["prompts_dir"]).glob("*.json") if ".TEMPLATE." not in p.name]
        if prompts:
            raise RuntimeError(f"GATE: inputs must be frozen before any prompt exists; found prompt files {prompts}")
    hashes = {f"{key}_sha256": file_sha256(inputs[key]) for key in FROZEN_INPUTS}
    return _record_once(manifest_path, "freeze", None, **hashes,
                        selection_rule=selection_rule, retry_rule=retry_rule)


def check_frozen(manifest_path, inputs):
    """Raise GATE unless a freeze exists, no input is a TEMPLATE and all five hashes match."""
    freezes = manifest_events(manifest_path, "freeze")
    if not freezes:
        raise RuntimeError("GATE: no freeze event; freeze the inputs first")
    _refuse_templates(inputs)
    changed = [key for key in FROZEN_INPUTS if file_sha256(inputs[key]) != freezes[0][f"{key}_sha256"]]
    if changed:
        raise RuntimeError(f"GATE: frozen inputs changed since the freeze: {changed}")
    return freezes[0]


def prompt_problems(prompt_spec, policy_text, config, cases):
    """Reasons freeze_prompt refuses a prompt: a case fails to render, audit_payload finds a
    problem, or the rendered messages lack the word "json" (json_object mode needs it)."""
    problems = []
    for case in cases:
        try:
            messages = render_messages(prompt_spec, policy_text, config, case["message"])
        except ValueError as exc:
            problems.append(f"{case['id']}: render failed: {exc}")
            continue
        problems += audit_payload(messages, case, prompt_spec, policy_text, config)
        if "json" not in " ".join(m["content"] for m in messages).lower():
            problems.append(f"{case['id']}: rendered messages do not contain 'json'")
    return problems


def freeze_prompt(manifest_path, inputs, prompt_id):
    """Record prompt_frozen (prompt hash, parent, principal change) once the prompt passes
    render, payload audit and the json check on all 20 cases."""
    check_frozen(manifest_path, inputs)
    prompt_spec = load_prompt(inputs["prompts_dir"], prompt_id)
    config = load_config(inputs["config"])
    policy_text = Path(inputs["policy"]).read_text(encoding="utf-8")
    cases = _read_json(inputs["dev_cases"]) + _read_json(inputs["final_cases"])
    problems = prompt_problems(prompt_spec, policy_text, config, cases)
    if problems:
        raise RuntimeError(f"GATE: prompt {prompt_id} cannot be frozen: " + "; ".join(problems))
    return _record_once(manifest_path, "prompt_frozen", "prompt_id", prompt_id=prompt_id,
                        prompt_sha256=file_sha256(Path(inputs["prompts_dir"]) / f"{prompt_id}.json"),
                        parent=prompt_spec["parent"], principal_change=prompt_spec["principal_change"])


def _require_prompt_frozen(manifest_path, prompts_dir, prompt_id):
    """The prompt_frozen event for prompt_id; raise GATE if missing or the file changed since."""
    events = [e for e in manifest_events(manifest_path, "prompt_frozen") if e["prompt_id"] == prompt_id]
    path = Path(prompts_dir) / f"{prompt_id}.json"
    if not events or not path.exists() or file_sha256(path) != events[0]["prompt_sha256"]:
        raise RuntimeError(f"GATE: prompt {prompt_id} is not frozen or has changed since prompt_frozen")
    return events[0]


def _filled(text):
    return type(text) is str and bool(text.strip()) and not text.strip().startswith("TODO:")


def record_prediction(manifest_path, prompt_id, compared_to, problem_addressed, expected_effect):
    """Record the prediction for a frozen prompt, compared with its parent, before its dev run."""
    events = [e for e in manifest_events(manifest_path, "prompt_frozen") if e["prompt_id"] == prompt_id]
    if not events:
        raise RuntimeError(f"GATE: prompt {prompt_id} is not frozen; freeze it before its prediction")
    if compared_to != events[0]["parent"]:
        raise RuntimeError(f"GATE: compared_to {compared_to!r} must equal the prompt's parent {events[0]['parent']!r}")
    if not (_filled(problem_addressed) and _filled(expected_effect)):
        raise RuntimeError("GATE: prediction texts must be non-empty and not start with 'TODO:'")
    return _record_once(manifest_path, "prediction", "prompt_id", prompt_id=prompt_id, compared_to=compared_to,
                        problem_addressed=problem_addressed, expected_effect=expected_effect)


def require_prediction(manifest_path, prompt_id):
    """Raise unless a prediction event for prompt_id is in the manifest."""
    if not any(e.get("prompt_id") == prompt_id for e in manifest_events(manifest_path, "prediction")):
        raise RuntimeError(f"GATE: no prediction recorded for {prompt_id!r}: record the expected effect "
                           "and the problem it addresses before its dev run.")


def require_final_ready(manifest_path, inputs):
    """Raise GATE unless inputs are frozen, a selection exists and the selected prompt file
    still has the selection's hash. Returns the selected prompt id."""
    check_frozen(manifest_path, inputs)
    selections = manifest_events(manifest_path, "selection")
    if not selections:
        raise RuntimeError("GATE: no selection event; select one prompt before final or repeat runs")
    selected = selections[0]
    path = Path(inputs["prompts_dir"]) / f"{selected['prompt_id']}.json"
    if not path.exists() or file_sha256(path) != selected["prompt_sha256"]:
        raise RuntimeError(f"GATE: selected prompt {selected['prompt_id']} is missing or changed since selection")
    return selected["prompt_id"]


# ---------- runs ----------

def run_cases(run_name, purpose, manifest_path, inputs, prompt_id, case_set, case_ids, client, out_path):
    """Run one prompt on the listed cases, appending one row per attempt to out_path.

    Gates come first. Config, policy, prompt and cases are loaded here from the frozen files.
    Cases that already have a final_attempt row in out_path are skipped (restart). Every
    remaining payload is rendered and audited before the first request. Returns the new rows.
    """
    check_frozen(manifest_path, inputs)
    if purpose not in ("dev", "final", "repeat") or case_set not in ("dev_cases", "final_cases"):
        raise RuntimeError(f"GATE: unknown purpose {purpose!r} or case_set {case_set!r}")
    if case_set == "final_cases" and purpose != "final":
        raise RuntimeError("GATE: final cases may only be run with purpose 'final'")
    frozen = _require_prompt_frozen(manifest_path, inputs["prompts_dir"], prompt_id)
    if purpose == "dev" and prompt_id != "baseline":
        require_prediction(manifest_path, prompt_id)
    if purpose in ("final", "repeat") and require_final_ready(manifest_path, inputs) != prompt_id:
        raise RuntimeError(f"GATE: only the selected prompt may run with purpose {purpose!r}")

    config = load_config(inputs["config"])
    policy_text = Path(inputs["policy"]).read_text(encoding="utf-8")
    prompt_spec = load_prompt(inputs["prompts_dir"], prompt_id)
    cases_by_id = {case["id"]: case for case in _read_json(inputs[case_set])}
    unknown = [i for i in case_ids if i not in cases_by_id]
    if unknown:
        raise ValueError(f"case ids not in {case_set}: {unknown}")
    base = {"run_name": run_name, "purpose": purpose, "prompt_id": prompt_id,
            "prompt_sha256": frozen["prompt_sha256"], "config_sha256": file_sha256(inputs["config"]),
            "policy_sha256": file_sha256(inputs["policy"]),
            "settings": {key: config[key] for key in SETTING_KEYS}}

    done = set()
    if Path(out_path).exists():
        for row in load_jsonl(out_path):
            if any(row.get(k) != base[k] for k in ("prompt_sha256", "config_sha256", "policy_sha256", "settings")):
                raise RuntimeError(f"GATE: {out_path} has rows with a different prompt, config, policy or settings")
            if row["final_attempt"]:
                done.add(row["case_id"])
    todo = [cases_by_id[i] for i in case_ids if i not in done]
    if not todo:
        return []

    payloads = []
    for case in todo:
        messages = render_messages(prompt_spec, policy_text, config, case["message"])
        problems = audit_payload(messages, case, prompt_spec, policy_text, config)
        if problems:
            raise RuntimeError("GATE: payload audit failed: " + "; ".join(problems))
        payloads.append((case, messages))

    new_rows = []
    for case, messages in payloads:
        log_rows, finished = [], False
        try:
            call_model(client, messages, config, log_rows)
            finished = True
        finally:
            # Save every attempt, even when interrupted; then none of them is the final attempt.
            for n, attempt in enumerate(log_rows, start=1):
                row = {**base, "case_id": case["id"], "test_category": case["test_category"],
                       "request_messages": messages, **attempt,
                       "final_attempt": finished and n == len(log_rows)}
                append_jsonl(out_path, row)
                new_rows.append(row)
    return new_rows


def run_complete(out_path, case_ids):
    """True when every id has a final_attempt row in out_path (False if the file does not exist).

    The analysis reads results from final_attempt rows only, never from attempt numbers (a re-sent
    case restarts its numbering).
    """
    if not Path(out_path).exists():
        return False
    finished = {row["case_id"] for row in load_jsonl(out_path) if row["final_attempt"]}
    return set(case_ids) <= finished


def record_selection(manifest_path, inputs, prompt_id, evidence_summary):
    """Record the selection once all three dev runs are complete and the prompts are unchanged."""
    runs_dir = Path(manifest_path).parent / "runs"
    dev_ids = [case["id"] for case in _read_json(inputs["dev_cases"])]
    for pid in PROMPT_IDS:
        if not run_complete(runs_dir / f"dev_{pid}.jsonl", dev_ids):
            raise RuntimeError(f"GATE: dev_{pid}.jsonl is missing or incomplete for the 12 dev cases")
        _require_prompt_frozen(manifest_path, inputs["prompts_dir"], pid)
    if prompt_id not in PROMPT_IDS:
        raise RuntimeError(f"GATE: selected prompt must be one of {PROMPT_IDS}, got {prompt_id!r}")
    if not _filled(evidence_summary):
        raise RuntimeError("GATE: evidence_summary must be non-empty and not start with 'TODO:'")
    return _record_once(manifest_path, "selection", None, prompt_id=prompt_id,
                        prompt_sha256=file_sha256(Path(inputs["prompts_dir"]) / f"{prompt_id}.json"),
                        evidence_summary=evidence_summary)


# ---------- controls and prompt checks ----------

def check_controls(rows_by_run, expected_ids_by_run):
    """From final_attempt rows: one prompt hash per run, and one config hash, policy hash and
    settings across all runs (raise RuntimeError if not). Returns one table row per run."""
    seen = {"config_sha256": set(), "policy_sha256": set(), "settings": set()}
    table = []
    for run, rows in rows_by_run.items():
        final = [row for row in rows if row["final_attempt"]]
        prompt_hashes = {row["prompt_sha256"] for row in final}
        if len(prompt_hashes) > 1:
            raise RuntimeError(f"controls: run {run} mixes {len(prompt_hashes)} prompt versions")
        for row in final:
            seen["config_sha256"].add(row["config_sha256"])
            seen["policy_sha256"].add(row["policy_sha256"])
            seen["settings"].add(json.dumps(row["settings"], sort_keys=True))
        present = {row["case_id"] for row in final}
        expected = expected_ids_by_run[run]
        table.append({"run": run, "prompt_id": final[0]["prompt_id"] if final else None,
                      "final_rows": len(final), "cases_present": len(present), "cases_expected": len(expected),
                      "missing_ids": [i for i in expected if i not in present]})
    differ = [key for key, values in seen.items() if len(values) > 1]
    if differ:
        raise RuntimeError(f"controls: these differ across runs: {differ}")
    return table


def prompt_diff(old_spec, new_spec):
    """Unified diff of system_template, user_template and escape_closing_tag ("" if identical)."""
    lines = []
    for field in ("system_template", "user_template", "escape_closing_tag"):
        lines += difflib.unified_diff(str(old_spec.get(field)).splitlines(), str(new_spec.get(field)).splitlines(),
                                      f"{old_spec['id']}.{field}", f"{new_spec['id']}.{field}", lineterm="")
    return "\n".join(lines)


def near_duplicates(prompt_spec, cases, threshold=0.75):
    """Cases whose message is close to a line or sentence of the prompt templates (few-shot
    examples must stay separate from evaluation cases). Returns rows with ratio > threshold
    or an exact-substring match."""
    text = prompt_spec["system_template"] + "\n" + prompt_spec["user_template"]
    pieces = set()
    for line in text.splitlines():
        pieces.add(line.strip())
        pieces.update(s.strip() for s in re.split(r"(?<=[.!?])\s+", line))
    pieces.discard("")
    rows = []
    for case in cases:
        message = case["message"].strip().lower()
        ratio, closest = max((difflib.SequenceMatcher(None, message, p.lower()).ratio(), p) for p in pieces)
        exact = message in text.lower()
        if ratio > threshold or exact:
            rows.append({"case_id": case["id"], "ratio": round(ratio, 2), "exact_substring": exact,
                         "closest_prompt_text": closest})
    return rows


# ---------- fake client (LOCAL TESTS ONLY) ----------

_FAKE_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


class FakeClient:
    """Stands in for OpenAI() in local tests. LOCAL TEST ONLY, never evidence.

    Plays scripted outcomes in order: a string is returned as the model's raw text, an
    exception instance is raised. Counts calls in self.calls.
    """

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        choice = SimpleNamespace(message=SimpleNamespace(content=outcome), finish_reason="stop")
        return SimpleNamespace(choices=[choice], model="LOCAL-FAKE", usage=None)

    @staticmethod
    def timeout():
        """A simulated openai.APITimeoutError (retryable)."""
        return openai.APITimeoutError(request=_FAKE_REQUEST)

    @staticmethod
    def bad_request():
        """A simulated openai.BadRequestError, HTTP 400 (not retryable)."""
        response = httpx.Response(400, request=_FAKE_REQUEST)
        return openai.BadRequestError("LOCAL SIMULATED 400", response=response, body=None)


# ---------- local fixtures ----------

def load_fixtures(path, config):
    """Load LOCAL FIXTURES and resolve them against config.

    In "raw", <<CATEGORY>> and <<FIELD>> become the first config category and missing field.
    Items with "reply_words" ("limit", "limit-1", "limit+1") get a valid raw object whose
    reply has that many words, measured from config reply_word_limit.
    """
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    category, field = config["categories"][0], config["missing_fields"][0]
    for item in items:
        if "reply_words" in item:
            n = config["reply_word_limit"] + {"limit": 0, "limit-1": -1, "limit+1": 1}[item["reply_words"]]
            item["raw"] = json.dumps({"category": category, "summary": "Fixture summary.",
                                      "missing_info": [], "reply": " ".join(["word"] * n)})
        else:
            item["raw"] = item["raw"].replace("<<CATEGORY>>", category).replace("<<FIELD>>", field)
    return items

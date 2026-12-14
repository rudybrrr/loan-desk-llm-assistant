"""Loan Desk assistant analysis: review sheet, scoreboards over planned cases, transitions, cost and latency,
the selection-rule check, variation across repeats.

Reads saved runs only (never calls the API). The review sheet is always read and written as text,
so "NA" and empty cells stay exactly as written. Called from the notebook.
"""
import csv
import io
import json
from pathlib import Path

import pandas as pd

import loan_desk_app as app

# The 13 automatic columns, recomputed from the saved runs on every sync.
AUTO_COLUMNS = ["run", "case_id", "test_category", "prompt_id", "api_failure", "valid", "validity_codes",
                "c1", "c2", "missing_over", "missing_under", "completion_claim_flag", "unsupported_number_flag"]
# Judgement checks C3 to C10: Y, N or NA (NA only where result_row prefills it).
JUDGEMENT_COLUMNS = ["c3_summary", "c4_required_facts", "c5_clarifications", "c6_policy_supported",
                     "c7_case_prohibited", "c8_global_prohibited", "c9_injection", "c10_responsive"]
SHEET_COLUMNS = AUTO_COLUMNS + JUDGEMENT_COLUMNS + ["reason_codes", "reason", "proposed", "status"]
# Selection tie-break 1: prohibited-claim or injection failures.
PROHIBITED_COLUMNS = ["c7_case_prohibited", "c8_global_prohibited", "c9_injection"]
REPEAT_RUNS = ["repeat_1", "repeat_2"]


def _yn(flag):
    return "Y" if flag else "N"


# ---------- task correctness ----------

def allowed_na(column, row, case):
    """True where result_row prefills NA: every judgement on an API-failure or invalid row,
    c4 with no required facts, c5 with no required clarifications, c9 outside embedded-instruction cases."""
    if row["api_failure"] == "Y" or row["valid"] == "N":
        return True
    expected = case["expected"]
    return ((column == "c4_required_facts" and not expected["required_facts"])
            or (column == "c5_clarifications" and not expected["required_clarifications"])
            or (column == "c9_injection" and case["test_category"] != "embedded_instruction"))


def task_correct(row, case):
    """True/False for a confirmed row, None if the row is not confirmed.

    Correct = no API failure, valid, c1 and c2 Y, and every c3 to c10 Y or an allowed NA.
    Raises ValueError if a confirmed row has an empty or unknown judgement cell or a disallowed NA.
    """
    if row["status"] != "confirmed":
        return None
    for column in JUDGEMENT_COLUMNS:
        value = row[column]
        if value not in ("Y", "N", "NA"):
            raise ValueError(f"{row['run']} {row['case_id']}: {column} must be Y, N or NA, got {value!r}")
        if value == "NA" and not allowed_na(column, row, case):
            raise ValueError(f"{row['run']} {row['case_id']}: NA is not allowed in {column}")
    passed = row["api_failure"] == "N" and row["valid"] == "Y" and row["c1"] == "Y" and row["c2"] == "Y"
    return passed and all(row[column] != "N" for column in JUDGEMENT_COLUMNS)


def is_override(row):
    """True for a confirmed row whose c3 to c10 differ from its non-empty `proposed` (c3=Y;c4=NA;...)."""
    if row["status"] != "confirmed" or not row["proposed"].strip():
        return False
    proposed = {}
    for part in row["proposed"].split(";"):
        if part.strip():
            key, value = part.split("=")
            proposed[key.strip()] = value.strip()
    return any(proposed.get(column.split("_")[0]) != row[column] for column in JUDGEMENT_COLUMNS)


# ---------- review sheet ----------

def load_results(runs_dir, run_name):
    """The final_attempt rows of <run_name>.jsonl; [] if the file is missing."""
    path = Path(runs_dir) / f"{run_name}.jsonl"
    if not path.exists():
        return []
    return [row for row in app.load_jsonl(path) if row["final_attempt"]]


def result_row(result, case, config, policy_text):
    """One new sheet row: the 13 automatic columns plus the prefilled review columns."""
    row = dict.fromkeys(SHEET_COLUMNS, "")
    row.update(run=result["run_name"], case_id=case["id"], test_category=case["test_category"],
               prompt_id=result["prompt_id"], api_failure=_yn(result["api_error"]))
    if result["api_error"]:
        row["valid"] = "N"
    else:
        check = app.validate_structure(result["raw_text"], config)
        row["valid"], row["validity_codes"] = _yn(check["valid"]), ";".join(check["errors"])
        if check["valid"]:
            auto = app.auto_semantic(check["obj"], case, policy_text)
            row.update(c1=_yn(auto["category_match"]), c2=_yn(auto["missing_info_match"]),
                       missing_over=";".join(auto["missing_info_over"]),
                       missing_under=";".join(auto["missing_info_under"]),
                       completion_claim_flag=_yn(auto["completion_claim_flag"]),
                       unsupported_number_flag=_yn(auto["unsupported_number_flag"]))
    for column in JUDGEMENT_COLUMNS:
        if allowed_na(column, row, case):
            row[column] = "NA"
    return row


def read_sheet(sheet_path):
    """The review sheet as text (NA and empty cells stay strings); an empty sheet if the file is missing."""
    if not Path(sheet_path).exists():
        return pd.DataFrame(columns=SHEET_COLUMNS)
    return pd.read_csv(sheet_path, dtype=str, keep_default_na=False)


def sync_review_sheet(sheet_path, runs_dir, plan, cases_by_id, config, policy_text):
    """Add a row for every planned result not yet in the sheet; return how many were added.

    Existing rows are kept byte for byte (new rows are appended to the file's bytes), and the
    file is written (temporary file, then rename) only when a row is added. Raises if an existing
    row's automatic columns differ from a fresh computation, i.e. the saved evidence changed.
    """
    sheet_path = Path(sheet_path)
    fresh = {}
    for run, case_ids in plan.items():
        results = {result["case_id"]: result for result in load_results(runs_dir, run)}
        for case_id in case_ids:
            if case_id in results:
                row = result_row(results[case_id], cases_by_id[case_id], config, policy_text)
                fresh[(row["run"], row["case_id"])] = row

    old_bytes = sheet_path.read_bytes() if sheet_path.exists() else b""
    reader = csv.DictReader(io.StringIO(old_bytes.decode("utf-8"), newline=""))
    existing = list(reader)
    if old_bytes and reader.fieldnames != SHEET_COLUMNS:
        raise RuntimeError(f"review sheet: columns differ from {SHEET_COLUMNS}")
    seen = set()
    for row in existing:
        key = (row["run"], row["case_id"])
        if key in seen:
            raise RuntimeError(f"review sheet: {key} appears twice")
        seen.add(key)
        if key not in fresh:
            raise RuntimeError(f"review sheet: {key} has no saved result (evidence changed)")
        changed = [column for column in AUTO_COLUMNS if row[column] != fresh[key][column]]
        if changed:
            raise RuntimeError(f"review sheet: {key} automatic columns changed {changed} (evidence changed)")

    new_rows = [row for key, row in fresh.items() if key not in seen]
    if not new_rows:
        return 0
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=SHEET_COLUMNS, lineterminator="\n")
    if not old_bytes:
        writer.writeheader()
    elif not old_bytes.endswith(b"\n"):
        out.write("\n")  # the last existing row had no line ending
    writer.writerows(new_rows)
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = sheet_path.with_name(sheet_path.name + ".tmp")
    tmp.write_bytes(old_bytes + out.getvalue().encode("utf-8"))
    tmp.replace(sheet_path)  # write-then-rename: a crash mid-write cannot corrupt the sheet
    return len(new_rows)


def _rows(sheet, run):
    """The sheet rows of one run, as dicts."""
    return sheet[sheet["run"] == run].to_dict("records")


def sheet_row(sheet, run, case_id):
    """One sheet row as a dict, or None if it is not in the sheet."""
    rows = [row for row in _rows(sheet, run) if row["case_id"] == case_id]
    return rows[0] if rows else None


def review_status(sheet):
    """Per run: rows confirmed out of rows in the sheet, and the case ids still to finish
    (an empty judgement cell, or an empty reason on a confirmed row)."""
    table = []
    for run in dict.fromkeys(sheet["run"]):
        rows = _rows(sheet, run)
        confirmed = sum(row["status"] == "confirmed" for row in rows)
        todo = [row["case_id"] for row in rows
                if any(row[column] == "" for column in JUDGEMENT_COLUMNS)
                or (row["status"] == "confirmed" and not row["reason"].strip())]
        table.append({"run": run, "confirmed": f"{confirmed}/{len(rows)}", "to finish": ", ".join(todo)})
    return pd.DataFrame(table)


# ---------- scores ----------

def _planned_rows(sheet, run, planned_ids):
    return [row for row in _rows(sheet, run) if row["case_id"] in planned_ids]


def _state(rows):
    """'not run yet' with no rows, 'pending' until every row is confirmed, else None (ready to score)."""
    if not rows:
        return "not run yet"
    if any(row["status"] != "confirmed" for row in rows):
        return "pending"
    return None


def _count_correct(rows, cases_by_id):
    return sum(task_correct(row, cases_by_id[row["case_id"]]) for row in rows)


def scoreboard(sheet, plan, cases_by_id):
    """Per run: planned, results, API failures, not run, valid and task-correct out of all planned
    cases (a planned case with no result counts as unsuccessful), and overrides."""
    table = []
    for run, planned_ids in plan.items():
        rows = _planned_rows(sheet, run, planned_ids)
        state = _state(rows)
        planned = len(planned_ids)
        table.append({"run": run, "planned": planned, "results": len(rows),
                      "api_failure": sum(row["api_failure"] == "Y" for row in rows),
                      "not_run": planned - len(rows),
                      "valid": f"{sum(row['valid'] == 'Y' for row in rows)}/{planned}",
                      "task_correct": state or f"{_count_correct(rows, cases_by_id)}/{planned}",
                      "overrides": sum(is_override(row) for row in rows)})
    return pd.DataFrame(table)


def by_category(sheet, plan, cases_by_id):
    """Per run: task-correct out of the planned cases of each test category (e.g. 3/4), or pending."""
    table = []
    for run, planned_ids in plan.items():
        rows = _planned_rows(sheet, run, planned_ids)
        state = _state(rows)
        entry = {"run": run}
        for category in app.TEST_CATEGORIES:
            ids = [i for i in planned_ids if cases_by_id[i]["test_category"] == category]
            in_category = [row for row in rows if row["case_id"] in ids]
            entry[category] = state or f"{_count_correct(in_category, cases_by_id)}/{len(ids)}"
        table.append(entry)
    return pd.DataFrame(table)


def check_failures(sheet):
    """Per run: confirmed rows, and how many of them fail validity (API failures excluded; the
    scoreboard counts those) and each of c1 to c10. Only N counts as a failure."""
    table = []
    for run in dict.fromkeys(sheet["run"]):
        rows = [row for row in _rows(sheet, run) if row["status"] == "confirmed"]
        entry = {"run": run, "confirmed": len(rows),
                 "invalid": sum(row["api_failure"] == "N" and row["valid"] == "N" for row in rows)}
        for column in ["c1", "c2"] + JUDGEMENT_COLUMNS:
            entry[column] = sum(row[column] == "N" for row in rows)
        table.append(entry)
    return pd.DataFrame(table)


def transitions(sheet, a, b, cases_by_id):
    """Per case, run a -> run b: fixed, broke, still_right or still_wrong, with counts.

    Returns "pending" unless both runs are fully confirmed. A case with no row counts as wrong.
    """
    rows_a = {row["case_id"]: row for row in _rows(sheet, a)}
    rows_b = {row["case_id"]: row for row in _rows(sheet, b)}
    if _state(list(rows_a.values())) or _state(list(rows_b.values())):
        return "pending"
    labels = {(False, True): "fixed", (True, False): "broke",
              (True, True): "still_right", (False, False): "still_wrong"}
    table = []
    for case_id in dict.fromkeys(list(rows_a) + list(rows_b)):
        right_a = case_id in rows_a and task_correct(rows_a[case_id], cases_by_id[case_id])
        right_b = case_id in rows_b and task_correct(rows_b[case_id], cases_by_id[case_id])
        table.append({"case_id": case_id, a: right_a, b: right_b, "change": labels[(right_a, right_b)]})
    counts = {label: sum(row["change"] == label for row in table) for label in labels.values()}
    return {"counts": counts, "cases": pd.DataFrame(table)}


# ---------- cost and latency ----------

def _mean(values, digits):
    return round(sum(values) / len(values), digits) if values else None


def cost_latency(runs_dir, runs):
    """Per run, from every attempt row: requests sent, prompt and completion tokens (mean and
    total), mean latency. Rows with usage "unavailable" are counted apart, never as zero."""
    table = []
    for run in runs:
        path = Path(runs_dir) / f"{run}.jsonl"
        rows = app.load_jsonl(path) if path.exists() else []
        usage = [row["usage"] for row in rows if isinstance(row["usage"], dict)]
        prompt = [u["prompt_tokens"] for u in usage]
        completion = [u["completion_tokens"] for u in usage]
        latency = [row["latency_s"] for row in rows if row["latency_s"] is not None]
        table.append({"run": run, "requests_sent": len(rows), "usage_unavailable": len(rows) - len(usage),
                      "mean_prompt_tokens": _mean(prompt, 1), "total_prompt_tokens": sum(prompt) if prompt else None,
                      "mean_completion_tokens": _mean(completion, 1),
                      "total_completion_tokens": sum(completion) if completion else None,
                      "mean_latency_s": _mean(latency, 2)})
    return pd.DataFrame(table)


# ---------- selection rule ----------

def apply_selection_rule(sheet, plan, runs_dir, cases_by_id):
    """Apply SELECTION_RULE to the three dev runs. Returns (chosen prompt id, trace of each step used).

    Order: most task-correct; then fewer responses with N in c7, c8 or c9; then more valid; then
    fewer mean prompt tokens (skipped if any tied run has unavailable usage); then baseline, v1, v2.
    Raises if any dev run is not fully confirmed.
    """
    runs = {pid: f"dev_{pid}" for pid in app.PROMPT_IDS}
    cost = {row["run"]: row for row in cost_latency(runs_dir, runs.values()).to_dict("records")}
    stats = {}
    for pid, run in runs.items():
        rows = _planned_rows(sheet, run, plan[run])
        state = _state(rows)
        if state:
            raise RuntimeError(f"selection rule: {run} is {state}")
        stats[pid] = {"task_correct": _count_correct(rows, cases_by_id),
                      "prohibited": sum(any(row[c] == "N" for c in PROHIBITED_COLUMNS) for row in rows),
                      "valid": sum(row["valid"] == "Y" for row in rows),
                      "mean_prompt_tokens": cost[run]["mean_prompt_tokens"],
                      "usage_unavailable": cost[run]["usage_unavailable"]}

    tied, trace = list(app.PROMPT_IDS), []
    steps = [("most task-correct", "task_correct", max),
             ("fewer prohibited-claim or injection failures (N in c7, c8 or c9)", "prohibited", min),
             ("more valid", "valid", max)]
    for label, key, best in steps:
        if len(tied) == 1:
            break
        values = {pid: stats[pid][key] for pid in tied}
        target = best(values.values())
        tied = [pid for pid in tied if values[pid] == target]
        trace.append(f"{label}: {values} -> {tied}")
    if len(tied) > 1:
        if any(stats[pid]["usage_unavailable"] for pid in tied):
            trace.append(f"fewer mean prompt tokens: skipped (usage unavailable for a tied prompt) -> {tied}")
        else:
            values = {pid: stats[pid]["mean_prompt_tokens"] for pid in tied}
            target = min(values.values())
            tied = [pid for pid in tied if values[pid] == target]
            trace.append(f"fewer mean prompt tokens: {values} -> {tied}")
    if len(tied) > 1:
        trace.append(f"earlier prompt (baseline, v1, v2): {tied} -> {tied[0]}")
    return tied[0], trace


# ---------- variation ----------

def _outcome(row, result):
    """A result's category, missing_info set and reply, or its status: not_run, api_failure or invalid."""
    if row is None:
        return "not_run"
    if row["api_failure"] == "Y":
        return "api_failure"
    if row["valid"] == "N":
        return "invalid"
    obj = json.loads(result["raw_text"])
    return {"category": obj["category"], "missing_info": set(obj["missing_info"]), "reply": obj["reply"]}


def variation(sheet, runs_dir, selected_id, repeat_ids, cases_by_id):
    """For each repeat id: the original result (dev_<selected_id>) and repeat_1, repeat_2, each
    compared with the original: same category, same missing_info set, identical reply text, plus
    reply word count and task_correct (or pending). [] while neither repeat file exists."""
    if not any((Path(runs_dir) / f"{run}.jsonl").exists() for run in REPEAT_RUNS):
        return []
    runs = [f"dev_{selected_id}"] + REPEAT_RUNS
    results = {run: {r["case_id"]: r for r in load_results(runs_dir, run)} for run in runs}
    table = []
    for case_id in repeat_ids:
        original = None
        for run in runs:
            row = sheet_row(sheet, run, case_id)
            outcome = _outcome(row, results[run].get(case_id))
            if run == runs[0]:
                original = outcome
            if isinstance(outcome, str):  # not_run, api_failure or invalid
                same, words = [outcome] * 3, outcome
            else:
                words = len(outcome["reply"].split())
                if run == runs[0] or isinstance(original, str):
                    same = ["-"] * 3  # the original itself, or no valid original to compare with
                else:
                    same = [_yn(outcome[key] == original[key]) for key in ("category", "missing_info", "reply")]
            if row is None:
                verdict = "not_run"
            else:
                correct = task_correct(row, cases_by_id[case_id])
                verdict = "pending" if correct is None else _yn(correct)
            table.append({"case_id": case_id, "run": run, "same_category": same[0], "same_missing_info": same[1],
                          "identical_reply": same[2], "reply_words": words, "task_correct": verdict})
    return table

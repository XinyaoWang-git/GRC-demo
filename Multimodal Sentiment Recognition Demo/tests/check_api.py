"""Run against a started demo with PyTorch: python tests/check_api.py [base-url]."""
import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18765"

def post(body):
    request = urllib.request.Request(BASE + "/api/infer", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)

with urllib.request.urlopen(BASE + "/api/datasets") as response:
    data = json.load(response)
rows = data["social"]["records"]
def request_row(row):
    return {k: row[k] for k in ("id", "target", "text")}
status, body = post({"provider": "qwen", "records": [request_row(r) for r in rows[:100]]})
assert status == 200, (status, body)
assert len(body["results"]) == 100
for row, item in zip(rows, body["results"]):
    assert row["id"] == item["id"]
    actual, expected = item["result"], row["feature_history"]
    for field in ("teacher", "student", "utility", "applied_residual", "raw_residual"):
        assert max(abs(a-b) for a, b in zip(actual[field], expected[field])) < 1e-4, field
    for student, teacher, residual in zip(actual["student"], actual["teacher"], actual["raw_residual"]):
        assert abs(student-teacher-actual["gate"]*residual) < 1e-5
    assert abs(sum(actual["utility"])-1) < 1e-5
for records in ([{**request_row(rows[0]), "target": "unprepared target"}],
                [request_row(rows[0])] * 2,
                [request_row(r) for r in rows[:101]], [],
                [request_row(data["hotel"]["records"][0])]):
    assert post({"provider": "qwen", "records": records})[0] == 422
assert post({"provider": "unknown", "records": [request_row(rows[0])]})[0] == 422
assert post({"provider": "dasco", "records": [request_row(rows[0])]})[1]["results"][0]["result"] is None
print("PASS: 100 direct model outputs, gate equation, validation and missing-output handling")

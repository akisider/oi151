"""Ανοίγει ή ενημερώνει ένα issue όταν αλλάζει το report.md, ώστε να έρχεται ειδοποίηση."""
import json
import subprocess

from data import ROOT

TITLE = "Έλεγχος δημοσκοπήσεων"


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


report = (ROOT / "report.md").read_text(encoding="utf-8").strip()
issues = json.loads(gh("issue", "list", "--state", "open", "--limit", "100", "--json", "number,title,body"))
issue = next((i for i in issues if i["title"] == TITLE), None)
if report and issue is None:
    gh("issue", "create", "--title", TITLE, "--body", report)
elif report and issue["body"].replace("\r\n", "\n").strip() != report:
    gh("issue", "edit", str(issue["number"]), "--body", report)
    gh("issue", "comment", str(issue["number"]), "--body", "Κάτι άλλαξε:\n\n" + report)
elif not report and issue is not None:
    gh("issue", "close", str(issue["number"]), "--comment", "Δεν μένει τίποτα προς έλεγχο.")

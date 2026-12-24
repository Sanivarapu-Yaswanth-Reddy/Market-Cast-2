#!/bin/bash
# Builds the team report, the AI logbook, the five individual reports and the combined PDF (needs Word; Windows).
# Names and classes come from dev/report_people.json (git-ignored).
cd "$(dirname "$0")/.."
D="$(pwd -W)/reports/project_report"
finish() { powershell -ExecutionPolicy Bypass -File dev/finish_project_report.ps1 "$(cygpath -w "$1")" | tail -1; }
python dev/build_project_report.py "$D/MarketCast_Investigatory_Project.docx" && finish "$D/MarketCast_Investigatory_Project.docx"
python dev/build_ai_logbook.py "${LOGBOOK_TEMPLATE:-C:/Users/PC/Downloads/AI investigatory project.docx}" "$D/MarketCast_AI_Project_Logbook.docx" && finish "$D/MarketCast_AI_Project_Logbook.docx"
python - <<'PY' > /tmp/students.txt
import json; [print(s["name"]) for s in json.load(open("dev/report_people.json", encoding="utf-8"))["students"]]
PY
while IFS= read -r name; do
  f="$D/individual/MarketCast_Investigatory_Project_$(echo "$name" | tr -d '.' | tr ' ' '_')"
  python dev/build_project_report.py "$f.docx" "$name" && finish "$f.docx"
done < <(tr -d "\r" < /tmp/students.txt)
python - <<'PY'
import fitz, glob, os
files = sorted(glob.glob("reports/project_report/individual/*.pdf"))
out = fitz.open(); toc = []
for f in files:
    d = fitz.open(f); toc.append([1, os.path.basename(f)[len("MarketCast_Investigatory_Project_"):-4].replace("_", " "), len(out) + 1]); out.insert_pdf(d)
out.set_toc(toc); out.save("reports/project_report/MarketCast_Investigatory_Project_All_Members_Combined.pdf")
print("combined", len(out), "pages from", len(files), "reports")
PY

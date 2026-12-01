"""Checks that the Task 5 / Task 3 numbers agree across every output file, the README and the PDF.
Usage:  python verify_consistency.py   (also the last step of run_all.py)"""
import os, re, sys, pandas as pd
T5, T3 = "task5_classification/", "task3_recommender/"
bad, ok = [], []
def check(cond, msg): (ok if cond else bad).append(msg)

mc = pd.read_csv(T5 + "model_comparison.csv"); sel = mc[mc.Selected].iloc[0]
cv, sd, acc, f1 = sel["CV macro-F1"], sel["CV macro-F1 std"], sel["Test accuracy"], sel["Test macro-F1"]
print(f"model_comparison.csv -> selected {sel.Model}: CV macro-F1 {cv:.3f} +- {sd:.3f}, test acc {acc:.3f}, test macro-F1 {f1:.3f}")

rep = open(T5 + "classification_report.txt").read()
check(f"Selected: {sel.Model} (CV macro-F1 {cv:.3f} +- {sd:.3f})" in rep, "classification_report.txt: selection line matches model_comparison.csv")
m = re.search(r"accuracy\s+([\d.]+)", rep); check(bool(m) and abs(float(m.group(1)) - acc) < 0.0011, "classification_report.txt: test accuracy matches")
m = re.search(r"macro avg\s+[\d.]+\s+[\d.]+\s+([\d.]+)", rep); check(bool(m) and abs(float(m.group(1)) - f1) < 0.0011, "classification_report.txt: test macro-F1 matches")

ab = pd.read_csv(T5 + "ablation_results.csv")
if sel.Model == "Random Forest":
    check(abs(ab.iloc[0]["CV macro-F1"] - cv) < 0.0011, "ablation_results.csv: setting A equals the selected model's CV macro-F1")
imp = pd.read_csv(T5 + "feature_importance.csv", index_col=0)["importance"]

rd = open("README.md", encoding="utf-8").read()
for label, s in [("CV macro-F1", f"CV macro-F1 {cv:.3f}"), ("test accuracy", f"{acc:.1%}"), ("test macro-F1", f"test macro-F1 {f1:.3f}"),
                 ("ablation: no genres", f"without genres {ab.iloc[1]['CV macro-F1']:.3f}")]:
    check(s in rd, f"README.md: {label} ({s})")
t3 = pd.read_csv(T3 + "evaluation_metrics.csv", index_col=0)
check(f"{t3.iloc[1,0]}" in rd and f"{t3.iloc[2,0]}" in rd, "README.md: Task 3 Jaccard scores match evaluation_metrics.csv")

pdf = "Auspify_Internship_Report.pdf"
newest = max(os.path.getmtime(T5 + f) for f in os.listdir(T5) if not f.endswith(".py"))
newest = max(newest, max(os.path.getmtime(T3 + f) for f in os.listdir(T3) if not f.endswith(".py")))
check(os.path.getmtime(pdf) >= newest - 1, "PDF is newer than all task outputs (not stale)")

try:
    from pypdf import PdfReader
    txt = re.sub(r"\s+", " ", " ".join(p.extract_text() for p in PdfReader(pdf).pages))
    checks = [("CV macro-F1", f"{cv:.3f}"), ("CV std", f"{sd:.3f}"), ("test accuracy", f"{acc:.1%}"), ("test macro-F1", f"{f1:.3f}"),
              ("top feature importance", f"{imp.iloc[0]:.2f}")] + [(f"ablation {r.Setting[:2]}", f"{r['CV macro-F1']:.3f}") for _, r in ab.iterrows()]
    for label, s in checks: check(s in txt, f"PDF contains {label} = {s}")
    check("Selected model: " + sel.Model in txt, "PDF names the selected model")
    check("circular" in txt, "PDF explains that the full-feature recommender score is circular")
except ImportError:
    print("(pypdf not installed - skipping PDF text checks; run: pip install pypdf)")

for m_ in ok: print("  OK   ", m_)
for m_ in bad: print("  FAIL ", m_)
print(f"\n{len(ok)} checks passed, {len(bad)} failed.")
sys.exit(1 if bad else 0)

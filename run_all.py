"""Runs the full pipeline (Windows/macOS/Linux):  python run_all.py
Tasks 1, 2, 3, 5 -> report + README results block -> consistency check."""
import subprocess, sys, time
STEPS = ["task1_cleaning/task1_data_cleaning.py", "task2_eda/task2_eda.py", "task3_recommender/task3_recommender.py",
         "task5_classification/task5_classification.py", "build_report.py", "verify_consistency.py"]
for s in STEPS:
    t = time.time(); print(f"\n=== running {s} ===", flush=True)
    if subprocess.run([sys.executable, s]).returncode != 0:
        sys.exit(f"Step failed: {s}")
    print(f"=== done {s} in {time.time()-t:.0f}s ===", flush=True)
print("\nPipeline complete: all outputs regenerated and verified.")

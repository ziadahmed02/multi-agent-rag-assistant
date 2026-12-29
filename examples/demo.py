"""Run: PYTHONPATH=src python examples/demo.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from assistant import Assistant

assistant = Assistant()

print("== straightforward benefits question ==")
print(json.dumps(assistant.ask("demo-1", "How does my deductible work?"),
                 indent=2))

print("\n== sensitive question pauses for a human ==")
paused = assistant.ask("demo-2", "My claim was denied and I want to appeal")
print(json.dumps(paused, indent=2))

print("\n== reviewer approves, graph resumes ==")
print(json.dumps(assistant.resume("demo-2", "approved"), indent=2))

print("\n== telemetry ==")
print(json.dumps(assistant.telemetry.summary(), indent=2))

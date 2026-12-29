"""Structured telemetry.

Every node emits an event. In production these went to a metrics/log
pipeline with per-node latency and outcome counters; here they are collected
in-process and also written as JSON log lines.
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter

logger = logging.getLogger("assistant.telemetry")


class Telemetry:
    def __init__(self) -> None:
        self.counters: Counter = Counter()
        self.events: list[dict] = []

    def emit(self, event: str, **fields) -> None:
        record = {"event": event, "ts": time.time(), **fields}
        self.events.append(record)
        self.counters[event] += 1
        logger.info(json.dumps(record))

    def summary(self) -> dict:
        return {"counters": dict(self.counters), "total_events": len(self.events)}

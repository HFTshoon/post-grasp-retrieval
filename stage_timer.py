"""Minimal stage-level wall-clock profiler shared by the ours pipeline scripts.

Used for the critical-path latency profile: each stage of
the pipeline accumulates its own wall time, and the totals are written into the
artifact that stage already produces, so no extra files or runs are needed.

Deliberately dependency-free and allocation-light; the overhead of one stage()
context is a few microseconds, well below the resolution that matters here.
"""
import json
import time
from contextlib import contextmanager
from pathlib import Path


class StageTimer:
	def __init__(self, label: str = ""):
		self.label = str(label)
		self._t0 = time.perf_counter()
		self.totals: dict[str, float] = {}
		self.counts: dict[str, int] = {}
		self._order: list[str] = []

	def add(self, name: str, seconds: float) -> None:
		if name not in self.totals:
			self.totals[name] = 0.0
			self.counts[name] = 0
			self._order.append(name)
		self.totals[name] += float(seconds)
		self.counts[name] += 1

	@contextmanager
	def stage(self, name: str):
		t = time.perf_counter()
		try:
			yield
		finally:
			self.add(name, time.perf_counter() - t)

	def timed(self, name: str):
		"""Decorator form, for functions with several return points."""
		def deco(fn):
			import functools

			@functools.wraps(fn)
			def wrapper(*a, **kw):
				with self.stage(name):
					return fn(*a, **kw)

			return wrapper

		return deco

	def wall_sec(self) -> float:
		return time.perf_counter() - self._t0

	def as_dict(self) -> dict:
		wall = self.wall_sec()
		measured = sum(self.totals.values())
		return {
			"label": self.label,
			"wall_sec": round(wall, 4),
			"measured_sec": round(measured, 4),
			# Startup, imports, scene loading and anything not wrapped in a stage().
			"unattributed_sec": round(wall - measured, 4),
			"stages": {
				name: {
					"total_sec": round(self.totals[name], 4),
					"count": self.counts[name],
					"mean_sec": round(self.totals[name] / max(self.counts[name], 1), 4),
				}
				for name in self._order
			},
		}

	def dump(self, path) -> None:
		p = Path(path)
		p.parent.mkdir(parents=True, exist_ok=True)
		p.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

	def report(self) -> str:
		d = self.as_dict()
		lines = [f"[timing] {d['label']}: wall {d['wall_sec']:.2f}s"]
		for name, st in sorted(d["stages"].items(), key=lambda kv: -kv[1]["total_sec"]):
			share = 100.0 * st["total_sec"] / d["wall_sec"] if d["wall_sec"] > 0 else 0.0
			lines.append(
				f"[timing]   {name:<28} {st['total_sec']:8.2f}s  ({share:4.1f}%)  "
				f"n={st['count']:<4} mean {st['mean_sec']:.3f}s"
			)
		lines.append(f"[timing]   {'(unattributed)':<28} {d['unattributed_sec']:8.2f}s")
		return "\n".join(lines)

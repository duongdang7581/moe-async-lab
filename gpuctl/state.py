"""Ghi lại mọi thứ `up` đã tạo, để `down` dọn đúng và đủ (kể cả khi `up` dừng giữa chừng)."""
from __future__ import annotations

import json
import time
from pathlib import Path


class StateStore:
    def __init__(self, base_dir, project):
        self.path = Path(base_dir) / ".gpuctl" / f"{project}.json"

    def load(self):
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def delete(self):
        if self.path.exists():
            self.path.unlink()


def new_state(project, spec_path, simulated):
    return {"project": project, "spec": str(spec_path), "simulated": simulated,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "mig_enabled_by_us": [],
            "mig_instances": [], "mps_daemons": [], "containers": [], "assignments": {}}

"""Paths inside a project folder, and small file helpers shared by every stage."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


class SitetuneError(Exception):
    """An error the user can act on. The CLI prints it without a traceback."""


@dataclass(frozen=True)
class Project:
    root: Path

    @classmethod
    def at(cls, path: str | os.PathLike) -> "Project":
        return cls(Path(path).resolve())

    # files and folders -------------------------------------------------
    @property
    def config_path(self) -> Path:
        return self.root / "project.yaml"

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    @property
    def manifest_path(self) -> Path:
        return self.frames_dir / "manifest.csv"

    @property
    def clips_path(self) -> Path:
        return self.frames_dir / "clips.csv"

    @property
    def splits_path(self) -> Path:
        return self.root / "splits.json"

    @property
    def labelling_dir(self) -> Path:
        return self.root / "labelling"

    @property
    def labels_path(self) -> Path:
        return self.root / "labels" / "labels.json"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def eval_dir(self) -> Path:
        return self.root / "eval"

    @property
    def infer_dir(self) -> Path:
        return self.root / "infer"

    @property
    def report_dir(self) -> Path:
        return self.root / "report"

    @property
    def export_dir(self) -> Path:
        return self.root / "export"

    def require(self, path: Path, hint: str) -> Path:
        if not path.exists():
            raise SitetuneError(f"{path.relative_to(self.root)} not found. {hint}")
        return path

    def run_dir(self, run: str | None) -> Path:
        """Resolve a run name (or the latest run when None)."""
        if run is None:
            latest = self.runs_dir / "LATEST"
            if not latest.exists():
                raise SitetuneError("No training run found. Run `sitetune train` first.")
            run = latest.read_text(encoding="utf-8").strip()
        path = Path(run)
        if not path.is_absolute():
            path = self.runs_dir / run
        if not (path / "best.pt").exists():
            raise SitetuneError(f"Run {run} has no best.pt checkpoint.")
        return path

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()


# --- file helpers -----------------------------------------------------------

def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

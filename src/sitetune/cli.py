"""Command-line entry point: `sitetune <command> ...`."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from .project import Project, SitetuneError


def init_project(path: Path, customer: str = "", site: str = "", force: bool = False, log=print) -> Project:
    from .config import render_template

    project = Project.at(path)
    if project.config_path.exists() and not force:
        raise SitetuneError(f"{project.config_path} already exists (use --force to overwrite it)")
    project.root.mkdir(parents=True, exist_ok=True)
    project.raw_dir.mkdir(exist_ok=True)
    project.config_path.write_text(render_template(customer, site), encoding="utf-8")
    log(f"Created {project.config_path}")
    log(f"Next: put footage in {project.raw_dir}, edit the class list in project.yaml, "
        f"then run `sitetune ingest {path}`.")
    return project


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sitetune", description="Site-specific detector training and reporting.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="create a project folder with a project.yaml")
    s.add_argument("project")
    s.add_argument("--customer", default="")
    s.add_argument("--site", default="")
    s.add_argument("--force", action="store_true", help="overwrite an existing project.yaml")

    s = sub.add_parser("ingest", help="extract frames, dedup, split by clip and time")
    s.add_argument("project")
    s.add_argument("--source", help="folder of videos/images (default: <project>/raw)")

    s = sub.add_parser("prelabel", help="propose boxes and export Label Studio tasks")
    s.add_argument("project")
    s.add_argument("--run", help="use a trained run instead of the generic pretrained model")

    s = sub.add_parser("import", help="import a Label Studio JSON export and validate it")
    s.add_argument("project")
    s.add_argument("export_json")

    s = sub.add_parser("train", help="fine-tune the detector")
    s.add_argument("project")

    s = sub.add_parser("evaluate", help="evaluate on the test split against the baselines")
    s.add_argument("project")
    s.add_argument("--run")

    s = sub.add_parser("infer", help="annotated video and alert events for one video")
    s.add_argument("project")
    s.add_argument("video")
    s.add_argument("--run")

    s = sub.add_parser("report", help="build the customer HTML report from eval/")
    s.add_argument("project")

    s = sub.add_parser("export", help="export to ONNX and verify against PyTorch")
    s.add_argument("project")
    s.add_argument("--run")

    s = sub.add_parser("demo", help="download public data and run every stage end to end")
    s.add_argument("--dir", default="demo_project")
    s.add_argument("--images", type=int, default=120, help="photos to download (a fifth are empty scenes)")
    s.add_argument("--epochs", type=int, default=12)
    return p


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = _parser().parse_args(argv)
    try:
        if args.command == "init":
            init_project(Path(args.project), args.customer, args.site, args.force)
        elif args.command == "ingest":
            from .ingest import ingest
            ingest(Project.at(args.project), Path(args.source) if args.source else None)
        elif args.command == "prelabel":
            from .labels import prelabel
            prelabel(Project.at(args.project), args.run)
        elif args.command == "import":
            from .labels import import_labels
            import_labels(Project.at(args.project), Path(args.export_json))
        elif args.command == "train":
            from .train import train
            train(Project.at(args.project))
        elif args.command == "evaluate":
            from .evaluate import evaluate
            evaluate(Project.at(args.project), args.run)
        elif args.command == "infer":
            from .infer import infer
            infer(Project.at(args.project), Path(args.video), args.run)
        elif args.command == "report":
            from .report import build_report
            build_report(Project.at(args.project))
        elif args.command == "export":
            from .export import export
            ok = export(Project.at(args.project), args.run)
            return 0 if ok else 1
        elif args.command == "demo":
            from .demo import run_demo
            run_demo(Path(args.dir), n_images=args.images, epochs=args.epochs)
    except SitetuneError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

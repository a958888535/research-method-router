from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from execution.builder import build_run_package  # noqa: E402
from execution.builder import (  # noqa: E402
    load_prepared_manifest,
    load_routing_decision,
    prepare_run_inputs,
    scaffold_run_package,
)
from execution.manifest import write_json  # noqa: E402
from execution.runtime import run_package  # noqa: E402
from reports.diagnosis import render_diagnosis_markdown  # noqa: E402
from router.hints import build_route_hints  # noqa: E402
from router.router import MethodRouter  # noqa: E402


def _route_command(args: argparse.Namespace) -> int:
    router = MethodRouter.load_default(ROOT)
    decision = router.route(
        args.prompt,
        hints=build_route_hints(
            tabular_input=args.tabular_input,
            text_input=args.text_input,
            vision_input=args.vision_input,
            target_column=args.target_column,
            label_column=args.label_column,
            entity_column=args.entity_column,
            time_column=args.time_column,
        ),
    )
    output_path = Path(args.output).resolve()
    write_json(output_path, decision)
    print(output_path)
    return 0


def _diagnose_command(args: argparse.Namespace) -> int:
    router = MethodRouter.load_default(ROOT)
    decision = router.route(
        args.prompt,
        hints=build_route_hints(
            tabular_input=args.tabular_input,
            text_input=args.text_input,
            vision_input=args.vision_input,
            target_column=args.target_column,
            label_column=args.label_column,
            entity_column=args.entity_column,
            time_column=args.time_column,
        ),
    )
    output_path = Path(args.output).resolve()
    write_json(output_path, decision)
    if args.report_output:
        report_path = Path(args.report_output).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_diagnosis_markdown(args.prompt, decision),
            encoding="utf-8",
        )
    print(output_path)
    return 0


def _prepare_command(args: argparse.Namespace) -> int:
    package_dir = Path(args.output_root).resolve() / args.run_id
    prepare_run_inputs(
        package_dir=package_dir,
        run_id=args.run_id,
        tabular_input=args.tabular_input,
        text_input=args.text_input,
        vision_input=args.vision_input,
        target_column=args.target_column,
        entity_column=args.entity_column,
        time_column=args.time_column,
        label_column=args.label_column,
    )
    print(package_dir)
    return 0


def _scaffold_command(args: argparse.Namespace) -> int:
    package_dir = Path(args.package_dir).resolve()
    decision = load_routing_decision(args.routing_decision)
    prepared_manifest = load_prepared_manifest(args.prepared_manifest)
    scaffold_run_package(
        package_dir=package_dir,
        prompt=args.prompt,
        routing_decision=decision,
        prepared_manifest=prepared_manifest,
    )
    print(package_dir)
    return 0


def _run_command(args: argparse.Namespace) -> int:
    result = run_package(args.package_dir)
    print(result.get("status", "completed"))
    return 0


def _build_run_package_command(args: argparse.Namespace) -> int:
    package_dir = build_run_package(
        prompt=args.prompt,
        output_root=args.output_root,
        run_id=args.run_id,
        tabular_input=args.tabular_input,
        text_input=args.text_input,
        vision_input=args.vision_input,
        target_column=args.target_column,
        entity_column=args.entity_column,
        time_column=args.time_column,
        label_column=args.label_column,
    )
    print(package_dir)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Research method router CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    route_parser = subparsers.add_parser("route", help="Route a research prompt.")
    route_parser.add_argument("--prompt", required=True)
    route_parser.add_argument("--output", required=True)
    route_parser.add_argument("--tabular-input")
    route_parser.add_argument("--text-input")
    route_parser.add_argument("--vision-input")
    route_parser.add_argument("--target-column")
    route_parser.add_argument("--entity-column")
    route_parser.add_argument("--time-column")
    route_parser.add_argument("--label-column")
    route_parser.set_defaults(func=_route_command)

    diagnose_parser = subparsers.add_parser(
        "diagnose",
        help="Diagnose a research prompt and emit workflow guidance for ambiguous or explicit requests.",
    )
    diagnose_parser.add_argument("--prompt", required=True)
    diagnose_parser.add_argument("--output", required=True)
    diagnose_parser.add_argument("--report-output")
    diagnose_parser.add_argument("--tabular-input")
    diagnose_parser.add_argument("--text-input")
    diagnose_parser.add_argument("--vision-input")
    diagnose_parser.add_argument("--target-column")
    diagnose_parser.add_argument("--entity-column")
    diagnose_parser.add_argument("--time-column")
    diagnose_parser.add_argument("--label-column")
    diagnose_parser.set_defaults(func=_diagnose_command)

    prepare_parser = subparsers.add_parser("prepare", help="Prepare tabular/text inputs.")
    prepare_parser.add_argument("--run-id", required=True)
    prepare_parser.add_argument("--output-root", required=True)
    prepare_parser.add_argument("--tabular-input")
    prepare_parser.add_argument("--text-input")
    prepare_parser.add_argument("--vision-input")
    prepare_parser.add_argument("--target-column")
    prepare_parser.add_argument("--entity-column")
    prepare_parser.add_argument("--time-column")
    prepare_parser.add_argument("--label-column")
    prepare_parser.set_defaults(func=_prepare_command)

    scaffold_parser = subparsers.add_parser("scaffold", help="Scaffold a full run package from routed and prepared artifacts.")
    scaffold_parser.add_argument("--package-dir", required=True)
    scaffold_parser.add_argument("--prompt", required=True)
    scaffold_parser.add_argument("--routing-decision", required=True)
    scaffold_parser.add_argument("--prepared-manifest", required=True)
    scaffold_parser.set_defaults(func=_scaffold_command)

    run_parser = subparsers.add_parser("run", help="Run a prepared package.")
    run_parser.add_argument("--package-dir", required=True)
    run_parser.set_defaults(func=_run_command)

    build_parser = subparsers.add_parser(
        "build-run-package", help="Route, prepare, and scaffold a research run package."
    )
    build_parser.add_argument("--prompt", required=True)
    build_parser.add_argument("--output-root", required=True)
    build_parser.add_argument("--run-id")
    build_parser.add_argument("--tabular-input")
    build_parser.add_argument("--text-input")
    build_parser.add_argument("--vision-input")
    build_parser.add_argument("--target-column")
    build_parser.add_argument("--entity-column")
    build_parser.add_argument("--time-column")
    build_parser.add_argument("--label-column")
    build_parser.set_defaults(func=_build_run_package_command)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

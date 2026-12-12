"""Archive-independent molecular generation and historical reproduction."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from amortized_molgen.evaluation.archive import ANALYSES


def _register_functions(specs):
    functions = {}
    for spec in specs:
        name, equals, definition = spec.partition("=")
        module, colon, attribute = definition.partition(":")
        if (
            not equals
            or not colon
            or not all((name, module, attribute))
            or name in functions
        ):
            raise ValueError(
                "Use one --function NAME=MODULE:ATTRIBUTE per trusted callable"
            )
        try:
            function = getattr(importlib.import_module(module), attribute)
        except (ImportError, AttributeError) as exc:
            raise ValueError(
                f"Cannot import trusted callable {definition}: {exc}"
            ) from exc
        if not callable(function):
            raise ValueError(f"Trusted callable {definition} is not callable")
        functions[name] = function
    return functions


def _reproduce(args):
    results = {
        name: ANALYSES[name](args.archive_root) for name in args.analysis or ANALYSES
    }
    report = json.dumps(results, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report)


def _historical_preprocess(args, parser):
    if args.source_csv is None or args.output_root is None:
        parser.error("preprocess needs --config or both historical positional paths")
    from amortized_molgen.chemistry.preprocessing import (
        PreprocessingConfig,
        run_preprocessing,
    )

    run_preprocessing(
        PreprocessingConfig(
            data_csv=str(args.source_csv),
            out_dir=str(args.output_root),
            smiles_col=args.smiles_column or "smiles",
        )
    )


def _run_workflow(args):
    from amortized_molgen import workflow

    config = workflow.load_config(args.config)
    functions = _register_functions(args.function)
    if args.command == "evaluate":
        from amortized_molgen.workflow.storage import read_jsonl

        attempts = read_jsonl(args.attempts) if args.attempts else None
        _, summary = workflow.evaluate(config, attempts, functions=functions)
        print(json.dumps(summary, indent=2))
    elif args.command == "generate":
        attempts = workflow.generate(
            config,
            cvae=args.cvae_checkpoint,
            student=args.student_checkpoint,
            surrogates=args.surrogate_checkpoint,
            banks=args.banks,
            functions=functions,
            hashes={
                "cvae": args.cvae_sha256,
                "student": args.student_sha256,
                "surrogates": args.surrogate_sha256,
            },
        )
        print(
            f"Recorded {len(attempts)} attempts in {Path(config.workdir) / 'attempts.jsonl'}"
        )
    elif args.command == "run":
        _, summary = workflow.run(config, functions=functions)
        print(json.dumps(summary, indent=2))
    else:
        command = getattr(workflow, args.command.replace("-", "_"))
        options = {"resume": args.resume} if args.command == "train-cvae" else {}
        command(config, functions=functions, **options)
        print(f"Output directory {config.workdir}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("audit", "Recompute scientific results from original experimental records"),
        ("reproduce", "Replay analyses against an authorized historical archive"),
    ):
        audit = subparsers.add_parser(name, help=help_text)
        audit.add_argument("archive_root", type=Path)
        audit.add_argument("--analysis", choices=tuple(ANALYSES), action="append")
        audit.add_argument("--output", type=Path)
    commands = {
        "preprocess": "Standardize, annotate and split a user molecular CSV",
        "train-cvae": "Train and select a conditional graph VAE",
        "train-surrogates": "Encode latent banks and train the surrogate ensemble",
        "optimize": "Create matched bounded teacher endpoints in all partitions",
        "train-student": "Distill teacher corrections into a residual MLP",
        "generate": "Decode user-trained or published models",
        "evaluate": "Qualify every attempted product and summarize diversity",
        "run": "Preprocess, train, generate and evaluate with one configuration",
    }
    for name, help_text in commands.items():
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument(
            "--config",
            type=Path,
            required=name != "preprocess",
            help="Path to JSON configuration",
        )
        sub.add_argument(
            "--function",
            action="append",
            default=[],
            metavar="NAME=MODULE:ATTRIBUTE",
            help="Explicitly import a trusted local predicate or descriptor",
        )
        if name == "preprocess":
            sub.add_argument(
                "source_csv", type=Path, nargs="?", help="Historical source CSV"
            )
            sub.add_argument(
                "output_root",
                type=Path,
                nargs="?",
                help="Historical preprocessing output directory",
            )
            sub.add_argument(
                "--smiles-column", help="Historical SMILES column (default: smiles)"
            )
        if name == "train-cvae":
            sub.add_argument(
                "--resume",
                action="store_true",
                help="Resume from the latest CVAE training checkpoint",
            )
        if name == "generate":
            sub.add_argument("--cvae-checkpoint", type=Path)
            sub.add_argument("--student-checkpoint", type=Path)
            sub.add_argument("--surrogate-checkpoint", type=Path)
            sub.add_argument("--banks", type=Path)
            sub.add_argument("--cvae-sha256")
            sub.add_argument("--student-sha256")
            sub.add_argument("--surrogate-sha256")
        if name == "evaluate":
            sub.add_argument(
                "--attempts",
                type=Path,
                help="Input JSONL (default: attempts.jsonl in workdir)",
            )
    args = parser.parse_args(argv)
    try:
        if args.command in {"audit", "reproduce"}:
            _reproduce(args)
        elif args.command == "preprocess" and args.config is None:
            if args.function:
                parser.error("--function requires --config")
            _historical_preprocess(args, parser)
        else:
            if args.command == "preprocess" and (
                args.source_csv or args.output_root or args.smiles_column
            ):
                parser.error("Use --config or the historical positional arguments")
            _run_workflow(args)
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            parser.error(
                "Install amortized-molecular-generation[training] for model commands"
            )
        raise
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

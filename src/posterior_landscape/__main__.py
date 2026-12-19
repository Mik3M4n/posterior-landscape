"""Console entry point: one command runs or resumes the whole pipeline."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .config import load_settings
from .pipeline import run
from .validation import validate_configuration


def main(argv: list[str] | None = None) -> int:
    arguments_text = list(sys.argv[1:] if argv is None else argv)
    if (
        arguments_text
        and arguments_text[0] not in {"run", "validate", "catalogue", "reselect"}
        and not arguments_text[0].startswith("-")
    ):
        arguments_text.insert(0, "run")
    parser = argparse.ArgumentParser(
        prog="posterior-landscape",
        description="Analyze posterior two-dimensional density landscapes.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run or resume an analysis")
    run_parser.add_argument("settings", help="Path to settings.ini")
    catalogue = subparsers.add_parser(
        "catalogue", help="Extract a 2D candidate catalogue"
    )
    catalogue.add_argument("settings", help="INI with [catalogue] enabled=true")
    catalogue.add_argument(
        "--draws", type=int, help="Measure a systematic subset with the full median"
    )
    selection = subparsers.add_parser(
        "reselect", help="Reassign saved peaks, pits and shoulders"
    )
    selection.add_argument(
        "source", help="Directory holding the saved candidate catalogue"
    )
    selection.add_argument(
        "--output", required=True, help="New directory for reselected results"
    )
    for kind in ("peak", "pit", "shoulder"):
        rules = (
            ("legacy", "relative", "recurrence")
            if kind == "shoulder"
            else ("legacy", "relative")
        )
        selection.add_argument(f"--{kind}-rule", choices=rules)
        selection.add_argument(f"--{kind}-min", type=float)
    selection.add_argument("--distance-fraction", type=float)
    selection.add_argument("--minimum-scales", type=int)
    for switch in ("mixed", "separate-associated", "require-recurrence"):
        selection.add_argument(f"--{switch}", action=argparse.BooleanOptionalAction)
    validate_parser = subparsers.add_parser(
        "validate", help="Validate input and resolved settings without analysis"
    )
    validate_parser.add_argument("settings", help="Path to settings.ini")
    validate_parser.add_argument("--json", action="store_true", dest="as_json")
    validate_parser.add_argument(
        "--all-draws",
        action="store_true",
        help="Stream and audit every density draw, without feature extraction",
    )
    arguments = parser.parse_args(arguments_text)

    try:
        if arguments.command == "reselect":
            from .reselect import reselect

            changes = {
                k: v
                for k, v in vars(arguments).items()
                if k not in {"command", "source", "output"} and v is not None
            }
            print(reselect(arguments.source, arguments.output, **changes))
            return 0
        settings = load_settings(arguments.settings)
        if arguments.command == "catalogue":
            from .catalogue import run_catalogue

            run_catalogue(settings, draws=arguments.draws)
            return 0
        if arguments.command == "validate":
            report = validate_configuration(settings, all_draws=arguments.all_draws)
            if arguments.as_json:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                print(
                    f"Valid: {report['draws']} draws on {report['shape'][0]} x "
                    f"{report['shape'][1]}; domain={report['domain']}; "
                    f"input measure={report['input_density_measure']}; "
                    f"external={report['external_parameter']['available']}."
                )
                print(
                    f"Grid placement: {report['grid_location']}; native measure: "
                    f"{report['grid_measure']}; "
                    f"quadrature={report['quadrature']['quadrature_method']}; "
                    f"active cells={report['active_mask_cells']}; "
                    f"diagonal cells={report['active_diagonal_cells']}."
                )
                audit = report["raw_normalization"]
                print(
                    f"Raw integrals ({report['audited_draws']} audited draws): "
                    f"min={audit['minimum']:.12g}, p05={audit['percentile_5']:.12g}, "
                    f"median={audit['median']:.12g}, p95={audit['percentile_95']:.12g}, "
                    f"max={audit['maximum']:.12g}; "
                    f"maximum error={report['maximum_input_normalization_error']:.6g}."
                )
                print(
                    f"Post-normalization error={report['maximum_post_normalization_error']:.6g}; "
                    f"marginal-normalization error="
                    f"{report['maximum_marginal_normalization_error']:.6g}."
                )
                for warning in report["warnings"]:
                    print(f"WARNING: {warning}")
        else:
            run(settings)
    except KeyboardInterrupt:
        print("Interrupted. Run the same command to retry.", file=sys.stderr)
        return 130
    except Exception as error:  # noqa: BLE001 - the CLI boundary reports cleanly.
        print(f"posterior-landscape: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

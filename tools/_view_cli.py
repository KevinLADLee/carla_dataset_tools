"""Preserve literal, copyable examples in each viewer's command-line help."""

import argparse
import traceback


def example_parser(description, command, *examples, indent="  "):
    """Each example has one title and one or more invocations of the command."""
    groups = [
        "\n".join(
            [f"{indent}# {title}", *(f"{indent}{command} {args}" for args in options)]
        )
        for title, *options in examples
    ]
    epilog = "\nExamples:\n" + "\n\n".join(groups) + "\n        "
    return argparse.ArgumentParser(
        description=description,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def number(parser, name, default, title, *, note=""):
    """Keep numeric option types, defaults and help text in sync."""
    help_text = f"{title} (default: {default:g}{note})"
    parser.add_argument(name, type=type(default), default=default, help=help_text)


def trace_error(message):
    print(message)
    traceback.print_exc()
    return 1

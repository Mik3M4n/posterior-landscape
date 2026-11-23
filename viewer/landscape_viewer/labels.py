"""Names for menus and optional mathematical labels for rendered products."""
import re


def display_name(options, default):
    # Keep older views with a plain-text `label` working as before.
    label = options.get("label", "")
    return options.get("name") or (label if "$" not in label else "") or default


def display_label(options, name, default=None):
    return options.get("label") or options.get("name") or default or name


def validate_label(value):
    value = value.strip()
    if "$" in value:
        from matplotlib.mathtext import MathTextParser
        if len(re.findall(r"(?<!\\)\$", value)) % 2:
            raise ValueError("Close each mathematical label with $, for example $\\Omega_m$.")
        try:
            MathTextParser("path").parse(value)
        except ValueError as exc:
            raise ValueError("Invalid mathematical label. Use supported notation such as $\\Omega_m$ or $\\mathcal{C}_{20}$.") from exc
    return value


def latex_label(value):
    """Preserve validated math spans; escape ordinary text for the census export."""
    substitutions = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_",
                     "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}",
                     "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    parts = re.split(r"((?<!\\)\$.*?(?<!\\)\$)", validate_label(value))
    return "".join(part if i % 2 else "".join(substitutions.get(c, c) for c in part)
                   for i, part in enumerate(parts))

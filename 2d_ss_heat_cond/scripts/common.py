"""Code shared by the pipeline steps: config loading and checks, command line, provenance.

Needs only PyYAML besides the standard library, so it works in every step's environment.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent  # the folder that contains scripts/
DEFAULT_CONFIG = PROJECT_DIR / "heat_cond-config.yaml"
DEVICES = ("auto", "gpu", "cpu")
RANGE_KEYS = [("dissipation", "amplitude_range"), ("dissipation", "frequency_range"),
              ("dissipation", "phase_range_pi"), ("sources", "strength_range"),
              ("sources", "position_range")]
# Random parameters: (section, name, key of the value used when <name>_random is false)
RANDOM_PARAMS = [("dissipation", "amplitude", "amplitude_fixed"),
                 ("dissipation", "frequency", "frequency_fixed"),
                 ("dissipation", "phase", "phase_fixed_pi"),
                 ("sources", "strength", "strength_fixed"),
                 ("sources", "position", "position_fixed")]
# Numeric config entries and their type. PyYAML reads e.g. `1e-8` as a string, so these
# are converted explicitly when the config is loaded.
INT_KEYS = [("run", "n"), ("run", "seed"), ("sources", "count"),
            ("solver", "max_iterations"), ("plot", "dpi"), ("dissipation", "frequency_range"),
            ("dissipation", "frequency_fixed")]
FLOAT_KEYS = [("dissipation", "constant"), ("dissipation", "amplitude_range"),
              ("dissipation", "phase_range_pi"), ("sources", "sigma"),
              ("sources", "strength_range"), ("sources", "position_range"),
              ("solver", "tolerance"), ("dissipation", "amplitude_fixed"),
              ("dissipation", "phase_fixed_pi"), ("sources", "strength_fixed"),
              ("sources", "position_fixed")]


def warn(msg):
    print(f"WARNING: {msg}", file=sys.stderr)


def is_under_resolved(n, sigma):
    """The grid is under-resolved if a source (width sigma) spans fewer than 3 grid steps h."""
    return sigma < 3.0 / (n + 1)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def load_config(path, overrides):
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["run"].update({k: v for k, v in overrides.items() if v is not None})
    cfg["run"]["outdir"] = Path(cfg["run"]["outdir"])
    for sec, name, _ in RANDOM_PARAMS:
        cfg[sec].setdefault(f"{name}_random", True)  # configs without the flag: random
    convert_numbers(cfg)
    validate_config(cfg)
    return cfg


def to_number(value, kind, name):
    """Convert a config value (number or numeric string such as '1e-8') to int or float."""
    if kind is int and isinstance(value, int) and not isinstance(value, bool):
        return value  # keep exact (large seeds would lose precision through float)
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"Invalid config: {name} must be a number, got {value!r}")
    if kind is int:
        if not x.is_integer():
            raise SystemExit(f"Invalid config: {name} must be an integer, got {value!r}")
        return int(x)
    return x


def convert_numbers(cfg):
    for kind, keys in ((int, INT_KEYS), (float, FLOAT_KEYS)):
        for sec, key in keys:
            if key not in cfg[sec]:
                continue  # *_fixed values are only needed when the parameter isn't random
            value, name = cfg[sec][key], f"{sec}.{key}"
            if key == "position_fixed":  # list of [x, y] pairs
                cfg[sec][key] = [[to_number(v, kind, name) for v in pair] for pair in value]
            elif isinstance(value, list):
                cfg[sec][key] = [to_number(v, kind, name) for v in value]
            else:
                cfg[sec][key] = to_number(value, kind, name)


def validate_config(cfg):
    def check(cond, msg):
        if not cond:
            raise SystemExit(f"Invalid config: {msg}")

    run, dis, src, sol = cfg["run"], cfg["dissipation"], cfg["sources"], cfg["solver"]
    check(run["n"] >= 1, "run.n must be >= 1")
    check(run["seed"] >= 0, "run.seed must be >= 0")
    check(run["device"] in DEVICES, "run.device must be auto, gpu or cpu")
    for sec, key in RANGE_KEYS:
        r = cfg[sec][key]
        check(len(r) == 2 and r[0] <= r[1], f"{sec}.{key} must be [lo, hi] with lo <= hi")
    for sec, name, fixed in RANDOM_PARAMS:
        check(isinstance(cfg[sec][f"{name}_random"], bool),
              f"{sec}.{name}_random must be true or false")
        check(cfg[sec][f"{name}_random"] or fixed in cfg[sec],
              f"{sec}.{fixed} is needed when {sec}.{name}_random is false")
    if not src["position_random"]:
        pos = src["position_fixed"]
        check(len(pos) == src["count"] and all(len(xy) == 2 for xy in pos),
              "sources.position_fixed must have one [x, y] per source (sources.count)")
        check(all(0 < v < 1 for xy in pos for v in xy),
              "sources.position_fixed values must be inside (0, 1)")
    amplitudes = dis["amplitude_range"] if dis["amplitude_random"] else [dis["amplitude_fixed"]]
    check(dis["constant"] - max(abs(a) for a in amplitudes) > 0,
          "dissipation.constant - max|amplitude| must be > 0 (c must stay positive for CG)")
    check(src["count"] >= 0, "sources.count must be >= 0")
    check(src["sigma"] > 0, "sources.sigma must be > 0")
    check(sol["tolerance"] > 0, "solver.tolerance must be > 0")
    check(sol["max_iterations"] >= 1, "solver.max_iterations must be >= 1")


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def config_from_cli(description, overrides, default_config=None):
    """Read the command line and return the checked config.

    overrides: the run settings (n, seed, outdir, device) this script lets the user override.
    default_config: used without --config; if None, --config is required.
    """
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    if default_config is None:
        ap.add_argument("--config", type=Path, required=True,
                        help="the config.yaml written by assemble.py")
    else:
        ap.add_argument("--config", type=Path, default=default_config,
                        help=f"YAML config file (default: {default_config.name} in the project folder)")
    options = {"n": dict(type=int), "seed": dict(type=int), "outdir": dict(type=Path),
               "device": dict(choices=DEVICES)}
    for name in overrides:
        ap.add_argument(f"--{name}", help=f"override run.{name}", **options[name])
    args = ap.parse_args()
    return load_config(args.config, {name: getattr(args, name) for name in overrides})


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def save_provenance(cfg, argv):
    """Write the settings used and the code version to outdir.

    config.yaml    the config after command-line overrides
    git_info.txt   command line, git commit and uncommitted changes
    git_diff.patch uncommitted changes to tracked files (if any)
    """
    outdir = cfg["run"]["outdir"]
    outdir.mkdir(parents=True, exist_ok=True)

    used = {sec: dict(vals) for sec, vals in cfg.items()}
    used["run"]["outdir"] = str(used["run"]["outdir"])
    with open(outdir / "config.yaml", "w") as fh:
        yaml.safe_dump(used, fh, sort_keys=False)

    def git(*args):
        try:
            res = subprocess.run(["git", *args], cwd=PROJECT_DIR,
                                 capture_output=True, text=True)
        except FileNotFoundError:  # git not installed
            return None
        return res.stdout if res.returncode == 0 else None

    lines = [f"command: {' '.join(argv)}"]
    (outdir / "git_diff.patch").unlink(missing_ok=True)  # don't keep one from an earlier run
    commit = git("rev-parse", "HEAD")
    if commit is None:
        lines.append("commit: unknown (git not available or not a repository)")
    else:
        status = git("status", "--short") or ""
        lines += [f"commit: {commit.strip()}",
                  "uncommitted changes (git status):" if status else "uncommitted changes: none"]
        lines += status.splitlines()
        diff = git("diff", "HEAD") or ""
        if diff:
            (outdir / "git_diff.patch").write_text(diff)
    (outdir / "git_info.txt").write_text("\n".join(lines) + "\n")

#!/usr/bin/env python
"""2D steady-state heat conduction on the unit square.

    -lap(T) + c(x,y) T = f(x,y)  in (0,1)^2,   T = 0 on the boundary

Runs the whole pipeline in one Python process. The steps are the same code as the separate
scripts, which pass data through the same files in outdir:

    1. assemble.py      -> A.npz, b.npy
    2. solve.py         -> x.npy, run_record.json
    3. postprocess.py   -> temperature_map.png

All parameters are read from a YAML config file (default: heat_cond-config.yaml in the
project folder). n, seed, outdir and device can be overridden on the command line.

    python scripts/heat_conduction_2d.py                       # uses heat_cond-config.yaml
    python scripts/heat_conduction_2d.py --config my.yaml      # another config file
    python scripts/heat_conduction_2d.py --n 128 --seed 3      # override single values
"""

import sys

from assemble import assemble
from common import DEFAULT_CONFIG, config_from_cli, save_provenance
from postprocess import postprocess, validate_plot_config
from solve import solve


def main():
    cfg = config_from_cli(__doc__, ("n", "seed", "outdir", "device"), DEFAULT_CONFIG)
    validate_plot_config(cfg)  # checked here too, so a typo fails before the solve
    save_provenance(cfg, sys.argv)

    assemble(cfg)
    if not solve(cfg)["converged"]:
        sys.exit(1)
    postprocess(cfg)


if __name__ == "__main__":
    main()

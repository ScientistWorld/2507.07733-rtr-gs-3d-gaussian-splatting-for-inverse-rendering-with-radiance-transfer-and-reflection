#!/usr/bin/env python3
"""Run an RTR-GS entry script with a chosen RNG seed.

The vendored code hard-codes seed 0 in utils.general_utils.safe_state. This
wrapper replaces that function with one that reads RT_SEED, then executes the
target script as __main__. It must be launched with cwd = method/RTR-GS.

    RT_SEED=1 python redteam/_common/seeded.py train.py <train.py args...>
"""

import os
import random
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

import utils.general_utils as general_utils  # noqa: E402

SEED = int(os.environ.get("RT_SEED", "0"))


def safe_state(silent):  # same body as the original, seed made configurable
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.set_device(torch.device("cuda:0"))


general_utils.safe_state = safe_state

script = sys.argv[1]
sys.argv = sys.argv[1:]
print(f"[redteam] running {script} with seed {SEED}", flush=True)
runpy.run_path(script, run_name="__main__")

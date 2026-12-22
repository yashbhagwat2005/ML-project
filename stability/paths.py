"""Where a dataset's cache and results live.

The default is KuaiRec, with exactly the paths the code always used. Setting the environment
variable STABILITY_DATASET=kuairand switches every module that imports from here (and every worker
process, which inherits the environment) to the second dataset:

    STABILITY_DATASET=kuairand python -m stability.experiment prepare --config configs/stability_kuairand.yaml
"""
import os

DATASET = os.environ.get("STABILITY_DATASET", "kuairec")
CACHE = os.path.join("data", DATASET, "prepared.npz")
SIDE_CACHE = os.path.join("data", DATASET, "side_info.npz")
OUT = os.path.join("results", DATASET, "stability")

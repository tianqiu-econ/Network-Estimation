"""JSON output with numpy types and run metadata."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np


class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def dump_json(obj, path, meta=None):
    out = dict(obj)
    out['_meta'] = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), argv=sys.argv, **(meta or {}))
    with open(path, 'w') as f:
        json.dump(out, f, indent=1, cls=NumpyEncoder)
    return path


def load_json(path, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path) as f:
        return json.load(f)


def sections(all_secs, argv=None):
    """Sections requested on the command line (default: all): ``python run.py A C``."""
    argv = sys.argv[1:] if argv is None else argv
    return [a for a in argv if a in all_secs] or list(all_secs)

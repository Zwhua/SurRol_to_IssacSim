"""Render archived actions using the verified 2-Final replay pipeline."""
from pathlib import Path

from common import dump
from verify_train import read
from test_final import trace_hash

# 2-Final consumes its own test-record schema. Prepare a tiny test-compatible
# view of the two independently rerun historical trajectories.
for point in (15000, 20000):
    source = read(f'evaluation/historical_{point}.json')
    first = source['rows'][0]
    first['trace_sha256'] = trace_hash(first['trace'])
    path = Path(f'evaluation/test_historical_{point}.json')
    dump(path, dict(policy='trained', rows=[first]))

from render_final import main
main()

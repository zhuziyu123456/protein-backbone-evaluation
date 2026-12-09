"""Synthetic-only checks; no research data or Phenix installation required."""
import ast
import tempfile
from pathlib import Path
from collections import defaultdict
import re
import numpy as np

source = Path(__file__).resolve().parents[1] / 'rama_pipeline.py'
tree = ast.parse(source.read_text())
names = {'REGION_MAP', 'LINE_RE', 'SUMMARY_RE', 'QUALITY_THRESH', 'PANEL_ORDER'}
functions = {'_map_region', 'parse_ramalyze', 'write_rama_multi', 'write_residue_outlier_csv', 'write_metrics_csv'}
nodes = []
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
        nodes.append(node)
    if isinstance(node, ast.FunctionDef) and node.name in functions:
        nodes.append(node)
ns = {'re': re, 'np': np, 'defaultdict': defaultdict}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), ns)
with tempfile.TemporaryDirectory() as directory:
    p = Path(directory)
    raw = p / 'synthetic.txt'
    raw.write_text('A 1 ALA:99.0:-60.0:-40.0:Favored:General\n'
                   'A 2 GLY:0.1:70.0:80.0:OUTLIER:Glycine\n'
                   'A 1 VAL:90.0:-100.0:120.0:Allowed:Ile or Val\n'
                   'SUMMARY: 1 Favored, 1 Allowed, 1 Outlier out of 3\n')
    records, frames, data, summary = ns['parse_ramalyze'](raw)
    assert len(records) == 3 and list(map(len, frames)) == [2, 1]
    assert data['GLY']['cls'] == ['OUTLIER'] and summary['total'] == 3
    ns['write_metrics_csv'](records, frames, summary, data, str(p/'metrics.csv'))
    metrics = dict(line.rstrip().split(',', 1) for line in (p/'metrics.csv').read_text().splitlines() if ',' in line)
    assert metrics['total_residues'] == '3'
    assert abs(float(metrics['outlier_pct']) - 33.333) < .001
    assert abs(float(metrics['outlier_rate_mean_pct']) - 25.0) < .001
    ns['write_rama_multi'](frames, str(p/'synthetic_rama_multi.csv'))
    assert len((p/'synthetic_rama_multi.csv').read_text().splitlines()) == 4
    ns['write_residue_outlier_csv'](records, str(p/'outliers.csv'))
    assert 'GLY,1,100.00' in (p/'outliers.csv').read_text()
print('PASS: synthetic frame parsing, pooled versus per-frame rates, CSV outputs')

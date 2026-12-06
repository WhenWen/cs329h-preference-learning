"""Render retained complete pilot cells on a compute host; no inference."""
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(os.environ['LOOP_RUN_DIR'])
out.mkdir(parents=True, exist_ok=True)
(out / 'progress.jsonl').write_text(json.dumps({'fraction': 0, 'metrics': {}}) + '\n')
fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
rows = []
for i, run in enumerate(('r2197', 'r2198')):
    source = Path('sim/n16/pilot_artifacts') / run
    records = [json.loads(line) for line in (source / 'matrices.jsonl').read_text().splitlines()]
    assert len(records) == 1, 'Pilot figure requires one complete prompt per source'
    record = records[0]
    result = json.loads((source / 'result.json').read_text())
    judge = result['state']['judge'].split('/')[-1]
    rows.append({'run': run, 'item': record['id'], 'judge': judge, 'metrics': result['metrics']})
    for j, order in enumerate(('first', 'reverse', 'average')):
        ax = axes[i, j]
        matrix = record['matrices'][order]
        assert len(matrix) == 6 and all(len(row) == 6 for row in matrix)
        picture = ax.imshow(matrix, vmin=0, vmax=1, cmap='cividis')
        winner = 'absent' if record['stats'][order]['no_condorcet'] else 'present'
        ax.set_title(f'{order}: Condorcet winner {winner}', fontsize=10)
        ax.set_xlabel('Response j'); ax.set_ylabel(f'{judge}\nResponse i' if j == 0 else 'Response i')
        ax.set_xticks(range(6)); ax.set_yticks(range(6))
fig.colorbar(picture, ax=axes, label='P(row response preferred to column response)', shrink=.85)
fig.suptitle('R5 partial: one fixed MT-Bench prompt, two judges\nBoth presentation orders use the same response indexing; not population prevalence', fontsize=12)
for ext in ('png', 'pdf'):
    fig.savefig(out / f'n16-pilots-r2197-r2198.{ext}', dpi=180)
(out / 'pilot_table.json').write_text(json.dumps(rows, indent=2))
result = {'metrics': {'pilot_cells': len(rows), 'share_no_condorcet': None, 'share_no_condorcet_single_order': None}, 'state': {'scope': 'Figure of retained single-prompt pilot matrices; no inference or population estimate', 'source_runs': ['r2197', 'r2198'], 'exploitability_E0': None, 'regularized_gap_Etau': None, 'max_real_eigenvalue': None, 'oscillation_amplitude': None, 'cyclic_share_kappa': None}, 'cost': 0.0, 'tracking_url': None}
(out / 'result.json').write_text(json.dumps(result, indent=2))
with (out / 'progress.jsonl').open('a') as f:
    f.write(json.dumps({'fraction': 1, 'metrics': result['metrics']}) + '\n')
print(json.dumps(result))

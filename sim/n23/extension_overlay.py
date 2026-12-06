"""Join extension results by exact original-cell identity; never double-count."""
def overlay(cells, updates, run):
    for row in updates:
        key=(row['matrix'],row['cell_key'])
        if key not in cells:raise ValueError('Extension lacks original cell '+str(key))
        old=cells[key]
        if old.get('resolved'):raise ValueError('Extension replaces resolved cell '+str(key))
        if old.get('extension'):raise ValueError('Duplicate extension '+str(key))
        if row.get('parent_run')!=old.get('run'):raise ValueError('Extension parent run mismatch '+str(key))
        if row.get('parent_cells_sha256')!=old.get('parent_cells_sha256'):raise ValueError('Parent payload hash mismatch '+str(key))
        if row.get('matrix_sha256')!=old.get('matrix_sha256'):raise ValueError('Extension matrix mismatch '+str(key))
        if not row.get('extension'):raise ValueError('Missing extension provenance')
        for field in ['tau','lam','alpha','start','kind']:
            if row.get(field)!=old.get(field):raise ValueError('Changed configuration '+field)
        if row.get('resolved') and row.get('label') not in ['converged','local_growth']:raise ValueError('Uncertified extension resolution')
        if row.get('agree') and not row.get('resolved'):raise ValueError('Unresolved extension counted as agreement')
        cells[key]=dict(row,run=run,original_record=old)
    return cells

"""Export cell decisions separately from legacy per-batch threshold labels."""

def comparison_rows(result):
    rows = []
    for batch in result['batches']:
        row = {k: v for k, v in batch.items()
               if isinstance(v, (str, int, float, bool)) or v is None}
        row['batch_threshold_label'] = row.pop('label', None)
        row.update(result['parameters'])
        row.update({k: result[k] for k in
                    ('cell_id', 'role', 'noise_law_slope', 'label', 'label_agreement')})
        rows.append(row)
    return rows

"""Portable replay of the frozen ranking and matched exact-random allocation.

Adapted from ensemble_fusion_analysis/analyze.py. Fraction and cost definitions are
unchanged. This module needs only the Python standard library and derived CSVs.
"""
from __future__ import annotations

import csv
import itertools
import statistics
from collections import defaultdict
from pathlib import Path

SPECIMENS = ('AsCast', 'Q980_0h_WC', 'Q980_9h_AC')
VIEWS = ('bse_low', 'bse_high')
TOLERANCE_PP = 5.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def select_upgrades(ranking_rows: list[dict[str, str]], k: int) -> dict[str, tuple[str, ...]]:
    """Use low-view scores only. This function has no reference/prediction argument."""
    if k not in range(5):
        raise ValueError('k must be 0..4')
    grouped = defaultdict(list)
    for row in ranking_rows:
        grouped[row['specimen']].append((row['roi'], float(row['ensemble_uncertainty'])))
    if set(grouped) != set(SPECIMENS) or any(len(grouped[s]) != 4 for s in SPECIMENS):
        raise ValueError('expected three specimens with four regions each')
    return {s: tuple(roi for roi, _ in sorted(grouped[s], key=lambda x: (-x[1], x[0]))[:k]) for s in SPECIMENS}


def load_inputs(root: Path):
    source = root / 'inputs'
    rankings = read_csv(source / 'ranking.csv')
    chosen = {k: select_upgrades(rankings, k) for k in range(5)}
    references = read_csv(source / 'references.csv')
    predictions = read_csv(source / 'predictions.csv')
    folds = read_csv(source / 'folds.csv')
    specs = {row['roi']: row['specimen'] for row in references}
    if len(specs) != 12 or {s: list(specs.values()).count(s) for s in SPECIMENS} != {s: 4 for s in SPECIMENS}:
        raise ValueError('invalid reference region groups')
    if len(rankings) != 12 or set(r['roi'] for r in rankings) != set(specs):
        raise ValueError('ranking regions do not match references')
    if any(row['specimen'] != specs[row['roi']] for row in rankings):
        raise ValueError('ranking specimen mismatch')
    ref = {row['roi']: float(row['reference_fraction']) for row in references}
    if any(not 0 <= f <= 1 for f in ref.values()):
        raise ValueError('reference fraction outside [0,1]')
    pred = {}
    models = set()
    for row in predictions:
        key = (row['roi'], row['view'], row['estimator'])
        if key in pred or row['specimen'] != specs[row['roi']] or row['view'] not in VIEWS:
            raise ValueError('invalid or duplicate prediction key')
        value = float(row['pred_fraction'])
        if not 0 <= value <= 1:
            raise ValueError('prediction fraction outside [0,1]')
        pred[key] = value
        models.add(row['estimator'])
    if len(models) != 20 or len(pred) != 12 * 2 * len(models):
        raise ValueError('expected all 20 frozen candidates on both BSE views')
    for model in models:
        for roi in specs:
            for view in VIEWS:
                if (roi, view, model) not in pred:
                    raise ValueError('missing prediction')
    for row in folds:
        train = row['train_specimens'].split('|')
        if row['held_out_specimen'] in train or len(train) != 2 or set(train) != set(SPECIMENS) - {row['held_out_specimen']}:
            raise ValueError('leaked or incomplete grouped training fold')
    if len(folds) != 18:
        raise ValueError('expected 18 source model/fold provenance records')
    return rankings, chosen, specs, ref, pred, tuple(sorted(models))


def replay(root: Path, output: Path) -> dict[str, int]:
    rankings, chosen, specs, ref, pred, models = load_inputs(root)
    rois = {s: tuple(sorted(r for r in specs if specs[r] == s)) for s in SPECIMENS}
    gates = {r['roi']: float(r['official_gate']) <= TOLERANCE_PP for r in rankings}
    curve, per_specimen, decisions, subsets = [], [], [], []
    for model in models:
        for k in range(5):
            selected_values, all_random, specimen_oracles, selected_signed = [], [], [], []
            for specimen in SPECIMENS:
                group = rois[specimen]
                chosen_set = set(chosen[k][specimen])
                random_values = []
                for combination in itertools.combinations(group, k):
                    upgraded = set(combination)
                    error = statistics.mean(abs(pred[roi, 'bse_high' if roi in upgraded else 'bse_low', model] - ref[roi]) * 100 for roi in group)
                    subsets.append(dict(estimator=model, specimen=specimen, k=k, subset='|'.join(combination), mae_pp=error))
                    random_values.append(error)
                signed = [100 * (pred[roi, 'bse_high' if roi in chosen_set else 'bse_low', model] - ref[roi]) for roi in group]
                selected = statistics.mean(map(abs, signed))
                selected_values.append(selected)
                selected_signed.extend(signed)
                specimen_oracles.append(min(random_values))
                all_random.append(random_values)
                per_specimen.append(dict(estimator=model, specimen=specimen, k=k, cost_he_per_roi=.04 + .25 * k,
                                         disagreement_mae_pp=selected, random_median_pp=statistics.median(random_values),
                                         random_min_pp=min(random_values), random_max_pp=max(random_values),
                                         oracle_pp=min(random_values), signed_bias_pp=statistics.mean(signed),
                                         tolerance_5pp=statistics.mean(abs(x) <= TOLERANCE_PP for x in signed),
                                         incorrect_acceptance_count=sum(gates[roi] and abs(signed[i]) > TOLERANCE_PP for i, roi in enumerate(group)),
                                         accepted_count=sum(gates[roi] for roi in group)))
                for i, roi in enumerate(group):
                    view = 'bse_high' if roi in chosen_set else 'bse_low'
                    decisions.append(dict(estimator=model, specimen=specimen, k=k, roi=roi, upgraded=int(roi in chosen_set),
                                          view=view, prediction_fraction=pred[roi, view, model], reference_fraction=ref[roi],
                                          signed_pp=signed[i], abs_pp=abs(signed[i])))
            macro_random = [statistics.mean(combo) for combo in itertools.product(*all_random)]
            recent = per_specimen[-3:]
            curve.append(dict(estimator=model, k=k, cost_he_per_roi=.04 + .25 * k,
                              disagreement_mae_pp=statistics.mean(selected_values), random_mean_pp=statistics.mean(macro_random),
                              random_median_pp=statistics.median(macro_random), random_min_pp=min(macro_random),
                              random_max_pp=max(macro_random), oracle_pp=statistics.mean(specimen_oracles),
                              random_n=len(macro_random), tolerance_5pp=statistics.mean(abs(x) <= TOLERANCE_PP for x in selected_signed),
                              signed_bias_pp=statistics.mean(selected_signed),
                              incorrect_acceptance_count=sum(r['incorrect_acceptance_count'] for r in recent),
                              accepted_count=sum(r['accepted_count'] for r in recent)))
    for filename, records in [('budget_curve.csv', curve), ('allocation_per_specimen.csv', per_specimen),
                              ('allocation_per_roi.csv', decisions), ('random_subsets.csv', subsets)]:
        write_csv(output / filename, records)
    return {'models': len(models), 'regions': len(specs), 'curve_rows': len(curve), 'decisions': len(decisions), 'subsets': len(subsets)}


def verify_against_archived(root: Path, output: Path, tolerance: float = 1e-8) -> int:
    """Compare recomputed results to archived outcomes; never use them to produce output."""
    checks = 0
    for name in ('budget_curve.csv', 'allocation_per_specimen.csv', 'allocation_per_roi.csv', 'random_subsets.csv'):
        actual = read_csv(output / name)
        archived = read_csv(root / 'results/fusion' / name)
        if len(actual) != len(archived):
            raise AssertionError(f'{name}: row count mismatch')
        key_fields = {'budget_curve.csv': ('estimator', 'k'),
                      'allocation_per_specimen.csv': ('estimator', 'specimen', 'k'),
                      'allocation_per_roi.csv': ('estimator', 'specimen', 'k', 'roi'),
                      'random_subsets.csv': ('estimator', 'specimen', 'k', 'subset')}[name]
        indexed = {tuple(r[k] for k in key_fields): r for r in archived}
        if len(indexed) != len(archived):
            raise AssertionError(f'{name}: duplicate archived key')
        for a in actual:
            b = indexed[tuple(a[k] for k in key_fields)]
            if a.keys() != b.keys():
                raise AssertionError(f'{name}: schema mismatch')
            for key in a:
                if a[key] == b[key]:
                    continue
                try:
                    if abs(float(a[key]) - float(b[key])) <= tolerance:
                        continue
                except ValueError:
                    pass
                raise AssertionError(f'{name}: {key} mismatch: {a[key]} != {b[key]}')
            checks += 1
    return checks

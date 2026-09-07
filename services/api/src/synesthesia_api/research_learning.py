"""Exploratory personalized outcome models, trained only from recorded delayed answers."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .research_store import CONDITIONS


def design(semantic, neural, condition, enhanced):
    context = np.array(semantic + (neural if enhanced else []), dtype=float)
    arm = np.array([float(condition == c) for c in CONDITIONS])
    return np.concatenate([context, arm, np.outer(context, arm).ravel()])


def fit_policies(rows: list[dict]) -> dict:
    books = sorted({r['book_hash'] for r in rows})
    protocols = {(r['track'], r['days']) for r in rows}
    counts = {c: sum(r['condition'] == c for r in rows) for c in CONDITIONS}
    base = {'outcomes': len(rows), 'books': len(books), 'condition_counts': counts,
            'efficacy_proven': False, 'minimum': '80 delayed cloze outcomes, 4 source books, 12 per condition, both score classes; engineering floor, not a power calculation.'}
    if len(rows) < 80 or len(books) < 4 or min(counts.values()) < 12 or len({r['score'] for r in rows}) < 2:
        return dict(base, status='untrained', reason='Not enough eligible delayed outcomes. No memory benefit or personalized policy has been learned.')
    if len(protocols) != 1:
        return dict(base, status='untrained', reason='Keep track and delayed horizon separate.')
    y = np.array([r['score'] for r in rows])
    groups = np.array([r['book_hash'] for r in rows])
    models, folds = [], []
    for enhanced in (False, True):
        x = np.array([design(r['semantic'], r['neural'], r['condition'], enhanced) for r in rows])
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite recorded model features.')
        predicted, baseline, truth = [], [], []
        for book in books:
            test = groups == book
            forbidden = {r.get('passage_hash') for r, chosen in zip(rows, test) if chosen and r.get('passage_hash')}
            train = np.array([g != book and r.get('passage_hash') not in forbidden for g, r in zip(groups, rows)])
            if len(set(y[train])) < 2 or train.sum() < 20:
                continue
            scaler = StandardScaler().fit(x[train])
            model = LogisticRegression(C=.25, max_iter=500, random_state=0).fit(scaler.transform(x[train]), y[train])
            predicted.extend(model.predict_proba(scaler.transform(x[test]))[:, 1].tolist())
            truth.extend(y[test].tolist())
            baseline.extend([float(y[train].mean())] * int(test.sum()))
            if not enhanced:
                folds.append({'train_books': sorted(set(groups[train])), 'test_books': [book], 'excluded_shared_passages': len(forbidden)})
        if len(predicted) != len(rows):
            return dict(base, status='untrained', reason='Insufficient independent held-out books after duplicate-passage exclusion.')
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(C=.25, max_iter=500, random_state=0).fit(scaler.transform(x), y)
        models.append({'name': 'semantic+neural' if enhanced else 'semantic-only', 'enhanced': enhanced,
                       'held_out_brier': float(np.mean((np.array(predicted) - truth) ** 2)),
                       'baseline_brier': float(np.mean((np.array(baseline) - truth) ** 2)),
                       'held_out_outcomes': len(truth), 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
                       'coefficients': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0])})
    return dict(base, status='fitted', models=models, folds=folds, track=rows[0]['track'], days=rows[0]['days'],
                interpretation='Book-held-out predictive evaluation of exact cloze recall. Not causal proof, unaided recall accuracy, comprehension or whole-book retention. Higher-level responses are self-rated separately.')


def recommend(fit: dict, semantic: list, neural: list) -> dict:
    if fit.get('status') != 'fitted':
        return {'status': 'untrained', 'recommendation': None}
    best = min(fit['models'], key=lambda m: m['held_out_brier'])
    if best['held_out_brier'] >= best['baseline_brier']:
        return {'status': 'no-held-out-gain', 'recommendation': None}
    estimates = {}
    for c in CONDITIONS:
        x = design(semantic, neural, c, best['enhanced'])
        z = float(((x - best['mean']) / best['scale']) @ best['coefficients'] + best['intercept'])
        estimates[c] = float(1 / (1 + np.exp(-np.clip(z, -30, 30))))
    return {'status': 'experimental-estimate', 'recommendation': max(estimates, key=estimates.get),
            'model': best['name'], 'estimated_cloze_probabilities': estimates,
            'warning': 'Prediction, not a proven benefit. Randomized studies never use this recommendation for assignment.'}

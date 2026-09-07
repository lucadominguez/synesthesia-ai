import importlib.util


def test_retention_fit_requires_real_outcomes_and_holds_out_books():
    assert importlib.util.find_spec('synesthesia_api.research_learning'), 'outcome fitting missing'
    from synesthesia_api.research_learning import fit_policies
    assert fit_policies([])['status'] == 'untrained'
    # Explicit software-only fixture. Never written to the production research store.
    rows = []
    for book in range(4):
        for index in range(24):
            rows.append({'book_hash': f'fixture-book-{book}', 'condition': ('plain', 'continuous', 'spatial', 'stable')[index % 4],
                         'semantic': [index % 3 / 3] * 8, 'neural': [index % 5 / 5] * 32,
                         'score': int(index % 3 == 0), 'track': 'strict', 'days': 1})
    result = fit_policies(rows)
    assert result['status'] == 'fitted'
    assert result['books'] == 4
    assert len(result['models']) == 2
    assert all(set(f['train_books']).isdisjoint(f['test_books']) for f in result['folds'])
    assert result['efficacy_proven'] is False

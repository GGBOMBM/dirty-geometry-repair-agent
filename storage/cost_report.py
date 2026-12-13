"""Aggregate recorded model usage for a repair batch without opening model clients."""

import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
import json
from pathlib import Path
import sqlite3

from . import DEFAULT_LOG_DIR


def summarize_cost(db: sqlite3.Connection) -> dict:
    statuses = dict(db.execute('SELECT status, COUNT(*) FROM runs GROUP BY status'))
    has_usage = db.execute("SELECT 1 FROM sqlite_master WHERE name='run_model_usage'").fetchone()
    reports = db.execute('SELECT report FROM run_model_usage') if has_usage else ()
    tracked = 0
    models = {}
    for (report,) in reports:
        tracked += 1
        for call in json.loads(report)['requests']:
            key = (call['role'], call['model'])
            totals = models.setdefault(key, Counter())
            totals['calls'] += 1
            totals['unreported_calls'] += not call['usage_reported']
            totals['unpriced_calls'] += call['cost_usd'] is None
            for metric in ('input_tokens', 'output_tokens', 'cached_input_tokens', 'reasoning_tokens'):
                totals[metric] += call[metric] or 0
            totals['known_cost_usd'] += Decimal(str(call['cost_usd'] or 0))
    total = Counter()
    by_model = []
    for (role, model), metrics in sorted(models.items()):
        total.update(metrics)
        by_model.append(dict(role=role, model=model, **metrics,
                             cost_usd=None if metrics['unpriced_calls'] else metrics['known_cost_usd']))
    missing = sum(statuses.values()) - tracked
    known_tokens = total['input_tokens'] + total['output_tokens']
    return dict(run_statuses=statuses, runs_with_accounting=tracked, untracked_runs=missing,
                known_total_tokens=known_tokens,
                total_tokens=None if missing or total['unreported_calls'] else known_tokens, **total,
                cost_usd=None if missing or total['unpriced_calls'] else total['known_cost_usd'], by_model=by_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', default=DEFAULT_LOG_DIR, type=Path, help='Directory containing repair.sqlite3')
    args = parser.parse_args()
    with closing(sqlite3.connect((args.store.resolve() / 'repair.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        summary = summarize_cost(db)
    print(json.dumps(summary, default=float, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

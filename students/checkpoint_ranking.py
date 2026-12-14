"""Rank archived checkpoints on the two LuSNAR scenes."""

from distill_students import quality_key


def rank_both_scenes(epochs):
    """Each scene counts for 50 %; mean P95 <= 3.50 m first, then mean rate at 1 m descending; ties broken by
    P95, rate under 3 m, mean, median, epoch."""
    def average(epoch_row, metric):
        return (metric(epoch_row['Moon_7']) + metric(epoch_row['Moon_8'])) / 2

    def key(epoch_row):
        p95 = average(epoch_row, lambda scene: scene['p95_m'])
        return (p95 > 3.5, -average(epoch_row, lambda scene: scene['at_most_1m'] / scene['pairs']), p95,
                -average(epoch_row, lambda scene: scene['below_3m'] / scene['pairs']), average(epoch_row, lambda scene: scene['mean_m']),
                average(epoch_row, lambda scene: scene['median_m']), epoch_row['epoch'])
    return sorted(epochs, key=key)


def rankings(epochs):
    def summarize(epoch_row):
        return dict(epoch=epoch_row['epoch'], **{scene: {name: epoch_row[scene][name] for name in ('median_m', 'mean_m', 'p95_m', 'at_most_1m',
                                                                   'below_3m', 'pairs')} for scene in ('Moon_7', 'Moon_8')})
    return dict(moon_7=[summarize(e) for e in sorted(epochs, key=lambda e: quality_key(e['Moon_7']))[:3]],
                moon_8=[summarize(e) for e in sorted(epochs, key=lambda e: quality_key(e['Moon_8']))[:3]],
                combined_exploratory=[summarize(e) for e in rank_both_scenes(epochs)[:3]])

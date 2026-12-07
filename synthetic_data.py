"""
Synthetic test data for PBEM: n localities and m facilities in a 100 x 60 km region.

The region has a large city, a mid-sized city, a town and scattered rural localities.
With the default m = 5, facilities are placed to show PBEM's main behaviours:
a large and a small hospital in the same city, one hospital in the mid-sized city,
one in the town, and a small remote hospital.

Travel cost is straight-line distance times a detour factor (default 1.3),
so it stands in for road distance in km.

Requires numpy and pandas.
"""
import numpy as np
import pandas as pd

REGION = (100.0, 60.0)   # width, height in km

# Settlement types: centre (x, y), spread (km), share of localities, population range per locality
SETTLEMENTS = [
    dict(name='Large city', centre=(25, 32), spread=5.0, share=0.40, pop=(4_000, 15_000)),
    dict(name='Mid city',   centre=(70, 40), spread=4.0, share=0.20, pop=(3_000, 10_000)),
    dict(name='Town',       centre=(55, 12), spread=2.5, share=0.10, pop=(1_500, 6_000)),
    dict(name='Rural',      centre=None,     spread=None, share=0.30, pop=(300, 3_000)),
]

# Default facilities for m = 5: name, (x, y), capacity (e.g. beds)
FACILITIES = [
    ('A', (24, 31), 90),   # large hospital, large city
    ('B', (31, 27), 35),   # smaller hospital, same city
    ('C', (70, 41), 70),   # mid city
    ('D', (56, 13), 30),   # town
    ('E', (88, 22), 15),   # small, remote
]


def make_synthetic(n=300, m=5, seed=42, detour=1.3):
    """Return localities, facilities and the n x m travel-cost matrix.

    localities: DataFrame with id, x, y, settlement, population
    facilities: DataFrame with id, x, y, capacity
    C:          (n, m) numpy array of travel costs (km)
    """
    rng = np.random.default_rng(seed)
    w, h = REGION

    # Localities
    counts = [int(round(s['share'] * n)) for s in SETTLEMENTS]
    counts[-1] = n - sum(counts[:-1])
    rows = []
    for s, k in zip(SETTLEMENTS, counts):
        if s['centre'] is None:
            xy = np.column_stack([rng.uniform(0, w, k), rng.uniform(0, h, k)])
        else:
            xy = rng.normal(s['centre'], s['spread'], (k, 2))
        xy[:, 0] = xy[:, 0].clip(0, w); xy[:, 1] = xy[:, 1].clip(0, h)
        pop = rng.integers(*s['pop'], k)
        rows += [dict(x=x, y=y, settlement=s['name'], population=int(p)) for (x, y), p in zip(xy, pop)]
    loc = pd.DataFrame(rows)
    loc.insert(0, 'id', [f'L{i + 1:03d}' for i in range(n)])

    # Facilities
    if m <= len(FACILITIES):
        fac = pd.DataFrame([dict(id=a, x=xy[0], y=xy[1], capacity=c) for a, xy, c in FACILITIES[:m]])
    else:   # extra facilities at random locations with random capacity
        extra = [dict(id=f'F{j + 1}', x=rng.uniform(0, w), y=rng.uniform(0, h), capacity=int(rng.integers(5, 40)))
                 for j in range(m - len(FACILITIES))]
        fac = pd.DataFrame([dict(id=a, x=xy[0], y=xy[1], capacity=c) for a, xy, c in FACILITIES] + extra)

    # Travel costs
    dx = loc.x.values[:, None] - fac.x.values[None, :]
    dy = loc.y.values[:, None] - fac.y.values[None, :]
    C = detour * np.hypot(dx, dy)
    return loc, fac, C


def save_csv(loc, fac, C, prefix='synthetic'):
    """Write localities, facilities and the travel-cost matrix (long format) to CSV."""
    loc.to_csv(f'{prefix}_localities.csv', index=False)
    fac.to_csv(f'{prefix}_facilities.csv', index=False)
    od = pd.DataFrame([(loc.id[i], fac.id[j], round(C[i, j], 3)) for i in range(len(loc)) for j in range(len(fac))],
                      columns=['locality', 'facility', 'travel_cost_km'])
    od.to_csv(f'{prefix}_travel_costs.csv', index=False)


if __name__ == '__main__':
    loc, fac, C = make_synthetic()
    save_csv(loc, fac, C)
    print(loc.groupby('settlement').population.agg(['count', 'sum']))
    print(fac)
    print(f'Total population {loc.population.sum():,}; total capacity {fac.capacity.sum()}')

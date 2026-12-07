# %% [markdown]
# # PBEM on synthetic data
# Builds a synthetic region (300 localities, 5 facilities), runs PBEM, and draws seven figures:
#
# | Figure | Shows |
# |---|---|
# | 1 | The synthetic region: localities by population, facilities by capacity |
# | 2 | Locality results: supply-demand ratio (SDR) and travel cost (TC) |
# | 3 | Probability of using facility A and facility B: allocation without catchment boundaries |
# | 4 | Locality-specific distance decay for a city and a rural locality |
# | 5 | Convergence of the damped iteration |
# | 6 | Effect of the availability exponent on facility load |
# | 7 | Capacity scenario: adding beds at one facility |
#
# Requires numpy, pandas and matplotlib, plus pbem.py and synthetic_data.py in the same folder.

# %% Cell 1 - settings, data and model runs
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import matplotlib.patheffects as pe
from synthetic_data import make_synthetic, save_csv, REGION
from pbem import run_pbem

OUT_DIR = 'figures'          # where the PNG files are written
SAVE_CSV = True              # also write the synthetic data as CSV files
H, W_MAX, L = 0.6, 0.99, 4   # planner-set parameters. h is a share of total capacity, so with only five
                             # facilities it must be larger than the paper's 0.2 (33 emergency departments) for a
                             # locality's decay slope to reach past its nearest hospitals.
SCENARIO_FACILITY, SCENARIO_ADD = 'B', 15   # capacity scenario: add 15 beds at facility B
SCENARIO_FIXED_WEIGHTS = True               # keep the baseline distance-decay weights in the scenario
os.makedirs(OUT_DIR, exist_ok=True)

loc, fac, C = make_synthetic(n=300, m=5, seed=42)
if SAVE_CSV: save_csv(loc, fac, C, prefix=os.path.join(OUT_DIR, 'synthetic'))
D = loc.population.values.astype(float)
S = fac.capacity.values.astype(float)
names = fac.id.tolist()

base = run_pbem(D, S, C, h=H, w_max=W_MAX, L=L)
weak = run_pbem(D, S, C, h=H, w_max=W_MAX, L=100)          # alpha close to 1: plain supply-demand ratio
S_scn = S.copy(); S_scn[names.index(SCENARIO_FACILITY)] += SCENARIO_ADD
scn = run_pbem(D, S_scn, C, h=H, w_max=W_MAX, L=L,
               weights=(base.W, base.theta, base.gamma, base.horizon_rank) if SCENARIO_FIXED_WEIGHTS else None)

wavg = lambda x: np.average(x, weights=D)
print(f'{len(D)} localities, population {D.sum():,.0f}; {len(S)} facilities, {S.sum():.0f} beds '
      f'({1e4 * S.sum() / D.sum():.2f} per 10,000)')
print(f'alpha = {base.alpha:.2f}, lambda = {base.lam:.2f}, converged after {base.iterations} iterations')
print(f'Population-weighted SDR {1e4 * wavg(base.SDR):.2f} per 10,000; TC {wavg(base.TC):.1f} km')

# %% Cell 2 - style
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']      # categorical order, one per facility
BLUES = LinearSegmentedColormap.from_list('blues', ['#cde2fb', '#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b'])
ORANGES = LinearSegmentedColormap.from_list('oranges', ['#fbe3d6', '#f6b99c', '#f08d63', '#eb6834', '#c4501f', '#8f3a16'])
DIVERGE = LinearSegmentedColormap.from_list('div', ['#e34948', '#f0efec', '#2a78d6'])   # red - gray - blue
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'figure.facecolor': SURFACE,
                     'axes.facecolor': SURFACE, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titlelocation': 'left',
                     'axes.titleweight': 'bold', 'text.color': INK})
DPI = 300
psize = lambda p: 4 + 60 * (p / p.max())          # locality marker area from population

def save(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name), dpi=DPI, bbox_inches='tight', facecolor=SURFACE)
    plt.show(); plt.close(fig)

def map_axes(ax):
    ax.set_xlim(0, REGION[0]); ax.set_ylim(0, REGION[1]); ax.set_aspect('equal')
    ax.set_xticks(range(0, 101, 20)); ax.set_yticks(range(0, 61, 20))
    ax.set_xlabel('km'); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(GRID)

def draw_facilities(ax, cap=S, labels=True):
    ax.scatter(fac.x, fac.y, s=25 + 4 * cap, marker='s', facecolor='white', edgecolor=INK, linewidth=1.2, zorder=5)
    if labels:
        for _, f in fac.iterrows():
            ax.annotate(f'{f.id} ({cap[names.index(f.id)]:.0f})', (f.x, f.y), xytext=(6, 5),
                        textcoords='offset points', fontsize=8, fontweight='bold', color=INK, zorder=6,
                        path_effects=[pe.withStroke(linewidth=3, foreground=SURFACE)])

def colorbar(fig, ax, sc, label):
    cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02); cb.outline.set_visible(False)
    cb.set_label(label, color=INK2); cb.ax.tick_params(color=MUTED, labelcolor=MUTED, length=0)

# %% Cell 3 - Figure 1: the synthetic region
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.scatter(loc.x, loc.y, s=psize(D), color=MUTED, alpha=0.55, linewidth=0)
draw_facilities(ax)
for name, (x, y) in {'Large city': (25, 44), 'Mid city': (70, 50), 'Town': (55, 4)}.items():
    ax.text(x, y, name, ha='center', fontsize=8, color=INK2)
map_axes(ax)
ax.set_title('Synthetic region: 300 localities and 5 facilities')
ax.text(0, -0.17, 'Grey dots: localities, area proportional to population. Squares: facilities, with beds in brackets.',
        transform=ax.transAxes, fontsize=7.5, color=INK2)
save(fig, 'fig1_region.png')

# %% Cell 4 - Figure 2: SDR and TC
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
sc = axs[0].scatter(loc.x, loc.y, s=psize(D), c=1e4 * base.SDR, cmap=BLUES, linewidth=0)
colorbar(fig, axs[0], sc, 'Beds per 10,000 residents')
axs[0].set_title('a  Supply-demand ratio (SDR)')
sc = axs[1].scatter(loc.x, loc.y, s=psize(D), c=base.TC, cmap=ORANGES, linewidth=0)
colorbar(fig, axs[1], sc, 'Travel cost (km)')
axs[1].set_title('b  Travel cost (TC)')
for ax in axs: map_axes(ax); draw_facilities(ax)
rho = np.corrcoef(np.argsort(np.argsort(base.SDR)), np.argsort(np.argsort(base.TC)))[0, 1]
fig.text(0.01, -0.04, f'Baseline: h = {H}, w_max = {W_MAX}, L = {L}. Overall ratio {1e4 * S.sum() / D.sum():.2f} beds '
         f'per 10,000. Spearman correlation between SDR and TC across localities: {rho:.2f}.', fontsize=7.5, color=INK2)
fig.tight_layout(); save(fig, 'fig2_sdr_tc.png')

# %% Cell 5 - Figure 3: probability of using facility A and facility B
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, f, tag in zip(axs, ['A', 'B'], 'ab'):
    j = names.index(f)
    sc = ax.scatter(loc.x, loc.y, s=psize(D), c=base.P[:, j], cmap=BLUES, vmin=0, vmax=1, linewidth=0)
    map_axes(ax); draw_facilities(ax)
    ax.set_title(f'{tag}  Probability of using facility {f} ({S[j]:.0f} beds)')
fig.tight_layout()
cb = fig.colorbar(sc, ax=list(axs), shrink=0.75, pad=0.015); cb.outline.set_visible(False)
cb.set_label('Probability', color=INK2); cb.ax.tick_params(color=MUTED, labelcolor=MUTED, length=0)
fig.text(0.01, -0.04, 'Every locality has a probability for every facility; there are no catchment boundaries. '
         'Each locality’s probabilities sum to 1 across the five facilities.', fontsize=7.5, color=INK2)
save(fig, 'fig3_probability.png')

# %% Cell 6 - Figure 4: locality-specific distance decay
city = int(np.argmin(np.hypot(loc.x - 27, loc.y - 33)))            # a locality in the large city
rural = int(np.argmin(np.hypot(loc.x - 85, loc.y - 52)))           # a remote rural locality
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
x = np.linspace(0.5, 110, 400)
for ax, i, tag, label in zip(axs, [city, rural], 'ab', ['city locality', 'rural locality']):
    th, g = base.theta[i], base.gamma[i]
    ax.plot(x, 1 / (1 + (x / th) ** g), color=SERIES[0], lw=2)
    order = np.argsort(C[i]); last = (-99, -99); dy = 6
    for rank, j in enumerate(order, 1):
        w = base.W[i, j]
        hz = rank == base.horizon_rank[i]
        ax.plot(C[i, j], w, 'o', ms=8, color=SERIES[1] if hz else INK, mec=SURFACE, mew=1.5, zorder=4)
        dy = dy + 12 if C[i, j] - last[0] < 9 and abs(w - last[1]) < 0.1 else 6   # stack labels of nearby points
        last = (C[i, j], w)
        ax.annotate(f'{names[j]} ({S[j]:.0f})', (C[i, j], w), xytext=(5, dy), textcoords='offset points', fontsize=8,
                    color=INK, path_effects=[pe.withStroke(linewidth=3, foreground=SURFACE)])
    ax.axhline(W_MAX, color=GRID, lw=1, ls='--'); ax.axhline(1 - W_MAX, color=GRID, lw=1, ls='--')
    ax.set_title(f'{tag}  {label.capitalize()} ({loc.id[i]}): horizon at rank {base.horizon_rank[i]}')
    ax.set_xlabel('Travel cost to facility (km)'); ax.set_xlim(0, 110); ax.grid(axis='y', color=GRID, lw=0.8)
    ax.text(108, 0.55, f'θ = {th:.1f} km\nγ = {g:.1f}', ha='right', fontsize=8, color=INK2)
axs[0].set_ylabel('Distance-decay weight')
fig.text(0.01, -0.06, f'The nearest facility receives w_max = {W_MAX} and the horizon facility (orange), where cumulative '
         f'capacity first reaches h = {H} of the total ({H * S.sum():.0f} of {S.sum():.0f} beds), receives {1 - W_MAX:.2f}.',
         fontsize=7.5, color=INK2)
fig.tight_layout(); save(fig, 'fig4_distance_decay.png')

# %% Cell 7 - Figure 5: convergence
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
it = np.arange(1, base.iterations + 1)
axs[0].plot(it, base.max_change, color=SERIES[0], lw=2, marker='o', ms=4)
axs[0].axhline(1, color=MUTED, lw=1, ls='--'); axs[0].text(it[-1], 1.25, 'tolerance ε = 1 person', ha='right', fontsize=8, color=INK2)
axs[0].set_yscale('log'); axs[0].set_xlabel('Iteration'); axs[0].set_ylabel('Largest change in allocated demand\n(persons, log scale)')
axs[0].set_title(f'a  Converged after {base.iterations} iterations (λ = {base.lam:.2f})'); axs[0].grid(color=GRID, lw=0.8)
ends = base.Q_path[-1] / 1000
gap = 0.04 * (base.Q_path.max() - base.Q_path.min()) / 1000      # minimum vertical gap between end labels
ypos = ends.copy()
for k in np.argsort(ends)[1:]:
    below = ypos[np.argsort(ends)[:list(np.argsort(ends)).index(k)]]
    if len(below) and ypos[k] - below.max() < gap: ypos[k] = below.max() + gap
for j, f in enumerate(names):
    y = base.Q_path[:, j] / 1000
    axs[1].plot(range(len(y)), y, color=SERIES[j], lw=2)
    axs[1].text(len(y) - 0.4, ypos[j], f, va='center', fontsize=8, fontweight='bold', color=INK)
axs[1].set_xlabel('Iteration'); axs[1].set_ylabel('Allocated demand (thousands)')
axs[1].set_title('b  Demand allocated to each facility'); axs[1].grid(axis='y', color=GRID, lw=0.8)
axs[1].set_xlim(0, len(base.Q_path) + 1)
fig.tight_layout(); save(fig, 'fig5_convergence.png')

# %% Cell 8 - Figure 6: effect of the availability exponent
fig, ax = plt.subplots(figsize=(6.5, 3.6))
xpos = np.arange(len(names)); bw = 0.38
for k, (r, lab) in enumerate([(weak, f'Weak response (L = 100, α = {weak.alpha:.2f})'),
                              (base, f'Baseline (L = {L}, α = {base.alpha:.2f})')]):
    ax.bar(xpos + (k - 0.5) * (bw + 0.02), r.relative_load(S), width=bw, color=SERIES[k], label=lab)
ax.axhline(1, color=AXIS, lw=1); ax.axhline(1.3, color=MUTED, lw=1, ls='--')
ax.text(len(names) - 0.5, 1.32, '1.3 × overall average', ha='right', va='bottom', fontsize=8, color=INK2)
ax.set_xticks(xpos); ax.set_xticklabels([f'{f}\n{S[j]:.0f} beds' for j, f in enumerate(names)])
ax.set_ylabel('Relative load\n(demand per bed / overall average)'); ax.grid(axis='y', color=GRID, lw=0.8)
ax.set_axisbelow(True); ax.tick_params(axis='x', length=0)
ax.legend(frameon=False, fontsize=8, loc='upper right', bbox_to_anchor=(1, 1.02))
ax.set_title('Facility load with a weak and a stronger response to load')
fig.tight_layout(); save(fig, 'fig6_availability.png')

# %% Cell 9 - Figure 7: capacity scenario
j0 = names.index(SCENARIO_FACILITY)
dSDR = 1e4 * (scn.SDR - base.SDR)
dQ = 100 * (scn.Q - base.Q) / base.Q
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={'width_ratios': [1.6, 1]})
lim = np.abs(dSDR).max()
if dSDR.min() >= 0:     # all changes positive: one-hue scale from zero
    sc = axs[0].scatter(loc.x, loc.y, s=psize(D), c=dSDR, cmap=BLUES, vmin=0, vmax=lim, linewidth=0)
else:                   # gains and losses: blue-gray-red, centred on zero
    sc = axs[0].scatter(loc.x, loc.y, s=psize(D), c=dSDR, cmap=DIVERGE, norm=TwoSlopeNorm(0, -lim, lim), linewidth=0)
map_axes(axs[0]); draw_facilities(axs[0], cap=S_scn)
colorbar(fig, axs[0], sc, 'Change in SDR (beds per 10,000)')
axs[0].set_title(f'a  Change in locality SDR after adding {SCENARIO_ADD} beds at {SCENARIO_FACILITY}')
others = [j for j in range(len(names)) if j != j0]
axs[1].barh([names[j] for j in others][::-1], dQ[others][::-1], color=SERIES[0], height=0.55)
axs[1].axvline(0, color=AXIS, lw=1)
for k, j in enumerate(others[::-1]):
    axs[1].text(dQ[j] - 0.1, k, f'{dQ[j]:.1f}%', ha='right', va='center', fontsize=8, color=INK)
axs[1].set_xlabel('Change in allocated demand (%)'); axs[1].grid(axis='x', color=GRID, lw=0.8); axs[1].set_axisbelow(True)
axs[1].set_title(f'b  Other facilities ({SCENARIO_FACILITY}: +{dQ[j0]:.1f}%)'); axs[1].tick_params(axis='y', length=0)
axs[1].set_xlim(min(dQ[others].min() * 1.3, -0.5), 0.3)
up = (dSDR > 1e-9).sum()
fig.text(0.01, -0.04, f'SDR rose in {up} of {len(D)} localities. '
         + ('Distance-decay weights held at baseline.' if SCENARIO_FIXED_WEIGHTS else 'Distance-decay weights recomputed with the new capacity.'),
         fontsize=7.5, color=INK2)
fig.tight_layout(); save(fig, 'fig7_scenario.png')
print('Scenario: change in allocated demand (%):', dict(zip(names, np.round(dQ, 1))))

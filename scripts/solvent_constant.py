"""What chemistry is missing from the solubility estimate? Asks what the per-solvent error correlates with.
Run from the project folder:  .venv/bin/python scripts/solvent_constant.py      (about a minute; writes solvent_constant.png)

error = ln(measured solubility) - ln(Hansen estimate) = constant of the solid (its crystal) + constant of the solvent.
A positive solvent constant means the solvent is better than Hansen says. Data: BigSolDB 2.1, 25 C (test_split_bigsoldb.py).
The donor-acceptor bond found here is the one in hsp/hbond.py; its constants are printed at the end.
"""
from test_split_bigsoldb import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit.Chem import Descriptors
from scipy import stats
from sklearn.model_selection import KFold
from hsp.model import DESCRIPTORS
from hsp.descriptors import charges, conformers, parse

AMIDES = ["CS(C)=O", "CN(C)C=O", "CC(=O)N(C)C", "CN1CCCC1=O"]
rho = lambda a, b: stats.spearmanr(a, b)[0]


def surface_potential(smiles, n=120):
    """Most negative electrostatic potential (kcal/mol) near an N or O, from MMFF charges: basicity without tables."""
    m, ids, w = conformers(parse(smiles), n=4)
    x, q = m.GetConformer(ids[int(np.argmax(w))]).GetPositions(), charges(m)
    z = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
    if not np.isin(z, [7, 8]).any():
        return 0.0
    i = np.arange(n) + .5
    ph, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** .5) * i
    ball = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    rad = 1.2 * np.array([Chem.GetPeriodicTable().GetRvdw(int(k)) for k in z])
    p, own = (x[:, None] + rad[:, None, None] * ball).reshape(-1, 3), np.repeat(z, n)
    dist = np.linalg.norm(p[:, None] - x[None], axis=2)
    keep = (dist >= rad - 1e-6).all(1) & np.isin(own, [7, 8])
    return -(332.06 * (q / dist[keep]).sum(1)).min()


g, desc, listed = load()
solids, solvents = list(g.solute.unique()), sorted(g.solvent.unique())
model = physical_model()
hsp, _, V2 = model.predict_raw(pd.DataFrame([desc[s] for s in solids]))
hsp, V2 = pd.DataFrame(hsp, solids, TARGETS), pd.Series(V2, solids)
for s in listed.index.intersection(solids):
    hsp.loc[s] = listed.loc[s, TARGETS].values.astype(float)
raw = pd.read_csv(DESCRIPTORS).set_index("smiles")
V1 = listed.Vm.fillna(pd.Series(model.volume.predict(raw.reindex(listed.index).fillna(0)), listed.index))
v1, v2, x = V1[g.solvent].values, V2[g.solute].values, np.exp(g.lx.values)
h1, h2 = listed.loc[g.solvent, TARGETS].values.astype(float), hsp.loc[g.solute].values
phi = x * v2 / (x * v2 + (1 - x) * v1)
f = -ALPHA * v2 / 4 / R / 298.15 * (1 - phi) ** 2
D, P, H = f * 4 * (h1[:, 0] - h2[:, 0]) ** 2, f * (h1[:, 1] - h2[:, 1]) ** 2, f * (h1[:, 2] - h2[:, 2]) ** 2
r = np.log(phi) + (1 - v2 / v1) * (1 - phi) - (D + P + H)
gi = g.solute.map({s: i for i, s in enumerate(solids)}).values
si = g.solvent.map({s: i for i, s in enumerate(solvents)}).values
ns, nv = len(solids), len(solvents)
donors = np.array([desc[s]["hbd"] for s in g.solute])
rng = np.random.default_rng(0)


def constants(w):
    """Solvent constants with the solids' constants removed (weights w; lightly shrunk)."""
    c, wg, ws = np.zeros(nv), np.bincount(gi, w, ns), np.bincount(si, w, nv)
    for _ in range(60):
        a = np.bincount(gi, w * (r - c[si]), ns) / np.maximum(wg, 1e-9)
        c = np.bincount(si, w * (r - a[gi]), nv) / (ws + 1)
        c -= np.average(c, weights=ws + 1e-9)
    return c


t = pd.DataFrame({"name": listed.name[solvents].str.replace(r" \(.*", "", regex=True), "n": np.bincount(si), "c": constants(np.ones(len(r)))}, index=solvents)
t["se"] = np.std([constants(np.bincount(rng.integers(0, ns, ns), minlength=ns)[gi].astype(float)) for _ in range(100)], axis=0)
for lab, m in (("0", donors == 0), ("2+", donors >= 2)):
    t["c" + lab], t["n" + lab] = constants(m * 1.0), np.bincount(si, m, nv)
t["A"], t["B"] = np.array([AB[s] for s in solvents]).T
t[TARGETS] = listed.loc[solvents, TARGETS].astype(float)
t["V"], t["dipole"] = V1[solvents], raw.loc[solvents, "dipole"]
t["B - A"], t["surface potential"] = t.B - t.A, [surface_potential(s) for s in solvents]
q = t[t.n >= 10]

print(f"\n1. {len(q)} solvents with 10 or more solids. Rank correlation of the constant with solvent properties")
keys = ["B", "B - A", "surface potential", "dipole", "dP", "dH", "dD", "V", "A"]
print(pd.DataFrame({"all solids": [rho(q[k], q.c) for k in keys],
                    "solids with no O-H/N-H": [rho(t[k][t.n0 >= 5], t.c0[t.n0 >= 5]) for k in keys],
                    "solids with 2+": [rho(t[k][t["n2+"] >= 5], t["c2+"][t["n2+"] >= 5]) for k in keys]}, index=keys).round(2).to_string())
full = pd.DataFrame([Descriptors.CalcMolDescriptors(Chem.MolFromSmiles(s)) for s in q.index], index=q.index)
full = full.loc[:, (full.nunique() > 5) & np.isfinite(full).all()].rank()
best = full.apply(lambda v: rho(v, q.c)).sort_values(key=abs, ascending=False)
chance = np.quantile([np.abs(np.corrcoef(full.values.T, rng.permutation(q.c.rank()))[-1, :-1]).max() for _ in range(500)], .95)
print(f"\n2. All {full.shape[1]} RDKit descriptors, best first (screening this many gives up to {chance:.2f} by chance)\n" + best.head(8).round(2).to_string())

print("\n3. Predicting a solvent left out of the fit, for solids left out of the fit")
A1, B1, N = t.A.values[si], t.B.values[si], np.minimum(donors, 4) * (1 - phi)
nb = np.bincount(gi)
folds = [np.isin(gi, o) for _, o in KFold(5, shuffle=True, random_state=1).split(np.arange(ns))]
kinds = {"alcohols": g.solvent.map(lambda s: has(s, Chem.MolFromSmarts("[CX4][OX2H]"))).values, "chlorinated": g.solvent.str.contains("Cl").values,
         "DMSO, amides": g.solvent.isin(AMIDES).values, "hydrocarbons": g.solvent.map(lambda s: set(s) <= set("Cc1()")).values}
others = lambda v, k: v - np.bincount(gi[k], v[k], ns)[gi] / np.maximum(np.bincount(gi[k], minlength=ns), 1)[gi]
rows, ref = [], None
for name, terms in {"Hansen (the tool)": [], "+ donor-acceptor bond": [N * B1, N * A1], "+ reweighted dD, dP, dH": [D, P, H],
                    "+ both": [N * B1, N * A1, D, P, H]}.items():
    e = np.zeros(len(r))
    for j in range(nv):
        a = si == j
        y, X = others(r, ~a), [others(z, ~a) for z in terms]
        e[a] = y[a]
        for b in folds if terms else []:
            M = np.column_stack(X)
            e[a & b] -= M[a & b] @ np.linalg.lstsq(M[~a & ~b], y[~a & ~b], rcond=None)[0]
    per = np.bincount(gi, abs(e)) / nb
    ref = per if ref is None else ref
    ci = np.quantile([(per - ref)[rng.integers(0, ns, ns)].mean() for _ in range(1000)], [.025, .975])
    rows.append({"model": name, "typical error x": np.exp(per.mean()), "vs tool": np.exp((per - ref).mean()), "95% CI": "{:.2f}-{:.2f}".format(*np.exp(ci)),
                 **{k: np.exp(abs(e[i]).mean()) for k, i in kinds.items()}})
print(pd.DataFrame(rows).round(2).to_string(index=False))
Z = np.column_stack([z - (np.bincount(gi, z) / nb)[gi] for z in (N * B1, N * A1, D, P, H)])
co = np.linalg.lstsq(Z, r - (np.bincount(gi, r) / nb)[gi], rcond=None)[0]
print(f"Fitted to everything: each O-H/N-H adds {co[0]:.2f} B {co[1]:+.2f} A to ln(solubility); "
      f"weights on dD^2, dP^2, dH^2 become x{1 + co[2]:.1f}, x{1 + co[3]:.1f}, x{1 + co[4]:.1f}")

Z = Z[:, :2]
cb, ca = np.linalg.lstsq(Z, r - (np.bincount(gi, r) / nb)[gi], rcond=None)[0]
boot = []
for _ in range(200):
    w = np.sqrt(np.bincount(rng.integers(0, ns, ns), minlength=ns)[gi])[:, None]
    boot.append(np.linalg.lstsq(Z * w, (r - (np.bincount(gi, r) / nb)[gi]) * w[:, 0], rcond=None)[0])
print(f"Donor-acceptor bond alone (hsp/hbond.py): BOND_B {cb:.2f} ± {np.std(boot, 0)[0]:.2f}, BOND_A {-ca:.2f} ± {np.std(boot, 0)[1]:.2f}, "
      f"BOND_0 {np.average(cb * B1 + ca * A1, weights=np.minimum(donors, 4)):.2f}")

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True, "grid.color": "#e7e7e7",
    "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 11, "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "legend.frameon": False, "font.size": 9.5})
fig, ax = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
show = {"CS(C)=O": ("DMSO", 7, -4), "CN(C)C=O": ("DMF", -28, -4), "CN1CCCC1=O": ("NMP", -8, 9), "CC(=O)N(C)C": ("DMAc", -32, 2), "C1CCCCC1": ("cyclohexane", 8, -3),
        "ClCCl": ("dichloromethane", 8, -3), "CC#N": ("acetonitrile", -20, -14), "CCO": ("ethanol", -42, -5), "CC(C)O": ("2-propanol", 7, -8), "C1CCOC1": ("THF", -25, 0),
        "C1COCCO1": ("dioxane", 7, -5), "OCCO": ("ethylene glycol", -20, -14), "CCOCCOCCO": ("transcutol", -52, 6), "COC(=O)OC": ("dimethyl carbonate", 7, -3),
        "O=C1CCCCC1": ("cyclohexanone", -72, 5), "Cc1ccccc1": ("toluene", 7, -3)}
for m, color, lab in ((q.A < .2, BLUE, "no O–H in the solvent"), (q.A >= .2, ORANGE, "alcohols, glycols, acids")):
    ax[0].errorbar(q.B[m], q.c[m], q.se[m], fmt="o", ms=6, color=color, mec="white", elinewidth=1, label=lab)
for s, (lab, dx, dy) in show.items():
    ax[0].annotate(lab, (q.B[s], q.c[s]), xytext=(dx, dy), textcoords="offset points", fontsize=8)
ax[0].set(title="Solvent constant against basicity", xlabel="H-bond basicity of the solvent (Abraham B)", ylabel="solvent constant, ln units  (up = better than Hansen says)")
ap = t[t.A < .2]
for lab, color, text in (("0", MUTED, "solids with no O–H/N–H"), ("2+", BLUE, "solids with 2 or more")):
    o = ap[ap["n" + lab] >= 5]
    k = np.polyfit(o.B, o["c" + lab], 1)
    ax[1].scatter(o.B, o["c" + lab], s=38, color=color, edgecolor="white", label=f"{text}  (slope {k[0]:.1f})", zorder=3)
    ax[1].plot([0, .9], np.polyval(k, [0, .9]), color=color, lw=2)
ax[1].set(title="Solvents without O–H: does the solid's O–H/N–H matter?", xlabel="H-bond basicity of the solvent (Abraham B)")
for a in ax:
    a.axhline(0, color="#999999", lw=1), a.legend(loc="upper left")
plt.tight_layout(), plt.savefig(ROOT / "solvent_constant.png", dpi=130)

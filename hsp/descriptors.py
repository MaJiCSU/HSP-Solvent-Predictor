"""Physically motivated descriptors for dD, dP and dH.

HSPs are square roots of cohesive energy *densities*, so extensive quantities are
divided by a molar volume V (cm3/mol):

  dD  London dispersion   -> polarisability per volume (refractivity / V), rings, heavy atoms
  dP  dipole-dipole       -> mu/V and mu/sqrt(V) from 3D conformers, plus the quadrupole and
                             local bond-dipole strength for molecules whose dipoles cancel,
                             and conjugated donor-acceptor (push-pull) molecules
  dH  hydrogen bonding    -> sqrt(number of donors or acceptors / V), split by chemical type,
                             and donor-acceptor pairing
"""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, rdMolDescriptors as rd

RDLogger.DisableLog("rdApp.warning")
DEBYE = 4.80320          # e*Angstrom -> Debye
KT = 0.593               # kcal/mol at 298 K
N_CONFORMERS = 10
ELEMENTS = ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]

SMARTS = {
    # donors
    "oh_alcohol": "[OX2H][CX4]",
    "oh_phenol": "[OX2H]c",
    "oh_acid": "[OX2H][CX3]=[OX1]",
    "nh_amine": "[NX3;H1,H2;!$(NC=[O,S]);!$(NS=O)]",
    "nh_amide": "[NX3;H1,H2;$(NC=[O,S]),$(NS=O)]",
    "sh": "[SX2H]",
    "xh_other": "[$([nH]),$([NX2;H1]),$([OX2H][!#6]),$([OX2H][CX3;!$(C=[OX1])])]",   # pyrrole N-H, N-OH, enol
    # acceptors
    "o_carbonyl": "[OX1]=[CX3]",
    "o_ether": "[OX2;H0;!$(OC=O);!$(O[P,S])]",
    "o_ester": "[OX2;H0;$(OC=O)]",
    "o_strong": "[OX1]=[S,P]",
    "n_basic": "[NX3;!$(NC=[O,S]);!$(N[P,S]=O);!$(N=*);!$([N+]);!$(Nc)]",
    "n_aromatic": "[nX2]",
    # strongly polar groups
    "nitrile": "[CX2]#[NX1]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "amide": "[NX3][CX3]=[OX1]",
}
# Acceptors are N and O only: divalent S is far too weak (RDKit's own count includes it,
# which made CS2 look like a hydrogen-bonding, polar solvent).
HBA = Chem.MolFromSmarts("[O,$([NX1]),$([NX2]),$([nX2]),"
                         "$([NX3;!$(N[C,S,P]=[O,S]);!$(Na);!$([N+])])]")
# Push-pull: a donor and an acceptor joined through a conjugated ring or double bond, so
# electrons shift from one to the other. Listed dP is about 3 MPa^0.5 above what the ground-state
# dipole explains; ordinary aryl ketones and meta isomers (no conjugation) show no such gap.
_DONOR = "[$([OX2;!$(OC=O)]),$([NX3;!$(NC=O);!$([N+])]),$([SX2])]"
_ACCEPTOR = "[$([CX3](=[OX1])),$([CX2]#[NX1]),$([NX3+](=O)[O-])]"
PUSH_PULL = [Chem.MolFromSmarts(s) for s in (
    f"[o,s,$([nX3])]1c({_ACCEPTOR})ccc1",               # furfural, 2-formylpyrrole
    f"{_DONOR}-c1ccc({_ACCEPTOR})cc1",                  # para-substituted benzene
    f"{_DONOR}-c1c({_ACCEPTOR})cccc1",                  # ortho
    f"{_DONOR}-[CX3]=[CX3]-{_ACCEPTOR}")]               # vinylogous


def is_push_pull(mol):
    return any(mol.HasSubstructMatch(p) for p in PUSH_PULL)


PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}


def parse(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Cannot read SMILES {smiles!r}")
    if len(Chem.GetMolFrags(mol)) > 1:
        raise ValueError(f"{smiles!r} is a salt or mixture; give one neutral molecule")
    return mol


def conformers(mol, n=N_CONFORMERS, seed=7):
    """MMFF-optimised conformers and their Boltzmann weights."""
    molh = Chem.AddHs(mol)
    ids = list(AllChem.EmbedMultipleConfs(molh, n, randomSeed=seed))
    if not ids:
        ids = list(AllChem.EmbedMultipleConfs(molh, n, randomSeed=seed, useRandomCoords=True))
    if not ids:
        raise ValueError(f"Could not build a 3D structure for {Chem.MolToSmiles(mol)}")
    opt = (AllChem.MMFFOptimizeMoleculeConfs if AllChem.MMFFHasAllMoleculeParams(molh)
           else AllChem.UFFOptimizeMoleculeConfs)
    energy = np.array([e for _, e in opt(molh, maxIters=1000)])
    w = np.exp(-(energy - energy.min()) / KT)
    return molh, ids, w / w.sum()


def charges(molh):
    if AllChem.MMFFHasAllMoleculeParams(molh):
        props = AllChem.MMFFGetMoleculeProperties(molh)
        return np.array([props.GetMMFFPartialCharge(i) for i in range(molh.GetNumAtoms())])
    AllChem.ComputeGasteigerCharges(molh)
    q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in molh.GetAtoms()])
    if not np.isfinite(q).all():
        raise ValueError("No partial charges available for an element or valence in this molecule")
    return q


def electrostatics(molh, ids, w):
    """Boltzmann-averaged dipole (D), quadrupole (D*A) and local bond-dipole strength (D)."""
    q = charges(molh)
    masses = np.array([a.GetMass() for a in molh.GetAtoms()])
    mu2 = quad2 = 0.0
    for wi, i in zip(w, ids):
        x = molh.GetConformer(i).GetPositions()
        x = x - masses @ x / masses.sum()
        mu2 += wi * np.sum((q @ x * DEBYE) ** 2)
        second = np.einsum("i,ij,ik->jk", q, x, x) * DEBYE
        traceless = 1.5 * second - 0.5 * np.trace(second) * np.eye(3)
        quad2 += wi * np.sum(traceless ** 2) * 2 / 3
    # Bond dipoles do not cancel here: 1,4-dioxane scores well above zero.
    x = molh.GetConformer(ids[int(np.argmax(w))]).GetPositions()
    local2 = 0.0
    for b in molh.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        local2 += ((q[i] - q[j]) / 2 * np.linalg.norm(x[i] - x[j]) * DEBYE) ** 2
    return np.sqrt(mu2), np.sqrt(quad2), np.sqrt(local2)


def raw_descriptors(smiles):
    """Everything about a molecule that does not need a molar volume."""
    mol = parse(smiles)
    molh, ids, w = conformers(mol)
    mu, quad, local = electrostatics(molh, ids, w)
    symbols = [a.GetSymbol() for a in molh.GetAtoms()]
    d = {f"n_{e}": symbols.count(e) for e in ELEMENTS}
    d["n_other"] = len(symbols) - sum(d.values())
    heavy = mol.GetNumHeavyAtoms()
    d.update(
        heavy=heavy,
        vdw_volume=float(np.mean([AllChem.ComputeMolVolume(molh, confId=i) for i in ids[:3]])),
        refractivity=Crippen.MolMR(mol),
        labute_asa=rd.CalcLabuteASA(mol),
        tpsa=rd.CalcTPSA(mol),
        rings=rd.CalcNumRings(mol),
        aromatic=sum(a.GetIsAromatic() for a in mol.GetAtoms()),
        ch3=len(mol.GetSubstructMatches(Chem.MolFromSmarts("[CH3]"))),
        rotatable=rd.CalcNumRotatableBonds(mol),
        branch=sum(a.GetDegree() > 2 and not a.IsInRing() for a in mol.GetAtoms()),
        dipole=mu, quadrupole=quad, local_dipole=local,
        hbd=sum(a.GetTotalNumHs() for a in mol.GetAtoms() if a.GetSymbol() in "NO"),
        hba=len(mol.GetSubstructMatches(HBA)),
    )
    d["push_pull"] = int(is_push_pull(mol))
    for name, patt in PATTERNS.items():
        d[name] = len(mol.GetSubstructMatches(patt))
    return d


VOLUME_COLUMNS = [f"n_{e}" for e in ELEMENTS] + ["vdw_volume", "rings", "aromatic", "branch", "hbd"]


def features(raw, V):
    """Per-volume descriptors. raw: DataFrame of raw_descriptors, V: molar volumes (cm3/mol)."""
    import pandas as pd
    V = np.asarray(V, float)
    r = raw.reset_index(drop=True)
    root = lambda c: np.sqrt(r[c] / V * 100)
    f = pd.DataFrame({
        # dispersion
        "refractivity/V": r.refractivity / V,
        "refractivity/ASA": r.refractivity / r.labute_asa,
        "packing": r.vdw_volume / V,
        "aromatic_frac": r.aromatic / r.heavy,
        "rings/V": r.rings / V * 100,
        "fluorine/V": r.n_F / V * 100,
        "heavy_hal_S/V": (r.n_S + r.n_Cl + 2 * r.n_Br + 3 * r.n_I) / V * 100,
        "ch3/V": r.ch3 / V * 100,
        "silicon/V": r.n_Si / V * 100,
        # polar
        "dipole/V": r.dipole / V * 100,
        "dipole/sqrtV": r.dipole / np.sqrt(V),
        "quadrupole/V": r.quadrupole / V,
        "local_dipole/sqrtV": r.local_dipole / np.sqrt(V),
        "tpsa/V": r.tpsa / V,
        "nitrile": root("nitrile"), "nitro": root("nitro"), "amide": root("amide"),
        "push_pull": root("push_pull"),
        # hydrogen bonding
        "hbd": root("hbd"), "hba": root("hba"),
        "hb_pairing": np.sqrt(r.hbd * r.hba) / V * 100,
        "logV": np.log(V),
    })
    for c in ["oh_alcohol", "oh_phenol", "oh_acid", "nh_amine", "nh_amide", "sh", "o_carbonyl",
              "o_ether", "o_ester", "o_strong", "n_basic", "n_aromatic"]:
        f[c] = root(c)
    return f

Solubility prediction tool
========================
This is an attempt to make a solubility prediction tool for my own use. 
A lot of the coding is done with Claude Code and not yet extensively checked or validated.
The approach followed what I think of as good practice for such QSPR (Quantitative Structure Property Relationships) emphasising the known physics/chemistry.
There are existing tools for this kind of prediction, notably:-
[hansen-solubility.com](https://www.hansen-solubility.com/)
and
[solventlookup.me](https://www.solventlookup.me/)
However I wanted something I could use offline, and understandably in my Jupyter Notebooks or Python tools.

### Install

    git clone https://github.com/MaJiCSU/HSP-Solvent-Predictor.git
    cd HSP-Solvent-Predictor
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

The notebooks also need `jupyter` and `matplotlib`.

# HSP prediction

Predicts Hansen solubility parameters (dD, dP, dH, in MPa^0.5) and molar volume from a SMILES string.

    .venv/bin/python -m hsp "CC(=O)Nc1ccc(O)cc1"
    .venv/bin/python -m hsp --file molecules.csv --out result.csv     # needs a "smiles" column

From Python (or Jupyter):

    from hsp import predict_hsp
    predict_hsp(["CC(C)=O", "CCO"])        # returns a DataFrame

`*_err` is about one standard error (66-72% of 862 outside compounds fell within it).
If a compound is in the dataset, its listed values are shown too: prefer those.

dH cannot tell hydrogen-bond donors from acceptors, so these are returned separately: `donor_H` (number of O-H and N-H
hydrogens), `A` (donor strength) and `B` (acceptor strength), on Abraham's scales. `AB_from` says where A and B come from:
`table` (published, `data/hbond_strengths.csv`), `unchecked` (in the table, not verified) or `groups` (estimated; typical
error 0.02 in A and 0.05 in B for simple solvents, more for molecules with several groups).

## Finding solvents and blends

    .venv/bin/python -m hsp.find "CC(=O)Nc1ccc(O)cc1" --no-halogens --bp-max 170
    .venv/bin/python -m hsp.find --hsp 18.5 4.5 2.9 --r0 5.3 --components 3

`--solvents` takes `common` (default, 60 everyday solvents, edit `data/common_solvents.csv`), `all`, or your own
CSV with a `smiles`, `cas` or `name` column. `--help` lists the filters. From Python: `rank_solvents` and
`rank_blends` in `hsp.solvents`.

- **Ra**: Hansen distance, smaller is better. **RED** = Ra/R0, below 1 predicts dissolution; needs a known R0.
- **chi**: also counts solvent size, since small molecules dissolve better at equal Ra. `--sort chi` ranks by it.
- **chance_%**: how well a result survives the uncertainty in the solute's predicted HSP.
- Blends likely to separate are left out. The check is cautious and also rejects some pairs that do mix, such as
  hexane/ethanol; raise `--chi-limit` (default 2) to see them.
- Not considered: crystal strength (melting point), specific acid-base effects, temperature, or whether a solvent
  reacts with the solute. Water is left out. The ranking is a shortlist to test, not a solubility value.

## Solubility estimates and pairs of solids

`Solvent_finder_demo.ipynb` shows all of this on paracetamol and pyrene; edit two cells to use your own molecules.

    from hsp.pairs import *
    a = Solute("Paracetamol", "CC(=O)Nc1ccc(O)cc1", melts_C=170.4, dHfus=27.1, dCp=99.8)
    b = Solute("Pyrene", "c1cc2ccc3cccc4ccc(c1)c2c34", melts_C=150.7, dHfus=17.36)
    good_solvents(a)              # estimated g/L, in order of boiling point
    shared_solvents(a, b)         # dissolve both;  shared_blends(a, b) for mixtures
    selective_solvents(a, b)      # dissolve a, leave b
    fractional_blends(a, b)       # on drying, a crystallises before b

Only the melting point is needed (`dHfus` is then estimated). All accept the same filters as `rank_solvents`. Against
measured data (`data/measured_solubility.csv`) about four in five estimates are within a factor of 3. Solvents without N or O
are treated as doubtful for solutes with two or more O-H/N-H hydrogens.

The estimate includes a donor-acceptor term (`hsp/hbond.py`): each O-H/N-H hydrogen of the solid (up to 4) adds
`1.39 B - 0.77 A - 0.50` to ln(solubility), with A and B of the solvent. `rank_solvents` and `rank_blends` still use the Hansen distance only.

`scripts/test_split_bigsoldb.py` tests the differences between solvents on 660 solids from BigSolDB 2.1 (CC-BY 4.0, in
`data/bigsoldb/`): typical error x2.2 with Hansen alone, x2.1 with the donor-acceptor term (DMSO, DMF, DMAc, NMP: x5.3
to x3.7). Splitting dH itself into donor and acceptor parts was much worse, so it is not used.
`scripts/solvent_constant.py` asks why: the per-solvent error follows the solvent's hydrogen-bond basicity, more steeply for
solids with O-H/N-H groups. It fits the constants of the donor-acceptor term. dD also appears to be underweighted (not used).

## Commands
| Command (after `.venv/bin/python -m`) | What it does |
|---|---|
| `hsp.data` | rebuild `data/hsp_dataset.csv` from the three downloaded files |
| `hsp.train` | refit the constants, needed after changing data or descriptors |
| `hsp.evaluate` | the equations against machine learning, cross-validated |
| `pytest` | tests |

If you change a descriptor definition, delete `data/descriptors.csv` before retraining (about 5 minutes to rebuild).

## Equations
Physics comes first here: the form of each equation is taken from theory, only the constants are fitted, and every constant
has a physical unit. Accuracy comes second, since listed HSP values are themselves uncertain by 1 or more.

| | Energy per volume (delta^2) | Constants |
|---|---|---|
| dD | London dispersion, (R/V)^2, plus a constant and a ring term | the last two are empirical |
| dP | aligned dipoles, mu^2/r^3, and quadrupoles, Q^2/r^5, with r^3 = V/N_A | both about 1.2; theory says about 1 |
| dH | number of hydrogen bonds of each kind x energy of one bond | O-H 15.5, amide N-H 7.5, amine N-H 4.6, S-H 2.8 kJ/mol |

    from hsp.equations import show_equations, equation, explain
    show_equations()          # the constants, their SDs and accuracy (typeset in Jupyter)
    explain("CC(C)=O")        # how the energies add up for one molecule

or `python -m hsp.equations ["SMILES"]`. `HSP_model_tests.ipynb` tests them and shows where physics is still missing: push-pull and
S=O/P=O molecules (dP), amides (dH) and fluorinated compounds (dD).

`hsp.checks.cohesive_energy_check()` lists compounds whose HSP do not fit their boiling point (possible data errors).

## Method
Everything is calculated with RDKit (`hsp/descriptors.py`): molar refractivity, conformer-averaged MMFF dipole and quadrupole, and counts of
hydrogen-bonding groups. Molar volume is predicted from atom counts and the van der Waals volume. The equations are in `hsp/physics.py` and
their constants in `data/hsp_constants.json`.

Mean error (MPa^0.5) on molecules left out of the fit:

| | dD | dP | dH |
|---|---|---|---|
| held-out molecule families (598 compounds) | 0.59 | 1.30 | 1.36 |
| 862 compounds from another list, never used | 0.73 | 1.89 | 1.75 |
| the same 862, machine learning | 0.69 | 1.71 | 1.51 |

`predict_hsp(smiles, compare_ml=True)` also gives the machine-learning values (SVR, Gaussian process and extra trees, `hsp/ml.py`), to flag molecules
where physics may be missing. They are never used for anything else. The model is trained on first use and is not published, because it
stores its training data.

## Data
599 compounds: 488 from a solvent spreadsheet and 111 from a Wolfram table (the spreadsheet wins where they overlap). Boiling
point, vapour pressure, cost and hazard codes come from the spreadsheet only.

- Solvent spreadsheet: [Mendeley Data b4dmjzk8w6](https://data.mendeley.com/datasets/b4dmjzk8w6/1)
- Wolfram table: [JoshuaSchrier_Hansen-Solubility-Parameters](https://datarepository.wolframcloud.com/resources/JoshuaSchrier_Hansen-Solubility-Parameters/)
- BigSolDB 2.1: [Zenodo 18552681](https://zenodo.org/records/18552681), CC-BY 4.0; for the BigSolDB scripts, put
  `BigSolDBv2.1.csv` in `data/bigsoldb/`

The original downloads are not in this repository. The tool, its tests and `hsp.train` work without them; only `hsp.data`
(rebuilding the table) needs the first two, in the main folder. These data belong to their authors; please credit them.

**Adding Steven Abbott's HSP list.** His list is not included here. If you have it as `stevenabbottdata.tsv` (columns `Chemical`,
`CAS`, `δD`, `δP`, `δH`), run `hsp.lookup` and `hsp.data`. The larger table goes in `data/local/`, which Git ignores, and its listed
values are then used automatically (the equations stay the same). Set `HSP_PUBLIC=1` to use the published files instead.

| File in `data/` | What it holds |
|---|---|
| `hsp_dataset.csv` | the merged table |
| `hsp_constants.json` | the fitted constants, with units and SDs |
| `suspect_compounds.csv` | compounds set aside as doubtful; delete a row and rebuild to use it again |
| `smiles_corrections.csv` | structures corrected by hand, with reasons; add your own and rerun the lookup |
| `hbond_strengths.csv` | donor and acceptor strengths of 141 solvents, with sources; edit to correct or add |
| `measured_solubility.csv` | published solubilities of paracetamol and pyrene, for checking only |

Fixes to the other two sources are listed at the top of `hsp/data.py`. To add SMILES to a table with `Chemical` and
`CAS` columns: `python -m hsp.lookup file.tsv` (uses PubChem, keeps a `.original` copy). After any change to the data,
run `python -m hsp.data` and then `python -m hsp.train`.

## Limits
Trained mainly on small molecules, with a few dozen solids and drug-like ones. Salts are rejected, water is not modelled,
and large molecules are extrapolation.


## Licence
The code is under the MIT licence (see `LICENSE`). The licence does not cover the data in `data/`, which come from the
sources listed under Data and remain subject to their authors' terms.

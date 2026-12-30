"""Axilrod-Teller-Muto (ATM) three-body dispersion with Tang-Toennies damping,
as a CrystaLattE non-additive-energy plugin.

Computes the non-additive three-body dispersion energy of a trimer -- the term
that MP2 and induction-only polarizable force fields miss (three-body dispersion
first enters Moller-Plesset at MP3). It is a classical geometric correction from
the trimer geometry plus DFT-D4 C6 coefficients, not a quantum calculation. For
each atom triple (a, b, c) with one atom from each monomer (Xie Eq. 4):

    U  = sum  f9 * C9 * (1 + 3 cosA cosB cosC) / (Rab Rbc Rca)^3   (ATM term)
    C9 = sqrt(C6_ab C6_ac C6_bc)                                   (DFT-D3 rule)
    f9 = prod f6(R, b),  f6 = 1 - e^{-bR} sum_{k=0..6} (bR)^k/k!   (Tang-Toennies)
    b  = -0.31 (r_a + r_b) + 3.43  Bohr^-1                         (from vdW radii)

Model from Nelson & Sherrill, JCP 161, 214105 (2024) and Xie, Glick & Sherrill,
JCP 158, 094110 (2023). The C9 geometric-mean rule is from DFT-D3 (Grimme et al.,
JCP 132, 154104 (2010)); the b-relation and vdW radii from von Lilienfeld &
Tkatchenko, JCP 132, 234109 (2010); C6 from DFT-D4 (Caldeweyher et al., JCP 147,
034112 (2017); 150, 154122 (2019)), using its charge-dependent (EEQ) values.
Reproduces Nelson's released per-trimer energies to <2e-10 kJ/mol over 104,649
trimers. Internally atomic units (Bohr, a.u. C6); returns kJ/mol.
"""

import warnings

import numpy as np
import qcelemental as qcel

HARTREE_TO_KJMOL = 2625.499639479

# vdW radii (Bohr), entering only the TT damping. Representative CCSD values from
# von Lilienfeld & Tkatchenko 2010, Table I -- literature constants, not fitted.
VDW_RADII_BOHR = {"H": 2.63, "C": 3.34, "N": 3.18, "O": 3.07}

# TT range parameter: b = TT_SLOPE*(r_a + r_b) + TT_INTERCEPT (vLT three-body fit).
TT_SLOPE = -0.31
TT_INTERCEPT = 3.43

# s9 prefactor on the ATM term; bare term, s9 = 1 (Nelson Eq. 7).
S9 = 1.0


def _symbols(numbers):
    """Element symbols for an array of atomic numbers."""
    return [qcel.periodictable.to_E(int(z)) for z in numbers]


def _vdw_radii_bohr(symbols):
    """Per-atom vdW radii (Bohr) for the damping. H/C/N/O use the calibrated
    Xie/vLT values; other elements fall back to the qcelemental table with a
    warning (the TT b-relation was only validated for H/C/N/O)."""
    radii = []
    for s in symbols:
        if s in VDW_RADII_BOHR:
            radii.append(VDW_RADII_BOHR[s])
        else:
            try:
                r = float(qcel.vdwradii.get(s, units="bohr"))
            except Exception:
                r = 3.0
            warnings.warn(
                f"atm_dispersion: element {s} is outside the calibrated H/C/N/O "
                f"set; using an uncalibrated vdW radius ({r:.2f} Bohr)."
            )
            radii.append(r)
    return np.asarray(radii, dtype=float)


def c6_matrix_dftd4(numbers, positions_bohr, charge=0.0):
    """N x N matrix of DFT-D4 C6 coefficients (a.u.). `charge` is the TOTAL
    molecular charge; DFT-D4 still assigns per-atom EEQ charges from it, so the
    returned C6 are charge-dependent."""
    from dftd4.interface import DispersionModel

    model = DispersionModel(
        numbers=np.asarray(numbers, dtype=int),
        positions=np.asarray(positions_bohr, dtype=float),
        charge=charge,
    )
    return model.get_properties()["c6 coefficients"]


def _f6_tt(R, beta):
    """Order-6 Tang-Toennies damping, elementwise: 1 - e^{-bR} sum_{k=0..6} (bR)^k/k!."""
    x = beta * R
    series = np.ones_like(x)
    term = np.ones_like(x)
    for k in range(1, 7):
        term = term * x / k           # (bR)^k / k! built incrementally
        series = series + term
    return 1.0 - np.exp(-x) * series


def atm_tt_energy(numbers, positions_bohr, frag_sizes, c6=None, charge=0.0):
    """ATM(TT) three-body dispersion energy of one trimer (kJ/mol).

    numbers, positions_bohr : (N,) atomic numbers and (N, 3) Bohr coordinates,
        ordered as consecutive monomer blocks.
    frag_sizes : (nA, nB, nC) atom counts of the three monomers.
    c6 : optional precomputed N x N C6 (a.u.); if None, DFT-D4 is run on the whole
        trimer with total `charge`.
    """
    numbers = np.asarray(numbers, dtype=int)
    pos = np.asarray(positions_bohr, dtype=float)
    nA, nB, nC = frag_sizes
    if nA + nB + nC != len(numbers):
        raise ValueError("atm_dispersion: fragment sizes must sum to N atoms")

    if c6 is None:
        c6 = c6_matrix_dftd4(numbers, pos, charge=charge)

    iA, iB, iC = slice(0, nA), slice(nA, nA + nB), slice(nA + nB, nA + nB + nC)
    PA, PB, PC = pos[iA], pos[iB], pos[iC]

    rvdw = _vdw_radii_bohr(_symbols(numbers))
    rA, rB, rC = rvdw[iA], rvdw[iB], rvdw[iC]

    # pairwise monomer-monomer distances, broadcast onto the (nA, nB, nC) triple grid
    RAB = np.linalg.norm(PA[:, None, :] - PB[None, :, :], axis=-1)
    RAC = np.linalg.norm(PA[:, None, :] - PC[None, :, :], axis=-1)
    RBC = np.linalg.norm(PB[:, None, :] - PC[None, :, :], axis=-1)
    rab = RAB[:, :, None]
    rac = RAC[:, None, :]
    rbc = RBC[None, :, :]

    # interior triangle angles (law of cosines) and the ATM geometric factor, Eq. (7)
    cosA = (rab**2 + rac**2 - rbc**2) / (2.0 * rab * rac)
    cosB = (rab**2 + rbc**2 - rac**2) / (2.0 * rab * rbc)
    cosC = (rac**2 + rbc**2 - rab**2) / (2.0 * rac * rbc)
    geom = (1.0 + 3.0 * cosA * cosB * cosC) / (rab * rbc * rac) ** 3

    # C9 = sqrt(C6 C6 C6) over the cross-monomer pairs, Eq. (8)
    C6_AB = c6[iA, iB][:, :, None]
    C6_AC = c6[iA, iC][:, None, :]
    C6_BC = c6[iB, iC][None, :, :]
    C9 = np.sqrt(C6_AB * C6_AC * C6_BC)

    # per-pair TT range parameters, Eq. (11), and the damping product, Eq. (9)
    bAB = (TT_SLOPE * (rA[:, None] + rB[None, :]) + TT_INTERCEPT)[:, :, None]
    bAC = (TT_SLOPE * (rA[:, None] + rC[None, :]) + TT_INTERCEPT)[:, None, :]
    bBC = (TT_SLOPE * (rB[:, None] + rC[None, :]) + TT_INTERCEPT)[None, :, :]
    f9 = _f6_tt(rab, bAB) * _f6_tt(rac, bAC) * _f6_tt(rbc, bBC)

    U_hartree = S9 * np.sum(f9 * C9 * geom)
    return U_hartree * HARTREE_TO_KJMOL


def trimer_dispersion_kjmol(qcel_mol) -> float:
    """ATM(TT) three-body dispersion (kJ/mol) of a qcelemental Molecule.

    Returns 0.0 unless the Molecule has exactly three fragments: the ATM term is a
    genuine 3-body quantity, so only trimers contribute to the many-body expansion.
    """
    fragments = qcel_mol.fragments
    if fragments is None or len(fragments) != 3:
        return 0.0

    # The kernel slices the geometry into contiguous monomer blocks, so the
    # fragments must be consecutive 0-based ranges (CrystaLattE builds them so);
    # guard a reordered/non-contiguous Molecule rather than silently mis-grouping.
    start = 0
    for f in fragments:
        idx = [int(i) for i in f]
        if idx != list(range(start, start + len(idx))):
            raise ValueError(
                "atm_dispersion: trimer fragments must be consecutive 0-based "
                "atom blocks (got reordered or non-contiguous fragments)."
            )
        start += len(idx)

    numbers = np.asarray(qcel_mol.atomic_numbers, dtype=int)
    positions_bohr = np.asarray(qcel_mol.geometry, dtype=float).reshape(-1, 3)
    frag_sizes = tuple(int(len(f)) for f in fragments)
    charge = float(getattr(qcel_mol, "molecular_charge", 0.0) or 0.0)
    return float(atm_tt_energy(numbers, positions_bohr, frag_sizes, charge=charge))

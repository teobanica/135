# Dispersion of sound in a layer of cesium atoms

Lynx 2.2, Fable 5.2 and Codex 6.3

Throughout, the harmonic coupling is g = 4 pi a_s n l_z. The scripts use oscillator units except where physical units are printed.

## Reproducing the proof

From the unpacked directory, in a Python environment with assertions enabled, run

    python -m pip install -r requirements.txt
    python barrier.py
    python prove.py

Python 3.12.16 and the versions in requirements.txt were used for the supplied logs. The proof alone requires the standard library, NumPy and python-flint. Do not use Python's -O option. A successful full run ends with "All checks passed." Any failure or interruption is inconclusive.

* barrier.py checks the rational Bernstein coefficients in Lemma 4.2 and the numerical inequalities used at large coupling in Theorem 4.3. It needs only the Python standard library.
* prove.py verifies the continuum estimates of Section 9. The script constructs trial functions, then checks matching, residual norms, coercivity, the even spectral gap, response errors and scalar inequalities. The exact integer polynomial operations use FLINT. The enclosures use Arb at 100 bits. Floating point is used only to propose trial functions. The grid eigenvalues and figures do not enter the proof.
* verification.txt records an entire run. The first 164 rows give exact parameter endpoints, number of accepted subintervals, maximum depth, four error bounds and a gap bound. Our run used 3312 subintervals and reached depth 9. Trials and subdivision counts can vary with the linear algebra library. The strict inequalities are tested before rounding anything for printing.
* points.json contains just four degree-zero trial sets for the tight point inequalities. Each key is the chemical potential as a reduced fraction. The first array stores coefficients in parameter, field (P,W,V,Y,U), cell and spatial degree order. The second array gives C0. Every integer is in units of 2^(-74). The verifier checks these trials like all others. No trusted data are required.
* For a quick partial check use "python prove.py --points". This tests the point enclosures and the two short intervals, without covering the rest of the parameter range. Setting RECOMPUTE_POINTS=1 regenerates the four proposals in memory and may change the tightest bounds between platforms.
* identities.py uses SymPy to check algebra in Sections 9, 10 and 11, including the scalar comparison at the Landau transition.

The finite verification covers chemical potentials from 9/16 through 15. The two analytic end estimates are in the paper. Global strict decrease of Gamma beyond g=109 remains a conjecture. The proof for Gamma6 gives at least two sign changes. Its numerical crossing locations are estimates.

## Numerical calculations

Run each file separately with Python. run.txt contains the outputs, alongside the exact arithmetic and symbolic checks. Setting OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 is recommended. The TeX file contains all figures and can be compiled without these programs.

* slab.py solves the full harmonic layer on an even grid, compares long-wave coefficients with Bogoliubov frequencies, and prints the phase velocities in Section 8. Use --tex for extra plot coordinates.
* bounds.py computes the two metric speeds, the gap and the upper and lower bounds. It also checks the large-density logarithmic slopes. Both bounds.py and tail.py import slab.py.
* tail.py evaluates the auxiliary bound of Proposition 8.1 and the limiting weighted eigenvalue problem.
* hermite.py independently computes the full profile in an even oscillator basis. It checks the crossing, slope, sixth-order term, and the asymptotic comparisons in Sections 5 and 11.
* breathing.py computes the lowest even transverse frequency at zero wave number, the dilation quotient 3 + 2K/sigma^2 and the lowest quotient on the complement of the dilation, for Section 12. It imports hermite.py.
* cigar.py computes the cylindrical comparison using two confined directions.
* gaussian.py derives the Gaussian dispersion from the action and checks the quartic symbolically.
* popov.py computes the standing-wave model, the two extrapolated zeros, group delays from the exact acoustic root, and the three-wavelength estimate. The specified density is the uniform background for a model prediction.

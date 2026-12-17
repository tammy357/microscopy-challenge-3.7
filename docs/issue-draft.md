# Draft issues for TEM-view ("Twin vs. reality discrepancy" template)

Ready to paste into <https://github.com/Advanced-EM/TEM-view/issues> with the "hackathon" and "twin-fidelity" labels. The "reality"
here is a reference, not a microscope: TEM-view with the six physics fixes from our 3.9 audit
(<https://github.com/tammy357/microscopy-challenge-3.9/tree/main/fixes>), each argued there from published work or a multislice
calculation. Everything below reproduces with this repository (`calib37/crossexam.py`).

---

## 1. A calibration of the focal spread and illumination angle absorbs the atom-weight error

**What disagrees.** Calibrating the challenge-1 TEM focal series (gold on carbon, 200 kV, 20 nm field, pixel 0.89 Å) with TEM-view
as shipped, on data recorded by the reference twin with a known profile: focal spread 93.7 Å instead of 38.8 Å (×2.4), and convTEM
0.005 mrad (the lowest allowed) instead of 0.105 mrad. Cs is barely affected (2.332 against 2.327 mm). The fit cannot reach the noise
level: Poisson deviance per pixel 2.36, against 1.00 when the twin fits its own data.

**Data and settings.** The challenge-1 acquisition settings of `mystery-A` (`README.json` of the kit), recorded by TEM-view at commit
`54f8bba` with fix 01 of the 3.9 audit (atoms keep their weight when widened by heat or by coarse pixels), Poisson noise at 200 counts
per pixel.

**Twin settings and profile.** `results/mystery-A.profile.json` of this repository is the true profile; `python -m calib37.crossexam
generate --root <twin with fix 01>` records the data and `python -m calib37.crossexam fit --tag fix01` calibrates it.

**Evidence.** `results/crossexam_fix01.json` and `results/crossexam.json` (all six fixes); the figure `docs/crossexam.png`.

**Likely cause.** At coarse pixel sizes the shipped twin gives atoms extra scattering weight (finding 1 of the 3.9 audit), so its
images carry more high-frequency contrast than the reference. Fitting real data, it compensates with a larger focal spread and a
smaller illumination angle, the two parameters that damp high frequencies.

---

## 2. The STEM source size absorbs the chromatic blur the probe leaves out

**What disagrees.** Calibrating the challenge-1 HAADF image of SrTiO3 (200 kV, 22 mrad, probe corrected, 5 nm field) with TEM-view as
shipped, on data from the reference twin: source size 1.086 Å instead of 0.862 Å (+0.22 Å, more than twice the challenge's
tolerance), with a deviance per pixel of 1.23 instead of 1.00. Scan aspect, shear and magnification are unaffected (within a tenth of
the tolerance).

**Data and settings.** As above, HAADF-STEM of SrTiO3 [001], recorded with the reference twin.

**Twin settings and profile.** As above; the single-fix runs separate the causes (`results/crossexam_fix04.json`,
`results/crossexam_fix05.json`).

**Evidence.** `results/crossexam.json` and the single-fix files.

**Likely cause.** TEM-view's STEM probe ignores the energy spread and Cc (finding 4 of the 3.9 audit), so a real probe's chromatic
blur can only be explained by a larger source.

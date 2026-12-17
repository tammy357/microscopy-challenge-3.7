# Answers for the submission form

**Project title**
Calibrate, then cross-examine: reading a microscope's profile from TEM-view data, and what the data cannot tell

**Problem number**
3.7 (TEM/STEM Instrument Calibration)

**Description** (453 characters; the limit is 500)
We recover the mystery instrument by fitting every image pixel by pixel with TEM-view itself; what is left over is pure counting noise. Before fitting we predicted, then proved, that Cc and dE enter only through the focal spread (bit-identical images), so we report it and pick the Cc and dE with the best expected score. Calibrating data from our physics-repaired twin then shows which values a real microscope would get wrong: coherence, not geometry.

**Modality / theme tags**
TEM/STEM, Digital Twin, Calibration, Uncertainty

**Keywords**
instrument calibration, digital twin, identifiability, simulation-based inference, Poisson likelihood, focal spread, chromatic
aberration, pre-registration, twin fidelity

**Number of team members**
1

**Public code link**
https://github.com/tammy357/microscopy-challenge-3.7 (link the final commit)

**Track A answer**
mystery-A.profile.json in the repository

**Video**
YouTube, unlisted

**Write-up**
docs/summary.pdf in the repository

**How AI was used**
Built by one person with Claude (Anthropic, Opus 5.5) as an AI assistant. Claude wrote the code and text and ran the fits under my
direction. I chose the challenge and the approach, set the predictions to test, checked the results and decided what to claim. Every
number comes from code in the repository, run on the organisers' data with TEM-view.

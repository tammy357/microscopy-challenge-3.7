# Two-minute video

Shot list in brackets. About 290 spoken words, two minutes at a calm pace. The figures are in `docs/`; the last shot is the
"Calibration (3.7)" tab of the Referee Court page.

---

**[Screen: the top row of `docs/fit.png`, the three mystery images]**

Here is half a megabyte of images from a mystery microscope: a focal series of gold, a diffraction pattern, and a dark-field image of
strontium titanate. The challenge is to recover eleven hidden instrument parameters.

**[Screen: all of `docs/fit.png`]**

I fit every image pixel by pixel, rendering the same acquisitions in TEM-view and comparing them with the data's own counting noise. At
our answer, what is left over is pure noise in all three. The twin reproduces the data.

**[Screen: left panel of `docs/identifiability.png`]**

Before fitting, I wrote down a prediction from the twin's source code: two of the eleven parameters, chromatic aberration and energy
spread, cannot be separated, because TEM-view only uses them through one combination, the focal spread. It held. Along this curve the
images are identical, pixel for pixel. So nobody can recover Cc and dE from this data. We report the focal spread, and submit the point
on the curve with the best expected score.

**[Screen: `docs/synthetic.png`]**

On synthetic instruments with known answers, scored with the organisers' own scorer, the other nine come back almost exactly.

**[Screen: `docs/crossexam.png`]**

Then the cross-examination. In our other entry, we found six places where TEM-view leaves out physics, and built a repaired twin. Here it
stands in for a real microscope. Calibrating its data with TEM-view as shipped, the geometry comes back right. But the focal spread comes
out two and a half times too large, the illumination angle collapses, and the source size swallows the probe's missing chromatic blur.
And the misfit gives it away: the residual is no longer noise.

**[Screen: the Referee Court page, Calibration tab, moving the slider along the curve]**

So with this twin, you can trust the geometry, and you should check the coherence. Everything is open, and you can walk along that curve
yourself.

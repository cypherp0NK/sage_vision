# Sage Vision

**See where people are likely to look first on a design, and whether everyone can read it.**

Give it a poster, web page or app screen. It will:

- predict where people look in the first three seconds, as a heatmap
- check text contrast and simulate three kinds of colour blindness
- say how cluttered the design is compared with real ones
- measure whether your main button or message stands out
- suggest changes, and compare version A with version B

The attention model learned from **real eye-tracking recordings of 62 people**. The model, its training and the image analysis are written in NumPy, with no machine-learning or computer-vision library.

![Two versions of a poster compared in the app](docs/app.png)

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
sage-vision app
```

Open the address it prints, add one or two pictures, and drag a box over your main button. Pictures stay on your computer.

From the command line, with boxes as left, top, width and height in pixels:

```bash
sage-vision check examples/poster_a.png --box 52,842,210,56 --kind poster
sage-vision compare examples/poster_a.png examples/poster_b.png --box-a 52,842,210,56 --box-b 52,430,330,92
```

## Does it work?

It was tested on **108 designs it had never seen**, split evenly between posters, web pages, desktop apps and phone apps.

| Prediction made from | AUC ↑ | NSS ↑ | Bits per look ↑ |
|---|---:|---:|---:|
| A bump in the centre | 0.581 | 0.27 | -0.89 |
| Position only, never seeing the design | 0.783 | 1.11 | 0 |
| **Sage Vision** | **0.832** | **1.53** | **0.39** |
| Other real people looking at the same design | 0.846 | 1.85 | 0.54 |

- **AUC:** the chance that a looked-at place is ranked above a random one. Guessing scores 0.5.
- **NSS:** how far above average the prediction is where people looked, in standard deviations.
- **Bits per look:** information gained over knowing only typical positions.

The last row is a practical target. People differ, so even a group of real viewers cannot perfectly predict the next one. Each design had about nine viewers; with more, that row would be higher.

The model beat position alone on 86% of test designs. The average NSS gain was 0.42 (95% range 0.34 to 0.50).

**For one part of a design**, such as a button: given two random areas where real attention differed by more than 5 percentage points, the model picked the right one 88% of the time.

All of these numbers are in [`docs/evaluation.json`](docs/evaluation.json) and can be reproduced:

```bash
sage-vision download
OPENBLAS_NUM_THREADS=1 sage-vision train --report docs/evaluation.json
```

The download is about 0.9 GB. Training takes about five minutes on four cores. The setting in front stops NumPy's own threads from competing with the parallel training.

## What it cannot tell you

- **It predicts a typical group, not a person**, and only the first glance without a goal. Someone hunting for a phone number looks differently.
- **It is not proof that a design works.** Attention is not understanding, liking or buying. Use it to choose what to test with real people.
- **It is weak on colour alone.** Recolouring a button while keeping its size and place barely changes the prediction, so the app reports colour difference separately.
- **It does not recognise meaning.** It has no idea what a face, a logo or a word is.
- **Text detection is approximate.** It misses slanted, decorative and very small text, and sometimes mistakes patterns for text. Screenshots at full size work best.
- **The people studied are a small sample.** Results may differ for other ages, cultures and right-to-left languages.

---

# Study guide

You need basic Python, NumPy and a little calculus. Read each section with its file open beside it.

| Order | File | What it teaches |
|:--:|---|---|
| 1 | `colour.py` | How screens store colour, and how eyes see it |
| 2 | `features.py` | Turning a picture into useful numbers |
| 3 | `model.py` | A neural network and its training, from scratch |
| 4 | `metrics.py`, `training.py` | Judging a model fairly |
| 5 | `text.py` | Classic computer vision: finding text without AI |
| 6 | `analysis.py`, `clutter.py` | Turning measurements into advice |
| 7 | `data.py` | Fetching and cleaning real-world data |

`server.py`, `app.html` and `cli.py` are the ways to use it.

## 1. Colour is not what it seems

Screen values are not proportional to light: `0.5` is only about 21% as bright as `1.0`. So the first step for any physical calculation is undoing that curve (`to_linear`).

**Contrast** follows the WCAG accessibility standard. With $L$ as each colour's luminance:

$$\text{contrast} = \frac{L_{\text{lighter}} + 0.05}{L_{\text{darker}} + 0.05}$$

It runs from 1 (identical) to 21 (black on white). Normal text needs 4.5 and large text needs 3.

**Colour difference** is measured in CIELAB, a space designed so that distance roughly matches how different two colours look. RGB distance does not.

**Colour blindness** happens when one of the three cone types is missing. It is simulated with a published 3 × 3 matrix per type, applied to linear light. The app warns when two main colours are clearly different normally but nearly equal afterwards.

## 2. What catches the eye?

The design is divided into a grid of up to 64 × 64 cells. Each gets 30 numbers:

| Group | Idea |
|---|---|
| Brightness and colour contrast, 3 sizes | A spot differs from what surrounds it, computed as a small blur minus a large blur. The retina does something similar |
| Strokes | Text is dense in light-dark changes |
| Variation | Busy against calm areas |
| Rare colour | One red dot on a blue page stands out: $-\log(\text{share of pixels})$ |
| Difference from background | Separates objects from the page |
| Reading order | How much content comes before this place |
| Position and shape | People start near the top left, and differently on tall and wide designs |

Content features are standardised *within* each design, because standing out is relative.

## 3. The model

A small neural network scores every cell $i$ from its features $\mathbf{x}_i$:

$$s_i = \mathbf{w}^\top \tanh\big(W_2^\top \tanh(W_1^\top \mathbf{x}_i + \mathbf{b}_1) + \mathbf{b}_2\big), \qquad p_i = \frac{e^{s_i}}{\sum_j e^{s_j}}$$

The softmax makes all cells of a design compete for one unit of attention, so $p$ is a proper probability map.

**Training** makes the places people really looked more probable. If $n_i$ looks landed in cell $i$, we minimise the average surprise:

$$\mathcal{L} = -\frac{1}{N}\sum_i n_i \log p_i$$

This gives a very simple gradient, $\partial\mathcal{L}/\partial s_i = (N p_i - n_i)/N$ for one design: *predicted minus observed*. Backpropagation carries it through the layers with the chain rule, in about five lines of `loss_and_gradient`. A test compares it with a numerical derivative.

**Avoiding memorisation:** each network holds back a tenth of the training designs and stops when it no longer improves on them. The final prediction averages four networks, each holding back a different random tenth.

## 4. Judging it honestly

A score means nothing without something to compare it with, hence the table's other rows. **Position only** is the important one: it is the same network without the picture, so any gain over it comes from *looking at the design*. A model can score 0.78 without seeing anything.

Three rules keep the test fair:

- The 108 test designs were set aside by the dataset's authors and are never used in training.
- Ranges come from a **bootstrap**: resample the designs 10,000 times and see how much the average moves.
- The accuracy on small areas is measured separately, because the button score depends on it.

## 5. Finding text without AI

1. Mark pixels where colour changes sharply.
2. Fill small horizontal gaps, so letters merge into bars.
3. Collect touching pixels into boxes, using a **union-find** structure.
4. Keep boxes that behave like text: right height, enough strokes, two clear colours.
5. Repeat on shrunken copies, because large text then looks like small text.

The two colours are separated with **Otsu's method**, which picks the split that makes the groups most distinct. The most text-like pixels are used, since smoothed letter edges blend into the background.

## 6. From numbers to advice

- **Pull** is an element's share of attention divided by its share of the space. Above 1 means it earns more than its size alone would.
- **Clutter** averages three percentiles: edges, colour variety and filled area. "Busier than 80%" means compared with real designs from the dataset, which is easier to judge than a raw score.
- **Comparisons** call small differences a tie instead of naming a false winner.

## 7. The data

[UEyes](https://zenodo.org/records/8010312) used an eye tracker to record people looking at 1,980 designs. Three details matter:

- Gaze is recorded in *screen* positions, but designs were centred with empty bars around them. `screen_to_image` corrects for this. It was checked against the authors' published maps.
- A look already in progress when the design appears says nothing about it, so it is dropped.
- The archive is 12.9 GB, mostly pre-rendered pictures. The downloader reads the zip's index and fetches only the parts it needs.

## 8. Test yourself

Try answering before you open the hints.

<details><summary>Why not just report the AUC?</summary>

Because position alone already gets 0.78. Without that baseline, 0.83 sounds like far more than the design-specific skill it represents.
</details>

<details><summary>Why use a softmax over cells instead of scoring each one separately?</summary>

Attention is limited. If one place gains, others must lose. The softmax builds that in and gives a true probability map.
</details>

<details><summary>Why undo the sRGB curve before simulating colour blindness?</summary>

Cones respond to light. The matrices mix amounts of light, so the values must be proportional to light first.
</details>

<details><summary>Why can the model be good at heatmaps but weak on recolouring a button?</summary>

It learned from differences <em>between</em> designs, where colour comes mixed with position, text and size. Nobody was shown the same design with only one colour changed.
</details>

<details><summary>How would you prove that version B really is better?</summary>

Test it with people: decide the goal and sample size first, show each person one version at random, then compare. This tool helps choose which versions deserve that effort.
</details>

**Experiments that build understanding**

1. In `training.py`, train with only the first six features. How much of the gain survives?
2. Change `seconds` in `load` from 3 to 7. Does the gap between the model and position grow or shrink?
3. Make your own A and B with one change between them. Does the prediction move the way you expected?
4. Ask five friends what they noticed first on a poster, then compare with the heatmap.

## Credits

- Eye-tracking data: Y. Jiang et al., *UEyes: Understanding Visual Saliency across User Interface Types*, CHI 2023, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled model was trained on it; the recordings themselves are not included here.
- Colour-blindness matrices: G. Machado, M. Oliveira and L. Fernandes, *A Physiologically-based Model for Simulation of Color Vision Deficiency*, 2009.
- Contrast formula: W3C, *Web Content Accessibility Guidelines 2*.
- The example posters were made for this project.

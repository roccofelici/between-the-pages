### Large-scale study of text-image layout in twentieth-century periodicals – as a reaction to the absence of archival documents

M. Pizzagalli<sup>†</sup>, R. Felici<sup>†</sup>

<sup>†</sup> Università della Svizzera italiana (USI), Lugano 6900,
Switzerland

<p align="center">
  <a href="#citation"><img alt="Cite this" src="https://img.shields.io/badge/Cite-this-green"></a>
  <a href="#setup"><img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue"></a>
  <a href="https://www.cambridge.org/core/services/aop-cambridge-core/content/view/26822C6B4E0AED243101AC0965537C06/S2977815826100578a.pdf/div-class-title-large-scale-study-of-text-image-layout-in-twentieth-century-periodicals-as-a-reaction-to-the-absence-of-archival-documents-div.pdf"><img alt="Paper: Cambridge University Press &amp; Assessment" src="https://img.shields.io/badge/Paper-Cambridge%20University%20Press%20%26%20Assessment-b31b1b"></a>
</p>

<p align="center">
  <a href="assets/templates.png"><img src="assets/templates.png" alt="Page layout templates" width="500"></a>
</p>

---

<div style="text-align: justify">
The study of illustrated magazines encounters numerous problems when it comes to early twentieth-century periodicals. The main one is the scarcity of preserved editorial archives and correspondence between publishers, writers and illustrators; documents that could record the production processes and editorial practices that guided the construction of periodicals. The core idea behind this paper is based on the observation that, if it is true that the editorial archives do not exist, much could nonetheless be inferred from the periodicals themselves. Focusing on illustrated magazines, the project aims to extract meaning from these residual materials using digital tools.
More specifically, the proposed approach selects the layout of pages as the main target of the investigation. A large-scale layout analysis is conducted to collect philological data that can inform about the material history of periodicals and suggest the structure of the “editorial line”. In other words, the study of periodical layouts and templates (i.e. “similar layouts”) is entrusted with the task of offering a sideways glance at the backstage of editorial practices.
The selected dataset includes six early twentieth-century illustrated magazines published in Italy before 1916, and finally focuses on «Corriere dei piccoli» as a case study.
The layout analysis is performed using an open-source version of a pretrained segmentation model, which detects images, text and captions. Dimensions and positions of the identified bounding boxes are then extracted; the percentage of space occupied by images and their number within each page are computed from this data. These variables are then used to evaluate correspondences between the layout of pages, thus providing interpretability of their similarity based on a quantitative aspect.
The humanistic analysis of the results is carried out in three steps: a comparative analysis across the six periodicals, a temporal analysis of «Corriere dei piccoli» that allows the evaluation of the influence of the comics template, and finally an attempt at indexing nine templates found in «Corriere dei piccoli». The latter step is done by performing a new template matching pipeline which builds upon the previous segmentation results.
In this way, digital tools prove useful for exploring large corpora, isolating relevant examples, and guiding where close reading analysis should be directed.

</div>

### Periodicals

---

1. La donna (1906–1910, 1913–1914, 1916) – _N.B.: digitised as single
   pages_
2. La lettura (1901–1916)
3. Bianco, rosso e verde (1915–1916)
4. Il corriere dei piccoli (1909–1916) – _N.B.: digitised as single
   pages_
5. La grande illustrazione (1914–1915)
6. Lettura sportiva (1912)

### Setup

---

Create a virtual environment and install the dependencies.

Using `uv`:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Using `venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Remember to add `models/` and `data/` to your `.gitignore`, especially
for large datasets, or use [Git LFS](https://git-lfs.com/).

### Instructions

---

#### Test the YOLO model's API connection

Run the following command:

```bash
python scripts/test_api.py data/examples/LetturaSportiva_1912_annoVIII-numeri24-25-26-27-28-pag0_resized.jpg
```

#### Segment a corpus

Unzip your corpus into the `data/` directory, then run the following
command:

```bash
python scripts/segmentation.py data/PeriodicName_Year_Id
```

For example:

```bash
python scripts/segmentation.py data/GrIll_1914_feb,mag_PNGdoublepage
```

#### Aggregate data

For example:

```bash
python scripts/aggregate.py data/GrIll_1914_feb,mag_PNGdoublepage_segmentation_results.json
```

#### Notebooks

- `eda.ipynb`: replicates the exploratory analysis of the paper
- `search_*.ipynb`: template matching

### Citation

If you use this code, please cite the paper:

```bibtex
@article{Pizzagalli_Felici_2026, title={Large-scale study of text-image layout in twentieth-century periodicals – as a reaction to the absence of archival documents}, DOI={10.1017/chr.2026.10057}, journal={Computational Humanities Research}, author={Pizzagalli, Marta and Felici, Rocco}, year={2026}, pages={1–13}}
```

### Contact

- Lead contact: rocco.felici@usi.ch
- Issues and questions: please open a GitHub issue.

### Maintainers

- Rocco Felici, rocco.felici@usi.ch
- Marta Pizzagalli, marta.pizzagalli@usi.ch

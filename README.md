### PROJECT PRESENTATION
The study of illustrated magazines encounters numerous problems when it comes to early twentieth-century periodicals. The main one is the scarcity of preserved editorial archives and correspondence between publishers, writers and illustrators; documents that could record the production processes and editorial practices that guided the construction of periodicals.<br>
The core idea behind this paper is based on the observation that, if it is true that the editorial archives do not exist, much could nonetheless be inferred from the periodicals themselves. Focusing on illustrated magazines, the project aims to retrieve a meaning of these residual materials using digital tools.<br>
More specifically, the proposed approach selects the layout of pages as the main target of the investigation. A large-scale layout analysis is conducted to collect philological data that can inform about the material history of periodicals and suggest the structure of the “editorial line”. In other words, the study of periodical layouts and templates (i.e. “similar layouts”) is entrusted with the task of offering a sideways glance at the backstage of editorial practices.<br>
The selected dataset includes six early 20th-century illustrated magazines published in Italy before 1916.<br>
The layout analysis is performed using an open-source version of a pretrained segmentation model based on YOLO, which detects images, text and captions. Dimensions and positions of the identified bounding boxes are then extracted; the percentage of space occupied by images and their number within each page are computed from this data. These variables are then used to evaluate correspondences between the layout of pages, thus providing interpretability of their similarity based on a quantitative aspect.
The humanistic analysis of the results is carried out in three steps: a comparative analysis across the six periodicals, a temporal analysis of «Corriere dei piccoli», and finally an attempt of indexing the templates found in «Corriere dei piccoli». The latter step is done by performing a new template matching pipeline which builds upon the previous segmentation results.<br>
In this way, digital tools prove useful for exploring large corpora, isolating relevant examples, and guiding where close reading analysis should be directed.<br> 

### Links
- [OD sharepoint](https://usi365-my.sharepoint.com/personal/pizzam_usi_ch/_layouts/15/onedrive.aspx?CT=1764095526506&OR=OWA%2DNT%2DMail&CID=61e0ce3a%2D57fd%2D180b%2D9963%2D0092f13a5648&e=5%3A2f7d7c388f494d83adff3c7d38efb360&sharingv2=true&fromShare=true&at=9&clickParams=eyJYLUFwcE5hbWUiOiJNaWNyb3NvZnQgT3V0bG9vayBXZWIgQXBwIiwiWC1BcHBWZXJzaW9uIjoiMjAyNTExMTQwMDEuMTkiLCJPUyI6IkxpbnV4IHVuZGVmaW5lZCJ9&cidOR=Client&id=%2Fpersonal%2Fpizzam%5Fusi%5Fch%2FDocuments%2FDH%2FAPP%20ROCCO%20per%20dimensioni&FolderCTID=0x012000C74763D84F24FF449C0725411796B65E&view=0)
- [Flourish LS](https://public.flourish.studio/visualisation/27443524/)

### Corpus

PERIODICALS:  
- La donna (1906-1910, 1913-1914, 1916) > NB digitised as single pages
- La Lettura (1901-1916) > NB digitised as double pages
- Bianco, rosso e verde (1915-1916) > NB digitised as double pages
- Il corriere dei piccoli (1909-1916) > NB digitised as single pages
- La grande illustrazione (1914-1915) > NB digitised as double pages
- Lettura sportiva (1912) > NB digitised as double pages

- L'illustrazione italiana (start-1916) > BiASA (don't know how to download from there)
- L'Esposizione di Torino (1911) > Turin 1911 Project (don't know how to download from there)
- Adolescenza (start-1916) > still to be digitised
  
### TODO

@marta
- use [SAM3](https://github.com/facebookresearch/sam3) to correct wrong annotations @marta @rocco

@rocco
- ~viz annotated images on flourish~
- ~push some data on git: examples, segmentation, sets. Leave out only big files~
- ~git for models and images: [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage)~
- ~IMAGES BB NUMBER, IMAGES BB DIMENSION (area), IMAGES BB POSITION (baricentro?), IMAGES BB PERCENTAGE of space occupied within each page (so need to calcutare also the total area of the page, that could be ≠ from the total area of the digitisation, that often includes extra margins)~

### Notes
- [tool](https://pixspy.com/) to hover with cursor on images and check pixels coordinates.
Pixels have origin (0,0) in the top left corner and highest values on the bottom right corner.
- [reference](https://huggingface.co/spaces/atlury/yolo-document-layout-analysis/tree/main) YOLO model

### PLOT STRUCTURE
- pagina
    - journal name (to be extracted JournalName_Year_PageId)
    - year (to be extracted NomeGiornale_Anno)
    - absolute n. of images
    - percentage of space occupied by images

### To test YOLO model's API connection
Run the following command
```bash
python scripts/test_api.py data/examples/LetturaSportiva_1912_annoVIII-numeri24-25-26-27-28-pag0_resized.jpg
```

### To segment a corpus
Unzip the corpus in the data directory.
Run the following command:
```bash
python scripts/segmentation.py data/PeriodicName_Year_Id
```
e.g.:
```bash
python scripts/segmentation.py data/GrIll_1914_feb,mag_PNGdoublepage
```

### To aggregate data
e.g.:
```bash
python scripts/aggregate.py data/GrIll_1914_feb,mag_PNGdoublepage_segmentation_results.json 
```

### To create a parquet dataset
- Navigate to /notebook
- Change the name of the dataset to explore in the first code block
- _"play"_ all blocks

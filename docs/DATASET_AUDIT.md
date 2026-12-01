# Dataset audit (checked 2 Dec 2026)

Everything below was checked with real requests. Nothing about structure or labels is assumed.

## 1. Mus-V — `among22/multimodal-ultrasound-vascular-segmentation` (the target dataset)

| Question | Finding | How it was checked |
|---|---|---|
| Can it be downloaded? | **Not the images.** The Kaggle dataset holds a single 11 KB file, `datasets_info.xlsx`. The description says: e-mail the first author to get the data ("due to review reasons"). | Kaggle public API `datasets/list` and `datasets/view` (no login) |
| Folder structure | Not visible on Kaggle. | — |
| Image formats / sizes | Not visible on Kaggle. | — |
| Annotation format | Not visible on Kaggle. Description: "arteries and veins are labeled separately". | Kaggle description |
| Label values | Not published on Kaggle. | — |
| Video / subject ids | `datasets_info.xlsx` lists **105 videos** (ids like `202211181230_41`, i.e. timestamp_index), frames per video (5–160) and an official split: **80 train videos / 2203 frames, 25 valid videos / 911 frames**. **No subject ids** (11 volunteers in total, per description). | Downloaded and parsed the xlsx (copy in `docs/musv_datasets_info.xlsx`) |
| Artery + vein masks? | Yes, per the description, plus a 6-axis force/torque txt per frame. | Kaggle description |
| Licence / citation | CC BY-NC 4.0. Geng et al., "Force Sensing Guided Artery-Vein Segmentation via Sequential Ultrasound Images", MICCAI 2024. | Kaggle metadata |

**Third-party information (not verified by me):** a public GitHub repo (`alfredzhang98/vein_segmentation`)
links a Google-Drive copy of Mus-V and says it is laid out as
`Videos/{train,valid}/<sequence>/*.png` + `Annotations/<sequence>/*.png`, with mask values
**0 = background, 1 = vein, 2 = artery**. `veinseg.data.index_musv()` expects this layout, **prints
the raw label values it actually finds**, and cross-checks sequence names against the
official xlsx. I did not download that copy because it is a third-party redistribution; the
clean route is to request the data from the authors.

## 2. Datasets rejected after inspection

| Dataset | Why rejected |
|---|---|
| Kaggle `narendra8247/jugular-vein-dataset` (label `jugular_vein`) | I downloaded it and looked at the frames: they are **camera (visible-light) photos of the neck**, not ultrasound. Also, its train/valid/test split puts rotated copies of the same 200 source frames into all three splits (leakage). |
| ThrombUS+ (Zenodo) | Ultrasound DVT videos with thrombosis labels, **no pixel masks**. |
| TUM thyroid 3-D dataset (jugular vein label) | Could not verify a working download link in the time available. |

## 3. Runnable public stand-in — Mendeley "Common Carotid Artery Ultrasound Images"

Momot, A. (2022), Mendeley Data V1, doi:10.17632/d4xt63mgjm.1, CC BY 4.0.
Direct download: `https://data.mendeley.com/public-api/zip/d4xt63mgjm/download/1` (298 MB, no login).

| Property | Measured value |
|---|---|
| Structure | `Common Carotid Artery Ultrasound Images/US images/*.png` and `.../Expert mask images/*.png` (same filenames) |
| Count | 1100 image–mask pairs |
| Image | PNG, 749 × 709 (H × W), 3 channels that are **not** identical (colour export) → converted to greyscale |
| Mask | single channel, values exactly {0, 255}; one object per image = **carotid artery lumen** (transverse view) |
| Foreground | 2.4 % of pixels on average (range 1.6–5.4 %): strong class imbalance; no empty masks |
| Grouping | 38 recordings (filename prefix before `_slice_`), 1–90 frames each; 11 subjects per the description but **no subject ids** |
| Vein labels | **None.** The internal jugular vein is often visible but unlabelled (it is background in the mask). |

Consequence: a model trained on it is a **vessel-lumen (artery) segmenter**. It is used to prove
the pipeline end to end, never presented as vein segmentation.

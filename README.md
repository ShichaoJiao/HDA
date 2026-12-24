Hierarchical Dual-Alignment for Zero-Shot Sketch-Based 3D Shape Retrieval

This repository is the official implementation of Hierarchical Dual-Alignment for Zero-Shot Sketch-Based 3D Shape Retrieval (HDA).

Code Availability

The source code will be made publicly available in this repository upon acceptance of the paper.

Dataset Availability

The ZS-STO dataset constructed in this work is available for download:

Dataset: ZS-STO

Download Link: [Baidu Netdisk](https://pan.baidu.com/s/1Nufd-xK4Na-KKKTnXFzU2A?pwd=qwer)

Acknowledgements

ACNet: Approaching-and-Centralizing Network for Zero-Shot Sketch-Based Image Retrieval [GitHub](https://github.com/leftthomas/ACNet)

Cross-Domain Alignment for Zero-Shot Sketch-Based Image Retrieval [GitHub](https://github.com/wangxu-scu/CA)


# Constructing the ZS-STO Dataset

ZS-STO is a benchmark for zero-shot sketch-based 3D shape retrieval. It combines **ImageNet-Sketch** queries with **ModelNet40** shapes. ModelNet40 category names serve as the retrieval labels. A sketch and a shape are considered relevant when they share a target category, so a query can have multiple relevant shapes.

## Source data

- **ImageNet-Sketch** sketch files organized by WordNet synset.
- **ModelNet40** shapes with their original model IDs and train/test membership. The benchmark uses the existing 12-view rendering bundle used in our experiments. The original camera, lighting, and rendering settings were unavailable during reconstruction.

## Construction steps

1. **Map source categories.** Retain 37 ModelNet40 categories and exclude `glass_box`, `tv_stand`, and `xbox`. Use the mapping below to select one ImageNet-Sketch synset per target category. Copy the selected source sketches into folders named after the target categories, preserving the original `sketch_<index>.JPEG` filenames.
2. **Assign sketches to splits.** Use the 30 seen categories and seven held-out unseen categories listed below. For seen classes, indices 0–40 go to `sketch/train`, and indices 41–50 go to `sketch/test_SBSR`. For `night_stand`, index 40 is absent. Index 50 is absent for both `dresser` and `night_stand`. Copy the selected unseen sketches to `sketch/test_ZS_SBSR`. To reproduce the exact file selection, use the recovered source path and destination path in the [sketch manifest](metadata/sketch_provenance.csv) and restrict it to the three main splits.
3. **Assign shapes to splits.** For seen classes, preserve the source ModelNet40 train/test model-ID split and place the models in `shape/train` and `shape/test_SBSR`, respectively. For unseen classes, pool the source train and test models in `shape/test_ZS_SBSR`. Follow the [shape manifest](metadata/shape_samples.csv) for exact membership and destination paths. Each model directory contains a `view12/` subdirectory with 12 JPEG views. Each model counts as one retrieval item.
4. **Check the reconstructed splits.** Compare the files and model IDs with the manifests, then verify the counts below. Exclude any auxiliary `tsne` directory from the benchmark splits.

## Expected layout

```text
ZS_STO/
├── sketch/
│   ├── train/<category>/sketch_<index>.JPEG
│   ├── test_SBSR/<category>/sketch_<index>.JPEG
│   └── test_ZS_SBSR/<category>/sketch_<index>.JPEG
├── shape/
│   ├── train/<category>/<model_id>/view12/
│   ├── test_SBSR/<category>/<model_id>/view12/
│   └── test_ZS_SBSR/<category>/<model_id>/view12/
└── metadata/
```

| Split | Categories | Sketch files | 3D models | Rendered views |
| --- | ---: | ---: | ---: | ---: |
| Seen training (`train`) | 30 | 1,229 | 7,627 | 91,524 |
| Seen testing (`test_SBSR`) | 30 | 298 | 1,868 | 22,416 |
| Unseen testing (`test_ZS_SBSR`) | 7 | 354 | 2,055 | 24,660 |
| **Total** | **37 distinct** | **1,881** | **11,550** | **138,600** |

## Category mapping

The mapping includes direct semantic matches (e.g., `desk`), finer-grained source categories (e.g., `airliner` → `airplane`), and morphological or semantic proxies (e.g., `folding chair` → `stool`). Proxy mappings provide approximate category-level relevance and may introduce differences in appearance or meaning across the two modalities.

<details>
<summary>View all 37 mappings and sketch counts</summary>

| ModelNet40 category | Role | ImageNet-Sketch synset | Source category | Train | Seen test | Unseen test |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `airplane` | Seen | `n02690373` | airliner | 41 | 10 | 0 |
| `bathtub` | Seen | `n02808440` | bathtub | 41 | 10 | 0 |
| `bed` | Seen | `n03388549` | four-poster | 41 | 10 | 0 |
| `bench` | Seen | `n03891251` | park bench | 41 | 10 | 0 |
| `bookshelf` | Seen | `n02870880` | bookcase | 41 | 10 | 0 |
| `bottle` | Seen | `n03983396` | pop bottle | 41 | 10 | 0 |
| `bowl` | Seen | `n04263257` | soup bowl | 41 | 10 | 0 |
| `car` | Seen | `n02814533` | beach wagon | 41 | 10 | 0 |
| `chair` | Seen | `n02791124` | barber chair | 41 | 10 | 0 |
| `cone` | Seen | `n07614500` | ice cream | 41 | 10 | 0 |
| `cup` | Seen | `n07930864` | cup | 41 | 10 | 0 |
| `curtain` | Seen | `n04209239` | shower curtain | 41 | 10 | 0 |
| `desk` | Seen | `n03179701` | desk | 41 | 10 | 0 |
| `door` | Seen | `n04239074` | sliding door | 41 | 10 | 0 |
| `dresser` | Seen | `n03018349` | china cabinet | 41 | 9 | 0 |
| `flower_pot` | Seen | `n03991062` | pot | 41 | 10 | 0 |
| `guitar` | Seen | `n02676566` | acoustic guitar | 41 | 10 | 0 |
| `keyboard` | Seen | `n03085013` | computer keyboard | 41 | 10 | 0 |
| `lamp` | Seen | `n03637318` | lampshade | 41 | 10 | 0 |
| `laptop` | Seen | `n03642806` | laptop | 41 | 10 | 0 |
| `mantel` | Seen | `n03347037` | fire screen | 41 | 10 | 0 |
| `monitor` | Seen | `n03782006` | monitor | 41 | 10 | 0 |
| `night_stand` | Seen | `n03016953` | chiffonier | 40 | 9 | 0 |
| `person` | Seen | `n03763968` | military uniform | 41 | 10 | 0 |
| `piano` | Seen | `n03452741` | grand piano | 41 | 10 | 0 |
| `plant` | Seen | `n12620546` | hip | 41 | 10 | 0 |
| `radio` | Seen | `n04041544` | radio | 41 | 10 | 0 |
| `range_hood` | Seen | `n04330267` | stove | 41 | 10 | 0 |
| `sink` | Seen | `n04553703` | washbasin | 41 | 10 | 0 |
| `sofa` | Seen | `n04344873` | studio couch | 41 | 10 | 0 |
| `stairs` | Unseen | `n02788148` | bannister | 0 | 0 | 51 |
| `stool` | Unseen | `n03376595` | folding chair | 0 | 0 | 50 |
| `table` | Unseen | `n03201208` | dining table | 0 | 0 | 50 |
| `tent` | Unseen | `n03792972` | mountain tent | 0 | 0 | 51 |
| `toilet` | Unseen | `n04447861` | toilet seat | 0 | 0 | 51 |
| `vase` | Unseen | `n04522168` | vase | 0 | 0 | 50 |
| `wardrobe` | Unseen | `n04550184` | wardrobe | 0 | 0 | 51 |

</details>

## Manifests and audit notes

- [Category mapping (CSV)](metadata/class_mapping.csv) lists the source synset and sketch counts by target category and split.
- [Sketch manifest (CSV)](metadata/sketch_provenance.csv) lists destination paths, recovered source paths, split identifiers, and SHA-256 hashes. [Shape manifest (CSV)](metadata/shape_samples.csv) lists model IDs, split identifiers, destination paths, and view counts.
- The main seen and unseen splits have disjoint target categories, source synsets, and exact sketch contents. The seen training and test sets share 20 groups of byte-identical sketches. The counts above refer to files. See the [duplicate report](metadata/duplicate_sketches.csv) and [audit summary](metadata/audit_summary.json).
- The main `stool` split uses all 50 sketches from `n03376595` (*folding chair*). The legacy auxiliary `sketch/tsne/stool` uses a different synset and is excluded from these counts.
- The procedure reconstructs the verified dataset from the existing files and manifests. The original construction script and any historical manual filtering criteria were unavailable. Source artwork and models remain subject to their respective terms.

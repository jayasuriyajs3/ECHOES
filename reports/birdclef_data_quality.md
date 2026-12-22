# BirdCLEF 2024 Metadata Quality Report

## 1. Dataset Overview
- **Source file:** `D:\ooty hacks\datasets\metadata\train_metadata.csv`
- **Total recordings:** 24,459
- **Unique primary species:** 182
- **Unique recording authors:** 1,937
- **Recordings containing secondary labels:** 1,892
- **Secondary-only codes absent from `primary_label`:** ['asfblu1', 'bltmun1', 'indwhe1', 'lotshr1', 'magrob', 'orhthr1']

## 2. Class Imbalance & Species Sufficiency
- **Min / Median / Mean / Max primary recordings:** 5 / 60.5 / 134.39 / 500
- **Imbalance ratio (max / min):** 100.0
- **Gini coefficient:** 0.5728
- **Species with >= 100 primary recordings:** 74
- **Species with >= 50 primary recordings:** 101
- **Species with < 20 primary recordings:** 26

## 3. Missing Values & Duplicates
- **Exact duplicate rows:** 0
- **Duplicate filenames:** 0
- **Duplicate URLs:** 1

| Column | Missing Count | Missing % |
|---|---:|---:|
| `primary_label` | 0 | 0.000% |
| `secondary_labels` | 0 | 0.000% |
| `type` | 0 | 0.000% |
| `latitude` | 378 | 1.545% |
| `longitude` | 378 | 1.545% |
| `scientific_name` | 0 | 0.000% |
| `common_name` | 0 | 0.000% |
| `author` | 0 | 0.000% |
| `license` | 0 | 0.000% |
| `rating` | 0 | 0.000% |
| `url` | 0 | 0.000% |
| `filename` | 0 | 0.000% |

## 4. Geographical Coverage (Bounding-Box Estimates)
- **Recordings with coordinates:** 24,081 (missing: 378)
- **India bounding box:** 4,798
- **Western Ghats bounding box:** 2,522
- **Nilgiris bounding box:** 185

## 5. Rating (Quality) Distribution
| Rating | Recording Count |
|---|---:|
| 0.0 | 603 |
| 0.5 | 41 |
| 1.0 | 250 |
| 1.5 | 233 |
| 2.0 | 797 |
| 2.5 | 1,029 |
| 3.0 | 3,177 |
| 3.5 | 2,480 |
| 4.0 | 7,169 |
| 4.5 | 2,131 |
| 5.0 | 6,549 |

## 6. Recording Licence Distribution
| Licence | Recording Count |
|---|---:|
| Creative Commons Attribution-NonCommercial-ShareAlike 4.0 | 22,344 |
| Creative Commons Attribution-NonCommercial-ShareAlike 3.0 | 1,886 |
| Creative Commons Attribution-ShareAlike 4.0 | 198 |
| Creative Commons Attribution-ShareAlike 3.0 | 31 |

## 7. Top 20 Species by Primary Recording Count
| Primary Label | Common Name | Scientific Name | Primary | Secondary-Only | Authors | India BBox | WG BBox |
|---|---|---|---:|---:|---:|---:|---:|
| `commoo3` | Eurasian Moorhen | *Gallinula chloropus* | 500 | 25 | 232 | 3 | 0 |
| `litgre1` | Little Grebe | *Tachybaptus ruficollis* | 500 | 16 | 232 | 8 | 1 |
| `eurcoo` | Eurasian Coot | *Fulica atra* | 500 | 48 | 222 | 3 | 0 |
| `lirplo` | Little Ringed Plover | *Charadrius dubius* | 500 | 7 | 221 | 2 | 1 |
| `bcnher` | Black-crowned Night-Heron | *Nycticorax nycticorax* | 500 | 7 | 220 | 4 | 1 |
| `blrwar1` | Blyth's Reed Warbler | *Acrocephalus dumetorum* | 500 | 9 | 215 | 14 | 7 |
| `grnsan` | Green Sandpiper | *Tringa ochropus* | 500 | 8 | 215 | 5 | 2 |
| `comgre` | Common Greenshank | *Tringa nebularia* | 500 | 30 | 205 | 1 | 0 |
| `graher1` | Gray Heron | *Ardea cinerea* | 500 | 29 | 199 | 2 | 0 |
| `grewar3` | Greenish Warbler | *Phylloscopus trochiloides* | 500 | 25 | 199 | 69 | 20 |
| `comros` | Common Rosefinch | *Carpodacus erythrinus* | 500 | 12 | 189 | 5 | 1 |
| `comsan` | Common Sandpiper | *Actitis hypoleucos* | 500 | 28 | 186 | 2 | 2 |
| `barswa` | Barn Swallow | *Hirundo rustica* | 500 | 54 | 185 | 2 | 0 |
| `grywag` | Gray Wagtail | *Motacilla cinerea* | 500 | 9 | 181 | 3 | 2 |
| `hoopoe` | Eurasian Hoopoe | *Upupa epops* | 500 | 15 | 179 | 7 | 2 |
| `zitcis1` | Zitting Cisticola | *Cisticola juncidis* | 500 | 38 | 179 | 19 | 5 |
| `eucdov` | Eurasian Collared-Dove | *Streptopelia decaocto* | 500 | 105 | 175 | 7 | 2 |
| `woosan` | Wood Sandpiper | *Tringa glareola* | 500 | 41 | 171 | 8 | 3 |
| `bkwsti` | Black-winged Stilt | *Himantopus himantopus* | 500 | 39 | 168 | 24 | 12 |
| `comkin1` | Common Kingfisher | *Alcedo atthis* | 500 | 16 | 164 | 12 | 2 |

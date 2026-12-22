# ECHOES Phase 2 Species Selection Report

## 1. Transparent Scoring Methodology
Each candidate species is scored on a 0–100 composite index from verified metadata only:
- **Audio availability (25 pts):** Primary BirdCLEF 2024 recordings (`target = 120`).
- **Image availability (20 pts):** iNaturalist Research-Grade eligible CC-licensed photos globally (`60%`, `target = 200`) and in India (`40%`, `target = 100`).
- **Recording quality (15 pts):** Share of recordings rated `>= 3.5` plus mean rating.
- **Contributor diversity (15 pts):** Unique BirdCLEF recording authors (`target = 45`).
- **Regional relevance (15 pts):** Western Ghats & India audio recordings plus Western Ghats eligible photos.
- **Ecological metadata completeness (10 pts):** Share of recordings with coordinates plus Western Ghats photo coverage.

Selection constraints enforce multi-order diversity, sibling/confusable species pairs (avoiding trivially easy classes), and an unfamiliar split combining both **same-family lookalikes/soundalikes** and **taxonomically distinct** species.

## 2. Selected Known Species (10)
| Code | Common Name | Scientific Name | Family | Primary Audio | Authors | WG Audio | Eligible Photos (iNat) | India Photos | WG Photos | Score |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `blhori1` | Black-hooded Oriole | *Oriolus xanthornus* | Oriolidae (Old World Orioles) | 141 | 64 | 50 | 2,671 | 1,604 | 772 | 98.66 |
| `ruftre2` | Rufous Treepie | *Dendrocitta vagabunda* | Corvidae (Crows, Jays, and Magpies) | 127 | 66 | 42 | 3,900 | 3,558 | 1,414 | 97.34 |
| `houcro1` | House Crow | *Corvus splendens* | Corvidae (Crows, Jays, and Magpies) | 139 | 67 | 37 | 15,168 | 6,779 | 3,550 | 94.91 |
| `bladro1` | Black Drongo | *Dicrurus macrocercus* | Dicruridae (Drongos) | 125 | 68 | 34 | 15,873 | 7,013 | 3,926 | 94.62 |
| `gybpri1` | Gray-breasted Prinia | *Prinia hodgsonii* | Cisticolidae (Cisticolas and Allies) | 115 | 46 | 33 | 1,293 | 983 | 564 | 94.55 |
| `tibfly3` | Tickell's Blue Flycatcher | *Cyornis tickelliae* | Muscicapidae (Old World Flycatchers) | 104 | 48 | 38 | 2,175 | 1,953 | 1,571 | 94.34 |
| `asikoe2` | Asian Koel | *Eudynamys scolopaceus* | Cuculidae (Cuckoos) | 275 | 148 | 59 | 9,184 | 3,554 | 2,124 | 94.21 |
| `comior1` | Common Iora | *Aegithina tiphia* | Aegithinidae (Ioras) | 219 | 85 | 42 | 4,801 | 1,726 | 1,145 | 93.3 |
| `putbab1` | Puff-throated Babbler | *Pellorneum ruficeps* | Pellorneidae (Ground Babblers and Allies) | 224 | 90 | 52 | 1,305 | 694 | 410 | 93.28 |
| `whtkin2` | White-throated Kingfisher | *Halcyon smyrnensis* | Alcedinidae (Kingfishers) | 185 | 97 | 36 | 18,850 | 8,612 | 4,754 | 93.2 |

## 3. Selected Held-Out Unfamiliar Species (4)
| Code | Common Name | Scientific Name | Relation to Known Set | Primary Audio | Authors | WG Audio | Eligible Photos (iNat) | WG Photos | Score |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `ashpri1` | Ashy Prinia | *Prinia socialis* | UNFAMILIAR (similar_to_known_family) | 96 | 45 | 45 | 3,948 | 2,676 | 92.86 |
| `whcbar1` | White-cheeked Barbet | *Psilopogon viridis* | UNFAMILIAR (taxonomically_distinct) | 56 | 34 | 55 | 1,886 | 1,868 | 83.16 |
| `grejun2` | Gray Junglefowl | *Gallus sonneratii* | UNFAMILIAR (taxonomically_distinct) | 51 | 27 | 49 | 550 | 474 | 79.78 |
| `mawthr1` | Malabar Whistling-Thrush | *Myophonus horsfieldii* | UNFAMILIAR (similar_to_known_family) | 46 | 26 | 43 | 399 | 386 | 78.65 |

## 4. Reserve & Rejected / Unverified Initial Candidates
| Code | Common Name | Status | Primary Audio | Eligible Photos | Reason |
|---|---|---|---:|---:|---|
| `comtai1` | Common Tailorbird | `CANDIDATE_RESERVE` | 302 | 7,767 | Strong verified backup candidate (audio=302, photos=7,767, wg_audio=49, score=93.1). |
| `rewbul` | Red-whiskered Bulbul | `CANDIDATE_RESERVE` | 189 | 18,950 | Strong verified backup candidate (audio=189, photos=18,950, wg_audio=36, score=92.78). |
| `rewlap1` | Red-wattled Lapwing | `CANDIDATE_RESERVE` | 135 | 12,519 | Strong verified backup candidate (audio=135, photos=12,519, wg_audio=28, score=91.99). |
| `grtdro1` | Greater Racket-tailed Drongo | `CANDIDATE_RESERVE` | 278 | 5,684 | Strong verified backup candidate (audio=278, photos=5,684, wg_audio=36, score=91.37). |
| `brnhao1` | Brown Boobook | `CANDIDATE_RESERVE` | 122 | 906 | Strong verified backup candidate (audio=122, photos=906, wg_audio=29, score=90.86). |
| `grnwar1` | Green Warbler | `CANDIDATE_RESERVE` | 142 | 397 | Strong verified backup candidate (audio=142, photos=397, wg_audio=36, score=90.8). |
| `stbkin1` | Stork-billed Kingfisher | `CANDIDATE_RESERVE` | 122 | 3,468 | Strong verified backup candidate (audio=122, photos=3,468, wg_audio=22, score=90.64). |
| `grecou1` | Greater Coucal | `CANDIDATE_RESERVE` | 163 | 6,842 | Strong verified backup candidate (audio=163, photos=6,842, wg_audio=35, score=90.57). |
| `copbar1` | Coppersmith Barbet | `CANDIDATE_RESERVE` | 124 | 6,606 | Strong verified backup candidate (audio=124, photos=6,606, wg_audio=23, score=89.56). |
| `revbul` | Red-vented Bulbul | `CANDIDATE_RESERVE` | 101 | 15,693 | Strong verified backup candidate (audio=101, photos=15,693, wg_audio=21, score=88.65). |
| `labcro1` | Large-billed Crow | `REJECTED_LOW_WG_REPRESENTATION` | 235 | 16,963 | Lower Western Ghats regional concentration (wg_audio=9, wg_photos=1646) than selected species. |
| `yebbul3` | Yellow-browed Bulbul | `REJECTED_LOW_AUDIO_SUPPORT` | 30 | 978 | Insufficient independent audio for reliable splits (primary=30, authors=19). |
| `nilfly2` | Nilgiri Flycatcher | `REJECTED_LOW_AUDIO_SUPPORT` | 8 | 220 | Insufficient independent audio for reliable splits (primary=8, authors=5). |
| `crfbar1` | Malabar Barbet | `REJECTED_LOW_AUDIO_SUPPORT` | 13 | 212 | Insufficient independent audio for reliable splits (primary=13, authors=9). |
| `magrob` | Oriental Magpie-Robin | `REJECTED_NO_PRIMARY_AUDIO` | 0 | 30,449 | 0 primary BirdCLEF recordings (secondary_only=15); unsuitable for supervised training. |
| `nillau1` | Nilgiri Laughingthrush | `REJECTED_NO_PRIMARY_AUDIO` | 0 | 51 | 0 primary BirdCLEF recordings (secondary_only=0); unsuitable for supervised training. |

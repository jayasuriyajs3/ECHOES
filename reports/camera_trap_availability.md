# Camera-Trap Dataset Availability Report (Phase 2)

**Requirement Basis:** [PS2_1.pdf](file:///d:/ooty%20hacks/references/PS2_1.pdf) explicitly specifies camera-trap imagery, multiple animal observations, and handling low-quality, blurred, and partially obstructed frames.

## 1. Investigation Summary

1. **LILA BC (`https://lila.science/datasets`)**:
   - Directly inspected the public LILA BC datasets index (`HTTP 200`).
   - **Indian / Western Ghats Coverage:** **0 datasets** on LILA BC specifically originate from India or contain the selected Western Ghats / Nilgiris target bird species.
2. **Indian & Western Ghats Camera-Trap Repositories**:
   - **Wildlife Insights (`https://www.wildlifeinsights.org`)**: Hosts regional camera-trap deployments filterable by India, providing structured deployment/image tables (`projects.csv`, `cameras.csv`, `deployments.csv`, `images.csv`) for public projects, while sensitive species coordinates and raw imagery for protected Indian reserves are frequently restricted.
   - **Dryad (`https://datadryad.org`) / Academic Repositories (NCF India, WII)**: Primarily release encounter-history / capture-recapture matrices for large mammals (tigers, leopards, ungulates) rather than open bulk species-annotated bird camera-trap image archives.
   - **GBIF (`https://www.gbif.org`)**: Contains `MachineObservation` / camera-trap records filterable by Western Ghats coordinates, though largely focused on mammals or unboxed full frames without empty-frame / MegaDetector bounding-box benchmarks.

## 2. Candidate Supplementary Datasets on LILA BC

| Dataset | Source URL | Bird Observations | Species Labels | Multi-Animal | Empty Frames | Bounding Boxes | Low-Light / Occlusion | Size | Licence | Selective Download |
|---|---|---|---|---|---|---|---|---|---|---|
| **Caltech Camera Traps (CCT / CCT20)** | https://lila.science/datasets/caltech-camera-traps | Includes `bird` category (coarse, US SW fauna) | 21 categories (+ empty) | Yes (sequence/frame) | ~70% of 243,100 images | ~66,000 bboxes (35 MB JSON) + MegaDetector | Yes (night IR, motion blur, vegetation) | 105 GB full / **6 GB CCT20** (`<=1024px`) | CDLA-Permissive | **Yes** (GCP/AWS/Azure folder + COCO JSON first) |
| **ENA24-detection** | https://lila.science/datasets/ena24detection | Yes (e.g., American Crow, Wild Turkey, Eastern US) | 23 classes | Yes | Humans removed; bboxes on animal frames | Yes, on all ~10,000 images (3.6 MB JSON) | Yes (day/night wildlife traps) | **3.6 GB** | CDLA-Permissive | **Yes** (GCP/AWS/Azure folder + COCO JSON) |
| **WCS Camera Traps** | https://lila.science/datasets/wcscameratraps | High bird diversity globally across 12 countries | ~675 species (1.4M images) | Yes (`animals/0011/0009.jpg` etc.) | ~50% empty | ~375,000 bboxes on ~300,000 images | Yes (dense forest, IR, partial occlusion) | Multi-hundred GB full | CDLA-Permissive | **Yes** (direct HTTP URLs per image from COCO JSON) |
| **NACTI** | https://lila.science/datasets/nacti | Yes (bboxes mostly vehicles & birds) | 28 categories (3.7M images) | Limited | ~12% empty | 8,892 bbox images | Yes | Very large full | CDLA-Permissive | **Yes** (AWS/GCP/Azure per-folder) |
| **Big Bird (UAV/Drone)** | https://lila.science/datasets/big-bird/ | 102 bird species (49,990 annotations) | Species-level (non-Indian coastal/waterbirds) | Yes (dense flocks) | 3,209 / 4,284 empty | 41,337 bboxes + 8,653 polygons | Drone-angle small birds (not ground camera traps) | Not listed on summary | UQ Permitted Re-Use w/ Ack. | **Yes** (cloud buckets) |

## 3. Recommended Strategy & Scientific Validity Guardrail

- **Recommended Supplementary Camera-Trap Set:**
  1. **Primary lightweight option:** **ENA24-detection** (`3.6 GB` full, `2.9–3.6 MB` COCO JSON) OR a **selective ~500–1,000 image subset from Caltech Camera Traps / WCS Camera Traps** downloaded via direct HTTP/S3 URLs after inspecting the lightweight COCO bounding-box JSON files (`35 MB` for CCT, `wcs_20220205_bboxes_with_classes.zip` for WCS).
  2. **Estimated selective download size for Phase 3:** **~300 MB – 1.5 GB** (JSON metadata + selective empty, night/low-light, occluded, and multi-animal frames), avoiding 105 GB+ bulk downloads.
- **What this dataset validates:**
  - Animal vs. empty-frame rejection (`NOISE` / empty trigger filtering)
  - Multi-animal bounding-box / count detection
  - Robustness under night-IR, motion blur, and foliage occlusion
- **Explicit Guardrail:** Unrelated North American or global camera-trap species in Caltech/ENA24/WCS **must NOT be claimed to validate Indian Western Ghats bird species classification**. Species-level visual classification is evaluated on verified iNaturalist/real Indian bird photographs (plus synthetic occlusion/blur/low-light degradations applied to held-out test images as stress tests).

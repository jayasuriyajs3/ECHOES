# ECHOES Phase 3D — Leakage Prevention & Duplicate Investigation Report

**Generated:** 2026-12-22T09:58:02.772875+00:00

## 1. Duplicate Detection Summary
- **Duplicate pairs detected across 5,869 media files:** 19
- **Audio files with unresolved primary-label conflict:** 2
- **BirdCLEF recordings quarantined for unfamiliar secondary species:** 5 (plus 3 not yet downloaded out of 8 total in manifest)

## 2. Investigation of XC503389 Conflicting Primary Labels
Both recordings reference Xeno-canto ID `XC503389` (author `Björn Söderlund`, coordinates `(1.314, 103.8152)`):
- `aud_comior1_XC503389` (`datasets/raw/audio/known/comior1/XC503389.ogg`): primary=`comior1`, duration=`20.112s`, rms=`0.053505`, sha256=`1498261431fe33eb...`, duplicate_group=`dup_aud_comior1_XC503389`, conflict=`PRIMARY_LABEL_CONFLICT:SOURCE_ID_DUPLICATE:comior1_vs_whtkin2`
- `aud_whtkin2_XC503389` (`datasets/raw/audio/known/whtkin2/XC503389.ogg`): primary=`whtkin2`, duration=`20.112s`, rms=`0.05351`, sha256=`23a8522af5699c15...`, duplicate_group=`dup_aud_comior1_XC503389`, conflict=`PRIMARY_LABEL_CONFLICT:SOURCE_ID_DUPLICATE:comior1_vs_whtkin2`
- **Diagnosis:** Re-encoded / distinct file checksums from the exact same Xeno-canto field recording uploaded under two primary species labels (`comior1` vs `whtkin2`) with near-identical duration (`20.112s`) and RMS (`~0.0535`).
- **Action Taken:** Both `aud_comior1_XC503389` and `aud_whtkin2_XC503389` are linked under a shared `duplicate_group_id` and placed into `datasets/splits/quarantine.csv` (`split_status=QUARANTINE`, `training_eligible=False`, `evaluation_eligible=False`) so neither enters clean single-label training or evaluation.

## 3. Secondary-Label Unfamiliar Overlap Quarantine
All downloaded BirdCLEF known-species clips whose `secondary_labels` include any held-out unfamiliar species (`ashpri1`, `grejun2`, `mawthr1`, `whcbar1`) remain quarantined in `datasets/splits/quarantine.csv` and excluded from `audio_train.csv`, `audio_validation.csv`, and `audio_test.csv`.

## 4. Duplicate Pair Summary
- `aud_comior1_XC503389` <-> `aud_whtkin2_XC503389` [SOURCE_ID_DUPLICATE] (key=XC503389, same_species=False)
- `aud_blhori1_XC417133` <-> `aud_blhori1_XC417215` [AUDIO_FINGERPRINT_NEAR_DUPLICATE] (dur=10.292s,cos=1.00001,wave_corr=0.99973, same_species=True)
- `aud_whtkin2_XC157981` <-> `aud_whtkin2_XC197737` [AUDIO_FINGERPRINT_NEAR_DUPLICATE] (dur=15.312s,cos=1.00000,wave_corr=0.99950, same_species=True)
- `aud_houcro1_XC683047` <-> `aud_houcro1_XC744704` [AUDIO_FINGERPRINT_NEAR_DUPLICATE] (dur=20.784s,cos=1.00000,wave_corr=0.99077, same_species=True)
- `aud_blhori1_XC537503` <-> `aud_blhori1_XC743616` [AUDIO_FINGERPRINT_NEAR_DUPLICATE] (dur=21.024s,cos=1.00000,wave_corr=0.99864, same_species=True)
- `aud_whtkin2_XC540087` <-> `aud_whtkin2_XC540094` [AUDIO_FINGERPRINT_NEAR_DUPLICATE] (dur=21.786s,cos=0.99994,wave_corr=0.95482, same_species=True)
- `aud_whtkin2_XC430256` <-> `aud_whtkin2_XC430267` [AUDIO_FINGERPRINT_NEAR_DUPLICATE] (dur=39.131s,cos=0.99999,wave_corr=0.99903, same_species=True)
- `aud_mawthr1_XC455211` <-> `aud_mawthr1_XC455222` [AUDIO_FINGERPRINT_NEAR_DUPLICATE] (dur=104.098s,cos=1.00000,wave_corr=0.99730, same_species=True)
- `cam_5858bfbd-23d2-11e8-a6a3-ec086b02610b` <-> `cam_585a62f1-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=4, same_species=False)
- `cam_585c048b-23d2-11e8-a6a3-ec086b02610b` <-> `cam_5871850c-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=2, same_species=False)
- `cam_59641d59-23d2-11e8-a6a3-ec086b02610b` <-> `cam_59a7bd99-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=2, same_species=False)
- `cam_59641d6a-23d2-11e8-a6a3-ec086b02610b` <-> `cam_596bd78d-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=2, same_species=False)
- `cam_59641e94-23d2-11e8-a6a3-ec086b02610b` <-> `cam_59641ef5-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=4, same_species=False)
- `cam_59641e94-23d2-11e8-a6a3-ec086b02610b` <-> `cam_59673545-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=4, same_species=False)
- `cam_59641ef5-23d2-11e8-a6a3-ec086b02610b` <-> `cam_59673545-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=4, same_species=False)
- `cam_59642034-23d2-11e8-a6a3-ec086b02610b` <-> `cam_5968c313-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=2, same_species=False)
- `cam_5968c11e-23d2-11e8-a6a3-ec086b02610b` <-> `cam_597b47cd-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=4, same_species=False)
- `cam_5968c1c5-23d2-11e8-a6a3-ec086b02610b` <-> `cam_596a4e87-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=2, same_species=False)
- `cam_59817bbe-23d2-11e8-a6a3-ec086b02610b` <-> `cam_59a49afc-23d2-11e8-a6a3-ec086b02610b` [IMAGE_PHASH_NEAR_DUPLICATE] (phash_hamming=4, same_species=False)
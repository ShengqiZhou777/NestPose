# NestPose v1.0.0 research archive

The tables use current module names and retain the numerical results from research archive revision `23e7800d699a6b11ca1a9b59b601369fdd2d42f3`. The Pre-Euler Containment Gate appears as Containment Gate in the tables. The release reproduces the workflow on supplied data. Exact historical table replay additionally requires the original data, folds, checkpoint weights and outside baseline implementations. Release checks used generated CPU data and public foundation checkpoints.

### Diatom development and out-of-fold validation

The 119-field cohort includes the development fold and fields with model-assisted labels. The confirmatory Folds 2–4 contribute 90 fields, of which 37 are pure manual. The OOF tables average AP and PQ across fields and pool counts for recall and hierarchy metrics.

#### Original four-fold OOF · 119 fields (Stage 5)

| Method | Cell AP50 / AP75 / AP90 | Cell PQ / R50 | Chloroplast AP50 / AP75 / AP90 | Chloroplast PQ / R50 | Pairing F1 | Leakage | Strict TP / FP | Strict P / R / F1 |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| CPDINO diatom backbone | 0.9291 / 0.7332 / 0.5448 | 0.8616 / 0.9474 | 0.9054 / 0.7189 / 0.5685 | 0.8503 / 0.9418 | 0.9161 | 0.0169 | 476 / 516 | 0.4798 / 0.4242 / 0.4503 |
| Cellpose-SAM v2 | 0.9233 / 0.7108 / 0.4585 | 0.8432 / 0.9464 | 0.9003 / 0.7019 / 0.5357 | 0.8393 / 0.9371 | 0.9084 | 0.0138 | 454 / 549 | 0.4526 / 0.4046 / 0.4273 |
| Semi-supervised cooldown | 0.9305 / 0.7304 / 0.5397 | 0.8611 / 0.9528 | 0.9044 / 0.7129 / 0.5660 | 0.8485 / 0.9431 | 0.9146 | 0.0136 | 501 / 543 | 0.4799 / 0.4465 / 0.4626 |
| Linear fusion | 0.9308 / 0.7306 / 0.5296 | 0.8598 / 0.9489 | 0.9060 / 0.7178 / 0.5725 | 0.8512 / 0.9424 | 0.9170 | 0.0156 | 482 / 509 | 0.4864 / 0.4296 / 0.4562 |

#### NFR full, safe and gate · 119 fields (Stage 8.1)

| Method | Cell AP50 | Cell AP75 | Cell AP90 | Cell PQ | Cell R50 | Chloro AP50 | Chloro AP75 | Chloro AP90 | Chloro PQ | Chloro R50 | Pairing F1 | Leakage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv3 | 0.9291 | 0.7332 | 0.5448 | 0.8615 | 0.9474 | 0.9054 | 0.7189 | 0.5685 | 0.8503 | 0.9418 | 0.9161 | 1.69% |
| Cellpose-SAM v2 | 0.9233 | 0.7108 | 0.4585 | 0.8432 | 0.9464 | 0.9003 | 0.7019 | 0.5357 | 0.8393 | 0.9371 | 0.9084 | 1.38% |
| Linear fusion (v1) | 0.9309 | 0.7306 | 0.5296 | 0.8598 | 0.9489 | 0.9060 | 0.7177 | 0.5725 | 0.8512 | 0.9424 | 0.9170 | 1.56% |
| NFR-Gate (v1) | 0.9273 | 0.7300 | 0.5401 | 0.8600 | 0.9471 | 0.9063 | 0.7174 | 0.5602 | 0.8493 | 0.9426 | 0.9164 | 1.87% |
| NFR-Full (v1) | 0.9317 | 0.7307 | 0.5410 | 0.8620 | 0.9498 | 0.9067 | 0.7171 | 0.5623 | 0.8494 | 0.9424 | 0.9180 | 1.67% |
| NFR-Safe + Containment Gate | 0.9318 | 0.7303 | 0.5402 | 0.8617 | 0.9499 | 0.9061 | 0.7180 | 0.5729 | 0.8515 | 0.9422 | 0.9177 | 1.61% |
| NFR-Full + Containment Gate | 0.9317 | 0.7307 | 0.5410 | 0.8620 | 0.9498 | 0.9067 | 0.7171 | 0.5623 | 0.8494 | 0.9424 | 0.9180 | 1.67% |

#### Weighted fusion · 119 fields (Stage 8.2)

| Method | Cell AP50 | Cell AP75 | Cell AP90 | Cell PQ | Cell R50 | Chloroplast AP50 | Chloroplast AP75 | Chloroplast AP90 | Chloroplast PQ | Chloroplast R50 | Pair F1 | Child leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.9291 | 0.7332 | 0.5448 | 0.8616 | 0.9474 | 0.9054 | 0.7189 | 0.5685 | 0.8503 | 0.9418 | 0.9161 | 1.69% |
| Cellpose-SAM v2 | 0.9233 | 0.7108 | 0.4585 | 0.8432 | 0.9464 | 0.9003 | 0.7019 | 0.5357 | 0.8393 | 0.9371 | 0.9084 | 1.38% |
| Linear fusion | 0.9308 | 0.7306 | 0.5296 | 0.8598 | 0.9489 | 0.9060 | 0.7178 | 0.5725 | 0.8512 | 0.9424 | 0.9170 | 1.56% |
| Weighted fusion (matched) | 0.9301 | 0.7303 | 0.5296 | 0.8594 | 0.9483 | 0.9055 | 0.7175 | 0.5719 | 0.8509 | 0.9423 | 0.9167 | 1.59% |
| Weighted fusion (calibrated, γ=0) | 0.9316 | 0.7327 | 0.5407 | 0.8619 | 0.9500 | 0.9057 | 0.7160 | 0.5702 | 0.8502 | 0.9418 | 0.9169 | 1.52% |
| Weighted fusion + Containment Gate | 0.9316 | 0.7327 | 0.5407 | 0.8619 | 0.9500 | 0.9057 | 0.7160 | 0.5702 | 0.8502 | 0.9418 | 0.9169 | 1.52% |
| NFR-Full (Stage 8) | 0.9317 | 0.7307 | 0.5410 | 0.8620 | 0.9498 | 0.9067 | 0.7171 | 0.5623 | 0.8494 | 0.9424 | 0.9180 | 1.67% |
| NFR-Safe + Containment Gate (Stage 8.1) | 0.9318 | 0.7303 | 0.5402 | 0.8617 | 0.9499 | 0.9061 | 0.7180 | 0.5729 | 0.8515 | 0.9422 | 0.9177 | 1.61% |

<details><summary>Weighted fusion confirmatory and pure-manual strata</summary>

##### Folds 2–4 · 90 fields

| Method | Cell AP50 | Cell AP75 | Cell AP90 | Cell PQ | Cell R50 | Chloroplast AP50 | Chloroplast AP75 | Chloroplast AP90 | Chloroplast PQ | Chloroplast R50 | Pair F1 | Child leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.9269 | 0.7213 | 0.5397 | 0.8590 | 0.9465 | 0.9051 | 0.7101 | 0.5590 | 0.8469 | 0.9417 | 0.9151 | 1.46% |
| Cellpose-SAM v2 | 0.9205 | 0.6997 | 0.4497 | 0.8394 | 0.9429 | 0.9005 | 0.6936 | 0.5304 | 0.8366 | 0.9370 | 0.9071 | 1.46% |
| Linear fusion | 0.9288 | 0.7185 | 0.5221 | 0.8570 | 0.9474 | 0.9060 | 0.7086 | 0.5627 | 0.8478 | 0.9422 | 0.9160 | 1.44% |
| Weighted fusion (matched) | 0.9278 | 0.7186 | 0.5223 | 0.8565 | 0.9467 | 0.9051 | 0.7083 | 0.5620 | 0.8473 | 0.9419 | 0.9156 | 1.44% |
| Weighted fusion (calibrated, γ=0) | 0.9299 | 0.7208 | 0.5353 | 0.8596 | 0.9492 | 0.9055 | 0.7063 | 0.5613 | 0.8467 | 0.9417 | 0.9159 | 1.32% |
| Weighted fusion + Containment Gate | 0.9299 | 0.7208 | 0.5353 | 0.8596 | 0.9492 | 0.9055 | 0.7063 | 0.5613 | 0.8467 | 0.9417 | 0.9159 | 1.32% |
| NFR-Full (Stage 8) | 0.9298 | 0.7185 | 0.5361 | 0.8595 | 0.9488 | 0.9059 | 0.7081 | 0.5667 | 0.8480 | 0.9414 | 0.9167 | 1.41% |
| NFR-Safe + Containment Gate (Stage 8.1) | 0.9298 | 0.7185 | 0.5364 | 0.8594 | 0.9488 | 0.9063 | 0.7089 | 0.5631 | 0.8482 | 0.9422 | 0.9168 | 1.44% |

##### Folds 2–4 · 37 pure-manual fields

| Method | Cell AP50 | Cell AP75 | Cell AP90 | Cell PQ | Cell R50 | Chloroplast AP50 | Chloroplast AP75 | Chloroplast AP90 | Chloroplast PQ | Chloroplast R50 | Pair F1 | Child leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.9234 | 0.6159 | 0.3635 | 0.8182 | 0.9448 | 0.8903 | 0.5931 | 0.3254 | 0.7940 | 0.9344 | 0.9064 | 0.45% |
| Cellpose-SAM v2 | 0.9197 | 0.5954 | 0.2840 | 0.8028 | 0.9445 | 0.8899 | 0.5845 | 0.3430 | 0.7950 | 0.9320 | 0.9073 | 0.48% |
| Linear fusion | 0.9251 | 0.6125 | 0.3436 | 0.8162 | 0.9466 | 0.8882 | 0.5927 | 0.3425 | 0.7959 | 0.9327 | 0.9073 | 0.37% |
| Weighted fusion (matched) | 0.9239 | 0.6127 | 0.3436 | 0.8157 | 0.9462 | 0.8879 | 0.5929 | 0.3423 | 0.7958 | 0.9326 | 0.9067 | 0.37% |
| Weighted fusion (calibrated, γ=0) | 0.9263 | 0.6130 | 0.3570 | 0.8185 | 0.9475 | 0.8879 | 0.5898 | 0.3455 | 0.7959 | 0.9325 | 0.9074 | 0.34% |
| Weighted fusion + Containment Gate | 0.9263 | 0.6130 | 0.3570 | 0.8185 | 0.9475 | 0.8879 | 0.5898 | 0.3455 | 0.7959 | 0.9325 | 0.9074 | 0.34% |
| NFR-Full (Stage 8) | 0.9268 | 0.6102 | 0.3571 | 0.8181 | 0.9475 | 0.8872 | 0.5921 | 0.3462 | 0.7955 | 0.9318 | 0.9074 | 0.38% |
| NFR-Safe + Containment Gate (Stage 8.1) | 0.9272 | 0.6102 | 0.3576 | 0.8183 | 0.9478 | 0.8881 | 0.5920 | 0.3407 | 0.7957 | 0.9327 | 0.9081 | 0.38% |

##### Folds 1–4 · 49 pure-manual fields

| Method | Cell AP50 | Cell AP75 | Cell AP90 | Cell PQ | Cell R50 | Chloroplast AP50 | Chloroplast AP75 | Chloroplast AP90 | Chloroplast PQ | Chloroplast R50 | Pair F1 | Child leakage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.9280 | 0.6368 | 0.3750 | 0.8239 | 0.9487 | 0.8879 | 0.6095 | 0.3466 | 0.7991 | 0.9342 | 0.9099 | 0.43% |
| Cellpose-SAM v2 | 0.9231 | 0.6160 | 0.2996 | 0.8091 | 0.9480 | 0.8865 | 0.6000 | 0.3534 | 0.7987 | 0.9311 | 0.9088 | 0.49% |
| Linear fusion | 0.9283 | 0.6331 | 0.3577 | 0.8217 | 0.9498 | 0.8865 | 0.6092 | 0.3612 | 0.8009 | 0.9331 | 0.9107 | 0.35% |
| Weighted fusion (matched) | 0.9276 | 0.6332 | 0.3576 | 0.8214 | 0.9495 | 0.8866 | 0.6090 | 0.3612 | 0.8009 | 0.9332 | 0.9103 | 0.35% |
| Weighted fusion (calibrated, γ=0) | 0.9298 | 0.6343 | 0.3696 | 0.8239 | 0.9506 | 0.8861 | 0.6070 | 0.3618 | 0.8005 | 0.9328 | 0.9105 | 0.34% |
| Weighted fusion + Containment Gate | 0.9298 | 0.6343 | 0.3696 | 0.8239 | 0.9506 | 0.8861 | 0.6070 | 0.3618 | 0.8005 | 0.9328 | 0.9105 | 0.34% |
| NFR-Full (Stage 8) | 0.9302 | 0.6314 | 0.3689 | 0.8235 | 0.9504 | 0.8862 | 0.6073 | 0.3483 | 0.7985 | 0.9323 | 0.9104 | 0.43% |
| NFR-Safe + Containment Gate (Stage 8.1) | 0.9304 | 0.6311 | 0.3685 | 0.8235 | 0.9508 | 0.8861 | 0.6087 | 0.3600 | 0.8007 | 0.9329 | 0.9112 | 0.37% |

</details>

Calibrated weighted fusion selected gamma zero in every diatom fold. In the confirmatory pure-manual subset, matched weighted fusion and linear fusion both achieved cell AP90 of 0.3436. Calibrated weighted fusion reached 0.3570 and the CPDINO backbone reached 0.3635. Sources `STAGE5_4FOLD_REPORT.md`, `STAGE8_1_REPORT.md` and `STAGE8_2_*_REPORT.md`.

### Diatom sealed final test · 9 manually annotated fields (Stage 6)

Segmentation training and model selection had zero exposure to these fields. An older image-generation project exposed seven fields during training and two during model selection.

| Method | Cell AP50 | Cell AP75 | Cell AP90 | Cell PQ | Cell R50 | Chloroplast AP75 | Chloroplast AP90 | Pairing F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPDINO diatom backbone · 4 folds | 0.9384 | 0.7021 | 0.5021 | 0.8467 | 0.9582 | 0.6758 | 0.4433 | 0.9267 |
| Cellpose-SAM v2 · 4 folds | 0.9281 | 0.6921 | 0.4137 | 0.8293 | 0.9562 | 0.6786 | 0.4459 | 0.9204 |
| Semi-supervised cooldown · 4 folds | 0.9327 | 0.6965 | 0.4931 | 0.8424 | 0.9593 | 0.6719 | 0.4379 | 0.9238 |
| Linear fusion · 4 folds | 0.9366 | 0.7048 | 0.4945 | 0.8447 | 0.9572 | 0.6737 | 0.4547 | 0.9279 |
| Historical CPDINO | 0.9305 | 0.7017 | 0.4936 | 0.8424 | 0.9546 | — | — | — |

| Method | Chloroplast AP50 | Chloroplast PQ | Chloroplast R50 | Leakage | Strict TP | Strict FP | Strict P | Strict R | Strict F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPDINO diatom backbone · 4 folds | 0.9010 | 0.8212 | 0.9404 | 0.0028 | 4 | 26 | 0.1333 | 0.1333 | 0.1333 |
| Cellpose-SAM v2 · 4 folds | 0.9050 | 0.8238 | 0.9383 | 0.0020 | 4 | 26 | 0.1333 | 0.1333 | 0.1333 |
| Semi-supervised cooldown · 4 folds | 0.9015 | 0.8202 | 0.9420 | 0.0024 | 4 | 29 | 0.1212 | 0.1333 | 0.1270 |
| Linear fusion · 4 folds | 0.9043 | 0.8251 | 0.9404 | 0.0027 | 4 | 21 | 0.1600 | 0.1333 | 0.1455 |

The preregistered cell AP75 comparison of CPDINO against Cellpose-SAM v2 had a mean difference of +0.0100 (95% paired bootstrap CI [−0.0043, +0.0239], Wilcoxon p = 0.1953125). The preregistered secondary comparison of linear fusion against CPDINO increased chloroplast AP90 by +0.0115 (95% paired bootstrap CI [+0.0062, +0.0178], unadjusted p = 0.00390625). Source `STAGE6_SEALED_TEST_REPORT.md`.

### Diatom Fold 1 comparisons across model families (Stage 8)

The fine-tuned comparisons use 77 training fields, 13 inner validation fields and 29 outer development fields. Mask2Former is the earlier Swin-B query-transformer reference. The two µSAM arms use generic AIS weights and tuned, target-specific AIS decoders.

| Method | Cell AP50 | Cell AP75 | Cell AP90 | Cell PQ | Cell R50 | Chloro AP50 | Chloro AP75 | Chloro AP90 | Chloro PQ | Chloro R50 | Pairing F1 | Leakage | Border R50 | Crossing AP75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NestPose without NFR (DINOv3) | 0.9361 | 0.7700 | 0.5608 | 0.8693 | 0.9504 | 0.9064 | 0.7460 | 0.5979 | 0.8608 | 0.9423 | 0.9192 | 0.0238 | 0.9249 | 0.4532 |
| Cellpose-SAM v2 | 0.9319 | 0.7451 | 0.4858 | 0.8551 | 0.9570 | 0.8997 | 0.7276 | 0.5521 | 0.8478 | 0.9372 | 0.9125 | 0.0115 | 0.9403 | 0.4648 |
| Linear fusion | 0.9373 | 0.7682 | 0.5532 | 0.8688 | 0.9535 | 0.9063 | 0.7464 | 0.6028 | 0.8619 | 0.9428 | 0.9201 | 0.0194 | 0.9288 | 0.4513 |
| NFR-Gate | 0.9329 | 0.7637 | 0.5498 | 0.8664 | 0.9512 | 0.9092 | 0.7451 | 0.5463 | 0.8535 | 0.9453 | 0.9205 | 0.0248 | 0.9278 | 0.4574 |
| NFR-Full | 0.9373 | 0.7686 | 0.5560 | 0.8699 | 0.9528 | 0.9092 | 0.7452 | 0.5487 | 0.8537 | 0.9455 | 0.9221 | 0.0239 | 0.9278 | 0.4567 |
| Cellpose3 cyto3 | 0.2810 | 0.0934 | 0.0056 | 0.3035 | 0.4168 | 0.2128 | 0.0186 | 0.0002 | 0.2140 | 0.3219 | 0.2200 | 0.1829 | 0.5332 | 0.0414 |
| Mask2Former Swin-B | 0.6939 | 0.4422 | 0.1300 | 0.6626 | 0.8677 | 0.8407 | 0.6365 | 0.3119 | 0.7804 | 0.8720 | 0.8087 | 0.0312 | 0.9249 | 0.2100 |
| µSAM ViT-L LM, zero-shot weights | 0.5855 | 0.3293 | 0.0458 | 0.5555 | 0.6855 | 0.1916 | 0.0175 | 0.0002 | 0.1959 | 0.3640 | 0.2542 | 0.0000 | 0.7363 | 0.1966 |
| µSAM ViT-L LM, tuned AIS | 0.8089 | 0.5484 | 0.1970 | 0.7303 | 0.8621 | 0.5270 | 0.3221 | 0.0243 | 0.5297 | 0.5825 | 0.6042 | 0.0060 | 0.8412 | 0.3400 |

<details><summary>Pure-manual Fold 1 subset</summary>

| Method | Cell AP50 | Cell AP75 | Cell AP90 | Cell PQ | Cell R50 | Chloro AP50 | Chloro AP75 | Chloro AP90 | Chloro PQ | Chloro R50 | Pairing F1 | Leakage | Border R50 | Crossing AP75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NestPose without NFR (DINOv3) | 0.9419 | 0.7013 | 0.4105 | 0.8413 | 0.9613 | 0.8804 | 0.6601 | 0.4119 | 0.8148 | 0.9338 | 0.9213 | 0.0036 | 0.9258 | 0.4800 |
| Cellpose-SAM v2 | 0.9337 | 0.6796 | 0.3478 | 0.8286 | 0.9593 | 0.8761 | 0.6475 | 0.3858 | 0.8100 | 0.9281 | 0.9134 | 0.0054 | 0.9323 | 0.5159 |
| Linear fusion | 0.9385 | 0.6968 | 0.4012 | 0.8387 | 0.9601 | 0.8815 | 0.6598 | 0.4191 | 0.8165 | 0.9341 | 0.9215 | 0.0029 | 0.9279 | 0.4834 |
| NFR-Gate | 0.9372 | 0.6930 | 0.3992 | 0.8376 | 0.9582 | 0.8824 | 0.6514 | 0.3524 | 0.8069 | 0.9338 | 0.9188 | 0.0083 | 0.9279 | 0.4842 |
| NFR-Full | 0.9406 | 0.6970 | 0.4051 | 0.8402 | 0.9597 | 0.8830 | 0.6541 | 0.3547 | 0.8075 | 0.9338 | 0.9198 | 0.0056 | 0.9301 | 0.4752 |
| Cellpose3 cyto3 | 0.2794 | 0.0781 | 0.0024 | 0.2977 | 0.4081 | 0.1870 | 0.0147 | 0.0000 | 0.1913 | 0.3076 | 0.2148 | 0.1797 | 0.5109 | 0.0671 |
| Mask2Former Swin-B | 0.7102 | 0.4167 | 0.0784 | 0.6578 | 0.9067 | 0.8620 | 0.6130 | 0.2631 | 0.7827 | 0.9223 | 0.8617 | 0.0354 | 0.9170 | 0.2522 |
| µSAM ViT-L LM, zero-shot weights | 0.6045 | 0.2697 | 0.0272 | 0.5614 | 0.7805 | 0.2726 | 0.0213 | 0.0000 | 0.2678 | 0.4488 | 0.3579 | 0.0000 | 0.7489 | 0.1607 |
| µSAM ViT-L LM, tuned AIS | 0.8517 | 0.5306 | 0.1056 | 0.7404 | 0.9125 | 0.5458 | 0.3297 | 0.0316 | 0.5487 | 0.6799 | 0.6703 | 0.0012 | 0.8188 | 0.3571 |

</details>

Source `STAGE8_REPORT.md`.

![NFR and matched comparisons across model families](../assets/nfr_and_sota_gallery.png)

### Canonical ROI phenotyping ladder · Inner-13 (Stages 4 and 4B)

Historical results use the original G1/G2 and ROI-AxisSplit classifiers. The release CanonDiv head shares the PCA-aligned crop with the ROI models and uses frozen ViT-L features. These scores apply to the historical classifiers. `Matched predictions` refers to predicted mothers that match an annotated mother.

| Classifier | Mother source | Pure manual AUROC / AP (positives / total) | All AUROC / AP (positives / total) |
| --- | --- | --- | --- |
| G1 | GT mothers | 0.8258 / 0.1527 (35 / 1631) | 0.8338 / 0.2381 (115 / 3203) |
| G1 | Matched predictions | 0.7693 / 0.1319 (30 / 1540) | 0.7902 / 0.1919 (102 / 2988) |
| G2 | GT mothers | 0.8592 / 0.2668 (35 / 1631) | 0.8509 / 0.3184 (115 / 3203) |
| G2 | Matched predictions | 0.8205 / 0.2014 (30 / 1535) | 0.8314 / 0.2619 (102 / 2988) |
| ROI-AxisSplit-v1 | GT mothers | 0.8454 / 0.2295 (35 / 1628) | 0.8357 / 0.4254 (115 / 3200) |
| ROI-AxisSplit-v1 | Matched predictions | 0.7888 / 0.1720 (30 / 1540) | 0.7890 / 0.3592 (102 / 2988) |
| ROI-AxisSplit-v2 | GT mothers | 0.8590 / 0.2885 (35 / 1628) | 0.8618 / 0.4258 (115 / 3200) |
| ROI-AxisSplit-v2 | Matched predictions | 0.7966 / 0.1721 (31 / 1545) | 0.8339 / 0.3503 (103 / 2997) |

Source `STAGE4B_FOLD1_REPORT.md`, which retains the Stage 4 scores.

### EVICAN official eval2019 · 98 images (Stages 7–8.2)

The official test has 33 Easy, 33 Medium and 32 Difficult images. In the matched comparison, Weighted fusion improved cell COCO AP75/mAP from 0.4589/0.4093 to 0.4678/0.4185 and nucleus COCO AP75/mAP from 0.0732/0.1278 to 0.1680/0.2126 against DINOv3. With separate validation calibration, weighted fusion reached combined mAP 0.3242 and pairing F1 0.5445. The calibrated gain was zero and nucleus leakage reached 20.44%. Matched Weighted fusion leakage was 6.68%, versus 7.44% for linear fusion.

| Method | Target | COCO AP50 | COCO AP75 | COCO mAP | AP50 | AP75 | AP90 | PQ | R50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | cell | 0.6277 | 0.4589 | 0.4093 | 0.6267 | 0.4561 | 0.1241 | 0.5679 | 0.6685 |
| NestPose w/o Fusion (DINOv3) | nucleus | 0.3570 | 0.0732 | 0.1278 | 0.4620 | 0.1459 | 0.0057 | 0.3847 | 0.5236 |
| Cellpose-SAM v2 | cell | 0.5168 | 0.3485 | 0.3121 | 0.5025 | 0.3490 | 0.0628 | 0.4594 | 0.5361 |
| Cellpose-SAM v2 | nucleus | 0.5079 | 0.1809 | 0.2294 | 0.4885 | 0.1891 | 0.0176 | 0.4184 | 0.5802 |
| Linear fusion | cell | 0.6163 | 0.4555 | 0.4049 | 0.6049 | 0.4355 | 0.1302 | 0.5538 | 0.6470 |
| Linear fusion | nucleus | 0.5030 | 0.1702 | 0.2140 | 0.5458 | 0.2048 | 0.0087 | 0.4502 | 0.6029 |
| Weighted fusion (matched) | cell | 0.6281 | 0.4678 | 0.4185 | 0.6217 | 0.4368 | 0.1334 | 0.5640 | 0.6633 |
| Weighted fusion (matched) | nucleus | 0.5017 | 0.1680 | 0.2126 | 0.5394 | 0.2036 | 0.0086 | 0.4467 | 0.6029 |
| Weighted fusion (calibrated, γ=0) | cell | 0.6133 | 0.4604 | 0.4027 | 0.5965 | 0.4286 | 0.1137 | 0.5455 | 0.6397 |
| Weighted fusion (calibrated, γ=0) | nucleus | 0.5243 | 0.1999 | 0.2457 | 0.5164 | 0.1961 | 0.0217 | 0.4433 | 0.6100 |
| Weighted fusion + Containment Gate | cell | 0.6133 | 0.4604 | 0.4027 | 0.5965 | 0.4286 | 0.1137 | 0.5455 | 0.6397 |
| Weighted fusion + Containment Gate | nucleus | 0.5243 | 0.1999 | 0.2457 | 0.5164 | 0.1961 | 0.0217 | 0.4433 | 0.6100 |
| NFR-Full (Stage 8) | cell | 0.4960 | 0.3101 | 0.2814 | 0.4712 | 0.3116 | 0.0482 | 0.4272 | 0.5117 |
| NFR-Full (Stage 8) | nucleus | 0.3697 | 0.0305 | 0.1098 | 0.3620 | 0.0592 | 0.0000 | 0.2908 | 0.4098 |
| NFR-Gate + Containment Gate (Stage 8.1) | cell | 0.5913 | 0.4427 | 0.3929 | 0.5769 | 0.4277 | 0.1296 | 0.5366 | 0.6174 |
| NFR-Gate + Containment Gate (Stage 8.1) | nucleus | 0.4796 | 0.1702 | 0.2083 | 0.5460 | 0.2329 | 0.0102 | 0.4550 | 0.5851 |
| NFR-Safe + Containment Gate (Stage 8.1) | cell | 0.5716 | 0.4313 | 0.3784 | 0.5579 | 0.4172 | 0.1334 | 0.5210 | 0.5982 |
| NFR-Safe + Containment Gate (Stage 8.1) | nucleus | 0.4760 | 0.2206 | 0.2399 | 0.5118 | 0.2531 | 0.0123 | 0.4398 | 0.5471 |

| Method | COCO combined mAP | Pair F1 | Nucleus leakage |
| --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.2686 | 0.4504 | 5.54% |
| Cellpose-SAM v2 | 0.2707 | 0.4550 | 36.92% |
| Linear fusion | 0.3095 | 0.5304 | 7.44% |
| Weighted fusion (matched) | 0.3156 | 0.5241 | 6.68% |
| Weighted fusion (calibrated, γ=0) | 0.3242 | 0.5445 | 20.44% |
| Weighted fusion + Containment Gate | 0.3242 | 0.5445 | 20.44% |
| NFR-Full (Stage 8) | 0.1956 | 0.3490 | 38.64% |
| NFR-Gate + Containment Gate (Stage 8.1) | 0.3006 | 0.5150 | 8.20% |
| NFR-Safe + Containment Gate (Stage 8.1) | 0.3091 | 0.5046 | 18.95% |

<details><summary>Easy, Medium and Difficult cohort results</summary>

#### Easy

| Method | Target | COCO AP50 | COCO AP75 | COCO mAP | AP50 | AP75 | AP90 | PQ | R50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | cell | 0.8314 | 0.7236 | 0.6204 | 0.7803 | 0.6484 | 0.2793 | 0.7090 | 0.7957 |
| NestPose w/o Fusion (DINOv3) | nucleus | 0.3822 | 0.0616 | 0.1277 | 0.5227 | 0.1472 | 0.0056 | 0.4271 | 0.6117 |
| Cellpose-SAM v2 | cell | 0.8270 | 0.6028 | 0.5320 | 0.7461 | 0.5843 | 0.1481 | 0.6701 | 0.7881 |
| Cellpose-SAM v2 | nucleus | 0.6983 | 0.2498 | 0.3131 | 0.6775 | 0.2407 | 0.0205 | 0.5455 | 0.7596 |
| Linear fusion | cell | 0.8185 | 0.7230 | 0.6227 | 0.7697 | 0.6477 | 0.2921 | 0.7096 | 0.7883 |
| Linear fusion | nucleus | 0.5977 | 0.1770 | 0.2529 | 0.6707 | 0.2333 | 0.0135 | 0.5406 | 0.7430 |
| Weighted fusion (matched) | cell | 0.8192 | 0.7177 | 0.6226 | 0.7697 | 0.6423 | 0.2890 | 0.7094 | 0.7883 |
| Weighted fusion (matched) | nucleus | 0.5974 | 0.1713 | 0.2515 | 0.6627 | 0.2311 | 0.0134 | 0.5363 | 0.7430 |
| Weighted fusion (calibrated, γ=0) | cell | 0.8325 | 0.7300 | 0.6210 | 0.7944 | 0.6594 | 0.2577 | 0.7278 | 0.8100 |
| Weighted fusion (calibrated, γ=0) | nucleus | 0.6931 | 0.2534 | 0.3315 | 0.6973 | 0.2513 | 0.0250 | 0.5664 | 0.7790 |
| Weighted fusion + Containment Gate | cell | 0.8325 | 0.7300 | 0.6210 | 0.7944 | 0.6594 | 0.2577 | 0.7278 | 0.8100 |
| Weighted fusion + Containment Gate | nucleus | 0.6931 | 0.2534 | 0.3315 | 0.6973 | 0.2513 | 0.0250 | 0.5664 | 0.7790 |
| NFR-Full (Stage 8) | cell | 0.7840 | 0.6039 | 0.5014 | 0.7196 | 0.5428 | 0.1237 | 0.6370 | 0.7459 |
| NFR-Full (Stage 8) | nucleus | 0.4878 | 0.0414 | 0.1461 | 0.4255 | 0.0619 | 0.0000 | 0.3356 | 0.4907 |
| NFR-Gate + Containment Gate (Stage 8.1) | cell | 0.8156 | 0.6936 | 0.6071 | 0.7712 | 0.6328 | 0.2982 | 0.7104 | 0.7888 |
| NFR-Gate + Containment Gate (Stage 8.1) | nucleus | 0.5847 | 0.1918 | 0.2599 | 0.6688 | 0.2756 | 0.0174 | 0.5455 | 0.7242 |
| NFR-Safe + Containment Gate (Stage 8.1) | cell | 0.8221 | 0.7018 | 0.6125 | 0.7811 | 0.6522 | 0.3063 | 0.7163 | 0.7992 |
| NFR-Safe + Containment Gate (Stage 8.1) | nucleus | 0.6368 | 0.2863 | 0.3287 | 0.6642 | 0.3298 | 0.0241 | 0.5494 | 0.7143 |

| Method | COCO combined mAP | Pair F1 | Nucleus leakage |
| --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.3741 | 0.5333 | 3.36% |
| Cellpose-SAM v2 | 0.4225 | 0.6792 | 6.23% |
| Linear fusion | 0.4378 | 0.6593 | 5.28% |
| Weighted fusion (matched) | 0.4370 | 0.6538 | 5.25% |
| Weighted fusion (calibrated, γ=0) | 0.4762 | 0.7052 | 5.70% |
| Weighted fusion + Containment Gate | 0.4762 | 0.7052 | 5.70% |
| NFR-Full (Stage 8) | 0.3237 | 0.5045 | 11.43% |
| NFR-Gate + Containment Gate (Stage 8.1) | 0.4335 | 0.6533 | 6.16% |
| NFR-Safe + Containment Gate (Stage 8.1) | 0.4706 | 0.6857 | 5.92% |

#### Medium

| Method | Target | COCO AP50 | COCO AP75 | COCO mAP | AP50 | AP75 | AP90 | PQ | R50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | cell | 0.5954 | 0.3395 | 0.3390 | 0.6335 | 0.3989 | 0.0525 | 0.5697 | 0.6862 |
| NestPose w/o Fusion (DINOv3) | nucleus | 0.4687 | 0.1298 | 0.1862 | 0.5235 | 0.1824 | 0.0038 | 0.4267 | 0.5808 |
| Cellpose-SAM v2 | cell | 0.3979 | 0.2133 | 0.2121 | 0.4560 | 0.2599 | 0.0232 | 0.4126 | 0.4932 |
| Cellpose-SAM v2 | nucleus | 0.5336 | 0.1995 | 0.2517 | 0.4852 | 0.2177 | 0.0266 | 0.4339 | 0.5845 |
| Linear fusion | cell | 0.6019 | 0.3602 | 0.3380 | 0.6176 | 0.3993 | 0.0528 | 0.5578 | 0.6775 |
| Linear fusion | nucleus | 0.5566 | 0.2283 | 0.2533 | 0.5707 | 0.2247 | 0.0090 | 0.4733 | 0.6301 |
| Weighted fusion (matched) | cell | 0.6062 | 0.3819 | 0.3504 | 0.6301 | 0.4031 | 0.0657 | 0.5646 | 0.6835 |
| Weighted fusion (matched) | nucleus | 0.5580 | 0.2259 | 0.2522 | 0.5598 | 0.2232 | 0.0086 | 0.4673 | 0.6301 |
| Weighted fusion (calibrated, γ=0) | cell | 0.5750 | 0.3527 | 0.3232 | 0.5704 | 0.3679 | 0.0442 | 0.5212 | 0.6408 |
| Weighted fusion (calibrated, γ=0) | nucleus | 0.5433 | 0.2471 | 0.2650 | 0.5051 | 0.2296 | 0.0311 | 0.4524 | 0.6077 |
| Weighted fusion + Containment Gate | cell | 0.5750 | 0.3527 | 0.3232 | 0.5704 | 0.3679 | 0.0442 | 0.5212 | 0.6408 |
| Weighted fusion + Containment Gate | nucleus | 0.5433 | 0.2471 | 0.2650 | 0.5051 | 0.2296 | 0.0311 | 0.4524 | 0.6077 |
| NFR-Full (Stage 8) | cell | 0.4118 | 0.2237 | 0.2037 | 0.4317 | 0.2750 | 0.0077 | 0.4008 | 0.4999 |
| NFR-Full (Stage 8) | nucleus | 0.4550 | 0.0423 | 0.1347 | 0.4647 | 0.0706 | 0.0000 | 0.3579 | 0.5129 |
| NFR-Gate + Containment Gate (Stage 8.1) | cell | 0.5728 | 0.3400 | 0.3278 | 0.5843 | 0.3778 | 0.0473 | 0.5348 | 0.6418 |
| NFR-Gate + Containment Gate (Stage 8.1) | nucleus | 0.5615 | 0.2463 | 0.2490 | 0.6148 | 0.2892 | 0.0053 | 0.5037 | 0.6452 |
| NFR-Safe + Containment Gate (Stage 8.1) | cell | 0.5160 | 0.2962 | 0.2809 | 0.5507 | 0.3528 | 0.0448 | 0.5083 | 0.6108 |
| NFR-Safe + Containment Gate (Stage 8.1) | nucleus | 0.4983 | 0.2671 | 0.2595 | 0.5294 | 0.2826 | 0.0043 | 0.4598 | 0.5629 |

| Method | COCO combined mAP | Pair F1 | Nucleus leakage |
| --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.2626 | 0.4732 | 7.00% |
| Cellpose-SAM v2 | 0.2319 | 0.3729 | 40.96% |
| Linear fusion | 0.2956 | 0.5287 | 7.11% |
| Weighted fusion (matched) | 0.3013 | 0.5250 | 5.79% |
| Weighted fusion (calibrated, γ=0) | 0.2941 | 0.5350 | 19.14% |
| Weighted fusion + Containment Gate | 0.2941 | 0.5350 | 19.14% |
| NFR-Full (Stage 8) | 0.1692 | 0.3321 | 52.37% |
| NFR-Gate + Containment Gate (Stage 8.1) | 0.2884 | 0.5294 | 6.77% |
| NFR-Safe + Containment Gate (Stage 8.1) | 0.2702 | 0.4637 | 23.63% |

#### Difficult

| Method | Target | COCO AP50 | COCO AP75 | COCO mAP | AP50 | AP75 | AP90 | PQ | R50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | cell | 0.4152 | 0.2958 | 0.2510 | 0.4614 | 0.3169 | 0.0380 | 0.4204 | 0.5189 |
| NestPose w/o Fusion (DINOv3) | nucleus | 0.2501 | 0.0596 | 0.0935 | 0.3360 | 0.1068 | 0.0079 | 0.2976 | 0.3736 |
| Cellpose-SAM v2 | cell | 0.2629 | 0.1813 | 0.1649 | 0.2991 | 0.1983 | 0.0156 | 0.2904 | 0.3205 |
| Cellpose-SAM v2 | nucleus | 0.2683 | 0.0934 | 0.1166 | 0.2971 | 0.1065 | 0.0052 | 0.2713 | 0.3910 |
| Linear fusion | cell | 0.3862 | 0.2577 | 0.2334 | 0.4219 | 0.2539 | 0.0431 | 0.3890 | 0.4699 |
| Linear fusion | nucleus | 0.3336 | 0.1119 | 0.1353 | 0.3914 | 0.1549 | 0.0035 | 0.3333 | 0.4304 |
| Weighted fusion (matched) | cell | 0.3942 | 0.2596 | 0.2372 | 0.4604 | 0.2597 | 0.0428 | 0.4134 | 0.5135 |
| Weighted fusion (matched) | nucleus | 0.3325 | 0.1090 | 0.1337 | 0.3911 | 0.1549 | 0.0035 | 0.3330 | 0.4304 |
| Weighted fusion (calibrated, γ=0) | cell | 0.3699 | 0.2502 | 0.2206 | 0.4192 | 0.2532 | 0.0368 | 0.3825 | 0.4629 |
| Weighted fusion (calibrated, γ=0) | nucleus | 0.3028 | 0.0939 | 0.1317 | 0.3415 | 0.1045 | 0.0087 | 0.3069 | 0.4381 |
| Weighted fusion + Containment Gate | cell | 0.3699 | 0.2502 | 0.2206 | 0.4192 | 0.2532 | 0.0368 | 0.3825 | 0.4629 |
| Weighted fusion + Containment Gate | nucleus | 0.3028 | 0.0939 | 0.1317 | 0.3415 | 0.1045 | 0.0087 | 0.3069 | 0.4381 |
| NFR-Full (Stage 8) | cell | 0.2348 | 0.0965 | 0.1202 | 0.2556 | 0.1109 | 0.0120 | 0.2379 | 0.2824 |
| NFR-Full (Stage 8) | nucleus | 0.1555 | 0.0193 | 0.0488 | 0.1907 | 0.0446 | 0.0000 | 0.1752 | 0.2202 |
| NFR-Gate + Containment Gate (Stage 8.1) | cell | 0.3218 | 0.2373 | 0.2039 | 0.3689 | 0.2675 | 0.0406 | 0.3593 | 0.4155 |
| NFR-Gate + Containment Gate (Stage 8.1) | nucleus | 0.2744 | 0.0862 | 0.1141 | 0.3485 | 0.1309 | 0.0079 | 0.3115 | 0.3797 |
| NFR-Safe + Containment Gate (Stage 8.1) | cell | 0.3156 | 0.2186 | 0.1959 | 0.3351 | 0.2413 | 0.0466 | 0.3326 | 0.3780 |
| NFR-Safe + Containment Gate (Stage 8.1) | nucleus | 0.2858 | 0.1105 | 0.1326 | 0.3364 | 0.1436 | 0.0084 | 0.3060 | 0.3584 |

| Method | COCO combined mAP | Pair F1 | Nucleus leakage |
| --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.1723 | 0.3077 | 6.33% |
| Cellpose-SAM v2 | 0.1407 | 0.2043 | 63.27% |
| Linear fusion | 0.1843 | 0.3561 | 11.65% |
| Weighted fusion (matched) | 0.1854 | 0.3481 | 10.78% |
| Weighted fusion (calibrated, γ=0) | 0.1761 | 0.3371 | 36.87% |
| Weighted fusion + Containment Gate | 0.1761 | 0.3371 | 36.87% |
| NFR-Full (Stage 8) | 0.0845 | 0.1238 | 50.50% |
| NFR-Gate + Containment Gate (Stage 8.1) | 0.1590 | 0.3008 | 14.64% |
| NFR-Safe + Containment Gate (Stage 8.1) | 0.1643 | 0.2833 | 31.90% |

</details>

Sources `STAGE7_EXTERNAL_VALIDATION_REPORT.md`, `STAGE8_REPORT.md`, `STAGE8_1_REPORT.md` and `STAGE8_2_*_REPORT.md`.

![EVICAN and DeepBacs baseline gallery](../assets/external_benchmarks_gallery.png)

![Examples of NFR and the Containment Gate](../assets/containment_gate_gallery.png)

### DeepBacs E. coli brightfield · 15 official test frames (Stages 7 and 8.2)

Calibrated weighted fusion reached AP75 of 0.8700, AP90 of 0.4202 and PQ of 0.8503. The matched weighted fusion run reached AP75 of 0.8673, AP90 of 0.4204 and PQ of 0.8500. The frames span three acquisition positions. The train/test split matches the official dataset. Overlap with the foundation pretraining corpora remains unresolved.

| Method | AP50 | AP75 | AP90 | PQ | R50 | Precision50 | Pixel IoU | mSA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NestPose w/o Fusion (DINOv3) | 0.8950 | 0.8688 | 0.3998 | 0.8479 | 0.9298 | 0.9579 | 0.8849 | 0.7351 |
| Cellpose-SAM v2 | 0.8885 | 0.8559 | 0.3949 | 0.8425 | 0.9332 | 0.9461 | 0.8844 | 0.7248 |
| Linear fusion | 0.8968 | 0.8682 | 0.4189 | 0.8496 | 0.9347 | 0.9551 | 0.8888 | 0.7378 |
| Weighted fusion (matched) | 0.8986 | 0.8673 | 0.4204 | 0.8500 | 0.9356 | 0.9560 | 0.8888 | 0.7379 |
| Weighted fusion (calibrated) | 0.8986 | 0.8700 | 0.4202 | 0.8503 | 0.9356 | 0.9560 | 0.8891 | 0.7391 |

<details><summary>Original DeepBacs ablations and published comparators (percent)</summary>

| Method | Target | AP50 | AP75 | AP90 | PQ | P50 | R50 | Pixel IoU | mSA | Original instance precision | Original instance recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CPDINO with D4-Equivariant Flow Alignment | cell | 89.50 | 86.88 | 39.98 | 84.79 | 95.79 | 92.98 | 88.49 | 73.51 | — | — |
| Cellpose-SAM v2 | cell | 88.85 | 85.59 | 39.49 | 84.25 | 94.61 | 93.32 | 88.44 | 72.48 | — | — |
| Linear fusion | cell | 89.68 | 86.82 | 41.89 | 84.96 | 95.51 | 93.47 | 88.88 | 73.78 | — | — |
| Without D4-Equivariant Flow Alignment | cell | 90.76 | 86.32 | 39.42 | 85.10 | 95.63 | 94.56 | 88.56 | 73.68 | — | — |
| CPDINO (zero-shot) | cell | 90.78 | 83.94 | 14.00 | 82.12 | 95.92 | 94.22 | 85.85 | 67.12 | — | — |
| Cellpose-SAM v2 (zero-shot) | cell | 89.71 | 84.09 | 17.22 | 82.18 | 94.49 | 94.32 | 85.85 | 67.89 | — | — |
| U-Net · original paper | cell | — | — | — | — | — | — | 82.0 ± 3.0 | — | 56.0 ± 20.0 | 39.0 ± 20.0 |
| ML-U-Net · original paper | cell | — | — | — | — | — | — | 78.0 ± 5.0 | — | 71.0 ± 11.0 | 81.0 ± 9.0 |
| CARE · original paper | cell | — | — | — | — | — | — | 83.0 ± 3.0 | — | 85.0 ± 6.0 | 78.0 ± 9.0 |
| StarDist · original paper | cell | — | — | — | — | — | — | 78.0 ± 3.0 | — | 83.0 ± 12.0 | 87.0 ± 7.0 |
| pix2pix · original paper | cell | — | — | — | — | — | — | 86.0 ± 2.0 | — | 82.0 ± 7.0 | 64.0 ± 12.0 |

</details>

Sources `STAGE7_EXTERNAL_VALIDATION_REPORT.md` and `STAGE8_2_*_REPORT.md`.

### Stage 8.2 timing and paired comparisons

The median CUDA-event time for weighted fusion plus the Containment Gate on a two-target 512×512 tile was 0.1380 ms on an RTX 5090. The measurement covers fusion and pointwise containment. Source `STAGE8_2_*_REPORT.md`.

| Scope | Candidate | Reference | Endpoint | Mean field delta | Holm p |
| --- | --- | --- | --- | --- | --- |
| Diatom confirmatory pure manual | Weighted fusion (matched) | Linear fusion | cell.ap90 | -0.0000 | 1 |
| Diatom confirmatory pure manual | Weighted fusion (matched) | Linear fusion | chloroplast.ap90 | -0.0002 | 1 |
| Diatom confirmatory pure manual | Weighted fusion + Containment Gate | NestPose w/o Fusion (DINOv3) | cell.ap90 | -0.0065 | 0.72838 |
| Diatom confirmatory pure manual | Weighted fusion + Containment Gate | NFR-Safe + Containment Gate (Stage 8.1) | hierarchy.parent_child_pairing_f1 | -0.0008 | 1 |
| EVICAN All | Weighted fusion + Containment Gate | Linear fusion | nucleus.ap75 | -0.0088 | 1 |
| EVICAN All | Weighted fusion + Containment Gate | NFR-Safe + Containment Gate (Stage 8.1) | nucleus.ap75 | -0.0570 | 0.045992 |
| EVICAN All | Weighted fusion + Containment Gate | Weighted fusion (calibrated, γ=0) | hierarchy.nucleus_leakage_rate | 0.0000 | 1 |
| EVICAN Difficult | Weighted fusion (matched) | Linear fusion | cell.ap75 | 0.0059 | 1 |
| EVICAN Difficult | Weighted fusion + Containment Gate | Linear fusion | cell.ap75 | -0.0006 | 1 |
| EVICAN Difficult | Weighted fusion + Containment Gate | NFR-Safe + Containment Gate (Stage 8.1) | cell.ap75 | 0.0119 | 1 |
| DeepBacs Official | Weighted fusion (matched) | Linear fusion | cell.ap75 | -0.0009 | 1 |
| DeepBacs Official | Weighted fusion (calibrated, γ=0) | Linear fusion | cell.ap75 | 0.0018 | 1 |

## Archive provenance

Source report paths and filename patterns at the revision above

- `coord_state/stage4/STAGE4B_FOLD1_REPORT.md`
- `coord_state/stage5/STAGE5_4FOLD_REPORT.md`
- `coord_state/stage6/STAGE6_SEALED_TEST_REPORT.md`
- `coord_state/stage7/STAGE7_EXTERNAL_VALIDATION_REPORT.md`
- `coord_state/stage8/STAGE8_REPORT.md`
- `coord_state/stage8/STAGE8_1_REPORT.md`
- `coord_state/stage8/STAGE8_2_*_REPORT.md`

The galleries originate from `stage6_sealed_test_gallery.png`, `stage7_external_gallery.png`, `stage8_nfr_and_sota_gallery.png` and `stage8_1_*_repair_gallery.png` under `assets/` in the archive. The external gallery retains its original PNG bytes. The other galleries use smaller indexed-color exports for distribution.

# Phase 4E · Computer vision results

**The inference pipeline and benchmark ran. Real-world performance remains below target.** SAM2.1 found more annotated objects, but both classifiers still confused most flanges with bearings. The strongest automatic result was 23 correct out of 75 real objects. The two classifiers retained strong synthetic performance. No training, CAD reconstruction, new dataset download or frozen split change occurred.

## Automatic classification

Results below require a correct class and a one-to-one prediction match at bounding-box IoU ≥ 0.50. A missed reference is incorrect even when its true label is unknown. The benchmark counts every unmatched prediction separately. Accuracy alone therefore understates the cost of excessive detections. No reference boxes, class labels or masks entered automatic inference.

| Configuration | Real 2B | Real 4B | Synthetic 2B | Synthetic 4B |
|---|---:|---:|---:|---:|
| A · Existing full image and neural mask | 17.33% | 18.67% | 95.54% | 96.43% |
| B · Automatic SAM crop | 30.67% | 24.00% | 99.11% | 100.00% |
| C · Neutral crop | 14.67% | 10.67% | 73.21% | 81.25% |
| D · Selected crop and OpenCV | 30.67% | 24.00% | 99.11% | 100.00% |
| E · D with relative depth | 30.67% | 24.00% | 99.11% | 100.00% |

On 77 verified validation objects, macro F1 selected B with rank cutoffs 0.68 for Phase 2B Lite and 0.78 for Phase 4B Hybrid. Their validation macro F1 scores were 0.164 and 0.189. The script saved the configuration and digest before testing. D and E supply measurements without changing class logits. Geometry and depth therefore have no classification gain in this design.

**Separate oracle experiment.** Cropping to the supplied COCO boxes reproduced 44/75 (58.67%) for 2B and 43/75 (57.33%) for 4B. These are the Phase 4D results. With the legacy full image and no IoU requirement the corresponding accuracies were 48.00% and 45.33% on real data and 96.43% and 98.21% on synthetic data. The 75 real objects occupy 74 scenes. The synthetic set uses uncalibrated view 1 of all 112 frozen components.

## Complete pipeline on real scenes

| Measure | Phase 2B Lite | Phase 4B Hybrid |
|---|---:|---:|
| Matched / missed / unmatched predictions | 48 / 27 / 167 | 42 / 33 / 86 |
| Correct given a match | 23/48 · 47.92% | 18/42 · 42.86% |
| Balanced accuracy | 32.23% | 27.53% |
| Known-class coverage / abstention including misses | 56% / 44% | 52% / 48% |
| Mean box IoU with misses scored zero | 0.575 | 0.502 |
| Mean box IoU among matches | 0.898 | 0.896 |
| Spur gear recall | 3/7 · 42.86% | 3/7 · 42.86% |
| Flange recall | 1/18 · 5.56% | 1/18 · 5.56% |
| Bearing recall | 13/22 · 59.09% | 12/22 · 54.55% |
| Unknown recall | 6/28 · 21.43% | 2/28 · 7.14% |
| Average inference time per scene | 0.292 s | 0.279 s |

Legacy masks matched 20/75 for each checkpoint. SAM improved localization, while accuracy conditional on matching declined from 65% and 70%. The sets of matched objects differ. Review covered selected objects in each scene, so an unmatched prediction may be an unlabeled real part, a subregion or a spurious detection. For example, [this image](visuals/flange-6/reference-comparison.jpg) has four visible parts and one reviewed box. The blue reference is drawn only after inference. The scene-level ambiguity flag is separate from per-object matching. See [benchmark.json](benchmark.json) for all confusion matrices, recall, precision, F1, timing, false-positive counts, raw flange winners and configuration details.

### Why flanges fail

Both checkpoints localized 16/18 flanges in E. Phase 2B classified 14 as bearings and one as a gear. Phase 4B classified 12 as bearings, two as gears and one as unknown. Each correctly recognized one. Under oracle localization, both predicted 16 bearings and two unknowns, including before threshold rejection. This strongly implicates class confusion. Localization and rejection alone cannot explain the failures. The [two-hole example](visuals/flange-7/reference-comparison.jpg) shows how a central opening can dominate. Metallic appearance, text, perspective and domain shift are plausible contributors without a causal decomposition.

## Geometry and depth

Independent pixel masks and engineering targets exist only for the synthetic cohort. Both E runs reached mean mask IoU 0.947 and box IoU 0.993. Legacy mask IoU was 0.819 and 0.760. SAM still produced 72 and 56 extra synthetic predictions. The 100% reference accuracy of Phase 4B is not a perfect detection result.

* Both analytical runs counted all 15 gear silhouettes correctly. The corresponding B neural predictions got 7 and 6 correct. Gear eligibility used an unclipped silhouette as a visibility proxy. A regular tooth profile alone cannot prove straight teeth or exclude all helical and bevel designs.
* All 13 returned flange hole counts were correct. Three were unavailable, giving 13/16 coverage versus 16/16 correct neural counts in B. Neither analytical run produced visible rolling-element counts for the seven eligible open-bearing views.
* Mean absolute ratio errors relative to outer diameter were 0.00739 for bore (30 outputs), 0.00750 for hole diameter (17) and 0.00552 for pitch circle (13). Bearing inner diameter error was 0.13826 across 14, worse than both B neural estimates (0.0256 and 0.0297). Errors are conditional on returned estimates and correct category matches.
* Depth supplied supporting gradients for seven real and two synthetic boundaries per checkpoint. D and E produced identical measured count and ratio results. No accuracy gain was demonstrated. Depth added about 44–48 ms per real image. Cues remain relative, particularly uncertain on reflective surfaces. No absolute width, hidden rolling elements, module or pressure angle was inferred.

## Provisional dataset

The separate COCO-prompted job processed 1,542 images in 195.73 s (0.127 s/image including model startup and writes), producing 3,887 provisional masks and 3,886 crop pairs. One mask was empty. 812 masks were flagged, including 326 tiny, 296 unstable, 271 clipped and 3 prompt disagreements. Flags overlap. Of the outputs, 1,333 had a usable outer geometry proposal. The 3,637 unverified training labels remain provisional. The [contact sheet](visuals/prompt-review.jpg) shows examples where SAM omitted material or selected background. No independent real mask IoU is available.

Texture and flat-area screening yielded 397 possible photographs, 344 possible renders, 9 possible illustrations and 792 ambiguous scenes. These hints do not authenticate any source. Eleven [duplicate pairs](visuals/duplicate-review.jpg) showed no obvious geometry mismatch. One apparent flange image carried different material text. The small check cannot establish global duplicate quality. No records were restored or removed.

A resume pass verified and reused every bundle. Dataset size was 1,762,855,771 logical bytes, with a conservative allocation bound of 2,062,098,432 / 8,000,000,000 bytes including the existing data. Weights reside separately. Both checkpoint and all six split hashes matched the Phase 4D audit.

## Implementation and validation

* `ml/vision4e/weights.py` and `models.py` load the official publisher weights via Transformers, verify checksums, reuse embeddings for prompts, and run lazy inference with CUDA BF16 and recovery. The fixed 1024 SAM image encoder uses no optional CUDA extension, video tracking or compiled hole-filling step. Grid prompts may miss small objects. The native-resolution masks are resized from decoder logits.
* `features.py` reuses the existing ellipse, radial, tooth and keyway tools. It adds constrained OpenCV and depth proposals in original pixels. Projected ratios use an affine approximation. The code cannot reliably exclude every unsupported gear subtype, distinguish all cages from seals or recover hidden dimensions. Confidence values are heuristic.
* `data.py`, `review.py`, `pipeline.py`, `metrics.py` and `benchmark.py` handle caching, review, custom photos and evaluation. Opt-in branches extend `scripts/prepare_dataset.py` and `scripts/evaluate_custom_images.py`. `.gitignore` excludes downloaded models and cache bundles. `requirements-phase4e.txt` pins nine added packages including Transformers 4.57.6 over the existing Phase 2 lock.
* Windows Python 3.11.15, torch 2.10.0+cu128 and torchvision 0.25.0+cu128 ran on an RTX 5050 Laptop GPU. Peak PyTorch allocation was 710,644,224 bytes (678 MiB) for comparative inference and 565,833,728 bytes for preprocessing. These figures exclude driver and other process memory. Timings sum sequential stages and exclude export. The three-photo command took 19.14 s for the cold first image including loading.
* **45 focused tests passed, 0 failed.** The three-image CLI smoke run returned two gear candidates, two bearing predictions on the flange example, and a correct bearing. The first two scenes were marked ambiguous. Allocation failure was simulated. Tiny, actual exhaustion, complete CPU inference and optional depth-cache generation were not exercised.

**Phase 4F readiness is limited.** The infrastructure and frozen baseline are available. Real recognition, unsupported gear rejection, incomplete scene labels, provisional masks and bearing measurements still need work. See [handover.md](handover.md) for executable commands and model locations.

Visual examples use cropped and annotated CC BY 4.0 imagery from [Mechanical Parts Detection by abdalrahmangamal](https://universe.roboflow.com/abdalrahmangamal/mechanical-parts-detection-rrbfx) and duplicate comparisons with [0428Parts by new-workspace-jdteu](https://universe.roboflow.com/new-workspace-jdteu/0428parts). Retain [the license](https://creativecommons.org/licenses/by/4.0/) and attribution.

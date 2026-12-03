# ReForge AI V2 architecture

The production-facing geometry boundary is `python-engine/cad/generators/components.py`. Seeded samplers produce explicit millimetre recipes. Each category builder also accepts a recipe directly. A future inference service can call the same builder after resolving dimensional uncertainty. The shaft axis and the rotary component axes are +Z. Flat components sit on the XY plane. The source geometry of an accepted ABC model is authoritative.

The preprocessing pipeline exports and imports STEP through OpenCASCADE, checks solid topology and physical measurements, then tessellates the imported faces. The geometry inspector assigns local feature IDs before rendering. VTK produces RGB and a depth buffer. A matched CPU triangle rasterizer produces indexed coverage and per-feature projected silhouettes. It also supports a CPU RGB fallback. Both use the same vertices, projection and pixel centers.

The CLI schedules one index across all categories as a batch. Worker processes return compressed artifacts. The writer owns the dataset lock, checks storage, stages the round and publishes annotations and split manifests. Prepared transactions can be replayed after interruption. Per-component JSON is the incremental checkpoint. The final audit opens the actual images, compares hashes, validates schemas, examines geometry-family isolation and emits quantitative reports.

The ABC acquisition code separates archive provenance, candidate geometry analysis and release selection. A conservative recognizer verifies unambiguous flat perforated plates, evenly patterned flanges and simple coaxial shafts. Curved transitions, mixed features and ambiguous candidates are rejected. Reconstructed surface descriptions of imported shapes carry no original construction-history claim.

Frontend, backend, model training, vision inference, engineering analysis and reconstruction service directories reserve the original service boundaries for later phases.


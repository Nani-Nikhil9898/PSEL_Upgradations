Goal:
Integrate DINOv2 descriptors into PSEL.

Constraints:
- Point-cloud only.
- No meshes.
- Keep AGCNN.
- DINO fused inside OverlapNet.
- Reflection refinement retained.

Milestone 1:
Generate per-point DINO descriptors for one ModelNet object.

Milestone 2:
Create descriptor bank.

Milestone 3:
Dataset indexing.

Milestone 4:
OverlapNet fusion.

Milestone 5:
Training + ablations.
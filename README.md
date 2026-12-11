# Semantic Flow Completion

Initial model release for *Semantically Constrained Flow Completion and Reliability-Aware Multimodal Fusion for Dementia Diagnosis with Incomplete Data*. Branch-specific affine coupling flows and residual bridges complete missing MRI and clinical **features**. During training, branch-specific projectors align observed pairs in a shared semantic space and supervise cross-modal predictions. We plan to release additional model components in future updates.

## Minimal example

Run from the repository root with Python 3.10+ and PyTorch. This example uses random encoded features and an untrained model.

```python
import torch
from models import SemanticFlowCompletion

model = SemanticFlowCompletion(groups=["group_a"], dim=8, steps=2, anchor_dim=4)
image = torch.randn(3, 8)
clinical = {"group_a": torch.randn(3, 8)}
image_present = torch.tensor([True, False, True])
completeness = {"group_a": torch.tensor([0.5, 1.0, 0.0])}

model.eval()
with torch.no_grad():
    out = model(image, clinical, image_present, completeness)
    completed_mri = out["image"][1]                # from the observed clinical group
    completed_group = out["clinical"]["group_a"][2]  # from observed MRI
```

A positive completeness fraction marks an observed group. Completion preserves observed features. Rows with no eligible source return zeros and a false `image_available` or `clinical_available` mask. In training mode, pass a binary `nc_status` vector (1 for cognitively normal) to obtain the `flow`, `anchor`, and `consistency` losses in `out["losses"]`.

## Data access

The study datasets require separate authorization from [NACC](https://www.naccdata.org/data-request-process/) and [ADNI](https://adni.loni.usc.edu/data-samples/adni-data/).

The affine coupling implementation is adapted from [DiCMoR](https://github.com/mdswyz/DiCMoR) under Apache-2.0 for encoded feature vectors. The repository license is provided in [LICENSE](LICENSE).

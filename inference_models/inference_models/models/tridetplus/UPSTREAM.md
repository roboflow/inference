The encoder implements the ViT-B forward pass from
[VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2/tree/29eab1e8a588d1b3ec0cdec7b03a86cca491b74b)
with PyTorch scaled dot-product attention. See LICENSE-VideoMAEv2.

The temporal layers, class-specific boundary distributions and Gaussian Soft-NMS
follow [TriDet+](https://github.com/dingfengshi/tridetplus/tree/fa17c22dca1289971ad9910a4a2b2b52475ba678).
See LICENSE. The inference implementation supports the SGP backbone, identity
feature pyramid and multilabel Trident heads. It calculates boundary expectations
only for candidates that survive the per-level score cut and top-k limit.

The encoder is `transformers`' VideoMAE network at the ViT-B size of
[VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2/tree/29eab1e8a588d1b3ec0cdec7b03a86cca491b74b).
No encoder code is vendored here.

The temporal convolutions, multilabel heads and Soft-NMS derive from
[TriDet+](https://github.com/dingfengshi/tridetplus/tree/fa17c22dca1289971ad9910a4a2b2b52475ba678).
See [LICENSE](LICENSE). This implementation uses a 768-channel pyramid of residual MLPs
with masked GroupNorm. The detector predicts Gaussian parameters for the start and end
of each class. It evaluates the boundary distributions only for candidates that pass
the score threshold and the per-level limit.

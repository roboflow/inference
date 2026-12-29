This folder contains the dockerfiles used to build and publish the official roboflow inference server docker images with the naming convention `roboflow/roboflow-inference-server-...` (and some peripheral images).

Some dockerfiles include roboflow enterprise code and require a license. See [the enterprise license](https://github.com/roboflow/inference/blob/main/inference/enterprise/LICENSE.txt) for more information.

| Dockerfile | Dockerhub Repository | Enterprise License Required |
| --- | --- | --- |
Dockerfile.device_manager | [roboflow/roboflow-device-manager](https://hub.docker.com/repository/docker/roboflow/roboflow-device-manager/general) | Yes |
Dockerfile.onnx.cpu | [roboflow/roboflow-inference-server-cpu](https://hub.docker.com/repository/docker/roboflow/roboflow-inference-server-cpu/general) | No |
Dockerfile.onnx.gpu | [roboflow/roboflow-inference-server-gpu](https://hub.docker.com/repository/docker/roboflow/roboflow-inference-server-gpu/general) | No |
Dockerfile.onnx.jetson.4.5.0 **DEPRECATED** | [roboflow/roboflow-inference-server-jetson-4.5.0](https://hub.docker.com/repository/docker/roboflow/roboflow-inference-server-jetson-4.5.0/general) | No |
Dockerfile.onnx.jetson.4.6.1 | [roboflow/roboflow-inference-server-jetson-4.6.1](https://hub.docker.com/repository/docker/roboflow/roboflow-inference-server-jetson-4.6.1/general) | No |
Dockerfile.onnx.jetson.5.1.0 | [roboflow/roboflow-inference-server-jetson-5.1.0](https://hub.docker.com/repository/docker/roboflow/roboflow-inference-server-jetson-5.1.0/general) | No |
Dockerfile.onnx.lambda | Not Published | Yes |
Dockerfile.onnx.trt | Deprecated | No |
Dockerfile.onnx.trt.base | Deprecated | No |
Dockerfile.onnx.udp.gpu | Deprecated | No |

## GPU image variants

The GPU slim, GPU parallel, TensorRT and UDP GPU images were deprecated in 1.8.5 with removal announced for 1.10.0. Their current build recipes use Python 3.12 and CUDA 12.4. The parallel test image inherits the Python environment of the GPU parallel server. The parallel server also inherits the NVIDIA base image’s CUDA 12.4 driver compatibility check.

## GPU image on Ubuntu 24.04

`Dockerfile.onnx.gpu.ubuntu24` builds the same image as `Dockerfile.onnx.gpu` on Ubuntu 24.04 and CUDA 12.6.3. It is published to the same repository with an `-ubuntu24.04` tag suffix, for example `roboflow/roboflow-inference-server-gpu:<version>-ubuntu24.04` and `roboflow/roboflow-inference-server-gpu:latest-ubuntu24.04`.

It needs NVIDIA driver 560 or newer. The default image (Ubuntu 22.04, CUDA 12.4.1) is unchanged. Keep the two Dockerfiles in sync: only the base images and the Ubuntu 24.04 package names differ.

## Base image

The JetPack 5.1.1 images (`Dockerfile.onnx.jetson.5.1.1` and `inference_server/docker/Dockerfile.jetson.5.1.1`) build on the private image `roboflow/l4t-ml:r35.2.1-py3.12-cu118-trt-10-<postfix>`. It is built from `inference_models/dockerfiles/jp51.cu114.core.dockerfile`: NVIDIA's `l4t-ml:r35.2.1-py3` with Python 3.12, CUDA 11.8, TensorRT 10, GCC 11, and source builds of onnxruntime, torch and torchvision.

To build it, run the `Build and Push Jetson 5.1.1 l4t-ml Base Image` workflow (`.github/workflows/docker.l4t-ml.jetson.5.1.1.yml`) with a new `tag_postfix` and `force_push` set. It refuses to overwrite an existing tag unless `allow_overwrite` is set. Then point the two Dockerfiles' `FROM` lines at the new tag.

The build applies the source patches registered in `docker/patches/manifest.toml` (see `docker/patches/README.md`), so a local build needs the named context:

```bash
docker buildx build --platform linux/arm64 \
    --build-context patches=docker/patches \
    -f inference_models/dockerfiles/jp51.cu114.core.dockerfile inference_models
```

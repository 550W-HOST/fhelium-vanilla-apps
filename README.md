# FHElium vanilla apps

Sample applications built with [FHElium](https://fhelium.550w.host), which provides tensor-native FHE execution across the stack. Each app runs a published plaintext model on encrypted inputs. This repository aims to house representative encrypted model inference workloads from the FHElium research initiative, as designated by [550W-HOST share holders](https://550w.host/). Those apps are also shown in the [FHElium gallery](https://fhelium.550w.host/gallery/). All of these apps were written by internal coding agents of 550W-HOST share holders using the FHElium skill.

## Computing on encrypted data

Homomorphic Encryption (HE) lets a computer work on data that it cannot read. A user encrypts an input, such as a photo, a sentence or a motion recording, and sends only the ciphertext to a server. The server runs a neural network directly on the ciphertext and returns an encrypted answer. Only the user's secret key can decrypt it, so the server never sees the input or the prediction.

HE rests on the Ring Learning With Errors problem, a lattice problem for which no efficient algorithm is known on classical or quantum computers. Lattice problems of the same family underlie NIST's post-quantum standards such as ML-KEM, so the encryption is designed to remain secure when large quantum computers exist.

In these apps the server holds the model weights in plaintext and is assumed to be semi-honest. Each app's README describes what the client encrypts and what it receives.

## Sample apps

| App | Task | Input |
|---|---|---|
| [ResNet-20](resnet20_cifar10/README.md) | CIFAR-10 image classification | 3×32×32 image |
| [MobileNetV2](mobilenetv2_imagenet/README.md) | ImageNet image classification | 3×224×224 image |
| [ST-GCN](stgcn_ntu/README.md) | NTU RGB+D skeleton action recognition | 300 frames × 25 joints × 2 persons |
| [BERT-base](bert_base/README.md) | SST-2 sentence classification | 128 tokens |
| [Llama 3.2 1B](llama32_1b/README.md) | Text generation, prefill and decode | 128-token prompt |
| [Llama 3 8B](llama3_8b/README.md) | Text generation, prefill and decode | 128-token prompt |

Each app directory contains the encrypted model, a plaintext reference for comparing outputs, and a runner that measures latency, GPU memory and error.

## Running

Install FHElium following its [installation guide](https://fhelium.550w.host), then follow the instructions in each app's README.

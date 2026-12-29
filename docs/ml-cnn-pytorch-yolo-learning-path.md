# Deep Learning, CNNs, PyTorch `nn`, and YOLO: A Maths-First Learning Path

*Tailored for a mathematics graduate returning to applied computation, using GitHub Copilot as a coding partner while building strong architectural and theoretical fluency.*

---

## How to Use This Guide
Since GitHub Copilot can handle boilerplate syntax, your goal isn't memorizing API signatures—it's **conceptual fluency, mathematical intuition, and architectural judgment**. As you work through each phase, focus on being able to explain:
1. **Tensor shapes** as data flows through a network.
2. **Why a specific topology** (e.g., skip connections, multi-scale heads) solves a mathematical or optimization bottleneck.
3. **What the loss function is actually optimizing** and how evaluation metrics behave.

---

## Phase 1: Refreshing the Mathematical Intuition (2–3 Hours)
Bridge your existing linear algebra and multivariable calculus background to neural networks without getting bogged down in code.

* [ ] **3Blue1Brown: Neural Networks Series** — [https://www.3blue1brown.com/topics/neural-networks](https://www.3blue1brown.com/topics/neural-networks)
  * *Focus on:* Matrix-vector multiplication as layer transformations, activation functions, and backpropagation as the multivariable chain rule.
* [ ] **Stanford CS231n: Linear Classification & Backpropagation Notes** — [https://cs231n.github.io/optimization-2/](https://cs231n.github.io/optimization-2/)
  * *Focus on:* Computational graphs, local gradients, and how gradients flow backward through matrix operations.

---

## Phase 2: PyTorch & `torch.nn` Fundamentals
Understand what GitHub Copilot is generating when it builds models, defines layers, and runs training loops.

* [ ] **What is `torch.nn` really? (PyTorch Official Tutorial)** — [https://pytorch.org/tutorials/beginner/nn_tutorial.html](https://pytorch.org/tutorials/beginner/nn_tutorial.html)
  * *Focus on:* How raw tensor matrix multiplication (`y = x @ W + b`) refactors step-by-step into `nn.Module`, `nn.Linear`, and `autograd`.
* [ ] **PyTorch Official: Learn the Basics** — [https://pytorch.org/tutorials/beginner/basics/intro.html](https://pytorch.org/tutorials/beginner/basics/intro.html)
  * *Focus on:* Tensors, `nn.Module` subclassing (`__init__` vs. `forward`), and the core 3-step gradient descent loop (`zero_grad()`, `backward()`, `step()`).
* [ ] **Dive into Deep Learning (D2L.ai) — PyTorch Edition: Deep Learning Computation** — [https://d2l.ai/chapter_builders-guide/index.html](https://d2l.ai/chapter_builders-guide/index.html)
  * *Focus on:* Custom blocks, parameter management, and how `nn.Sequential` compares to custom `forward()` logic.

---

## Phase 3: Convolutional Neural Networks (CNNs) & Network Topology
Move from flat vectors to spatial tensors `(Batch, Channels, Height, Width)` and learn how modern network topologies solve gradient flow and scale problems.

* [ ] **Stanford CS231n: Convolutional Neural Networks** — [https://cs231n.github.io/convolutional-networks/](https://cs231n.github.io/convolutional-networks/)
  * *Focus on:* Spatial dimensions, kernel/filter sizes, stride, padding, pooling, and parameter sharing.
* [ ] **Stanford CS230: CNN Cheatsheet** — [https://stanford.edu/~shervine/teaching/cs-230/cheatsheet-convolutional-neural-networks](https://stanford.edu/~shervine/teaching/cs-230/cheatsheet-convolutional-neural-networks)
  * *Focus on:* Quick reference formulas for calculating output spatial dimensions after convolution and pooling layers.
* [ ] **Dive into Deep Learning (D2L.ai) — Modern Convolutional Neural Networks** — [https://d2l.ai/chapter_convolutional-modern/index.html](https://d2l.ai/chapter_convolutional-modern/index.html)
  * *Focus on:* **Network Topology**—how and why architectures evolved from stacked layers (VGG) to multi-branch topologies (Inception), residual skip connections (ResNet) to prevent vanishing gradients, and dense connections (DenseNet).
* [ ] **Distill.pub: Zoom In — An Introduction to Circuits** — [https://distill.pub/2020/circuits/zoom-in/](https://distill.pub/2020/circuits/zoom-in/)
  * *Focus on:* How features and weights wire together into interpretable subgraphs inside vision networks.
* [ ] *(Optional — if exploring Graph/Topological ML)* **Distill.pub: A Gentle Introduction to Graph Neural Networks** — [https://distill.pub/2021/gnn-intro/](https://distill.pub/2021/gnn-intro/)

---

## Phase 4: YOLO & Real-Time Object Detection
Understand how classification networks extend to predicting bounding boxes and class probabilities simultaneously in a single forward pass.

* [ ] **Dive into Deep Learning (D2L.ai) — Object Detection & Bounding Boxes** — [https://d2l.ai/chapter_computer-vision/bounding-box.html](https://d2l.ai/chapter_computer-vision/bounding-box.html)
  * *Focus on:* Anchor boxes, Intersection over Union (IoU), and Non-Maximum Suppression (NMS).
* [ ] **Ultralytics YOLO Architecture Guide** — [https://docs.ultralytics.com/guides/yolo-architecture/](https://docs.ultralytics.com/guides/yolo-architecture/)
  * *Focus on:* The three-part topology of modern object detectors (**Backbone** for feature extraction, **Neck** / Feature Pyramid Network for multi-scale feature fusion, and **Head** for final box/class predictions).
* [ ] **Ultralytics Performance Metrics Guide** — [https://docs.ultralytics.com/guides/yolo-performance-metrics/](https://docs.ultralytics.com/guides/yolo-performance-metrics/)
  * *Focus on:* Precision, Recall, IoU thresholds, and **mAP (mean Average Precision)** so you can evaluate and discuss model performance rigorously.

---

## Quick Reference: Vocabulary Checklist for Reviewing Copilot Code

| Concept / `torch.nn` Term | Mathematical & Architectural Meaning |
| :--- | :--- |
| `nn.Module` | Base class representing a parameterized mathematical function or composite graph of functions. |
| `forward(self, x)` | Defines the directed acyclic graph (topology) of operations applied to input tensor `x`. |
| `nn.Conv2d(in_c, out_c, k)` | Sliding cross-correlation over spatial dimensions using `out_c` learned kernels of size `k × k`. |
| **Residual / Skip Connection** | Adding input `x` directly to a block's output (`F(x) + x`), creating an identity path for gradients during backpropagation. |
| **Backbone / Neck / Head** | Standard YOLO topology: extracts visual features (Backbone), combines spatial scales (Neck), and outputs coordinates + classes (Head). |
| **IoU (Intersection over Union)** | Ratio of overlap area to union area between predicted and ground-truth bounding boxes (`[0, 1]`). |
| **NMS (Non-Maximum Suppression)** | Post-processing algorithm that filters duplicate overlapping bounding boxes for the same object. |
| **mAP@50 / mAP@50-95** | Standard object detection accuracy metric averaging precision across classes and IoU thresholds. |

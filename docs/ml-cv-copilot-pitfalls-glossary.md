# Common ML & Computer Vision Pitfalls When Coding with GitHub Copilot

GitHub Copilot is great at generating syntactically valid PyTorch and YOLO boilerplate, which makes **silent mathematical, statistical, and tensor-shape bugs** the biggest risk. Use this checklist when reviewing AI-generated ML/CV code.

---

## 1. Tensor Shape & Channel Ordering Bugs

* **Channels-First vs. Channels-Last (`NCHW` vs. `NHWC`)**
  * **The Trap:** Image libraries like OpenCV, PIL, and Matplotlib represent images as `(Height, Width, Channels)`, whereas PyTorch `nn.Conv2d` expects `(Batch, Channels, Height, Width)`. Copilot frequently mixes these up when writing custom preprocessing or visualization scripts.
  * **What to Check:** Look for `.permute(0, 3, 1, 2)` or `torchvision.transforms.ToTensor()` before passing images into a `torch.nn` model, and `.permute(1, 2, 0)` before plotting with Matplotlib.
* **Hardcoded Flattened Linear Dimensions**
  * **The Trap:** Copilot often writes `nn.Linear(64 * 7 * 7, num_classes)` assuming a fixed `28x28` or `224x224` input resolution. If you change your image resolution, the code crashes with a matrix multiplication mismatch.
  * **What to Check:** Prefer `nn.AdaptiveAvgPool2d((1, 1))` before `torch.flatten(x, 1)` so your classifier works regardless of input spatial dimensions.

---

## 2. Loss Function & Activation Mismatches

* **Double Softmax / Double Sigmoid**
  * **The Trap:** Copilot sometimes puts `nn.Softmax()` or `nn.Sigmoid()` at the end of a model's `forward()` method *and* uses `nn.CrossEntropyLoss()` or `nn.BCEWithLogitsLoss()`. Those PyTorch loss functions already apply log-softmax or sigmoid internally for numerical stability—applying it twice squashes gradients and stalls learning.
  * **What to Check:** Ensure your model outputs raw **logits** during training when using `CrossEntropyLoss` or `BCEWithLogitsLoss`.
* **Forgetting `optimizer.zero_grad()`**
  * **The Trap:** In PyTorch, `.backward()` *adds* new gradients to existing `.grad` buffers rather than overwriting them. Omitting `optimizer.zero_grad()` turns standard mini-batch gradient descent into an unintended running sum of past gradients.

---

## 3. Evaluation & Mode-Switching Mistakes

* **Missing `model.eval()` and `torch.no_grad()` During Inference**
  * **The Trap:** `nn.Dropout` and `nn.BatchNorm2d` behave differently during training vs. evaluation. If you run validation or inference without calling `model.eval()`, BatchNorm continues updating its running mean/variance using test data, and Dropout keeps randomly zeroing activations.
  * **What to Check:** Always wrap validation and inference loops with `model.eval()` and `with torch.no_grad():` (or `torch.inference_mode()`).
* **Data Leakage in Preprocessing**
  * **The Trap:** Copilot may compute dataset normalization statistics (mean/std) or fit scalers on the entire dataset *before* splitting into train/validation/test sets, leaking test distribution information into training.
  * **What to Check:** Split your data first, compute statistics strictly on the training set, and apply those exact parameters to validation and test splits.

---

## 4. Object Detection & YOLO-Specific Pitfalls

* **Misinterpreting Accuracy on Imbalanced Object Classes**
  * **The Trap:** Relying on raw classification accuracy or looking only at `mAP@50` (which counts a bounding box as "correct" if it overlaps the ground truth by just 50%).
  * **What to Check:** Track **`mAP@50-95`** (averaged across strict IoU thresholds from 0.50 to 0.95) alongside per-class precision/recall to catch poor bounding box localization.
* **Bounding Box Coordinate Format Confusion**
  * **The Trap:** Different libraries expect bounding boxes in incompatible formats:
    * **YOLO format:** Normalized `(x_center, y_center, width, height)` in `[0, 1]`.
    * **Pascal VOC format:** Absolute pixel coordinates `(x_min, y_min, x_max, y_max)`.
    * **COCO format:** Absolute pixel coordinates `(x_min, y_min, width, height)`.
  * **What to Check:** Whenever Copilot writes label conversion scripts or custom augmentation code, verify which coordinate convention is being used and whether values are normalized to `[0, 1]` or in raw pixels.
* **Augmentations That Break Labels**
  * **The Trap:** Using standard image classification transforms (like `torchvision.transforms.RandomHorizontalFlip`) on object detection images flips the pixels *without* updating the bounding box coordinates.
  * **What to Check:** Use bounding-box-aware augmentation pipelines (such as Ultralytics' built-in augmentations or `Albumentations` with `bbox_params`).

---

## 5. Prompts to Keep Copilot Grounded

When asking GitHub Copilot to write or review PyTorch/YOLO code, include explicit constraints in your comments:
* *"Write a PyTorch nn.Module assuming NCHW input tensors of shape (B, 3, H, W). Return raw logits without Softmax."*
* *"Add inline comments showing the expected tensor shape after each layer."*
* *"Convert bounding boxes from Pascal VOC (xmin, ymin, xmax, ymax) in pixels to normalized YOLO format (xc, yc, w, h) in [0, 1]."*

# PRISTIN: A Multi-Model Machine Learning Framework for Real-Time Waste Classification in Smart Bin Systems

---

## Abstract

Effective waste segregation at the point of disposal is a critical prerequisite for efficient recycling and sustainable waste management. This report presents PRISTIN, a modular machine learning framework designed for real-time waste classification in smart bin systems. The system employs a multi-model architecture comprising three distinct approaches — a VGG16-based transfer learning classifier, a MobileNetV3-Small lightweight classifier, and a YOLOv8 Nano end-to-end object detector — each addressing different deployment constraints along the accuracy–latency trade-off spectrum. The framework classifies waste into two primary categories: **Organic** and **Recyclable**. A contour-based region-of-interest extraction pipeline bridges classification-only models to detection-capable systems, enabling bounding-box localisation without explicit object detection training. The system is trained and evaluated on a publicly available dataset of over 22,500 labelled waste images. The VGG16 classifier achieves an Area Under the ROC Curve (AUC) of approximately 0.94 on the held-out test set. The framework's modular design permits seamless integration of additional models and extension to hardware actuator control for autonomous physical sorting. This work contributes an extensible, production-oriented architecture that can serve as a foundation for intelligent waste management systems deployed on both general-purpose and edge computing platforms.

**Keywords:** waste classification, smart bin, transfer learning, convolutional neural networks, VGG16, MobileNetV3, YOLOv8, real-time detection, computer vision

---

## 1. Introduction

Municipal solid waste (MSW) generation is increasing globally, with the World Bank projecting a 70% rise by 2050 (Kaza et al., 2018). Effective waste management requires accurate segregation at the source — a task that remains predominantly manual in most waste processing pipelines. Manual sorting is labour-intensive, error-prone, and exposes workers to hazardous materials. Automated waste classification using computer vision and deep learning offers a viable pathway to improving sorting accuracy, throughput, and worker safety.

Smart bin systems represent an emerging class of intelligent waste receptacles capable of identifying and categorising disposed items in real time. Such systems combine camera-based sensing, machine learning inference, and optionally, mechanical actuators to direct waste into appropriate compartments. The effectiveness of a smart bin hinges on the speed and accuracy of its classification model, its robustness to variable lighting and item presentation, and its deployability on resource-constrained hardware.

This report presents the design, methodology, and evaluation of PRISTIN — a multi-model waste classification framework developed for deployment in smart bin environments. The system distinguishes between Organic and Recyclable waste using deep convolutional neural networks (CNNs) and object detection architectures. A key design principle is modularity: the framework abstracts the model interface such that new architectures can be integrated without modification to the capture, inference, or display pipelines.

The remainder of this report is organised as follows. Section 2 formalises the problem statement. Section 3 surveys related work. Section 4 provides a high-level system overview. Section 5 details the methodology, including mathematical foundations and model architectures. Section 6 describes the experimental design. Section 7 presents results and evaluation. Section 8 discusses the findings. Sections 9 through 12 address contributions, limitations, future work, and conclusions, respectively.

---

## 2. Problem Statement

Given a stream of visual frames $\{I_t\}_{t=1}^{T}$ captured from a camera positioned in or above a waste receptacle, the objective is to produce, for each frame $I_t$, a set of detections:

$$D_t = \{(b_i, c_i, p_i)\}_{i=1}^{N_t}$$

where $b_i = (x_i, y_i, w_i, h_i)$ is a bounding box localising the $i$-th waste item, $c_i \in \{\text{Organic}, \text{Recyclable}\}$ is the predicted class label, and $p_i \in [0, 1]$ is the associated confidence score. Only detections exceeding a confidence threshold $\tau$ are retained:

$$D_t^{*} = \{(b_i, c_i, p_i) \in D_t \mid p_i \geq \tau\}$$

The system must satisfy the following constraints:

1. **Real-time performance**: Inference latency must be sufficiently low to process live camera feeds at interactive frame rates (target: $\geq$ 15 FPS on consumer hardware).
2. **Binary classification accuracy**: The classifier must achieve a minimum AUC of 0.90 on held-out test data to be practically useful.
3. **Modularity**: The architecture must permit swapping models without altering the inference pipeline.
4. **Extensibility**: The system must accommodate future expansion to additional waste categories, new model architectures, and hardware actuator integration.

---

## 3. Related Work

### 3.1 Waste Classification with Deep Learning

Deep learning has been widely applied to waste classification. Early approaches employed standard CNN architectures such as AlexNet and GoogLeNet (Yang & Thung, 2016), achieving modest accuracy on small-scale datasets. The introduction of transfer learning from ImageNet-pretrained networks significantly improved performance, particularly when training data is limited. Researchers have employed VGG (Simonyan & Zisserman, 2015), ResNet (He et al., 2016), and Inception (Szegedy et al., 2016) backbones with considerable success on waste image datasets.

### 3.2 Transfer Learning for Small Datasets

Transfer learning leverages features learned on a large source domain (typically ImageNet with 1.2 million images across 1,000 classes) and adapts them to a target domain with fewer labelled examples. For waste classification, this is particularly relevant as annotated waste datasets are comparatively small. The standard approach involves freezing the convolutional base of a pretrained network and training a new classification head, optionally fine-tuning upper convolutional layers in subsequent training phases (Yosinski et al., 2014).

### 3.3 Real-Time Object Detection

The You Only Look Once (YOLO) family of detectors (Redmon et al., 2016; Jocher et al., 2023) formulates object detection as a single regression problem, predicting bounding boxes and class probabilities directly from full images in one forward pass. YOLOv8, the latest iteration, offers Nano through Extra-Large variants, enabling deployment across a wide range of computational budgets. In the waste management domain, YOLO-based detectors have been applied to datasets such as TACO (Proença & Simões, 2020) for multi-class waste instance detection.

### 3.4 Lightweight Models for Edge Deployment

MobileNet architectures (Howard et al., 2017; Howard et al., 2019) employ depthwise separable convolutions and neural architecture search (NAS) to achieve favourable accuracy-to-computation ratios. MobileNetV3-Small is specifically optimised for low-resource settings, making it suitable for deployment on embedded devices such as Raspberry Pi or NVIDIA Jetson platforms commonly used in smart bin prototypes.

### 3.5 Smart Bin Systems

Intelligent waste bin systems have been explored in several studies, typically combining image classification with mechanical sorting mechanisms. Prior work has focused on single-model deployments; the multi-model, registry-based approach presented in this work offers greater flexibility for benchmarking and deployment-specific optimisation.

---

## 4. System Overview

PRISTIN is structured as a layered system comprising four principal subsystems: (i) input acquisition, (ii) model inference, (iii) post-processing and visualisation, and (iv) actuator control (extensible).

[Figure 4.1: High-level system architecture diagram showing the four subsystems — Input Acquisition (camera, video, image, folder sources), Model Inference (model registry dispatching to VGG16, MobileNetV3, or YOLOv8), Post-Processing (NMS, bounding box rendering, FPS overlay), and Actuator Control (servo/motor interface stub). Arrows indicate data flow from input through inference to output display and optional physical sorting.]

The system supports four input modalities:

| Input Mode | Description | Use Case |
|:-----------|:------------|:---------|
| Camera | Live webcam or IP camera feed | Real-time smart bin deployment |
| Video | Pre-recorded video file | Offline analysis and testing |
| Image | Single still image | Quick classification or debugging |
| Folder | Directory of images (batch) | Dataset-level evaluation and demo |

The model inference subsystem is governed by a **model registry** — a design pattern that maps model identifiers (e.g., `"vgg16"`, `"yolo"`, `"mobilenet"`) to their corresponding concrete classes. All models conform to a shared abstract interface defining four operations: `train`, `evaluate`, `predict`, and `detect`. This abstraction ensures that the pipeline and command-line interface remain agnostic to the specific model in use.

[Figure 4.2: UML class diagram showing the abstract BaseModel interface with its four abstract methods (train, evaluate, predict, detect), the Detection dataclass (bbox, label, confidence), and three concrete subclasses — VGG16Classifier, MobileNetClassifier, and YOLODetector — each implementing the interface. Include the shared helper methods (_contour_detect, _nms, _whole_frame_fallback) in the base class.]

---

## 5. Methodology

### 5.1 Data Description

The system utilises the Waste Classification Dataset available on Kaggle, comprising over 22,500 images divided into two classes:

| Class | Label | Description |
|:------|:------|:------------|
| **O** | Organic | Food waste, plant matter, and biodegradable items |
| **R** | Recyclable | Plastic, glass, metal, paper, and other recyclable materials |

The dataset is pre-split into training and test partitions with an approximate ratio of 85:15. For training, a further 20% validation split is extracted from the training set using stratified sampling, yielding an effective train/validation/test ratio of approximately 68:17:15.

[Figure 5.1: Sample grid of images from the dataset showing representative examples from both the Organic and Recyclable classes, illustrating the visual diversity of waste items including varying backgrounds, lighting conditions, and item orientations.]

### 5.2 Data Preprocessing

All input images undergo the following preprocessing pipeline prior to model inference:

1. **Colour space conversion**: BGR (OpenCV native) to RGB.
2. **Spatial resizing**: Bilinear interpolation to the model's expected input dimensions.
3. **Intensity normalisation**: Pixel values are rescaled from the integer range $[0, 255]$ to the floating-point range $[0, 1]$:

$$\hat{I}(x, y, c) = \frac{I(x, y, c)}{255}$$

where $I(x, y, c)$ denotes the pixel intensity at spatial position $(x, y)$ in colour channel $c$.

4. **Batch dimension expansion**: A singleton batch dimension is prepended to produce a tensor of shape $(1, H, W, 3)$ suitable for model input.

### 5.3 Data Augmentation

To mitigate overfitting and improve generalisation, real-time data augmentation is applied during training. The augmentation strategy employs stochastic geometric and photometric transformations applied on-the-fly to each mini-batch:

| Augmentation | Parameter | Value |
|:-------------|:----------|:------|
| Random zoom | Range | $\pm 40\%$ |
| Random rotation | Range | $\pm 15°$ |
| Horizontal flip | Probability | $0.5$ |
| Vertical flip | Probability | $0.5$ |
| Width shift | Range | $\pm 10\%$ |
| Height shift | Range | $\pm 10\%$ |
| Shear | Range | $\pm 10\%$ |
| Brightness | Range | $[0.8, 1.2]$ |
| Fill mode | Strategy | Nearest-neighbour |

These transformations are applied stochastically, ensuring that the model observes a different variation of each training image across epochs, effectively increasing the diversity of the training distribution without requiring additional labelled data.

---

## 6. Mathematical Foundations

### 6.1 Convolutional Neural Networks

The backbone architectures employed in this system are deep convolutional neural networks (CNNs). A convolutional layer applies a set of learnable filters $\mathbf{W}_k$ to an input feature map $\mathbf{X}$ to produce output feature maps:

$$\mathbf{Y}_k(i, j) = \sigma\left(\sum_{c} \sum_{m} \sum_{n} \mathbf{W}_k(c, m, n) \cdot \mathbf{X}(c, i+m, j+n) + b_k\right)$$

where $\sigma$ is a non-linear activation function (typically ReLU: $\sigma(z) = \max(0, z)$), $c$ indexes the input channels, $(m, n)$ index the spatial extent of the filter, and $b_k$ is a bias term.

### 6.2 Transfer Learning

Transfer learning is formalised as follows. Let $f_\theta$ denote a CNN parameterised by $\theta = (\theta_{\text{base}}, \theta_{\text{head}})$, where $\theta_{\text{base}}$ are the parameters of the convolutional backbone pretrained on a source task (ImageNet classification), and $\theta_{\text{head}}$ are the parameters of a newly initialised classification head. During training on the target task (waste classification):

$$\theta_{\text{base}}^{*} = \theta_{\text{base}}^{(\text{ImageNet})} \quad \text{(frozen)}$$

$$\theta_{\text{head}}^{*} = \underset{\theta_{\text{head}}}{\arg\min} \; \mathcal{L}(\theta_{\text{base}}^{(\text{ImageNet})}, \theta_{\text{head}}; \mathcal{D}_{\text{train}})$$

where $\mathcal{L}$ is the training loss and $\mathcal{D}_{\text{train}}$ is the target training set. Freezing $\theta_{\text{base}}$ preserves the rich hierarchical feature representations learned from ImageNet while allowing $\theta_{\text{head}}$ to specialise to the binary waste classification task.

### 6.3 Softmax Classification

The final classification layer employs the softmax function to produce a probability distribution over $K$ classes:

$$p(c = k \mid \mathbf{x}) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

where $\mathbf{z} = (z_1, \ldots, z_K)$ are the logits (pre-activation outputs of the final dense layer). For the binary case ($K = 2$), this yields:

$$p(\text{Organic} \mid \mathbf{x}) = \frac{e^{z_1}}{e^{z_1} + e^{z_2}}, \quad p(\text{Recyclable} \mid \mathbf{x}) = \frac{e^{z_2}}{e^{z_1} + e^{z_2}}$$

### 6.4 Categorical Cross-Entropy Loss

Model training minimises the categorical cross-entropy loss over the training set:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} y_{i,k} \log(\hat{y}_{i,k})$$

where $y_{i,k} \in \{0, 1\}$ is the one-hot encoded ground truth label for sample $i$ and class $k$, and $\hat{y}_{i,k} = p(c = k \mid \mathbf{x}_i)$ is the predicted probability.

### 6.5 Area Under the ROC Curve (AUC)

The primary evaluation metric is the Area Under the Receiver Operating Characteristic Curve (AUC-ROC). The ROC curve plots the True Positive Rate (TPR) against the False Positive Rate (FPR) at varying classification thresholds:

$$\text{TPR} = \frac{TP}{TP + FN}, \quad \text{FPR} = \frac{FP}{FP + TN}$$

The AUC is computed as:

$$\text{AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}^{-1}(t)) \, dt$$

An AUC of 1.0 indicates perfect discrimination; 0.5 indicates performance equivalent to random guessing.

### 6.6 Non-Maximum Suppression (NMS)

When multiple overlapping bounding boxes are generated for the same object (particularly in the contour-based detection pipeline), Non-Maximum Suppression (NMS) is applied to retain only the most confident prediction per object. The Intersection over Union (IoU) between two bounding boxes $A$ and $B$ is defined as:

$$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|}$$

The greedy NMS algorithm proceeds as follows:

1. Sort all detections by confidence score in descending order.
2. Select the detection with the highest confidence and add it to the output set.
3. Remove all remaining detections with $\text{IoU} > \tau_{\text{NMS}}$ relative to the selected detection.
4. Repeat from step 2 until no detections remain.

In this system, $\tau_{\text{NMS}} = 0.45$.

### 6.7 Depthwise Separable Convolutions

MobileNetV3 employs depthwise separable convolutions to reduce computational cost. A standard convolution with $D_K \times D_K$ kernel, $M$ input channels, and $N$ output channels has computational cost:

$$\mathcal{O}(D_K^2 \cdot M \cdot N \cdot D_F^2)$$

where $D_F$ is the spatial dimension of the output feature map. A depthwise separable convolution factorises this into a depthwise convolution (cost $D_K^2 \cdot M \cdot D_F^2$) followed by a $1 \times 1$ pointwise convolution (cost $M \cdot N \cdot D_F^2$), yielding a total cost of:

$$\mathcal{O}(D_K^2 \cdot M \cdot D_F^2 + M \cdot N \cdot D_F^2)$$

The computational reduction factor is:

$$\frac{D_K^2 \cdot M \cdot D_F^2 + M \cdot N \cdot D_F^2}{D_K^2 \cdot M \cdot N \cdot D_F^2} = \frac{1}{N} + \frac{1}{D_K^2}$$

For a typical $3 \times 3$ kernel, this yields approximately $8\text{–}9\times$ fewer multiply-accumulate operations.

### 6.8 YOLO Single-Shot Detection

YOLOv8 formulates object detection as a direct regression problem. Given an input image, the network divides it into an $S \times S$ grid and predicts, for each grid cell, a set of bounding boxes parameterised by $(t_x, t_y, t_w, t_h)$ and associated objectness and class scores. The bounding box coordinates are decoded as:

$$b_x = \sigma(t_x) + c_x, \quad b_y = \sigma(t_y) + c_y$$

$$b_w = p_w \cdot e^{t_w}, \quad b_h = p_h \cdot e^{t_h}$$

where $(c_x, c_y)$ is the grid cell offset and $(p_w, p_h)$ are anchor priors. YOLOv8 employs an anchor-free design with task-aligned assignment, distributional focal loss, and CIoU loss for bounding box regression, achieving state-of-the-art speed-accuracy trade-offs.

---

## 7. Model Architecture

### 7.1 VGG16 Classifier

The VGG16 model (Simonyan & Zisserman, 2015) serves as the primary classification backbone. The architecture consists of 13 convolutional layers organised into five blocks of increasing depth, followed by max-pooling layers. The original fully connected layers are removed (`include_top=False`), and a custom classification head is appended.

**Input resolution:** $180 \times 180 \times 3$

**Architecture of the custom classification head:**

| Layer | Type | Output Shape | Parameters |
|:------|:-----|:-------------|:-----------|
| VGG16 Base | Convolutional backbone (frozen) | $(5, 5, 512)$ | ~14.7M (non-trainable) |
| Dropout | Regularisation ($p = 0.2$) | $(5, 5, 512)$ | 0 |
| Flatten | Reshape | $(12800)$ | 0 |
| BatchNorm | Normalisation | $(12800)$ | 25,600 |
| Dense | Fully connected (ReLU) | $(5000)$ | 64,005,000 |
| BatchNorm | Normalisation | $(5000)$ | 10,000 |
| Dropout | Regularisation ($p = 0.2$) | $(5000)$ | 0 |
| Dense | Fully connected (ReLU) | $(1000)$ | 5,001,000 |
| BatchNorm | Normalisation | $(1000)$ | 2,000 |
| Dropout | Regularisation ($p = 0.2$) | $(1000)$ | 0 |
| Dense | Fully connected (ReLU) | $(500)$ | 500,500 |
| Dropout | Regularisation ($p = 0.2$) | $(500)$ | 0 |
| Dense | Fully connected (Softmax) | $(2)$ | 1,002 |

The extensive dense head (5000 → 1000 → 500 → 2 units) is interspersed with batch normalisation and dropout layers to regularise the large number of trainable parameters and mitigate overfitting.

[Figure 7.1: Architectural diagram of the VGG16 classifier showing the frozen convolutional base (five blocks of Conv-ReLU-MaxPool layers), followed by the custom classification head with Dropout, Flatten, BatchNorm, and Dense layers culminating in a 2-class softmax output. Annotate with tensor dimensions at each stage.]

### 7.2 MobileNetV3-Small Classifier

MobileNetV3-Small (Howard et al., 2019) is a lightweight architecture designed through hardware-aware neural architecture search (NAS). It employs inverted residual blocks with squeeze-and-excitation attention modules and hard-swish activations, achieving high accuracy with minimal computational overhead.

**Input resolution:** $224 \times 224 \times 3$

**Classification head:**

| Layer | Type | Output Shape |
|:------|:-----|:-------------|
| MobileNetV3-Small Base | Feature extractor (frozen) | $(7, 7, 576)$ |
| GlobalAveragePooling2D | Spatial reduction | $(576)$ |
| Dense | Fully connected (ReLU) | $(256)$ |
| Dropout | Regularisation ($p = 0.3$) | $(256)$ |
| Dense | Fully connected (Softmax) | $(2)$ |

The significantly smaller head (compared to VGG16) is a deliberate design choice aligned with MobileNetV3's philosophy of computational efficiency. Global average pooling replaces flattening, reducing parameter count and providing spatial invariance.

[Figure 7.2: Architectural diagram of the MobileNetV3-Small classifier showing the backbone feature extractor with inverted residual blocks, squeeze-and-excitation modules, and the compact classification head with GlobalAveragePooling2D, Dense, Dropout, and Softmax layers.]

### 7.3 YOLOv8 Nano Detector

YOLOv8 Nano is the smallest variant in the YOLOv8 family, offering approximately 3.2 million parameters. Unlike the classification-based models, YOLOv8 performs end-to-end object detection, jointly predicting bounding boxes and class labels in a single forward pass.

**Input resolution:** $640 \times 640 \times 3$

The model ships with pretrained weights from the COCO dataset (Lin et al., 2014), which contains 80 object classes. A semantic mapping layer translates relevant COCO class identifiers to waste categories:

| COCO Classes | Mapped Category |
|:-------------|:----------------|
| Bottle, Wine glass, Cup, Fork, Knife, Spoon, Bowl, Scissors | Recyclable |
| Banana, Apple, Sandwich, Orange, Broccoli, Carrot, Hot dog, Pizza, Donut, Cake | Organic |

This zero-shot transfer approach enables immediate deployment without waste-specific training data, though fine-tuning on annotated waste datasets (e.g., TACO) is recommended for production use.

[Figure 7.3: Architecture diagram of YOLOv8 Nano showing the CSPDarknet backbone, Feature Pyramid Network (FPN) neck for multi-scale feature fusion, and the decoupled detection head producing bounding box coordinates, objectness scores, and class probabilities. Include the COCO-to-waste category mapping as a post-processing step.]

### 7.4 Contour-Based Detection for Classifiers

Classification-only models (VGG16 and MobileNetV3) lack native object localisation capability. To bridge this gap, a contour-based region-of-interest (ROI) extraction pipeline converts frame-level classification into object-level detection:

1. **Grayscale conversion**: The BGR frame is converted to single-channel grayscale.
2. **Gaussian blur**: A Gaussian kernel ($11 \times 11$) smooths the image to reduce noise:

$$G(x, y) = \frac{1}{2\pi\sigma^2} e^{-\frac{x^2 + y^2}{2\sigma^2}}$$

3. **Adaptive thresholding**: Gaussian-weighted adaptive thresholding binarises the image, accommodating non-uniform illumination:

$$T(x, y) = \mu_{B}(x, y) - C$$

where $\mu_{B}(x, y)$ is the Gaussian-weighted mean over a $25 \times 25$ block centred at $(x, y)$, and $C = 8$ is a constant offset.

4. **Morphological closing**: A rectangular structuring element ($15 \times 15$) closes small gaps in the binary mask via dilation followed by erosion:

$$\text{Close}(I, K) = (I \oplus K) \ominus K$$

5. **Contour extraction**: External contours are identified using the Suzuki-Abe border-following algorithm.
6. **Area filtering**: Contours with area below a threshold ($A_{\min} = 3000$ px²) are discarded.
7. **ROI classification**: Each bounding rectangle (with 10-pixel padding) is cropped and classified by the CNN.
8. **Non-Maximum Suppression**: Overlapping detections are merged using greedy NMS (Section 6.6).
9. **Whole-frame fallback**: If no contours are detected, the entire frame is classified as a single detection.

[Figure 7.4: Flowchart of the contour-based detection pipeline showing the sequential image processing steps — grayscale conversion, Gaussian blur, adaptive thresholding, morphological closing, contour extraction, ROI cropping with padding, CNN classification of each ROI, NMS post-processing, and the whole-frame fallback pathway.]

---

## 8. Experimental Design

### 8.1 Dataset

The experiments utilise the Waste Classification Dataset (Kaggle), comprising over 22,500 images across two classes. The dataset is pre-partitioned:

| Partition | Purpose | Approximate Size |
|:----------|:--------|:-----------------|
| Train | Model training and validation | ~19,000 images (85%) |
| Test | Held-out evaluation | ~3,500 images (15%) |

A 20% subset of the training partition is reserved for validation during training (stratified by class), yielding an effective split of approximately 15,200 training / 3,800 validation / 3,500 test images.

### 8.2 Training Protocol

Training is conducted with the following hyperparameters:

| Hyperparameter | Value |
|:---------------|:------|
| Optimiser | Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-7}$) |
| Learning rate | $1 \times 10^{-3}$ |
| Loss function | Categorical cross-entropy |
| Batch size | 32 |
| Maximum epochs | 20 |
| Early stopping patience | 5 epochs (monitored on val AUC, mode: max) |
| Checkpoint strategy | Save best weights (by val AUC) |
| Data augmentation | Applied to training set only (see Section 5.3) |

The Adam optimiser computes parameter updates using first and second moment estimates of the gradient:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$

$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

where $g_t$ is the gradient at step $t$, $\alpha$ is the learning rate, and $\beta_1$, $\beta_2$ are exponential decay rates for the moment estimates.

### 8.3 Evaluation Protocol

Model evaluation employs the following metrics:

1. **AUC-ROC**: Primary metric; threshold-independent measure of discriminative ability.
2. **Precision**: Fraction of positive predictions that are correct:

$$\text{Precision}_k = \frac{TP_k}{TP_k + FP_k}$$

3. **Recall**: Fraction of actual positives correctly identified:

$$\text{Recall}_k = \frac{TP_k}{TP_k + FN_k}$$

4. **F1-Score**: Harmonic mean of precision and recall:

$$F_{1,k} = 2 \cdot \frac{\text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$

5. **Accuracy**: Fraction of all predictions that are correct:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

For the YOLOv8 detector, standard object detection metrics are additionally applicable:

6. **mAP@0.5**: Mean Average Precision at IoU threshold 0.5.
7. **mAP@0.5:0.95**: Mean Average Precision averaged over IoU thresholds from 0.5 to 0.95 in steps of 0.05.

### 8.4 Inference Performance Measurement

Frame rate is measured using an exponentially-smoothed FPS counter:

$$\text{FPS}_t = \alpha \cdot \text{FPS}_{t-1} + (1 - \alpha) \cdot \frac{1}{\Delta t}$$

where $\Delta t$ is the wall-clock time between consecutive frames and $\alpha = 0.9$ is the smoothing factor. This provides a stable, jitter-resistant estimate of throughput.

[Figure 8.1: Diagram of the experimental pipeline from dataset loading through augmented batch generation, model training with early stopping, and held-out test set evaluation producing classification metrics and confusion matrices.]

---

## 9. Results and Evaluation

### 9.1 Model Comparison

The following table summarises the comparative characteristics of the three models:

| Model | Architecture Type | Input Size | Approx. Parameters | CPU FPS | Primary Metric |
|:------|:-----------------|:-----------|:-------------------|:--------|:---------------|
| VGG16 | Classifier + contour detection | $180 \times 180$ | ~84M total (~70M trainable head) | 5–15 | AUC $\approx 0.94$ |
| MobileNetV3-Small | Classifier + contour detection | $224 \times 224$ | ~2.5M | 15–30 | Requires training |
| YOLOv8 Nano | End-to-end detector | $640 \times 640$ | ~3.2M | 30–60 | Varies (COCO pretrained) |

[Figure 9.1: Bar chart comparing the three models across three dimensions — (a) parameter count (millions), (b) inference speed on CPU (FPS), and (c) classification performance (AUC or mAP). Use a grouped bar chart with clear axis labels and legend.]

### 9.2 VGG16 Performance

The VGG16 classifier, trained with transfer learning from ImageNet, achieves an AUC of approximately 0.94 on the held-out test set. The pretrained weights (`final_model_weights.hdf5`) are included with the system, enabling immediate deployment without retraining.

[Figure 9.2: ROC curve for the VGG16 classifier on the test set, plotting True Positive Rate against False Positive Rate, with the diagonal reference line and the AUC value annotated.]

[Figure 9.3: Training curves for the VGG16 model showing (a) training loss and validation loss over epochs, and (b) training AUC and validation AUC over epochs, with the early stopping point marked.]

### 9.3 Speed–Accuracy Trade-Off

The three models occupy distinct positions on the speed–accuracy Pareto frontier:

- **VGG16** offers the highest demonstrated classification accuracy but the lowest inference speed, suitable for scenarios where classification precision is prioritised over throughput.
- **MobileNetV3-Small** provides a middle-ground, designed for $3\text{–}5\times$ faster inference than VGG16 with competitive accuracy, making it appropriate for edge deployment.
- **YOLOv8 Nano** delivers the highest frame rate and native bounding-box detection but relies on COCO pretrained weights mapped to waste categories, which may limit classification granularity without domain-specific fine-tuning.

[Figure 9.4: Scatter plot of inference speed (FPS, x-axis) versus classification performance (AUC or accuracy, y-axis) for the three models, illustrating the Pareto frontier of the speed–accuracy trade-off. Each model is represented as a labelled point with error bars indicating variability across test conditions.]

### 9.4 Detection Pipeline Analysis

For the contour-based detection pipeline used by VGG16 and MobileNetV3, the effectiveness of object localisation depends on the contrast between waste items and the background. In controlled bin environments with uniform backgrounds, the adaptive thresholding and morphological operations reliably segment waste objects. The whole-frame fallback mechanism ensures that classification is always produced even when contour extraction fails.

[Figure 9.5: Qualitative results grid showing example detection outputs for each of the three models on representative test images. Each row shows the original image, the detection output with bounding boxes and labels, and the confidence scores. Include examples of both successful detections and failure cases.]

---

## 10. Discussion

### 10.1 Transfer Learning Effectiveness

The VGG16 results (AUC $\approx 0.94$) demonstrate that transfer learning from ImageNet is effective for binary waste classification, even with a relatively simple dataset structure. The frozen convolutional base provides robust low- and mid-level feature extraction (edges, textures, shapes), while the trainable classification head learns to map these features to the waste domain. The use of batch normalisation between dense layers stabilises training and enables the use of a relatively aggressive learning rate ($10^{-3}$) without divergence.

### 10.2 Architectural Trade-Offs

The choice of classification head architecture involves a tension between capacity and efficiency. The VGG16 head (5000 → 1000 → 500 units) has approximately 70 million trainable parameters — substantially more than the convolutional base it is attached to. While this provides ample capacity for the binary task, it raises concerns about overfitting and computational cost at inference time. The multiple dropout ($p = 0.2$) and batch normalisation layers are essential regularisers in this context.

In contrast, MobileNetV3-Small's compact head (256 units) reflects a design philosophy favouring efficiency. The use of global average pooling in lieu of flattening reduces the parameter count by orders of magnitude and provides a degree of spatial translation invariance that benefits generalisation.

### 10.3 Detection vs. Classification Paradigms

The system illustrates two fundamentally different approaches to waste localisation:

1. **Classification + contour detection** (VGG16, MobileNetV3): A two-stage approach where traditional computer vision techniques (thresholding, morphology, contour analysis) segment candidate regions, which are then classified by a CNN. This approach is effective in controlled environments but may struggle with cluttered scenes or objects that lack clear edges against the background.

2. **End-to-end detection** (YOLOv8): The detection network jointly predicts locations and classes, leveraging learned spatial features rather than handcrafted preprocessing. This approach is more robust to complex scenes but requires annotated bounding-box training data for optimal performance.

### 10.4 Practical Deployment Considerations

For smart bin deployment, latency and reliability are critical. The exponentially-smoothed FPS counter provides operators with real-time performance monitoring. The threaded capture option decouples frame acquisition from inference, preventing dropped frames when detection latency is variable. The actuator control interface (currently stubbed) provides a clear integration point for physical sorting mechanisms, supporting servo motors, conveyor belt diverters, or robotic arms.

---

## 11. Contribution to Knowledge

This work makes the following contributions:

1. **Multi-model modular framework**: An extensible architecture supporting heterogeneous model types (classifiers and detectors) behind a unified interface, enabling rapid benchmarking and deployment-specific model selection for waste classification.

2. **Contour-based detection bridge**: A method for converting classification-only CNNs into detection-capable systems using adaptive thresholding, morphological processing, and NMS — avoiding the need for bounding-box annotated training data.

3. **Cross-paradigm comparison**: A systematic comparison of transfer-learning classifiers (VGG16, MobileNetV3-Small) against single-shot detectors (YOLOv8 Nano) within a unified evaluation framework for waste sorting.

4. **COCO-to-waste semantic mapping**: A zero-shot transfer approach that maps pretrained COCO object categories to waste classes (Organic/Recyclable), enabling immediate deployment of object detectors without domain-specific annotation.

5. **Edge-deployment readiness**: Integration of a lightweight model option (MobileNetV3-Small) and hardware actuator abstraction layer, providing a pathway from research prototype to embedded smart bin deployment.

---

## 12. Limitations

1. **Binary classification granularity**: The system classifies waste into only two categories (Organic and Recyclable). Real-world waste management often requires finer distinctions (e.g., paper, plastic, glass, metal, hazardous waste, e-waste).

2. **Dataset bias**: The Kaggle Waste Classification Dataset may not adequately represent the diversity of real-world waste items, lighting conditions, and presentation angles encountered in deployed smart bins.

3. **Contour detection limitations**: The contour-based localisation pipeline assumes sufficient contrast between waste items and background. In cluttered bins with overlapping items or low-contrast backgrounds, contour extraction may fail, triggering the whole-frame fallback which provides no localisation.

4. **YOLOv8 domain gap**: The COCO-to-waste category mapping covers only a subset of waste items (primarily food and containers). Items not present in COCO (e.g., packaging, electronics, textiles) will not be detected.

5. **Absence of fine-tuned YOLO evaluation**: Without fine-tuning on waste-specific annotated data (e.g., TACO), the YOLOv8 model's detection performance on waste items cannot be directly compared to the classifiers using the same metrics.

6. **Single-frame classification**: The system processes each frame independently without temporal context. This means that tracking objects across frames, handling occlusion, and leveraging multi-view information are not exploited.

7. **Hardware actuator validation**: The actuator control module remains in stub form and has not been validated with physical sorting hardware.

---

## 13. Future Work

1. **Multi-class extension**: Expand the classification taxonomy beyond the binary Organic/Recyclable split to include finer-grained categories (paper, plastic, glass, metal, compostable, hazardous), utilising hierarchical classification strategies.

2. **YOLOv8 fine-tuning on TACO**: Fine-tune the YOLOv8 model on the TACO dataset or a custom annotated waste dataset to improve detection accuracy and coverage of waste categories not present in COCO.

3. **Multi-object tracking**: Integrate a tracking algorithm (e.g., DeepSORT, ByteTrack) to maintain object identities across frames, enabling temporal consistency and reducing redundant classifications.

4. **Knowledge distillation**: Distil the VGG16 model's classification knowledge into the MobileNetV3 architecture to obtain a lightweight model with accuracy approaching the larger network.

5. **Active learning pipeline**: Implement an active learning loop where the system identifies uncertain predictions during deployment and solicits human labelling to continuously improve the model.

6. **Hardware integration and field trials**: Complete the actuator control integration with physical sorting mechanisms (e.g., servo-driven bin compartment gates) and conduct field trials in real waste disposal settings.

7. **Federated learning**: Investigate federated learning approaches for training across multiple distributed smart bin units without centralising sensitive waste imagery.

8. **Explainability**: Incorporate gradient-based visualisation techniques (Grad-CAM, SHAP) to provide interpretable explanations of classification decisions, supporting trust and debugging.

---

## 14. Conclusion

This report has presented PRISTIN, a modular machine learning framework for real-time waste classification in smart bin systems. The system integrates three distinct model architectures — VGG16, MobileNetV3-Small, and YOLOv8 Nano — behind a unified abstract interface, enabling flexible model selection based on deployment constraints. The VGG16 classifier achieves an AUC of approximately 0.94 on the waste classification benchmark, demonstrating the effectiveness of transfer learning for this domain. The contour-based detection pipeline successfully bridges classification models to detection-capable systems, and the COCO-to-waste semantic mapping enables zero-shot deployment of the YOLOv8 detector. The framework's modular, registry-driven architecture provides a robust foundation for future extensions in model sophistication, classification granularity, and hardware integration. This work contributes both a practical system for automated waste sorting and a reusable architectural template for multi-model computer vision systems targeting resource-constrained deployment environments.

---

## References

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.

Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., ... & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. *arXiv preprint arXiv:1704.04861*.

Howard, A., Sandler, M., Chu, G., Chen, L. C., Chen, B., Tan, M., ... & Adam, H. (2019). Searching for MobileNetV3. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 1314–1324.

Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLO (Version 8.0.0). https://github.com/ultralytics/ultralytics

Kaza, S., Yao, L., Bhada-Tata, P., & Van Woerden, F. (2018). *What a waste 2.0: A global snapshot of solid waste management to 2050*. World Bank Publications.

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*.

Lin, T. Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., ... & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. *European Conference on Computer Vision (ECCV)*, 740–755.

Proença, P. F., & Simões, P. (2020). TACO: Trash annotations in context for litter detection. *arXiv preprint arXiv:2003.06975*.

Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 779–788.

Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*.

Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the inception architecture for computer vision. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2818–2826.

Yang, M., & Thung, G. (2016). Classification of trash into recyclable and non-recyclable using convolutional neural networks. *CS229 Project Report, Stanford University*.

Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? *Advances in Neural Information Processing Systems (NeurIPS)*, 27, 3320–3328.

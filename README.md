# 🩻 Medical MNIST Classification

This project started as a simple CNN project, using Kaggle Medical MNIST dataset (https://www.kaggle.com/datasets/andrewmvd/medical-mnist),
that contains medical images, in greyscale, of six anatomical categories: AbdomenCT, BreastMRI, CXR (Chest X-ray), ChestCT, Hand, and HeadCT.
The idea was to design a simple deep learning pipeline to classify medical images into the above categories. And it worked... a little too well to be true.

## 🔍 Data Preparation

The Medical MNIST dataset is a collection of around 10,000 grayscale images with $64 \times 64$ resolution, for each of six categories.
Since some images (especially those in the AbdomenCT category) have low contrast, first we tried some contrast enhancement techniques.
CLAHE worked good and contrast in images was more visible, so this transformation was added to each image in the dataset.
The data was split into training (70%), validation (10%), and testing (20%) sets.

## 🧮 Training

### First model
First model, SimpleCNN, was a lightweight architecture trained on $64 \times 64$ images, with very few convolutional layers, and standard ReLU activation function.
The result was that accuracy on the test set exceeded 98%, a little too good, which it was.
The first thing that was fishy was that images are really similar, so maybe model just memorized images. So we did some data cleaning. We implemented near-duplicate removal to
prevent the model from "memorizing" identical samples that might appear in training, validation and test sets, which would bump accuracy up.
That didn't do much for accuracy, it was still high. To test how good the model is beyond the standard test set, we introduced an "internet" dataset consisting of images sourced from the internet,
few images per class. This was a true test of generalization—the model’s ability to accurately classify medical images. And the model failed, it wasn't a complete failure,
but it failed on every AbdomenCT image, ChestCT wasn't great either, it even misclassified one HeadCT image. What was interesting is that CLAHE contrast enhancement
made the model generalize even worse, so we removed this transformation from the dataset. To check what the model is looking at in the images, we used Saliency Maps and Grad-CAM.
This was a great info source: https://christophm.github.io/interpretable-ml-book/pixel-attribution.html, and here is the repo used for Grad-CAM https://github.com/jacobgil/pytorch-grad-cam.
Using Saliency Maps and Grad-CAM, we discovered that SimpleCNN was relying on shortcuts, focusing on background pixels, corners, rather than the organs themselves.
For Hand images, it focused on the curve between the thumb and wrist. So the next idea was: what will happen if we provide the model with finer details and increase image resolution?

![ Saliency map for SimpleCNN model](./images/model_cnn64_vanilla_saliency.png)
![ Grad-CAM map for SimpleCNN model](./images/model_cnn64_loss_gradcam_saliency.png)

| FILENAME                  | PREDICTION           | ACTUAL          | RESULT     | CONFIDENCE   |
| :---                      | :---                 | :---            | :---       | :---         |
| AbdomenCT_1.jpeg          | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_2.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_3.jpeg          | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_4.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_5.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_6.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| BreastMRI_1.jpg           | BreastMRI            | BreastMRI       | ✅ MATCH    | 51.3%        |
| BreastMRI_2.jpg           | BreastMRI            | BreastMRI       | ✅ MATCH    | 100.0%       |
| ChestCT_1.jpg             | AbdomenCT            | ChestCT         | ❌ WRONG    | 84.5%        |
| ChestCT_2.jpg             | AbdomenCT            | ChestCT         | ❌ WRONG    | 93.8%        |
| ChestCT_3.png             | AbdomenCT            | ChestCT         | ❌ WRONG    | 100.0%       |
| ChestCT_4.png             | HeadCT               | ChestCT         | ❌ WRONG    | 100.0%       |
| ChestCT_5.jpg             | HeadCT               | ChestCT         | ❌ WRONG    | 100.0%       |
| ChestCT_6.jpg             | AbdomenCT            | ChestCT         | ❌ WRONG    | 100.0%       |
| CXR_1.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_2.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_3.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_4.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| Hand_1.jpg                | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| Hand_2.jpg                | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| Hand_3.jpeg               | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| HeadCT_1.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_2.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_3.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_4.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
---------------------------------------------------------------------------
Total Accuracy on Folder: 52.00%


### Second model
We increased the input resolution to $128 \times 128$ to provide the model with finer details. While the internet accuracy remained lower than the test set, Grad-CAM
showed the model began looking "deeper" into the image, focusing more on anatomy. The model SimpleCNN128 architecture was just SimpleCNN with an additional convolutional layer.
Increasing resolution helped, but the shallow architecture lacked the ability to distinguish complex anatomical structures.

![ Saliency map for SimpleCNN128 model](./images/model_cnn128_vanilla_saliency.png)
![ Grad-CAM map for SimpleCNN128 model](./images/model_cnn128_loss_gradcam_saliency.png)

| FILENAME                  | PREDICTION           | ACTUAL          | RESULT     | CONFIDENCE   |
| :---                      | :---                 | :---            | :---       | :---         |
| AbdomenCT_1.jpeg          | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_2.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_3.jpeg          | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_4.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 99.4%        |
| AbdomenCT_5.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_6.jpg           | AbdomenCT            | AbdomenCT       | ✅ MATCH    | 100.0%       |
| BreastMRI_1.jpg           | BreastMRI            | BreastMRI       | ✅ MATCH    | 99.5%        |
| BreastMRI_2.jpg           | BreastMRI            | BreastMRI       | ✅ MATCH    | 100.0%       |
| ChestCT_1.jpg             | AbdomenCT            | ChestCT         | ❌ WRONG    | 100.0%       |
| ChestCT_2.jpg             | HeadCT               | ChestCT         | ❌ WRONG    | 100.0%       |
| ChestCT_3.png             | CXR                  | ChestCT         | ❌ WRONG    | 75.9%        |
| ChestCT_4.png             | HeadCT               | ChestCT         | ❌ WRONG    | 100.0%       |
| ChestCT_5.jpg             | HeadCT               | ChestCT         | ❌ WRONG    | 99.9%        |
| ChestCT_6.jpg             | AbdomenCT            | ChestCT         | ❌ WRONG    | 100.0%       |
| CXR_1.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_2.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_3.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_4.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| Hand_1.jpg                | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| Hand_2.jpg                | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| Hand_3.jpeg               | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| HeadCT_1.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_2.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_3.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_4.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
---------------------------------------------------------------------------
Total Accuracy on Folder: 56.00%


### ResNet18 Transfer learning
To improve generalization, we transitioned to ResNet18, a deep residual network pre-trained on ImageNet. We increased image resolution to $224 \times 224$, since this is the resolution used in
ResNet18. We adjusted the learning rate so that changes are very slow for the pre-trained middle layers and faster for the new 1-channel (grayscale images) input layer and new classification head for six categories.
We monitored conv1 (early edges) and layer4 (deep concepts) to see how the model abstracts the data. We also checked the third convolutional layer to visualize the decision making regions.
Initial ResNet results showed overlapping regions, where different classes (like HeadCT and AbdomenCT) triggered similar regions, leading to confusion and misclassification. From the Grad-CAM,
we could see that the model didn't rely on shortcuts but was looking at the anatomy.

![ Saliency map for ResNet18 transfer learning model](./images/resnnet18_model_vanilla_saliency.png)
![ Grad-CAM map for ResNet18 transfer learning model](./images/resnnet18_model_loss_gradcam_saliency.png)

| FILENAME                  | PREDICTION           | ACTUAL          | RESULT     | CONFIDENCE   |
| :---                      | :---                 | :---            | :---       | :---         |
| AbdomenCT_1.jpeg          | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_2.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_3.jpeg          | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_4.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_5.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 63.2%        |
| AbdomenCT_6.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 97.6%        |
| BreastMRI_1.jpg           | BreastMRI            | BreastMRI       | ✅ MATCH    | 100.0%       |
| BreastMRI_2.jpg           | BreastMRI            | BreastMRI       | ✅ MATCH    | 100.0%       |
| ChestCT_1.jpg             | HeadCT               | ChestCT         | ❌ WRONG    | 60.3%        |
| ChestCT_2.jpg             | BreastMRI            | ChestCT         | ❌ WRONG    | 96.8%        |
| ChestCT_3.png             | BreastMRI            | ChestCT         | ❌ WRONG    | 99.4%        |
| ChestCT_4.png             | BreastMRI            | ChestCT         | ❌ WRONG    | 86.9%        |
| ChestCT_5.jpg             | HeadCT               | ChestCT         | ❌ WRONG    | 100.0%       |
| ChestCT_6.jpg             | AbdomenCT            | ChestCT         | ❌ WRONG    | 98.9%        |
| CXR_1.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_2.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_3.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_4.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| Hand_1.jpg                | Hand                 | Hand            | ✅ MATCH    | 99.9%        |
| Hand_2.jpg                | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| Hand_3.jpeg               | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| HeadCT_1.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_2.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_3.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_4.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
---------------------------------------------------------------------------
Total Accuracy on Folder: 52.00%

To break the final shortcuts and force the model to prioritize tissue and bone structures, we implemented a Two-Stage Training protocol for ResNet18.
The first stage was a warm-up stage, where we trained only the new 1-channel convolution layer and the classification head layer (learning rate was 0.001).
A higher rate was used to quickly adapt these randomly initialized weights to the medical domain.
The second stage was the fine-tuning stage, where we allowed the entire model to adjust to specific medical anatomy (learning rate was 0.00001).
An extremely low rate was chosen for the backbone to prevent forgetting of the pre-trained ImageNet knowledge.
The Two-Stage ResNet18 achieved 72% accuracy on internet images and nearly 100% on most classes. It still struggled with AbdomenCT images, which proved to be
the toughest category for every trained model. From the Grad-CAM, we could see that the model is looking at the anatomy, but for ChestCT it actually relies on
a shortcut, checking pixels outside the anatomic region. It also showed a focus on anatomical structures (like the palm in Hand images), which confirms that the model learned to recognize
features and not just shortcuts.

![ Saliency map for ResNet18 Two-Stage Training model](./images/resnnet18_model_two_stages_vanilla_saliency.png)
![ Grad-CAM map for ResNet18 Two-Stage Training model](./images/resnnet18_model_two_stages_loss_gradcam_saliency.png)

![ Class features for ResNet18 Two-Stage Training model, layer 0](./images/resnnet18_model_two_stages_features_layer0.png)
![ Class features for ResNet18 Two-Stage Training model, layer 3](./images/resnnet18_model_two_stages_features_layer3.png)

| FILENAME                  | PREDICTION           | ACTUAL          | RESULT     | CONFIDENCE   |
| :---                      | :---                 | :---            | :---       | :---         |
| AbdomenCT_1.jpeg          | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_2.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_3.jpeg          | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_4.jpg           | HeadCT               | AbdomenCT       | ❌ WRONG    | 100.0%       |
| AbdomenCT_5.jpg           | BreastMRI            | AbdomenCT       | ❌ WRONG    | 74.5%        |
| AbdomenCT_6.jpg           | AbdomenCT            | AbdomenCT       | ✅ MATCH    | 62.8%        |
| BreastMRI_1.jpg           | BreastMRI            | BreastMRI       | ✅ MATCH    | 100.0%       |
| BreastMRI_2.jpg           | BreastMRI            | BreastMRI       | ✅ MATCH    | 100.0%       |
| ChestCT_1.jpg             | ChestCT              | ChestCT         | ✅ MATCH    | 100.0%       |
| ChestCT_2.jpg             | ChestCT              | ChestCT         | ✅ MATCH    | 99.9%        |
| ChestCT_3.png             | ChestCT              | ChestCT         | ✅ MATCH    | 100.0%       |
| ChestCT_4.png             | ChestCT              | ChestCT         | ✅ MATCH    | 96.2%        |
| ChestCT_5.jpg             | HeadCT               | ChestCT         | ❌ WRONG    | 99.7%        |
| ChestCT_6.jpg             | HeadCT               | ChestCT         | ❌ WRONG    | 99.6%        |
| CXR_1.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_2.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_3.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| CXR_4.jpg                 | CXR                  | CXR             | ✅ MATCH    | 100.0%       |
| Hand_1.jpg                | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| Hand_2.jpg                | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| Hand_3.jpeg               | Hand                 | Hand            | ✅ MATCH    | 100.0%       |
| HeadCT_1.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_2.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_3.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
| HeadCT_4.jpg              | HeadCT               | HeadCT          | ✅ MATCH    | 100.0%       |
---------------------------------------------------------------------------
Total Accuracy on Folder: 72.00%

We used early stopping for each model, with a defined patience value, to prevent the model from overfitting once it stopped discovering new anatomical features.
We also used custom data augmentation for each model, like rotation and cropping, to ensure the model couldn't rely on the circle shape of the head or abdomen, forcing it to look at the anatomy of tissues and bones.


## 📌 Final thoughts

The motivation for this project was to create a simple CNN using Medical MNIST dataset, purely out of curiosity. Training a simple convolutional network gave us a "perfect" model,
with high accuracy. If you stop at that and don't look any further, it is really a perfect model, but employing some techniques for interpreting model results, showed us that
model found shortcuts in images and it doesn't look at the anatomy of medical images. Testing the model on a sample of internet images showed that it was far from perfect.
After the initial model, we tried training a model with higher image resolution, using transfer learning with the ResNet18 model and using a Two-Stage Training protocol for the same model.
The final model achieved 72% accuracy on internet images and nearly 100% on most classes, still struggling with more demanding shapes, like in AbdomenCT images.
To increase accuracy on internet images would probably require a dataset with higher diversity, especially for struggling categories like AbdomenCT and ChestCT.

This project shows that a high test accuracy can be misleading. True reliability requires validation on external data and
techniques like Grad-CAM to ensure the model learns relevant features, not just shortcuts.
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import os
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


def make_confusion_matrix(model, dataloader, class_names, device, save_path, filename):
    """
    Calculates the confusion matrix.
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    # calculate matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')

    if save_path is None:
        save_path = os.getcwd()
    
    os.makedirs(save_path, exist_ok=True)
    
    full_path = os.path.join(save_path, filename)
    
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {full_path}")
    
    plt.close()


def generate_saliency_maps(model, dataloader, class_names, device, save_path, filename):
    model.eval()
    
    class_samples = {}
    
    # Iterate through dataloader to find one of each
    for imgs, lbls in dataloader:
        for i in range(len(lbls)):
            label_idx = lbls[i].item()
            if label_idx not in class_samples:
                class_samples[label_idx] = (imgs[i], lbls[i])
        
        if len(class_samples) == len(class_names):
            break

    # Prepare data for processing
    # Sort by class index to keep the plot organized
    sorted_indices = sorted(class_samples.keys())
    images = torch.stack([class_samples[i][0] for i in sorted_indices]).to(device)
    labels = torch.tensor([class_samples[i][1] for i in sorted_indices]).to(device)
    
    # We need to track gradients on the input images
    images.requires_grad_()
    
    # Forward pass
    outputs = model(images)
    
    # Get the score for the correct class
    score, _ = torch.max(outputs, dim=1)
    
    # Backward pass
    score.backward(torch.ones_like(score))
    
    # Saliency Calculation
    saliency, _ = torch.max(images.grad.data.abs(), dim=1)
    
    # Plotting
    num_classes = len(class_names)
    plt.figure(figsize=(20, 8))
    
    for i in range(num_classes):
        # Original Image
        plt.subplot(2, num_classes, i + 1)
        img = images[i].cpu().detach().numpy().transpose(1, 2, 0)
        img = (img * 0.5) + 0.5  # Un-normalize
        plt.imshow(img.squeeze(), cmap='gray')
        plt.title(f"Class: {class_names[labels[i]]}")
        plt.axis('off')
        
        # Saliency Map
        plt.subplot(2, num_classes, num_classes + i + 1)
        plt.imshow(saliency[i].cpu(), cmap='hot')
        plt.title("Focus Areas")
        plt.axis('off')
        
    plt.tight_layout()

    if save_path is None:
        save_path = os.getcwd()
    
    os.makedirs(save_path, exist_ok=True)
    
    full_path = os.path.join(save_path, filename)
    
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {full_path}")
    
    plt.close()


def visualize_all_classes_gradcam(model, dataloader, class_names, device, save_path, filename):
    model.eval()
    target_layers = [model.features[9]]
    
    # Collect one image per class
    class_samples = {}
    for imgs, lbls in dataloader:
        for i in range(len(lbls)):
            label = lbls[i].item()
            if label not in class_samples and len(class_samples) < len(class_names):
                class_samples[label] = imgs[i]
        if len(class_samples) == len(class_names):
            break

    fig, axes = plt.subplots(len(class_names), 2, figsize=(10, 3 * len(class_names)))
    
    # Initialize GradCAM object
    with GradCAM(model=model, target_layers=target_layers) as cam:
        for label_idx in sorted(class_samples.keys()):
            input_tensor = class_samples[label_idx].unsqueeze(0).to(device)
            targets = [ClassifierOutputTarget(label_idx)] # Focus on the true class

            # Generate CAM
            grayscale_cam = cam(input_tensor=input_tensor, 
                                targets=targets, 
                                aug_smooth=True, 
                                eigen_smooth=True)[0, :]


            rgb_img = input_tensor[0].permute(1, 2, 0).cpu().numpy()
            rgb_img = (rgb_img * 0.5) + 0.5 
            rgb_img = np.repeat(rgb_img, 3, axis=2) # Convert to 3-channel for the library
            
            visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

            # 5. Plotting
            axes[label_idx, 0].imshow(rgb_img)
            axes[label_idx, 0].set_title(f"Orig: {class_names[label_idx]}")
            axes[label_idx, 0].axis('off')
            
            axes[label_idx, 1].imshow(visualization)
            axes[label_idx, 1].set_title(f"Grad-CAM: {class_names[label_idx]}")
            axes[label_idx, 1].axis('off')

    plt.tight_layout()

    if save_path is None:
        save_path = os.getcwd()
    
    os.makedirs(save_path, exist_ok=True)
    
    full_path = os.path.join(save_path, filename)
    
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {full_path}")
    
    plt.close()


def visualize_class_features(model, dataloader, class_names, layer_index, device, save_path, filename, num_features=8):
    model.eval()
    
    class_samples = {}
    for imgs, lbls in dataloader:
        for i in range(len(lbls)):
            label = lbls[i].item()
            if label not in class_samples and len(class_samples) < len(class_names):
                class_samples[label] = imgs[i]
        if len(class_samples) == len(class_names):
            break

    feature_maps = []
    def hook_fn(module, input, output):
        feature_maps.append(output)

    target_layer = model.features[layer_index]
    handle = target_layer.register_forward_hook(hook_fn)

    plt.figure(figsize=(20, 12))
    
    # Sort keys - Abdomen, Breast, CXR, etc.
    sorted_labels = sorted(class_samples.keys())
    
    for row, label_idx in enumerate(sorted_labels):
        img_tensor = class_samples[label_idx].unsqueeze(0).to(device)
        
        # Forward pass for this specific image
        feature_maps.clear()
        with torch.no_grad():
            model(img_tensor)
        
        # Get the captured feature maps
        maps = feature_maps[0].squeeze().cpu().numpy()
        
        # First column is Original, remaining columns are Features
        plt.subplot(len(class_names), num_features + 1, row * (num_features + 1) + 1)
        orig_img = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
        orig_img = (orig_img * 0.5) + 0.5 # Un-normalize
        plt.imshow(orig_img.squeeze(), cmap='gray')
        plt.title(class_names[label_idx], fontsize=10)
        plt.axis('off')

        # Feature Channels
        for col in range(num_features):
            plt.subplot(len(class_names), num_features + 1, row * (num_features + 1) + (col + 2))
            plt.imshow(maps[col], cmap='viridis') 
            if row == 0:
                plt.title(f"Feat {col}", fontsize=9)
            plt.axis('off')

    handle.remove() # Always remove hooks after use
    plt.tight_layout()
    plt.suptitle(f"Top {num_features} Features from Layer {layer_index}", fontsize=16, y=1.02)

    if save_path is None:
        save_path = os.getcwd()
    
    os.makedirs(save_path, exist_ok=True)
    
    full_path = os.path.join(save_path, filename)
    
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {full_path}")
    
    plt.close()

def visualize_all_classes_gradcam_resnet18(model, dataloader, class_names, device, grad_target, save_path, filename):
    model.eval()
    
    class_samples = {}
    for imgs, lbls in dataloader:
        for i in range(len(lbls)):
            label = lbls[i].item()
            if label not in class_samples and len(class_samples) < len(class_names):
                class_samples[label] = imgs[i]
        if len(class_samples) == len(class_names):
            break

    fig, axes = plt.subplots(len(class_names), 2, figsize=(10, 3 * len(class_names)))
    
    # Initialize GradCAM object
    with GradCAM(model=model, target_layers=[grad_target]) as cam:
        for label_idx in sorted(class_samples.keys()):
            input_tensor = class_samples[label_idx].unsqueeze(0).to(device)
            targets = [ClassifierOutputTarget(label_idx)]

            grayscale_cam = cam(input_tensor=input_tensor, 
                                targets=targets, 
                                aug_smooth=True, 
                                eigen_smooth=True)[0, :]


            rgb_img = input_tensor[0].permute(1, 2, 0).cpu().numpy()
            rgb_img = (rgb_img * 0.229) + 0.485
            rgb_img = np.repeat(rgb_img, 3, axis=2) # Convert to 3-channel for the library
            
            visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

            axes[label_idx, 0].imshow(rgb_img)
            axes[label_idx, 0].set_title(f"Orig: {class_names[label_idx]}")
            axes[label_idx, 0].axis('off')
            
            axes[label_idx, 1].imshow(visualization)
            axes[label_idx, 1].set_title(f"Grad-CAM: {class_names[label_idx]}")
            axes[label_idx, 1].axis('off')

    plt.tight_layout()

    if save_path is None:
        save_path = os.getcwd()
    
    os.makedirs(save_path, exist_ok=True)
    
    full_path = os.path.join(save_path, filename)
    
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {full_path}")
    
    plt.close()


def visualize_resnet_features(model, dataloader, class_names, target_layer_object, layer_name, device, save_path, filename, num_features=8):
    model.eval()
    
    # Collect one image per class
    class_samples = {}
    for imgs, lbls in dataloader:
        for i in range(len(lbls)):
            label = lbls[i].item()
            if label not in class_samples and len(class_samples) < len(class_names):
                class_samples[label] = imgs[i]
        if len(class_samples) == len(class_names):
            break

    # Setup the Hook
    feature_maps = []
    def hook_fn(module, input, output):
        feature_maps.append(output)

    handle = target_layer_object.register_forward_hook(hook_fn)

    plt.figure(figsize=(20, 12))
    
    sorted_labels = sorted(class_samples.keys())
    
    for row, label_idx in enumerate(sorted_labels):
        img_tensor = class_samples[label_idx].unsqueeze(0).to(device)
        
        # Forward pass for this specific image
        feature_maps.clear()
        with torch.no_grad():
            model(img_tensor)
        
        # Get the captured feature maps
        maps = feature_maps[0].squeeze().cpu().numpy()
        
        # First column is Original, remaining columns are Features
        # Original Image
        plt.subplot(len(class_names), num_features + 1, row * (num_features + 1) + 1)
        orig_img = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
        orig_img = (orig_img * 0.5) + 0.5 # Un-normalize
        plt.imshow(orig_img.squeeze(), cmap='gray')
        plt.title(class_names[label_idx], fontsize=10)
        plt.axis('off')

        # Feature Channels
        for col in range(num_features):
            plt.subplot(len(class_names), num_features + 1, row * (num_features + 1) + (col + 2))
            plt.imshow(maps[col], cmap='viridis') 
            if row == 0:
                plt.title(f"Feat {col}", fontsize=9)
            plt.axis('off')

    handle.remove() # always remove hooks after use
    plt.tight_layout()
    plt.suptitle(f"Top {num_features} Features from Layer {layer_name}", fontsize=16, y=1.02)

    if save_path is None:
        save_path = os.getcwd()
    
    os.makedirs(save_path, exist_ok=True)
    
    full_path = os.path.join(save_path, filename)
    
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {full_path}")
    
    plt.close()
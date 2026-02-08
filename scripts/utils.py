import torch
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os
import random


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # If you ever use GPU
    torch.backends.cudnn.deterministic = True # Forces identical results
    torch.backends.cudnn.benchmark = False

def save_model(model: torch.nn.Module,
               target_dir: str,
               model_name: str):
  """Saves a PyTorch model to a target directory.

  Args:
    model: A target PyTorch model to save.
    target_dir: A directory for saving the model to.
    model_name: A filename for the saved model. Should include
      either ".pth" or ".pt" as the file extension.
  
  Example usage:
    save_model(model=model_0,
               target_dir="models",
               model_name="simple_cnn_model.pth")
  """
  # Create target directory
  target_dir_path = Path(target_dir)
  target_dir_path.mkdir(parents=True,
                        exist_ok=True)
  
  # Create model save path
  assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
  model_save_path = target_dir_path / model_name

  # Save the model state_dict()
  print(f"[INFO] Saving model to: {model_save_path}")
  torch.save(obj=model.state_dict(),
             f=model_save_path)
  

# Plot the loss curves
def plot_loss_curves(results: Dict[str, List[float]], 
                     save_path: str,
                     filename: str):
  loss = results['train_loss']
  test_loss = results['test_loss']

  accuracy = results['train_acc']
  test_accuracy = results['test_acc']

  epochs = range(len(results['train_loss']))

  plt.figure(figsize=(10,5))

  plt.subplot(1, 2, 1)
  plt.plot(epochs, loss, label='train_loss')
  plt.plot(epochs, test_loss, label='test_loss')
  plt.title('Loss')
  plt.xlabel('Epochs')
  plt.legend()

  plt.subplot(1, 2, 2)
  plt.plot(epochs, accuracy, label='train_acc')
  plt.plot(epochs, test_accuracy, label='test_acc')
  plt.title('Accuracy')
  plt.xlabel('Epochs')
  plt.legend()

  if save_path is None:
    save_path = os.getcwd()
    
  # Create the directory if it doesn't exist
  os.makedirs(save_path, exist_ok=True)
    
  full_path = os.path.join(save_path, filename)
    
  plt.savefig(full_path, dpi=300, bbox_inches='tight')
  print(f"Figure saved to: {full_path}")
    
  plt.close()


# Display original image next to the same image from the CustomMedicalImageDataset that went through enhancement
def display_image_pairs(
    original_paths: list,
    processed_images: list,
    figsize: tuple = (12, 6)
):
    """
    Displays pairs of original and processed images side-by-side.

    Args:
        original_paths (list): A list of file paths to the original images.
        processed_images (list): A list of PyTorch Tensors representing the
                                 processed images.
        figsize (tuple): Figure size for matplotlib plot.
    """
    if len(original_paths) != len(processed_images):
        raise ValueError("The number of original paths must match the number of processed images.")
    if not original_paths:
        print("No images to display.")
        return

    num_images_to_display = len(original_paths)

    plt.figure(figsize=figsize)

    for i in range(num_images_to_display):
        original_path = original_paths[i]
        processed_image_tensor = processed_images[i]

        # 1. Load and display original image
        original_image = Image.open(original_path).convert('L') # Ensure grayscale

        plt.subplot(num_images_to_display, 2, 2 * i + 1)
        plt.imshow(original_image, cmap='gray')
        plt.title(f'Original Image {os.path.basename(original_path)}')
        plt.axis('off')

        denorm_tensor = processed_image_tensor * 0.5 + 0.5
        
        # Clamp to [0, 1] to ensure no floating point artifacts
        denorm_tensor = torch.clamp(denorm_tensor, 0, 1)

        # Convert to H, W for grayscale display
        if denorm_tensor.shape[0] == 1:
            processed_image_display = denorm_tensor.squeeze(0).cpu().numpy()
        else:
            processed_image_display = denorm_tensor.permute(1, 2, 0).cpu().numpy()

        plt.subplot(num_images_to_display, 2, 2 * i + 2)
        plt.imshow(processed_image_display, cmap='gray', vmin=0, vmax=1)
        plt.axis('off')

    plt.tight_layout()
    plt.show()


import os
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi
import shutil
import random
import math
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from typing import Tuple, List
from torch.utils.data import DataLoader

def download_kaggle_dataset(dataset_slug, download_path='./data'):
    """
    Downloads and extracts a Kaggle dataset.

    Args:
        dataset_slug: The string 'username/dataset-name'
        download_path: Local directory to save data
    """
    api = KaggleApi()
    api.authenticate()

    if not os.path.exists(download_path):
        os.makedirs(download_path)

    print(f"Downloading {dataset_slug}")
    
    api.dataset_download_files(dataset_slug, path=download_path, unzip=True)
    
    print(f"Data ready at: {os.path.abspath(download_path)}")


def walk_through_dir(dir_path):
  """ Walks through dir_path returning its contents."""
  for dirpath, dirnames, filenames in os.walk(dir_path):
    print(f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'")


def split_dataset(source_dir, dest_dir, train_ratio=0.7, test_ratio=0.2, val_ratio=0.1, random_seed=42):
    """
    Splits an image dataset into train, test, and validation sets.

    Args:
        source_dir (str): Path to the directory containing class subfolders.
        dest_dir (str): Path to the destination directory where 'train', 'test',
                        and 'val' subfolders will be created.
        train_ratio (float): Ratio of images for the training set (e.g., 0.7).
        test_ratio (float): Ratio of images for the testing set (e.g., 0.2).
        val_ratio (float): Ratio of images for the validation set (e.g., 0.1).
        random_seed (int): Random seed value.
    """
    if not (math.isclose(train_ratio + test_ratio + val_ratio, 1.0)):
        raise ValueError("Train, test, and validation ratios must sum to 1.0")
    
    # Removing destination dir if it already exist, so we can change ratios if wanted
    if os.path.exists(dest_dir): shutil.rmtree(dest_dir)
    
    random.seed(random_seed)

    # Define paths for the split directories
    train_dir = os.path.join(dest_dir, 'train')
    test_dir = os.path.join(dest_dir, 'test')
    val_dir = os.path.join(dest_dir, 'val')

    # Create top-level split directories
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # Get all class subfolders
    class_names = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]

    if not class_names:
        print(f"No subfolders (classes) found in {source_dir}. Please check your source directory structure.")
        return

    print(f"Found {len(class_names)} classes: {', '.join(class_names)}")

    total_train_images = 0
    total_test_images = 0
    total_val_images = 0

    # Loop through each class subfolder
    for class_name in class_names:
        class_source_path = os.path.join(source_dir, class_name)
        images = [f for f in os.listdir(class_source_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp'))]
        random.shuffle(images) # Shuffle images for random split

        num_images = len(images)
        if num_images == 0:
            print(f"Warning: Class '{class_name}' has no images. Skipping.")
            continue

        num_train = int(num_images * train_ratio)
        num_test = int(num_images * test_ratio)
        num_val = num_images - num_train - num_test # Ensure all images are distributed

        print(f"Class '{class_name}': Total {num_images} images | Train: {num_train}, Test: {num_test}, Val: {num_val}")

        # Split images and create class subdirectories in train, test, val folders
        splits = {
            'train': images[:num_train],
            'test': images[num_train : num_train + num_test],
            'val': images[num_train + num_test:]
        }

        # Process each split
        for split_name, split_images in splits.items():
            split_path = os.path.join(dest_dir, split_name, class_name)
            os.makedirs(split_path, exist_ok=True)
            
            for img_name in split_images:
                shutil.move(
                    os.path.join(class_source_path, img_name),
                    os.path.join(split_path, img_name)
                )

    print("\nDataset splitting complete!")
    print(f"Structure created under: {dest_dir}")
    print(f"Train images in: {os.path.join(dest_dir, 'train')}")
    print(f"Test images in: {os.path.join(dest_dir, 'test')}")
    print(f"Validation images in: {os.path.join(dest_dir, 'val')}")

    return total_train_images, total_test_images, total_val_images


#Turning image data into a Dataset that is used with PyTorch, custom dataset is used, this is mostly because of the OpenCV contrast enhancement (CLAHE)
class CustomMedicalImageDataset(torch.utils.data.Dataset):
    def __init__(self, directory, transform=None):
        """
        Args:
            directory (str or Path): Directory with class subfolders containing images.
            transform (callable, optional): Optional transform to be applied
                                            on a sample.
        """
        self.directory = directory
        self.transform = transform
        self.image_paths, self.labels, self.classes = self._load_image_paths_and_labels()

    def _load_image_paths_and_labels(self) -> Tuple[List[str], List[int], List[str]]:
        """Collects image paths and corresponding labels from the directory."""
        image_paths = []
        labels = []
        classes = sorted(entry.name for entry in os.scandir(self.directory) if entry.is_dir())

        if not classes:
            raise FileNotFoundError(f"Couldn't find any classes in {self.directory}.")

        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        for class_name in classes:
            class_dir = os.path.join(self.directory, class_name)
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
                    full_path = os.path.join(class_dir, img_name)
                    # Chack the image isn't corrupt before adding to the list
                    if os.path.getsize(full_path) > 0: 
                        image_paths.append(full_path)
                        labels.append(class_to_idx[class_name])
                    else:
                        print(f"Skipping empty file: {full_path}")

        return image_paths, labels, classes

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # load image with OpenCV
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) # Load as grayscale

        if img is None:
            print(f"Warning: Could not load image from {img_path}. Skipping.")
            # Return a dummy tensor and label -1
            return torch.zeros(1, 64, 64), -1

        img_pil = Image.fromarray(img)

        # use PyTorch transforms (including ToTensor)
        if self.transform:
            img_tensor = self.transform(img_pil)
        else:
            img_tensor = transforms.ToTensor()(img_pil) # Default if no transform

        return img_tensor, label
    
    

    def _get_random_samples_for_display(self, num_samples: int = 5):
        """
        Fetches a specified number of random original image paths and
        their corresponding processed (enhanced) image tensors from the dataset.

        Args:
            num_samples (int): The number of random samples to fetch.

        Returns:
            tuple: A tuple containing two lists:
                   - list of original image file paths (str)
                   - list of processed image tensors (torch.Tensor)
        """
        if num_samples <= 0:
            raise ValueError("num_samples must be a positive integer.")
        if num_samples > len(self):
            print(f"Warning: num_samples ({num_samples}) is greater than "
                  f"the dataset size ({len(self)}). Returning all {len(self)} samples.")
            num_samples = len(self)

        random_indices = random.sample(range(len(self)), num_samples)

        original_paths = []
        processed_images = []

        for idx in random_indices:
            # Get the original image path
            original_path = os.path.join(self.image_paths[idx])
            original_paths.append(original_path)

            # Get the processed image tensor from __getitem__
            processed_image_tensor, _ = self[idx] # Assuming __getitem__ returns (image, label)
            processed_images.append(processed_image_tensor)

        return original_paths, processed_images


# Contains functionality for creating PyTorch DataLoaders for image classification data.
def create_dataloaders(
    train_dir: str, 
    test_dir: str,
    validation_dir: str,
    batch_size: int,
    info: str = '64',
    num_workers: int = os.cpu_count()
):
    """Creates training and testing DataLoaders and class names.

    Args:
        train_dir (str): Path to the directory containing train data.
        test_dir (str): Path to the directory containing test data.
        validation_dir (str): Path to the directory containing validation data.
        batch_size (int): Number of data samples processed together as a single mini-batch during model training.
        info (str): String 64, 128 or ResNet18 so that we can determin which transformation to use
        num_workers (int): Number of subprocesses that load data in parallel.
    """
    # default - images 64x64
    train_transforms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64, 64)), 
        transforms.CenterCrop(48),
        transforms.Resize(64),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.4, contrast=0.4),
        transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # create testing/validation transform (no data augmentation)
    base_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64, 64)), 
        transforms.ToTensor(), # this also converts all pixel values from 0 to 255 to be between 0.0 and 1.0
        transforms.Normalize(mean=[0.5], std=[0.5]) # Standard normalization for grayscale
    ])

    # transformation for rescaled images to 128x128
    if info == '128':
        print('128')
        train_transforms = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((128, 129)), 
            transforms.CenterCrop(96),
            transforms.Resize(128),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.4, contrast=0.4),
            transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ]) 

        # create testing/validation transform (no data augmentation)
        base_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((128, 128)), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    elif info == 'ResNet18':
        print('ResNet18')
        train_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomRotation(45),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ]) 

        # create testing/validation transform (no data augmentation)
        base_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])


    # loading train and test images into Dataset
    train_data = CustomMedicalImageDataset(
        directory=train_dir, # target folder of images
        transform=train_transforms # transforms to perform on data (images)
    )

    test_data = CustomMedicalImageDataset(
        directory=test_dir,
        transform=base_transform
    )

    validation_data = CustomMedicalImageDataset(
        directory=validation_dir,
        transform=base_transform
    )

    # get class names from the dataset
    class_names = train_data.classes

    # create DataLoaders
    train_dataloader = DataLoader(
        dataset=train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    test_dataloader = DataLoader(
        dataset=test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    validation_dataloader = DataLoader(
        dataset=validation_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_dataloader, test_dataloader, validation_dataloader, class_names, train_data
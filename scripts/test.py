import torch
import torchvision.transforms as transforms
from PIL import Image, ImageOps
from pathlib import Path
import cv2
import numpy as np

# --- CONFIGURATION ---
IMAGE_DIR = Path("./data/test_images")
CLASS_NAMES = ['AbdomenCT', 'BreastMRI', 'CXR', 'ChestCT', 'Hand', 'HeadCT']
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load the Model Architecture (SimpleCNN, SimpleCNN128, ResNet18)
#from model_builder import SimpleCNN
#model = SimpleCNN(input_shape=1, hidden_units=16, output_shape=len(CLASS_NAMES)).to(DEVICE)
#MODEL_PATH = "./models/simple_cnn_model.pth"
#model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
#model.eval()

# Define the exact same transform used for testing
#predict_transform = transforms.Compose([
#    transforms.Grayscale(num_output_channels=1),
#    transforms.Resize((64, 64)),
#    transforms.ToTensor(),
#    transforms.Normalize(mean=[0.5], std=[0.5])
#])


#from model_builder import SimpleCNN128
#model = SimpleCNN128(input_shape=1, hidden_units=64, output_shape=len(CLASS_NAMES)).to(DEVICE)
#MODEL_PATH = "./models/simple_cnn128_model.pth"
#model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
#model.eval()

# Define the exact same transform used for testing
#predict_transform = transforms.Compose([
#    transforms.Grayscale(num_output_channels=1),
#    transforms.Resize((128, 128)), 
#    transforms.ToTensor(),
#    transforms.Normalize(mean=[0.5], std=[0.5])
#])

from model_builder import get_resnet18 
model = get_resnet18(output_shape=len(CLASS_NAMES), pretrained=True).to(DEVICE)
MODEL_PATH = "./models/resnnet18_model_two_stages.pth"
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

#  Define the exact same transform used for testing
predict_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485], std=[0.229])
])

# adjust the size to 64 for SimpleCNN, 128 for SimpleCNN128, 224 for ResNet18
def scale_and_pad_to_square(image, size=224, fill_color=0):
    """
    Scales image so the longest side is 'size' and pads the rest 
    with 'fill_color' to create a perfect square.
    """
    # calculate the aspect ratio
    w, h = image.size
    ratio = size / max(w, h)
    new_size = (int(w * ratio), int(h * ratio))
    
    # resize proportionally (using Lanczos for quality)
    image = image.resize(new_size, Image.Resampling.LANCZOS)
    
    # create a new square background
    new_img = Image.new("L", (size, size), color=fill_color)
    
    # paste the resized image into the center
    upper_left = ((size - new_size[0]) // 2, (size - new_size[1]) // 2)
    new_img.paste(image, upper_left)
    
    return new_img

def predict_on_folder(image_dir):
    print(f"| {'FILENAME':<25} | {'PREDICTION':<20} | {'ACTUAL':<15} | {'RESULT':<10} | {'CONFIDENCE':<12} |")
    print(f"| {':---':<25} | {':---':<20} | {':---':<15} | {':---':<10} | {':---':<12} |")
    
    images = list(image_dir.glob("*.*")) # .jpg, .png, .jpeg
    
    correct = 0
    for img_path in images:
        try:
            # Load and transform
            img = Image.open(img_path).convert("L")
            img_np = np.array(img)
            if img_np is not None and img_np.max() > img_np.min():
                img_np = cv2.normalize(img_np, None, 0, 255, cv2.NORM_MINMAX)
            img_stretched = Image.fromarray(img_np)
            img_square = scale_and_pad_to_square(img_stretched, size=224, fill_color=0)
            img_tensor = predict_transform(img_square).unsqueeze(0).to(DEVICE)

            
            # Predict
            with torch.inference_mode():
                logits = model(img_tensor)
                pred_prob = torch.softmax(logits, dim=1)
                pred_label = torch.argmax(pred_prob, dim=1).item()
                conf, pred_label = torch.max(pred_prob, dim=1)
            pred_class = CLASS_NAMES[pred_label]
            
            # Extract actual class from filename (e.g., "AbdomenCT_1.jpg" -> "AbdomenCT")
            actual_class = img_path.stem.split('_')[0]
            
            status = "✅ MATCH" if pred_class.lower() == actual_class.lower() else "❌ WRONG"
            if status == "✅ MATCH": correct += 1
            
            confidence_str = f"{conf.item()*100:.1f}%"
            print(f"| {img_path.name:<25} | {pred_class:<20} | {actual_class:<15} | {status:<10} | {confidence_str:<12} |")
            
        except Exception as e:
            print(f"Could not process {img_path.name}: {e}")

    print("-" * 75)
    print(f"Total Accuracy on Folder: {correct/len(images)*100:.2f}%")


if __name__ == "__main__":
    predict_on_folder(IMAGE_DIR)

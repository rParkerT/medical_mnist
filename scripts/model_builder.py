import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

# The model is simple convolutional network, with very few convolutional layers, and standard ReLU activation function
class SimpleCNN(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, padding=1), # 64x64 -> 64x64
            nn.ReLU(),
            # MaxPool2d: Reduces spatial dimensions by factor of 2.
            nn.MaxPool2d(kernel_size=2, stride=2),    # 64x64 -> 32x32

            nn.Conv2d(hidden_units, hidden_units*2, kernel_size=3, padding=1), # 32x32 -> 32x32
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),    # 32x32 -> 16x16

            nn.Conv2d(hidden_units*2, hidden_units*4, kernel_size=3, padding=1), # 16x16 -> 16x16
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),    # 16x16 -> 8x8

            nn.Conv2d(hidden_units*4, hidden_units*8, kernel_size=3, padding=1), # 8x8 -> 8x8
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)     # 8x8 -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units*8 * 4 * 4, out_features=hidden_units * 4),
            nn.ReLU(),
            nn.Dropout(0.5), # Add dropout for regularization
            nn.Linear(in_features=hidden_units * 4,  out_features=output_shape)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# The model is simple convolutional network, with very few convolutional layers, and standard ReLU activation function, adjusted for 128x128 resolution images
class SimpleCNN128(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 128x128 -> 64x64
            nn.Conv2d(input_shape, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: 64x64 -> 32x32
            nn.Conv2d(hidden_units, hidden_units * 2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: 32x32 -> 16x16
            nn.Conv2d(hidden_units * 2, hidden_units * 4, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4: 16x16 -> 8x8
            nn.Conv2d(hidden_units * 4, hidden_units * 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 8 * 8 * 8, out_features=hidden_units * 4),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=hidden_units * 4, out_features=output_shape)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    

def get_resnet18(output_shape: int, pretrained: bool = True):
    """
    Returns a ResNet-18 model modified for our specific classification task.
    """
    # loading the pre-trained ResNet-18 model
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    # modifying the input layer
    # for our images that are 1-channel, we must adjust the first convolution.
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    # mdifying the output layer ("Classifier Head")
    # ResNet-18 ends with a 512-feature fully connected layer for 1000 classes.
    num_ftrs = model.fc.in_features
   
    # replacing the final layer with one matching our number of classes (6)
    model.fc = nn.Sequential(
        nn.Dropout(0.5), # Keep dropout to prevent overfitting
        nn.Linear(num_ftrs, output_shape)
    )
   
    return model
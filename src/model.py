import torch
import torch.nn as nn
from torchvision import models

class CompositionModel(nn.Module):
    def __init__(self, num_classes=10):
        super(CompositionModel, self).__init__()
        # Load a lightweight backbone
        backbone = models.mobilenet_v3_small(weights='IMAGENET1K_V1')
        
        # Remove the original classifier
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        
        # Define a custom head for Aesthetic Quality
        # Output is 10 nodes (one for each rating 1-10)
        self.classifier = nn.Sequential(
            nn.Linear(576, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
            nn.Softmax(dim=1) # Ensures the 10 outputs sum to 1.0 (a probability distribution)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    # Test with a dummy image
    model = CompositionModel()
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"Model output shape: {output.shape}") # Should be [1, 10]
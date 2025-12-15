import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F
import json
import pydicom
import cv2
import numpy as np
# Disable TorchDynamo to avoid converting model again
import torch._dynamo
torch._dynamo.disable()

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Path to downloaded clean weights file from Kaggle
MODEL_PATH = r"C:\Users\Dharani\Downloads\FINALYEARPROJECT\PuLmoneryfibrosis\best_model_weights.pth"

# Step 1: Rebuild the exact same model architecture used during training
model = models.efficientnet_b0(weights=None)  # No pre-trained weights
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)  # 2 output classes

# Step 2: Load weights safely
try:
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict, strict=True)
    print("Weights loaded successfully!")
except Exception as e:
    print(f"Failed to load weights: {e}")

# ✅ Step 3: Move model to device & set evaluation mode
model.to(DEVICE)
model.eval()

# Step 4: Image transformations (same as training!)
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

#Step 5: Prediction function
def predict_image(image_path, model, class_names):
    if image_path.lower().endswith(".dcm"):
        # Read DICOM
        dcm = pydicom.dcmread(image_path, force=True)
        img = dcm.pixel_array.astype(np.float32)
        
        # Normalize pixel values to 0–255
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img = img.astype(np.uint8)
        
        # Convert grayscale → RGB (3 channels)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        # Convert NumPy array → PIL Image (no saving needed)
        image = Image.fromarray(img_rgb)
    else:
        # For JPG/PNG
        image = Image.open(image_path).convert("RGB")

    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
      
        
    print(f"Confidence → NORMAL={probs[0][0]:.4f}, PULMONARYFIBROSIS={probs[0][1]:.4f}")
    return class_names[predicted.item()]

# Class labels (same order as training)
class_names=['NORMAL', 'PULMONARYFIBROSIS']


# Step 6: Test with any image
image_path = r"14.dcm"
prediction = predict_image(image_path, model, class_names)

print(f"Predicted Class: {prediction}")


json_file = "patient_data.json"
data = {"patiention": prediction}
# Save or update file
with open(json_file, "w") as f:
    json.dump(data, f, indent=4)
    







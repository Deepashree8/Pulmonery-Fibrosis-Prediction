import os
import time
import json
import numpy as np
import cv2
import pydicom
import torch
import torch.nn.functional as F
from torchvision import models, transforms
import matplotlib.pyplot as plt


# 1.DICOM Loader

def load_image_as_tensor(image_path, device):
    """Load image (.dcm or .jpg), normalize, and convert to tensor."""
    if image_path.lower().endswith(".dcm"):  # DICOM case
        dcm = pydicom.dcmread(image_path, force=True)
        img = dcm.pixel_array.astype(np.float32)
    else:  # JPG/PNG case
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    # Normalize & resize
    img = cv2.resize(img, (224, 224))
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img_rgb = np.repeat(img[..., None], 3, axis=-1)  # Convert grayscale to RGB

    # Convert to tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    tensor = transform(img_rgb).unsqueeze(0).to(device)
    return img_rgb, tensor 

# 2.Fast Grad-CAM Class

class FastGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Attach hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item() 
        # Backward for target class
        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        # Compute Grad-CAM
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()
    
# 3.Load Model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model = model.to(device).eval()


#4.Load DICOM & Generate Heatmap

image_path=r"14.dcm"

orig_img, input_tensor = load_image_as_tensor(image_path, device)

gradcam = FastGradCAM(model, model.layer4[-1])
heatmap = gradcam(input_tensor) 


# 5.Overlay Heatmap
 
def overlay_heatmap(img, heatmap, alpha=0.5):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap_color, alpha, (img * 255).astype(np.uint8), 1 - alpha, 0)
    plt.figure(figsize=(6, 6))
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Fast Grad-CAM")
    plt.show()
    return overlay

overlay_img = overlay_heatmap(orig_img, heatmap) 


# 6.Extract Top Hot Regions

def top_regions_from_heatmap(heatmap, topk=3, min_area_frac=0.01):
    """Extract top-K high-activation regions from a Grad-CAM heatmap."""
    H, W = heatmap.shape
    regions = []
    thresholds = [0.85, 0.6, 0.4]
    idc = 0

    for t in thresholds:
        _, bw = cv2.threshold((heatmap * 255).astype('uint8'), int(t * 255), 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area_frac = (w * h) / (W * H)
            if area_frac < min_area_frac:
                continue
            x1, y1, x2, y2 = x / W, y / H, (x + w) / W, (y + h) / H
            regions.append({
                "id": f"region_{idc}",
                "bbox_normalized": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                "avg_heat": float(np.mean(heatmap[y:y+h, x:x+w])),
                    "max_heat": float(np.max(heatmap[y:y+h, x:x+w]))
            })
            idc += 1

    regions = sorted(regions, key=lambda r: r["max_heat"], reverse=True)
    return regions[:topk]


def generate_heatmap_summary(heatmap):
    """Automatically generate a human-readable summary of Grad-CAM focus areas."""
    H, W = heatmap.shape
    grid_y = np.array_split(np.arange(H), 3)
    grid_x = np.array_split(np.arange(W), 3)

    y_labels = ["upper", "middle", "lower"]
    x_labels = ["left", "central", "right"]

    avg_intensity = np.zeros((3, 3))
    for i, ys in enumerate(grid_y):
        for j, xs in enumerate(grid_x):
            avg_intensity[i, j] = np.mean(heatmap[np.ix_(ys, xs)])

    # Identify top 2 activated zones
    flat_idx = np.argsort(avg_intensity.flatten())[::-1][:2]
    summaries = []
    for idx in flat_idx:
        i, j = divmod(idx, 3)
        summaries.append(f"{y_labels[i]}-{x_labels[j]}")

    return "Activation concentrated in " + " and ".join(summaries) + " regions."

# 8.Save Explainability JSON

regions = top_regions_from_heatmap(heatmap)
heatmap_summary = generate_heatmap_summary(heatmap)


result = {
    "image": image_path,
    "explainability": {"method": "Grad-CAM"},
    "model_info": {"name": "ResNet50", "weights": "ImageNet pretrained"},
    "heatmap_summary": heatmap_summary,
    "top_regions": regions,
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
}

print("Result",result)
print("Auto summary:", heatmap_summary)

    
json_file = "patient_data.json"
new_data = {"Active Region": heatmap_summary}

# If file exists, load old data; else start a new list
if os.path.exists(json_file):
    with open(json_file, "r") as f:
        data = json.load(f)
else:
     data = {}

# ✅ Update / Add new key-value
data.update(new_data)

# Save back to JSON
with open(json_file, "w") as f:
    json.dump(data, f, indent=4)
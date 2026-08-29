from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

app = FastAPI(title="AgriScan Cotton Disease API")

# Class labels in the exact order your model was trained
CLASSES = [
    "Bacterial_Blight",
    "Cotton_Curl_Virus",
    "Healthy",
    "Herbicide_Growth_Damage",
    "Leaf_Reddening"
]

# Recommended actions per disease
ACTIONS = {
    "Bacterial_Blight": "Apply copper-based bactericide. Remove and destroy infected leaves. Avoid overhead irrigation.",
    "Cotton_Curl_Virus": "Remove infected plants immediately. Apply imidacloprid to control whitefly vector. Monitor surrounding plants closely.",
    "Healthy": "No action needed. Continue regular monitoring.",
    "Herbicide_Growth_Damage": "Stop herbicide application. Irrigate heavily to flush soil. Recovery expected in 2-3 weeks.",
    "Leaf_Reddening": "Check soil for phosphorus or magnesium deficiency. Apply appropriate fertilizer. Inspect for spider mites."
}

# Load model once at startup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.classifier[1].in_features, 5)
    )
    model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
    model.eval()
    return model.to(device)

model = load_model()

# Same transforms as training (no augmentation)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

@app.get("/")
def root():
    return {"status": "AgriScan API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read and validate image
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid image file"})

    # Run inference
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        confidence, predicted_idx = probabilities.max(0)

    disease = CLASSES[predicted_idx.item()]
    confidence_pct = round(confidence.item() * 100, 1)

    return {
        "disease": disease,
        "confidence": confidence_pct,
        "action": ACTIONS[disease],
        "all_scores": {
            CLASSES[i]: round(probabilities[i].item() * 100, 1)
            for i in range(len(CLASSES))
        }
    }
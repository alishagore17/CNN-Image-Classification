import argparse
import torch
from PIL import Image
from torchvision import transforms
from train import CNN, CLASSES

def main():
    parser = argparse.ArgumentParser(description="Classify one image with the trained CIFAR-10 CNN.")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--weights", default="models/best_cnn.pth")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    tfm = transforms.Compose([
        transforms.Resize((32, 32)), transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])
    image = Image.open(args.image).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(tfm(image).unsqueeze(0).to(device)), dim=1)[0]
    score, idx = probs.max(0)
    print(f"Prediction: {CLASSES[idx.item()]} ({score.item()*100:.2f}%)")

if __name__ == "__main__":
    main()

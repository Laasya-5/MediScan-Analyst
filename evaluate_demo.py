import os
from agents.vision_agent import analyze_image

def evaluate_demo_dataset(base_path):
    correct = 0
    total = 0

    for modality in os.listdir(base_path):
        modality_path = os.path.join(base_path, modality)

        for label in os.listdir(modality_path):
            label_path = os.path.join(modality_path, label)

            for img in os.listdir(label_path):
                img_path = os.path.join(label_path, img)

                predictions, _, error = analyze_image(img_path)
                if error:
                    continue

                predicted_label = max(predictions, key=predictions.get)

                if predicted_label.lower() == label.lower():
                    correct += 1

                total += 1

                print(f"{img} → Predicted: {predicted_label}, Actual: {label}")

    accuracy = (correct / total) * 100
    print(f"\nDemo Dataset Accuracy: {round(accuracy, 2)}%")

if __name__ == "__main__":
    evaluate_demo_dataset("demo_dataset")

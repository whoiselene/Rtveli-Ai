import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
import timm
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import json
from dataset import GrapeLeafDataset, CLASSES


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = GrapeLeafDataset(args.data_dir, "test")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(CLASSES))
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval().to(device)

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    report = classification_report(all_labels, all_preds, target_names=CLASSES, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    results = {
        "macro_f1": macro_f1,
        "accuracy": report["accuracy"],
        "per_class": {c: report[c] for c in CLASSES},
        "confusion_matrix": cm,
        "class_names": CLASSES,
    }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Accuracy: {report['accuracy']:.4f}")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", default="eval_results.json")
    evaluate(parser.parse_args())

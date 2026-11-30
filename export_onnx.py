import argparse
import torch
import timm
import onnx
import onnxruntime as rt
import numpy as np
from dataset import CLASSES


def export(checkpoint: str, output: str):
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(CLASSES))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        model,
        dummy_input,
        output,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    onnx_model = onnx.load(output)
    onnx.checker.check_model(onnx_model)

    sess = rt.InferenceSession(output, providers=["CPUExecutionProvider"])
    test_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
    logits = sess.run(["logits"], {"input": test_input})[0]
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    print(f"Exported to {output}")
    print(f"Top prediction: {CLASSES[probs[0].argmax()]} ({probs[0].max():.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="grape_model.onnx")
    args = parser.parse_args()
    export(args.checkpoint, args.output)

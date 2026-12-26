# Model artifact store
Local artifacts are excluded from Git. InferenceX uses a trusted copy of the author's original MNIST DigitCNN weights (VisionEdge AI) and generates independently validated dynamic-batch ONNX FP32 and QDQ INT8 artifacts. Use the supplied preparation script or documented training process; never fetch arbitrary URLs or load unknown pickle files.

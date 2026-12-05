"""NeuraCPU engine: CPU-only local assistant with local document, code and Web retrieval.

Heavy dependencies (llama-cpp-python, numpy, ONNX) are imported by the submodules that need
them, so importing this package itself stays light (the HTTP search server relies on that).
"""

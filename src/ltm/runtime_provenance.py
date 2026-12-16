"""Runtime metadata helpers shared by optional model-training workflows."""


def runtime_provenance(torch_module, python_version, python_implementation, device):
    """Capture framework and accelerator settings without importing PyTorch here."""
    cuda_device = None
    if device == "cuda":
        cuda_device = torch_module.cuda.get_device_name(
            torch_module.cuda.current_device()
        )
    cudnn = torch_module.backends.cudnn
    cudnn_available = cudnn.is_available()
    return {
        "python": python_version,
        "python_implementation": python_implementation,
        "torch": torch_module.__version__,
        "torch_cuda_runtime": torch_module.version.cuda,
        "device": device,
        "device_name": cuda_device,
        "cuda_available": torch_module.cuda.is_available(),
        "deterministic_algorithms": (
            torch_module.are_deterministic_algorithms_enabled()
        ),
        "cudnn_deterministic": cudnn.deterministic if cudnn_available else None,
        "cudnn_benchmark": cudnn.benchmark if cudnn_available else None,
        "torch_num_threads": torch_module.get_num_threads(),
    }

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Determinism can reduce performance, so keep it opt-in.
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)

        # A key piece of cross-machine reproducibility: pin the SDPA backend.
        #
        # F.scaled_dot_product_attention (models/transformer.py) picks a backend
        # automatically based on GPU capability / dtype / head_dim / mask. The four
        # backends are numerically different on the same input -- measured with bf16
        # (B64,H16,N21,D32): flash vs mem_eff differ by 3.9e-3, flash vs math by 7.8e-3,
        # mem_eff vs cudnn by 2.4e-4. The availability of CUDNN_ATTENTION additionally
        # depends on the cudnn/driver version, making it the prime suspect for two
        # machines selecting different backends.
        #
        # Only flash + math are kept here: flash is used when it supports the input,
        # otherwise it falls back to math, so the decision on both machines depends only
        # on shape/dtype/GPU architecture, not on the driver version. Keeping math is a
        # necessary fallback -- disabling everything raises outright on masks that flash
        # does not support.
        cuda_backends = getattr(torch.backends, "cuda", None)
        if cuda_backends is not None:
            for name, enabled in (
                ("enable_flash_sdp", True),
                ("enable_math_sdp", True),
                ("enable_mem_efficient_sdp", False),
                ("enable_cudnn_sdp", False),
            ):
                fn = getattr(cuda_backends, name, None)
                if fn is not None:
                    fn(enabled)

            # Pin TF32 explicitly to avoid default-value drift across torch versions
            # (measured defaults on 2.8: matmul=False / cudnn=True).
            if hasattr(cuda_backends, "matmul"):
                cuda_backends.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True

        # cuBLAS determinism additionally requires CUBLAS_WORKSPACE_CONFIG, and it must
        # take effect before CUDA initialization -- setting it here may already be too
        # late, so the launch script is responsible for exporting it; only warn here.
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            print(
                "[determinism] warning: CUBLAS_WORKSPACE_CONFIG=:4096:8 is not set; "
                "the cuBLAS reduction order may be non-deterministic. Export it in the "
                "launch script before running."
            )


def seed_dataloader_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

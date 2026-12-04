"""Instantiate official architectures against local files only.

The TITAN distribution includes its custom vision architecture. We import that
local implementation without its network-downloading factory or text encoder.
"""

import importlib.util
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from pfm_robu.embeddings.storage import file_identity, fingerprint


def checkpoint_files(profile, models_dir: Path) -> list[Path]:
    directory = models_dir / profile.directory
    if profile.name == "musk":
        from .sources import musk_sources

        required = [directory / "model.safetensors", *musk_sources(models_dir)]
    elif profile.name == "ctranspath":
        required = [directory / "ctranspath.pth"]
    elif profile.name == "kaiko-vitb8":
        # Official kaiko.ai release: a timm ViT-B/8 state dict, without config.json.
        required = [directory / "vitb8.pth"]
    elif profile.name == "genbio-pathfm":
        # The Hugging Face release carries its own architecture and configuration.
        # model.pth is for the separate upstream pip-package API, not AutoModel.
        required = [
            directory / "model.safetensors",
            directory / "config.json",
            directory / "configuration_genbio_pathfm.py",
            directory / "modeling_genbio_pathfm.py",
        ]
    elif profile.name == "conch-v1.5":
        directory = models_dir / "TITAN"
        required = [
            directory / "conch_v1_5_pytorch_model.bin",
            directory / "config.json",
            directory / "conch_v1_5.py",
        ]
    else:
        weight = next(
            (
                directory / n
                for n in ["model.safetensors", "pytorch_model.bin"]
                if (directory / n).is_file()
            ),
            None,
        )
        if weight is None:
            raise FileNotFoundError(f"Missing weights for {profile.name}: {directory}")
        required = [weight, directory / "config.json"]
        if profile.name == "phikon-v2":
            required.append(directory / "preprocessor_config.json")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required local model file is missing: {path}")
    return required


def load_local_module(directory: Path, filename: str):
    """Load a trusted local architecture with relative imports in its own namespace."""
    package = f"_pfm_local_{fingerprint(str(directory.resolve()))[:12]}"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(directory)]
        sys.modules[package] = module
    name = f"{package}.{Path(filename).stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, directory / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_state(path):
    import torch

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


class LocalEncoder:
    def __init__(self, profile, models_dir, device="cuda", precision="fp32"):
        import timm
        import torch
        from torchvision import transforms as T

        self.profile = profile
        self.files = checkpoint_files(profile, models_dir)
        self.device = torch.device(device)
        self.precision = precision
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu or repair the NVIDIA driver")
        if self.device.type == "cpu" and precision != "fp32":
            raise ValueError("CPU inference uses fp32; choose --precision fp32")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support bfloat16")
        interpolation = getattr(T.InterpolationMode, profile.interpolation.upper())
        self.transform = T.Compose(
            [
                T.Resize((profile.input_size, profile.input_size), interpolation=interpolation),
                T.ToTensor(),
                T.Normalize(profile.mean, profile.std),
            ]
        )
        directory = models_dir / profile.directory
        if profile.name == "musk":
            module = load_local_module(directory / "upstream/musk", "modeling.py")
            self.model = module.musk_large_patch16_384()
            self.model.load_state_dict(load_state(self.files[0]), strict=True)
            self.transform = T.Compose(
                [
                    T.Resize(384, interpolation=interpolation, antialias=True),
                    T.CenterCrop(384),
                    T.ToTensor(),
                    T.Normalize(profile.mean, profile.std),
                ]
            )
        elif profile.name == "ctranspath":
            from .ctranspath import create_ctranspath

            self.model = create_ctranspath(load_state(self.files[0]))
            self.transform = T.Compose(
                [
                    T.Resize(224, interpolation=interpolation),
                    T.ToTensor(),
                    T.Normalize(profile.mean, profile.std),
                ]
            )
        elif profile.name == "genbio-pathfm":
            from transformers import AutoModel

            # Execute the official architecture from the explicitly supplied local
            # directory. No hub lookup or checkpoint download is allowed here.
            self.model = AutoModel.from_pretrained(
                directory,
                local_files_only=True,
                trust_remote_code=True,
                use_safetensors=True,
            )
        elif profile.name == "kaiko-vitb8":
            from timm.models.vision_transformer import checkpoint_filter_fn
            from torchvision.transforms import v2

            self.model = timm.create_model(
                "vit_base_patch8_224",
                pretrained=False,
                num_classes=0,
                dynamic_img_size=True,
            )
            state = load_state(self.files[0])
            # Match timm's checkpoint container handling and ViT weight filtering.
            for key in ("state_dict", "model"):
                if key in state:
                    state = state[key]
                    break
            state = {key.removeprefix("module."): value for key, value in state.items()}
            self.model.load_state_dict(checkpoint_filter_fn(state, self.model), strict=True)
            # Official evaluation recipe preserves aspect ratio, then centre crops.
            self.transform = v2.Compose(
                [
                    v2.ToImage(),
                    v2.Resize(profile.input_size, interpolation=interpolation, antialias=True),
                    v2.CenterCrop(profile.input_size),
                    v2.ToDtype(torch.float32, scale=True),
                    v2.Normalize(profile.mean, profile.std),
                ]
            )
        elif profile.name == "phikon-v2":
            from transformers import AutoImageProcessor, AutoModel

            self.model = AutoModel.from_pretrained(directory, local_files_only=True)
            self.processor = AutoImageProcessor.from_pretrained(
                directory, local_files_only=True, use_fast=False
            )
        elif profile.name == "conch-v1.5":
            directory = models_dir / "TITAN"
            module = load_local_module(directory, "conch_v1_5.py")
            cfg = json.loads((directory / "config.json").read_text())["conch_config"]
            trunk = module.VisionTransformer(
                patch_size=cfg["patch_size"],
                embed_dim=cfg["context_dim"],
                depth=cfg["depth"],
                num_heads=cfg["num_heads"],
                mlp_ratio=cfg["mlp_ratio"],
                qkv_bias=cfg["qkv_bias"],
                init_values=cfg["init_values"],
            )
            pool = module.AttentionalPooler(
                d_model=cfg["embed_dim"],
                context_dim=cfg["context_dim"],
                n_queries=cfg["pooler_n_queries_contrast"],
            )
            self.model = module.EncoderWithAttentionalPooler(trunk, pool, cfg["embed_dim"])
            self.model.load_state_dict(load_state(self.files[0]), strict=True)
        else:
            cfg = json.loads((directory / "config.json").read_text())
            kwargs = {"pretrained": False, "num_classes": 0, "img_size": profile.input_size}
            if profile.name == "uni2-h":
                kwargs.update(
                    img_size=224,
                    patch_size=14,
                    depth=24,
                    num_heads=24,
                    init_values=1e-5,
                    embed_dim=1536,
                    mlp_ratio=2.66667 * 2,
                    no_embed_class=True,
                    mlp_layer=timm.layers.SwiGLUPacked,
                    act_layer=torch.nn.SiLU,
                    reg_tokens=8,
                    dynamic_img_size=True,
                )
            elif profile.name == "h-optimus-0":
                kwargs.update(init_values=1e-5, dynamic_img_size=False)
            elif profile.name == "virchow2":
                kwargs.update(cfg.get("model_args", {}))
                kwargs.update(mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
            elif profile.name == "h0-mini":
                kwargs.update(cfg.get("model_args", {}))
                kwargs.update(mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
            self.model = timm.create_model(cfg["architecture"], **kwargs)
            self.model.load_state_dict(load_state(self.files[0]), strict=True)
            if profile.name == "h0-mini":
                from timm.data import create_transform

                c = cfg["pretrained_cfg"]
                self.transform = create_transform(
                    input_size=tuple(c["input_size"]),
                    mean=tuple(c["mean"]),
                    std=tuple(c["std"]),
                    interpolation=c.get("interpolation", "bicubic"),
                    crop_pct=c.get("crop_pct", 1.0),
                    is_training=False,
                )
        self.model.to(self.device).eval().requires_grad_(False)
        if profile.name == "musk" and precision == "fp16":
            # Match the official MUSK image-embedding example.
            self.model.half()

    def identity(self):
        return {
            "files": [file_identity(p) for p in self.files],
            "device": str(self.device),
            "precision": self.precision,
        }

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        import torch

        return encode_safe(self, torch.stack([self.prepare_image(image) for image in images]))

    def prepare_image(self, image):
        """CPU preprocessing, usable by the benchmark's image worker threads."""
        if self.profile.name == "phikon-v2":
            return self.processor(images=[image], return_tensors="pt")["pixel_values"][0]
        return self.transform(image.convert("RGB"))

    def encode_tensor(self, x) -> np.ndarray:
        import torch

        if tuple(x.shape[1:]) != (3, self.profile.input_size, self.profile.input_size):
            raise ValueError(f"Unexpected encoder tensor shape: {tuple(x.shape)}")
        autocast = (
            nullcontext()
            if self.precision == "fp32"
            else torch.autocast(
                "cuda", dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[self.precision]
            )
        )
        with torch.inference_mode(), autocast:
            x = x.to(self.device)
            if self.profile.name == "musk":
                if self.precision == "fp16":
                    x = x.half()
                result = self.model(
                    image=x,
                    with_head=False,
                    out_norm=False,
                    ms_aug=True,
                    return_global=True,
                )[0]
            else:
                result = self.model(x)
            if self.profile.name == "phikon-v2":
                result = result.last_hidden_state[:, 0]
            elif self.profile.name in {"virchow2", "h0-mini"}:
                if result.ndim != 3:
                    if self.profile.output != "cls":
                        raise ValueError("Model must expose patch tokens for CLS + mean output")
                else:
                    cls = result[:, 0]
                    result = (
                        torch.cat([cls, result[:, self.model.num_prefix_tokens :].mean(1)], -1)
                        if self.profile.output == "cls+mean"
                        else cls
                    )
        if tuple(result.shape) != (len(x), self.profile.dim):
            raise ValueError(f"Unexpected embedding shape {tuple(result.shape)}")
        return result.float().cpu().numpy()


def encode_safe(encoder, tensor):
    """Reduce batch size after CUDA OOM, preserving rows and inference precision."""
    import torch

    try:
        return encoder.encode_tensor(tensor)
    except torch.cuda.OutOfMemoryError:
        if len(tensor) == 1:
            raise
    # Retry outside the exception handler so failed-forward tensors can be freed.
    torch.cuda.empty_cache()
    half = max(1, len(tensor) // 2)
    encoder.batch_size = min(encoder.batch_size, half)
    return np.concatenate(
        [
            encode_safe(encoder, tensor[start : start + half])
            for start in range(0, len(tensor), half)
        ]
    )

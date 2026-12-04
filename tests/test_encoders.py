import numpy as np
import pytest
from PIL import Image

from pfm_robu.encoders.profiles import get_profile


def test_virchow_pooling_excludes_register_tokens():
    torch = pytest.importorskip("torch")
    from pfm_robu.encoders.local import LocalEncoder

    class TokenModel:
        num_prefix_tokens = 5

        def __call__(self, x):
            tokens = torch.zeros(len(x), 7, 1280)
            tokens[:, 0] = 10
            tokens[:, 1:5] = 999
            tokens[:, 5] = 1
            tokens[:, 6] = 3
            return tokens

    encoder = LocalEncoder.__new__(LocalEncoder)
    encoder.profile = get_profile("virchow2")
    encoder.device = torch.device("cpu")
    encoder.precision = "fp32"
    encoder.transform = lambda im: torch.zeros(3, 224, 224)
    encoder.model = TokenModel()
    output = encoder([Image.new("RGB", (224, 224))])
    np.testing.assert_array_equal(output[:, :1280], 10)
    np.testing.assert_array_equal(output[:, 1280:], 2)
    encoder.profile = get_profile("virchow2", output="cls")
    assert encoder([Image.new("RGB", (224, 224))]).shape == (1, 1280)


def test_genbio_requires_local_custom_code_and_safetensors(tmp_path):
    from pfm_robu.encoders.local import checkpoint_files

    profile = get_profile("genbio-pathfm")
    directory = tmp_path / profile.directory
    directory.mkdir()
    for name in ["model.safetensors", "config.json", "configuration_genbio_pathfm.py"]:
        (directory / name).touch()
    with pytest.raises(FileNotFoundError, match="modeling_genbio_pathfm.py"):
        checkpoint_files(profile, tmp_path)
    (directory / "modeling_genbio_pathfm.py").touch()
    assert len(checkpoint_files(profile, tmp_path)) == 4


def test_genbio_normalizes_rgb_and_preserves_channel_cls_output(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    transformers = pytest.importorskip("transformers")
    from pfm_robu.encoders.local import LocalEncoder

    class ChannelEncoder(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=(-2, -1)).repeat_interleave(1536, dim=1)

    directory = tmp_path / "GenBio-PathFM"
    directory.mkdir()
    for name in [
        "model.safetensors",
        "config.json",
        "configuration_genbio_pathfm.py",
        "modeling_genbio_pathfm.py",
    ]:
        (directory / name).touch()
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return ChannelEncoder()

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load)
    encoder = LocalEncoder(get_profile("genbio-pathfm"), tmp_path, device="cpu")
    result = encoder([Image.new("RGB", (256, 256), (64, 128, 192))])
    assert result.shape == (1, 4608)
    expected = (np.array([64, 128, 192]) / 255 - [0.697, 0.575, 0.728]) / [
        0.188,
        0.240,
        0.187,
    ]
    np.testing.assert_allclose(result[0, ::1536], expected, atol=1e-6)
    assert calls == [
        (
            directory,
            {"local_files_only": True, "trust_remote_code": True, "use_safetensors": True},
        )
    ]


def test_kaiko_uses_release_weights_and_crops_non_square_input(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    from timm.models import vision_transformer

    from pfm_robu.encoders.local import LocalEncoder

    class ImageEncoder(torch.nn.Module):
        def forward(self, x):
            self.pixels = x.detach().clone()
            return torch.zeros(len(x), 768)

    model = ImageEncoder()
    calls = []

    def create(architecture, **kwargs):
        calls.append((architecture, kwargs))
        return model

    directory = tmp_path / "Kaiko-ViT-B-8"
    directory.mkdir()
    torch.save({}, directory / "vitb8.pth")
    monkeypatch.setattr(timm, "create_model", create)
    monkeypatch.setattr(vision_transformer, "checkpoint_filter_fn", lambda state, _: state)
    encoder = LocalEncoder(get_profile("kaiko-vitb8"), tmp_path, device="cpu")
    image = Image.new("RGB", (256, 128), "white")
    image.paste("red", (0, 0, 64, 128))
    image.paste("blue", (192, 0, 256, 128))
    assert encoder([image]).shape == (1, 768)
    # Centre cropping retains white here; stretching the full crop would retain red.
    np.testing.assert_allclose(model.pixels[0, :, 112, 32].numpy(), 1)
    assert calls == [
        (
            "vit_base_patch8_224",
            {"pretrained": False, "num_classes": 0, "dynamic_img_size": True},
        )
    ]


def test_slide_model_rejects_wrong_recipes_and_partial_slides(tmp_path):
    import h5py

    from pfm_robu.embeddings.slide import validate_slide_input
    from pfm_robu.embeddings.storage import canonical

    p = {
        "dataset": {"kind": "wsi"},
        "profile": get_profile("phikon-v2").as_dict(),
        "max_tiles": None,
    }
    with h5py.File(tmp_path / "f.h5", "w") as f:
        f.attrs["complete"] = True
        f.create_dataset("features", data=np.zeros((2, 1024)))
        f.attrs["provenance"] = canonical(p)
        with pytest.raises(ValueError, match="requires conch"):
            validate_slide_input(f, "titan")
        p["profile"] = get_profile("conch-v1.5").as_dict()
        p["max_tiles"] = 2
        f.attrs["provenance"] = canonical(p)
        with pytest.raises(ValueError, match="full-slide"):
            validate_slide_input(f, "titan")
        p["max_tiles"] = None
        p["dataset"]["kind"] = "pathorob"
        f.attrs["provenance"] = canonical(p)
        with pytest.raises(ValueError, match="raw-WSI"):
            validate_slide_input(f, "mean")


def test_musk_adapter_uses_multiscale_unnormalized_image_features(tmp_path, monkeypatch):
    """Use a dummy model, not the downloaded MUSK checkpoint."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from pfm_robu.encoders import local

    weight = tmp_path / "fake.safetensors"
    weight.touch()
    monkeypatch.setattr(local, "checkpoint_files", lambda *_: [weight])
    monkeypatch.setattr(local, "load_state", lambda *_: {})
    calls = []

    class DummyMusk(torch.nn.Module):
        def forward(self, image, **kwargs):
            calls.append(kwargs)
            assert image.shape[1:] == (3, 384, 384)
            return torch.ones(len(image), 2048), None

    module = SimpleNamespace(musk_large_patch16_384=DummyMusk)
    monkeypatch.setattr(local, "load_local_module", lambda *_: module)
    encoder = local.LocalEncoder(get_profile("musk"), tmp_path, device="cpu")
    features = encoder([Image.new("RGB", (256, 256))])
    assert features.shape == (1, 2048)
    assert calls == [{"with_head": False, "out_norm": False, "ms_aug": True, "return_global": True}]
    np.testing.assert_array_equal(features, 1)


def test_ctranspath_conv_stem_matches_original_flattened_layout():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from pfm_robu.encoders.ctranspath import ConvStem

    # Only exercise the stem with synthetic tensors, no foundation-model weights.
    stem = ConvStem(img_size=16, embed_dim=96, norm_layer=torch.nn.LayerNorm).eval()
    tensor = torch.arange(3 * 16 * 16, dtype=torch.float32).reshape(1, 3, 16, 16) / 255
    with torch.inference_mode():
        original = stem.norm(stem.proj(tensor).flatten(2).transpose(1, 2))
        adapted = stem(tensor).reshape(1, 16, 96)
    torch.testing.assert_close(original, adapted)


def test_ctranspath_loads_legacy_stage_layout_strictly(monkeypatch):
    """Check old-to-new Swin stage placement with a tiny synthetic checkpoint."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from timm.models.swin_transformer import SwinTransformer

    from pfm_robu.encoders import ctranspath

    def tiny(**kwargs):
        return SwinTransformer(**kwargs, embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 2, 4, 8))

    expected = tiny(img_size=224, embed_layer=ctranspath.ConvStem, num_classes=0)
    legacy = {}
    for key, value in expected.state_dict().items():
        if ".downsample." in key:
            parts = key.split(".")
            parts[1] = str(int(parts[1]) - 1)
            key = ".".join(parts)
        legacy[key] = value.clone()
    legacy["layers.0.blocks.0.attn_mask"] = torch.zeros(1)
    monkeypatch.setattr(ctranspath, "SwinTransformer", tiny)
    actual = ctranspath.create_ctranspath({"model": legacy})
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key], value)

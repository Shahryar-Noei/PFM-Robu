"""Explicit physical extraction recipes, distinct from network tensor sizes.

The 0.5 MPP settings are baseline inference recipes, not claims that all encoders
were trained at only one resolution. See the README section on preprocessing.
"""

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Profile:
    name: str
    directory: str
    mpp: float
    tile_size: int
    input_size: int
    dim: int
    output: str
    interpolation: str = "bilinear"
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    @property
    def field_um(self) -> float:
        return self.mpp * self.tile_size

    def as_dict(self) -> dict:
        return asdict(self)


PROFILES = {
    p.name: p
    for p in [
        Profile("uni2-h", "UNI2-h", 0.5, 256, 224, 1536, "cls"),
        Profile("phikon-v2", "Phikon-v2", 0.5, 224, 224, 1024, "cls", "bicubic"),
        Profile("conch-v1.5", "CONCH-v1.5", 0.5, 512, 448, 768, "image"),
        Profile("h0-mini", "H0-mini", 0.5, 224, 224, 768, "cls", "bicubic"),
        Profile(
            "h-optimus-0",
            "H-optimus-0",
            0.5,
            224,
            224,
            1536,
            "cls",
            "bicubic",
            (0.707223, 0.578729, 0.703617),
            (0.211883, 0.230117, 0.177517),
        ),
        Profile("virchow2", "Virchow2", 0.5, 224, 224, 2560, "cls+mean", "bicubic"),
        Profile(
            "genbio-pathfm",
            "GenBio-PathFM",
            0.5,
            224,
            224,
            4608,
            "cls",
            "bilinear",
            (0.697, 0.575, 0.728),
            (0.188, 0.240, 0.187),
        ),
        Profile(
            "kaiko-vitb8",
            "Kaiko-ViT-B-8",
            0.5,
            256,
            224,
            768,
            "cls",
            "bilinear",
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5),
        ),
        # CTransPath recommends trying 1.0 MPP first. These physical recipes
        # apply to WSIs; benchmark crops always retain their released field.
        Profile("ctranspath", "CTransPath", 1.0, 224, 224, 768, "image"),
        Profile(
            "musk",
            "MUSK",
            0.5,
            384,
            384,
            2048,
            "image",
            "bicubic",
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5),
        ),
    ]
}


def get_profile(name: str, mpp=None, tile_size=None, output=None) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"Unknown encoder {name!r}; choose from {', '.join(PROFILES)}")
    p = PROFILES[name]
    if mpp is not None:
        if not 0 < mpp < 100:
            raise ValueError("Target MPP must be positive and <100")
        p = replace(p, mpp=float(mpp))
    if tile_size is not None:
        if tile_size < 1:
            raise ValueError("Tile size must be positive")
        p = replace(p, tile_size=tile_size)
    if output is not None:
        allowed = {"cls", "cls+mean"} if name in {"h0-mini", "virchow2"} else {p.output}
        if output not in allowed:
            raise ValueError(f"{name} supports output modes {sorted(allowed)}")
        base = 768 if name == "h0-mini" else 1280
        dim = base * (2 if output == "cls+mean" else 1) if len(allowed) > 1 else p.dim
        p = replace(p, output=output, dim=dim)
    return p

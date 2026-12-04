from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pfm_robu.encoders.profiles import get_profile
from pfm_robu.preprocessing.tissue import integral_mask, tissue_fraction, tissue_mask
from pfm_robu.preprocessing.wsi import make_geometry, read_tile, resolve_mpp, select_coordinates


class FakeSlide:
    dimensions = (896, 896)
    properties = {"openslide.mpp-x": "0.25", "openslide.mpp-y": "0.25"}
    level_downsamples = (1.0, 2.0, 4.0)

    def get_thumbnail(self, size):
        image = Image.new("RGB", (100, 100), "white")
        image.paste((170, 40, 120), (0, 0, 50, 100))
        return image

    def read_region(self, coord, level, size):
        self.last_read = (coord, level, size)
        return Image.new("RGBA", size, (170, 40, 120, 255))


@pytest.mark.parametrize("color", ["white", "black", "gray"])
def test_blank_slides_have_no_tissue(color):
    mask, _ = tissue_mask(Image.new("RGB", (32, 32), color))
    assert not mask.any()


def test_otsu_detects_tissue_and_excludes_glass():
    mask, _ = tissue_mask(FakeSlide().get_thumbnail(None))
    assert mask[:, :50].all()
    assert not mask[:, 50:].any()


def test_physical_geometry_and_coordinates():
    slide = FakeSlide()
    geometry = make_geometry(slide, get_profile("virchow2"))
    assert (geometry.width_lv0, geometry.level, geometry.read_width) == (448, 1, 224)
    coords, fractions, *_ = select_coordinates(slide, geometry, min_tissue=0.9)
    np.testing.assert_array_equal(coords, [[0, 0], [0, 448]])
    assert (fractions == 1).all()
    image = read_tile(slide, coords[1], geometry)
    assert image.size == (224, 224)
    assert slide.last_read == ((0, 448), 1, (224, 224))


def test_anisotropic_mpp_preserves_square_physical_field():
    slide = SimpleNamespace(
        properties={"openslide.mpp-x": "0.25", "openslide.mpp-y": "0.5"},
        level_downsamples=(1, 2, 4),
    )
    g = make_geometry(slide, get_profile("virchow2"))
    assert (g.width_lv0, g.height_lv0, g.level) == (448, 224, 0)
    assert g.width_lv0 * g.mpp_x == g.height_lv0 * g.mpp_y


def test_missing_mpp_is_not_guessed_from_objective_power():
    with pytest.raises(ValueError, match="MPP"):
        resolve_mpp({"openslide.objective-power": "40"})
    assert resolve_mpp({}, (0.25, 0.26)) == (0.25, 0.26, "manifest_override")


def test_upsampling_requires_opt_in():
    with pytest.raises(ValueError, match="upsampling"):
        make_geometry(FakeSlide(), get_profile("virchow2", mpp=0.1))
    assert (
        make_geometry(FakeSlide(), get_profile("virchow2", mpp=0.1), allow_upsample=True).level == 0
    )


def test_mask_fraction_uses_both_axes():
    mask = np.zeros((10, 20), bool)
    mask[:5, :10] = True
    assert tissue_fraction(integral_mask(mask), 0, 0, 1000, 500, (2000, 1000)) == 1
    assert tissue_fraction(integral_mask(mask), 1000, 0, 1000, 500, (2000, 1000)) == 0


def test_model_tensor_size_is_separate_from_field_of_view():
    uni, conch = get_profile("uni2-h"), get_profile("conch-v1.5")
    assert (uni.tile_size, uni.input_size, uni.field_um) == (256, 224, 128)
    assert (conch.tile_size, conch.input_size, conch.field_um) == (512, 448, 256)
    assert get_profile("virchow2", output="cls").dim == 1280


def test_shared_centres_have_exact_count_unique_sites_and_valid_native_crops():
    from pfm_robu.encoders.profiles import PROFILES
    from pfm_robu.preprocessing.wsi import select_shared_centres

    slide = SimpleNamespace(
        dimensions=(12000, 12000),
        properties={"openslide.mpp-x": "0.25", "openslide.mpp-y": "0.5"},
        level_downsamples=(1, 2, 4),
    )
    geometries = {name: make_geometry(slide, p) for name, p in PROFILES.items()}
    integral = integral_mask(np.ones((120, 120), dtype=bool))
    kwargs = dict(count=2000, spacing_um=56, min_tissue=0.5, seed=123)
    centres, fractions, eligible = select_shared_centres(
        integral, slide.dimensions, geometries, **kwargs
    )
    assert centres.shape == (2000, 2)
    assert len(np.unique(centres, axis=0)) == 2000
    assert eligible > 2000
    assert (fractions == 1).all()
    repeated, _, _ = select_shared_centres(integral, slide.dimensions, geometries, **kwargs)
    np.testing.assert_array_equal(centres, repeated)
    changed, _, _ = select_shared_centres(
        integral, slide.dimensions, geometries, **{**kwargs, "seed": 124}
    )
    assert not np.array_equal(centres, changed)
    for geometry in geometries.values():
        corners = centres - (geometry.width_lv0 // 2, geometry.height_lv0 // 2)
        assert (corners >= 0).all()
        assert (corners[:, 0] + geometry.width_lv0 <= slide.dimensions[0]).all()
        assert (corners[:, 1] + geometry.height_lv0 <= slide.dimensions[1]).all()
        assert geometry.width_lv0 * geometry.mpp_x == geometry.height_lv0 * geometry.mpp_y


def test_shared_tissue_threshold_applies_to_every_model_footprint():
    from pfm_robu.preprocessing.wsi import select_shared_centres

    slide = SimpleNamespace(
        dimensions=(4000, 4000), properties=FakeSlide.properties, level_downsamples=(1, 2, 4)
    )
    geometries = {
        name: make_geometry(slide, get_profile(name)) for name in ("phikon-v2", "conch-v1.5")
    }
    mask = np.zeros((200, 200), dtype=bool)
    mask[20:180, 20:100] = True
    integral = integral_mask(mask)
    centres, fractions, _ = select_shared_centres(
        integral,
        slide.dimensions,
        geometries,
        count=10,
        spacing_um=56,
        min_tissue=0.75,
        seed=2,
    )
    for centre, minimum in zip(centres, fractions, strict=True):
        actual = []
        for g in geometries.values():
            corner = centre - (g.width_lv0 // 2, g.height_lv0 // 2)
            actual.append(
                tissue_fraction(integral, *corner, g.width_lv0, g.height_lv0, slide.dimensions)
            )
        assert min(actual) >= 0.75
        assert minimum == pytest.approx(min(actual))


def test_shared_sampling_does_not_duplicate_sites_when_tissue_is_insufficient():
    from pfm_robu.preprocessing.wsi import select_shared_centres

    g = make_geometry(FakeSlide(), get_profile("phikon-v2"))
    with pytest.raises(ValueError, match="No centres duplicated"):
        select_shared_centres(
            integral_mask(np.zeros((100, 100), dtype=bool)),
            FakeSlide.dimensions,
            {"phikon-v2": g},
            count=2000,
            spacing_um=56,
            min_tissue=0.5,
            seed=0,
        )


def test_otsu_excludes_near_black_padding_before_fitting_threshold():
    pixels = np.zeros((100, 100, 3), dtype=np.uint8)
    # Tiny channel differences in black padding yield maximal HSV saturation.
    pixels[:80, :, 0] = 1
    pixels[80:, :50] = (250, 250, 250)
    pixels[80:, 50:] = (190, 160, 180)
    image = Image.fromarray(pixels)
    original, original_threshold = tissue_mask(image)
    mask, threshold = tissue_mask(image, min_brightness=32)
    assert original_threshold > threshold
    assert not original[80:, 50:].any()
    assert not mask[:80].any()
    assert not mask[80:, :50].any()
    assert mask[80:, 50:].all()
    blank, blank_threshold = tissue_mask(Image.new("RGB", (8, 8), (1, 0, 0)), min_brightness=32)
    assert not blank.any() and blank_threshold == 0


def test_tissue_brightness_setting_is_validated_and_loaded(tmp_path):
    from pfm_robu.config import load_config

    config = tmp_path / "test.yaml"
    base = "dataset: {name: test, kind: wsi}\ntissue: {min_brightness: %s}\n"
    config.write_text(base % 32)
    assert load_config(config).tissue["min_brightness"] == 32
    for invalid in [-1, 255, 32.5]:
        config.write_text(base % invalid)
        with pytest.raises(ValueError, match="min_brightness"):
            load_config(config)

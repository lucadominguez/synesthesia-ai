"""Tests for the canonical neural style contract models."""

import json
import re

import pytest
from pydantic import ValidationError

from synesthesia_contracts import (
    Motion,
    Passage,
    ProvenanceRecord,
    StyleSpan,
    StyleVector,
)
from synesthesia_contracts.export import SCHEMA_PATH, build_schema

SHA = "sha256:" + "a" * 64
SHA_B_ADDR = "sha256:" + "b" * 64


def make_provenance(**overrides):
    defaults = {
        "id": "prov-1",
        "source_text_sha256": SHA,
        "tribe_source_revision": "rev-abc",
        "tribe_checkpoint": "ckpt-1",
        "text_encoder": "t5",
        "dataset_manifests": ["datasets/v1.json", "datasets/v2.json"],
        "basis_version": "basis-v3",
        "policy_version": "policy-v2",
        "font_file_sha256": SHA,
        "neural_features_sha256": SHA,
        "style_vector_sha256": SHA,
        "real_inference": False,
        "model_mode": "fixture",
    }
    defaults.update(overrides)
    return ProvenanceRecord(**defaults)


def make_style(**overrides: dict) -> StyleVector:
    defaults = {
        "font_family": "Inter",
        "oklch": (0.6, 0.12, 220.0),
        "font_weight": 400,
        "font_width": 100,
        "font_slant": 0.0,
        "scale": 1.0,
        "letter_spacing_em": 0.0,
        "word_spacing_em": 0.0,
        "baseline_em": 0.0,
    }
    if "motion" not in overrides:
        defaults["motion"] = Motion()
    defaults.update(overrides)
    return StyleVector(**defaults)


# --- Motion ---


def test_motion_default_is_none_zero():
    m = Motion()
    assert m.kind == "none"
    assert m.amplitude == 0
    assert m.period_ms == 0


@pytest.mark.parametrize("kind", ["none", "pulse", "drift", "tremor"])
def test_motion_kinds_valid(kind):
    params = (
        {"kind": "none", "amplitude": 0, "period_ms": 0}
        if kind == "none"
        else {"kind": kind, "amplitude": 0.5, "period_ms": 500}
    )
    assert Motion(**params).kind == kind


@pytest.mark.parametrize("kind", ["other", "wobble", 1, ""])
def test_motion_kind_invalid_value_rejected(kind):
    with pytest.raises(ValidationError):
        Motion(kind=kind)


@pytest.mark.parametrize("bad", [-0.01, 1.01, 2.0])
def test_motion_amplitude_out_of_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        Motion(kind="pulse", amplitude=bad, period_ms=100)


def test_motion_amplitude_valid_for_none_requires_zero():
    with pytest.raises(ValidationError):
        Motion(kind="none", amplitude=0.5, period_ms=0)


def test_motion_none_with_period_invalid():
    with pytest.raises(ValidationError):
        Motion(kind="none", amplitude=0.0, period_ms=100)


def test_motion_non_none_zero_period_invalid():
    with pytest.raises(ValidationError):
        Motion(kind="pulse", amplitude=0.1, period_ms=0)


def test_motion_period_upper_bound_invalid():
    with pytest.raises(ValidationError):
        Motion(kind="pulse", amplitude=0.1, period_ms=20001)


def test_motion_period_lower_bound_invalid():
    with pytest.raises(ValidationError):
        Motion(kind="none", amplitude=0, period_ms=-1)


# --- StyleVector ---


def test_stylevector_valid():
    sv = make_style()
    assert sv.font_family == "Inter"
    assert sv.motion.kind == "none"


def test_stylevector_empty_font_family_rejected():
    with pytest.raises(ValidationError):
        make_style(font_family="")


@pytest.mark.parametrize("bad", [(1.2, 0.1, 200.0), (0.0, -0.01, 200.0)], )
def test_stylevector_oklch_l_chroma_out_of_range(bad):
    with pytest.raises(ValidationError):
        make_style(oklch=bad)


def test_stylevector_oklch_wrong_length_rejected():
    with pytest.raises(ValidationError):
        make_style(oklch=(0.5, 0.1, 200.0, 0.0))


def test_stylevector_oklch_hue_upper_inclusive_invalid():
    with pytest.raises(ValidationError):
        make_style(oklch=(0.5, 0.1, 360.0))


def test_stylevector_oklch_hue_bound_valid():
    assert make_style(oklch=(0.5, 0.1, 359.9999)).oklch[2] < 360


@pytest.mark.parametrize("bad", [99, 901, 0, 1000])
def test_stylevector_font_weight_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        make_style(font_weight=bad)


@pytest.mark.parametrize("good", [100, 900])
def test_stylevector_font_weight_bounds_valid(good):
    assert make_style(font_weight=good).font_weight == good


@pytest.mark.parametrize("bad", [74, 126])
def test_stylevector_font_width_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        make_style(font_width=bad)


@pytest.mark.parametrize("good", [75, 125])
def test_stylevector_font_width_bounds_valid(good):
    assert make_style(font_width=good).font_width == good


@pytest.mark.parametrize("bad", [-12.01, 0.5])
def test_stylevector_font_slant_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        make_style(font_slant=bad)


@pytest.mark.parametrize("good", [-12.0, 0.0])
def test_stylevector_font_slant_bounds_valid(good):
    assert make_style(font_slant=good).font_slant == good


@pytest.mark.parametrize("bad", [0.79, 1.26])
def test_stylevector_scale_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        make_style(scale=bad)


@pytest.mark.parametrize("bad", [-0.05, 0.19])
def test_stylevector_letter_spacing_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        make_style(letter_spacing_em=bad)


@pytest.mark.parametrize("bad", [-0.03, 0.21])
def test_stylevector_word_spacing_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        make_style(word_spacing_em=bad)


@pytest.mark.parametrize("bad", [-0.11, 0.11])
def test_stylevector_baseline_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        make_style(baseline_em=bad)


# --- Passage ---


def test_passage_accepts_hello_0_5():
    p = Passage(document_id="d1", passage_id="p1", text="hello", language="en", start=0, end=5)
    assert p.end - p.start == len(p.text) == 5


def test_passage_rejects_inverted_or_equal_span():
    for start, end in [(5, 0), (0, 0), (2, 2), (6, 5)]:
        with pytest.raises(ValidationError):
            Passage(document_id="d1", passage_id="p1", text="hello", language="en", start=start, end=end)


def test_passage_rejects_range_text_mismatch():
    with pytest.raises(ValidationError):
        Passage(document_id="d1", passage_id="p1", text="hello", language="en", start=0, end=4)


def test_passage_rejects_negative_start():
    with pytest.raises(ValidationError):
        Passage(document_id="d1", passage_id="p1", text="hello", language="en", start=-1, end=5)


def test_passage_unicode_code_point_semantics_emoji():
    # Each emoji is a single Unicode code point but 2 UTF-16 code units.
    text = "a" + "\N{GRINNING FACE}" + "b"  # len == 3 code points
    assert len(text) == 3
    p = Passage(document_id="d1", passage_id="p1", text=text, language="en", start=0, end=3)
    assert p.end - p.start == len(text)


def test_passage_unicode_rejects_utf16_centric_length():
    # If offsets were UTF-16 units the range would be 4, which must fail.
    text = "a\N{GRINNING FACE}b"
    with pytest.raises(ValidationError):
        Passage(document_id="d1", passage_id="p1", text=text, language="en", start=0, end=4)


def test_passage_empty_ids_rejected():
    with pytest.raises(ValidationError):
        Passage(document_id="", passage_id="p1", text="hello", language="en", start=0, end=5)


# --- StyleSpan ---


def test_stylespan_valid():
    sp = StyleSpan(start=0, end=4, style=make_style(), confidence=0.9, provenance_id="prov-1")
    assert sp.end == 4


def test_stylespan_rejects_inverted_or_equal():
    for start, end in [(1, 0), (3, 3)]:
        with pytest.raises(ValidationError):
            StyleSpan(start=start, end=end, style=make_style(), confidence=0.9, provenance_id="prov-1")


def test_stylespan_rejects_negative_start():
    with pytest.raises(ValidationError):
        StyleSpan(start=-1, end=1, style=make_style(), confidence=0.9, provenance_id="prov-1")


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_stylespan_confidence_bounds_invalid(bad):
    with pytest.raises(ValidationError):
        StyleSpan(start=0, end=1, style=make_style(), confidence=bad, provenance_id="prov-1")


def test_stylespan_empty_provenance_rejected():
    with pytest.raises(ValidationError):
        StyleSpan(start=0, end=1, style=make_style(), confidence=0.5, provenance_id="")


# --- ProvenanceRecord ----------------------------------------------------


def test_provenance_valid_fixture():
    prov = make_provenance()
    assert prov.real_inference is False
    assert prov.model_mode == "fixture"


def test_provenance_valid_real():
    prov = make_provenance(real_inference=True, model_mode="real")
    assert prov.real_inference is True


@pytest.mark.parametrize("mode,real", [("real", False), ("fixture", True)])
def test_provenance_mode_real_consistency(mode, real):
    with pytest.raises(ValidationError):
        make_provenance(real_inference=real, model_mode=mode)


@pytest.mark.parametrize("bad", ["sha256:abc", "sha256:" + "g" * 64, "md5:" + "a" * 64, "sha256:" + "A" * 64, "abc"])
def test_provenance_hash_format_rejected(bad):
    with pytest.raises(ValidationError):
        make_provenance(source_text_sha256=bad)


def test_provenance_hash_format_accepted():
    assert make_provenance(source_text_sha256="sha256:" + "0123456789abcdef" * 4)


def test_provenance_dataset_manifests_require_at_least_one():
    with pytest.raises(ValidationError):
        make_provenance(dataset_manifests=[])


def test_provenance_empty_id_rejected():
    with pytest.raises(ValidationError):
        make_provenance(id="")


def test_provenance_revision_is_not_required_hash():
    # Revisions/versions are plain strings, not assumed sha256 forms.
    prov = make_provenance(tribe_source_revision="release-2024.11", basis_version="any-tag")
    assert prov.basis_version == "any-tag"


# --- Exported schema ------------------------------------------------------


# --- Strict input coercion ------------------------------------------------

# Every public contract model must reject foreign JSON types outright instead of
# silently coercing them. These are real wire-integrity regressions: accepting
# `"400"` for font_weight or `1` for real_inference lets corrupt callers slip
# through with values the schema never promised to hold.


@pytest.mark.parametrize(
    "bad",
    [
        {"font_weight": "400"},  # str for int
        {"font_weight": 400.0},    # float for int
    ],
)
def test_stylevector_rejects_forbidden_font_weight_types(bad):
    with pytest.raises(ValidationError):
        make_style(**bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"start": "0"},              # str for int
        {"start": 1.0},              # float for int
    ],
)
def test_passage_rejects_forbidden_start_types(bad):
    with pytest.raises(ValidationError):
        Passage(document_id="d1", passage_id="p1", text="hello", language="en", **bad, end=5)


def test_provenance_rejects_forbidden_real_inference_types():
    for bad in (1, "true", 0, "false"):
        with pytest.raises(ValidationError):
            make_provenance(real_inference=bad, model_mode="fixture")


def test_stylevector_rejects_string_oklch_components():
    for bad in (
        ("0.5", 0.1, 200.0),
        (0.5, "0.1", 200.0),
        (0.5, 0.1, "200.0"),
        ("0.5", "0.1", "200.0"),
    ):
        with pytest.raises(ValidationError):
            make_style(oklch=bad)


def test_motion_rejects_string_float_and_int_fields():
    with pytest.raises(ValidationError):
        Motion(kind="pulse", amplitude="0.5", period_ms=100)
    with pytest.raises(ValidationError):
        Motion(kind="pulse", amplitude=0.5, period_ms="100")


def test_stylespan_rejects_string_confidence():
    with pytest.raises(ValidationError):
        StyleSpan(start=0, end=1, style=make_style(), confidence="0.9", provenance_id="prov-1")


# --- JSON Schema dialect and meta-validation -------------------------------

DRAFT_07 = "http://json-schema.org/draft-07/schema#"


def test_exported_schema_declares_draft07_dialect():
    assert build_schema()["$schema"] == DRAFT_07


def test_exported_schema_uses_definitions_not_defs():
    schema = build_schema()
    assert "definitions" in schema
    assert "$defs" not in schema
    assert "prefixItems" not in json.dumps(schema)


def test_exported_schema_has_no_draft2020_keywords():
    # Draft-07 has no prefixItems / $defs / $dynamicRef / $vocabulary; the whole
    # document must be free of keywords the declared draft-07 dialect cannot express.
    serialized = json.dumps(build_schema())
    for bad in ("prefixItems", "$defs", "$dynamicRef", "$vocabulary", "minContains", "maxContains"):
        assert bad not in serialized, f"draft-07 schema must not contain {bad!r}"


def test_exported_schema_validates_against_draft07_metaschema():
    from jsonschema import Draft7Validator

    csv = Draft7Validator.check_schema(build_schema())


def test_exported_schema_refs_resolve_within_definitions():
    schema = build_schema()
    body = json.dumps(schema)
    # Every $ref must point into definitions (draft-07 home for subschemas).
    assert '"$ref": "#/definitions/' in body
    assert '#/$defs/' not in body


def test_exported_schema_oklch_is_typed_tuple():
    schema = build_schema()
    oklch = schema["definitions"]["StyleVector"]["properties"]["oklch"]
    assert oklch["type"] == "array"
    assert len(oklch["items"]) == 3
    assert oklch["minItems"] == 3
    assert oklch["maxItems"] == 3
    mods = [  # ensure each element carries its bound + the strong tuple titles
        {"minimum": 0, "maximum": 1, "title": "OkLchLightness"},
        {"minimum": 0, "maximum": 0.4, "title": "OkLchChroma"},
        {"minimum": 0, "exclusiveMaximum": 360, "title": "OkLchHue"},
    ]
    for schema_elt, expected in zip(oklch["items"], mods):
        for k, v in expected.items():
            assert schema_elt.get(k) == v, f"expected {k}={v!r} in {schema_elt}"


def test_exported_schema_is_valid_json_file_and_sorted():
    assert SCHEMA_PATH.exists()
    raw = SCHEMA_PATH.read_text()
    data = json.loads(raw)
    assert list(data.keys()) == sorted(data.keys())
    assert raw.endswith("\n")
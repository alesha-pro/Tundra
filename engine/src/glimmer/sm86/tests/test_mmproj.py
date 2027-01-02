"""Synthetic checks for lazy mmproj GGUF vision weights."""
import gc
import json
import struct
import sys
import weakref
from collections.abc import Mapping
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_mmproj import gguf_weights, _decode, _Tensor, _parse_header

torch = pytest.importorskip("torch")

HIDDEN = 32
HEADS = 4
INTERMEDIATE = 64
ADAPTER = 16
OUT_HIDDEN = 32
PATCH = 14
PATCH_DIM = 3 * 2 * PATCH * PATCH
GRID = (2, 2)


def _config(hidden=HIDDEN):
    return {
        "projector_hidden_size": ADAPTER,
        "vision_config": {
            "hidden_size": hidden,
            "num_attention_heads": HEADS,
            "intermediate_size": INTERMEDIATE,
            "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000.0},
            "patch_size": PATCH,
            "patch_temporal": 2,
            "pos_emb_height": 2,
            "pos_emb_width": 2,
        },
        "text_config": {"hidden_size": OUT_HIDDEN, "rms_norm_eps": 1e-5},
    }


def _string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _metadata_bytes(metadata):
    def value(item):
        if isinstance(item, bool):
            return 7, struct.pack("<B", int(item))
        if isinstance(item, int):
            return 4, struct.pack("<I", item)
        if isinstance(item, float):
            return 6, struct.pack("<f", item)
        if isinstance(item, str):
            return 8, _string(item)
        if isinstance(item, list):
            if all(isinstance(x, float) for x in item):
                return 9, struct.pack("<IQ", 6, len(item)) + b"".join(
                    struct.pack("<f", x) for x in item)
            if all(isinstance(x, int) and not isinstance(x, bool) for x in item):
                return 9, struct.pack("<IQ", 4, len(item)) + b"".join(
                    struct.pack("<I", x) for x in item)
        raise TypeError(type(item))

    out = bytearray()
    for key, item in metadata.items():
        qtype, payload = value(item)
        out += _string(key) + struct.pack("<I", qtype) + payload
    return bytes(out)


def _write_gguf(path, entries, metadata=None, version=3, alignment=32, offsets=None):
    """Write a minimal GGUF v3 file. Each entry is (name, dims, qtype, payload)."""
    entries = list(entries)
    if metadata is None:
        metadata = {
            "general.architecture": "clip",
            "general.type": "mmproj",
            "clip.has_vision_encoder": True,
            "clip.vision.image_mean": [0.5, 0.5, 0.5],
        }
    metadata = dict(metadata)
    metadata.setdefault("general.alignment", alignment)
    header = bytearray(b"GGUF" + struct.pack("<IQQ", version, len(entries), len(metadata)))
    header += _metadata_bytes(metadata)
    infos = bytearray()
    payloads = bytearray()
    for index, (name, dims, qtype, payload) in enumerate(entries):
        if offsets is not None:
            offset = offsets[index]
            payloads += payload
        else:
            offset = (len(payloads) + alignment - 1) // alignment * alignment
            payloads += b"\0" * (offset - len(payloads)) + payload
        infos += (_string(name) + struct.pack("<I", len(dims))
                  + struct.pack("<" + "Q" * len(dims), *dims)
                  + struct.pack("<IQ", qtype, offset))
    header += infos
    data_start = (len(header) + alignment - 1) // alignment * alignment
    header += b"\0" * (data_start - len(header))
    Path(path).write_bytes(bytes(header) + bytes(payloads))
    return Path(path)


def _bytes(tensor):
    tensor = tensor.detach().cpu().contiguous()
    return bytes(tensor.untyped_storage())


def _f32(name, tensor, dims=None):
    tensor = tensor.detach().cpu().float().contiguous()
    dims = tuple(reversed(tensor.shape)) if dims is None else dims
    return name, dims, 0, _bytes(tensor)


def _interleave(tensor):
    shape = tensor.shape
    return (tensor.reshape(HEADS, 2, shape[0] // HEADS // 2, *shape[1:])
                 .transpose(1, 2).reshape(shape))


def _full_fixture(tmp_path, metadata=None, mixed=False, folded=False):
    torch.manual_seed(11)
    config = _config()
    entries, expected = [], {}

    def add_plain(source, target, shape):
        value = torch.randn(shape) * 0.05
        entries.append(_f32(source, value))
        expected[target] = value

    add_plain("v.pre_ln.weight", "vision_tower.ln_pre.weight", (HIDDEN,))
    add_plain("v.pre_ln.bias", "vision_tower.ln_pre.bias", (HIDDEN,))
    add_plain("v.post_ln.weight", "vision_tower.ln_post.weight", (HIDDEN,))
    add_plain("v.post_ln.bias", "vision_tower.ln_post.bias", (HIDDEN,))
    position = torch.randn(4, HIDDEN) * 0.05
    entries.append(_f32("v.position_embd.weight", position))
    expected["vision_tower.patch_embedder.position_embedding_table.weight"] = position

    w0 = torch.randn(HIDDEN, 3, PATCH, PATCH) * 0.05
    w1 = torch.randn(HIDDEN, 3, PATCH, PATCH) * 0.05
    entries.append(_f32("v.patch_embd.weight", w0))
    patch_name = "vision_tower.patch_embedder.patch_embedding.weight"
    if folded:
        expected[patch_name] = w0.flatten(1)
    else:
        entries.append(_f32("v.patch_embd.weight.1", w1))
        expected[patch_name] = torch.cat((w0.flatten(1), w1.flatten(1)), 1)

    for index in range(len(config["vision_config"]["layer_types"])):
        source = f"v.blk.{index}."
        target = f"vision_tower.layers.{index}."
        add_plain(source + "ln1.weight", target + "norm1.weight", (HIDDEN,))
        add_plain(source + "ln1.bias", target + "norm1.bias", (HIDDEN,))
        add_plain(source + "ln2.weight", target + "norm2.weight", (HIDDEN,))
        add_plain(source + "ln2.bias", target + "norm2.bias", (HIDDEN,))
        for source_name, target_name, shape in (
            ("attn_q.weight", "attn.q_proj.weight", (HIDDEN, HIDDEN)),
            ("attn_k.weight", "attn.k_proj.weight", (HIDDEN, HIDDEN)),
            ("attn_q.bias", "attn.q_proj.bias", (HIDDEN,)),
            ("attn_k.bias", "attn.k_proj.bias", (HIDDEN,)),
            ("attn_v.weight", "attn.v_proj.weight", (HIDDEN, HIDDEN)),
            ("attn_v.bias", "attn.v_proj.bias", (HIDDEN,)),
            ("attn_out.weight", "attn.proj.weight", (HIDDEN, HIDDEN)),
            ("attn_out.bias", "attn.proj.bias", (HIDDEN,)),
            ("ffn_up.weight", "mlp.fc1.weight", (INTERMEDIATE, HIDDEN)),
            ("ffn_up.bias", "mlp.fc1.bias", (INTERMEDIATE,)),
            ("ffn_down.weight", "mlp.fc2.weight", (HIDDEN, INTERMEDIATE)),
            ("ffn_down.bias", "mlp.fc2.bias", (HIDDEN,)),
        ):
            value = torch.randn(shape) * 0.05
            if mixed and source_name in ("attn_v.weight", "attn_out.weight", "ffn_up.weight"):
                # Same exactly representable values for both loaders. Exercise all
                # three storage types in the full encoder, including signed Q8.
                codes = torch.randint(0, 16, shape, dtype=torch.uint8)
                value = (codes.float() - 8) / 128
                blocks = codes.view(-1, 32)
                if source_name == "attn_v.weight":
                    qtype = 3
                    packed = blocks[:, :16] | (blocks[:, 16:] << 4)
                    raw = b"".join(struct.pack("<ee", 1/128, -8/128) + bytes(row.tolist())
                                   for row in packed)
                elif source_name == "attn_out.weight":
                    qtype = 8
                    raw = b"".join(struct.pack("<e32b", 1/128, *row.tolist())
                                   for row in blocks.int() - 8)
                else:
                    qtype, raw = 1, _bytes(value.half())
                entries.append((source + source_name, shape[::-1], qtype, raw))
                expected[target + target_name] = value
                continue
            if source_name.startswith(("attn_q", "attn_k")):
                entries.append(_f32(source + source_name, _interleave(value)))
            else:
                entries.append(_f32(source + source_name, value))
            expected[target + target_name] = value

    for source, target, shape in (
        ("mm.0.weight", "vision_adapter.fc1.weight", (ADAPTER, 4 * HIDDEN)),
        ("mm.1.weight", "vision_adapter.fc2.weight", (ADAPTER, ADAPTER)),
        ("mm.2.weight", "vision_projection.weight", (OUT_HIDDEN, ADAPTER)),
    ):
        value = torch.randn(shape) * 0.05
        entries.append(_f32(source, value))
        expected[target] = value

    path = _write_gguf(tmp_path / "mmproj-test.gguf", entries, metadata=metadata)
    return path, config, expected


def test_mapping_lazy_and_qk_unpermute(tmp_path):
    path, config, expected = _full_fixture(tmp_path)
    with gguf_weights(path, "cpu", config) as weights:
        assert isinstance(weights, Mapping)
        assert list(weights) == sorted(expected)
        assert len(weights) == len(expected)
        assert "vision_projection.weight" in weights
        assert "vision_projection.weight.1" not in weights
        for name, value in expected.items():
            actual = weights[name]
            assert actual.dtype == torch.float32
            assert actual.device.type == "cpu"
            assert actual.shape == value.shape
            assert torch.equal(actual, value), name
        first = weights["vision_tower.layers.0.attn.q_proj.weight"]
        second = weights["vision_tower.layers.0.attn.q_proj.weight"]
        assert first is not second
        reference = weakref.ref(first)
        del first
        gc.collect()
        assert reference() is None
        assert weights.get("missing.weight") is None
        with pytest.raises(KeyError):
            weights["missing.weight"]
    with pytest.raises(ValueError):
        weights["vision_projection.weight"]


def test_mapping_drives_vision_encode(tmp_path):
    from glimmer_vision import encode

    path, config, expected = _full_fixture(tmp_path)
    generator = torch.Generator().manual_seed(5)
    patches = torch.randn(16, PATCH_DIM, generator=generator)
    with gguf_weights(path, "cpu", config) as weights:
        actual = encode(patches, GRID, weights, config)
    reference = encode(patches, GRID, expected, config)
    assert torch.equal(actual, reference)


@pytest.mark.parametrize("placement", ["cpu", "gpu"])
@pytest.mark.parametrize("folded", [False, True])
def test_mmproj_resident_parity(tmp_path, placement, folded):
    if placement == "gpu" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("torchvision")
    from PIL import Image
    from glimmer_vision import Vision, encode, patchify

    metadata = {"clip.vision.projector_type": "muse-glimmer"} if folded else None
    path, config, expected = _full_fixture(tmp_path, metadata, mixed=True, folded=folded)
    root = tmp_path / "packed-int4"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config))
    processor = dict(max_image_tokens=4096, patch_size=14, merge_size=2, temporal_patch_size=2)
    (root / "processor_config.json").write_text(json.dumps(dict(image_processor=processor)))
    eager = Vision(tmp_path, placement, mmproj=path)
    assert eager.tensors is None
    save_file = pytest.importorskip("safetensors.torch").save_file
    save_file({"model." + k: v for k, v in expected.items()},
              root / "model-00004-of-00004.safetensors")
    packed = Vision(tmp_path, placement)
    for color in ("red", "blue"):
        image = Image.new("RGB", (56, 56), color)
        images = [(color.encode(), image, GRID)]
        baseline, _ = packed.features(images)
        if color == "blue":
            # A different image must reuse the loaded weights after the file closes.
            path.unlink()
        data, stats = eager.features(images)
        assert stats["cached_images"] == 0
        assert data == baseline
        assert isinstance(eager.tensors, dict)
        if placement == "cpu":
            patches = patchify(image, GRID)
            if folded:
                patches = patches[:, :PATCH_DIM // 2].contiguous()
            reference = encode(patches, GRID, expected, config)
            assert data == reference.bfloat16().view(torch.uint8).numpy().tobytes()


def _decode_fixture(qtype):
    values = torch.tensor([((i % 17) - 8) / 8 for i in range(64)], dtype=torch.float32)
    if qtype == 0:
        return _bytes(values), values
    if qtype == 1:
        half = values.to(torch.float16)
        return _bytes(half), half.float()
    if qtype == 30:
        bf16 = values.to(torch.bfloat16)
        return _bytes(bf16), bf16.float()
    raw = bytearray()
    expected = []
    if qtype == 3:
        for scale, minimum, seed in ((0.5, -0.25, 3), (0.25, 0.125, 9)):
            qs = [((seed + j * 5) & 255) for j in range(16)]
            raw += struct.pack("<ee", scale, minimum) + bytes(qs)
            expected += [((q & 15) * scale + minimum) for q in qs]
            expected += [((q >> 4) * scale + minimum) for q in qs]
    else:
        for scale, seed in ((0.5, -1), (0.25, 1)):
            qs = [(((seed + j * 7) % 251) - 125) for j in range(32)]
            raw += struct.pack("<e", scale) + bytes(q & 255 for q in qs)
            expected += [q * scale for q in qs]
    return bytes(raw), torch.tensor(expected, dtype=torch.float32)


@pytest.mark.parametrize("qtype", [0, 1, 3, 8, 30])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_decodes_supported_types(qtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    raw, expected = _decode_fixture(qtype)
    info = _Tensor("test", (64,), qtype, 0, len(raw))
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    actual = _decode(bytearray(raw), info, device, dtype, torch)
    assert actual.device.type == device
    torch.testing.assert_close(actual.cpu(), expected.to(dtype), atol=0, rtol=0)


def test_rejects_incomplete_projector(tmp_path):
    path = _write_gguf(tmp_path / "partial.gguf", [])
    with pytest.raises(ValueError, match="missing Muse tensor"):
        with gguf_weights(path, "cpu", _config()):
            pass


def test_malformed_headers_are_rejected(tmp_path):
    valid = _write_gguf(tmp_path / "valid.gguf", [
        ("v.pre_ln.weight", (HIDDEN,), 0, b"\0" * (HIDDEN * 4)),
    ])
    base = valid.read_bytes()

    def check(name, data):
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError):
            _parse_header(path, data, len(data))

    check("magic.gguf", b"NOPE" + base[4:])
    versioned = bytearray(base)
    struct.pack_into("<I", versioned, 4, 2)
    check("version.gguf", bytes(versioned))
    check("truncated.gguf", base[:24])
    huge_count = bytearray(base)
    struct.pack_into("<Q", huge_count, 8, 1 << 40)
    check("count.gguf", bytes(huge_count))
    huge_kv = bytearray(base)
    struct.pack_into("<Q", huge_kv, 16, 1 << 30)
    check("kv-count.gguf", bytes(huge_kv))
    huge_key = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40)
    check("string.gguf", huge_key)
    check("oversized.gguf", b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
          + _string("x") + struct.pack("<I", 8) + struct.pack("<Q", 140000)
          + b"a" * 140000)
    check("bad-type.gguf", _write_gguf(tmp_path / "tmp1.gguf", [
        ("x", (32,), 99, b"\0" * 128),
    ]).read_bytes())
    check("unaligned-block.gguf", _write_gguf(tmp_path / "tmp2.gguf", [
        ("x", (16,), 8, b"\0" * 34),
    ]).read_bytes())
    check("bounds.gguf", base[:-1])
    check("overlap.gguf", _write_gguf(tmp_path / "tmp3.gguf", [
        ("a", (HIDDEN,), 0, b"\0" * (HIDDEN * 4)),
        ("b", (HIDDEN,), 0, b"\1" * (HIDDEN * 4)),
    ], offsets=[0, 0]).read_bytes())
    check("duplicate.gguf", _write_gguf(tmp_path / "tmp4.gguf", [
        ("a", (HIDDEN,), 0, b"\0" * (HIDDEN * 4)),
        ("a", (HIDDEN,), 0, b"\1" * (HIDDEN * 4)),
    ]).read_bytes())
    check("arch.gguf", _write_gguf(tmp_path / "tmp5.gguf", [], metadata={
        "general.architecture": "other", "general.type": "mmproj",
    }).read_bytes())
    check("alignment.gguf", _write_gguf(tmp_path / "tmp6.gguf", [], metadata={
        "general.architecture": "clip", "general.type": "mmproj",
        "general.alignment": 24,
    }, alignment=24).read_bytes())


@pytest.mark.parametrize("key, value", [
    ("clip.has_vision_encoder", False),
    ("clip.vision.projector_type", "other"),
    ("clip.vision.attention.head_count", HEADS * 2),
    ("clip.vision.spatial_merge_size", 1),
    ("clip.vision.image_mean", [0.0] * 3),
    ("clip.vision.image_std", [1.0] * 3),
    ("clip.vision.attention.layer_norm_epsilon", 0.1),
])
def test_conflicting_metadata(tmp_path, key, value):
    path, config, _ = _full_fixture(tmp_path, {key: value})
    with pytest.raises(ValueError, match="incompatible Muse metadata"):
        with gguf_weights(path, "cpu", config):
            pass


@pytest.mark.parametrize("heads", [0, None, False, 1.5, -1])
def test_invalid_head_count(tmp_path, heads):
    path, config, _ = _full_fixture(tmp_path)
    vision = config["vision_config"]
    if heads is None:
        del vision["num_attention_heads"]
    else:
        vision["num_attention_heads"] = heads
    with pytest.raises(ValueError, match="Muse"):
        with gguf_weights(path, "cpu", config):
            pass


@pytest.mark.parametrize("tag,folded", [
    ("muse-glimmer-1.5", True), (None, True), ("muse-glimmer", False),
])
def test_rejects_inconsistent_patch_layout(tmp_path, tag, folded):
    metadata = {"clip.vision.projector_type": tag} if tag else None
    path, config, _ = _full_fixture(tmp_path, metadata, folded=folded)
    with pytest.raises(ValueError, match="missing Muse tensor|unexpected extra"):
        with gguf_weights(path, "cpu", config):
            pass

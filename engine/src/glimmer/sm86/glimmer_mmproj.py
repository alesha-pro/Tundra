"""Lazy SM86 vision weights read from a Muse Glimmer mmproj GGUF file."""
import math
import os
import struct
from collections.abc import Mapping
from contextlib import contextmanager

MAX_HEADER = 128 * 1024
MAX_TENSORS = 65536
MAX_METADATA = 4096
MAX_ARRAY = 1 << 20
MAX_DIMS = 4
MAX_STRING = MAX_HEADER

# type id -> (elements per block, bytes per block)
_QTYPES = {
    0: (1, 4),    # F32
    1: (1, 2),    # F16
    3: (32, 20),  # Q4_1
    8: (32, 34),  # Q8_0
    30: (1, 2),   # BF16
}
_FIXED = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 10: ("Q", 8),
    11: ("q", 8), 12: ("d", 8),
}
_VALUE_BYTES = {**{key: size for key, (_, size) in _FIXED.items()},
                7: 1, 8: 8, 9: 12}

_SUFFIX = {
    "ln1": "norm1", "ln2": "norm2",
    "attn_q": "attn.q_proj", "attn_k": "attn.k_proj",
    "attn_v": "attn.v_proj", "attn_out": "attn.proj",
    "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2",
}
_FIXED_NAMES = {
    "v.position_embd.weight": "vision_tower.patch_embedder.position_embedding_table.weight",
    "v.pre_ln.weight": "vision_tower.ln_pre.weight",
    "v.pre_ln.bias": "vision_tower.ln_pre.bias",
    "v.post_ln.weight": "vision_tower.ln_post.weight",
    "v.post_ln.bias": "vision_tower.ln_post.bias",
    "mm.0.weight": "vision_adapter.fc1.weight",
    "mm.1.weight": "vision_adapter.fc2.weight",
    "mm.2.weight": "vision_projection.weight",
}
_PATCH = (
    ("v.patch_embd.weight", "v.patch_embd.weight.1"),
    "vision_tower.patch_embedder.patch_embedding.weight",
)


class _Tensor:
    __slots__ = ("name", "dims", "qtype", "offset", "nbytes")

    def __init__(self, name, dims, qtype, offset, nbytes):
        self.name = name
        self.dims = dims
        self.qtype = qtype
        self.offset = offset
        self.nbytes = nbytes


class _Cursor:
    __slots__ = ("data", "pos", "path")

    def __init__(self, data, path):
        self.data = data
        self.pos = 0
        self.path = path

    def take(self, size):
        end = self.pos + size
        if size < 0 or end > len(self.data):
            raise ValueError(f"{self.path}: truncated or oversized GGUF header")
        chunk = self.data[self.pos:end]
        self.pos = end
        return chunk

    def unpack(self, fmt):
        size = struct.calcsize(fmt)
        end = self.pos + size
        if end > len(self.data):
            raise ValueError(f"{self.path}: truncated or oversized GGUF header")
        value = struct.unpack_from(fmt, self.data, self.pos)
        self.pos = end
        return value if len(value) > 1 else value[0]

    def u8(self):
        return self.unpack("<B")

    def u32(self):
        return self.unpack("<I")

    def u64(self):
        return self.unpack("<Q")

    def string(self):
        size = self.u64()
        if size > MAX_STRING or size > len(self.data) - self.pos:
            raise ValueError(f"{self.path}: invalid GGUF string length")
        raw = self.take(size)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{self.path}: invalid UTF-8 in GGUF string") from exc
        if "\x00" in text:
            raise ValueError(f"{self.path}: NUL in GGUF string")
        return text


def _value(cursor, qtype, depth=0):
    if qtype in _FIXED:
        return cursor.unpack("<" + _FIXED[qtype][0])
    if qtype == 7:
        flag = cursor.u8()
        if flag > 1:
            raise ValueError(f"{cursor.path}: invalid GGUF boolean")
        return bool(flag)
    if qtype == 8:
        return cursor.string()
    if qtype == 9:
        if depth >= 4:
            raise ValueError(f"{cursor.path}: GGUF array nesting too deep")
        elem = cursor.u32()
        count = cursor.u64()
        if elem not in _VALUE_BYTES:
            raise ValueError(f"{cursor.path}: invalid GGUF array element type")
        if count > MAX_ARRAY or count > (len(cursor.data) - cursor.pos) // _VALUE_BYTES[elem]:
            raise ValueError(f"{cursor.path}: invalid GGUF array length")
        return [_value(cursor, elem, depth + 1) for _ in range(count)]
    raise ValueError(f"{cursor.path}: invalid GGUF metadata type {qtype}")


def _parse_header(path, raw, size):
    cursor = _Cursor(raw, path)
    if cursor.take(4) != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    version = cursor.u32()
    if version != 3:
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    count = cursor.u64()
    metadata_count = cursor.u64()
    if count > MAX_TENSORS:
        raise ValueError(f"{path}: too many GGUF tensors")
    if metadata_count > MAX_METADATA:
        raise ValueError(f"{path}: too many GGUF metadata entries")

    metadata = {}
    for _ in range(metadata_count):
        key = cursor.string()
        if not key or key in metadata:
            raise ValueError(f"{path}: invalid or duplicate GGUF metadata key")
        metadata[key] = _value(cursor, cursor.u32())
    if metadata.get("general.architecture", "clip") != "clip":
        raise ValueError(f"{path}: not a CLIP mmproj GGUF")
    if metadata.get("general.type", "mmproj") != "mmproj":
        raise ValueError(f"{path}: not an mmproj GGUF")
    alignment = metadata.get("general.alignment", 32)
    if (isinstance(alignment, bool) or not isinstance(alignment, int)
            or alignment <= 0 or alignment & (alignment - 1) or alignment > (1 << 20)):
        raise ValueError(f"{path}: invalid GGUF alignment")

    tensors = {}
    for _ in range(count):
        name = cursor.string()
        if not name or name in tensors:
            raise ValueError(f"{path}: invalid or duplicate GGUF tensor name")
        ndims = cursor.u32()
        if not 1 <= ndims <= MAX_DIMS:
            raise ValueError(f"{path}: invalid tensor rank for {name}")
        dims = tuple(cursor.u64() for _ in range(ndims))
        if any(dim == 0 for dim in dims):
            raise ValueError(f"{path}: invalid tensor shape for {name}")
        qtype = cursor.u32()
        offset = cursor.u64()
        if qtype not in _QTYPES:
            raise ValueError(f"{path}: unsupported tensor type {qtype}")
        block, block_bytes = _QTYPES[qtype]
        if dims[0] % block:
            raise ValueError(f"{path}: tensor width is not block aligned: {name}")
        rows = math.prod(dims[1:])
        nbytes = (dims[0] // block) * block_bytes * rows
        tensors[name] = _Tensor(name, dims, qtype, offset, nbytes)

    data_start = (cursor.pos + alignment - 1) // alignment * alignment
    if data_start > size:
        raise ValueError(f"{path}: GGUF data start is beyond the file")
    limit = size - data_start
    for info in tensors.values():
        if info.offset % alignment:
            raise ValueError(f"{path}: misaligned tensor payload: {info.name}")
        if info.offset > limit or info.nbytes > limit - info.offset:
            raise ValueError(f"{path}: tensor payload is out of bounds: {info.name}")
        info.offset += data_start
    spans = sorted((info.offset, info.offset + info.nbytes, info.name)
                   for info in tensors.values())
    for (_, end, first), (start, _, second) in zip(spans, spans[1:]):
        if start < end:
            raise ValueError(f"{path}: overlapping tensor payloads: {first}, {second}")
    return tensors, metadata


def _build_entries(tensors, metadata, config):
    """Check the complete Muse layout before allocating any tensor payload."""
    try:
        vision = config["vision_config"]
        hidden = vision["hidden_size"]
        heads = vision["num_attention_heads"]
        inner = vision["intermediate_size"]
        patch = vision["patch_size"]
        adapter = config["projector_hidden_size"]
        output = config["text_config"]["hidden_size"]
        side = vision["pos_emb_height"]
        layers = vision["layer_types"]
        if (any(type(n) is not int or n <= 0 for n in
                (hidden, heads, inner, patch, adapter, side, output))
                or hidden % heads or (hidden // heads) % 4
                or vision["pos_emb_width"] != side or vision["patch_temporal"] != 2
                or patch != 14 or vision.get("merge_size", 2) != 2
                or not isinstance(layers, list) or not layers
                or any(t not in ("window_attention", "full_attention") for t in layers)):
            raise ValueError("unsupported Muse vision geometry")
        for eps in (vision["layer_norm_eps"], vision["rope_parameters"]["rope_theta"],
                    config["text_config"]["rms_norm_eps"]):
            if type(eps) not in (float, int) or not math.isfinite(eps) or eps <= 0:
                raise ValueError("invalid Muse normalization or RoPE parameter")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid Muse vision configuration: {exc}") from exc

    # Shapes alone cannot detect a different attention partition or preprocessing.
    # Some still-image exports fold both temporal slices into one kernel.
    # Only the explicit legacy tag permits omission of the second slice.
    projector = metadata.get("clip.vision.projector_type", "muse-glimmer-1.5")
    if projector not in ("muse-glimmer", "muse-glimmer-1.5"):
        raise ValueError("incompatible Muse metadata: clip.vision.projector_type")
    folded = projector == "muse-glimmer"
    expected = {
        "clip.has_vision_encoder": True,
        "clip.vision.attention.head_count": heads,
        "clip.vision.embedding_length": hidden,
        "clip.vision.feed_forward_length": inner,
        "clip.vision.block_count": len(layers),
        "clip.vision.projection_dim": output,
        "clip.vision.patch_size": patch,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.image_mean": [0.5] * 3,
        "clip.vision.image_std": [0.5] * 3,
    }
    for key, want in expected.items():
        if key in metadata and (type(metadata[key]) is not type(want) or metadata[key] != want):
            raise ValueError(f"incompatible Muse metadata: {key}")
    key = "clip.vision.attention.layer_norm_epsilon"
    if key in metadata and (type(metadata[key]) is not float or not math.isclose(
            metadata[key], vision["layer_norm_eps"], rel_tol=1e-6)):
        raise ValueError(f"incompatible Muse metadata: {key}")
    entries = {}

    def require(name, shape):
        info = tensors.get(name)
        if info is None:
            raise ValueError(f"missing Muse tensor: {name}")
        if info.dims != shape:
            raise ValueError(f"unexpected shape {info.dims} for {name}, expected {shape}")
        return info

    shapes = {
        "v.position_embd.weight": (hidden, side * side),
        "mm.0.weight": (4 * hidden, adapter),
        "mm.1.weight": (adapter, adapter),
        "mm.2.weight": (adapter, output),
    }
    for source, target in _FIXED_NAMES.items():
        entries[target] = ((require(source, shapes.get(source, (hidden,))),), False)
    patch_names = _PATCH[0][:1] if folded else _PATCH[0]
    patches = tuple(require(name, (patch, patch, 3, hidden)) for name in patch_names)
    entries[_PATCH[1]] = (patches, False)
    for i in range(len(layers)):
        for source, target in _SUFFIX.items():
            shape = (hidden, hidden)
            if source in ("ln1", "ln2"):
                shape = (hidden,)
            elif source == "ffn_up":
                shape = (hidden, inner)
            elif source == "ffn_down":
                shape = (inner, hidden)
            for param, dims in (("weight", shape), ("bias", shape[-1:])):
                info = require(f"v.blk.{i}.{source}.{param}", dims)
                name = f"vision_tower.layers.{i}.{target}.{param}"
                entries[name] = ((info,), source in ("attn_q", "attn_k"))
    if len(tensors) != len(entries) + len(patches) - 1:
        raise ValueError("unexpected extra Muse projector tensors")
    return dict(sorted(entries.items()))


def _decode(raw, info, device, dtype, torch):
    plain = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}
    if info.qtype in plain:
        value = torch.frombuffer(raw, dtype=plain[info.qtype])
    else:
        # Transfer packed blocks before expanding them on the compute device.
        blocks = torch.frombuffer(raw, dtype=torch.uint8).to(device)
        blocks = blocks.reshape(-1, _QTYPES[info.qtype][1])
        scale = blocks[:, :2].view(torch.float16).float()
        if info.qtype == 3:
            minimum = blocks[:, 2:4].view(torch.float16).float()
            qs = blocks[:, 4:]
            value = torch.cat((qs & 15, qs >> 4), 1).float()
            value.mul_(scale).add_(minimum)
        else:
            value = blocks[:, 2:].view(torch.int8).float().mul_(scale)
    shape = tuple(reversed(info.dims))
    return value.reshape(shape).to(device=device, dtype=dtype)


class _Weights(Mapping):
    def __init__(self, file, path, device, config):
        import torch
        self._file = file
        self._path = path
        self._device = torch.device(device)
        self._dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32
        size = os.fstat(file.fileno()).st_size
        tensors, metadata = _parse_header(path, file.read(MAX_HEADER), size)
        self._entries = _build_entries(tensors, metadata, config)
        self._heads = config["vision_config"]["num_attention_heads"]
        self._head_dim = config["vision_config"]["hidden_size"] // self._heads

    def _read(self, info):
        if self._file.closed:
            raise ValueError("GGUF weights are closed")
        raw = bytearray(info.nbytes)
        self._file.seek(info.offset)
        got = 0
        view = memoryview(raw)
        while got < info.nbytes:
            count = self._file.readinto(view[got:])
            if not count:
                raise ValueError(f"{self._path}: truncated tensor payload: {info.name}")
            got += count
        return raw

    def __getitem__(self, name):
        infos, permute = self._entries[name]
        import torch
        values = [_decode(self._read(info), info, self._device, self._dtype, torch)
                  for info in infos]
        if name == _PATCH[1]:
            slices = [item.flatten(1) for item in values]
            value = slices[0] if len(slices) == 1 else torch.cat(slices, 1)
        else:
            value = values[0]
        if permute:
            # GGUF interleaves RoPE pairs. SM86 expects half-split Q/K rows and biases.
            shape = value.shape
            value = (value.reshape(self._heads, self._head_dim // 2, 2, *shape[1:])
                          .transpose(1, 2)
                          .reshape(shape))
        return value

    def __contains__(self, name):
        return name in self._entries

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)


@contextmanager
def gguf_weights(path, device, config):
    """Stream mmproj tensors under SM86 vision names."""
    path = os.fspath(path)
    with open(path, "rb") as file:
        yield _Weights(file, path, device, config)

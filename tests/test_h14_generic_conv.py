#!/usr/bin/env python3
"""H14 generic stride-1 convolution envelope tests.

Verifies that `mil-hwxc --target H14` synthesizes bit-exact single-task
stride-1 convolutions across the decoded H14 envelope (square spatial extents
in {1, 8, 16, 32, 64}, 1x1 and 3x3 same/valid, dense / groups=4 / depthwise,
bias=0/1) beyond the fixed `H14ConvTemplates.inc` table:
- 100% bit-exact match (headers, all decoded registers, KDMA lane tables,
  and packed constant section size) against held-out Apple H14 conv oracles
  in `research/oracles/h14/` that are not in `H14ConvTemplates.inc`;
- generic non-oracle shapes in both ANEC and HWX formats across dense,
  4-group, and depthwise forms;
- single-kernel `--schedule chain` `conv + relu` fusion on generic shapes;
- strict fail-closed refusals outside the verified single-task SRAM/weight
  and geometry envelope.

Usage: test_h14_generic_conv.py [path-to-mil-hwxc]
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import h13_td  # noqa: E402
import mint_oracles  # noqa: E402
from timeouts import scaled_timeout  # noqa: E402

COMPILER = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/mil-hwxc").resolve()
ORACLES = ROOT / "research/oracles/h14"


def aligned_blob(payload: bytes) -> bytes:
    data = bytearray(128 + len(payload))
    struct.pack_into("<II", data, 0, 1, 2)
    struct.pack_into("<IIQQ", data, 64, 0xDEADBEEF, 1, len(payload), 128)
    data[128:] = payload
    return bytes(data)


def align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


def make_conv_mil(ic, oc, ih, iw, kh, kw, groups=1, pad_type="same",
                  bias=False, relu=False, stride=1, w_path="w.bin", b_path="b.bin"):
    oh = (ih + stride - 1) // stride if pad_type == "same" else (ih - kh) // stride + 1
    ow = (iw + stride - 1) // stride if pad_type == "same" else (iw - kw) // stride + 1
    bias_decl = ""
    bias_arg = ""
    if bias:
        bias_decl = (
            f'        tensor<fp16, [{oc}]> b = const()[name = string("b"), '
            f'val = tensor<fp16, [{oc}]>(BLOBFILE(path = string("@model_path/{b_path}"), offset = uint64(64)))];\n'
        )
        bias_arg = ", bias = b"
    if relu:
        body = (
            f'        tensor<fp16, [1, {oc}, {oh}, {ow}]> h = conv('
            f'dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, '
            f'weight = w, x = x{bias_arg})[name = string("conv0")];\n'
            f'        tensor<fp16, [1, {oc}, {oh}, {ow}]> y = relu(x = h)[name = string("relu0")];\n'
        )
    else:
        body = (
            f'        tensor<fp16, [1, {oc}, {oh}, {ow}]> y = conv('
            f'dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, '
            f'weight = w, x = x{bias_arg})[name = string("conv0")];\n'
        )
    return f'''program(1.3)
[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}}})]
{{
    func main<ios18>(tensor<fp16, [1, {ic}, {ih}, {iw}]> x) {{
        string pt = const()[name = string("pt"), val = string("{pad_type}")];
        tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([{stride}, {stride}])];
        tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
        tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
        int32 gr = const()[name = string("gr"), val = int32({groups})];
        tensor<fp16, [{oc}, {ic // groups}, {kh}, {kw}]> w = const()[name = string("w"), val = tensor<fp16, [{oc}, {ic // groups}, {kh}, {kw}]>(BLOBFILE(path = string("@model_path/{w_path}"), offset = uint64(64)))];
{bias_decl}{body}    }} -> (y);
}}
''', oh, ow


def compile_conv(root, name, ic, oc, ih, iw, kh=1, kw=1, groups=1, pad_type="same",
                 bias=False, relu=False, stride=1, schedule="per-op", fmt="anec"):
    w_count = oc * (ic // groups) * kh * kw
    w_name = f"{name}_w.bin"
    b_name = f"{name}_b.bin"
    # Deterministic nonzero fp16 weights (0x3c00 = 1.0)
    (root / w_name).write_bytes(aligned_blob(struct.pack("<H", 0x3C00) * w_count))
    if bias:
        (root / b_name).write_bytes(aligned_blob(struct.pack("<H", 0x3800) * oc))
    mil, oh, ow = make_conv_mil(
        ic, oc, ih, iw, kh, kw, groups=groups, pad_type=pad_type,
        bias=bias, relu=relu, stride=stride, w_path=w_name, b_path=b_name,
    )
    mil_path = root / f"{name}.mil"
    mil_path.write_text(mil)
    out_path = root / f"{name}_{schedule}_{fmt}"
    res = subprocess.run(
        [str(COMPILER), "--mil", str(mil_path), "--model-root", str(root),
         "--target", "H14", "--format", fmt, "--schedule", schedule,
         "--output", str(out_path)],
        capture_output=True, text=True, timeout=scaled_timeout(120), check=False,
    )
    return res, out_path, oh, ow


def decode_anec(anec_bytes):
    # ANEC header is 0x1000 bytes; task stream starts with 16-byte zero prefix.
    offset = 0x1000 + 16
    w0 = struct.unpack_from("<I", anec_bytes, offset)[0]
    words = (w0 >> 16) & 0x7FF
    task = anec_bytes[offset:offset + words * 4]
    dec = h13_td.decode_task(task, "h14")
    regs = {int(k, 16): int(v, 16) for b in dec["blocks"].values() for k, v in b["words"].items()}
    hdr = [int(x, 16) for x in dec["header_words"]]
    # Program descriptor sits in the header; constants follow the 0x40-aligned text section.
    text_end = 0x1000 + align_up(16 + words * 4, 0x40)
    return hdr, regs, task, anec_bytes[text_end:]


def test_held_out_oracles(root):
    # Six 1x1 stride-1 Apple H14 conv oracles present in research/oracles/h14/
    # that are NOT listed in H14ConvTemplates.inc.
    held_out = [
        "conv_k1_c256_n512_s1_bias0.json",
        "conv_k1_c256_n1024_s1_bias0.json",
        "conv_k1_c512_n512_s1_bias0.json",
        "conv_k1_c512_n1024_s1_bias0.json",
        "conv_k1_c1024_n512_s1_bias0.json",
        "conv_k1_c1024_n1024_s1_bias0.json",
    ]
    checked = 0
    for fname in held_out:
        path = ORACLES / fname
        assert path.exists(), f"missing held-out oracle {path}"
        doc = json.loads(path.read_text())
        p = doc["parameters"]
        td = doc["task_descriptors"][0]
        exp_hdr = [int(x, 16) for x in td["header_words"]]
        exp_regs = {int(k, 16): int(v, 16) for b in td["blocks"].values() for k, v in b["words"].items()}
        exp_cb = doc["constant_section"]["size"]

        res, out_path, _, _ = compile_conv(
            root, f"oracle_{checked}",
            p["input_channels"], p["output_channels"],
            p["spatial"], p["spatial"],
            kh=p["kernel"], kw=p["kernel"],
            groups=p.get("groups", 1),
            bias=bool(p.get("bias", False)),
            fmt="anec",
        )
        assert res.returncode == 0, f"{fname} compile failed: {res.stderr}"
        hdr, regs, _, consts = decode_anec((out_path / "program-0.anec").read_bytes())
        assert hdr == exp_hdr, f"{fname} hdr mismatch: got {[hex(x) for x in hdr]} exp {[hex(x) for x in exp_hdr]}"
        assert regs == exp_regs, f"{fname} regs mismatch"
        assert len(consts) == exp_cb, f"{fname} const size mismatch: got {len(consts)} exp {exp_cb}"
        checked += 1
    return checked


def test_generic_shapes(root):
    cases = [
        # (ic, oc, s, k, g, pad, bias) — all outside H14ConvTemplates.inc
        (96, 96, 1, 1, 1, "same", False),
        (192, 320, 1, 1, 1, "same", True),
        (384, 768, 1, 1, 1, "same", True),
        (128, 192, 1, 3, 1, "same", False),
        (96, 160, 8, 1, 1, "same", False),
        (192, 96, 8, 1, 1, "same", True),
        (96, 128, 8, 3, 1, "same", False),
        (128, 96, 8, 3, 1, "valid", True),
        (80, 112, 16, 1, 1, "same", False),
        (96, 192, 16, 1, 1, "same", True),
        (192, 384, 16, 1, 1, "same", False),
        (320, 640, 16, 1, 1, "same", True),
        (640, 512, 16, 1, 1, "same", False),   # heavy 16x16 k=1 -> 0x233301
        (768, 640, 16, 1, 1, "same", True),    # heavy 16x16 k=1 -> 0x233301
        (96, 192, 16, 3, 1, "same", False),
        (96, 192, 16, 3, 1, "valid", True),
        (160, 160, 16, 3, 1, "same", True),
        (192, 128, 16, 3, 1, "valid", False),
        (96, 96, 32, 1, 1, "same", False),
        (128, 192, 32, 1, 1, "same", True),
        (96, 128, 32, 3, 1, "same", False),
        (96, 128, 32, 3, 1, "valid", True),
        (64, 96, 64, 1, 1, "same", False),
        (64, 192, 64, 1, 1, "same", True),
        (64, 96, 64, 3, 1, "valid", False),
        # Grouped g=4 at 16x16
        (192, 128, 16, 1, 4, "same", False),
        (320, 256, 16, 1, 4, "same", True),
        (384, 512, 16, 1, 4, "same", False),
        (192, 128, 16, 3, 4, "same", True),
        (320, 256, 16, 3, 4, "valid", False),  # ic_g=80, oc_g=64 -> heavy 0x233301
        # Depthwise at 16x16
        (80, 80, 16, 1, 80, "same", False),
        (96, 96, 16, 1, 96, "same", True),
        (192, 192, 16, 3, 192, "same", False),
        (384, 384, 16, 3, 384, "valid", True),
        (768, 768, 16, 3, 768, "same", True),
    ]
    count = 0
    for idx, (ic, oc, s, k, g, pad, bias) in enumerate(cases):
        for fmt in ("anec", "hwx"):
            res, out_path, oh, ow = compile_conv(
                root, f"gen_{idx}", ic, oc, s, s, kh=k, kw=k, groups=g,
                pad_type=pad, bias=bias, fmt=fmt,
            )
            assert res.returncode == 0, f"case {(ic, oc, s, k, g, pad, bias, fmt)} failed: {res.stderr}"
            data = (out_path / f"program-0.{fmt}").read_bytes()
            if fmt == "hwx":
                parsed = mint_oracles.parse_hwx(data, "h14")
                assert len(parsed["task_descriptors"]) == 1
                hwx_regs = {int(k, 16): int(v, 16) for b in parsed["task_descriptors"][0]["blocks"].values() for k, v in b["words"].items()}
                assert hwx_regs == regs, f"HWX vs ANEC register mismatch on case {idx}"
                count += 1
                continue
            hdr, regs, _, consts = decode_anec(data)
            is_dw = (g == ic == oc and g > 1)
            ic_g = ic if is_dw else ic // g
            oc_g = oc if is_dw else oc // g
            assert regs[0x0000] == ((s << 16) | s)
            assert regs[0x0014] == ((oh << 16) | ow)
            assert regs.get(0x000C, 16) == ic_g
            assert regs.get(0x0010, 16) == oc_g
            assert regs[0x002C] == oh
            assert regs[0x0D04] == (0x00101C10 if bias else 0x00101C00)
            in_row = align_up(s * 2, 64)
            out_row = align_up(ow * 2, 64)
            in_plane = s * in_row
            out_plane = oh * out_row
            assert regs[0x111C] == in_plane
            assert regs[0x1514] == out_plane
            if s > 1:
                assert regs[0x1118] == in_row
                assert regs[0x1510] == out_row
            else:
                assert 0x1118 not in regs and 0x1510 not in regs
            if g > 1 and not is_dw:
                assert regs[0x0028] == (0x10000 | g)
                assert regs[0x1124] == ic_g * in_plane
                assert regs[0x151C] == oc_g * out_plane
            elif is_dw:
                assert regs[0x0028] == 0x14001
                assert regs[0x001C] == 0
            else:
                assert 0x0028 not in regs
            # Verify UDW law
            exp_udw = (ic * in_plane + oc * out_plane + len(consts)) * 3 // 102400
            assert hdr[1] == exp_udw, f"UDW mismatch on case {idx}: {hdr[1]} != {exp_udw}"
            # Verify KDMA lane table
            assert len(consts) % 16 == 0
            lane_b = len(consts) // 16
            for lane in range(1, 16):
                assert regs[0x195C + (lane - 1) * 4] == lane * lane_b
            if lane_b == 0x40:
                assert 0x1998 not in regs
            else:
                for lane in range(16):
                    assert regs[0x1998 + lane * 4] == lane_b
            # Verify 0x38 heavy flag on key cases
            if s == 16 and not is_dw and ic_g * k * k >= 512 and oc_g * k * k >= 512:
                assert regs[0x0038] == 0x00233301
            elif s == 16:
                assert regs[0x0038] == 0x00230001
            count += 1
    return count


def test_generic_conv_relu_fusion(root):
    fusion_cases = [
        (96, 192, 16, 1, 1, "same", False),
        (160, 160, 16, 3, 1, "same", True),
        (96, 128, 32, 3, 1, "valid", False),
        (320, 256, 16, 3, 4, "same", True),
        (192, 192, 16, 3, 192, "same", False),
        (192, 320, 1, 1, 1, "same", True),
    ]
    for idx, (ic, oc, s, k, g, pad, bias) in enumerate(fusion_cases):
        res_base, out_base, _, _ = compile_conv(
            root, f"fuse_base_{idx}", ic, oc, s, s, kh=k, kw=k, groups=g,
            pad_type=pad, bias=bias, relu=False, schedule="per-op", fmt="anec",
        )
        assert res_base.returncode == 0, res_base.stderr
        res_fused, out_fused, _, _ = compile_conv(
            root, f"fuse_relu_{idx}", ic, oc, s, s, kh=k, kw=k, groups=g,
            pad_type=pad, bias=bias, relu=True, schedule="chain", fmt="anec",
        )
        assert res_fused.returncode == 0, res_fused.stderr
        hdr_b, regs_b, _, const_b = decode_anec((out_base / "program-0.anec").read_bytes())
        hdr_f, regs_f, _, const_f = decode_anec((out_fused / "program-0.anec").read_bytes())
        assert hdr_b == hdr_f
        assert const_b == const_f
        assert regs_f[0x0D04] == (regs_b[0x0D04] | 0x00010000)
        regs_b_mod = dict(regs_b)
        regs_b_mod[0x0D04] |= 0x00010000
        assert regs_f == regs_b_mod
    return len(fusion_cases)


def test_refusals(root):
    refusals = [
        # (desc, ic, oc, ih, iw, kh, kw, g, pad, stride)
        ("untested_spatial_4x4", 64, 64, 4, 4, 1, 1, 1, "same", 1),
        ("untested_spatial_14x14", 64, 64, 14, 14, 1, 1, 1, "same", 1),
        ("non_square_16x32", 64, 64, 16, 32, 1, 1, 1, "same", 1),
        ("sram_exceeded_32x32", 512, 64, 32, 32, 1, 1, 1, "same", 1),
        ("sram_exceeded_64x64", 128, 64, 64, 64, 1, 1, 1, "same", 1),
        ("weight_exceeded_16x16_k1", 1024, 1024, 16, 16, 1, 1, 1, "same", 1),
        ("weight_exceeded_16x16_k3", 256, 512, 16, 16, 3, 3, 1, "same", 1),
        ("unsupported_k5", 64, 64, 16, 16, 5, 5, 1, "same", 1),
        ("unsupported_stride2", 96, 96, 16, 16, 1, 1, 1, "same", 2),
        ("unsupported_g2", 64, 64, 16, 16, 1, 1, 2, "same", 1),
        ("unsupported_g8", 64, 64, 16, 16, 1, 1, 8, "same", 1),
        ("g4_non_pow2_oc", 128, 192, 16, 16, 1, 1, 4, "same", 1),
        ("g4_at_8x8", 64, 64, 8, 8, 1, 1, 4, "same", 1),
        ("dw_at_8x8", 64, 64, 8, 8, 3, 3, 64, "same", 1),
        ("unaligned_channels_72", 72, 64, 16, 16, 1, 1, 1, "same", 1),
        ("sub64_channels_32", 32, 64, 16, 16, 1, 1, 1, "same", 1),
    ]
    for idx, (desc, ic, oc, ih, iw, kh, kw, g, pad, stride) in enumerate(refusals):
        res, _, _, _ = compile_conv(
            root, f"ref_{idx}_{desc}", ic, oc, ih, iw, kh=kh, kw=kw,
            groups=g, pad_type=pad, stride=stride, fmt="anec",
        )
        assert res.returncode != 0, f"expected refusal for {desc} but succeeded"
    return len(refusals)


def main():
    with tempfile.TemporaryDirectory(prefix="h14_generic_conv_") as tmp:
        root = Path(tmp)
        n_oracles = test_held_out_oracles(root)
        n_generic = test_generic_shapes(root)
        n_fusion = test_generic_conv_relu_fusion(root)
        n_refusals = test_refusals(root)
    print(
        f"test_h14_generic_conv: PASS "
        f"({n_oracles} held-out bit-exact oracles, {n_generic} generic ANEC+HWX, "
        f"{n_fusion} conv+relu fused, {n_refusals} refusals)"
    )


if __name__ == "__main__":
    main()

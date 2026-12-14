#!/usr/bin/env python3
"""Compare complete ANEC images and all recorded HWX fields/sections.

The Apple records contain a whole-HWX hash but not the original container
metadata/symbol tables or an ANEC header. Construct the expected ANEC from
its documented ABI and the independent decoded Apple tasks and surfaces.
"""

import copy
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

from test_h14_parity import COMPILER, ROOT, scaled_timeout, unpack_commands
from generate_h14_templates import task_stream

CORPUS = ROOT / 'research/oracles/h14'


def compile_mil(root, mil, fmt, refuse=False):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        path = folder / 'model.mil'
        path.write_text(mil)
        out = folder / 'out'
        result = subprocess.run([str(COMPILER), '--mil', str(path), '--model-root', tmp,
                                 '--target', 'H14', '--schedule', 'chain', '--format', fmt,
                                 '--output', str(out)], capture_output=True, text=True,
                                timeout=scaled_timeout(60))
        if refuse:
            assert result.returncode > 0 and not (out / 'manifest.json').exists(), result
            return
        assert result.returncode == 0, result.stderr
        manifest = json.loads((out / 'manifest.json').read_text())
        program, = manifest['programs']
        assert manifest['schedule'] == 'chain' and manifest['dispatchPlan'] == [0]
        assert program['encoder'] == 'apple-parity-attention' and program['taskDescriptors'] == 9
        bindings = program['inputs'] + program['outputs']
        names = sorted(item['name'] for item in bindings)
        assert len(names) == 4 and len(set(names)) == 4
        if fmt == 'anec':
            assert [item['index'] for item in program['inputs']] == [5, 6, 7], program['inputs']
            assert [item['index'] for item in program['outputs']] == [4], program['outputs']
        else:
            for item in bindings:
                assert item['index'] == 4 + names.index(item['name']), item
        return (out / program['file']).read_bytes()


def expected_sections(oracle, canonical_anec=False):
    words = list(task_stream(oracle))
    if canonical_anec:
        surfaces = [(0, 0x1110), (1, 0x1110), (8, 0x1110), (8, 0x1508)]
        canonical = (5, 6, 7, 4)
        start = 4
        for i, task in enumerate(oracle['task_descriptors']):
            at = start + len(task['header_words'])
            for row in task['records']:
                header = words[at]
                site = (i, int(row['address'], 16))
                if header >> 29 == 1 and (header >> 23 & 63) >= 4:
                    role = surfaces.index(site)
                    words[at] = (header & ~(63 << 23)) | (canonical[role] << 23)
                at += 1 + row['count']
            start = (at + 3) & ~3
    text = struct.pack(f'<{len(words)}I', *words)
    const = bytearray(128)
    section = oracle['constant_section']
    for w in section['nonzero_fp16_words']:
        struct.pack_into('<e', const, w['index'] * 2, float(w['value']))
    assert hashlib.sha256(const).hexdigest() == section['sha256']
    return text, const


def buffer_ref_names(hwx):
    ncmds = struct.unpack_from('<I', hwx, 16)[0]
    offset = 32
    names = []
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from('<II', hwx, offset)
        if cmd == 0x40:
            name_off = struct.unpack_from('<Q', hwx, offset + 8)[0]
            raw = hwx[offset + name_off:offset + cmdsize]
            assert b'\0' in raw, raw
            names.append(raw.split(b'\0', 1)[0].decode('utf-8'))
        offset += cmdsize
    return names


def expected_anec(oracle, text, const):
    const_at = (len(text) + 63) & ~63
    content = text.ljust(const_at, b'\0') + const
    header = bytearray(4096)
    struct.pack_into('<QIIQQII', header, 0, len(content), oracle['task_descriptors'][0]['size_bytes'],
                     9, len(text), len(const), 3, 1)
    desc = oracle['program_descriptor']
    scratch_alloc = int(desc['resource_addresses'][4], 16) - int(desc['resource_addresses'][2], 16)
    tiles = [0] * 32
    tiles[0] = (len(content) + 16383) // 16384
    tiles[3] = scratch_alloc // 16384
    # All four logical surfaces have the same physical layout.
    for i, t in enumerate(oracle['tensor_descriptors'], 4):
        tiles[i] = (t['total_bytes'] + 16383) // 16384
        struct.pack_into('<6Q', header, 40 + 32 * 4 + i * 48, *t['shape'], *t['strides'][1:3])
    struct.pack_into('<32I', header, 40, *tiles)
    return header + content


def check(root, oracle, mil):
    anec_text, const = expected_sections(oracle, canonical_anec=True)
    assert compile_mil(root, mil, 'anec') == expected_anec(oracle, anec_text, const), oracle['case']
    text, _ = expected_sections(oracle, canonical_anec=False)
    hwx = compile_mil(root, mil, 'hwx')
    assert len(hwx) == oracle['hwx_bytes'], oracle['case']
    sections, desc, tensors = unpack_commands(hwx)
    for name, data in [('__text', text), ('__const', const)]:
        section = sections['__TEXT', name]
        assert hwx[section['offset']:section['offset'] + section['size']] == data, oracle['case']
    desc['task_section'] = {'offset': 0, 'size': len(text)}
    assert desc == oracle['program_descriptor'] and tensors == oracle['tensor_descriptors'], oracle['case']


def check_long_names(root, base):
    import re
    mil = base['mil']
    for old, new in [('q', 'attention_query'), ('k', 'attention_key'),
                     ('v', 'attention_value'), ('m4', 'attention_output')]:
        mil = re.sub(rf'\b{old}\b', new, mil)
    anec_text, const = expected_sections(base, canonical_anec=True)
    assert compile_mil(root, mil, 'anec') == expected_anec(base, anec_text, const)
    hwx = compile_mil(root, mil, 'hwx')
    want = ['attention_key', 'attention_output', 'attention_query', 'attention_value']
    assert buffer_ref_names(hwx) == want, buffer_ref_names(hwx)
    _, _, tensors = unpack_commands(hwx)
    assert tensors == base['tensor_descriptors'], tensors


def custom_scales(root, base):
    for scalar, commuted in [('0.25', False), ('0.125', True), ('1.0', False),
                             ('0.25', True), ('0x1p-24', False), ('65504', True)]:
        oracle = copy.deepcopy(base)
        bits, = struct.unpack('<H', struct.pack('<e', float.fromhex(scalar) if scalar.startswith('0x')
                                                else float(scalar)))
        blocks = oracle['task_descriptors'][2]['blocks']
        block, = [b for b in blocks.values() if '0x00d10' in b['words']]
        block['words']['0x00d10'] = f'0x{bits:08x}'
        mil = base['mil'].replace('0x1p-3', scalar)
        if commuted:
            mil = mil.replace('x = m1, y = sc', 'x = sc, y = m1')
        check(root, oracle, mil)


def refusals(root, mil):
    cases = [mil.replace('0x1p-3', s) for s in ('0', '-0.25', 'nan', 'inf', '65536', '0x1p-25')]
    for old, new in [('transpose_y = t', 'transpose_y = f'), ('transpose_x = f', 'transpose_x = t'),
                     ('transpose_y = f', 'transpose_y = t'), ('int32(-1)', 'int32(1)'),
                     ('[1, 128, 64]> k', '[1, 64, 64]> k'), ('[1, 128, 64]> v', '[1, 128, 96]> v'),
                     ('128, 64]', '128, 80]'), ('[1, 128,', '[3, 128,'),
                     ('[1, 128,', '[2, 1, 128,'), ('x = p2, axis', 'x = m1, axis'),
                     ('[1, 128, 128]> s3', '[1, 128, 64]> s3'),
                     ('} -> (m4);', 'tensor<fp16, [1, 128, 64]> z = relu(x = m4)'
                                     '[name = string("z")];\n  } -> (z);')]:
        assert old in mil
        cases.append(mil.replace(old, new))
    for text in cases:
        compile_mil(root, text, 'anec', refuse=True)
    return len(cases)


def main():
    paths = sorted([*CORPUS.glob('chain_attn_*.json'), *CORPUS.glob('env_chain_attention_*.json')])
    assert len(paths) == 17
    with tempfile.TemporaryDirectory() as tmp:
        for path in paths:
            oracle = json.loads(path.read_text())
            check(tmp, oracle, oracle['mil'])
        base = json.loads((CORPUS / 'chain_attn_s128_dh64.json').read_text())
        custom_scales(tmp, base)
        mil = base['mil']
        check(tmp, base, mil.replace('[1, 128,', '[1, 1, 128,').replace('int32(-1)', 'int32(3)'))
        check(tmp, base, mil.replace('int32(-1)', 'int32(2)'))
        # Rename and reorder boundary values without changing their roles. The
        # name swap changes the BAR permutation to that of the envelope oracle.
        env = json.loads((CORPUS / 'env_chain_attention_s128_d64.json').read_text())
        reordered = mil.replace(']> q,', ']> v,', 1).replace(']> v) {', ']> q) {')
        check(tmp, env, reordered.replace('m4', 'z').replace('0x1p-3', '1.0'))
        check_long_names(tmp, base)
        negatives = refusals(tmp, mil)
    print(f'H14 attention: 17 oracle pairs, 6 scale pairs, 2 axis/rank pairs, 1 renamed pair, '
          f'1 long-name pair, {negatives} refusals')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Check H14 residual programs against the decoded Apple records in both formats.

The corpus records HWX task words, descriptors, and constants, not the opaque
load commands (which include compiler provenance) or a vendor ANEC header.
"""
import hashlib
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from test_h14_parity import COMPILER, ROOT, scaled_timeout, unpack_commands
from generate_h14_templates import section_runs, task_stream
from h13_td import decode_task, split_h14_tasks


OPS = ('relu', 'gelu', 'silu')
FORMATS = ('anec', 'hwx')
OFF_GRID = [(128, 1, 1), (160, 1, 1), (512, 1, 1), (32, 4, 4), (96, 4, 4), (128, 4, 4)]


def compile_mil(mil, fmt, refuse=False, expected_code='h14.'):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / 'model.mil'
        path.write_text(mil)
        out = root / 'out'
        result = subprocess.run([str(COMPILER), '--mil', str(path), '--model-root', str(root),
                                 '--output', str(out), '--target', 'H14', '--schedule', 'chain',
                                 '--format', fmt], capture_output=True, text=True, timeout=scaled_timeout(60))
        if refuse:
            assert result.returncode > 0 and not (out / 'manifest.json').exists(), (mil, result.stderr)
            assert expected_code in result.stderr, (expected_code, result.stderr)
            return
        assert result.returncode == 0, (mil, result.stderr)
        manifest = json.loads((out / 'manifest.json').read_text())
        assert manifest['schedule'] == 'chain' and manifest['dispatchPlan'] == [0]
        assert not manifest['intermediates'] and manifest['scratch']['bytes'] == 0
        record, = manifest['programs']
        input_, = record['inputs']
        output, = record['outputs']
        if fmt == 'anec':
            assert input_['index'] == 5 and output['index'] == 4, (input_, output)
        else:
            assert input_['index'] == (4 if input_['name'] < output['name'] else 5)
            assert input_['index'] + output['index'] == 9
        return (out / record['file']).read_bytes()


def canonical_anec_stream(oracle):
    # Relocate boundary surface BARs to canonical H14 ANEC slots:
    # TD_SRC_A/B (0x1110/0x1128) -> input BAR 5, TD_DST (0x1508) -> output BAR 4.
    words = list(task_stream(oracle))
    start = 4
    for task in oracle['task_descriptors']:
        at = start + len(task['header_words'])
        for row in task['records']:
            header = words[at]
            addr = int(row['address'], 16)
            if header >> 29 == 1 and (header >> 23 & 63) >= 4:
                slot = 4 if addr == 0x1508 else 5
                words[at] = (header & ~(63 << 23)) | (slot << 23)
            at += 1 + row['count']
        start = (at + 3) & ~3
    return struct.pack(f'<{len(words)}I', *words)


def anec_image(oracle, stream, constants):
    # Independently build the entire ANEC (including reserved bytes and BAR
    # table), from Apple's text, tensor descriptors and constant section.
    content = stream.ljust((len(stream) + 63) & ~63, b'\0') + constants
    header = bytearray(4096)
    tasks = oracle['task_descriptors']
    struct.pack_into('<QIIQQII', header, 0, len(content), tasks[0]['size_bytes'],
                     len(tasks), len(stream), len(constants), 1, 1)
    struct.pack_into('<I', header, 40, (len(content) + 16383) // 16384)
    for bar, tensor in ((4, oracle['tensor_descriptors'][0]), (5, oracle['tensor_descriptors'][1])):
        struct.pack_into('<I', header, 40 + 4 * bar, (tensor['total_bytes'] + 16383) // 16384)
        struct.pack_into('<6Q', header, 168 + 48 * bar, *tensor['shape'], *tensor['strides'][1:3])
    return bytes(header) + content


def check_oracle(oracle):
    words = task_stream(oracle)
    stream = struct.pack(f'<{len(words)}I', *words)
    anec_stream = canonical_anec_stream(oracle)
    const = bytearray(oracle['constant_section']['size'])
    for start, bits, count in section_runs(oracle):
        struct.pack_into(f'<{count}H', const, 2 * start, *([bits] * count))
    mil = oracle['mil']
    swapped, n = re.subn(r'add\(x = x, y = (\w+)\)', r'add(x = \1, y = x)', mil)
    assert n == 1
    for fmt in FORMATS:
        payload = compile_mil(mil, fmt)
        assert compile_mil(swapped, fmt) == payload, (oracle['case'], fmt)
        if fmt == 'anec':
            assert payload == anec_image(oracle, anec_stream, const), oracle['case']
        else:
            assert len(payload) == oracle['hwx_bytes'], oracle['case']
            sections, descriptor, tensors = unpack_commands(payload)
            text = sections['__TEXT', '__text']
            constants = sections['__TEXT', '__const']
            descriptor['task_section'] = {'offset': 0, 'size': text['size']}
            assert descriptor == oracle['program_descriptor'] and tensors == oracle['tensor_descriptors']
            for section, expected in ((text, stream), (constants, const)):
                off = section['offset']
                assert payload[off:off + section['size']] == expected, oracle['case']
            whole_hwx_match = hashlib.sha256(payload).hexdigest() == oracle['hwx_sha256']
    return whole_hwx_match


def generalizations(oracle):
    for c, h, w in OFF_GRID:
        shape = [1, c, h, w]
        mil = oracle['mil'].replace('[1, 256, 1, 1]', str(shape))
        for fmt in FORMATS:
            payload = compile_mil(mil, fmt)
            if fmt == 'hwx':
                sections, _, tensors = unpack_commands(payload)
                t = sections['__TEXT', '__text']
                stream = payload[t['offset']:t['offset'] + t['size']]
                assert all(d['shape'] == shape and d['total_bytes'] == c * h * 64 for d in tensors)
            else:
                stream = payload[4096:4096 + struct.unpack_from('<Q', payload, 16)[0]]
            tasks = split_h14_tasks(stream)
            assert len(tasks) == len(oracle['task_descriptors'])
            for task in tasks:
                regs = decode_task(task, 'h14')['blocks']['0x00000']['words']
                assert int(regs['0x0000c'], 16) == int(regs['0x00010'], 16) == c
                assert int(regs['0x00000'], 16) == (h << 16 | w)
            # Check the PE's three nonoverlapping L2 regions and output DMA,
            # not just the logical dimensions in the common block.
            blocks = decode_task(tasks[-1], 'h14')['blocks']
            l2 = blocks['0x00500']['words']
            if len(tasks) == 1:
                stride = int(l2['0x00510'], 16)
                assert stride > 16 * c and int(l2['0x0051c'], 16) == h * stride
                assert int(l2['0x00534'], 16) == 2 * h * stride
            elif h == 1:
                assert int(l2['0x00508'], 16) == 2 * c and int(l2['0x00534'], 16) == 18 * c
            else:
                stride = int(l2['0x00510'], 16)
                assert int(l2['0x00508'], 16) == h * stride
                assert int(l2['0x00534'], 16) == 2 * h * stride
            assert int(blocks['0x01500']['words']['0x01514'], 16) == 64 * h
            # Both formats must describe exactly the same computation.
            if fmt == 'anec':
                reference = stream
            else:
                assert stream == reference


def main():
    directory = ROOT / 'research' / 'oracles' / 'h14'
    whole_hwx_matches = 0
    for op in OPS:
        names = [f'chain_res_{op}_d{d}' for d in (256, 1024)] + [
            f'env_chain_residual_{op}_{s}' for s in ('1x64x8x8', '1x768x1x1')]
        for name in names:
            oracle = json.loads((directory / (name + '.json')).read_text())
            whole_hwx_matches += check_oracle(oracle)
            if name == names[0]:
                generalizations(oracle)
    mil = json.loads((directory / 'chain_res_gelu_d256.json').read_text())['mil']
    # Renaming the output across the input in sort order ('a2' -> 'y') must
    # flip HWX BARs to follow symbol order while keeping ANEC input=5/output=4
    # byte-identical.
    anec_a2 = compile_mil(mil, 'anec')
    anec_y = compile_mil(mil.replace('a2', 'y'), 'anec')
    assert anec_y == anec_a2
    hwx_y = compile_mil(mil.replace('a2', 'y'), 'hwx')
    assert hwx_y != compile_mil(mil, 'hwx')
    typ = 'tensor<fp16, [1, 256, 1, 1]>'
    refused = [mil.replace('EXACT', 'TANH_APPROXIMATION'), mil.replace('EXACT', 'SIGMOID_APPROXIMATION'),
               mil.replace(', mode = string("EXACT")', ''), mil.replace('= add(', '= sub('),
               mil.replace('gelu(x = x, mode = string("EXACT"))', 'sigmoid(x = x)'),
               mil.replace(typ + ' x)', typ + ' x, ' + typ + ' y)').replace('add(x = x', 'add(x = y'),
               mil.replace('add(x = x', 'add(x = g1'), mil.replace('fp16', 'fp32'),
               mil.replace('-> (a2)', '-> (g1, a2)')]
    envelope_refused = [mil.replace('[1, 256, 1, 1]', str(shape))
                        for shape in ([1, 127, 1, 1], [1, 1056, 1, 1], [2, 256, 1, 1], [1, 32, 4, 8],
                                      [1, 64, 16, 16], [1, 128, 8, 8], [1, 4294967552, 1, 1])]
    for text in refused:
        for fmt in FORMATS:
            compile_mil(text, fmt, refuse=True)
    for text in envelope_refused:
        for fmt in FORMATS:
            compile_mil(text, fmt, refuse=True, expected_code='h14.chain-outside-envelope')
    print(f'H14 residual activation chains: 12 decoded oracles, 12 commuted forms, '
          f'{len(OPS) * len(OFF_GRID)} off-oracle cases, {len(refused) + len(envelope_refused)} refusals; each in ANEC and HWX. '
          f'Whole-file HWX hashes (including provenance): {whole_hwx_matches}/12 match.')


if __name__ == '__main__':
    main()

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "H18GAdd.inc"
#include "H18GLut.inc"

namespace ane::h18g {

inline constexpr std::size_t width = 256;
inline constexpr std::size_t vectorBytes = width * 2;
inline constexpr std::size_t weightBytes = width * vectorBytes;
inline constexpr std::size_t surfaceBytes = 0x4000;
inline constexpr std::size_t tileColumns = 16;
inline constexpr std::size_t tileBytes = width * tileColumns * 2;
inline constexpr std::uint32_t inputBuffer = 5;
inline constexpr std::uint32_t inputBuffer2 = 6;
inline constexpr std::uint32_t outputBuffer = 4;
inline constexpr std::uint32_t kernelBuffer = 2;
inline constexpr std::uint32_t taskCount = 2;
inline constexpr std::uint32_t bufs = 0x30000000;
inline constexpr std::uint32_t text = bufs + 2 * surfaceBytes;
inline constexpr std::uint32_t textConst = 0x280;
/* kern moves above the entire bufs/text span (verified free on the M6
 * harness after the 0x30020000 buf4 span): the old kern at 0x30010000
 * collided with the harness's pre-bound kern slot (EBUSY, 5 repros). */
inline constexpr std::uint32_t kern = 0x30060000;
static_assert(kern >= bufs + 4 * surfaceBytes,
              "kern IOVA overlaps the bufs/text spans");
static_assert(kern >= text + 2 * surfaceBytes,
              "kern IOVA overlaps the text span");
inline constexpr std::uint32_t kernSlot = 1;

// The elementwise add pack maps three 16 KiB surfaces before its text: two
// inputs and one output.
inline constexpr std::uint32_t addText = bufs + 3 * surfaceBytes;
// Elementwise surfaces keep one fp16 on every 64-byte row pitch.
inline constexpr std::size_t rowPitch = 64;

// Multi-slot residency layout: program s of a package binds its surfaces at
// slotBase = bufs + s * slotStride so up to slotCount programs co-reside per
// engine (the ane_h18 resident table is 16 slots). Inside a slot the layout
// repeats the proven single-pack arrangement: the io run packs from bufs_s,
// the task stream region follows above it, and __KERN_0 sits at the
// measured-safe offset (see the kern note above). Slot 0 is therefore
// byte-for-byte the canonical addresses.
inline constexpr std::uint32_t slotCount = 16;
// The bufs window packs the output surface first, then the input surface —
// each declared at the 64-byte element pitch (N*64 / K*64 bytes), not the
// old flat 16 KiB. text follows the whole io run and kern keeps the proven
// 0x58000 gap after text, so slot 0 reproduces the canonical
// bufs+0x8000/+0x60000 addresses exactly at K=N=256.
inline std::uint32_t slotBufsSpan(std::size_t kdim, std::size_t ndim) {
    return static_cast<std::uint32_t>((kdim + ndim) * rowPitch);
}
inline std::uint32_t slotTextOff(std::size_t kdim, std::size_t ndim) {
    return (slotBufsSpan(kdim, ndim) + 0x3fff) & ~std::uint32_t{0x3fff};
}
inline std::uint32_t slotKernOff(std::size_t kdim, std::size_t ndim) {
    return slotTextOff(kdim, ndim) + 0x58000;
}
// kernSpan is geometry-dependent (K*N*2); slotStride = slotKernOff + kernSpan
// is computed per package in compileH18G.
inline std::uint32_t slotBase(std::uint32_t slot, std::uint32_t slotStride) {
    return bufs + slot * slotStride;
}
inline std::uint32_t slotKernSpan(std::size_t weightBytes) {
    std::size_t span = (weightBytes + surfaceBytes - 1) / surfaceBytes * surfaceBytes;
    return static_cast<std::uint32_t>(span);
}

namespace detail {

// H18G moves the two PE writes to 0x4908 and 0x4914, in both tasks.
inline constexpr std::uint32_t peScatter = 0x80020000 | (0x4908 / 4);
inline constexpr std::uint32_t td0[] = {
    0x002c0000, 0x00000000, 0x00000068, 0x00000000, 0x00000068, 0x00000000,
    0x00000000, 0x00000001, 0x00050001, 0x00008002, 0x00000001, 0x00000001,
    0x89b08006, 0x00000001, 0x00000001, 0x00014000, 0x00000001, 0x10200000,
    0x00000000, 0x00200000, 0x80011340, 0x00000021, 0x000000ce, 0x0000135c,
    0x00003211, 0x00009041, 0x00500172, 0x00500130, 0xd0079044, 0x00001000,
    width, width, width, width, 0x00500170, 0x00000010,
    peScatter, 0x00103c0c, 0x00003c00, 0x23809346, 0x00000000, 0x00000000,
    0x22001344, 0x00000000,
};
inline constexpr std::uint32_t td1Prefix[] = {
    0x00630001, 0x00000002, 0x04000000, 0x00000000, 0x00fff860, 0x00000000,
    0x00000000, 0x00000000, 0x00050009, 0xffc01540, 0x000202c0, 0x00010021,
    0x00010021, 0x00010021, 0x00010021, 0x00010021, 0x00010021, 0x00010021,
    0x00010021, 0x00010021, 0x00031551, 0x00010021, 0x00010021, 0x00010021,
    0x00010021, 0x00010021, 0x00010021, 0x00010021,
};
inline constexpr std::uint32_t td1Tail[] = {
    0x00010001, 0x00000001, 0x00000001, width, 0x93418005, 0x00000001,
    0x00000001, width, 0x00000001, 0x10211104, 0x00000004, 0x00200000,
    0x80041041, 0x00000120, 0x00000010, 0x00009052, 0x0000014a, 0x00001000,
    peScatter, 0x08103c00, 0x00003c00, 0xc0001440, 0x01010021, 0xf0003211,
    0x83119640, 0x00000012, 0x00a000a0, 0x000100e0, 0x00000000, 0x007f0000,
    0x20010701, 0x24009544, 0x00000000, 0x00000000, 0x23009444, 0x00000000,
    0x00000000, 0x22001442, 0x00000000,
};

inline constexpr std::size_t ioCount = 2;
inline constexpr std::size_t recordBytes = 0x20;
inline constexpr std::size_t dmaTiles = width / tileColumns;
inline constexpr std::size_t streamBytes = 16 + sizeof(td0) + sizeof(td1Prefix) +
    2 * dmaTiles * sizeof(std::uint32_t) + sizeof(td1Tail);
inline constexpr std::array<std::uint32_t, 6> sectionIds{1, 2, 3, 4, 5, 7};
inline constexpr std::array<std::size_t, sectionIds.size()> sectionBytes{
    0x208 + ioCount * 0x30, surfaceBytes + weightBytes, streamBytes, 0x410, 0x38, 0x28,
};
constexpr std::size_t aligned(std::size_t size) { return (size + 15) & ~std::size_t{15}; }
constexpr auto sectionOffsets() {
    std::array<std::size_t, sectionIds.size() + 1> offsets{};
    offsets[0] = (1 + sectionIds.size() + ioCount) * recordBytes;
    for (std::size_t i = 0; i < sectionIds.size(); ++i)
        offsets[i + 1] = offsets[i] + aligned(sectionBytes[i]);
    return offsets;
}
inline constexpr auto offsets = sectionOffsets();

inline void put32(std::uint8_t *p, std::uint32_t word) {
    for (unsigned i = 0; i < 4; ++i)
        p[i] = static_cast<std::uint8_t>(word >> (i * 8));
}

template <std::size_t N>
inline std::uint8_t *writeWords(std::uint8_t *p, const std::uint32_t (&words)[N]) {
    for (auto word : words) {
        put32(p, word);
        p += 4;
    }
    return p;
}

} // namespace detail

// fp32 -> fp16 with exact midpoints rounding away from zero: the rounding the
// T8152 engine's output conversion uses (bit-exact on the m6 digest runs).
inline std::uint16_t fp16FromFloat(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t sign = (bits >> 16) & 0x8000;
    const int e = static_cast<int>((bits >> 23) & 0xff) - 127 + 15;
    std::uint32_t m = bits & 0x7fffff;
    if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7c00);
    if (e <= 0) {
        if (e < -10) return static_cast<std::uint16_t>(sign);
        m |= 0x800000;
        const int shift = 14 - e;
        std::uint16_t h = static_cast<std::uint16_t>(sign | (m >> shift));
        if ((m & ((1u << shift) - 1)) >= (1u << (shift - 1))) ++h;
        return h;
    }
    std::uint16_t h = static_cast<std::uint16_t>(sign | (e << 10) | (m >> 13));
    if ((m & 0x1fff) >= 0x1000) ++h;
    return h;
}

inline float floatFromFp16(std::uint16_t h) {
    const std::uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    std::uint32_t f;
    if (e == 0) {
        float v = static_cast<float>(m) * 0x1p-24f;
        return (h & 0x8000u) ? -v : v;
    }
    f = e == 31 ? s | 0x7f800000 | (m << 13) : s | ((e - 15 + 127) << 23) | (m << 13);
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}

inline constexpr std::size_t packBytes = detail::offsets.back() + surfaceBytes;

// Destination is a zero-initialized ANEP buffer; input and weights are little-endian fp16.
inline void encode(std::uint8_t *out, const std::uint8_t *input, const std::uint8_t *weights) {
    using namespace detail;
    writeWords(out, {0x50454e41, 1, sectionIds.size(), ioCount, packBytes});
    auto *record = out + recordBytes;
    for (std::size_t i = 0; i < sectionIds.size(); ++i, record += recordBytes) {
        put32(record, sectionIds[i]);
        put32(record + 8, sectionBytes[i]);
        put32(record + 16, offsets[i]);
    }
    writeWords(record, {outputBuffer, 1, surfaceBytes});
    writeWords(record + recordBytes, {inputBuffer, 0, surfaceBytes, 0, offsets.back(), 0, surfaceBytes});
    std::memcpy(out + offsets.back(), input, vectorBytes);

    auto *generic = out + offsets[0];
    writeWords(generic, {1, 0x10});
    put32(generic + 0x204, ioCount);
    writeWords(generic + 0x208, {1, inputBuffer, 0, 0, 1, 0, 0, 0, surfaceBytes, 0, 0xffff});
    writeWords(generic + 0x238, {1, outputBuffer, 1, 0, 2, 0, 0, 0, surfaceBytes, 0, 0xffff});

    auto *coefficients = out + offsets[1] + surfaceBytes;
    for (std::size_t n = 0; n < width; n += tileColumns) {
        for (std::size_t k = 0; k < width; ++k) {
            std::memcpy(coefficients, weights + (k * width + n) * 2, tileColumns * 2);
            coefficients += tileColumns * 2;
        }
    }

    auto *stream = writeWords(out + offsets[2] + 16, td0);
    stream = writeWords(stream, td1Prefix);
    put32(stream, (dmaTiles - 1) << 16 | 0x1559);
    for (std::size_t tile = 1; tile < dmaTiles; ++tile)
        put32(stream + tile * 4, tile * tileBytes);
    stream += dmaTiles * 4;
    for (std::size_t tile = 0; tile < dmaTiles; ++tile)
        put32(stream + tile * 4, tileBytes);
    writeWords(stream + dmaTiles * 4, td1Tail);

    writeWords(out + offsets[3], {1, 0, 0, 3, 6, outputBuffer, 7, inputBuffer, 8, kernelBuffer});
    writeWords(out + offsets[4], {1, 0, 0x18, 0, 0x20, 0, 1, 3, 0, 0, 1, 0, 0xffffffff, outputBuffer});
    writeWords(out + offsets[5], {1, 0, 0, taskCount, 0, 0, 0, 0, streamBytes});
}

// Parametric matvec pack: [1,K] x [N,K]^T -> [1,N], N in units of tileColumns.
// Task-stream fields follow the h18 mask-oracle rules (w82 decode,
// research/oracles/h18/h18mv_mask_m1_*):
//   - K == 256 keeps the proven short task0; any other K writes K into the
//     two header record groups (oracle-verified at 32..1024).
//   - N <= 64 selects the small-N variant: task1 gains the three-register ne
//     descriptor (extra 0x4904 word on H18G), header[1] stays zero, the
//     common-block 0x3c word is 0x10200004, and 0x40 is N/32.
//   - N >= 256 uses the standard ne pair; 0x3c is 0x10211104 (or 0x10244404
//     when W = K*N*2 >= 2 MiB); header[1] = W/64KiB + W/1MiB.
//   - the kernel DMA ramp is 16 tiles of K*N*2/16 bytes; the [1,1024]x[64,1024]
//     pack reuses the proven 0x2000 stride because K*N*2 is the same 128 KiB.
// The 0x3c/0x40 and ne-record rules between the sampled grid points are
// interpolations; on-device proof exists at K = 1024, N = 256/512/1024
// (m6 accel0, CALL_ONE + CALL_IO, all fp16-exact).
inline bool matvecShapeSupported(std::size_t kdim, std::size_t ndim) {
    if (ndim % tileColumns || !ndim || ndim > 4096) return false;
    if (!kdim || kdim > 4096) return false;
    return true;
}

inline std::size_t matvecStreamBytes(std::size_t kdim, std::size_t ndim) {
    const std::size_t task0 = 9 + (kdim == width ? 35 : 37);
    std::size_t task1 = 99;
    if (ndim <= 64) task1 += 1;              // third ne-descriptor word
    if (ndim == 16) task1 -= 1;              // 0x1c dim word dropped
    // Task headers sit on 16-byte boundaries in the text stream: zero-pad
    // each non-final task up to the next boundary. The K!=256 task0 is 184
    // bytes (8 mod 16) so the long-form stream is 8 bytes longer than the
    // packed word count; at K=256 task0 is 176 bytes and needs no pad.
    return 16 + ((task0 * 4 + 15) & ~std::size_t{15}) + task1 * 4;
}

inline std::size_t matvecWeightBytes(std::size_t kdim, std::size_t ndim) {
    return kdim * ndim * 2;
}

inline std::size_t matvecPackBytes(std::size_t kdim, std::size_t ndim) {
    const std::size_t sec1 = 0x208 + detail::ioCount * 0x30;
    const std::size_t stream = matvecStreamBytes(kdim, ndim);
    std::size_t offset = (1 + detail::sectionIds.size() + detail::ioCount) * 0x20;
    offset += (sec1 + 15) & ~std::size_t{15};
    offset += (surfaceBytes + matvecWeightBytes(kdim, ndim) + 15) & ~std::size_t{15};
    offset += (stream + 15) & ~std::size_t{15};
    offset += (0x410 + 15) & ~std::size_t{15};
    offset += (0x38 + 15) & ~std::size_t{15};
    offset += (0x28 + 15) & ~std::size_t{15};
    return offset + kdim * rowPitch;
}

// weights: row-major [K,N] fp16 slab (the driver transposes the ty1 [N,K]
// layout before packing); input: K fp16 little-endian.
inline void encodeMatvec(std::uint8_t *out, const std::uint8_t *input,
                         const std::uint8_t *weights, std::size_t kdim,
                         std::size_t ndim) {
    using namespace detail;
    const std::size_t wBytes = matvecWeightBytes(kdim, ndim);
    // The io walk strides each element on the 64-byte row pitch, so the
    // declared surface span is element count * rowPitch — the 16 KiB
    // surfaceBytes constant only covers 256-element vectors and the engine
    // walks past the mapping on wider reductions (the M6 K=1024 timeout).
    const std::size_t inSurf = kdim * rowPitch;
    const std::size_t outSurf = ndim * rowPitch;
    const std::size_t sec1 = 0x208 + ioCount * 0x30;
    const std::size_t streamB = matvecStreamBytes(kdim, ndim);
    const std::size_t secB[6] = {sec1, surfaceBytes + wBytes, streamB, 0x410, 0x38, 0x28};
    std::size_t offs[7] = {(1 + sectionIds.size() + ioCount) * recordBytes};
    for (std::size_t i = 0; i < 6; ++i)
        offs[i + 1] = offs[i] + ((secB[i] + 15) & ~std::size_t{15});
    const std::size_t total = offs[6] + inSurf;

    writeWords(out, {0x50454e41, 1, sectionIds.size(), ioCount,
                     static_cast<std::uint32_t>(total)});
    auto *record = out + recordBytes;
    for (std::size_t i = 0; i < sectionIds.size(); ++i, record += recordBytes) {
        put32(record, sectionIds[i]);
        put32(record + 8, secB[i]);
        put32(record + 16, offs[i]);
    }
    writeWords(record, {outputBuffer, 1, static_cast<std::uint32_t>(outSurf)});
    writeWords(record + recordBytes, {inputBuffer, 0,
                                      static_cast<std::uint32_t>(inSurf), 0,
                                      static_cast<std::uint32_t>(offs[6]), 0,
                                      static_cast<std::uint32_t>(inSurf)});
    // The declared span strides the elements on the 64-byte row pitch, but
    // the engine reads the payload itself dense — K*2 bytes at the surface
    // base (wAX M6 gate: pitched embed produces wrong output, dense is
    // fp16-exact).
    std::memcpy(out + offs[6], input, kdim * 2);

    auto *generic = out + offs[0];
    writeWords(generic, {1, 0x10});
    put32(generic + 0x204, ioCount);
    writeWords(generic + 0x208, {1, inputBuffer, 0, 0, 1, 0, 0, 0,
                                 static_cast<std::uint32_t>(inSurf), 0, 0xffff});
    writeWords(generic + 0x238, {1, outputBuffer, 1, 0, 2, 0, 0, 0,
                                 static_cast<std::uint32_t>(outSurf), 0, 0xffff});

    // The engine fetches the coefficient slab as column tiles with a
    // stride-(N/256) modular walk: the columns are interleaved as
    // N/256 stripes of 16, so column tile c lands at slab slot
    // stripes * (c % 16) + c / 16. At N=1024 that is wAX's verified
    // g -> 4*(g%16) + g/16; at N=512 the two 16-column halves interleave;
    // at N=256 and below, and at any non-multiple of 256, the order is
    // the packed order (the stripe form is only a bijection when
    // N % 256 == 0 and N > 256). Verified output-exact on M6 accel0
    // (wAX gate at f44d011): m1 K=1024 x N = 256, 512, 1024, 2048,
    // 4096 all fp16-exact vs fp64 gold, CALL_ONE digest == CALL_IO;
    // plus the 128-program m64k1024n2048 resident ladder
    // (max_rel_l2 = 1.25e-4).
    const std::size_t stripes = ndim % 256 == 0 ? ndim / 256 : 1;
    auto *coefficients = out + offs[1] + surfaceBytes;
    for (std::size_t n = 0; n < ndim; n += tileColumns) {
        const std::size_t col = n / tileColumns;
        const std::size_t slab =
            stripes > 1 ? stripes * (col % 16) + col / 16 : col;
        auto *slot = coefficients + slab * kdim * tileColumns * 2;
        for (std::size_t k = 0; k < kdim; ++k) {
            std::memcpy(slot, weights + (k * ndim + n) * 2, tileColumns * 2);
            slot += tileColumns * 2;
        }
    }

    // task0: weight DMA-in
    std::vector<std::uint32_t> words;
    const std::size_t task0 = 9 + (kdim == width ? 35 : 37);
    words.push_back(static_cast<std::uint32_t>(task0) << 16);
    words.insert(words.end(), {0, 0x68, 0, 0x68, 0, 0, 1, 0x50001});
    if (kdim == width) {
        words.insert(words.end(), {0x8002, 1, 1});
        words.insert(words.end(), {0x89b08006, 1, 1, 0x14000, 1, 0x10200000, 0, 0x200000});
    } else {
        words.insert(words.end(), {0x10001, static_cast<std::uint32_t>(kdim), 1, 1});
        words.insert(words.end(), {0x93618005, static_cast<std::uint32_t>(kdim), 1, 1,
                                   0x14000, 1, 0x10200000, 0, 0x200000});
    }
    words.insert(words.end(), {0x80011340, 0x21, 0xce});
    words.insert(words.end(), {0x135c, 0x3211});
    words.insert(words.end(), {0x9041, 0x500172, 0x500130});
    const std::uint32_t l2tail = static_cast<std::uint32_t>(
        kdim * 2 < 0x100 ? kdim * 2 : 0x100);
    words.insert(words.end(), {0xd0079044, static_cast<std::uint32_t>(kdim) * 16,
                               l2tail, l2tail, l2tail, l2tail, 0x500170, 0x10});
    words.insert(words.end(), {peScatter, 0x103c0c, 0x3c00});
    words.insert(words.end(), {0x23809346, 0, 0});
    words.insert(words.end(), {0x22001344, 0});

    // Task headers are walked on 16-byte boundaries: zero-pad task0 so
    // task1's header lands aligned (its declared count excludes the pad).
    const std::size_t task0Pad =
        (16 - (task0 * 4) % 16) % 16;
    words.insert(words.end(), task0Pad / 4, 0);

    // task1: compute + output
    const std::size_t task1 = streamB / 4 - 4 - task0 - task0Pad / 4;
    words.push_back(static_cast<std::uint32_t>(task1) << 16 | 1);
    const std::uint32_t hdr1 =
        ndim <= 64 ? 0 : static_cast<std::uint32_t>(wBytes / 0x10000 + wBytes / 0x100000);
    words.insert(words.end(), {hdr1, 0x04000000, 0, 0xfff860, 0, 0, 0, 0x50009});
    words.insert(words.end(), {0xffc01540, 0x202c0});
    for (int i = 0; i < 9; ++i) words.push_back(0x10021);
    words.push_back(0x31551);
    for (int i = 0; i < 7; ++i) words.push_back(0x10021);
    words.push_back(0x000f1559);
    const std::uint32_t stride = static_cast<std::uint32_t>(wBytes / 16);
    for (std::size_t i = 1; i < 16; ++i) words.push_back(i * stride);
    for (std::size_t i = 0; i < 16; ++i) words.push_back(stride);
    words.insert(words.end(), {0x10001, 1, 1, static_cast<std::uint32_t>(kdim)});
    if (ndim == 16) {
        words.insert(words.end(), {0x93408005, 1, 1, 1, 0x10200004, 0, 0x200000});
    } else {
        // 0x3c is 0x10200004 for small outputs, 0x10211104 in the common
        // envelope, and 0x10244404 only when the coefficient slab reaches
        // 2 MiB (oracle-verified: k1024n1024 is the sole 0x444 datapoint;
        // k32/k256/k512 x n1024 all stay 0x10211104).
        const std::uint32_t w3c =
            wBytes >= 0x200000 ? 0x10244404
                               : (ndim <= 64 ? 0x10200004 : 0x10211104);
        words.insert(words.end(), {0x93418005, 1, 1, static_cast<std::uint32_t>(ndim), 1,
                                   w3c, static_cast<std::uint32_t>(ndim / 32 > 4 ? 4 : ndim / 32),
                                   0x200000});
    }
    words.insert(words.end(), {0x80041041, 0x120, 0x10});
    words.insert(words.end(), {0x9052, 0x14a, static_cast<std::uint32_t>(kdim) * 16});
    if (ndim <= 64) {
        words.insert(words.end(), {0x80049241, 0x10000082, 0x103c00, 0x3c00});
    } else {
        words.insert(words.end(), {peScatter, 0x8103c00, 0x3c00});
    }
    words.insert(words.end(), {0xc0001440, 0x01010021, 0xf0003211});
    words.insert(words.end(), {0x83119640, 0x12, 0xa000a0, 0x100e0, 0, 0x7f0000, 0x20010701});
    words.insert(words.end(), {0x24009544, 0, 0});
    words.insert(words.end(), {0x23009444, 0, 0});
    words.insert(words.end(), {0x22001442, 0});

    auto *stream = out + offs[2] + 16;
    for (auto w : words) {
        put32(stream, w);
        stream += 4;
    }

    writeWords(out + offs[3], {1, 0, 0, 3, 6, outputBuffer, 7, inputBuffer, 8, kernelBuffer});
    writeWords(out + offs[4], {1, 0, 0x18, 0, 0x20, 0, 1, 3, 0, 0, 1, 0, 0xffffffff, outputBuffer});
    writeWords(out + offs[5], {1, 0, 0, taskCount, 0, 0, 0, 0,
                               static_cast<std::uint32_t>(streamB)});
}

// The 256-wide elementwise add pack: sections {1,2,3,4,5,7} carry the oracle
// blobs verbatim, then the two input buffers embed their vectors at the
// elementwise 64-byte row pitch. `a` and `b` are 256 fp16 little-endian.
namespace detail {

inline constexpr std::uint32_t addIoCount = 3;
inline constexpr std::size_t addHeaderBytes =
    (1 + sectionIds.size() + addIoCount) * recordBytes;
inline constexpr std::array<std::size_t, sectionIds.size()> addSectionBytes{
    sizeof(addGeneric), sizeof(addConst), sizeof(addStream), sizeof(addOperation),
    sizeof(addProcedure), sizeof(addTdprop),
};
constexpr std::size_t addOffsets(std::size_t index) {
    std::size_t offset = addHeaderBytes;
    for (std::size_t i = 0; i < index; ++i)
        offset += aligned(addSectionBytes[i]);
    return offset;
}
inline constexpr std::size_t addPayload0 = addOffsets(sectionIds.size());

} // namespace detail

inline constexpr std::size_t addPackBytes =
    detail::addPayload0 + 2 * surfaceBytes;

inline void encodeAdd(std::uint8_t *out, const std::uint8_t *a,
                      const std::uint8_t *b) {
    using namespace detail;
    writeWords(out, {0x50454e41, 1, sectionIds.size(), addIoCount, addPackBytes});
    auto *record = out + recordBytes;
    for (std::size_t i = 0; i < sectionIds.size(); ++i, record += recordBytes) {
        put32(record, sectionIds[i]);
        put32(record + 8, addSectionBytes[i]);
        put32(record + 16, addOffsets(i));
    }
    writeWords(record, {inputBuffer, 0, surfaceBytes, 0, addPayload0, 0, surfaceBytes});
    record += recordBytes;
    writeWords(record, {inputBuffer2, 0, surfaceBytes, 0,
                        addPayload0 + surfaceBytes, 0, surfaceBytes});
    record += recordBytes;
    writeWords(record, {outputBuffer, 1, surfaceBytes});
    for (std::size_t i = 0; i < width; ++i) {
        std::memcpy(out + addPayload0 + i * rowPitch, a + i * 2, 2);
        std::memcpy(out + addPayload0 + surfaceBytes + i * rowPitch, b + i * 2, 2);
    }
    std::memcpy(out + addOffsets(0), addGeneric, sizeof(addGeneric));
    std::memcpy(out + addOffsets(1), addConst, sizeof(addConst));
    std::memcpy(out + addOffsets(2), addStream, sizeof(addStream));
    std::memcpy(out + addOffsets(3), addOperation, sizeof(addOperation));
    // The repack emits the old fixture's synthesized slot table (4,5,6); the
    // task stream's own io records reference slots 6/7/8, and the io record
    // class (low bits) carries direction: 0x93xx = load, 0x94xx = store,
    // 0x95xx = kern (proven: relu's 0x23009346/0x83109640 pair on slot6 is
    // its input, matvec's 0x23009444/0x83119640 on slot6 is its output).
    // Here slot 6 = 0x83109640/0x23009346 -> load buf5, slot 7 = 0x2380934c
    // -> load buf6, slot 8 = 0x24009444 -> store buf4.
    writeWords(out + addOffsets(3) + 16,
               {6, inputBuffer, 7, inputBuffer2, 8, outputBuffer});
    std::memcpy(out + addOffsets(4), addProcedure, sizeof(addProcedure));
    std::memcpy(out + addOffsets(5), addTdprop, sizeof(addTdprop));
}

// The unary-LUT program (elu-class): same six-section skeleton as the add
// pack, buffers 4 (out) and 5 (in), and the task stream emitted with the
// H18G-native retargets for the ne-block descriptor write and the kern
// endpoint.
//
// The H18 oracle stream writes the LUT descriptor with a 0x80049240-class
// record (write-class header: low16 = (reg/4) | 0x8000, target reg 0x4900)
// and binds its kern records to endpoints 0x8b/0x8e. Six repack candidates
// built on that encoding AbortTQ'd identically on the m6 (T8152). H18G
// writes the 0x49xx block under opcode 0x8002 (the matvec peScatter =
// 0x80021242 -> reg 0x4908) and binds kern records to endpoint 0x44, so this
// emitter writes 0x80021240 (op8002, reg 0x4900) plus kern/hdr-descriptor
// endpoints 0x44. That pack AbortTQ'd the same way on the m6 (the 7th
// candidate): the head block and the preamble parameter table are the open
// defect, and the compiler emits this pack only behind
// MIL_HWXC_H18G_EXPERIMENTAL_ELU=1.
namespace detail {

inline constexpr std::size_t lutIoCount = 2;
inline constexpr std::size_t lutHeaderBytes =
    (1 + sectionIds.size() + lutIoCount) * recordBytes;
inline constexpr std::array<std::size_t, sectionIds.size()> lutSectionBytes{
    sizeof(lutGeneric), sizeof(lutConst), sizeof(lutStream), sizeof(lutOperation),
    sizeof(lutProcedure), sizeof(lutTdprop),
};
constexpr std::size_t lutOffsets(std::size_t index) {
    std::size_t offset = lutHeaderBytes;
    for (std::size_t i = 0; i < index; ++i)
        offset += aligned(lutSectionBytes[i]);
    return offset;
}
inline constexpr std::size_t lutPayload0 = lutOffsets(sectionIds.size());
inline constexpr std::size_t lutSurfaceBytes = 0x8000;
// The input surface embeds a second verbatim copy of the task stream at this
// offset; input rows live before it at the 64-byte elementwise pitch.
inline constexpr std::size_t lutSurfaceCopy = 0x43e0;

// lutStream word indices carrying the retargeted records (the 16-byte stream
// header occupies words 0-3; the task starts at word 4).
inline constexpr std::size_t lutStreamHdrDesc = 15;   // 0x0000958b
inline constexpr std::size_t lutStreamWrite = 47;     // 0x80049240
inline constexpr std::size_t lutStreamKern = 61;      // 0x2400958e
// The same records inside the surface-embedded copy at +0x43e0 (word indices
// into the full lutSurface array).
inline constexpr std::size_t lutCopyHdrDesc = 0x1103;
inline constexpr std::size_t lutCopyWrite = 0x1123;
inline constexpr std::size_t lutCopyKern = 0x1131;

// H18G write-class header for the ne-block LUT descriptor at reg 0x4900
// under the arch's own 0x49xx opcode (0x8002, same family as peScatter).
inline constexpr std::uint32_t lutNeWrite = 0x80020000 | (0x4900 / 4);
inline constexpr std::uint32_t lutKernRecord = 0x24009544;
inline constexpr std::uint32_t lutKernHdrDesc = 0x00009544;

} // namespace detail

inline constexpr std::size_t lutPackBytes =
    detail::lutPayload0 + detail::lutSurfaceBytes + sizeof(lutPackTail);
inline constexpr std::uint32_t lutText = 0x30080000;
inline constexpr std::uint32_t lutKern = 0x30088000;
static_assert(lutText >= kern + 0x20000,
              "lutText overlaps the pre-bound kern slot at 0x30060000");
static_assert(lutKern >= lutText + 0x8000,
              "lutKern overlaps lutText");

// Emits the elu program. `input` is `elements` little-endian fp16 values
// written at the 64-byte elementwise pitch over the oracle surface's input
// rows; elements may not exceed the rows ahead of the embedded task copy
// (0x43e0 / 64 = 271).
inline void encodeLut(std::uint8_t *out, const std::uint8_t *input,
                      std::size_t elements) {
    using namespace detail;
    writeWords(out, {0x50454e41, 1, sectionIds.size(), lutIoCount,
                     static_cast<std::uint32_t>(lutPackBytes)});
    auto *record = out + recordBytes;
    for (std::size_t i = 0; i < sectionIds.size(); ++i, record += recordBytes) {
        put32(record, sectionIds[i]);
        put32(record + 8, lutSectionBytes[i]);
        put32(record + 16, lutOffsets(i));
    }
    writeWords(record, {inputBuffer, 0, lutSurfaceBytes, 0,
                        static_cast<std::uint32_t>(lutPayload0), 0,
                        lutSurfaceBytes, 0});
    writeWords(record + recordBytes, {outputBuffer, 1, lutSurfaceBytes});
    std::memcpy(out + lutOffsets(0), lutGeneric, sizeof(lutGeneric));
    std::memcpy(out + lutOffsets(1), lutConst, sizeof(lutConst));
    auto *stream = out + lutOffsets(2);
    std::memcpy(stream, lutStream, sizeof(lutStream));
    put32(stream + lutStreamHdrDesc * 4, lutKernHdrDesc);
    put32(stream + lutStreamWrite * 4, lutNeWrite);
    put32(stream + lutStreamKern * 4, lutKernRecord);
    std::memcpy(out + lutOffsets(3), lutOperation, sizeof(lutOperation));
    std::memcpy(out + lutOffsets(4), lutProcedure, sizeof(lutProcedure));
    std::memcpy(out + lutOffsets(5), lutTdprop, sizeof(lutTdprop));

    auto *surface = out + lutPayload0;
    std::memcpy(surface, lutSurface, sizeof(lutSurface));
    for (std::size_t i = 0; i < elements && i * rowPitch < lutSurfaceCopy; ++i)
        std::memcpy(surface + i * rowPitch, input + i * 2, 2);
    put32(surface + lutCopyHdrDesc * 4, lutKernHdrDesc);
    put32(surface + lutCopyWrite * 4, lutNeWrite);
    put32(surface + lutCopyKern * 4, lutKernRecord);
    std::memcpy(out + lutPayload0 + lutSurfaceBytes, lutPackTail,
                sizeof(lutPackTail));
}

} // namespace ane::h18g

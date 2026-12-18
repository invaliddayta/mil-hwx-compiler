#include "H14Program.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ane::h14 {
namespace {

enum class ElementwiseKind : std::uint8_t { BinaryRuntime, BinaryScalar, Unary };

/// One nonzero fp16 halfword run of a decoded constant section.
struct ConstantRun {
    std::uint32_t index;
    std::uint16_t bits;
    std::uint32_t count;
};

struct OracleTaskTemplate {
    ElementwiseKind kind;
    std::uint8_t operation;
    ElementwiseShape shape;
    /// The second runtime operand's surface, which the decoded broadcast
    /// forms let differ from the result surface; equal to `shape` otherwise.
    ElementwiseShape operand;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    const ConstantRun *constants;
    std::size_t constantRuns;
    std::size_t constantBytes;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    /// H17 and H18 keep the 128-byte kernel table (LUT and scalar operands)
    /// that H14 keeps in its constant section in a __KERN_0 segment instead.
    const ConstantRun *kernel = nullptr;
    std::size_t kernelRuns = 0;
    std::size_t kernelBytes = 0;
};

/// One decoded Apple program for the scaled exp chain: exp, mul, add, mul, mul as one MIL program, three tasks. The constant section is the
/// exponential table; the scalar constants of the MIL sit in the task words.
struct OracleExpChainTemplate {
    std::uint32_t channels;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::size_t constantBytes;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    std::uint32_t scratchDescriptorWord;
};

struct OracleMatvecTemplate {
    std::uint32_t rows;
    std::uint32_t reduction;
    std::uint32_t columns;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    /// H17 and H18 move the packed weight into __KERN_0 and keep a zero
    /// constant section of this size; zero on H14, whose constant section
    /// holds the weight.
    std::size_t zeroConstantBytes;
};

/// Which LUT layout a decoded normalization program's constant section holds.
/// The generator derives this from the recorded section hash, so the encoder
/// rebuilds the same bytes instead of guessing them from the operation.
enum class NormConstants : std::uint8_t {
    Zero,
    Exponential,
    ExponentialReciprocal,
};

struct OracleNormTemplate {
    NormOperation operation;
    ElementwiseShape input;
    ElementwiseShape output;
    std::uint32_t axisMask;
    bool keepDims;
    NormConstants constants;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::size_t constantBytes;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    std::uint32_t scratchDescriptorWord;
};


/// One decoded Apple convolution program, keyed by everything the compiler
/// knows before it picks one: the kernel, stride, group count, whether a bias
/// is folded in, and the two CHW surfaces.
struct OracleConvTemplate {
    std::uint32_t kernel;
    std::uint32_t kernelWidth;
    std::uint32_t stride;
    std::uint32_t groups;
    bool bias;
    ElementwiseShape input;
    ElementwiseShape output;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::size_t constantBytes;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    std::uint32_t scratchDescriptorWord;
};

/// One minted multi-matvec chain, keyed by everything the compiler knows
/// before it picks one: the operation sequence and each producer's matvec
/// geometry.
struct OracleChainTemplate {
    ChainPattern pattern;
    MatvecShape first;
    MatvecShape second;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    std::uint32_t scratchDescriptorWord;
};

/// One minted `layer_norm -> matmul` chain, keyed by the matvec geometry
/// `{rows, reduction, columns}` of the trailing projection.
struct OracleLnMatvecChainTemplate {
    MatvecShape shape;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    std::uint32_t scratchDescriptorWord;
};

struct AttentionTemplate {
    ElementwiseShape geometry; // heads, sequence length, head dimension
    const std::uint32_t *text;
    std::size_t textWords;
    std::array<std::size_t, 4> surfaceWords;
    std::uint32_t recordCount, unresolvedWord, scratchBytes;
};

#include "H14AttentionTemplates.inc"
#include "H14ElementwiseTemplates.inc"
#include "H17ElementwiseTemplates.inc"
#include "H18ElementwiseTemplates.inc"
#include "H14MatvecTemplates.inc"
#include "H17MatvecTemplates.inc"
#include "H18MatvecTemplates.inc"
#include "H14ExpChainTemplates.inc"
#include "H14NormTemplates.inc"
#include "H14ConvTemplates.inc"
#include "H14ChainTemplates.inc"
// H14's exponential and reciprocal sections are the H13 tables byte-for-byte:
// research/mint_h14_norm_probes.py resolves every decoded H14 section against
// these words by SHA-256 before it emits a NormConstants kind.
#include "H13ElementwiseConstants.inc"

bool sameShape(ElementwiseShape left, ElementwiseShape right) {
    return left.channels == right.channels && left.height == right.height &&
           left.width == right.width;
}

const char *generationName(Generation generation) {
    switch (generation) {
        case Generation::H14: return "H14";
        case Generation::H17: return "H17";
        case Generation::H18: return "H18";
    }
    throw std::logic_error("unknown parity generation");
}

template <std::size_t N>
const OracleTaskTemplate *findElementwise(const OracleTaskTemplate (&table)[N],
                                          ElementwiseKind kind,
                                          std::uint8_t operation,
                                          ElementwiseShape shape,
                                          ElementwiseShape operand) {
    for (const auto &candidate : table)
        if (candidate.kind == kind && candidate.operation == operation &&
            sameShape(candidate.shape, shape) &&
            sameShape(candidate.operand, operand)) return &candidate;
    return nullptr;
}

const OracleTaskTemplate *elementwiseTemplate(Generation generation,
                                              ElementwiseKind kind,
                                              std::uint8_t operation,
                                              ElementwiseShape shape,
                                              ElementwiseShape operand) {
    switch (generation) {
        case Generation::H14:
            return findElementwise(kH14ElementwiseTasks, kind, operation, shape, operand);
        case Generation::H17:
            return findElementwise(kH17ElementwiseTasks, kind, operation, shape, operand);
        case Generation::H18:
            return findElementwise(kH18ElementwiseTasks, kind, operation, shape, operand);
    }
    throw std::logic_error("unknown parity generation");
}

const OracleExpChainTemplate *expChainTemplate(std::uint32_t channels) {
    for (const auto &candidate : kExpChainTasks)
        if (candidate.channels == channels) return &candidate;
    return nullptr;
}

const OracleMatvecTemplate *matvecTemplate(Generation generation,
                                           MatvecShape shape) {
    auto find = [&](const auto &table) -> const OracleMatvecTemplate * {
        for (const auto &candidate : table)
            if (candidate.rows == shape.rows &&
                candidate.reduction == shape.reduction &&
                candidate.columns == shape.columns) return &candidate;
        return nullptr;
    };
    switch (generation) {
        case Generation::H14: return find(kH14MatvecTasks);
        case Generation::H17: return find(kH17MatvecTasks);
        case Generation::H18: return find(kH18MatvecTasks);
    }
    return nullptr;
}

const OracleNormTemplate *normTemplate(NormOperation operation,
                                       NormShape shape) {
    for (const auto &candidate : kH14NormTasks)
        if (candidate.operation == operation &&
            candidate.axisMask == shape.axisMask &&
            candidate.keepDims == shape.keepDims &&
            sameShape(candidate.input, shape.input) &&
            sameShape(candidate.output, shape.output)) return &candidate;
    return nullptr;
}

template <std::size_t N>
void putWords(std::vector<std::uint8_t> &bytes, std::size_t offset,
              const std::uint32_t (&words)[N]) {
    if (offset + N * sizeof(std::uint32_t) > bytes.size())
        throw std::logic_error("H14 constant table exceeds its decoded section");
    for (std::size_t index = 0; index != N; ++index)
        for (std::size_t byte = 0; byte != sizeof(std::uint32_t); ++byte)
            bytes[offset + index * sizeof(std::uint32_t) + byte] =
                static_cast<std::uint8_t>(words[index] >> (byte * 8));
}

/// Apple's H14 softmax sections hold the exponential table at offset 0 and,
/// when the reduced axis is not the last one, the reciprocal table in the
/// final 128 bytes; layer_norm and every reduction leave the section zero.
std::vector<std::uint8_t> normConstants(NormConstants kind, std::size_t size) {
    std::vector<std::uint8_t> bytes(size, 0);
    if (kind == NormConstants::Zero) return bytes;
    putWords(bytes, 0, kExpKERNWords);
    if (kind == NormConstants::ExponentialReciprocal)
        putWords(bytes, size - sizeof(kRecipKERNWords), kRecipKERNWords);
    return bytes;
}

std::vector<std::uint8_t> streamBytes(const std::uint32_t *text,
                                      std::size_t textWords) {
    std::vector<std::uint8_t> bytes(textWords * sizeof(std::uint32_t));
    for (std::size_t index = 0; index != textWords; ++index) {
        const auto value = text[index];
        for (std::size_t byte = 0; byte != sizeof(value); ++byte)
            bytes[index * sizeof(value) + byte] =
                static_cast<std::uint8_t>(value >> (byte * 8));
    }
    return bytes;
}

std::vector<std::uint8_t> runBytes(const ConstantRun *runs, std::size_t count,
                                   std::size_t size) {
    std::vector<std::uint8_t> bytes(size, 0);
    for (std::size_t run = 0; run != count; ++run) {
        const auto &entry = runs[run];
        for (std::uint32_t offset = 0; offset != entry.count; ++offset) {
            const std::size_t index = (entry.index + offset) * 2;
            if (index + 1 >= bytes.size())
                throw std::logic_error("H14 constant run leaves its section");
            bytes[index] = static_cast<std::uint8_t>(entry.bits);
            bytes[index + 1] = static_cast<std::uint8_t>(entry.bits >> 8);
        }
    }
    return bytes;
}

std::uint64_t alignTile(std::uint64_t value) {
    return (value + tileBytes - 1) & ~(static_cast<std::uint64_t>(tileBytes) - 1);
}

TensorLayout elementwiseTensor(std::uint32_t index, ElementwiseShape shape) {
    const std::uint64_t row = std::max<std::uint64_t>(64, shape.width * 2);
    const std::uint64_t plane = row * shape.height;
    const std::uint64_t bytes = plane * shape.channels;
    return {index, {1, shape.channels, shape.height, shape.width, plane, row},
            alignTile(bytes)};
}

/// Apple's matvec surface: one dense [1, 1, rows, width] fp16 plane whose row
/// stride is the logical row, without the 64-byte elementwise row padding.
TensorLayout matvecTensor(std::uint32_t index, std::uint32_t rows,
                          std::uint32_t width) {
    const std::uint64_t row = static_cast<std::uint64_t>(width) * 2;
    const std::uint64_t plane = row * rows;
    return {index, {1, 1, rows, width, plane, row}, alignTile(plane)};
}

/// The task stream and descriptor metadata every oracle template carries; the
/// caller supplies the constants and the surfaces.
Program streamProgram(const std::uint32_t *text, std::size_t textWords,
                      std::uint32_t taskCount,
                      std::uint32_t programRecordCount,
                      std::uint32_t unresolvedDescriptorWord) {
    Program program;
    program.taskStream = streamBytes(text, textWords);
    const auto sizes = taskSizes(program.taskStream);
    if (sizes.size() != taskCount)
        throw std::logic_error("H14 task stream task count differs from the oracle");
    program.firstTaskBytes = sizes.front();
    program.taskCount = taskCount;
    program.constantOffsetBytes =
        (program.taskStream.size() + 0x3f) & ~std::size_t(0x3f);
    program.programRecordCount = programRecordCount;
    program.unresolvedDescriptorWord = unresolvedDescriptorWord;
    return program;
}

Program oracleProgram(const OracleTaskTemplate &source, std::size_t inputCount) {
    if (inputCount != 1 && inputCount != 2)
        throw std::logic_error("H14 elementwise programs take one or two inputs");
    Program program = streamProgram(source.text, source.textWords,
                                    source.taskCount, source.programRecordCount,
                                    source.unresolvedDescriptorWord);
    program.constants = runBytes(source.constants, source.constantRuns,
                                 source.constantBytes);
    program.kernelTable = runBytes(source.kernel, source.kernelRuns,
                                   source.kernelBytes);
    program.inputs.reserve(inputCount);
    program.inputs.push_back(elementwiseTensor(5, source.shape));
    if (inputCount == 2)
        program.inputs.push_back(elementwiseTensor(6, source.operand));
    program.output = elementwiseTensor(4, source.shape);
    return program;
}

/// The program descriptor's unresolved word interpolates cleanly on the
/// unary family: the seven-channel abs corpus (64..4096 channels, every
/// generation) fixes it at floor(c * 9 / 2048) on H14 and H17 and
/// floor(c * 7 / 2048) on H18. Word five of the task stream carries the
/// same value.
std::uint32_t unaryDescriptorWord(Generation generation,
                                  std::uint32_t channels) {
    const std::uint32_t numerator = generation == Generation::H18 ? 7 : 9;
    return channels * numerator / 2048;
}

/// Generic unary covers every {c,1,1} surface with a positive 16-aligned
/// channel count fitting in the 16-bit channel register (c <= 65520) for any
/// single-task unary operation backed by a matching decoded c64/c512 pair.
constexpr std::uint32_t maxGenericUnaryChannels = 65520;

bool genericUnaryShape(Generation generation, UnaryOperation operation,
                       ElementwiseShape shape) {
    if (!shape.channels || shape.channels > maxGenericUnaryChannels ||
        shape.channels % 16 || shape.height != 1 || shape.width != 1)
        return false;
    const auto unary = static_cast<std::uint8_t>(operation);
    const ElementwiseShape wide{512, 1, 1}, narrow{64, 1, 1};
    const auto *source = elementwiseTemplate(generation, ElementwiseKind::Unary,
                                             unary, wide, wide);
    const auto *other = elementwiseTemplate(generation, ElementwiseKind::Unary,
                                            unary, narrow, narrow);
    return source && other && source->taskCount == 1 && other->taskCount == 1 &&
           source->textWords == other->textWords &&
           source->programRecordCount == other->programRecordCount &&
           source->constantBytes == other->constantBytes &&
           source->kernelBytes == other->kernelBytes;
}

/// Decoded single-task unary pairs (c64, c512) differ only at the channel
/// fields, the surface word-count fields (c * 16 words; the low six bits
/// are flags, not size), and the descriptor word. The encoder rewrites
/// exactly those fields and refuses to guess if the templates drift.
Program genericUnaryProgram(Generation generation, UnaryOperation operation,
                            ElementwiseShape shape) {
    const auto unary = static_cast<std::uint8_t>(operation);
    const ElementwiseShape wide{512, 1, 1}, narrow{64, 1, 1};
    const auto *source = elementwiseTemplate(generation, ElementwiseKind::Unary,
                                             unary, wide, wide);
    const auto *other = elementwiseTemplate(generation, ElementwiseKind::Unary,
                                            unary, narrow, narrow);
    if (!source || !other || source->taskCount != 1 || other->taskCount != 1 ||
        source->textWords != other->textWords ||
        source->programRecordCount != other->programRecordCount ||
        source->constantBytes != other->constantBytes ||
        source->kernelBytes != other->kernelBytes)
        throw std::invalid_argument(std::string(generationName(generation)) +
            " unary lacks a matching single-task c64/c512 pair");
    std::vector<std::uint32_t> text(source->text,
                                    source->text + source->textWords);
    std::size_t patched = 0;
    for (std::size_t index = 0; index != text.size(); ++index) {
        if (source->text[index] == other->text[index] || index == 5)
            continue;
        if (source->text[index] == wide.channels &&
            other->text[index] == narrow.channels)
            text[index] = shape.channels;
        else if ((source->text[index] & ~0x3fu) == wide.channels * 16 &&
                 (other->text[index] & ~0x3fu) == narrow.channels * 16 &&
                 (source->text[index] & 0x3fu) == (other->text[index] & 0x3fu))
            text[index] = shape.channels * 16 | (source->text[index] & 0x3fu);
        else
            throw std::logic_error(
                "unary stream drifted from its decoded shape fields");
        ++patched;
    }
    if (!patched || text.size() <= 5)
        throw std::logic_error("unary stream carries no shape fields");
    text[5] = unaryDescriptorWord(generation, shape.channels);
    Program program = streamProgram(text.data(), text.size(), source->taskCount,
                                    source->programRecordCount, text[5]);
    program.constants = runBytes(source->constants, source->constantRuns,
                                 source->constantBytes);
    program.kernelTable = runBytes(source->kernel, source->kernelRuns,
                                   source->kernelBytes);
    program.inputs = {elementwiseTensor(5, shape)};
    program.output = elementwiseTensor(4, shape);
    return program;
}

std::uint32_t loadLE32(const std::vector<std::uint8_t> &bytes, std::size_t offset) {
    std::uint32_t value = 0;
    for (std::size_t index = 0; index != 4; ++index)
        value |= static_cast<std::uint32_t>(bytes[offset + index]) << (index * 8);
    return value;
}

void storeLE32(std::vector<std::uint8_t> &bytes, std::size_t offset,
               std::uint32_t value) {
    for (std::size_t index = 0; index != 4; ++index)
        bytes[offset + index] = static_cast<std::uint8_t>(value >> (index * 8));
}

/// Byte offset of one 32-bit register word inside one H14 task image: eight
/// header words, one extra word when header[7] bit 1 is set, then register
/// records. A dense record (bit 31 clear) holds a base word index in bits
/// 0:14 and a word count minus one in bits 15:20. A scatter record (bit 31
/// set) holds the same base and a 16-bit following-word mask in bits 15:30;
/// its payload is the base word followed by every masked word, ascending.
bool findH14RegisterOffset(const std::vector<std::uint8_t> &stream,
                           std::size_t offset, std::size_t bytes,
                           std::uint32_t address, std::size_t &foundOffset) {
    if (offset + 32 > stream.size() || bytes < 32 || offset + bytes > stream.size())
        throw std::invalid_argument("h14.chain-unrepresentable-edge: task image is truncated");
    if (address % sizeof(std::uint32_t))
        throw std::invalid_argument("h14.chain-unrepresentable-edge: register address is not word-aligned");
    const std::size_t extra =
        (loadLE32(stream, offset + 28) & 3) == 3 ? sizeof(std::uint32_t) : 0;
    std::size_t cursor = offset + 32 + extra;
    const std::size_t end = offset + bytes;
    while (cursor + sizeof(std::uint32_t) <= end) {
        const auto header = loadLE32(stream, cursor);
        const auto base = header & 0x7fff;
        if (header & 0x80000000u) {
            const auto mask = static_cast<std::uint16_t>((header >> 15) & 0xffff);
            if (address == base * sizeof(std::uint32_t)) {
                foundOffset = cursor + sizeof(std::uint32_t);
                return true;
            }
            if (address > base * sizeof(std::uint32_t)) {
                const auto bit = address / sizeof(std::uint32_t) - base - 1;
                if (bit < 16 && (mask >> bit) & 1) {
                    std::size_t preceding = 1;
                    for (std::size_t lower = 0; lower != bit; ++lower)
                        preceding += (mask >> lower) & 1;
                    foundOffset = cursor + sizeof(std::uint32_t) +
                                  preceding * sizeof(std::uint32_t);
                    return true;
                }
            }
            std::size_t payload = 1;
            for (std::size_t bit = 0; bit != 16; ++bit) payload += (mask >> bit) & 1;
            cursor += sizeof(std::uint32_t) + payload * sizeof(std::uint32_t);
        } else {
            const auto count = ((header >> 15) & 0x3f) + 1;
            if (address >= base * sizeof(std::uint32_t) &&
                address < (base + count) * sizeof(std::uint32_t)) {
                foundOffset = cursor + sizeof(std::uint32_t) + address -
                              base * sizeof(std::uint32_t);
                return true;
            }
            cursor += sizeof(std::uint32_t) + count * sizeof(std::uint32_t);
        }
    }
    return false;
}

std::size_t h14RegisterOffset(const std::vector<std::uint8_t> &stream,
                              std::size_t offset, std::size_t bytes,
                              std::uint32_t address) {
    std::size_t foundOffset = 0;
    if (findH14RegisterOffset(stream, offset, bytes, address, foundOffset))
        return foundOffset;
    throw std::invalid_argument(
        "h14.chain-unrepresentable-edge: task image does not carry the decoded "
        "register record");
}

bool isPositiveFiniteFp16(std::uint16_t bits) {
    return bits != 0 && (bits & 0x8000u) == 0 && (bits & 0x7c00u) != 0x7c00u;
}

/// Byte span of one task inside the stream: H14 pads every task to 16 bytes
/// and starts the stream with a zero-size prefix frame.
std::pair<std::size_t, std::size_t> h14TaskSpan(
    const std::vector<std::uint8_t> &stream, std::size_t index) {
    std::size_t offset = 0, seen = 0;
    while (offset != stream.size()) {
        const auto words = (loadLE32(stream, offset) >> 16) & 0x7ff;
        if (!words) {
            offset = std::min(offset + taskAlignment, stream.size());
            continue;
        }
        const std::size_t bytes = words * sizeof(std::uint32_t);
        if (seen == index) return {offset, bytes};
        ++seen;
        offset = std::min((offset + bytes + taskAlignment - 1) &
                              ~(taskAlignment - 1), stream.size());
    }
    throw std::invalid_argument("h14.chain-unrepresentable-edge: task index is out of range");
}

bool sameElementwiseShape(ElementwiseShape left, ElementwiseShape right) {
    return left.channels == right.channels && left.height == right.height &&
           left.width == right.width;
}

/// H14 PE L2 SRAM bank-conflict stride padding for elementwise row planes:
/// channel stride `r514 = C * l2RowBytes` picks up +32 bytes on 1024-byte
/// boundaries and +16 bytes on 512-byte odd half-boundaries, verified across
/// every decoded H14 elementwise template (including C=64/96/200/300/768/16384).
std::uint32_t peElementwiseBankPad(std::uint32_t channelBytes) {
    const std::uint32_t rem = channelBytes % 0x400u;
    if (rem == 0u) return 0x20u;
    if (rem == 0x200u) return 0x10u;
    return 0u;
}

std::uint32_t elementwiseL2RowBytes(std::uint32_t width) {
    const std::uint32_t rowBytes = (width * 2u + 15u) & ~15u;
    return rowBytes < 16u ? 16u : rowBytes;
}

/// Program descriptor unresolved word for 2D spatial H14 elementwise tasks
/// (`H == W` in `{8, 16}`): `floor((2 * C * H * 64) * 3 / 102400)`, verified
/// across all 36 decoded broadcast and 8 decoded spatial scalar templates.
std::uint32_t spatialElementwiseDescriptorWord(std::uint32_t channels,
                                               std::uint32_t height) {
    const std::uint64_t total =
        static_cast<std::uint64_t>(channels) * height * 128u;
    return static_cast<std::uint32_t>((total * 3u) / 102400u);
}

void patchH14TaskRegister(std::vector<std::uint8_t> &stream, std::size_t offset,
                          std::size_t bytes, std::uint32_t address,
                          std::uint32_t value) {
    const std::size_t regOffset =
        h14RegisterOffset(stream, offset, bytes, address);
    storeLE32(stream, regOffset, value);
}

/// Conservative single-tile PE L2 SRAM ceiling (528.5 KiB, strictly below
/// Apple's decoded 1-task high-water mark of 0x93040 on 3x224x224) and uniform
/// upper channel ceiling shared across all generic elementwise families:
///   - Broadcast binary (8x8): C <= 4224 (Scalar111/Spatial1HW) or C <= 3744 (ChannelC11) via r534 <= 0x84200
///   - Broadcast binary (16x16): C <= 1040 (Scalar111/Spatial1HW) or C <= 1024 (ChannelC11) via r534 <= 0x84200
///   - Spatial scalar (8x8): C <= 4224; (16x16): C <= 1056 via r534 <= 0x84200
///   - Channel {C, 1, 1} scalar: C <= 16384
constexpr std::uint64_t maxSingleTilePeL2Bytes = 0x84200u;
constexpr std::uint32_t maxGenericElementwiseChannels = 16384u;

enum class H14BroadcastMode : std::uint8_t {
    None,
    Scalar111,
    ChannelC11,
    Spatial1HW,
};

struct H14GenericPeL2Geometry {
    std::uint32_t r514;
    std::uint32_t r510;
    std::uint32_t task0Sram;
    std::uint32_t r534;
};

bool computeH14BroadcastL2Geometry(ElementwiseShape shape, H14BroadcastMode mode,
                                   H14GenericPeL2Geometry &out) {
    if (shape.channels > maxGenericElementwiseChannels) return false;
    const std::uint64_t l2Row = elementwiseL2RowBytes(shape.width);
    const std::uint64_t r514 = static_cast<std::uint64_t>(shape.channels) * l2Row;
    if (r514 > maxSingleTilePeL2Bytes) return false;
    const std::uint64_t r510 =
        r514 + peElementwiseBankPad(static_cast<std::uint32_t>(r514));
    const std::uint64_t task0Sram =
        mode == H14BroadcastMode::Scalar111
            ? 0x10u
            : (mode == H14BroadcastMode::ChannelC11
                   ? static_cast<std::uint64_t>(shape.channels) * 16u
                   : static_cast<std::uint64_t>(shape.height) * 32u);
    const std::uint64_t r534 = r510 * shape.height + task0Sram;
    if (r534 > maxSingleTilePeL2Bytes) return false;
    out.r514 = static_cast<std::uint32_t>(r514);
    out.r510 = static_cast<std::uint32_t>(r510);
    out.task0Sram = static_cast<std::uint32_t>(task0Sram);
    out.r534 = static_cast<std::uint32_t>(r534);
    return true;
}

bool computeH14SpatialScalarL2Geometry(ElementwiseShape shape,
                                       H14GenericPeL2Geometry &out) {
    if (shape.channels > maxGenericElementwiseChannels) return false;
    const std::uint64_t l2Row = elementwiseL2RowBytes(shape.width);
    const std::uint64_t r514 = static_cast<std::uint64_t>(shape.channels) * l2Row;
    if (r514 > maxSingleTilePeL2Bytes) return false;
    const std::uint64_t r510 =
        r514 + peElementwiseBankPad(static_cast<std::uint32_t>(r514));
    const std::uint64_t r534 = r510 * shape.height;
    if (r534 > maxSingleTilePeL2Bytes) return false;
    out.r514 = static_cast<std::uint32_t>(r514);
    out.r510 = static_cast<std::uint32_t>(r510);
    out.task0Sram = 0;
    out.r534 = static_cast<std::uint32_t>(r534);
    return true;
}

H14BroadcastMode classifyH14Broadcast(ElementwiseShape shape,
                                      ElementwiseShape operand) {
    if (sameElementwiseShape(shape, operand)) return H14BroadcastMode::None;
    if (operand.channels == 1 && operand.height == 1 && operand.width == 1)
        return H14BroadcastMode::Scalar111;
    if (operand.channels == shape.channels && operand.height == 1 &&
        operand.width == 1)
        return H14BroadcastMode::ChannelC11;
    if (operand.channels == 1 && operand.height == shape.height &&
        operand.width == shape.width)
        return H14BroadcastMode::Spatial1HW;
    return H14BroadcastMode::None;
}

const OracleTaskTemplate *genericH14BroadcastBinaryAnchor(
    Generation generation, BinaryOperation operation, ElementwiseShape shape,
    ElementwiseShape operand, H14BroadcastMode &modeOut,
    H14GenericPeL2Geometry *geomOut = nullptr) {
    modeOut = H14BroadcastMode::None;
    if (generation != Generation::H14) return nullptr;
    if (operation != BinaryOperation::Add &&
        operation != BinaryOperation::Multiply)
        return nullptr;
    if (shape.channels < 16 || shape.channels % 16) return nullptr;
    if (!((shape.height == 8 && shape.width == 8) ||
          (shape.height == 16 && shape.width == 16)))
        return nullptr;
    const auto mode = classifyH14Broadcast(shape, operand);
    if (mode == H14BroadcastMode::None) return nullptr;

    H14GenericPeL2Geometry geom{};
    if (!computeH14BroadcastL2Geometry(shape, mode, geom)) return nullptr;

    const ElementwiseShape anchorShape{64, shape.height, shape.width};
    const ElementwiseShape anchorOperand =
        mode == H14BroadcastMode::Scalar111
            ? ElementwiseShape{1, 1, 1}
            : (mode == H14BroadcastMode::ChannelC11
                   ? ElementwiseShape{64, 1, 1}
                   : ElementwiseShape{1, shape.height, shape.width});
    const auto *anchor = elementwiseTemplate(
        Generation::H14, ElementwiseKind::BinaryRuntime,
        static_cast<std::uint8_t>(operation), anchorShape, anchorOperand);
    if (!anchor || anchor->taskCount != 2) return nullptr;
    modeOut = mode;
    if (geomOut) *geomOut = geom;
    return anchor;
}

Program genericH14BroadcastBinaryProgram(const OracleTaskTemplate &anchor,
                                         H14BroadcastMode mode,
                                         const H14GenericPeL2Geometry &geom,
                                         ElementwiseShape shape,
                                         ElementwiseShape operand) {
    Program program = oracleProgram(anchor, 2);
    const auto [t0Off, t0Bytes] = h14TaskSpan(program.taskStream, 0);
    const auto [t1Off, t1Bytes] = h14TaskSpan(program.taskStream, 1);

    const std::uint32_t c = shape.channels;

    if (mode == H14BroadcastMode::ChannelC11) {
        const std::uint32_t t0Udw = unaryDescriptorWord(Generation::H14, c);
        storeLE32(program.taskStream, t0Off + 4, t0Udw);
        patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x00c, c);
        patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x010, c);
        patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x508, geom.task0Sram);
        patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x510, geom.task0Sram);
        patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x514, geom.task0Sram);
        patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x518, geom.task0Sram);
        patchH14TaskRegister(program.taskStream, t1Off, t1Bytes, 0x508, geom.task0Sram);
    }

    const std::uint32_t t1Udw =
        spatialElementwiseDescriptorWord(c, shape.height);
    storeLE32(program.taskStream, t1Off + 4, t1Udw);
    patchH14TaskRegister(program.taskStream, t1Off, t1Bytes, 0x00c, c);
    patchH14TaskRegister(program.taskStream, t1Off, t1Bytes, 0x010, c);
    patchH14TaskRegister(program.taskStream, t1Off, t1Bytes, 0x510, geom.r510);
    patchH14TaskRegister(program.taskStream, t1Off, t1Bytes, 0x514, geom.r514);
    patchH14TaskRegister(program.taskStream, t1Off, t1Bytes, 0x518, geom.r514);
    patchH14TaskRegister(program.taskStream, t1Off, t1Bytes, 0x534, geom.r534);

    program.unresolvedDescriptorWord = t1Udw;
    program.inputs = {elementwiseTensor(5, shape), elementwiseTensor(6, operand)};
    program.output = elementwiseTensor(4, shape);
    return program;
}

const OracleTaskTemplate *genericH14SpatialBinaryScalarAnchor(
    Generation generation, BinaryOperation operation, ElementwiseShape shape,
    ElementwiseShape operand, H14GenericPeL2Geometry *geomOut = nullptr) {
    if (generation != Generation::H14) return nullptr;
    if (operation != BinaryOperation::Add &&
        operation != BinaryOperation::Multiply)
        return nullptr;
    if (!sameElementwiseShape(shape, operand)) return nullptr;
    if (shape.channels < 16 || shape.channels % 16) return nullptr;
    if (!((shape.height == 8 && shape.width == 8) ||
          (shape.height == 16 && shape.width == 16)))
        return nullptr;

    H14GenericPeL2Geometry geom{};
    if (!computeH14SpatialScalarL2Geometry(shape, geom)) return nullptr;

    const ElementwiseShape anchorShape{64, shape.height, shape.width};
    const auto *anchor = elementwiseTemplate(
        Generation::H14, ElementwiseKind::BinaryScalar,
        static_cast<std::uint8_t>(operation), anchorShape, anchorShape);
    if (!anchor || anchor->taskCount != 1) return nullptr;
    if (geomOut) *geomOut = geom;
    return anchor;
}

Program genericH14SpatialBinaryScalarProgram(const OracleTaskTemplate &anchor,
                                             const H14GenericPeL2Geometry &geom,
                                             ElementwiseShape shape) {
    Program program = oracleProgram(anchor, 1);
    const auto [t0Off, t0Bytes] = h14TaskSpan(program.taskStream, 0);

    const std::uint32_t c = shape.channels;
    const std::uint32_t udw = spatialElementwiseDescriptorWord(c, shape.height);

    storeLE32(program.taskStream, t0Off + 4, udw);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x00c, c);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x010, c);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x510, geom.r510);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x514, geom.r514);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x518, geom.r514);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x534, geom.r534);

    program.unresolvedDescriptorWord = udw;
    program.inputs = {elementwiseTensor(5, shape)};
    program.output = elementwiseTensor(4, shape);
    return program;
}

const OracleTaskTemplate *genericH14ChannelBinaryScalarAnchor(
    Generation generation, BinaryOperation operation, ElementwiseShape shape,
    ElementwiseShape operand) {
    if (generation != Generation::H14) return nullptr;
    if (operation == BinaryOperation::RealDivide) return nullptr;
    if (!sameElementwiseShape(shape, operand)) return nullptr;
    if (shape.height != 1 || shape.width != 1) return nullptr;
    if (shape.channels < 16 || shape.channels % 16 ||
        shape.channels > maxGenericElementwiseChannels)
        return nullptr;

    const ElementwiseShape anchorShape{512, 1, 1};
    const auto *anchor = elementwiseTemplate(
        Generation::H14, ElementwiseKind::BinaryScalar,
        static_cast<std::uint8_t>(operation), anchorShape, anchorShape);
    return (anchor && anchor->taskCount == 1) ? anchor : nullptr;
}

Program genericH14ChannelBinaryScalarProgram(const OracleTaskTemplate &anchor,
                                             BinaryOperation operation,
                                             ElementwiseShape shape) {
    Program program = oracleProgram(anchor, 1);
    const auto [t0Off, t0Bytes] = h14TaskSpan(program.taskStream, 0);

    const std::uint32_t c = shape.channels;
    const std::uint32_t r514 = c * 16u;
    const bool usesPeBankPad = operation == BinaryOperation::Add ||
                               operation == BinaryOperation::Multiply ||
                               operation == BinaryOperation::Subtract;
    const std::uint32_t r510 =
        r514 + (usesPeBankPad ? peElementwiseBankPad(r514) : 0u);
    const std::uint32_t udw = unaryDescriptorWord(Generation::H14, c);

    storeLE32(program.taskStream, t0Off + 4, udw);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x00c, c);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x010, c);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x510, r510);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x514, r514);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x518, r514);
    patchH14TaskRegister(program.taskStream, t0Off, t0Bytes, 0x534, r510);

    program.unresolvedDescriptorWord = udw;
    program.inputs = {elementwiseTensor(5, shape)};
    program.output = elementwiseTensor(4, shape);
    return program;
}

void appendLE(std::vector<std::uint8_t> &bytes, std::uint64_t value,
              std::size_t width) {
    for (std::size_t index = 0; index != width; ++index)
        bytes.push_back(static_cast<std::uint8_t>(value >> (index * 8)));
}

std::uint64_t checkedAdd(std::uint64_t left, std::uint64_t right,
                         const char *what) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left)
        throw std::invalid_argument(what);
    return left + right;
}

std::uint64_t checkedMultiply(std::uint64_t left, std::uint64_t right,
                              const char *what) {
    if (left && right > std::numeric_limits<std::uint64_t>::max() / left)
        throw std::invalid_argument(what);
    return left * right;
}

std::uint32_t tileCount(std::uint64_t bytes, const char *what) {
    if (!bytes) throw std::invalid_argument(what);
    const auto tiles = checkedAdd(bytes, tileBytes - 1, what) / tileBytes;
    if (tiles > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument(what);
    return static_cast<std::uint32_t>(tiles);
}

void validateTensor(const TensorLayout &tensor, const char *kind) {
    const auto &nchw = tensor.nchw;
    if (!nchw[0] || !nchw[1] || !nchw[2] || !nchw[3] || !nchw[4] || !nchw[5])
        throw std::invalid_argument("tensor layout has a zero dimension or stride");
    if ((nchw[5] % 2) || (nchw[4] % nchw[5]) || nchw[5] / 2 < nchw[3])
        throw std::invalid_argument("unsupported tensor tiling layout");
    const auto minimumPlane = checkedMultiply(nchw[2], nchw[5],
                                              "tensor row span overflows");
    if (nchw[4] < minimumPlane)
        throw std::invalid_argument("unsupported tensor plane stride");
    const auto physicalSpan = checkedMultiply(
        checkedMultiply(nchw[0], nchw[1], "tensor channel span overflows"),
        nchw[4], "tensor physical span overflows");
    if (tensor.allocationBytes < physicalSpan)
        throw std::invalid_argument(kind);
}

struct H14MatvecL2Config {
    std::uint32_t l2Row;
    std::uint32_t task0Config1c;
    std::uint32_t task0Config28;
    std::uint32_t task0Config38;
};

bool h14MatvecL2Config(std::uint32_t rows, H14MatvecL2Config &config) {
    if (!rows || rows > 128) return false;
    if (rows <= 8) {
        config = {0x10u, 0u, 0x00014001u, 0x10230301u};
    } else if (rows <= 16) {
        config = {0x30u, 0u, 0x00014001u, 0x10230301u};
    } else if (rows <= 32) {
        config = {0x50u, 1u, 0x00024001u, 0x30230301u};
    } else if (rows <= 64) {
        config = {0x90u, 2u, 0x00044001u, 0x30220201u};
    } else {
        // Hardware reset default of 0x0001c is 3 (never emitted in Apple's
        // scatter records across the H14 corpus; M=128 omits it).
        config = {0x110u, 3u, 0x00084001u, 0x30210101u};
    }
    return true;
}

bool h14MatvecGroupLog2(std::uint32_t columns, std::uint32_t &groupLog2) {
    if (columns == 32) {
        groupLog2 = 1u;
        return true;
    }
    if (columns == 64) {
        groupLog2 = 2u;
        return true;
    }
    if (columns == 128) {
        groupLog2 = 3u;
        return true;
    }
    if (columns >= 256 && columns <= 8192 && columns % 256 == 0) {
        groupLog2 = 4u;
        return true;
    }
    return false;
}

bool genericMatvecShape(Generation generation, MatvecShape shape) {
    if (generation != Generation::H14) return false;
    H14MatvecL2Config config{};
    std::uint32_t groupLog2 = 0;
    if (!h14MatvecL2Config(shape.rows, config) ||
        !h14MatvecGroupLog2(shape.columns, groupLog2))
        return false;
    if (shape.reduction < 128 || shape.reduction > 8192 ||
        shape.reduction % 16 != 0)
        return false;
    const std::uint64_t l2Bytes =
        static_cast<std::uint64_t>(shape.reduction) * config.l2Row;
    if (l2Bytes > 0x110000ull) return false;
    const std::uint64_t totalProducts =
        static_cast<std::uint64_t>(shape.reduction) * shape.columns;
    if (totalProducts % 512ull != 0) return false;
    const std::uint64_t planeBytes = totalProducts / 8ull;
    if (!planeBytes || planeBytes * 15ull > std::numeric_limits<std::uint32_t>::max())
        return false;
    const MatvecShape baseShape{shape.rows == 1 ? 1u : 2u, 256u, 256u};
    return matvecTemplate(generation, baseShape) != nullptr;
}

Program genericMatvecProgram(Generation generation, MatvecShape shape) {
    H14MatvecL2Config config{};
    std::uint32_t groupLog2 = 0;
    if (!genericMatvecShape(generation, shape) ||
        !h14MatvecL2Config(shape.rows, config) ||
        !h14MatvecGroupLog2(shape.columns, groupLog2))
        throw std::invalid_argument(std::string(generationName(generation)) +
            " matmul geometry is outside the decoded parity envelope");
    const MatvecShape baseShape{shape.rows == 1 ? 1u : 2u, 256u, 256u};
    const auto *source = matvecTemplate(generation, baseShape);
    if (!source || source->taskCount != 2)
        throw std::logic_error("H14 matvec base template is unavailable");

    const std::uint64_t rows = shape.rows;
    const std::uint64_t reduction = shape.reduction;
    const std::uint64_t columns = shape.columns;
    const std::uint64_t l2Bytes = reduction * config.l2Row;
    const std::uint32_t l2Pages =
        static_cast<std::uint32_t>(l2Bytes / 0x10000ull) + 1u;
    const std::uint32_t l2PageMask = (1u << l2Pages) - 1u;
    // Task 0 hdr[1] is the L2-load bandwidth cycle hint (exact across all 38
    // templates and 54 held-out oracles). Task 1 hdr[1] uses Apple's empirical
    // 256000 divisor, which reproduces all 38 decoded templates exactly and all
    // 54 held-out oracles within +/-1.
    const std::uint32_t task0Cycles =
        static_cast<std::uint32_t>((rows * reduction * 15ull) / 262144ull);
    const std::uint32_t task1Cycles =
        static_cast<std::uint32_t>(((reduction + rows) * columns * 15ull) /
                                   256000ull);
    const std::uint64_t planeBytes = (reduction * columns) / 8ull;

    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount, task1Cycles);
    auto patch = [&](const std::pair<std::size_t, std::size_t> &span,
                     std::uint32_t address, std::uint32_t value) {
        const auto offset = h14RegisterOffset(program.taskStream, span.first,
                                              span.second, address);
        storeLE32(program.taskStream, offset, value);
    };

    const auto task0 = h14TaskSpan(program.taskStream, 0);
    storeLE32(program.taskStream, task0.first + 4, task0Cycles);
    storeLE32(program.taskStream, task0.first + 24, l2PageMask);
    patch(task0, 0x00000u, 0x10000u | shape.reduction);
    patch(task0, 0x0000cu, shape.rows);
    patch(task0, 0x00010u, shape.rows);
    patch(task0, 0x00014u, 0x10000u | shape.reduction);
    patch(task0, 0x0001cu, config.task0Config1c);
    patch(task0, 0x00028u, config.task0Config28);
    patch(task0, 0x00038u, config.task0Config38);
    patch(task0, 0x00508u, static_cast<std::uint32_t>(l2Bytes));
    patch(task0, 0x00510u, shape.rows * 0x100u);
    patch(task0, 0x00514u, shape.rows * 0x100u);
    patch(task0, 0x00518u, shape.rows * 0x100u);
    patch(task0, 0x00538u, config.l2Row);
    if (shape.rows > 1) patch(task0, 0x0111cu, shape.reduction * 2u);

    const auto task1 = h14TaskSpan(program.taskStream, 1);
    storeLE32(program.taskStream, task1.first + 4, task1Cycles);
    patch(task1, 0x00000u, 0x10000u | shape.rows);
    patch(task1, 0x0000cu, shape.reduction);
    patch(task1, 0x00010u, shape.columns);
    patch(task1, 0x00014u, 0x10000u | shape.rows);
    patch(task1, 0x0001cu, groupLog2);
    // For rows > 64 (l2Row == 0x110) Apple always emits 0x10200001u regardless
    // of weight size; setting bit 2 (0x10200005u) on rows > 64 hangs M2
    // (t8112) ANE hardware even when reduction * columns < 1 Mi elements.
    patch(task1, 0x00038u,
          (rows > 64 || reduction * columns >= 1024ull * 1024ull)
              ? 0x10200001u
              : 0x10200005u);
    patch(task1, 0x0050cu, config.l2Row);
    patch(task1, 0x00534u, static_cast<std::uint32_t>(l2Bytes));
    if (shape.rows > 1) patch(task1, 0x01514u, shape.columns * 2u);
    for (std::uint32_t plane = 0; plane != 16; ++plane) {
        if (plane != 0)
            patch(task1, 0x0195cu + (plane - 1u) * 4u,
                  static_cast<std::uint32_t>(plane * planeBytes));
        patch(task1, 0x01998u + plane * 4u,
              static_cast<std::uint32_t>(planeBytes));
    }
    return program;
}

constexpr std::size_t headerBytes = 0x1000;
constexpr std::size_t headerFieldsBytes = 0x6a8;
constexpr std::size_t channelCount = 32;
constexpr std::size_t tensorFields = 6;

constexpr std::uint64_t maxSingleTileSpatialElementwiseL2Bytes = 0x80a00ull;

std::uint32_t spatialElementwiseL2RowBytes(std::uint32_t width) {
    const std::uint32_t row = (width * 2u + 15u) & ~15u;
    return row < 16u ? 16u : row;
}

std::uint32_t spatialElementwiseInRowBytes(std::uint32_t width) {
    return (width * 2u + 63u) & ~63u;
}

/// H14 PE L2 SRAM bank-conflict stride padding: strides aligned to 1024 bytes
/// take +32 bytes and odd 512-byte half-boundaries take +16 bytes, matching
/// all decoded H14 spatial elementwise templates.
std::uint32_t spatialElementwiseBankPad(std::uint32_t strideBytes) {
    if (strideBytes == 0u) return 0u;
    const std::uint32_t rem = strideBytes % 0x400u;
    if (rem == 0u) return 0x20u;
    if (rem == 0x200u) return 0x10u;
    return 0u;
}

std::uint32_t spatialElementwiseLog2(std::uint32_t value) {
    std::uint32_t shift = 0;
    while ((std::uint32_t(1) << shift) < value) ++shift;
    return shift;
}

void setSpatialElementwiseRegister(std::vector<std::uint8_t> &stream,
                                   std::size_t taskOffset,
                                   std::size_t taskBytes,
                                   std::uint32_t address,
                                   std::uint32_t value) {
    const auto offset =
        h14RegisterOffset(stream, taskOffset, taskBytes, address);
    storeLE32(stream, offset, value);
}

bool isGenericSpatialBinaryOp(BinaryOperation operation) {
    switch (operation) {
        case BinaryOperation::Add:
        case BinaryOperation::Multiply:
        case BinaryOperation::Maximum:
        case BinaryOperation::Minimum:
        case BinaryOperation::Subtract:
            return true;
        case BinaryOperation::RealDivide:
            return false;
    }
    return false;
}

bool isGenericSpatialLutUnaryOp(UnaryOperation operation) {
    switch (operation) {
        case UnaryOperation::Exponential:
        case UnaryOperation::Gelu:
        case UnaryOperation::LeakyRelu:
        case UnaryOperation::Sigmoid:
        case UnaryOperation::Silu:
        case UnaryOperation::Tanh:
        case UnaryOperation::GeluSigmoidApproximation:
        case UnaryOperation::GeluTanhApproximation:
        case UnaryOperation::Elu:
            return true;
        case UnaryOperation::Absolute:
        case UnaryOperation::Relu:
        case UnaryOperation::ReciprocalSquareRoot:
        case UnaryOperation::SquareRoot:
        case UnaryOperation::Softplus:
            return false;
    }
    return false;
}

const OracleTaskTemplate *genericSpatialBinaryAnchor(Generation generation,
                                                     BinaryOperation operation,
                                                     ElementwiseShape shape,
                                                     ElementwiseShape operand,
                                                     bool scalarConstant) {
    if (generation != Generation::H14 || scalarConstant ||
        !isGenericSpatialBinaryOp(operation) || !sameShape(shape, operand))
        return nullptr;
    const std::uint32_t c = shape.channels;
    const std::uint32_t h = shape.height;
    const std::uint32_t w = shape.width;
    if (c < 16u || c > 16384u || (c % 16u) != 0u) return nullptr;
    if (h != 4u && h != 8u && h != 16u) return nullptr;
    // The spatial BinaryRuntime anchor uses 0x0030 low nibble 4 (16-element PE
    // output row chunking). Live M2 execution confirms W in 1..16 while W > 16
    // spills columns 16..W-1 into the next output row.
    if (w < 1u || w > 16u) return nullptr;
    const std::uint64_t l2Row = spatialElementwiseL2RowBytes(w);
    const std::uint64_t r514 = static_cast<std::uint64_t>(c) * l2Row;
    if (r514 > maxSingleTileSpatialElementwiseL2Bytes) return nullptr;
    const std::uint64_t r510 =
        r514 + spatialElementwiseBankPad(static_cast<std::uint32_t>(r514));
    const std::uint64_t r51c = r510 * h;
    const std::uint64_t r534 = r51c * 2u;
    if (r534 > maxSingleTileSpatialElementwiseL2Bytes) return nullptr;
    const ElementwiseShape anchorShape{64, 8, 8};
    const auto *anchor = elementwiseTemplate(
        Generation::H14, ElementwiseKind::BinaryRuntime,
        static_cast<std::uint8_t>(operation), anchorShape, anchorShape);
    return (anchor && anchor->taskCount == 1u) ? anchor : nullptr;
}

Program genericSpatialBinaryProgram(const OracleTaskTemplate &anchor,
                                    ElementwiseShape shape) {
    const std::uint32_t c = shape.channels;
    const std::uint32_t h = shape.height;
    const std::uint32_t w = shape.width;
    const std::uint32_t l2Row = spatialElementwiseL2RowBytes(w);
    const std::uint32_t inRow = spatialElementwiseInRowBytes(w);
    const std::uint32_t plane = h * inRow;
    const std::uint64_t surfaceBytes =
        static_cast<std::uint64_t>(c) * plane;
    const std::uint32_t r514 = c * l2Row;
    const std::uint32_t r510 = r514 + spatialElementwiseBankPad(r514);
    const std::uint32_t r51c = r510 * h;
    const std::uint32_t r534 = r51c * 2u;
    const std::uint32_t hw = (h << 16) | w;
    const std::uint32_t r30 = (spatialElementwiseLog2(h) << 4) | 4u;
    const std::uint32_t udw =
        static_cast<std::uint32_t>((surfaceBytes * 3ull * 3ull) / 102400ull);

    Program program = oracleProgram(anchor, 2);
    program.inputs = {elementwiseTensor(5, shape), elementwiseTensor(6, shape)};
    program.output = elementwiseTensor(4, shape);
    const auto span = h14TaskSpan(program.taskStream, 0);
    storeLE32(program.taskStream, span.first + sizeof(std::uint32_t), udw);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0000u, hw);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x000cu, c);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0010u, c);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0014u, hw);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x002cu, h);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0030u, r30);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x050cu, l2Row);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0510u, r510);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0514u, r514);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0518u, r514);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x051cu, r51c);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0520u, l2Row);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0524u, r510);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0528u, r514);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x052cu, r514);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0534u, r534);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x1118u, inRow);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x111cu, plane);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x1130u, inRow);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x1134u, plane);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x1510u, inRow);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x1514u, plane);
    program.unresolvedDescriptorWord = udw;
    return program;
}

const OracleTaskTemplate *genericSpatialUnaryAnchor(Generation generation,
                                                    UnaryOperation operation,
                                                    ElementwiseShape shape) {
    if (generation != Generation::H14 || !isGenericSpatialLutUnaryOp(operation))
        return nullptr;
    const std::uint32_t c = shape.channels;
    const std::uint32_t h = shape.height;
    const std::uint32_t w = shape.width;
    if (c < 16u || c > 16384u || (c % 16u) != 0u) return nullptr;
    if (h != w || (h != 8u && h != 16u && h != 32u)) return nullptr;
    const std::uint64_t l2Row = spatialElementwiseL2RowBytes(w);
    const std::uint64_t r514 = static_cast<std::uint64_t>(c) * l2Row;
    if (r514 == 0u || (r514 % 0x400ull) != 0u ||
        r514 > maxSingleTileSpatialElementwiseL2Bytes)
        return nullptr;
    const std::uint64_t r510 = r514 + l2Row + 0x10ull;
    const std::uint64_t r534 = r510 * h;
    if (r534 > maxSingleTileSpatialElementwiseL2Bytes) return nullptr;
    if (unaryLutTable(operation).size() != 128u) return nullptr;
    const ElementwiseShape anchorShape{64, 8, 8};
    const auto *anchor = elementwiseTemplate(
        Generation::H14, ElementwiseKind::Unary,
        static_cast<std::uint8_t>(UnaryOperation::Gelu), anchorShape,
        anchorShape);
    return (anchor && anchor->taskCount == 1u) ? anchor : nullptr;
}

Program genericSpatialUnaryProgram(const OracleTaskTemplate &anchor,
                                   UnaryOperation operation,
                                   ElementwiseShape shape) {
    const std::uint32_t c = shape.channels;
    const std::uint32_t h = shape.height;
    const std::uint32_t w = shape.width;
    const std::uint32_t l2Row = spatialElementwiseL2RowBytes(w);
    const std::uint32_t inRow = spatialElementwiseInRowBytes(w);
    const std::uint32_t plane = h * inRow;
    const std::uint64_t surfaceBytes =
        static_cast<std::uint64_t>(c) * plane;
    const std::uint32_t r514 = c * l2Row;
    const std::uint32_t r510 = r514 + l2Row + 0x10u;
    const std::uint32_t r534 = r510 * h;
    const std::uint32_t hw = (h << 16) | w;
    const std::uint32_t r38 =
        0x00200001u | ((7u - spatialElementwiseLog2(w)) << 16);
    const std::uint32_t udw = static_cast<std::uint32_t>(
        ((surfaceBytes * 2ull + 128ull) * 3ull) / 102400ull);

    Program program = oracleProgram(anchor, 1);
    program.inputs = {elementwiseTensor(5, shape)};
    program.output = elementwiseTensor(4, shape);
    program.constants = unaryLutTable(operation);
    const auto span = h14TaskSpan(program.taskStream, 0);
    storeLE32(program.taskStream, span.first + sizeof(std::uint32_t), udw);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0000u, hw);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x000cu, c);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0010u, c);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0014u, hw);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x002cu, h);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0038u, r38);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x050cu, l2Row);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0510u, r510);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0514u, r514);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0518u, r514);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x0534u, r534);
    setSpatialElementwiseRegister(
        program.taskStream, span.first, span.second, 0x0d10u,
        operation == UnaryOperation::Exponential ? 0x00003dc5u : 0x00003c00u);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x1118u, inRow);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x111cu, plane);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x1510u, inRow);
    setSpatialElementwiseRegister(program.taskStream, span.first, span.second,
                                  0x1514u, plane);
    program.unresolvedDescriptorWord = udw;
    return program;
}

} // namespace

std::vector<std::size_t> taskSizes(const std::vector<std::uint8_t> &stream) {
    if (stream.empty() || stream.size() % sizeof(std::uint32_t))
        throw std::invalid_argument("H14 task stream must be nonempty and word-aligned");
    std::vector<std::size_t> sizes;
    std::size_t offset = 0;
    while (offset != stream.size()) {
        if (stream.size() - offset < sizeof(std::uint32_t))
            throw std::invalid_argument("H14 task stream ends inside a task header");
        const auto words = (loadLE32(stream, offset) >> 16) & 0x7ff;
        if (!words) {
            // A zero-size frame consumes one 16-byte slot, as Apple's prefix does.
            const auto next = std::min(offset + taskAlignment, stream.size());
            for (std::size_t index = offset; index != next; ++index)
                if (stream[index])
                    throw std::invalid_argument("H14 zero-size task frame is nonzero");
            offset = next;
            continue;
        }
        if (words < taskHeaderWords)
            throw std::invalid_argument("H14 task declares fewer words than its header");
        const std::size_t bytes = words * sizeof(std::uint32_t);
        if (bytes > stream.size() - offset)
            throw std::invalid_argument("H14 task extends beyond its task stream");
        sizes.push_back(bytes);
        const auto next = std::min((offset + bytes + taskAlignment - 1) &
                                       ~(taskAlignment - 1), stream.size());
        for (std::size_t index = offset + bytes; index != next; ++index)
            if (stream[index])
                throw std::invalid_argument("H14 task alignment padding is nonzero");
        offset = next;
    }
    if (sizes.empty())
        throw std::invalid_argument("H14 task stream carries no tasks");
    return sizes;
}

bool h14AffineScalarOp(Generation generation, BinaryOperation operation) {
    return generation == Generation::H14 &&
           (operation == BinaryOperation::Add ||
            operation == BinaryOperation::Multiply ||
            operation == BinaryOperation::Subtract);
}

bool supportsScalarBits(Generation generation, BinaryOperation operation,
                        std::uint16_t scalarBits) {
    if ((scalarBits & 0x7c00u) == 0x7c00u) return false;
    return scalarBits == 0x3800u || h14AffineScalarOp(generation, operation);
}

namespace {

/// Generic H14 binary runtime elementwise covers every {c, 1, 1} surface
/// (16 <= c <= 16384, c % 4 == 0) for add, mul, maximum, minimum, and sub by
/// interpolating from the decoded c=512 1-task template. Reproduces all 56
/// decoded H14 BinaryRuntime {c, 1, 1} templates (64..16384, including 96,
/// 200, and 300) bit-exactly; the three-regime L2 bank-padding rule depends
/// solely on c % 64 (c%64==0, c%64==32, c%32!=0) and is verified across all
/// seven c%32!=0 residues on live M2 hardware.
bool genericBinaryShape(Generation generation, BinaryOperation operation,
                        ElementwiseShape shape, ElementwiseShape operand,
                        bool scalarConstant) {
    if (generation != Generation::H14 || scalarConstant) return false;
    if (!sameShape(shape, operand) || shape.height != 1 || shape.width != 1)
        return false;
    const std::uint32_t channels = shape.channels;
    if (channels < 16 || channels > 16384 || (channels % 4) != 0) return false;
    switch (operation) {
        case BinaryOperation::Add:
        case BinaryOperation::Multiply:
        case BinaryOperation::Maximum:
        case BinaryOperation::Minimum:
        case BinaryOperation::Subtract:
            break;
        case BinaryOperation::RealDivide:
            return false;
    }
    const ElementwiseShape base{512, 1, 1};
    const auto *source = elementwiseTemplate(
        generation, ElementwiseKind::BinaryRuntime,
        static_cast<std::uint8_t>(operation), base, base);
    return source != nullptr && source->taskCount == 1;
}

Program genericBinaryProgram(Generation generation, BinaryOperation operation,
                             ElementwiseShape shape) {
    const ElementwiseShape base{512, 1, 1};
    const auto *source = elementwiseTemplate(
        generation, ElementwiseKind::BinaryRuntime,
        static_cast<std::uint8_t>(operation), base, base);
    if (!source || source->taskCount != 1)
        throw std::invalid_argument(
            "H14 binary operation lacks the decoded c512 base template");
    const std::uint32_t c = shape.channels;
    const std::uint32_t udw = (c * 145u) / 16384u;
    std::uint32_t pad0 = 0, pad1 = 0, pad2 = 0, padOut = 0;
    if ((c % 64u) == 0) {
        pad0 = 0x20u;
        pad1 = 0x40u;
        pad2 = 0x20u;
        padOut = 0x60u;
    } else if ((c % 32u) == 0) {
        pad0 = 0x10u;
        pad1 = 0x10u;
        pad2 = 0x10u;
        padOut = 0x20u;
    }
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount, udw);
    const auto span = h14TaskSpan(program.taskStream, 0);
    storeLE32(program.taskStream, span.first + sizeof(std::uint32_t), udw);
    auto patchReg = [&](std::uint32_t address, std::uint32_t value) {
        const auto offset = h14RegisterOffset(program.taskStream, span.first,
                                              span.second, address);
        storeLE32(program.taskStream, offset, value);
    };
    const std::uint32_t units = c * 16u;
    patchReg(0x00c, c);
    patchReg(0x010, c);
    patchReg(0x510, units + pad0);
    patchReg(0x514, units);
    patchReg(0x518, units);
    patchReg(0x51c, units + pad1);
    patchReg(0x524, units + pad2);
    patchReg(0x528, units);
    patchReg(0x52c, units);
    patchReg(0x534, units * 2u + padOut);
    program.constants = runBytes(source->constants, source->constantRuns,
                                 source->constantBytes);
    program.kernelTable = runBytes(source->kernel, source->kernelRuns,
                                   source->kernelBytes);
    program.inputs = {elementwiseTensor(5, shape), elementwiseTensor(6, shape)};
    program.output = elementwiseTensor(4, shape);
    return program;
}

}  // namespace
bool supportsElementwise(Generation generation, BinaryOperation operation,
                         ElementwiseShape shape, ElementwiseShape operand,
                         bool scalarConstant, std::uint16_t scalarBits) {
    if (scalarConstant && !supportsScalarBits(generation, operation, scalarBits))
        return false;
    const auto kind = scalarConstant ? ElementwiseKind::BinaryScalar
                                     : ElementwiseKind::BinaryRuntime;
    if (elementwiseTemplate(generation, kind,
                            static_cast<std::uint8_t>(operation), shape,
                            operand))
        return true;
    if (scalarConstant) {
        return genericH14SpatialBinaryScalarAnchor(generation, operation, shape,
                                                   operand) != nullptr ||
               genericH14ChannelBinaryScalarAnchor(generation, operation, shape,
                                                   operand) != nullptr;
    }
    if (genericBinaryShape(generation, operation, shape, operand, false) ||
        genericSpatialBinaryAnchor(generation, operation, shape, operand,
                                   false) != nullptr)
        return true;
    H14BroadcastMode mode = H14BroadcastMode::None;
    return genericH14BroadcastBinaryAnchor(generation, operation, shape, operand,
                                           mode) != nullptr;
}

bool supportsElementwise(Generation generation, UnaryOperation operation,
                         ElementwiseShape shape) {
    if (elementwiseTemplate(generation, ElementwiseKind::Unary,
                            static_cast<std::uint8_t>(operation), shape, shape))
        return true;
    if (genericUnaryShape(generation, operation, shape))
        return true;
    return genericSpatialUnaryAnchor(generation, operation, shape) != nullptr;
}

Program encodeElementwise(Generation generation, BinaryOperation operation,
                          ElementwiseShape shape, ElementwiseShape operand,
                          bool scalarConstant, std::uint16_t scalarBits) {
    if (scalarConstant && !supportsScalarBits(generation, operation, scalarBits))
        throw std::invalid_argument(std::string(generationName(generation)) +
            " scalar operation requires a supported finite fp16 operand");
    const auto kind = scalarConstant ? ElementwiseKind::BinaryScalar
                                     : ElementwiseKind::BinaryRuntime;
    Program program;
    if (const auto *source = elementwiseTemplate(
            generation, kind, static_cast<std::uint8_t>(operation), shape,
            operand)) {
        program = oracleProgram(*source, scalarConstant ? 1 : 2);
    } else if (scalarConstant) {
        H14GenericPeL2Geometry geom{};
        if (const auto *anchor = genericH14SpatialBinaryScalarAnchor(
                generation, operation, shape, operand, &geom)) {
            program = genericH14SpatialBinaryScalarProgram(*anchor, geom, shape);
        } else if (const auto *anchor = genericH14ChannelBinaryScalarAnchor(
                       generation, operation, shape, operand)) {
            program = genericH14ChannelBinaryScalarProgram(*anchor, operation,
                                                           shape);
        } else {
            throw std::invalid_argument(std::string(generationName(generation)) +
                " binary operation is outside the decoded parity envelope");
        }
    } else if (genericBinaryShape(generation, operation, shape, operand,
                                  false)) {
        return genericBinaryProgram(generation, operation, shape);
    } else if (const auto *anchor = genericSpatialBinaryAnchor(
                   generation, operation, shape, operand, false)) {
        return genericSpatialBinaryProgram(*anchor, shape);
    } else {
        H14BroadcastMode mode = H14BroadcastMode::None;
        H14GenericPeL2Geometry geom{};
        if (const auto *anchor = genericH14BroadcastBinaryAnchor(
                generation, operation, shape, operand, mode, &geom)) {
            program = genericH14BroadcastBinaryProgram(*anchor, mode, geom,
                                                       shape, operand);
        } else {
            throw std::invalid_argument(std::string(generationName(generation)) +
                " binary operation is outside the decoded parity envelope");
        }
    }
    if (scalarConstant && scalarBits != 0x3800u) {
        if (program.taskCount != 1)
            throw std::logic_error(
                "H14 affine scalar template must carry exactly one task");
        const auto span = h14TaskSpan(program.taskStream, 0);
        const auto wordOffset = h14RegisterOffset(
            program.taskStream, span.first, span.second, 0x904u);
        const auto current = loadLE32(program.taskStream, wordOffset);
        std::uint32_t expected = 0;
        std::uint32_t patched = 0;
        switch (operation) {
        case BinaryOperation::Add:
            expected = 0x3c003800u;
            patched = (0x3c00u << 16) | static_cast<std::uint32_t>(scalarBits);
            break;
        case BinaryOperation::Multiply:
            expected = 0x38000000u;
            patched = static_cast<std::uint32_t>(scalarBits) << 16;
            break;
        case BinaryOperation::Subtract:
            expected = 0x3c00b800u;
            patched = (0x3c00u << 16) |
                      static_cast<std::uint32_t>(scalarBits ^ 0x8000u);
            break;
        default:
            throw std::logic_error(
                "H14 scalar patching invoked for non-affine operation");
        }
        if (current != expected)
            throw std::logic_error(
                "H14 affine scalar register 0x904 differs from decoded 0.5 template");
        storeLE32(program.taskStream, wordOffset, patched);
    }
    return program;
}

Program encodeElementwise(Generation generation, UnaryOperation operation,
                          ElementwiseShape shape) {
    const auto *source = elementwiseTemplate(
        generation, ElementwiseKind::Unary, static_cast<std::uint8_t>(operation),
        shape, shape);
    if (!source) {
        if (genericUnaryShape(generation, operation, shape))
            return genericUnaryProgram(generation, operation, shape);
        if (const auto *anchor =
                genericSpatialUnaryAnchor(generation, operation, shape))
            return genericSpatialUnaryProgram(*anchor, operation, shape);
        throw std::invalid_argument(std::string(generationName(generation)) +
            " unary operation is outside the decoded parity envelope");
    }
    return oracleProgram(*source, 1);
}

bool supportsMatvecParity(Generation generation, MatvecShape shape) {
    return matvecTemplate(generation, shape) != nullptr ||
           genericMatvecShape(generation, shape);
}

namespace {

std::vector<std::uint8_t> packUnbiasedMatvecWeights(MatvecShape shape,
                                                    const std::uint8_t *weights,
                                                    std::size_t weightBytes,
                                                    std::uint32_t group) {
    constexpr std::uint32_t kLanes = 16;
    if (!weights)
        throw std::invalid_argument("H14 matvec weights must not be null");
    if (!shape.reduction || !group || shape.columns < group * kLanes ||
        shape.columns % (group * kLanes) != 0)
        throw std::invalid_argument(
            "H14 matvec packing requires a positive reduction and columns "
            "divisible by group * 16");
    if (weightBytes !=
        static_cast<std::size_t>(shape.reduction) * shape.columns * 2)
        throw std::invalid_argument(
            "H14 matvec requires columns * reduction fp16 weights");
    // Apple interleaves `group` weight rows at halfword granularity, packs
    // each group of rows as one contiguous reduction-major plane, and orders
    // the planes across the 16 KDMA lanes by the low four bits of the group
    // index. Single-task matmuls use group=min(16, columns/16) (0x001c <= 4);
    // multi-matvec chain producer tasks can also select group=32 (0x001c = 5).
    const std::uint32_t groups = shape.columns / group;
    const std::uint32_t planesPerLane = groups / kLanes;
    std::vector<std::uint8_t> packed(weightBytes);
    for (std::uint32_t column = 0; column != shape.columns; ++column) {
        const std::uint32_t plane = column / group;
        const std::uint32_t destinationPlane =
            (plane % kLanes) * planesPerLane + plane / kLanes;
        std::size_t destination =
            (static_cast<std::size_t>(destinationPlane) * shape.reduction *
                 group + column % group) * 2;
        std::size_t source =
            static_cast<std::size_t>(column) * shape.reduction * 2;
        for (std::uint32_t index = 0; index != shape.reduction; ++index) {
            packed[destination] = weights[source];
            packed[destination + 1] = weights[source + 1];
            destination += static_cast<std::size_t>(group) * 2;
            source += 2;
        }
    }
    return packed;
}

} // namespace

std::vector<std::uint8_t> packMatvecWeights(MatvecShape shape,
                                            const std::uint8_t *weights,
                                            std::size_t weightBytes,
                                            const std::uint8_t *bias,
                                            std::size_t biasBytes) {
    if (!weights)
        throw std::invalid_argument("H14 matvec weights must not be null");
    if (!shape.reduction || shape.columns < 16 || shape.columns % 16 ||
        (shape.columns > 256 && shape.columns % 256))
        throw std::invalid_argument(
            "H14 matvec packing needs a positive reduction and 16 columns per "
            "row group, 256 per plane group above 256 columns");
    if (weightBytes !=
        static_cast<std::size_t>(shape.reduction) * shape.columns * 2)
        throw std::invalid_argument(
            "H14 matvec requires columns * reduction fp16 weights");
    if (!bias && biasBytes != 0)
        throw std::invalid_argument(
            "H14 matvec bias pointer is null with non-zero byte length");
    if (bias) {
        if (biasBytes != static_cast<std::size_t>(shape.columns) * 2)
            throw std::invalid_argument(
                "H14 matvec bias must hold one fp16 value per output column");
        if (shape.columns < 256 || shape.columns % 256 != 0)
            throw std::invalid_argument(
                "H14 biased matvec requires columns to be a positive multiple "
                "of 256");
        // Biased matvec shares the dense convolution KDMA lane layout: each of
        // the 16 KDMA lanes holds `columns / 256` back-to-back sub-planes of
        // `(reduction + 1)` rows of 16 fp16 halfwords (one 32-byte bias row
        // followed by `reduction` weight rows), with the whole lane padded up
        // to 64 bytes. Verified byte-exact against chain_pair_mm_bias_d256_s64
        // and live on H14 silicon across N = 256, 512, 1024, and 2048.
        constexpr std::uint64_t kLanes = 16;
        const std::uint64_t chunks = shape.columns / 256;
        const std::uint64_t rows = static_cast<std::uint64_t>(shape.reduction) + 1;
        const std::uint64_t planeSpan = rows * kLanes * 2;
        const std::uint64_t laneBytes = ((chunks * planeSpan) + 63) & ~std::uint64_t{63};
        std::vector<std::uint8_t> packed(static_cast<std::size_t>(laneBytes * kLanes), 0);
        for (std::uint64_t chunk = 0; chunk != chunks; ++chunk) {
            const std::uint64_t chunkOffset = chunk * planeSpan;
            const std::uint32_t start = static_cast<std::uint32_t>(chunk * 256);
            for (std::uint32_t group = 0; group != 16; ++group) {
                for (std::uint32_t lane = 0; lane != 16; ++lane) {
                    const std::uint32_t column = start + group * 16 + lane;
                    std::size_t cursor = static_cast<std::size_t>(
                        group * laneBytes + chunkOffset + lane * 2);
                    packed[cursor] = bias[column * 2];
                    packed[cursor + 1] = bias[column * 2 + 1];
                    cursor += 32;
                    std::size_t source =
                        static_cast<std::size_t>(column) * shape.reduction * 2;
                    for (std::uint32_t row = 0; row != shape.reduction; ++row) {
                        packed[cursor] = weights[source];
                        packed[cursor + 1] = weights[source + 1];
                        cursor += 32;
                        source += 2;
                    }
                }
            }
        }
        return packed;
    }
    const std::uint32_t group = std::min<std::uint32_t>(16, shape.columns / 16);
    return packUnbiasedMatvecWeights(shape, weights, weightBytes, group);
}

Program encodeMatvecParity(Generation generation, MatvecShape shape,
                           const std::uint8_t *weights, std::size_t weightBytes,
                           const std::uint8_t *bias, std::size_t biasBytes) {
    if (bias && generation != Generation::H14)
        throw std::invalid_argument(std::string(generationName(generation)) +
            " matmul bias folding is decoded only for H14");
    const auto *source = matvecTemplate(generation, shape);
    if (!source && !genericMatvecShape(generation, shape))
        throw std::invalid_argument(std::string(generationName(generation)) +
            " matmul geometry is outside the decoded parity envelope");
    Program program = source
        ? streamProgram(source->text, source->textWords, source->taskCount,
                        source->programRecordCount,
                        source->unresolvedDescriptorWord)
        : genericMatvecProgram(generation, shape);
    auto packed = packMatvecWeights(shape, weights, weightBytes, bias, biasBytes);
    if (generation == Generation::H14) {
        if (bias) {
            constexpr std::size_t kLanes = 16;
            if (program.taskCount != 2)
                throw std::invalid_argument(
                    "H14 biased matvec requires the two-task parity form");
            const auto span = h14TaskSpan(program.taskStream, 1);
            const auto neControlWord = h14RegisterOffset(
                program.taskStream, span.first, span.second, 0xd04);
            const auto neControl = loadLE32(program.taskStream, neControlWord);
            if (neControl != 0x00101c00u)
                throw std::invalid_argument(
                    "H14 biased matvec compute task is not the decoded "
                    "unbiased form 0x00101c00");
            const auto kdmaConfigWord = h14RegisterOffset(
                program.taskStream, span.first, span.second, 0x1900);
            if (loadLE32(program.taskStream, kdmaConfigWord) != 0x000202c0u)
                throw std::invalid_argument(
                    "H14 biased matvec KDMA config is not the decoded 16-lane "
                    "form 0x000202c0");
            if (packed.size() % kLanes != 0)
                throw std::invalid_argument(
                    "H14 biased matvec constant section is not 16-lane aligned");
            const std::size_t oldLaneBytes =
                (static_cast<std::size_t>(shape.reduction) * shape.columns * 2) /
                kLanes;
            const std::size_t newLaneBytes = packed.size() / kLanes;
            if (newLaneBytes > std::numeric_limits<std::uint32_t>::max() / kLanes)
                throw std::invalid_argument(
                    "H14 biased matvec constant section exceeds 32-bit KDMA "
                    "addressing");
            std::array<std::size_t, kLanes - 1> offsetWords{};
            std::array<std::size_t, kLanes> sizeWords{};
            for (std::size_t lane = 1; lane != kLanes; ++lane) {
                offsetWords[lane - 1] = h14RegisterOffset(
                    program.taskStream, span.first, span.second,
                    static_cast<std::uint32_t>(0x195cu + (lane - 1) * 4));
                if (loadLE32(program.taskStream, offsetWords[lane - 1]) !=
                    lane * oldLaneBytes)
                    throw std::invalid_argument(
                        "H14 biased matvec KDMA lane offset does not match the "
                        "decoded template layout");
            }
            for (std::size_t lane = 0; lane != kLanes; ++lane) {
                sizeWords[lane] = h14RegisterOffset(
                    program.taskStream, span.first, span.second,
                    static_cast<std::uint32_t>(0x1998u + lane * 4));
                if (loadLE32(program.taskStream, sizeWords[lane]) != oldLaneBytes)
                    throw std::invalid_argument(
                        "H14 biased matvec KDMA lane size does not match the "
                        "decoded template layout");
            }
            storeLE32(program.taskStream, neControlWord, neControl | 0x10u);
            for (std::size_t lane = 1; lane != kLanes; ++lane)
                storeLE32(program.taskStream, offsetWords[lane - 1],
                          static_cast<std::uint32_t>(lane * newLaneBytes));
            for (std::size_t lane = 0; lane != kLanes; ++lane)
                storeLE32(program.taskStream, sizeWords[lane],
                          static_cast<std::uint32_t>(newLaneBytes));
        }
        program.constants = std::move(packed);
    } else {
        program.constants.assign(source->zeroConstantBytes, 0);
        program.kernelTable = std::move(packed);
    }
    program.inputs = {matvecTensor(5, shape.rows, shape.reduction)};
    program.output = matvecTensor(4, shape.rows, shape.columns);
    if (generation == Generation::H17) {
        // The H17 matvec task's destination tile strides the output surface
        // out to the packed weight matrix, so the surface must cover the
        // kernel table's span rather than just the dense rows; the kernel
        // binds each task's DMAs on its own words and refuses a short
        // surface. H14 keeps the weights in the constants and has no such
        // reach; H18 is unproven and keeps the dense allocation.
        const std::uint64_t staging = checkedMultiply(
            shape.reduction, shape.columns, "matvec weight staging overflows") * 2;
        program.output.allocationBytes =
            alignTile(std::max(program.output.allocationBytes, staging));
    }
    return program;
}

Program encodeAttentionParity(ElementwiseShape geometry, std::uint16_t scaleBits,
                             const std::array<std::uint32_t, 4> &slots) {
    if (!isPositiveFiniteFp16(scaleBits))
        throw std::invalid_argument("H14 attention needs a positive finite fp16 scale");
    auto sorted = slots;
    std::sort(sorted.begin(), sorted.end());
    if (sorted != std::array<std::uint32_t, 4>{4, 5, 6, 7})
        throw std::invalid_argument("H14 attention needs four distinct surface BARs");
    for (const auto &entry : kAttentionTasks) {
        if (!sameShape(entry.geometry, geometry)) continue;
        Program program = streamProgram(entry.text, entry.textWords, 9,
                                        entry.recordCount, entry.unresolvedWord);
        auto &text = program.taskStream;
        const auto score = h14TaskSpan(text, 2);
        storeLE32(text, h14RegisterOffset(text, score.first, score.second, 0xd10), scaleBits);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto offset = entry.surfaceWords[i] * 4;
            const auto header = loadLE32(text, offset);
            storeLE32(text, offset, (header & ~(63u << 23)) | (slots[i] << 23));
        }
        program.constants = normConstants(NormConstants::Exponential, 128);
        program.scratchDescriptorWord = entry.scratchBytes;
        program.scratchAllocationBytes = static_cast<std::uint32_t>(alignTile(entry.scratchBytes));
        for (std::size_t i = 0; i < 3; ++i)
            program.inputs.push_back(elementwiseTensor(slots[i], geometry));
        program.output = elementwiseTensor(slots[3], geometry);
        return program;
    }
    throw std::invalid_argument("H14 attention geometry is outside the decoded envelope");
}

bool supportsResidualActivation(UnaryOperation op, ElementwiseShape s) {
    if (op != UnaryOperation::Relu && op != UnaryOperation::Gelu &&
        op != UnaryOperation::Silu) return false;
    // Stay in the two observed L2 bank-padding regimes. Below C128 the
    // NE vector form can change lane mode; above C1024 a larger live span
    // would be required. Bound dimensions before multiplying them.
    if (!s.channels || s.channels > 1024 || s.channels % 32) return false;
    if (s.height == 1 && s.width == 1) return s.channels >= 128;
    // Limit the physical surface to the measured 32 KiB spatial tile.
    return s.width == s.height && (s.width == 4 || s.width == 8) &&
           s.height * s.channels <= 512;
}

Program encodeResidualActivation(UnaryOperation op, ElementwiseShape shape,
                                 bool inputFirst) {
    if (!supportsResidualActivation(op, shape))
        throw std::invalid_argument("H14 residual activation outside single-tile envelope");
    const auto [c, h, w] = shape;
    const bool spatial = h != 1, lut = op != UnaryOperation::Relu;
    const uint32_t hw = h << 16 | w, plane = 64 * h;
    const uint32_t packed = 16 * c;
    const uint32_t pitch = packed + (c % 64 ? 16 : 32);
    const uint32_t span = h * pitch, split = spatial ? span : 2 * c;
    const uint32_t input = inputFirst ? 4 : 5, output = 9 - input;
    const uint32_t peMode = 4 | (__builtin_ctz(w) << 4);
    // The vector LUT task keeps the skip operand compact (2*C); the PE
    // then writes after both it and the packed activation. Spatial tasks
    // use two equally pitched L2 surfaces, with no intermediate BAR.
    const uint32_t descriptor = lut ? (spatial ? 0 : c * 9 / 2048) :
        c * h * 9 / (spatial ? 2048 : 1024);
    std::vector<uint32_t> text(4, 0); // zero-size prefix
    auto emit = [&](std::initializer_list<uint32_t> words) {
        text.insert(text.end(), words);
    };
    auto relocate = [&](uint32_t address, uint32_t slot) {
        emit({0x20008000u | (slot << 23) | (address / 4), 0, 0});
    };
    size_t start = text.size();
    auto finish = [&]() { text[start] |= uint32_t(text.size() - start) << 16; };
    if (lut) {
        emit({0, descriptor, 8, 0, 0xfff868, 0, 1, 0x50001});
        emit({0x640, 0x10240, 0x84000679, 0x21, 128}); // kernel DMA
        if (spatial) {
            emit({0xb32e0000, hw, c, c, hw, 0, 0x14001, h, 0x244401, 0x100000});
            emit({0x80310440, 0xe21, 0xce, 64, plane});
        } else {
            emit({0xb30e0000, hw, c, c, hw, 0x84001, h, 0x30200001, 0x100000});
            emit({0x80210440, 0xe21, 0xce, plane});
        }
        emit({0x454, 0x01002031});
        emit({spatial ? 0x9a0f8141u : 0x820f8141u, 0x500171, split, 16,
              spatial ? pitch : packed, packed, packed, 0x500170});
        if (spatial) emit({16, pitch});
        emit({0x80048340, 0x10082, 0x121c0c, 0x3c00}); // NE lookup
        emit({0x20808680, 0, 0, 0x2080067d, 0});
        relocate(0x1110, input);
        finish();
        text.resize((text.size() + 3) & ~size_t(3), 0);
        start = text.size();
    }
    emit({lut ? 1u : 0u, lut ? (spatial ? 0 : c * 3 / 2048) : descriptor,
          lut ? 0x22u : 0x2au, 0, 0xfff868, 0, 0, 1});
    emit({0x640, 0x80});
    emit({lut && !spatial ? 0xbe0e0000u : 0xb60e0000u, hw, c, c, hw, h, peMode});
    if (lut && !spatial) emit({0x200});
    emit({lut ? 0x31u : 0x33u, 0});
    if (!lut) {
        emit({0x18440, 0xe21, 0xe20, 0xce, 0xce}); // dual read of the input
        if (spatial) emit({0xb0308446, 64, plane, 64, plane});
        else emit({0x98100447, plane, plane});
        emit({0x01002031, 0x01002031});
        emit({0x8ffe8140, 16, 0x01500172, 16, pitch, packed, packed, span,
              16, pitch, packed, packed, 0x0050017a, 2 * span});
    } else {
        emit({spatial ? 0x86638141u : 0x86018141u, 0x130, split, 16});
        if (spatial) emit({pitch, 16, pitch});
        emit({0x14a, split + (spatial ? span : packed)});
    }
    emit({0x240, 0x80000}); // PE add
    emit({spatial ? 0x804c0540u : 0x80480540u, lut ? 0x01010e31u : 0x01000e31u});
    if (spatial) emit({64});
    emit({plane, 0x01302031});
    // The short ReLU form and the spatial LUT consumer each have two
    // dummy writes to TDMA destination 0x1524 before their relocations.
    if (spatial == lut) emit({0x549, 0xdead, 0x549, 0xdead});
    if (!lut) { relocate(0x1110, input); relocate(0x1128, input); }
    relocate(0x1508, output);
    finish();
    const uint32_t tasks = lut ? 2 : 1;
    Program p = streamProgram(text.data(), text.size(), tasks, tasks * 0x11, descriptor);
    p.constants = lut ? unaryLutTable(op) : std::vector<uint8_t>(tileBytes, 0);
    if (lut && p.constants.size() != 128)
        throw std::logic_error("H14 residual activation is missing its unary table");
    p.inputs = {elementwiseTensor(input, shape)};
    p.output = elementwiseTensor(output, shape);
    return p;
}

bool supportsExpScaledChainParity(std::uint32_t channels) {
    return expChainTemplate(channels);
}

Program encodeExpScaledChainParity(std::uint32_t channels) {
    const auto *source = expChainTemplate(channels);
    if (!source)
        throw std::invalid_argument(
            "H14 scaled exp chain is outside the decoded parity envelope");
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount,
                                    source->unresolvedDescriptorWord);
    program.constants = normConstants(NormConstants::Exponential, source->constantBytes);
    program.scratchDescriptorWord = source->scratchDescriptorWord;
    const ElementwiseShape surface{source->channels, 1, 1};
    program.inputs = {elementwiseTensor(5, surface)};
    program.output = elementwiseTensor(4, surface);
    return program;
}

namespace {

std::uint32_t normL2Mask(std::uint32_t units) {
    const std::uint32_t pages = (units + 0x7fffu) / 0x8000u;
    if (pages == 0 || pages >= 32)
        throw std::invalid_argument("H14 normalization L2 page mask overflows");
    return (std::uint32_t(1) << pages) - 1u;
}

std::uint32_t ceilLog2U32(std::uint32_t value) {
    if (value <= 1u) return 0u;
    std::uint32_t v = value - 1u;
    std::uint32_t shift = 0u;
    while (v > 0u) {
        v >>= 1u;
        ++shift;
    }
    return shift;
}

std::uint32_t fp32Bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

bool isGenericReduceOp(NormOperation operation) {
    return operation == NormOperation::ReduceSum ||
           operation == NormOperation::ReduceMean ||
           operation == NormOperation::ReduceMax;
}

std::uint32_t reduceDescriptorWord(NormOperation operation,
                                   std::uint32_t channels) {
    if (operation == NormOperation::ReduceMax)
        return unaryDescriptorWord(Generation::H14, channels);
    return channels * 7u / 4096u;
}

/// Generic H14 channel reductions cover every {c,1,1} -> {1,1,1} axis-1
/// reduction with 16 <= c <= 16384 and c % 16 == 0 (for both keep_dims=true
/// and keep_dims=false) by interpolating the decoded c64/c512 templates.
/// The 16384 ceiling matches the hardware-verified single-task channel limit
/// for H14 reduce_sum/reduce_mean on Apple M2 (t8112) silicon (c >= 24576
/// hangs the single-task reduce_sum/reduce_mean hardware stream).
bool genericReduceShape(NormOperation operation, NormShape shape) {
    if (!isGenericReduceOp(operation) || shape.axisMask != 0x02u ||
        shape.input.channels < 16u || shape.input.channels > 16384u ||
        (shape.input.channels % 16u) != 0u ||
        shape.input.height != 1u || shape.input.width != 1u ||
        shape.output.channels != 1u || shape.output.height != 1u ||
        shape.output.width != 1u)
        return false;
    const NormShape wide{{512, 1, 1}, {1, 1, 1}, 0x02u, true};
    const NormShape narrow{{64, 1, 1}, {1, 1, 1}, 0x02u, true};
    const auto *source = normTemplate(operation, wide);
    const auto *other = normTemplate(operation, narrow);
    return source && other &&
           source->taskCount == 1u && other->taskCount == 1u &&
           source->textWords == other->textWords &&
           source->programRecordCount == other->programRecordCount &&
           source->constants == other->constants &&
           source->constantBytes == other->constantBytes &&
           source->scratchDescriptorWord == other->scratchDescriptorWord;
}

/// Across the seven decoded H14 {c,1,1} -> {1,1,1} axis-1 reduction oracles
/// (c in 64..4096) and the keep_dims=false c512 oracles, the single-task
/// stream varies only at the descriptor word (index 5), the channel-count
/// fields (plain `c` or packed `(c << 16) | flags`), the DMA word-count
/// fields (`c * 16` for reduce_max, `c * 32` for reduce_sum/reduce_mean), and
/// for reduce_mean the fp32 reciprocal scale word `1.0f / c`. The encoder
/// verifies every differing word against the decoded c64/c512 pair and fails
/// closed if the templates drift.
Program genericReduceProgram(NormOperation operation, NormShape shape) {
    const NormShape wide{{512, 1, 1}, {1, 1, 1}, 0x02u, true};
    const NormShape narrow{{64, 1, 1}, {1, 1, 1}, 0x02u, true};
    const auto *source = normTemplate(operation, wide);
    const auto *other = normTemplate(operation, narrow);
    if (!source || !other ||
        source->taskCount != 1u || other->taskCount != 1u ||
        source->textWords != other->textWords ||
        source->programRecordCount != other->programRecordCount ||
        source->constants != other->constants ||
        source->constantBytes != other->constantBytes ||
        source->scratchDescriptorWord != other->scratchDescriptorWord)
        throw std::invalid_argument(
            "H14 reduction lacks the matching decoded c64/c512 template pair");
    const std::uint32_t wideChannels = wide.input.channels;
    const std::uint32_t narrowChannels = narrow.input.channels;
    const std::uint32_t channels = shape.input.channels;
    const std::uint32_t wideInvScale =
        fp32Bits(1.0f / static_cast<float>(wideChannels));
    const std::uint32_t narrowInvScale =
        fp32Bits(1.0f / static_cast<float>(narrowChannels));
    std::vector<std::uint32_t> text(source->text,
                                    source->text + source->textWords);
    std::size_t patched = 0;
    std::size_t scalePatched = 0;
    for (std::size_t index = 0; index != text.size(); ++index) {
        const std::uint32_t sourceWord = source->text[index];
        const std::uint32_t otherWord = other->text[index];
        if (sourceWord == otherWord || index == 5)
            continue;
        if (sourceWord == wideChannels && otherWord == narrowChannels) {
            text[index] = channels;
        } else if ((sourceWord >> 16) == wideChannels &&
                   (otherWord >> 16) == narrowChannels &&
                   (sourceWord & 0xffffu) == (otherWord & 0xffffu)) {
            text[index] = (channels << 16) | (sourceWord & 0xffffu);
        } else if (sourceWord == wideChannels * 16u &&
                   otherWord == narrowChannels * 16u) {
            text[index] = channels * 16u;
        } else if (sourceWord == wideChannels * 32u &&
                   otherWord == narrowChannels * 32u) {
            text[index] = channels * 32u;
        } else if (operation == NormOperation::ReduceMean &&
                   sourceWord == wideInvScale &&
                   otherWord == narrowInvScale) {
            text[index] = fp32Bits(1.0f / static_cast<float>(channels));
            ++scalePatched;
        } else {
            throw std::logic_error(
                "H14 reduction stream drifted from its decoded shape fields");
        }
        ++patched;
    }
    if (!patched || text.size() <= 5)
        throw std::logic_error("H14 reduction stream carries no shape fields");
    if (operation == NormOperation::ReduceMean && scalePatched != 1u)
        throw std::logic_error(
            "H14 reduce_mean stream does not carry a unique reciprocal scale word");
    text[5] = reduceDescriptorWord(operation, channels);
    Program program = streamProgram(text.data(), text.size(), source->taskCount,
                                    source->programRecordCount, text[5]);
    program.constants = normConstants(source->constants, source->constantBytes);
    program.scratchDescriptorWord = source->scratchDescriptorWord;
    program.inputs = {elementwiseTensor(5, shape.input)};
    program.output = elementwiseTensor(4, shape.output);
    return program;
}

constexpr std::uint64_t maxSingleTileSpatialNormL2Bytes = 0x80000ull;

std::uint32_t spatialNormL2RowBytes(std::uint32_t width) {
    const std::uint32_t row = (width * 2u + 15u) & ~15u;
    return row < 16u ? 16u : row;
}

std::uint32_t spatialNormInRowBytes(std::uint32_t width) {
    return (width * 2u + 63u) & ~63u;
}

/// H14 PE L2 SRAM bank-conflict stride padding: strides aligned to 1024 bytes
/// take +32 bytes and odd 512-byte half-boundaries take +16 bytes, verified
/// across all 24 decoded spatial pooling and spatial layer_norm oracles.
std::uint32_t spatialNormBankPad(std::uint32_t strideBytes) {
    if (strideBytes == 0u) return 0u;
    const std::uint32_t rem = strideBytes % 0x400u;
    if (rem == 0u) return 0x20u;
    if (rem == 0x200u) return 0x10u;
    return 0u;
}

/// 64 KiB L2 SRAM page allocation bitmask stored in task header word 6 for
/// multi-task H14 spatial normalization streams.
std::uint32_t spatialNormL2PageMask(std::uint64_t liveBytes) {
    const std::uint64_t pages = (liveBytes + 0xffffull) / 0x10000ull;
    if (pages == 0u || pages >= 32u)
        throw std::invalid_argument(
            "H14 spatial normalization L2 page mask overflows");
    return (std::uint32_t(1) << static_cast<std::uint32_t>(pages)) - 1u;
}

bool isSpatialNormPow2Height(std::uint32_t height) {
    return height == 2u || height == 4u || height == 8u ||
           height == 16u || height == 32u;
}

std::uint32_t spatialNormLog2(std::uint32_t value) {
    std::uint32_t shift = 0;
    while ((std::uint32_t(1) << shift) < value) ++shift;
    return shift;
}

void setSpatialNormHeaderWord(std::vector<std::uint8_t> &stream,
                              std::uint32_t task, std::size_t wordIndex,
                              std::uint32_t value) {
    const auto span = h14TaskSpan(stream, task);
    if (wordIndex >= taskHeaderWords ||
        span.second < taskHeaderWords * sizeof(std::uint32_t))
        throw std::logic_error("H14 task header word index out of range");
    storeLE32(stream, span.first + wordIndex * sizeof(std::uint32_t), value);
}

void setSpatialNormRegister(std::vector<std::uint8_t> &stream,
                            std::uint32_t task, std::uint32_t address,
                            std::uint32_t value) {
    const auto span = h14TaskSpan(stream, task);
    const auto offset =
        h14RegisterOffset(stream, span.first, span.second, address);
    storeLE32(stream, offset, value);
}

const OracleNormTemplate *genericSpatialNormAnchor(NormOperation operation,
                                                   NormShape shape) {
    if (!shape.keepDims) return nullptr;
    const std::uint32_t c = shape.input.channels;
    const std::uint32_t h = shape.input.height;
    const std::uint32_t w = shape.input.width;
    if (c == 0u || c > 16384u || w < 1u || w > 32u) return nullptr;
    const std::uint64_t l2Row = spatialNormL2RowBytes(w);
    const std::uint64_t inRow = spatialNormInRowBytes(w);

    if (isGenericReduceOp(operation) && shape.axisMask == 0x0cu) {
        if (shape.output.channels != c || shape.output.height != 1u ||
            shape.output.width != 1u)
            return nullptr;
        if (c < 16u || (c % 16u) != 0u || !isSpatialNormPow2Height(h))
            return nullptr;
        const std::uint64_t r514 = static_cast<std::uint64_t>(c) * l2Row;
        if (r514 > maxSingleTileSpatialNormL2Bytes) return nullptr;
        const std::uint64_t r510 =
            r514 + spatialNormBankPad(static_cast<std::uint32_t>(r514));
        if (r510 * h > maxSingleTileSpatialNormL2Bytes) return nullptr;
        const NormShape anchorShape{{64, 8, 8}, {64, 1, 1}, 0x0cu, true};
        const auto *anchor = normTemplate(operation, anchorShape);
        return (anchor && anchor->taskCount == 1u) ? anchor : nullptr;
    }

    if (isGenericReduceOp(operation) && shape.axisMask == 0x0eu) {
        if (shape.output.channels != 1u || shape.output.height != 1u ||
            shape.output.width != 1u)
            return nullptr;
        if (c < 32u || (c % 16u) != 0u || h < 2u || h > 64u) return nullptr;
        const std::uint64_t r518 = static_cast<std::uint64_t>(h) * l2Row;
        if (r518 > maxSingleTileSpatialNormL2Bytes) return nullptr;
        const std::uint64_t r510 =
            r518 + spatialNormBankPad(static_cast<std::uint32_t>(r518));
        if (r510 * c > maxSingleTileSpatialNormL2Bytes) return nullptr;
        const NormShape anchorShape{{64, 8, 8}, {1, 1, 1}, 0x0eu, true};
        const auto *anchor = normTemplate(operation, anchorShape);
        return (anchor && anchor->taskCount == 1u) ? anchor : nullptr;
    }

    if (operation == NormOperation::LayerNorm && shape.axisMask == 0x0cu) {
        // The 3-task spatial LayerNorm anchor uses 0x0030 low nibble 4 (16-element
        // PE output row chunking). Live M2 execution confirms W in 1..16 while
        // W > 16 spills elements 16..W-1 into the next output row.
        if (!sameShape(shape.input, shape.output) || w > 16u) return nullptr;
        if (c < 16u || (c % 16u) != 0u || !isSpatialNormPow2Height(h))
            return nullptr;
        const std::uint64_t r514 = static_cast<std::uint64_t>(c) * l2Row;
        if (r514 > maxSingleTileSpatialNormL2Bytes) return nullptr;
        const std::uint64_t r510 =
            r514 + spatialNormBankPad(static_cast<std::uint32_t>(r514));
        const std::uint64_t r534 =
            r510 * h + static_cast<std::uint64_t>(c) * 4ull;
        if (r534 > maxSingleTileSpatialNormL2Bytes) return nullptr;
        const NormShape anchorShape{{64, 8, 8}, {64, 8, 8}, 0x0cu, true};
        const auto *anchor = normTemplate(operation, anchorShape);
        return (anchor && anchor->taskCount == 3u) ? anchor : nullptr;
    }

    if (operation == NormOperation::LayerNorm && shape.axisMask == 0x0eu) {
        // Same 16-element Task 2 output row chunking (0x0030 low nibble 4).
        if (!sameShape(shape.input, shape.output) || w > 16u) return nullptr;
        if (c < 32u || (c % 32u) != 0u || !isSpatialNormPow2Height(h))
            return nullptr;
        const std::uint64_t t0R518 = static_cast<std::uint64_t>(h) * l2Row;
        const std::uint64_t t2R514 = static_cast<std::uint64_t>(c) * l2Row;
        if (t0R518 > maxSingleTileSpatialNormL2Bytes ||
            t2R514 > maxSingleTileSpatialNormL2Bytes)
            return nullptr;
        const std::uint64_t t0R510 =
            t0R518 + spatialNormBankPad(static_cast<std::uint32_t>(t0R518));
        const std::uint64_t t2R510 =
            t2R514 + spatialNormBankPad(static_cast<std::uint32_t>(t2R514));
        if (t0R510 * c + 0x40ull > maxSingleTileSpatialNormL2Bytes ||
            t2R510 * h + 0x40ull > maxSingleTileSpatialNormL2Bytes)
            return nullptr;
        const std::uint64_t inBytes =
            static_cast<std::uint64_t>(c) * h * inRow;
        if (inBytes > std::numeric_limits<std::uint32_t>::max()) return nullptr;
        const NormShape anchorShape{{64, 8, 8}, {64, 8, 8}, 0x0eu, true};
        const auto *anchor = normTemplate(operation, anchorShape);
        return (anchor && anchor->taskCount == 3u) ? anchor : nullptr;
    }

    return nullptr;
}

/// Generic H14 spatial pooling and spatial layer_norm synthesizer.
///
/// Anchors on the decoded (64, 8, 8) templates and patches shape, L2 bank-pad
/// strides, 64 KiB L2 page masks, DMA plane strides, reciprocal scale words,
/// and descriptor words. Reproduces all 24 decoded spatial templates across
/// (32, 4, 4), (64, 8, 8), and (128, 16, 16) bit-for-bit.
Program genericSpatialNormProgram(NormOperation operation, NormShape shape) {
    const auto *anchor = genericSpatialNormAnchor(operation, shape);
    if (!anchor)
        throw std::invalid_argument(
            "H14 spatial normalization geometry is outside the decoded parity envelope");

    const std::uint32_t c = shape.input.channels;
    const std::uint32_t h = shape.input.height;
    const std::uint32_t w = shape.input.width;
    const std::uint32_t l2Row = spatialNormL2RowBytes(w);
    const std::uint32_t inRow = spatialNormInRowBytes(w);
    const std::uint32_t inPlane = inRow * h;
    const std::uint64_t inBytes = static_cast<std::uint64_t>(c) * inPlane;

    Program program = streamProgram(anchor->text, anchor->textWords,
                                    anchor->taskCount,
                                    anchor->programRecordCount,
                                    anchor->unresolvedDescriptorWord);
    auto &stream = program.taskStream;

    if (isGenericReduceOp(operation) && shape.axisMask == 0x0cu) {
        const std::uint64_t outBytes = static_cast<std::uint64_t>(c) * 64ull;
        const std::uint32_t udw =
            static_cast<std::uint32_t>(((inBytes + outBytes) * 3ull) / 102400ull);
        const std::uint32_t r514 = c * l2Row;
        const std::uint32_t r510 = r514 + spatialNormBankPad(r514);
        const std::uint32_t r534 = r510 * h;
        const std::uint32_t hw = (h << 16) | w;
        const std::uint32_t r030 = (spatialNormLog2(h) << 4) | 0x4u;
        setSpatialNormHeaderWord(stream, 0, 1, udw);
        setSpatialNormRegister(stream, 0, 0x000, hw);
        setSpatialNormRegister(stream, 0, 0x00c, c);
        setSpatialNormRegister(stream, 0, 0x010, c);
        setSpatialNormRegister(stream, 0, 0x014, hw);
        setSpatialNormRegister(stream, 0, 0x02c, h);
        setSpatialNormRegister(stream, 0, 0x030, r030);
        setSpatialNormRegister(stream, 0, 0x50c, l2Row);
        setSpatialNormRegister(stream, 0, 0x510, r510);
        setSpatialNormRegister(stream, 0, 0x514, r514);
        setSpatialNormRegister(stream, 0, 0x518, r514);
        setSpatialNormRegister(stream, 0, 0x534, r534);
        setSpatialNormRegister(stream, 0, 0x1118, inRow);
        setSpatialNormRegister(stream, 0, 0x111c, inPlane);
        if (operation == NormOperation::ReduceMean) {
            setSpatialNormRegister(
                stream, 0, 0x90c,
                fp32Bits(1.0f / static_cast<float>(static_cast<std::uint64_t>(h) * w)));
        }
        program.unresolvedDescriptorWord = udw;
        program.scratchDescriptorWord = 0u;
    } else if (isGenericReduceOp(operation) && shape.axisMask == 0x0eu) {
        const std::uint32_t udw =
            static_cast<std::uint32_t>(((inBytes + 64ull) * 3ull) / 102400ull);
        const std::uint32_t r518 = h * l2Row;
        const std::uint32_t r510 = r518 + spatialNormBankPad(r518);
        const std::uint32_t r534 = r510 * c;
        const std::uint32_t cw = (c << 16) | w;
        setSpatialNormHeaderWord(stream, 0, 1, udw);
        setSpatialNormRegister(stream, 0, 0x000, cw);
        setSpatialNormRegister(stream, 0, 0x004, h);
        setSpatialNormRegister(stream, 0, 0x014, cw);
        setSpatialNormRegister(stream, 0, 0x018, h);
        setSpatialNormRegister(stream, 0, 0x02c, c);
        setSpatialNormRegister(stream, 0, 0x50c, l2Row);
        setSpatialNormRegister(stream, 0, 0x510, r510);
        setSpatialNormRegister(stream, 0, 0x514, l2Row);
        setSpatialNormRegister(stream, 0, 0x518, r518);
        setSpatialNormRegister(stream, 0, 0x534, r534);
        setSpatialNormRegister(stream, 0, 0x1118, inPlane);
        setSpatialNormRegister(stream, 0, 0x1120, inRow);
        if (operation == NormOperation::ReduceMean) {
            setSpatialNormRegister(
                stream, 0, 0x90c,
                fp32Bits(1.0f / static_cast<float>(
                                    static_cast<std::uint64_t>(c) * h * w)));
        }
        program.unresolvedDescriptorWord = udw;
        program.scratchDescriptorWord = 0u;
    } else if (operation == NormOperation::LayerNorm && shape.axisMask == 0x0cu) {
        const std::uint32_t udw =
            static_cast<std::uint32_t>((inBytes * 3ull) / 102400ull);
        const std::uint32_t r514 = c * l2Row;
        const std::uint32_t r510 = r514 + spatialNormBankPad(r514);
        const std::uint32_t r534 = r510 * h + c * 4u;
        const std::uint32_t l2Mask = spatialNormL2PageMask(r534);
        const std::uint32_t hw = (h << 16) | w;
        const std::uint32_t r030 = (spatialNormLog2(h) << 4) | 0x4u;
        const std::uint32_t invHw =
            fp32Bits(1.0f / static_cast<float>(static_cast<std::uint64_t>(h) * w));

        setSpatialNormHeaderWord(stream, 0, 1, udw);
        setSpatialNormHeaderWord(stream, 0, 6, l2Mask);
        setSpatialNormRegister(stream, 0, 0x000, hw);
        setSpatialNormRegister(stream, 0, 0x00c, c);
        setSpatialNormRegister(stream, 0, 0x010, c);
        setSpatialNormRegister(stream, 0, 0x014, hw);
        setSpatialNormRegister(stream, 0, 0x02c, h);
        setSpatialNormRegister(stream, 0, 0x030, r030);
        setSpatialNormRegister(stream, 0, 0x508, c * 4u);
        setSpatialNormRegister(stream, 0, 0x50c, l2Row);
        setSpatialNormRegister(stream, 0, 0x510, r510);
        setSpatialNormRegister(stream, 0, 0x514, r514);
        setSpatialNormRegister(stream, 0, 0x518, r514);
        setSpatialNormRegister(stream, 0, 0x90c, invHw);
        setSpatialNormRegister(stream, 0, 0x1118, inRow);
        setSpatialNormRegister(stream, 0, 0x111c, inPlane);

        setSpatialNormHeaderWord(stream, 1, 6, l2Mask);
        setSpatialNormRegister(stream, 1, 0x000, hw);
        setSpatialNormRegister(stream, 1, 0x00c, c);
        setSpatialNormRegister(stream, 1, 0x010, c);
        setSpatialNormRegister(stream, 1, 0x014, hw);
        setSpatialNormRegister(stream, 1, 0x02c, h);
        setSpatialNormRegister(stream, 1, 0x030, r030);
        setSpatialNormRegister(stream, 1, 0x51c, c * 4u);
        setSpatialNormRegister(stream, 1, 0x520, l2Row);
        setSpatialNormRegister(stream, 1, 0x524, r510);
        setSpatialNormRegister(stream, 1, 0x534, c * 2u);
        setSpatialNormRegister(stream, 1, 0x90c, invHw);

        setSpatialNormHeaderWord(stream, 2, 1, udw);
        setSpatialNormRegister(stream, 2, 0x000, hw);
        setSpatialNormRegister(stream, 2, 0x00c, c);
        setSpatialNormRegister(stream, 2, 0x010, c);
        setSpatialNormRegister(stream, 2, 0x014, hw);
        setSpatialNormRegister(stream, 2, 0x02c, h);
        setSpatialNormRegister(stream, 2, 0x030, r030);
        setSpatialNormRegister(stream, 2, 0x508, c * 4u);
        setSpatialNormRegister(stream, 2, 0x50c, l2Row);
        setSpatialNormRegister(stream, 2, 0x510, r510);
        setSpatialNormRegister(stream, 2, 0x524, c * 2u);
        setSpatialNormRegister(stream, 2, 0x534, r534);
        setSpatialNormRegister(stream, 2, 0x1510, inRow);
        setSpatialNormRegister(stream, 2, 0x1514, inPlane);

        program.unresolvedDescriptorWord = udw;
        program.scratchDescriptorWord = 0u;
    } else if (operation == NormOperation::LayerNorm && shape.axisMask == 0x0eu) {
        const std::uint32_t t0Udw =
            static_cast<std::uint32_t>((inBytes * 3ull) / 102400ull);
        const std::uint32_t t2Udw =
            static_cast<std::uint32_t>(((inBytes * 2ull) * 3ull) / 102400ull);
        const std::uint32_t t0R518 = h * l2Row;
        const std::uint32_t t0R510 = t0R518 + spatialNormBankPad(t0R518);
        const std::uint64_t t0Live =
            static_cast<std::uint64_t>(t0R510) * c + 0x40ull;
        const std::uint32_t l2Mask = spatialNormL2PageMask(t0Live);
        const std::uint32_t t2R514 = c * l2Row;
        const std::uint32_t t2R510 = t2R514 + spatialNormBankPad(t2R514);
        const std::uint32_t t2R534 = t2R510 * h + 0x40u;
        const std::uint32_t cw = (c << 16) | w;
        const std::uint32_t hw = (h << 16) | w;
        const std::uint32_t r030 = (spatialNormLog2(h) << 4) | 0x4u;
        const std::uint32_t invChw = fp32Bits(
            1.0f / static_cast<float>(static_cast<std::uint64_t>(c) * h * w));

        setSpatialNormHeaderWord(stream, 0, 1, t0Udw);
        setSpatialNormHeaderWord(stream, 0, 6, l2Mask);
        setSpatialNormRegister(stream, 0, 0x000, cw);
        setSpatialNormRegister(stream, 0, 0x004, h);
        setSpatialNormRegister(stream, 0, 0x014, cw);
        setSpatialNormRegister(stream, 0, 0x018, h);
        setSpatialNormRegister(stream, 0, 0x50c, l2Row);
        setSpatialNormRegister(stream, 0, 0x510, t0R510);
        setSpatialNormRegister(stream, 0, 0x514, l2Row);
        setSpatialNormRegister(stream, 0, 0x518, t0R518);
        setSpatialNormRegister(stream, 0, 0x90c, invChw);
        setSpatialNormRegister(stream, 0, 0x1118, inPlane);
        setSpatialNormRegister(stream, 0, 0x1120, inRow);

        setSpatialNormHeaderWord(stream, 1, 6, l2Mask);
        setSpatialNormRegister(stream, 1, 0x000, cw);
        setSpatialNormRegister(stream, 1, 0x004, h);
        setSpatialNormRegister(stream, 1, 0x014, cw);
        setSpatialNormRegister(stream, 1, 0x018, h);
        setSpatialNormRegister(stream, 1, 0x02c, c);
        setSpatialNormRegister(stream, 1, 0x524, t0R510);
        setSpatialNormRegister(stream, 1, 0x528, l2Row);
        setSpatialNormRegister(stream, 1, 0x90c, invChw);

        setSpatialNormHeaderWord(stream, 2, 1, t2Udw);
        setSpatialNormRegister(stream, 2, 0x000, hw);
        setSpatialNormRegister(stream, 2, 0x00c, c);
        setSpatialNormRegister(stream, 2, 0x010, c);
        setSpatialNormRegister(stream, 2, 0x014, hw);
        setSpatialNormRegister(stream, 2, 0x02c, h);
        setSpatialNormRegister(stream, 2, 0x030, r030);
        setSpatialNormRegister(stream, 2, 0x50c, l2Row);
        setSpatialNormRegister(stream, 2, 0x510, t2R510);
        setSpatialNormRegister(stream, 2, 0x514, t2R514);
        setSpatialNormRegister(stream, 2, 0x518, t2R514);
        setSpatialNormRegister(stream, 2, 0x534, t2R534);
        setSpatialNormRegister(stream, 2, 0x1118, inRow);
        setSpatialNormRegister(stream, 2, 0x111c, inPlane);
        setSpatialNormRegister(stream, 2, 0x1510, inRow);
        setSpatialNormRegister(stream, 2, 0x1514, inPlane);

        program.unresolvedDescriptorWord = t2Udw;
        program.scratchDescriptorWord = static_cast<std::uint32_t>(inBytes);
    } else {
        throw std::invalid_argument(
            "H14 spatial normalization geometry is outside the decoded parity envelope");
    }

    program.constants = normConstants(anchor->constants, anchor->constantBytes);
    program.inputs = {elementwiseTensor(5, shape.input)};
    program.output = elementwiseTensor(4, shape.output);
    return program;
}

bool isPowerOfTwo(std::uint32_t value) {
    return value != 0u && (value & (value - 1u)) == 0u;
}

std::uint32_t exactLog2(std::uint32_t value) {
    std::uint32_t shift = 0;
    while (value > 1u) {
        value >>= 1u;
        ++shift;
    }
    return shift;
}

std::uint32_t peNormBankPad(std::uint32_t channelBytes) {
    // H14 PE L2 SRAM bank-conflict stride padding for norm row planes:
    // +32 B on 1024 B bank boundaries, +16 B on odd 512 B half-boundaries.
    constexpr std::uint32_t kBankStrideBytes = 0x400u;
    constexpr std::uint32_t kHalfBankStrideBytes = 0x200u;
    constexpr std::uint32_t kFullBankPadBytes = 0x20u;
    constexpr std::uint32_t kHalfBankPadBytes = 0x10u;
    const std::uint32_t rem = channelBytes % kBankStrideBytes;
    if (rem == 0u) return kFullBankPadBytes;
    if (rem == kHalfBankStrideBytes) return kHalfBankPadBytes;
    return 0u;
}

void patchH14NormRegister(std::vector<std::uint8_t> &stream, std::size_t offset,
                          std::size_t bytes, std::uint32_t address,
                          std::uint32_t value) {
    const std::size_t regOffset =
        h14RegisterOffset(stream, offset, bytes, address);
    storeLE32(stream, regOffset, value);
}

/// Fail-closed patch for a word inside the fixed 12-word H14 task header.
/// Header words live before the bitmask-addressed register records and cannot
/// be located via h14RegisterOffset(); verify bounds and anchor word first.
void patchH14NormTaskHeaderWord(std::vector<std::uint8_t> &stream,
                                std::size_t offset, std::size_t bytes,
                                std::size_t wordIndex,
                                std::uint32_t expectedAnchorWord,
                                std::uint32_t value) {
    constexpr std::size_t kTaskHeaderWords = 12u;
    const std::size_t relByte = wordIndex * sizeof(std::uint32_t);
    if (wordIndex >= kTaskHeaderWords ||
        relByte + sizeof(std::uint32_t) > bytes ||
        offset + relByte + sizeof(std::uint32_t) > stream.size()) {
        throw std::logic_error(
            "H14 norm task header word offset is out of bounds");
    }
    const std::uint32_t current = loadLE32(stream, offset + relByte);
    if (current != expectedAnchorWord) {
        throw std::logic_error(
            "H14 norm anchor task header word does not match expected layout");
    }
    storeLE32(stream, offset + relByte, value);
}

void patchLayerNormEpsilon(Program &program, std::uint16_t epsilonBits) {
    if (epsilonBits == 0x00a8u) return;
    std::size_t matchedOffset = 0;
    std::size_t matches = 0;
    for (std::uint32_t task = 0; task != program.taskCount; ++task) {
        const auto span = h14TaskSpan(program.taskStream, task);
        std::size_t word = 0;
        if (findH14RegisterOffset(program.taskStream, span.first, span.second,
                                  0x908, word) &&
            loadLE32(program.taskStream, word) == 0x3c0000a8u) {
            matchedOffset = word;
            ++matches;
        }
    }
    if (matches != 1)
        throw std::logic_error(
            "H14 layer_norm stream does not carry a unique 0x908 epsilon word");
    storeLE32(program.taskStream, matchedOffset,
              0x3c000000u | static_cast<std::uint32_t>(epsilonBits));
}

/// Generic H14 last-axis (axis=3, axisMask=0x08) LayerNorm on {1, 1, W} for
/// power-of-two widths 32..2048. Verified word-for-word against all 3 decoded
/// {1, 1, 64/128/512} oracles (3 tasks, 101 words, udw=0).
const OracleNormTemplate *genericLastAxisLayerNormAnchor(
    NormOperation operation, NormShape shape) {
    if (operation != NormOperation::LayerNorm || shape.axisMask != 0x08u ||
        !shape.keepDims)
        return nullptr;
    if (!sameShape(shape.input, shape.output)) return nullptr;
    if (shape.input.channels != 1u || shape.input.height != 1u) return nullptr;
    const std::uint32_t w = shape.input.width;
    if (!isPowerOfTwo(w) || w < 32u || w > 2048u) return nullptr;
    const NormShape anchorShape{{1, 1, 512}, {1, 1, 512}, 0x08u, true};
    const auto *anchor = normTemplate(NormOperation::LayerNorm, anchorShape);
    return (anchor && anchor->taskCount == 3u) ? anchor : nullptr;
}

Program genericLastAxisLayerNormProgram(const OracleNormTemplate &anchor,
                                        NormShape shape,
                                        std::uint16_t epsilonBits) {
    Program program = streamProgram(anchor.text, anchor.textWords,
                                    anchor.taskCount, anchor.programRecordCount,
                                    anchor.unresolvedDescriptorWord);
    const std::uint32_t w = shape.input.width;
    const std::uint32_t log2W = exactLog2(w);
    const std::uint32_t dims = 0x10000u | w;
    const std::uint32_t wBytes = w * 2u;
    const std::uint32_t invW = fp32Bits(1.0f / static_cast<float>(w));

    const auto [t0Off, t0Bytes] = h14TaskSpan(program.taskStream, 0);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x030, log2W);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x50c, wBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x510, wBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x514, wBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x518, wBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x90c, invW);

    const auto [t1Off, t1Bytes] = h14TaskSpan(program.taskStream, 1);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x030, log2W);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x90c, invW);

    const auto [t2Off, t2Bytes] = h14TaskSpan(program.taskStream, 2);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x030, log2W);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x534, wBytes + 0x40u);

    patchLayerNormEpsilon(program, epsilonBits);
    program.constants = normConstants(anchor.constants, anchor.constantBytes);
    program.scratchDescriptorWord = anchor.scratchDescriptorWord;
    program.inputs = {elementwiseTensor(5, shape.input)};
    program.output = elementwiseTensor(4, shape.output);
    return program;
}

/// Generic H14 last-axis (axis=3, axisMask=0x08) Softmax on {1, 1, W} for
/// power-of-two widths 128..2048. Verified word-for-word against both decoded
/// {1, 1, 128/512} oracles (5 tasks, 181 words, udw=0).
const OracleNormTemplate *genericLastAxisVectorSoftmaxAnchor(
    NormOperation operation, NormShape shape) {
    if (operation != NormOperation::Softmax || shape.axisMask != 0x08u ||
        !shape.keepDims)
        return nullptr;
    if (!sameShape(shape.input, shape.output)) return nullptr;
    if (shape.input.channels != 1u || shape.input.height != 1u) return nullptr;
    const std::uint32_t w = shape.input.width;
    if (!isPowerOfTwo(w) || w < 128u || w > 2048u) return nullptr;
    const NormShape anchorShape{{1, 1, 512}, {1, 1, 512}, 0x08u, true};
    const auto *anchor = normTemplate(NormOperation::Softmax, anchorShape);
    return (anchor && anchor->taskCount == 5u) ? anchor : nullptr;
}

Program genericLastAxisVectorSoftmaxProgram(const OracleNormTemplate &anchor,
                                            NormShape shape) {
    Program program = streamProgram(anchor.text, anchor.textWords,
                                    anchor.taskCount, anchor.programRecordCount,
                                    anchor.unresolvedDescriptorWord);
    const std::uint32_t w = shape.input.width;
    const std::uint32_t log2W = exactLog2(w);
    const std::uint32_t dims = 0x10000u | w;
    const std::uint32_t wBytes = w * 2u;
    const std::uint32_t bufBytes = wBytes + 0x10u;

    const auto [t0Off, t0Bytes] = h14TaskSpan(program.taskStream, 0);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x030, log2W);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x508, bufBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x50c, wBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x510, wBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x514, wBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x518, wBytes);

    const auto [t1Off, t1Bytes] = h14TaskSpan(program.taskStream, 1);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x508, bufBytes);

    const auto [t2Off, t2Bytes] = h14TaskSpan(program.taskStream, 2);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x014, dims);

    const auto [t3Off, t3Bytes] = h14TaskSpan(program.taskStream, 3);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x030, log2W);

    const auto [t4Off, t4Bytes] = h14TaskSpan(program.taskStream, 4);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x030, log2W);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x534, bufBytes);

    program.constants = normConstants(anchor.constants, anchor.constantBytes);
    program.scratchDescriptorWord = anchor.scratchDescriptorWord;
    program.inputs = {elementwiseTensor(5, shape.input)};
    program.output = elementwiseTensor(4, shape.output);
    return program;
}

/// Generic H14 last-axis (axis=3, axisMask=0x08) Softmax on {C, 1, W} for
/// W in {32, 64, 128} and C in {8} U {16*k} within the proven 16 KiB zero-UDW
/// envelope (C * W * 2 <= 0x4000). Verified word-for-word against all 5
/// decoded {8/32/64, 1, 32/64/128} oracles (5 tasks, 193 words, udw=0).
const OracleNormTemplate *genericLastAxisChannelSoftmaxAnchor(
    NormOperation operation, NormShape shape) {
    if (operation != NormOperation::Softmax || shape.axisMask != 0x08u ||
        !shape.keepDims)
        return nullptr;
    if (!sameShape(shape.input, shape.output)) return nullptr;
    if (shape.input.height != 1u) return nullptr;
    const std::uint32_t c = shape.input.channels;
    const std::uint32_t w = shape.input.width;
    if (w != 32u && w != 64u && w != 128u) return nullptr;
    if (c != 8u && (c < 16u || c % 16u != 0u)) return nullptr;
    if (static_cast<std::uint64_t>(c) * w * 2u > 0x4000u) return nullptr;
    const NormShape anchorShape{{64, 1, 128}, {64, 1, 128}, 0x08u, true};
    const auto *anchor = normTemplate(NormOperation::Softmax, anchorShape);
    return (anchor && anchor->taskCount == 5u) ? anchor : nullptr;
}

Program genericLastAxisChannelSoftmaxProgram(const OracleNormTemplate &anchor,
                                             NormShape shape) {
    Program program = streamProgram(anchor.text, anchor.textWords,
                                    anchor.taskCount, anchor.programRecordCount,
                                    anchor.unresolvedDescriptorWord);
    const std::uint32_t c = shape.input.channels;
    const std::uint32_t w = shape.input.width;
    const std::uint32_t log2W = exactLog2(w);
    const std::uint32_t s = 7u - log2W;
    const std::uint32_t dims = 0x10000u | w;
    const std::uint32_t wBytes = w * 2u;
    const std::uint32_t cwBytes = c * wBytes;
    const std::uint32_t redBytes =
        std::max<std::uint32_t>(16u, (c * 2u + 15u) & ~15u);
    const std::uint32_t totalBytes = cwBytes + redBytes;
    const std::uint32_t t1Reg30 = (s << 4u) | log2W;
    // Task 2 header word 7 selects the channel-tile mode (0x40001 for c<=8,
    // 0x50001 for c>8; the c=64, w=128 anchor carries 0x50001).
    const std::uint32_t t2Hdr7 = c <= 8u ? 0x40001u : 0x50001u;
    // Task 2 reg 0x038 packs the width-reduction shift s = 7 - log2(W) into
    // nibbles [19:16], [15:12], and [11:8] atop the channel-tile mode base
    // (0x180001 for c<=8, 0x200001 for c>8).
    const std::uint32_t t2Reg38 =
        (c <= 8u ? 0x180001u : 0x200001u) | (s << 16u) | (s << 12u) | (s << 8u);

    const auto [t0Off, t0Bytes] = h14TaskSpan(program.taskStream, 0);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x00c, c);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x010, c);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x030, log2W);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x508, totalBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x50c, wBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x510, cwBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x514, cwBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x518, cwBytes);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x111c, wBytes);

    const auto [t1Off, t1Bytes] = h14TaskSpan(program.taskStream, 1);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x00c, c);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x010, c);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x030, t1Reg30);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x508, totalBytes);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x50c, wBytes);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x534, redBytes);
    patchH14NormRegister(program.taskStream, t1Off, t1Bytes, 0x538, wBytes);

    const auto [t2Off, t2Bytes] = h14TaskSpan(program.taskStream, 2);
    patchH14NormTaskHeaderWord(program.taskStream, t2Off, t2Bytes, 7, 0x50001u,
                               t2Hdr7);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x00c, c);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x010, c);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x038, t2Reg38);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x508, redBytes);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x50c, wBytes);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x534, redBytes);
    patchH14NormRegister(program.taskStream, t2Off, t2Bytes, 0x538, wBytes);

    const auto [t3Off, t3Bytes] = h14TaskSpan(program.taskStream, 3);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x00c, c);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x010, c);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x030, log2W);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x508, redBytes);
    patchH14NormRegister(program.taskStream, t3Off, t3Bytes, 0x50c, wBytes);

    const auto [t4Off, t4Bytes] = h14TaskSpan(program.taskStream, 4);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x000, dims);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x00c, c);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x010, c);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x014, dims);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x030, log2W);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x51c, redBytes);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x520, wBytes);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x534, totalBytes);
    patchH14NormRegister(program.taskStream, t4Off, t4Bytes, 0x1514, wBytes);

    program.constants = normConstants(anchor.constants, anchor.constantBytes);
    program.scratchDescriptorWord = anchor.scratchDescriptorWord;
    program.inputs = {elementwiseTensor(5, shape.input)};
    program.output = elementwiseTensor(4, shape.output);
    return program;
}

/// Generic H14 last-axis (axis=3, axisMask=0x08) Reduce{Sum,Mean,Max} on
/// {C, 1, W} -> {C, 1, 1} for W in {64, 128} and C >= 8 (multiple of 8) within
/// the proven 8 KiB zero-UDW envelope (C * W * 2 <= 0x2000). Verified
/// word-for-word against all 9 decoded {8/64, 1, 64} and {8, 1, 128} oracles.
const OracleNormTemplate *genericLastAxisReduceAnchor(NormOperation operation,
                                                      NormShape shape) {
    if (operation != NormOperation::ReduceSum &&
        operation != NormOperation::ReduceMean &&
        operation != NormOperation::ReduceMax)
        return nullptr;
    if (shape.axisMask != 0x08u || !shape.keepDims) return nullptr;
    if (shape.input.height != 1u) return nullptr;
    const std::uint32_t c = shape.input.channels;
    const std::uint32_t w = shape.input.width;
    if (w != 64u && w != 128u) return nullptr;
    if (c < 8u || c % 8u != 0u) return nullptr;
    if (!sameShape(shape.output, ElementwiseShape{c, 1u, 1u})) return nullptr;
    if (static_cast<std::uint64_t>(c) * w * 2u > 0x2000u) return nullptr;
    const std::uint32_t anchorC = w == 64u ? 64u : 8u;
    const NormShape anchorShape{{anchorC, 1u, w}, {anchorC, 1u, 1u}, 0x08u, true};
    const auto *anchor = normTemplate(operation, anchorShape);
    return (anchor && anchor->taskCount == 1u) ? anchor : nullptr;
}

Program genericLastAxisReduceProgram(const OracleNormTemplate &anchor,
                                     NormShape shape) {
    Program program = streamProgram(anchor.text, anchor.textWords,
                                    anchor.taskCount, anchor.programRecordCount,
                                    anchor.unresolvedDescriptorWord);
    const std::uint32_t c = shape.input.channels;
    const std::uint32_t w = shape.input.width;
    const std::uint32_t r514 = w == 64u ? c * 0x80u : c * 0x40u;
    const std::uint32_t r510 = r514 + peNormBankPad(r514);
    // r534 is a bank-quarter-scaled copy of r510 on w=128. Both relations are
    // measured, not fitted: r534 == r510 in the decoded {1,1,64}, {8,1,64},
    // and {64,1,64} oracles, and r534 == 4 * r510 in the decoded {1,1,128}
    // (0x40 -> 0x100) and {8,1,128} (0x210 -> 0x840) oracles.
    const std::uint32_t r534 = w == 64u ? r510 : r510 * 4u;

    const auto [t0Off, t0Bytes] = h14TaskSpan(program.taskStream, 0);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x00c, c);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x010, c);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x510, r510);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x514, r514);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x518, r514);
    patchH14NormRegister(program.taskStream, t0Off, t0Bytes, 0x534, r534);

    program.constants = normConstants(anchor.constants, anchor.constantBytes);
    program.scratchDescriptorWord = anchor.scratchDescriptorWord;
    program.inputs = {elementwiseTensor(5, shape.input)};
    program.output = elementwiseTensor(4, shape.output);
    return program;
}

void setH14TaskHeaderWord(std::vector<std::uint8_t> &stream, std::uint32_t task,
                          std::size_t wordIndex, std::uint32_t value) {
    const auto span = h14TaskSpan(stream, task);
    if (wordIndex >= 8 || span.second < 32)
        throw std::logic_error("H14 task header word index out of range");
    storeLE32(stream, span.first + wordIndex * sizeof(std::uint32_t), value);
}

void setH14TaskRegister(std::vector<std::uint8_t> &stream, std::uint32_t task,
                        std::uint32_t address, std::uint32_t value) {
    const auto span = h14TaskSpan(stream, task);
    const auto offset = h14RegisterOffset(stream, span.first, span.second,
                                          address);
    storeLE32(stream, offset, value);
}

/// Generic H14 normalization covers every {c, 1, 1} -> {c, 1, 1} surface
/// (keepDims=true, 16 <= c <= 16384, c % 16 == 0) across the three families
/// whose 7 decoded templates (c in {64..4096}) interpolate bit-exactly from
/// their c=512 base stream: LayerNorm (axisMask 0x02 and 0x0e) and Softmax
/// (axisMask 0x02).
bool genericNormShape(NormOperation operation, NormShape shape) {
    if (!shape.keepDims || !sameShape(shape.input, shape.output)) return false;
    if (shape.input.height != 1 || shape.input.width != 1) return false;
    const std::uint32_t channels = shape.input.channels;
    if (channels < 16 || channels > 16384 || (channels % 16) != 0) return false;
    const bool supportedFamily =
        (operation == NormOperation::LayerNorm &&
         (shape.axisMask == 0x02u || shape.axisMask == 0x0eu)) ||
        (operation == NormOperation::Softmax && shape.axisMask == 0x02u);
    if (!supportedFamily) return false;
    const NormShape base{{512, 1, 1}, {512, 1, 1}, shape.axisMask, true};
    return normTemplate(operation, base) != nullptr;
}

Program genericNormProgram(NormOperation operation, NormShape shape) {
    const NormShape baseShape{{512, 1, 1}, {512, 1, 1}, shape.axisMask, true};
    const auto *source = normTemplate(operation, baseShape);
    if (!source)
        throw std::invalid_argument(
            "H14 normalization lacks the decoded c512 base template");
    const std::uint32_t c = shape.input.channels;
    const std::uint32_t udw = (c * 9u) / 2048u;
    const std::uint32_t invC = fp32Bits(1.0f / static_cast<float>(c));
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount, udw);
    auto &stream = program.taskStream;
    if (operation == NormOperation::LayerNorm && shape.axisMask == 0x02u) {
        // Decoded Apple H14 oracles (c in {64..4096}): L2 footprint matches
        // r508/r534 = c*2 + 0x40 (fp16 activation + 64B header/stats), and
        // r030 = clamp(ceilLog2(c), 4, 9) saturates at 9 for c >= 512
        // (observed in decoded oracles at c=512, 1024, 2048, 4096).
        const std::uint32_t mask = normL2Mask(c * 2u + 0x40u);
        const std::uint32_t r30 = std::clamp(ceilLog2U32(c), 4u, 9u);
        setH14TaskHeaderWord(stream, 0, 1, udw);
        setH14TaskHeaderWord(stream, 0, 6, mask);
        setH14TaskRegister(stream, 0, 0x00c, c);
        setH14TaskRegister(stream, 0, 0x010, c);
        setH14TaskRegister(stream, 0, 0x508, c * 2u + 0x40u);
        setH14TaskRegister(stream, 0, 0x510, c * 16u + 0x20u);
        setH14TaskRegister(stream, 0, 0x514, c * 16u);
        setH14TaskRegister(stream, 0, 0x518, c * 16u);
        for (std::uint32_t task = 1; task <= 3; ++task) {
            setH14TaskHeaderWord(stream, task, 6, mask);
            setH14TaskRegister(stream, task, 0x000, 0x10000u | c);
            setH14TaskRegister(stream, task, 0x014, 0x10000u | c);
            setH14TaskRegister(stream, task, 0x030, r30);
        }
        setH14TaskRegister(stream, 1, 0x90c, invC);
        setH14TaskRegister(stream, 2, 0x90c, invC);
        setH14TaskHeaderWord(stream, 4, 1, (c * 15u) / 8192u);
        setH14TaskRegister(stream, 4, 0x00c, c);
        setH14TaskRegister(stream, 4, 0x010, c);
        setH14TaskRegister(stream, 4, 0x534, c * 2u + 0x40u);
        program.scratchDescriptorWord = 0;
    } else if (operation == NormOperation::LayerNorm &&
               shape.axisMask == 0x0eu) {
        // Decoded Apple H14 oracles (c in {64..4096}): L2 footprint matches
        // r534 = c*16 + 0x60 (16B/channel tile stride + 96B scratch/stats).
        const std::uint32_t mask = normL2Mask(c * 16u + 0x60u);
        setH14TaskHeaderWord(stream, 0, 1, (c * 15u) / 8192u);
        setH14TaskHeaderWord(stream, 0, 6, mask);
        setH14TaskRegister(stream, 0, 0x000, (c << 16) | 1u);
        setH14TaskRegister(stream, 0, 0x014, (c << 16) | 1u);
        setH14TaskRegister(stream, 0, 0x90c, invC);
        setH14TaskHeaderWord(stream, 1, 6, mask);
        setH14TaskRegister(stream, 1, 0x000, (c << 16) | 1u);
        setH14TaskRegister(stream, 1, 0x014, (c << 16) | 1u);
        setH14TaskRegister(stream, 1, 0x02c, c);
        setH14TaskRegister(stream, 1, 0x90c, invC);
        setH14TaskHeaderWord(stream, 2, 1, udw);
        setH14TaskRegister(stream, 2, 0x00c, c);
        setH14TaskRegister(stream, 2, 0x010, c);
        setH14TaskRegister(stream, 2, 0x510, c * 16u + 0x20u);
        setH14TaskRegister(stream, 2, 0x514, c * 16u);
        setH14TaskRegister(stream, 2, 0x518, c * 16u);
        setH14TaskRegister(stream, 2, 0x534, c * 16u + 0x60u);
        program.scratchDescriptorWord = c * 64u;
    } else if (operation == NormOperation::Softmax &&
               shape.axisMask == 0x02u) {
        // Decoded Apple H14 oracles (c in {64..4096}): tasks 0/1 L2 footprint
        // matches r508 = c*18 + 0x10 (16B/ch tile + 2B/ch exp buffer + 16B);
        // tasks 2/3 L2 footprint matches c*16 (16B/ch tile without exp buffer).
        const std::uint32_t maskHi = normL2Mask(c * 18u + 0x10u);
        const std::uint32_t maskLo = normL2Mask(c * 16u);
        setH14TaskHeaderWord(stream, 0, 1, udw);
        setH14TaskHeaderWord(stream, 0, 6, maskHi);
        setH14TaskRegister(stream, 0, 0x00c, c);
        setH14TaskRegister(stream, 0, 0x028, (c << 16) | 0x4001u);
        setH14TaskRegister(stream, 0, 0x508, c * 18u + 0x10u);
        setH14TaskRegister(stream, 0, 0x510, c * 16u);
        setH14TaskRegister(stream, 0, 0x514, c * 16u);
        setH14TaskRegister(stream, 0, 0x518, c * 16u);
        setH14TaskHeaderWord(stream, 1, 1, c / 2048u);
        setH14TaskHeaderWord(stream, 1, 6, maskHi);
        setH14TaskRegister(stream, 1, 0x00c, c);
        setH14TaskRegister(stream, 1, 0x010, c);
        setH14TaskRegister(stream, 1, 0x508, c * 18u + 0x10u);
        setH14TaskRegister(stream, 1, 0x534, c * 16u + 0x10u);
        setH14TaskHeaderWord(stream, 2, 1, (c * 3u) / 4096u);
        setH14TaskHeaderWord(stream, 2, 6, maskLo);
        setH14TaskRegister(stream, 2, 0x000, 0x10000u | c);
        setH14TaskRegister(stream, 2, 0x014, 0x10000u | c);
        setH14TaskRegister(stream, 2, 0x508, c * 16u + 0x10u);
        setH14TaskHeaderWord(stream, 3, 1, c / 2048u);
        setH14TaskHeaderWord(stream, 3, 6, maskLo);
        setH14TaskRegister(stream, 3, 0x00c, c);
        setH14TaskHeaderWord(stream, 4, 1, (c * 15u) / 8192u);
        setH14TaskRegister(stream, 4, 0x00c, c);
        setH14TaskRegister(stream, 4, 0x010, c);
        setH14TaskRegister(stream, 4, 0x534, c * 16u + 0x10u);
        program.scratchDescriptorWord = 0;
    } else {
        throw std::invalid_argument(
            "H14 normalization geometry is outside the decoded parity envelope");
    }
    program.constants = normConstants(source->constants, source->constantBytes);
    program.inputs = {elementwiseTensor(5, shape.input)};
    program.output = elementwiseTensor(4, shape.output);
    return program;
}

} // namespace

bool supportsNormParity(NormOperation operation, NormShape shape,
                        std::uint16_t epsilonBits) {
    if (operation == NormOperation::LayerNorm &&
        !isPositiveFiniteFp16(epsilonBits))
        return false;
    return normTemplate(operation, shape) != nullptr ||
           genericReduceShape(operation, shape) ||
           genericSpatialNormAnchor(operation, shape) != nullptr ||
           genericLastAxisLayerNormAnchor(operation, shape) != nullptr ||
           genericLastAxisVectorSoftmaxAnchor(operation, shape) != nullptr ||
           genericLastAxisChannelSoftmaxAnchor(operation, shape) != nullptr ||
           genericLastAxisReduceAnchor(operation, shape) != nullptr ||
           genericNormShape(operation, shape);
}

Program encodeNormParity(NormOperation operation, NormShape shape,
                         std::uint16_t epsilonBits) {
    if (operation == NormOperation::LayerNorm &&
        !isPositiveFiniteFp16(epsilonBits))
        throw std::invalid_argument(
            "H14 layer_norm epsilon must be a positive finite fp16 value");
    Program program;
    if (const auto *source = normTemplate(operation, shape)) {
        program = streamProgram(source->text, source->textWords,
                                source->taskCount,
                                source->programRecordCount,
                                source->unresolvedDescriptorWord);
        program.constants = normConstants(source->constants, source->constantBytes);
        program.scratchDescriptorWord = source->scratchDescriptorWord;
        program.inputs = {elementwiseTensor(5, source->input)};
        program.output = elementwiseTensor(4, source->output);
    } else if (genericReduceShape(operation, shape)) {
        return genericReduceProgram(operation, shape);
    } else if (genericSpatialNormAnchor(operation, shape) != nullptr) {
        program = genericSpatialNormProgram(operation, shape);
    } else if (const auto *anchor =
                   genericLastAxisLayerNormAnchor(operation, shape)) {
        return genericLastAxisLayerNormProgram(*anchor, shape, epsilonBits);
    } else if (const auto *anchor =
                   genericLastAxisVectorSoftmaxAnchor(operation, shape)) {
        return genericLastAxisVectorSoftmaxProgram(*anchor, shape);
    } else if (const auto *anchor =
                   genericLastAxisChannelSoftmaxAnchor(operation, shape)) {
        return genericLastAxisChannelSoftmaxProgram(*anchor, shape);
    } else if (const auto *anchor =
                   genericLastAxisReduceAnchor(operation, shape)) {
        return genericLastAxisReduceProgram(*anchor, shape);
    } else if (genericNormShape(operation, shape)) {
        program = genericNormProgram(operation, shape);
    } else {
        throw std::invalid_argument(
            "H14 normalization geometry is outside the decoded parity envelope "
            "(op=" + std::to_string(static_cast<unsigned>(operation)) +
            ", in=" + std::to_string(shape.input.channels) + "x" +
            std::to_string(shape.input.height) + "x" +
            std::to_string(shape.input.width) +
            ", out=" + std::to_string(shape.output.channels) + "x" +
            std::to_string(shape.output.height) + "x" +
            std::to_string(shape.output.width) +
            ", axisMask=" + std::to_string(shape.axisMask) +
            ", keepDims=" + std::to_string(shape.keepDims ? 1u : 0u) + ")");
    }
    if (operation == NormOperation::LayerNorm)
        patchLayerNormEpsilon(program, epsilonBits);
    return program;
}

std::vector<std::uint8_t> encodeANEC(const Program &program) {
    const auto sizes = taskSizes(program.taskStream);
    if (sizes.size() != program.taskCount || sizes.front() != program.firstTaskBytes)
        throw std::invalid_argument("H14 ANEC task metadata does not match its stream");
    if (program.constantOffsetBytes < program.taskStream.size() ||
        program.constantOffsetBytes % 0x40)
        throw std::invalid_argument("H14 ANEC constant offset is invalid");
    if (program.inputs.empty() || program.inputs.size() > 3)
        throw std::invalid_argument("H14 ANEC requires one to three input tensors");

    const auto constantsSize = static_cast<std::uint64_t>(program.constants.size());
    const auto contentSize = checkedAdd(program.constantOffsetBytes, constantsSize,
                                        "ANEC content size overflows");
    if (contentSize > std::numeric_limits<std::size_t>::max() - headerBytes)
        throw std::invalid_argument("ANEC output size overflows");

    std::array<std::uint32_t, channelCount> tiles{};
    tiles[0] = tileCount(contentSize, "ANEC content tile count overflows");
    if (program.scratchAllocationBytes)
        tiles[3] = tileCount(program.scratchAllocationBytes, "scratch tile count overflows");
    std::array<std::uint64_t, channelCount * tensorFields> layouts{};
    auto surface = [&](const TensorLayout &tensor, std::uint32_t canonicalIndex) {
        const auto slot = tensor.index;
        if (slot != canonicalIndex || tiles[slot])
            throw std::invalid_argument("invalid or duplicate ANEC surface BAR");
        validateTensor(tensor, "allocation does not cover surface");
        tiles[slot] = tileCount(tensor.allocationBytes, "surface tile count overflows");
        std::copy(tensor.nchw.begin(), tensor.nchw.end(), layouts.begin() + slot * tensorFields);
    };
    surface(program.output, 4);
    for (std::size_t index = 0; index < program.inputs.size(); ++index)
        surface(program.inputs[index], static_cast<std::uint32_t>(5 + index));

    std::vector<std::uint8_t> anec;
    anec.reserve(headerBytes + static_cast<std::size_t>(contentSize));
    appendLE(anec, contentSize, 8);
    appendLE(anec, program.firstTaskBytes, 4);
    appendLE(anec, program.taskCount, 4);
    appendLE(anec, program.taskStream.size(), 8);
    appendLE(anec, constantsSize, 8);
    appendLE(anec, program.inputs.size(), 4);
    appendLE(anec, 1, 4);
    for (const auto tile : tiles) appendLE(anec, tile, 4);
    for (const auto field : layouts) appendLE(anec, field, 8);
    if (anec.size() != headerFieldsBytes)
        throw std::logic_error("ANEC header layout changed");
    anec.resize(headerBytes, 0);
    anec.insert(anec.end(), program.taskStream.begin(), program.taskStream.end());
    anec.resize(headerBytes + program.constantOffsetBytes, 0);
    anec.insert(anec.end(), program.constants.begin(), program.constants.end());
    return anec;
}

namespace {

const OracleConvTemplate *convTemplate(ConvShape shape) {
    for (const auto &candidate : kConvTasks)
        if (candidate.kernel == shape.kernel &&
            candidate.kernelWidth == shape.kernelWidth &&
            candidate.stride == shape.stride &&
            candidate.groups == shape.groups && candidate.bias == shape.bias &&
            sameShape(candidate.input, shape.input) &&
            sameShape(candidate.output, shape.output)) return &candidate;
    return nullptr;
}

std::uint64_t alignUp(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

/// Apple's convolution surface. The row is the width padded to 64 bytes, not
/// merely floored at it: a `pad_type="valid"` result 62 columns wide takes a
/// 128-byte row, which is what the decoded oracles record.
TensorLayout convTensor(std::uint32_t index, ElementwiseShape shape) {
    const std::uint64_t row =
        alignUp(static_cast<std::uint64_t>(shape.width) * 2, 64);
    const std::uint64_t plane = row * shape.height;
    const std::uint64_t element = plane * shape.channels;
    return {index, {1, shape.channels, shape.height, shape.width, plane, row},
            alignTile(element)};
}

/// How Apple splits the output channels into halfword interleave widths.
///
/// Every plane group holds 16 planes, so the channels are consumed in chunks
/// of `16 * lanes`, where `lanes` is the largest power of two at or below
/// `outputs / 16` and at most the cap: 32 for an input surface of 8 or fewer
/// pixels per side and 16 above it. 768 outputs at cap 32 is the case that
/// proves the split -- 512 channels interleave 32 wide, the remaining 256
/// interleave 16 wide -- and known-weight probes pin the cap's boundary
/// between 8 and 9 pixels.
std::vector<std::uint32_t> laneChunks(std::uint32_t outputs, std::uint32_t cap) {
    std::vector<std::uint32_t> chunks;
    std::uint32_t remaining = outputs;
    while (remaining) {
        std::uint32_t lanes = 1;
        if (remaining >= 16) {
            lanes = cap;
            while (lanes > remaining / 16) lanes /= 2;
        }
        chunks.push_back(lanes);
        remaining -= 16 * lanes;
    }
    return chunks;
}

std::uint32_t laneCap(ElementwiseShape input) {
    return std::max(input.height, input.width) <= 8 ? 32 : 16;
}

void putHalfword(std::vector<std::uint8_t> &bytes, std::size_t offset,
                 const std::uint8_t *source) {
    bytes[offset] = source[0];
    bytes[offset + 1] = source[1];
}

/// Apple's dense convolution section. A plane interleaves `lanes` output
/// channels at halfword granularity over `reduction` rows, preceded by one
/// bias row when the convolution has a bias; 16 plane groups follow, each
/// holding one plane per chunk. A grouped convolution pads every plane to 64
/// bytes and a groups-1 convolution pads only the plane group.
std::vector<std::uint8_t> packConvDense(std::uint32_t reduction,
                                        const std::vector<std::uint32_t> &chunks,
                                        const std::uint8_t *weights,
                                        const std::uint8_t *bias,
                                        bool planePadding) {
    const std::uint64_t rows = reduction + (bias ? 1 : 0);
    std::vector<std::uint64_t> planeBytes;
    planeBytes.reserve(chunks.size());
    for (const auto lanes : chunks) {
        const std::uint64_t span = rows * lanes * 2;
        planeBytes.push_back(planePadding ? alignUp(span, 64) : span);
    }
    std::uint64_t total = 0;
    for (const auto span : planeBytes) total += span;
    const std::uint64_t groupBytes = alignUp(total, 64);
    std::vector<std::uint8_t> packed(groupBytes * 16, 0);
    std::uint32_t start = 0;
    for (std::size_t chunk = 0; chunk != chunks.size(); ++chunk) {
        const std::uint32_t lanes = chunks[chunk];
        std::uint64_t offset = 0;
        for (std::size_t earlier = 0; earlier != chunk; ++earlier)
            offset += planeBytes[earlier];
        for (std::uint32_t group = 0; group != 16; ++group) {
            for (std::uint32_t lane = 0; lane != lanes; ++lane) {
                const std::uint32_t column = start + group * lanes + lane;
                std::size_t cursor = static_cast<std::size_t>(
                    group * groupBytes + offset + lane * 2);
                if (bias) {
                    putHalfword(packed, cursor, bias + column * 2);
                    cursor += lanes * 2;
                }
                const std::uint8_t *source =
                    weights + static_cast<std::size_t>(column) * reduction * 2;
                for (std::uint32_t row = 0; row != reduction; ++row) {
                    putHalfword(packed, cursor, source);
                    cursor += lanes * 2;
                    source += 2;
                }
            }
        }
        start += 16 * lanes;
    }
    return packed;
}

/// Apple's depthwise section: 16 lanes, each holding `outputs / 16` channels
/// back to back with no padding between them and the lane padded to 64 bytes.
/// A bias precedes each channel's taps.
std::vector<std::uint8_t> packConvDepthwise(std::uint32_t taps,
                                            std::uint32_t outputs,
                                            const std::uint8_t *weights,
                                            const std::uint8_t *bias) {
    const std::uint32_t lanes = std::min<std::uint32_t>(16, outputs);
    const std::uint32_t slots = outputs / lanes;
    const std::uint64_t rows = taps + (bias ? 1 : 0);
    const std::uint64_t laneBytes = alignUp(slots * rows * 2, 64);
    std::vector<std::uint8_t> packed(laneBytes * lanes, 0);
    for (std::uint32_t column = 0; column != outputs; ++column) {
        std::size_t cursor = static_cast<std::size_t>(
            (column % lanes) * laneBytes + (column / lanes) * rows * 2);
        if (bias) {
            putHalfword(packed, cursor, bias + column * 2);
            cursor += 2;
        }
        const std::uint8_t *source =
            weights + static_cast<std::size_t>(column) * taps * 2;
        for (std::uint32_t tap = 0; tap != taps; ++tap)
            putHalfword(packed, cursor + tap * 2, source + tap * 2);
    }
    return packed;
}

struct PackedStridedConv {
    std::vector<std::uint8_t> bytes;
    std::vector<std::uint32_t> planeBytes;
};

struct ConvBufferSpec {
    std::uint32_t taps;
    std::uint32_t reduction;
};

ConvBufferSpec validateConvBuffers(ConvShape shape, const std::uint8_t *weights,
                                   std::size_t weightBytes,
                                   const std::uint8_t *bias,
                                   std::size_t biasBytes) {
    const std::uint32_t taps = shape.kernel * shape.kernelWidth;
    if (!shape.groups || shape.input.channels % shape.groups ||
        shape.output.channels % shape.groups)
        throw std::invalid_argument(
            "H14 convolution groups must divide both channel counts");
    const std::uint32_t reduction = shape.input.channels / shape.groups * taps;
    if (!weights || weightBytes !=
            static_cast<std::size_t>(shape.output.channels) * reduction * 2)
        throw std::invalid_argument(
            "H14 convolution requires Cout * Cin / groups * kh * kw fp16 weights");
    if (shape.bias != (bias != nullptr) ||
        (bias && biasBytes != static_cast<std::size_t>(shape.output.channels) * 2))
        throw std::invalid_argument(
            "H14 convolution bias must hold one fp16 value per output channel");
    return {taps, reduction};
}

/// Apple's stride-2 section, which skips zero weights.
///
/// A plane holds the plane's `lanes` bias halfwords when the convolution has
/// a bias, a 16-bit count of the body bytes, one zero lead byte, then one row
/// per reduction step. A row carries, per group of eight lanes, a mask byte
/// whose bit `l` marks a lane whose weight is not zero, a zero byte, and the
/// marked lanes' halfwords, and closes with `lanes / 2 - 2` zero bytes -- the
/// H13 body with the lead byte hoisted and the mask byte padded, which counts
/// the same. Both signed zeros count as zero, so the section's size depends on
/// the weight values.
PackedStridedConv packConvStrided(std::uint32_t reduction,
                                  const std::vector<std::uint32_t> &chunks,
                                  const std::uint8_t *weights,
                                  const std::uint8_t *bias) {
    PackedStridedConv result;
    std::uint32_t start = 0;
    for (const auto lanes : chunks) {
        const std::uint32_t padding = lanes >= 4 ? lanes / 2 - 2 : 0;
        for (std::uint32_t group = 0; group != 16; ++group) {
            const std::uint32_t first = start + group * lanes;
            std::vector<std::uint8_t> body;
            std::size_t count = 0;
            body.push_back(0);
            for (std::uint32_t row = 0; row != reduction; ++row) {
                ++count;
                for (std::uint32_t base = 0; base < lanes; base += 8) {
                    const std::uint32_t end = std::min(base + 8, lanes);
                    std::uint8_t mask = 0;
                    std::vector<std::uint8_t> values;
                    for (std::uint32_t lane = base; lane != end; ++lane) {
                        const std::uint8_t *value = weights +
                            (static_cast<std::size_t>(first + lane) * reduction +
                             row) * 2;
                        if (value[0] || (value[1] & 0x7f)) {
                            mask |= static_cast<std::uint8_t>(1u << (lane - base));
                            values.push_back(value[0]);
                            values.push_back(value[1]);
                        }
                    }
                    body.push_back(mask);
                    body.push_back(0);
                    count += 1 + values.size();
                    body.insert(body.end(), values.begin(), values.end());
                }
                body.insert(body.end(), padding, 0);
                count += padding;
            }
            if (count > 0xffff)
                throw std::invalid_argument(
                    "H14 strided convolution plane exceeds a 16-bit body count");
            std::vector<std::uint8_t> plane;
            if (bias)
                plane.insert(plane.end(), bias + first * 2,
                             bias + (first + lanes) * 2);
            plane.push_back(static_cast<std::uint8_t>(count));
            plane.push_back(static_cast<std::uint8_t>(count >> 8));
            plane.insert(plane.end(), body.begin(), body.end());
            plane.resize(alignUp(plane.size(), 64), 0);
            if (plane.size() > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument(
                    "H14 strided convolution plane size overflows 32 bits");
            result.planeBytes.push_back(static_cast<std::uint32_t>(plane.size()));
            result.bytes.insert(result.bytes.end(), plane.begin(), plane.end());
        }
        start += 16 * lanes;
    }
    return result;
}

bool isPowerOfTwoU32(std::uint32_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

std::uint32_t log2Pow2U32(std::uint32_t value) {
    std::uint32_t shift = 0;
    while (value > 1) {
        value >>= 1;
        ++shift;
    }
    return shift;
}

/// Exact packed weight-section byte count for stride-1 H14 convolution,
/// matching `packConvWeights` without allocating the buffer.
std::uint64_t genericConvConstantBytes(ConvShape shape) {
    const std::uint64_t taps =
        static_cast<std::uint64_t>(shape.kernel) * shape.kernelWidth;
    const std::uint64_t biasRows = shape.bias ? 1 : 0;
    if (shape.groups == shape.input.channels &&
        shape.groups == shape.output.channels) {
        const std::uint64_t slots = shape.output.channels / 16;
        return alignUp(slots * (taps + biasRows) * 2, 64) * 16;
    }
    const std::uint64_t reduction =
        static_cast<std::uint64_t>(shape.input.channels / shape.groups) * taps;
    const std::uint64_t rows = reduction + biasRows;
    if (shape.groups > 1) {
        const std::uint32_t lanes =
            std::max<std::uint32_t>(1, shape.output.channels / 64);
        const std::uint64_t chunkCount = shape.output.channels / lanes / 16;
        const std::uint64_t planeBytes = alignUp(rows * lanes * 2, 64);
        return alignUp(chunkCount * planeBytes, 64) * 16;
    }
    const auto chunks = laneChunks(shape.output.channels, laneCap(shape.input));
    std::uint64_t total = 0;
    for (const auto lanes : chunks) total += rows * lanes * 2;
    return alignUp(total, 64) * 16;
}

struct GenericConvParams {
    bool isDepthwise;
    std::uint32_t inPerGroup;
    std::uint32_t outPerGroup;
    std::uint32_t laneShift;
    std::uint32_t l2RowBytes;
    std::uint32_t l2Stride;
    std::uint32_t l2PlaneBytes;
    std::uint32_t l2TotalBytes;
    std::uint32_t configWord;
    std::uint64_t constantBytes;
};

/// Decoded single-task stride-1 H14 convolution envelope.
///
/// Covers square spatial extents in {1, 8, 16, 32, 64} with 1x1 or 3x3 kernels
/// (same or valid padding) across dense (groups == 1), 4-group (groups == 4 at
/// 16x16), and depthwise (groups == Cin == Cout at 16x16) forms within the
/// decoded single-task SRAM (<= 0x80a00 bytes) and weight-section (<= 1 MiB for
/// spatial >= 8, <= 2 MiB for 1x1) budgets.
bool classifyGenericConv(ConvShape shape, GenericConvParams *out = nullptr) {
    if (shape.stride != 1) return false;
    const bool k1 = shape.kernel == 1 && shape.kernelWidth == 1;
    const bool k3 = shape.kernel == 3 && shape.kernelWidth == 3;
    if (!k1 && !k3) return false;
    const std::uint32_t ih = shape.input.height;
    const std::uint32_t iw = shape.input.width;
    const std::uint32_t oh = shape.output.height;
    const std::uint32_t ow = shape.output.width;
    if (ih != iw) return false;
    if (ih != 1 && ih != 8 && ih != 16 && ih != 32 && ih != 64) return false;

    const bool isSame = (oh == ih && ow == iw);
    const bool isValid = k3 && ih >= 3 && oh == ih - 2 && ow == iw - 2;
    if (!isSame && !isValid) return false;

    const std::uint32_t ic = shape.input.channels;
    const std::uint32_t oc = shape.output.channels;
    const std::uint32_t g = shape.groups;
    if (!g || !ic || !oc || ic % g != 0 || oc % g != 0) return false;

    const bool isDw = (g == ic && g == oc && g > 1);
    const bool isG4 = (!isDw && g == 4);
    const bool isDense = (g == 1);
    if (!isDense && !isG4 && !isDw) return false;

    std::uint32_t laneShift = 0;
    if (isDw) {
        if (ih != 16 || ic < 64 || ic > 1024 || ic % 16 != 0) return false;
        laneShift = 0;
    } else if (isG4) {
        if (ih != 16 || ic < 64 || ic > 1024 || ic % 64 != 0) return false;
        if (oc < 64 || oc > 1024 || oc % 64 != 0) return false;
        const std::uint32_t lanes = oc / 64;
        if (!isPowerOfTwoU32(lanes) || lanes > 16) return false;
        laneShift = log2Pow2U32(lanes);
    } else {
        if (ic < 64 || ic > 1024 || ic % 16 != 0) return false;
        if (oc < 64 || oc > 1024 || oc % 16 != 0) return false;
        const auto chunks = laneChunks(oc, laneCap(shape.input));
        if (chunks.empty() || !isPowerOfTwoU32(chunks.front())) return false;
        laneShift = log2Pow2U32(chunks.front());
    }

    const std::uint64_t constBytes = genericConvConstantBytes(shape);
    const std::uint64_t maxConstBytes = ih == 1 ? 0x200000ull : 0x100000ull;
    if (!constBytes || constBytes > maxConstBytes || constBytes % 1024 != 0)
        return false;

    const std::uint32_t icG = isDw ? ic : ic / g;
    const std::uint32_t ocG = isDw ? oc : oc / g;
    const std::uint32_t l2Row =
        static_cast<std::uint32_t>(std::max<std::uint64_t>(
            16, alignUp(static_cast<std::uint64_t>(iw) * 2, 16)));
    const std::uint64_t r514 = static_cast<std::uint64_t>(icG) * l2Row;

    std::uint32_t configWord = 0;
    std::uint32_t bankPad = 0;
    if (ih == 64) {
        configWord = 0x00210001u;
        bankPad = 0x0u;
    } else if (ih == 32) {
        configWord = 0x00220001u;
        bankPad = 0x50u;
    } else if (ih == 16) {
        const std::uint64_t taps = static_cast<std::uint64_t>(shape.kernel) *
                                   shape.kernelWidth;
        const bool heavy = !isDw &&
                           static_cast<std::uint64_t>(icG) * taps >= 512 &&
                           static_cast<std::uint64_t>(ocG) * taps >= 512;
        configWord = heavy ? 0x00233301u : 0x00230001u;
        bankPad = r514 == 0x200u ? 0x20u : 0x30u;
    } else if (ih == 8) {
        configWord = k3 ? 0x00244405u : 0x00233305u;
        bankPad = 0x30u;
    } else {
        // ih == 1
        const bool heavy = k3 || constBytes > 0x100000ull;
        configWord = heavy ? 0x00244405u : 0x00200005u;
        bankPad = heavy ? 0x30u : 0x0u;
    }

    const std::uint64_t r510 = r514 + bankPad;
    const std::uint64_t r534 = r510 * ih;
    // Stay within the empirical non-height-tiled single-task SRAM ceiling
    // observed in decoded Apple H14 templates (0x80a00 at 256x32x32 and
    // 0x80300 at 1024x16x16; boundary shapes live-verified on M2).
    if (r534 > 0x80a00ull || r514 > std::numeric_limits<std::uint32_t>::max())
        return false;

    if (out) {
        out->isDepthwise = isDw;
        out->inPerGroup = icG;
        out->outPerGroup = ocG;
        out->laneShift = laneShift;
        out->l2RowBytes = l2Row;
        out->l2Stride = static_cast<std::uint32_t>(r510);
        out->l2PlaneBytes = static_cast<std::uint32_t>(r514);
        out->l2TotalBytes = static_cast<std::uint32_t>(r534);
        out->configWord = configWord;
        out->constantBytes = constBytes;
    }
    return true;
}

// Internal invariant helper: all three callers (common 0x0000..0x003c,
// inDma 0x1100..0x1124, outDma 0x1500..0x1520) construct compile-time
// strictly-increasing register lists starting at baseOffset with max delta
// <= 15 (<= 16), so these logic_error guards are unreachable from user input.
void appendH14BitmaskRecord(std::vector<std::uint32_t> &words,
                            std::uint32_t baseOffset,
                            const std::vector<std::pair<std::uint32_t, std::uint32_t>> &entries) {
    if (entries.empty() || entries.front().first != baseOffset)
        throw std::logic_error("H14 sparse record must start at its base offset");
    std::uint32_t mask = 0;
    for (std::size_t i = 1; i != entries.size(); ++i) {
        const std::uint32_t delta = (entries[i].first - baseOffset) / 4;
        if (delta == 0 || delta > 16)
            throw std::logic_error("H14 sparse record register offset out of bitmask range");
        mask |= (1u << (delta - 1));
    }
    words.push_back(0x80000000u | (mask << 15) | (baseOffset / 4));
    for (const auto &entry : entries) words.push_back(entry.second);
}

Program genericConvProgram(ConvShape shape, const GenericConvParams &params,
                           std::vector<std::uint8_t> packed) {
    if (packed.size() != params.constantBytes)
        throw std::logic_error(
            "H14 packed convolution section differs from the derived size");
    if (packed.size() % 16 != 0)
        throw std::logic_error(
            "H14 packed convolution section must be 16-lane aligned");
    const std::uint32_t laneBytes =
        static_cast<std::uint32_t>(packed.size() / 16);
    const std::uint32_t ih = shape.input.height;
    const std::uint32_t iw = shape.input.width;
    const std::uint32_t oh = shape.output.height;
    const std::uint32_t ow = shape.output.width;

    std::vector<std::uint32_t> body;
    body.reserve(100);
    // 1. KDMA control + channel enable masks (0x1900, 0x1918..0x1940).
    body.push_back(0xfff00640u);
    body.push_back(0x000102c0u);
    for (int i = 0; i < 11; ++i) body.push_back(0x00000021u);
    // 2. KDMA channel enable masks (0x1944..0x1954).
    body.push_back(0x00020651u);
    for (int i = 0; i < 5; ++i) body.push_back(0x00000021u);
    // 3. KDMA lane offsets (0x195c..0x1994) and sizes (0x1998..0x19d4; omitted
    //    when equal to the 0x40 hardware reset default).
    if (laneBytes == 0x40u) {
        body.push_back(0x00070657u);
        for (std::uint32_t lane = 1; lane != 16; ++lane)
            body.push_back(lane * laneBytes);
    } else {
        body.push_back(0x000f0657u);
        for (std::uint32_t lane = 1; lane != 16; ++lane)
            body.push_back(lane * laneBytes);
        for (std::uint32_t lane = 0; lane != 16; ++lane)
            body.push_back(laneBytes);
    }

    // 4. Common descriptor block (0x0000..0x003c).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> common;
    common.push_back({0x0000u, (ih << 16) | iw});
    if (params.inPerGroup != 16) common.push_back({0x000cu, params.inPerGroup});
    if (params.outPerGroup != 16) common.push_back({0x0010u, params.outPerGroup});
    common.push_back({0x0014u, (oh << 16) | ow});
    if (params.laneShift != 3) common.push_back({0x001cu, params.laneShift});
    if (shape.kernel == 3 && shape.kernelWidth == 3) {
        const bool isSame = (oh == ih && ow == iw);
        common.push_back({0x0020u, isSame ? 0x5042a0c3u : 0x5000a0c3u});
    }
    if (params.isDepthwise) {
        common.push_back({0x0028u, 0x00014001u});
    } else if (shape.groups > 1) {
        common.push_back({0x0028u, 0x00010000u | shape.groups});
    }
    common.push_back({0x002cu, oh});
    common.push_back({0x0038u, params.configWord});
    common.push_back({0x003cu, 0x00100000u});
    appendH14BitmaskRecord(body, 0x0000u, common);

    // 5. Input DMA (0x1100..0x1124) and 0x1150.
    const std::uint32_t inRow =
        static_cast<std::uint32_t>(alignUp(static_cast<std::uint64_t>(iw) * 2, 64));
    const std::uint32_t inPlane = ih * inRow;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> inDma;
    inDma.push_back({0x1100u, 0x00000e21u});
    inDma.push_back({0x1108u, 0x000000ceu});
    if (ih > 1) inDma.push_back({0x1118u, inRow});
    inDma.push_back({0x111cu, inPlane});
    if (shape.groups > 1 && !params.isDepthwise)
        inDma.push_back({0x1124u, params.inPerGroup * inPlane});
    appendH14BitmaskRecord(body, 0x1100u, inDma);
    body.push_back(0x00000454u);
    body.push_back(0x01002031u);

    // 6. L2 SRAM staging block (0x0504..0x0534).
    body.push_back(0x860f0141u);
    body.push_back(0x00500172u);
    body.push_back(params.l2RowBytes);
    body.push_back(params.l2Stride);
    body.push_back(params.l2PlaneBytes);
    body.push_back(params.l2PlaneBytes);
    body.push_back(0x0050017au);
    body.push_back(params.l2TotalBytes);

    // 7. Neural Engine compute block (0x0d04, 0x0d10).
    body.push_back(0x80020341u);
    body.push_back(0x00101c00u | (shape.bias ? 0x10u : 0u));
    body.push_back(0x00003c00u);

    // 8. Output DMA (0x1500..0x1520).
    const std::uint32_t outRow =
        static_cast<std::uint32_t>(alignUp(static_cast<std::uint64_t>(ow) * 2, 64));
    const std::uint32_t outPlane = oh * outRow;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> outDma;
    outDma.push_back({0x1500u, 0x01000e31u});
    if (oh > 1) outDma.push_back({0x1510u, outRow});
    outDma.push_back({0x1514u, outPlane});
    if (shape.groups > 1 && !params.isDepthwise)
        outDma.push_back({0x151cu, params.outPerGroup * outPlane});
    outDma.push_back({0x1520u, 0x01302031u});
    appendH14BitmaskRecord(body, 0x1500u, outDma);

    // 9. Patch records for KDMA, input DMA, and output DMA base addresses.
    body.push_back(0x20808642u);
    body.push_back(0u);
    body.push_back(0u);
    body.push_back(0x22008444u);
    body.push_back(0u);
    body.push_back(0u);
    body.push_back(0x22808542u);
    body.push_back(0u);
    body.push_back(0u);

    const std::uint32_t taskWords = static_cast<std::uint32_t>(8 + body.size());
    const std::uint64_t inBytes =
        static_cast<std::uint64_t>(shape.input.channels) * inPlane;
    const std::uint64_t outBytes =
        static_cast<std::uint64_t>(shape.output.channels) * outPlane;
    const std::uint32_t udw = static_cast<std::uint32_t>(
        (inBytes + outBytes + packed.size()) * 3 / 102400);

    std::vector<std::uint32_t> words;
    words.reserve(4 + taskWords);
    words.push_back(0u);
    words.push_back(0u);
    words.push_back(0u);
    words.push_back(0u);
    words.push_back(taskWords << 16);
    words.push_back(udw);
    words.push_back(0x0000002au);
    words.push_back(0u);
    words.push_back(0x00fff868u);
    words.push_back(0u);
    words.push_back(0u);
    words.push_back(0x00050001u);
    words.insert(words.end(), body.begin(), body.end());

    Program program = streamProgram(words.data(), words.size(), 1, 0x11u, udw);
    program.constants = std::move(packed);
    program.inputs = {convTensor(5, shape.input)};
    program.output = convTensor(4, shape.output);
    program.scratchDescriptorWord = 0;
    return program;
}

} // namespace

bool supportsConvParity(ConvShape shape) {
    return convTemplate(shape) || classifyGenericConv(shape);
}

std::vector<std::uint8_t> packConvWeights(ConvShape shape,
                                          const std::uint8_t *weights,
                                          std::size_t weightBytes,
                                          const std::uint8_t *bias,
                                          std::size_t biasBytes) {
    const auto spec =
        validateConvBuffers(shape, weights, weightBytes, bias, biasBytes);
    if (shape.groups == shape.input.channels &&
        shape.groups == shape.output.channels)
        return packConvDepthwise(spec.taps, shape.output.channels, weights, bias);
    const auto chunks = laneChunks(shape.output.channels, laneCap(shape.input));
    if (shape.stride > 1) {
        if (shape.groups != 1 || spec.taps != 1 ||
            *std::max_element(chunks.begin(), chunks.end()) > 8)
            throw std::invalid_argument(
                "H14 has no derived strided packing for grouped, multi-tap, or "
                "16-lane convolutions");
        return packConvStrided(spec.reduction, chunks, weights, bias).bytes;
    }
    if (shape.groups > 1) {
        const std::uint32_t lanes =
            std::max<std::uint32_t>(1, shape.output.channels / 64);
        return packConvDense(spec.reduction,
                             std::vector<std::uint32_t>(
                                 shape.output.channels / lanes / 16, lanes),
                             weights, bias, true);
    }
    return packConvDense(spec.reduction, chunks, weights, bias, false);
}

Program encodeConvParity(ConvShape shape, const std::uint8_t *weights,
                         std::size_t weightBytes, const std::uint8_t *bias,
                         std::size_t biasBytes) {
    const auto *source = convTemplate(shape);
    if (!source) {
        GenericConvParams params{};
        if (!classifyGenericConv(shape, &params))
            throw std::invalid_argument(
                "H14 convolution geometry is outside the decoded parity envelope");
        auto packed =
            packConvWeights(shape, weights, weightBytes, bias, biasBytes);
        return genericConvProgram(shape, params, std::move(packed));
    }
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount,
                                    source->unresolvedDescriptorWord);
    if (shape.stride > 1) {
        const auto spec =
            validateConvBuffers(shape, weights, weightBytes, bias, biasBytes);
        const auto chunks =
            laneChunks(shape.output.channels, laneCap(shape.input));
        if (shape.groups != 1 || spec.taps != 1 ||
            *std::max_element(chunks.begin(), chunks.end()) > 8)
            throw std::invalid_argument(
                "H14 has no derived strided packing for grouped, multi-tap, or "
                "16-lane convolutions");
        auto packed = packConvStrided(spec.reduction, chunks, weights, bias);
        if (program.taskCount != 1 || packed.planeBytes.size() != 16)
            throw std::logic_error(
                "H14 strided convolution KDMA table requires one 16-plane task");
        // Stride-2 convolution uses zero-skipping plane compression, so plane
        // offsets (KDMA 0x195c..0x1994 for planes 1..15) and 64-byte aligned
        // plane sizes (KDMA 0x1998..0x19d4 for planes 0..15) depend on the
        // weight sparsity and must be rewritten to match the packed section.
        const auto span = h14TaskSpan(program.taskStream, 0);
        std::uint64_t offset = 0;
        for (std::size_t plane = 0; plane != packed.planeBytes.size(); ++plane) {
            if (plane != 0) {
                if (offset > std::numeric_limits<std::uint32_t>::max())
                    throw std::invalid_argument(
                        "H14 strided convolution plane offset overflows 32 bits");
                const auto offsetWord = h14RegisterOffset(
                    program.taskStream, span.first, span.second,
                    0x195cu + static_cast<std::uint32_t>(plane - 1) * 4u);
                storeLE32(program.taskStream, offsetWord,
                          static_cast<std::uint32_t>(offset));
            }
            const auto sizeWord = h14RegisterOffset(
                program.taskStream, span.first, span.second,
                0x1998u + static_cast<std::uint32_t>(plane) * 4u);
            storeLE32(program.taskStream, sizeWord, packed.planeBytes[plane]);
            offset += packed.planeBytes[plane];
        }
        if (offset != packed.bytes.size())
            throw std::logic_error(
                "H14 packed strided convolution size does not match plane sum");
        program.constants = std::move(packed.bytes);
    } else {
        program.constants =
            packConvWeights(shape, weights, weightBytes, bias, biasBytes);
        if (program.constants.size() != source->constantBytes)
            throw std::logic_error(
                "H14 packed convolution section differs from the decoded size");
    }
    program.inputs = {convTensor(5, shape.input)};
    program.output = convTensor(4, shape.output);
    program.scratchDescriptorWord = source->scratchDescriptorWord;
    return program;
}

Program composePrograms(const std::vector<Program> &programs) {
    if (programs.empty())
        throw std::invalid_argument("H14 chain requires at least one program");
    if (programs.size() == 1) return programs.front();
    throw std::invalid_argument(
        "h14.chain-unrepresentable-edge: relinking standalone programs keeps "
        "every task's own surface routing; the decoded corpus wires task DMA to "
        "the fixed boundary channels (reads through Src1/Src2, writes through "
        "Dst to the output channel or L2) and provides no addressing for "
        "declared intermediate surfaces, so no multi-program relink can be "
        "emitted correctly");
}

namespace {

/// Bytes of the lookup table a decoded unary epilogue stores at the head of
/// every kernel-DMA lane: 64 fp16 grid values.
constexpr std::size_t lutTableBytes = 128;
/// Kernel-DMA lanes the decoded matvec compute task splits the constant
/// section across: lane offsets at register 0x1958 + lane*4 (lane 0 is the
/// zero origin and carries no word), lane sizes at 0x1998 + lane*4.
constexpr std::size_t matvecLaneCount = 16;

bool sameShape(MatvecShape left, MatvecShape right) {
    return left.rows == right.rows && left.reduction == right.reduction &&
        left.columns == right.columns;
}

const OracleChainTemplate *chainTemplate(ChainPattern pattern,
                                         MatvecShape first,
                                         MatvecShape second) {
    for (const OracleChainTemplate &candidate : kH14ChainTasks)
        if (candidate.pattern == pattern && sameShape(candidate.first, first) &&
            sameShape(candidate.second, second))
            return &candidate;
    return nullptr;
}

} // namespace

bool supportsChainParity(ChainPattern pattern, MatvecShape first,
                         MatvecShape second) {
    return chainTemplate(pattern, first, second) != nullptr;
}

Program encodeChainParity(ChainPattern pattern, MatvecShape first,
                          MatvecShape second, const std::uint8_t *lutTable,
                          const std::uint8_t *firstWeights,
                          std::size_t firstBytes,
                          const std::uint8_t *secondWeights,
                          std::size_t secondBytes,
                          std::uint16_t lutInputScaleBits) {
    const OracleChainTemplate *source = chainTemplate(pattern, first, second);
    if (!source)
        throw std::invalid_argument(
            "h14.chain-outside-envelope: this multi-matvec chain is outside "
            "the decoded parity envelope");
    if ((lutInputScaleBits & 0x7c00u) == 0x7c00u)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: LUT input scale must be a finite "
            "fp16 value");
    if (lutInputScaleBits != 0x3c00u &&
        pattern != ChainPattern::MatvecLutMatvec)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: non-unit LUT input scale requires "
            "the lookup-table chain pattern");
    const MatvecShape shapes[] = {source->first, source->second};
    const std::uint8_t *rawWeights[] = {firstWeights, secondWeights};
    const std::size_t rawBytes[] = {firstBytes, secondBytes};
    for (std::size_t p = 0; p != 2; ++p) {
        if (!rawWeights[p])
            throw std::invalid_argument("H14 matvec weights must not be null");
        const std::size_t expected =
            static_cast<std::size_t>(shapes[p].columns) *
            shapes[p].reduction * 2;
        if (rawBytes[p] != expected)
            throw std::invalid_argument(
                "H14 matvec requires columns * reduction fp16 weights");
    }
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount,
                                    source->unresolvedDescriptorWord);
    program.scratchDescriptorWord = source->scratchDescriptorWord;
    // Each kernel-DMA task packs its own output-channel slice (`0x0010`) of
    // the active producer using the task's decoded channel interleave group
    // (`1 << 0x001c`, where 4 = 16-channel group and 5 = 32-channel group),
    // and prepends the 128-byte lookup table to each of its 16 KDMA lanes when
    // NE word `0xd04` sets the LUT bit. When Apple splits a producer across
    // multiple tasks (e.g. d512_s256 in L2 or d512_s512 via scratch DRAM), the
    // tasks may run out of channel order; the task's destination base register
    // (`0x0534 / 0x0538` for L2 writes, `0x1508 / (rows * 2)` for intermediate
    // scratch writes, or `0x1508 / 2` for final output writes) identifies the
    // exact output-channel start offset. On LUT-bearing tasks with a non-unit
    // pre-scale (e.g. `exp` passing fp16(log2(e)) = 0x3dc5), NE word `0xd10`
    // is patched from its decoded 1.0 default `0x3c00`.
    auto tryReadReg = [&](std::size_t taskStart, std::size_t taskEnd,
                          std::uint32_t reg, std::uint32_t &value) -> bool {
        try {
            value = loadLE32(program.taskStream,
                             h14RegisterOffset(program.taskStream, taskStart,
                                               taskEnd, reg));
            return true;
        } catch (const std::invalid_argument &) {
            return false;
        }
    };
    std::vector<std::uint8_t> constants;
    std::size_t producer = 0;
    std::vector<std::uint8_t> covered[2] = {
        std::vector<std::uint8_t>(shapes[0].columns, 0),
        std::vector<std::uint8_t>(shapes[1].columns, 0)};
    std::uint32_t coveredCount[2] = {0, 0};
    std::size_t lutScalePatched = 0;
    for (std::uint32_t index = 0; index != source->taskCount; ++index) {
        const auto span = h14TaskSpan(program.taskStream, index);
        std::uint32_t dummyLane = 0;
        if (!tryReadReg(span.first, span.second, 0x1998, dummyLane))
            continue;   // no kernel-DMA segment on this task
        if (producer > 1)
            throw std::invalid_argument(
                "h14.chain-unrepresentable-edge: kernel-DMA tasks overrun the "
                "two chain producers");
        const std::uint32_t taskCin = loadLE32(program.taskStream,
            h14RegisterOffset(program.taskStream, span.first, span.second,
                              0x000c));
        const std::uint32_t taskCout = loadLE32(program.taskStream,
            h14RegisterOffset(program.taskStream, span.first, span.second,
                              0x0010));
        const std::uint32_t log2Group = loadLE32(program.taskStream,
            h14RegisterOffset(program.taskStream, span.first, span.second,
                              0x001c));
        if (log2Group != 4u && log2Group != 5u)
            throw std::invalid_argument(
                "h14.chain-unrepresentable-edge: unsupported kernel-DMA "
                "channel interleave group in task register 0x001c");
        if (taskCin != shapes[producer].reduction || !taskCout ||
            taskCout > shapes[producer].columns)
            throw std::invalid_argument(
                "h14.chain-unrepresentable-edge: kernel-DMA task geometry "
                "overruns the producer's weight matrix");
        std::uint32_t columnStart = 0;
        if (taskCout < shapes[producer].columns) {
            std::uint32_t dmaDstOffset = 0;
            if (tryReadReg(span.first, span.second, 0x1508, dmaDstOffset)) {
                const std::uint32_t elemStride =
                    producer == 0 ? shapes[0].rows * 2u : 2u;
                if (!elemStride || dmaDstOffset % elemStride != 0)
                    throw std::invalid_argument(
                        "h14.chain-unrepresentable-edge: split task DMA "
                        "destination offset is not aligned to channel stride");
                columnStart = dmaDstOffset / elemStride;
            } else {
                const std::uint32_t l2ChannelStride = loadLE32(
                    program.taskStream,
                    h14RegisterOffset(program.taskStream, span.first,
                                      span.second, 0x0538));
                std::uint32_t l2DstBase = 0;
                tryReadReg(span.first, span.second, 0x0534, l2DstBase);
                if (!l2ChannelStride || l2DstBase % l2ChannelStride != 0)
                    throw std::invalid_argument(
                        "h14.chain-unrepresentable-edge: split task L2 "
                        "destination base is not aligned to channel stride");
                columnStart = l2DstBase / l2ChannelStride;
            }
        }
        if (columnStart > shapes[producer].columns - taskCout)
            throw std::invalid_argument(
                "h14.chain-unrepresentable-edge: split task output-channel "
                "slice exceeds producer columns");
        for (std::uint32_t c = 0; c != taskCout; ++c) {
            if (covered[producer][columnStart + c])
                throw std::invalid_argument(
                    "h14.chain-unrepresentable-edge: split task output-channel "
                    "slices overlap");
            covered[producer][columnStart + c] = 1;
        }
        coveredCount[producer] += taskCout;
        const std::uint32_t group = 1u << log2Group;
        const std::size_t sliceOffset =
            static_cast<std::size_t>(columnStart) * taskCin * 2;
        const std::size_t sliceBytes =
            static_cast<std::size_t>(taskCout) * taskCin * 2;
        const MatvecShape taskShape{shapes[producer].rows, taskCin, taskCout};
        const std::vector<std::uint8_t> taskPacked =
            packUnbiasedMatvecWeights(taskShape,
                                      rawWeights[producer] + sliceOffset,
                                      sliceBytes, group);
        const std::size_t expectedLaneWeight =
            taskPacked.size() / matvecLaneCount;
        const std::uint32_t flags = loadLE32(program.taskStream,
            h14RegisterOffset(program.taskStream, span.first, span.second,
                              0xd04));
        const bool lut = (flags & 0x00020000u) != 0;
        if (lut && lutInputScaleBits != 0x3c00u) {
            const std::size_t scaleWord = h14RegisterOffset(
                program.taskStream, span.first, span.second, 0xd10);
            if (loadLE32(program.taskStream, scaleWord) != 0x00003c00u)
                throw std::invalid_argument(
                    "h14.chain-unrepresentable-edge: LUT producer task is not "
                    "the decoded fp16 1.0 output-scale form");
            storeLE32(program.taskStream, scaleWord, lutInputScaleBits);
            ++lutScalePatched;
        }
        for (std::size_t lane = 0; lane != matvecLaneCount; ++lane) {
            std::size_t weight = loadLE32(program.taskStream,
                h14RegisterOffset(program.taskStream, span.first, span.second,
                                  0x1998 + lane * 4));
            if (lut) {
                if (weight < lutTableBytes || !lutTable)
                    throw std::invalid_argument(
                        "h14.chain-unrepresentable-edge: kernel-DMA lanes "
                        "carry a decoded lookup table but none was supplied");
                weight -= lutTableBytes;
                constants.insert(constants.end(), lutTable,
                                 lutTable + lutTableBytes);
            }
            if (weight != expectedLaneWeight)
                throw std::invalid_argument(
                    "h14.chain-unrepresentable-edge: kernel-DMA lane weight "
                    "size does not match the task's packed weight slice");
            const std::size_t laneOffset = lane * expectedLaneWeight;
            constants.insert(constants.end(),
                             taskPacked.data() + laneOffset,
                             taskPacked.data() + laneOffset + weight);
        }
        if (coveredCount[producer] == shapes[producer].columns)
            ++producer;
    }
    if (producer != 2 || coveredCount[0] != shapes[0].columns ||
        coveredCount[1] != shapes[1].columns)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: kernel-DMA lanes do not consume "
            "the two producers' packed weights exactly");
    if (lutInputScaleBits != 0x3c00u && lutScalePatched == 0)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: non-unit LUT input scale matched "
            "no LUT-bearing task");
    program.constants = std::move(constants);
    program.inputs = {
        matvecTensor(5, source->first.rows, source->first.reduction)};
    program.output =
        matvecTensor(4, source->second.rows, source->second.columns);
    return program;
}

void fuseElementwisePostOperation(Program &program, PostOperation operation) {
    if (operation != PostOperation::Relu)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: only the relu post-operation has a "
            "decoded elementwise epilogue");
    if (program.taskCount != 1)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: elementwise post-operation fusion "
            "is decoded only for one-task programs");
    const auto span = h14TaskSpan(program.taskStream, 0);
    const auto word = h14RegisterOffset(program.taskStream, span.first,
                                        span.second, 0x900);
    const auto value = loadLE32(program.taskStream, word);
    if (value != 0x00080000 && value != 0x00080004 && value != 0x00080008 &&
        value != 0x0008000c && value != 0x000c0000)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: elementwise PE word is not a "
            "decoded no-post-operation binary form");
    storeLE32(program.taskStream, word, value | 0x20u);
}

void fuseConvPostOperation(Program &program, PostOperation operation) {
    if (operation != PostOperation::Relu)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: only the relu post-operation has a "
            "decoded convolution epilogue");
    if (program.taskCount != 1)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: convolution post-operation fusion "
            "is decoded only for one-task parity programs");
    const auto span = h14TaskSpan(program.taskStream, 0);
    const auto word = h14RegisterOffset(program.taskStream, span.first,
                                        span.second, 0xd04);
    const auto value = loadLE32(program.taskStream, word);
    if (value != 0x00101c00 && value != 0x00101c10)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: convolution task is not a decoded "
            "no-post-operation form (0x00101c00 or 0x00101c10)");
    storeLE32(program.taskStream, word, value | 0x00010000u);
}

void fuseMatmulPostOperation(Program &program, PostOperation operation) {
    if (operation != PostOperation::Relu)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: only the relu post-operation has a "
            "decoded matmul epilogue; lookup-table and bias epilogues extend the "
            "per-lane kernel-DMA layout with section bytes the decoded records "
            "do not retain");
    if (program.taskCount != 2)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul post-operation fusion is "
            "decoded only for the two-task parity form");
    const auto span = h14TaskSpan(program.taskStream, 1);
    const auto word = h14RegisterOffset(program.taskStream, span.first,
                                        span.second, 0xd04);
    const auto value = loadLE32(program.taskStream, word);
    if (value != 0x00101c00 && value != 0x00101c10)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul compute task is not a "
            "decoded no-post-operation form (0x00101c00 or 0x00101c10)");
    storeLE32(program.taskStream, word, value | 0x00010000u);
}

std::vector<std::uint8_t> unaryLutTable(UnaryOperation operation) {
    for (const auto &candidate : kH14ElementwiseTasks) {
        if (candidate.kind != ElementwiseKind::Unary ||
            candidate.operation != static_cast<std::uint8_t>(operation) ||
            candidate.constantBytes != lutTableBytes || !candidate.constants)
            continue;
        return runBytes(candidate.constants, candidate.constantRuns,
                        candidate.constantBytes);
    }
    return {};
}

void fuseMatmulLutPostOperation(Program &program, const std::uint8_t *table) {
    if (program.taskCount != 2)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul post-operation fusion is "
            "decoded only for the two-task parity form");
    const auto span = h14TaskSpan(program.taskStream, 1);
    if (!program.constants.size() ||
        program.constants.size() % matvecLaneCount)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul constant section is not "
            "the decoded per-lane weight form");
    const std::size_t laneBytes = program.constants.size() / matvecLaneCount;
    for (std::size_t lane = 0; lane != matvecLaneCount; ++lane) {
        const auto sizeWord = h14RegisterOffset(
            program.taskStream, span.first, span.second, 0x1998 + lane * 4);
        if (loadLE32(program.taskStream, sizeWord) != laneBytes)
            throw std::invalid_argument(
                "h14.chain-unrepresentable-edge: kernel-DMA lane sizes are "
                "not the decoded uniform form");
        if (lane) {
            const auto offsetWord = h14RegisterOffset(
                program.taskStream, span.first, span.second,
                0x1958 + lane * 4);
            if (loadLE32(program.taskStream, offsetWord) != lane * laneBytes)
                throw std::invalid_argument(
                    "h14.chain-unrepresentable-edge: kernel-DMA lane offsets "
                    "are not the decoded contiguous form");
            storeLE32(program.taskStream, offsetWord,
                      lane * (laneBytes + lutTableBytes));
        }
        storeLE32(program.taskStream, sizeWord, laneBytes + lutTableBytes);
    }
    const auto word = h14RegisterOffset(program.taskStream, span.first,
                                        span.second, 0xd04);
    const auto value = loadLE32(program.taskStream, word);
    if (value != 0x00101c00 && value != 0x00101c10)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul compute task is not a "
            "decoded no-post-operation form (0x00101c00 or 0x00101c10)");
    storeLE32(program.taskStream, word, value | 0x00020000u);
    std::vector<std::uint8_t> constants;
    constants.reserve(program.constants.size() +
                      matvecLaneCount * lutTableBytes);
    for (std::size_t lane = 0; lane != matvecLaneCount; ++lane) {
        constants.insert(constants.end(), table, table + lutTableBytes);
        constants.insert(constants.end(),
            program.constants.begin() + lane * laneBytes,
            program.constants.begin() + (lane + 1) * laneBytes);
    }
    program.constants = std::move(constants);
}

void fuseMatmulOutputScale(Program &program, std::uint16_t scaleBits) {
    if (program.taskCount != 2)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul post-operation fusion is "
            "decoded only for the two-task parity form");
    const auto span = h14TaskSpan(program.taskStream, 1);
    const auto word = h14RegisterOffset(program.taskStream, span.first,
                                        span.second, 0xd10);
    if (loadLE32(program.taskStream, word) != 0x00003c00)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul compute task is not the "
            "decoded fp16 1.0 output-scale form");
    storeLE32(program.taskStream, word, scaleBits);
}

namespace {

const OracleLnMatvecChainTemplate *lnMatvecChainTemplate(MatvecShape shape) {
    for (const OracleLnMatvecChainTemplate &candidate : kH14LnMatvecChainTasks)
        if (sameShape(candidate.shape, shape))
            return &candidate;
    return nullptr;
}

} // namespace

bool supportsLnMatvecChainParity(MatvecShape shape, std::uint16_t epsilonBits) {
    return isPositiveFiniteFp16(epsilonBits) &&
           lnMatvecChainTemplate(shape) != nullptr;
}

Program encodeLnMatvecChainParity(MatvecShape shape,
                                  std::uint16_t epsilonBits,
                                  const std::uint8_t *weights,
                                  std::size_t weightBytes) {
    if (!isPositiveFiniteFp16(epsilonBits))
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: H14 layer_norm epsilon must be a "
            "positive finite fp16 value");
    const OracleLnMatvecChainTemplate *source = lnMatvecChainTemplate(shape);
    if (!source)
        throw std::invalid_argument(
            "h14.chain-outside-envelope: this layer_norm->matmul chain is "
            "outside the decoded parity envelope");
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount,
                                    source->unresolvedDescriptorWord);
    program.scratchDescriptorWord = source->scratchDescriptorWord;
    std::size_t patchedEpsilonTasks = 0;
    for (std::uint32_t task = 0; task != program.taskCount; ++task) {
        const auto span = h14TaskSpan(program.taskStream, task);
        std::size_t word = 0;
        if (!findH14RegisterOffset(program.taskStream, span.first, span.second,
                                   0x908, word))
            continue;
        if (loadLE32(program.taskStream, word) != 0x3c0000a8u)
            throw std::logic_error(
                "H14 layer_norm->matmul stream carries an unexpected 0x908 "
                "epsilon word");
        if (epsilonBits != 0x00a8u)
            storeLE32(program.taskStream, word,
                      0x3c000000u | static_cast<std::uint32_t>(epsilonBits));
        ++patchedEpsilonTasks;
    }
    if (patchedEpsilonTasks == 0)
        throw std::logic_error(
            "H14 layer_norm->matmul stream carries no 0x908 epsilon word");
    std::vector<std::uint8_t> packed =
        packMatvecWeights(source->shape, weights, weightBytes);
    std::size_t kdmaTasks = 0;
    std::size_t totalLaneBytes = 0;
    for (std::uint32_t task = 0; task != program.taskCount; ++task) {
        const auto span = h14TaskSpan(program.taskStream, task);
        std::size_t firstLaneWord = 0;
        if (!findH14RegisterOffset(program.taskStream, span.first, span.second,
                                   0x1998, firstLaneWord))
            continue;
        ++kdmaTasks;
        std::size_t groupWord = 0;
        if (!findH14RegisterOffset(program.taskStream, span.first, span.second,
                                   0x001c, groupWord) ||
            loadLE32(program.taskStream, groupWord) != 4u)
            throw std::logic_error(
                "H14 layer_norm->matmul KDMA task does not use a 16-column "
                "interleave group");
        for (std::size_t lane = 0; lane != matvecLaneCount; ++lane) {
            std::size_t laneWord = 0;
            if (!findH14RegisterOffset(
                    program.taskStream, span.first, span.second,
                    0x1998u + static_cast<std::uint32_t>(lane) * 4u, laneWord))
                throw std::logic_error(
                    "H14 layer_norm->matmul KDMA task is missing a lane size "
                    "word");
            totalLaneBytes += loadLE32(program.taskStream, laneWord);
        }
    }
    if (kdmaTasks != 1 || totalLaneBytes != packed.size())
        throw std::logic_error(
            "H14 layer_norm->matmul KDMA lanes do not match packed weights");
    program.constants = std::move(packed);
    program.inputs = {
        matvecTensor(5, source->shape.rows, source->shape.reduction)};
    program.output =
        matvecTensor(4, source->shape.rows, source->shape.columns);
    return program;
}


} // namespace ane::h14

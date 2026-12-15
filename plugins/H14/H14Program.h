#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ane::h14 {

/// Surface allocations and ANEC content are counted in 16 KiB tiles.
constexpr std::size_t tileBytes = 0x4000;
/// H14 tasks are 16-byte aligned inside __TEXT/__text.
constexpr std::size_t taskAlignment = 16;
/// Eight header words precede the first register record of every H14 task.
constexpr std::size_t taskHeaderWords = 8;

/// Apple generations whose elementwise programs are decoded into templates.
/// H17 and H18 keep H14's task framing (aligned stream, 16-byte zero prefix,
/// packed register records) with their own register map and nine header
/// words, so one template encoder serves all three; the generation selects
/// the decoded Apple corpus.
enum class Generation : std::uint8_t { H14, H17, H18 };

enum class BinaryOperation { Add, Multiply, Maximum, Minimum, Subtract, RealDivide };
enum class UnaryOperation {
    Absolute,
    Exponential,
    Gelu,
    LeakyRelu,
    Relu,
    ReciprocalSquareRoot,
    Sigmoid,
    Silu,
    SquareRoot,
    Tanh,
    /// Apple emits a different program per gelu mode.
    GeluSigmoidApproximation,
    GeluTanhApproximation,
    Elu,
    Softplus,
};

enum class NormOperation { Softmax, LayerNorm, ReduceSum, ReduceMax, ReduceMean };

struct ElementwiseShape {
    std::uint32_t channels;
    std::uint32_t height;
    std::uint32_t width;
};

/// One decoded Apple matmul geometry: `rows` logical x rows, a `reduction`
/// long inner product, and `columns` output columns.
struct MatvecShape {
    std::uint32_t rows;
    std::uint32_t reduction;
    std::uint32_t columns;
};

/// One decoded Apple normalization or reduction geometry: the input and output
/// CHW surfaces, which NCHW axes the operation reduces (bit `i` for axis `i`),
/// and whether the MIL result keeps the reduced axes.
struct NormShape {
    ElementwiseShape input;
    ElementwiseShape output;
    std::uint32_t axisMask;
    bool keepDims;
};

/// One decoded Apple convolution geometry: the MIL kernel extent, stride and
/// group count, whether a bias is folded into the constant section, and the
/// input and output CHW surfaces. The padding follows from those, so a
/// `pad_type` of `same` and `valid` share a shape whenever they agree on the
/// output surface.
struct ConvShape {
    std::uint32_t kernel;
    std::uint32_t kernelWidth;
    std::uint32_t stride;
    std::uint32_t groups;
    bool bias;
    ElementwiseShape input;
    ElementwiseShape output;
};

struct TensorLayout {
    std::uint32_t index;
    std::array<std::uint64_t, 6> nchw;
    std::uint64_t allocationBytes;
};

struct Program {
    /// Complete __TEXT/__text content: the zero-size prefix frame followed by
    /// 16-byte aligned tasks, with the final task left unpadded.
    std::vector<std::uint8_t> taskStream;
    std::vector<std::uint8_t> constants;
    /// H17 and H18 only: the kernel table Apple places in its own __KERN_0
    /// segment after __TEXT. Empty when the program reads no kernel table.
    std::vector<std::uint8_t> kernelTable;
    std::vector<TensorLayout> inputs;
    TensorLayout output;
    std::size_t firstTaskBytes = 0;
    std::uint32_t taskCount = 1;
    std::size_t constantOffsetBytes = 0;
    /// Decoded program-descriptor words the campaign resolves no formula
    /// for: the record count at command offset 0x860 and the word at 0x880
    /// (H14) or 0x890 (H17, H18). Parity carries the oracle values.
    std::uint32_t programRecordCount = 0;
    std::uint32_t unresolvedDescriptorWord = 0;
    /// Tile-rounded backing for the attention intermediate on BAR 3.
    std::uint32_t scratchAllocationBytes = 0;
    /// Command offset 0x858: unrounded scratch extent for attention, or the
    /// input byte count for multi-channel layer_norm over every axis.
    std::uint32_t scratchDescriptorWord = 0;
};

bool supportsElementwise(Generation generation, BinaryOperation operation,
                         ElementwiseShape shape, ElementwiseShape operand,
                         bool scalarConstant = false,
                         std::uint16_t scalarBits = 0x3800);
bool supportsElementwise(Generation generation, UnaryOperation operation,
                         ElementwiseShape shape);
/// Encodes Apple's `generation` program for `operation` over a `shape` result
/// surface whose second runtime operand covers `operand`, which the decoded
/// broadcast forms let differ from `shape`.
Program encodeElementwise(Generation generation, BinaryOperation operation,
                          ElementwiseShape shape, ElementwiseShape operand,
                          bool scalarConstant = false,
                          std::uint16_t scalarBits = 0x3800);
Program encodeElementwise(Generation generation, UnaryOperation operation,
                          ElementwiseShape shape);
/// True when the decoded Apple corpus covers this matmul geometry as one
/// two-task program of `generation`.
bool supportsMatvecParity(Generation generation, MatvecShape shape);
/// Encodes Apple's two-task matvec form. `weights` is the [columns, reduction]
/// row-major fp16 constant, exactly the bytes the MIL blob reference resolves
/// to. On H14, an optional rank-1 `[columns]` fp16 `bias` may be folded into
/// the constant section (NE `0xd04 |= 0x10`, per-lane interleaved bias rows,
/// updated KDMA offsets/sizes). H17 and H18 put the unbiased packed weight in
/// __KERN_0 behind a zero constant section and refuse a non-null `bias`.
Program encodeMatvecParity(Generation generation, MatvecShape shape,
                           const std::uint8_t *weights, std::size_t weightBytes,
                           const std::uint8_t *bias = nullptr,
                           std::size_t biasBytes = 0);
/// Apple's constant-section permutation for a [columns, reduction] fp16
/// weight (and optional `[columns]` fp16 bias on H14), proven byte-for-byte by
/// research/mint_h14_matvec_probes.py and `chain_pair_mm_bias_d256_s64`.
std::vector<std::uint8_t> packMatvecWeights(MatvecShape shape,
                                            const std::uint8_t *weights,
                                            std::size_t weightBytes,
                                            const std::uint8_t *bias = nullptr,
                                            std::size_t biasBytes = 0);
/// Single-tile H14 form of x + act(x), with both boundary BARs allocated
/// in symbol order. No intermediate surface is bound.
bool supportsResidualActivation(UnaryOperation operation, ElementwiseShape shape);
Program encodeResidualActivation(UnaryOperation operation, ElementwiseShape shape,
                                 bool inputFirst);
/// True when the decoded Apple corpus covers the scaled exp chain at this channel count: one MIL program of exp, mul by a scalar, add a
/// scalar, mul, mul by a scalar, which Apple emits as three tasks.
bool supportsExpScaledChainParity(std::uint32_t channels);
/// Encodes Apple's three-task program for the scaled exp chain over a [1, channels, 1, 1] fp16 surface.
Program encodeExpScaledChainParity(std::uint32_t channels);
/// One nine-task QK^T -> scaled last-axis softmax -> PV program. Surface
/// slots in Q, K, V, result order are the MIL names' ranks plus four.
Program encodeAttentionParity(ElementwiseShape geometry, std::uint16_t scaleBits,
                             const std::array<std::uint32_t, 4> &slots);
/// True when the decoded Apple corpus covers this softmax, layer_norm, or
/// reduction geometry as one H14 program. For LayerNorm, `epsilonBits` must
/// be a positive finite fp16 encoding (defaulting to the decoded 1e-5 bits
/// `0x00a8`).
bool supportsNormParity(NormOperation operation, NormShape shape,
                        std::uint16_t epsilonBits = 0x00a8u);
/// Encodes Apple's own H14 task stream for the geometry, with the LUT constant
/// section the decoded oracle carries. For LayerNorm with `epsilonBits != 0x00a8`,
/// patches the unique PE variance-stabilization word `0x908` from `0x3c0000a8`
/// to `(0x3c00 << 16) | epsilonBits`.
Program encodeNormParity(NormOperation operation, NormShape shape,
                         std::uint16_t epsilonBits = 0x00a8u);
/// True when the decoded Apple corpus covers this convolution as one program.
bool supportsConvParity(ConvShape shape);
/// Apple's constant-section layout for a convolution weight. `weights` is the
/// MIL `[Cout, Cin / groups, kh, kw]` row-major fp16 constant, exactly the
/// bytes the blob resolves to, and `bias` holds one fp16 value per output
/// channel or is null.
std::vector<std::uint8_t> packConvWeights(ConvShape shape,
                                          const std::uint8_t *weights,
                                          std::size_t weightBytes,
                                          const std::uint8_t *bias = nullptr,
                                          std::size_t biasBytes = 0);
/// Encodes Apple's own H14 convolution task stream for the geometry.
Program encodeConvParity(ConvShape shape, const std::uint8_t *weights,
                         std::size_t weightBytes,
                         const std::uint8_t *bias = nullptr,
                         std::size_t biasBytes = 0);
/// Byte lengths of the tasks a task stream carries, in stream order.
/// A decoded epilogue Apple folds into the producer's own task instead of
/// emitting the consumer as a separate program.
enum class PostOperation : std::uint8_t { Relu };

/// Fuses a relu into a one-task Apple PE binary elementwise program. Verified
/// byte-exact against the `chain_add_relu_c512` oracle pair and live-verified
/// on H14 silicon across add, mul, max, min, and sub: the PE word `0x900`
/// carries the clamp bit `0x20` and no other word moves. Throws unless the PE
/// word is one of the decoded no-post-op binary forms (`0x00080000`,
/// `0x00080004`, `0x00080008`, `0x0008000c`, `0x000c0000`).
void fuseElementwisePostOperation(Program &program, PostOperation operation);

/// Fuses a decoded post-operation into the one-task Apple convolution form.
/// Verified against H14 NE word `0xd04` (same clamp bit `0x00010000` as
/// matmul) across unbiased (`0x00101c00`) and biased (`0x00101c10`) kernels;
/// relu applies after bias addition and no other word moves.
void fuseConvPostOperation(Program &program, PostOperation operation);

/// Fuses a decoded post-operation into the two-task Apple matvec form.
/// Verified byte-exact against `chain_pair_mm_relu_d256_s64` (`0x00101c00 ->
/// 0x00111c00`) and `chain_pair_mm_bias_relu_d256_s64` (`0x00101c10 ->
/// 0x00111c10`): the compute task's NE word `0xd04` carries the clamp bit
/// `0x00010000` and no other word moves. Throws unless the compute task is one
/// of those two decoded no-post-op forms.
void fuseMatmulPostOperation(Program &program, PostOperation operation);

/// The 128-byte lookup table a decoded H14 unary epilogue applies,
/// byte-identical to the standalone unary program's constant section. Every
/// decoded shape of one operation shares the same table. Returns an empty
/// vector for the operations whose decoded constant section is not a lookup
/// table (abs, relu, softplus).
std::vector<std::uint8_t> unaryLutTable(UnaryOperation operation);

/// Fuses a lookup-table unary epilogue into the two-task Apple matvec form
/// (unbiased `0x00101c00` or biased `0x00101c10`).
/// Verified byte-exact against the `chain_pair_mm_silu`, `chain_pair_mm_gelu`,
/// `sched_bias_lut_c1024_d256_s64`, and `sched_bias_lut_c256_d1024_s64`
/// oracles: the compute task's NE word `0xd04` gains the lookup-table bit
/// `0x00020000`, the fifteen kernel-DMA lane offsets at `0x195c`-`0x1994` grow
/// by lane*128, the sixteen lane sizes at `0x1998`-`0x19d4` grow by 128, and
/// the constant section becomes sixteen `[128-byte table][lane bytes]`
/// segments (preserving any per-lane bias words ahead of the weights). `table`
/// is the 128-byte table `unaryLutTable` returns.
void fuseMatmulLutPostOperation(Program &program, const std::uint8_t *table);

/// Fuses the scalar output multiply into the two-task Apple matvec form
/// (unbiased or biased; NE applies `0xd10` after bias addition and before the
/// LUT stage). Verified byte-exact against the `chain_pair_mm_mul` oracle: the
/// compute task's NE word `0xd10` carries the fp16 multiplier verbatim (the
/// oracle records 0.125 as `0x00003000`) and no other word moves. Throws unless
/// the word is the decoded 1.0 default `0x00003c00`.
void fuseMatmulOutputScale(Program &program, std::uint16_t scaleBits);

/// Composes already-routed programs. A single program composes unchanged;
/// a multi-program list is refused: relinking standalone task streams keeps
/// every task's own surface routing, and the decoded corpus wires task DMA
/// to the fixed boundary channels (reads through Src1/Src2, writes through
/// Dst to the output channel or L2) with no addressing for declared
/// intermediate surfaces, so any multi-program relink would emit tasks that
/// never exchange data.
Program composePrograms(const std::vector<Program> &programs);

/// The operation sequence a decoded multi-matvec chain records: two
/// producers back-to-back, or two producers with a decoded epilogue folded
/// into the first one's kernel.
enum class ChainPattern : std::uint8_t {
    MatvecMatvec,
    MatvecReluMatvec,
    MatvecLutMatvec,
};

/// True when the decoded corpus covers this multi-matvec chain pattern at
/// the two producers' geometries. `first` is the x-side matvec
/// {rows, reduction, columns}; `second` must reduce the first producer's
/// columns.
bool supportsChainParity(ChainPattern pattern, MatvecShape first,
                         MatvecShape second);

/// Encodes Apple's multi-task chain program for a covered (pattern,
/// geometry) pair. `firstWeights`/`secondWeights` are the two producers'
/// [columns, reduction] fp16 constants, packed per kernel-DMA task using each
/// task's decoded output-channel slice (`0x0010`) and channel interleave group
/// (`1 << 0x001c`); for the lookup-table pattern `lutTable` is the 128-byte
/// table `unaryLutTable` returns, replicated at the head of each LUT-bearing
/// producer task's sixteen kernel-DMA lanes (the same layout
/// `fuseMatmulLutPostOperation` grows), and `lutInputScaleBits` carries the
/// fp16 NE `0xd10` pre-scale applied on those LUT-bearing tasks (defaulting to
/// `0x3c00` = 1.0; `exp` passes `0x3dc5` = fp16(log2(e)) because Apple's exp
/// table evaluates 2^x). Pass null for the relu and two-matvec patterns. Throws
/// when the pair is outside the decoded envelope.
Program encodeChainParity(ChainPattern pattern, MatvecShape first,
                          MatvecShape second, const std::uint8_t *lutTable,
                          const std::uint8_t *firstWeights,
                          std::size_t firstBytes,
                          const std::uint8_t *secondWeights,
                          std::size_t secondBytes,
                          std::uint16_t lutInputScaleBits = 0x3c00u);
/// Byte lengths of the tasks a task stream carries, in stream order.
std::vector<std::size_t> taskSizes(const std::vector<std::uint8_t> &stream);

/// True when the decoded corpus covers a single-program H14
/// `layer_norm -> matmul` chain at `shape` with positive finite fp16
/// `epsilonBits`.
bool supportsLnMatvecChainParity(MatvecShape shape,
                                 std::uint16_t epsilonBits = 0x00a8u);

/// Encodes Apple's multi-task H14 `layer_norm -> matmul` chain program for a
/// covered geometry. `weights` is the `[columns, reduction]` row-major fp16
/// constant packed into the constant section, and every PE variance task's
/// `0x908` word is patched from `0x3c0000a8` to `(0x3c00 << 16) | epsilonBits`
/// when `epsilonBits != 0x00a8`. Throws when `shape` is outside the decoded
/// envelope or `epsilonBits` is not a positive finite fp16 encoding.
Program encodeLnMatvecChainParity(MatvecShape shape,
                                  std::uint16_t epsilonBits,
                                  const std::uint8_t *weights,
                                  std::size_t weightBytes);

std::vector<std::uint8_t> encodeANEC(const Program &program);

}

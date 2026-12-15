#import "ANEH14Compiler.h"

#import "ANEBlobResolver.h"
#import "ANEGraphVerifier.h"
#import "MILLexer.h"
#import "MILGraphImporter.h"
#import "MILParser.h"
#import "HWXObjectWriter.h"
#include "H14Program.h"
#include "H18GProgram.h"

#include <cstring>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <vector>

static BOOL reject(ANEDiagnosticEngine *diagnostics, NSString *message,
                   ANEGraphOperation *operation = nil,
                   NSString *code = @"h14.unsupported-program") {
    ANESourceLocation start = ANESourceLocationMake(0, 1, 1);
    [diagnostics emitSeverity:ANEDiagnosticSeverityError
        code:code message:message
        range:operation ? operation.range : ANESourceRangeMake(start, start)];
    return NO;
}

/// One decoded-oracle parity target. H14 covers every family this compiler
/// encodes. H17 and H18 have templates only for the elementwise, unary,
/// scalar-constant and constant-weight matmul families, and emit HWX only:
/// no runtime reads their ANEC.
struct ParityTarget {
    ane::h14::Generation generation;
    HWXObjectArchitecture architecture;
    NSString *name;
    NSString *prefix;
};

static BOOL parityTarget(NSString *name, ParityTarget *target) {
    if ([name isEqualToString:@"H14"])
        *target = {ane::h14::Generation::H14, HWXObjectArchitectureH14, @"H14", @"h14"};
    else if ([name isEqualToString:@"H17"])
        *target = {ane::h14::Generation::H17, HWXObjectArchitectureH17, @"H17", @"h17"};
    else if ([name isEqualToString:@"H18"])
        *target = {ane::h14::Generation::H18, HWXObjectArchitectureH18, @"H18", @"h18"};
    else return NO;
    return YES;
}

static NSString *code(const ParityTarget &target, NSString *suffix) {
    return [NSString stringWithFormat:@"%@.%@", target.prefix, suffix];
}

static BOOL fp16Tensor(ANEGraphValue *value) {
    return value.type.kind == ANEValueTypeKindTensor &&
        value.type.elementType == ANEElementTypeFP16;
}

static BOOL tensor(ANEGraphValue *value, NSArray<NSNumber *> *shape) {
    return fp16Tensor(value) && [value.type.shape isEqualToArray:shape];
}

static BOOL tensorElementCount(ANEGraphValue *value, NSUInteger *count) {
    if (!fp16Tensor(value)) return NO;
    NSUInteger elements = 1;
    for (NSNumber *number in value.type.shape) {
        NSUInteger dimension = number.unsignedIntegerValue;
        if (!dimension || elements > NSUIntegerMax / dimension) return NO;
        elements *= dimension;
    }
    *count = elements;
    return YES;
}

static BOOL elementwiseShape(ANEGraphValue *value,
                             ane::h14::ElementwiseShape *shape) {
    if (!fp16Tensor(value) || value.type.shape.count != 4 ||
        value.type.shape[0].unsignedIntegerValue != 1) return NO;
    const uint64_t channels = value.type.shape[1].unsignedLongLongValue;
    const uint64_t height = value.type.shape[2].unsignedLongLongValue;
    const uint64_t width = value.type.shape[3].unsignedLongLongValue;
    if (!channels || !height || !width || channels > UINT32_MAX ||
        height > UINT32_MAX || width > UINT32_MAX) return NO;
    *shape = {static_cast<std::uint32_t>(channels),
              static_cast<std::uint32_t>(height),
              static_cast<std::uint32_t>(width)};
    return YES;
}

static BOOL binaryEncoding(NSString *name, ane::h14::BinaryOperation *encoding) {
    if ([name isEqualToString:@"add"]) *encoding = ane::h14::BinaryOperation::Add;
    else if ([name isEqualToString:@"mul"]) *encoding = ane::h14::BinaryOperation::Multiply;
    else if ([name isEqualToString:@"maximum"]) *encoding = ane::h14::BinaryOperation::Maximum;
    else if ([name isEqualToString:@"minimum"]) *encoding = ane::h14::BinaryOperation::Minimum;
    else if ([name isEqualToString:@"sub"]) *encoding = ane::h14::BinaryOperation::Subtract;
    else if ([name isEqualToString:@"real_div"]) *encoding = ane::h14::BinaryOperation::RealDivide;
    else return NO;
    return YES;
}

static BOOL unaryEncoding(NSString *name, ane::h14::UnaryOperation *encoding) {
    if ([name isEqualToString:@"abs"]) *encoding = ane::h14::UnaryOperation::Absolute;
    else if ([name isEqualToString:@"elu"]) *encoding = ane::h14::UnaryOperation::Elu;
    else if ([name isEqualToString:@"softplus"]) *encoding = ane::h14::UnaryOperation::Softplus;
    else if ([name isEqualToString:@"exp"]) *encoding = ane::h14::UnaryOperation::Exponential;
    else if ([name isEqualToString:@"gelu"]) *encoding = ane::h14::UnaryOperation::Gelu;
    else if ([name isEqualToString:@"leaky_relu"]) *encoding = ane::h14::UnaryOperation::LeakyRelu;
    else if ([name isEqualToString:@"relu"]) *encoding = ane::h14::UnaryOperation::Relu;
    else if ([name isEqualToString:@"rsqrt"]) *encoding = ane::h14::UnaryOperation::ReciprocalSquareRoot;
    else if ([name isEqualToString:@"sigmoid"]) *encoding = ane::h14::UnaryOperation::Sigmoid;
    else if ([name isEqualToString:@"silu"]) *encoding = ane::h14::UnaryOperation::Silu;
    else if ([name isEqualToString:@"sqrt"]) *encoding = ane::h14::UnaryOperation::SquareRoot;
    else if ([name isEqualToString:@"tanh"]) *encoding = ane::h14::UnaryOperation::Tanh;
    else return NO;
    return YES;
}

static BOOL normEncoding(NSString *name, ane::h14::NormOperation *encoding) {
    if ([name isEqualToString:@"softmax"]) *encoding = ane::h14::NormOperation::Softmax;
    else if ([name isEqualToString:@"layer_norm"]) *encoding = ane::h14::NormOperation::LayerNorm;
    else if ([name isEqualToString:@"reduce_sum"]) *encoding = ane::h14::NormOperation::ReduceSum;
    else if ([name isEqualToString:@"reduce_max"]) *encoding = ane::h14::NormOperation::ReduceMax;
    else if ([name isEqualToString:@"reduce_mean"]) *encoding = ane::h14::NormOperation::ReduceMean;
    else return NO;
    return YES;
}

/// The CHW surface H14 lays a logical MIL shape out as: leading unit
/// dimensions collapse into the batch, and a rank below three pads on the
/// left. Every decoded normalization and reduction surface follows this,
/// including the rank-reduced `keep_dims = false` results.
static BOOL normSurface(NSArray<NSNumber *> *shape,
                        ane::h14::ElementwiseShape *surface,
                        NSInteger *axisShift) {
    NSMutableArray<NSNumber *> *dimensions = [shape mutableCopy];
    NSInteger shift = 0;
    while (dimensions.count > 3 && dimensions[0].unsignedIntegerValue == 1) {
        [dimensions removeObjectAtIndex:0];
        --shift;
    }
    while (dimensions.count && dimensions.count < 3) {
        [dimensions insertObject:@1 atIndex:0];
        ++shift;
    }
    if (dimensions.count != 3) return NO;
    uint64_t extents[3];
    for (NSUInteger index = 0; index < 3; ++index) {
        extents[index] = dimensions[index].unsignedLongLongValue;
        if (!extents[index] || extents[index] > UINT32_MAX) return NO;
    }
    *surface = {static_cast<std::uint32_t>(extents[0]),
                static_cast<std::uint32_t>(extents[1]),
                static_cast<std::uint32_t>(extents[2])};
    if (axisShift) *axisShift = shift;
    return YES;
}

static BOOL int32Literal(ANEGraphArgument *argument, long long *value) {
    if (argument.kind == ANEGraphArgumentKindCall &&
        [argument.calleeName isEqualToString:@"int32"] &&
        argument.callArguments.count == 1)
        argument = argument.callArguments[0].value;
    if (argument.kind != ANEGraphArgumentKindInteger) return NO;
    const char *text = argument.text.UTF8String;
    if (!text) return NO;
    char *end = nullptr;
    long long parsed = std::strtoll(text, &end, 10);
    if (end == text || *end) return NO;
    *value = parsed;
    return YES;
}

/// Resolves a constant axis operand — softmax's `int32` scalar or a rank-1
/// `int32` axes tensor — into the NCHW mask of the physical surface, with
/// `axisShift` mapping logical axes onto the canonical CHW the encoder keys
/// its templates on. Bit `i` of the mask is NCHW axis `i`.
static BOOL constantAxisMask(ANEGraphValue *value, NSUInteger rank,
                             NSInteger axisShift, std::uint32_t *mask) {
    if (!value || ![value.producer.operationName isEqualToString:@"const"] ||
        value.producer.arguments.count || !rank || rank > 4) return NO;
    ANEGraphArgument *literal = value.producer.attributes[@"val"];
    if (!literal || value.type.elementType != ANEElementTypeInt32) return NO;
    NSArray<ANEGraphArgument *> *axes = nil;
    if (value.type.kind == ANEValueTypeKindScalar) {
        axes = @[literal];
    } else {
        if (value.type.kind != ANEValueTypeKindTensor ||
            value.type.shape.count != 1 ||
            literal.kind != ANEGraphArgumentKindCall ||
            ![literal.calleeValueType isEqualToValueType:value.type] ||
            literal.callArguments.count != 1) return NO;
        ANEGraphArgument *payload = literal.callArguments[0].value;
        if (payload.kind != ANEGraphArgumentKindList ||
            payload.elements.count != value.type.shape[0].unsignedIntegerValue)
            return NO;
        axes = payload.elements;
    }
    if (!axes.count) return NO;
    std::uint32_t resolved = 0;
    for (ANEGraphArgument *element in axes) {
        long long axis = 0;
        if (!int32Literal(element, &axis)) return NO;
        if (axis < 0) axis += (long long)rank;
        if (axis < 0 || axis >= (long long)rank) return NO;
        // Canonical CHW index 0 is NCHW axis 1, so the surface bit is shifted.
        const long long surfaceAxis = axis + axisShift + 1;
        if (surfaceAxis < 1 || surfaceAxis > 3) return NO;
        const std::uint32_t bit = 1u << surfaceAxis;
        if (resolved & bit) return NO;
        resolved |= bit;
    }
    *mask = resolved;
    return YES;
}

static uint64_t roundToNearestEven(double value) {
    double lower = std::floor(value);
    double fraction = value - lower;
    return (uint64_t)lower +
        (fraction > 0.5 || (fraction == 0.5 && std::fmod(lower, 2.0) != 0.0));
}

static uint16_t fp16Bits(double value) {
    uint16_t sign = std::signbit(value) ? 0x8000u : 0;
    double magnitude = std::fabs(value);
    if (magnitude == 0.0) return sign;
    if (magnitude < std::ldexp(1.0, -14))
        return sign | (uint16_t)roundToNearestEven(std::ldexp(magnitude, 24));
    int exponent = 0;
    double fraction = std::frexp(magnitude, &exponent);
    int unbiasedExponent = exponent - 1;
    uint64_t significand = roundToNearestEven(std::ldexp(fraction, 11));
    if (significand == 2048) {
        significand = 1024;
        ++unbiasedExponent;
    }
    if (unbiasedExponent > 15) return sign | 0x7c00u;
    return sign | (uint16_t)((unbiasedExponent + 15) << 10) |
        (uint16_t)(significand - 1024);
}

static BOOL floatingText(ANEGraphArgument *argument, double *value) {
    if (argument.kind != ANEGraphArgumentKindFloatingPoint &&
        argument.kind != ANEGraphArgumentKindInteger) return NO;
    const char *text = argument.text.UTF8String;
    if (!text) return NO;
    char *end = nullptr;
    *value = std::strtod(text, &end);
    return end != text && !*end && std::isfinite(*value);
}

static BOOL fp16Scalar(ANEGraphArgument *argument, uint16_t *bits) {
    if (argument.kind == ANEGraphArgumentKindCall &&
        [argument.calleeName isEqualToString:@"fp16"] &&
        argument.callArguments.count == 1)
        argument = argument.callArguments[0].value;
    double value = 0.0;
    if (!floatingText(argument, &value)) return NO;
    *bits = fp16Bits(value);
    return (*bits & 0x7c00u) != 0x7c00u;
}

static BOOL fp32Attribute(ANEGraphArgument *argument, float *valueOut) {
    if (argument.kind != ANEGraphArgumentKindCall ||
        ![argument.calleeName isEqualToString:@"fp32"] ||
        argument.callArguments.count != 1) return NO;
    double parsed = 0.0;
    if (!floatingText(argument.callArguments[0].value, &parsed)) return NO;
    *valueOut = static_cast<float>(parsed);
    return YES;
}

static NSString *stringArgument(ANEGraphArgument *argument) {
    if (argument.kind == ANEGraphArgumentKindCall &&
        [argument.calleeName isEqualToString:@"string"] &&
        argument.callArguments.count == 1)
        argument = argument.callArguments[0].value;
    return argument.kind == ANEGraphArgumentKindString ? argument.text : nil;
}

static BOOL constantValue(ANEGraphValue *value) {
    return [value.producer.operationName isEqualToString:@"const"];
}

static NSUInteger logicalBytes(ANEGraphValue *value) {
    NSUInteger elements = 1;
    for (NSNumber *dimension in value.type.shape)
        elements *= dimension.unsignedIntegerValue;
    return elements * 2;
}

static NSDictionary *binding(ANEGraphValue *value,
                             const ane::h14::TensorLayout &layout) {
    NSMutableArray *physical = [NSMutableArray arrayWithCapacity:6];
    for (std::uint64_t dimension : layout.nchw) [physical addObject:@(dimension)];
    return @{@"name": value.name, @"dtype": @"float16",
        @"shape": value.type.shape, @"logicalBytes": @(logicalBytes(value)),
        @"index": @(layout.index), @"nchw": physical,
        @"allocationBytes": @(layout.allocationBytes)};
}

static HWXObjectBinding *objectBinding(const ane::h14::TensorLayout &layout,
                                       HWXObjectBindingRole role,
                                       NSString *symbol,
                                       NSString *shortName) {
    NSArray<NSNumber *> *shape = @[@(layout.nchw[0]), @(layout.nchw[1]),
        @(layout.nchw[2]), @(layout.nchw[3])];
    NSUInteger batchStride = (NSUInteger)(layout.nchw[1] * layout.nchw[4]);
    NSUInteger storageBytes = (NSUInteger)(layout.nchw[0] * batchStride);
    HWXObjectBinding *binding =
        [[HWXObjectBinding alloc] initWithSymbol:symbol shortName:shortName role:role
            elementType:ANEElementTypeFP16 shape:shape
            rowStrideBytes:(NSUInteger)layout.nchw[5]
            planeStrideBytes:(NSUInteger)layout.nchw[4]
            batchStrideBytes:batchStride storageByteLength:storageBytes];
    binding.allocationByteLength =
        (NSUInteger)layout.allocationBytes;
    return binding;
}

/// Rewrites the surface BAR slots of a one- or two-input task stream. The
/// template stream carries the numbering of the decoded oracles: the first
/// input on slot 6, the output on 7 and the second input on 8. Apple's
/// compiler lays the surfaces out in name order and renumbers every record
/// to its surface's new position, so `slotMap[k]` is the new slot of the
/// surface the template put on slot 6 + k. Other slots (constants, kernel
/// tables) stay where they are.
static std::vector<std::uint8_t> renumberSurfaceSlots(
    std::vector<std::uint8_t> stream, const std::vector<std::uint32_t> &slotMap) {
    auto word = [&](size_t at) {
        std::uint32_t value;
        std::memcpy(&value, &stream[at], 4);
        return value;
    };
    size_t at = 16;
    while (at + 4 <= stream.size()) {
        std::uint32_t words = (word(at) >> 16) & 0x7ff;
        if (!words) { at += 16; continue; }
        size_t end = at + 4 * (size_t)words;
        if (words < 9 || end > stream.size()) break;
        size_t record = at + 4 * ((word(at + 32) & 3) == 3 ? 10 : 9);
        while (record < end) {
            std::uint32_t header = word(record);
            size_t headerAt = record;
            record += 4;
            if (header & (1u << 31)) {
                record += 4 * (1 + (size_t)__builtin_popcount((header >> 15) & 0xffff));
                continue;
            }
            record += 4 * (size_t)(((header >> 15) & 0x3f) + 1);
            if (!(header & (1u << 29))) continue;
            std::uint32_t slot = (header >> 23) & 0x3f;
            if (slot < 6 || slot >= 6 + slotMap.size()) continue;
            header = (header & ~(0x3fu << 23)) | (slotMap[slot - 6] << 23);
            std::memcpy(&stream[headerAt], &header, 4);
        }
        at = (end + 15) & ~(size_t)15;
    }
    return stream;
}

/// `surfaceNames` holds the MIL names of the inputs then the output. Apple's
/// h17 objects lay their surfaces out in ascending name order (six naming
/// probes, receipts/2026-10-03-h17-target) and number the task stream's
/// slots to match, so H17 and H18 sort by name. The H14 attention and
/// residual encoders already number their BARs in this order; other H14
/// paths keep their original input-then-output container layout.
static NSData *encodeHWX(const ane::h14::Program &program,
                         HWXObjectArchitecture architecture,
                         NSArray<NSString *> *surfaceNames, NSError **error,
                         BOOL residual = NO) {
    std::vector<std::uint8_t> taskStream = program.taskStream;
    const BOOL attention = architecture == HWXObjectArchitectureH14 && program.inputs.size() == 3;
    const BOOL namedSurfaces = architecture != HWXObjectArchitectureH14 || attention || residual;
    if (namedSurfaces &&
        surfaceNames.count != program.inputs.size() + 1) {
        if (error) *error = [NSError errorWithDomain:@"dev.maderix.H14"
            code:3 userInfo:@{NSLocalizedDescriptionKey:
                @"every surface needs a MIL name to be laid out"}];
        return nil;
    }
    NSMutableArray<HWXObjectBinding *> *bindings = [NSMutableArray array];
    for (NSUInteger index = 0; index < program.inputs.size(); ++index) {
        NSString *name = namedSurfaces ? surfaceNames[index] :
            [NSString stringWithFormat:@"input%lu", (unsigned long)index];
        [bindings addObject:objectBinding(program.inputs[index],
            HWXObjectBindingRoleInput, name, name)];
    }
    NSString *outputName = namedSurfaces
        ? surfaceNames[program.inputs.size()] : @"output0";
    // Apple's h17/h18 tensor descriptors carry '<name>@output' as the output
    // symbol; inputs and every shortName keep the bare MIL name.
    NSString *outputSymbol = namedSurfaces
        ? [outputName stringByAppendingString:@"@output"] : outputName;
    [bindings addObject:objectBinding(program.output,
        HWXObjectBindingRoleOutput, outputSymbol, outputName)];
    if (attention) {
        // BARs in the task stream were assigned when the package bindings
        // were built. Lay out the HWX segments in that same order.
        NSMutableArray *ordered = [bindings mutableCopy];
        for (NSUInteger i = 0; i < program.inputs.size(); ++i)
            ordered[program.inputs[i].index - 4] = bindings[i];
        ordered[program.output.index - 4] = bindings.lastObject;
        bindings = ordered;
    } else if (residual) {
        // The residual stream already addresses BARs in symbol order.
        if (program.output.index == 4) [bindings exchangeObjectAtIndex:0 withObjectAtIndex:1];
    } else if (namedSurfaces) {
        // The current compiler stamps bit 0 of the stream's leading word on
        // h17/h18 single-task objects; the decoded templates carry zero.
        if (taskStream.size() >= sizeof(std::uint32_t)) {
            std::uint32_t firstWord;
            std::memcpy(&firstWord, taskStream.data(), sizeof(firstWord));
            firstWord |= 1u;
            std::memcpy(taskStream.data(), &firstWord, sizeof(firstWord));
        }
        NSMutableArray<NSNumber *> *order = [NSMutableArray array];
        for (NSUInteger index = 0; index < bindings.count; ++index)
            [order addObject:@(index)];
        [order sortUsingComparator:^NSComparisonResult(NSNumber *left,
                                                       NSNumber *right) {
            return [surfaceNames[left.unsignedIntegerValue]
                compare:surfaceNames[right.unsignedIntegerValue]];
        }];
        NSMutableArray<HWXObjectBinding *> *sorted = [NSMutableArray array];
        for (NSNumber *index in order)
            [sorted addObject:bindings[index.unsignedIntegerValue]];
        bindings = sorted;
        const NSUInteger inputCount = program.inputs.size();
        if (inputCount == 1 || inputCount == 2) {
            NSUInteger position[3] = {0, 0, 0};
            for (NSUInteger place = 0; place < order.count; ++place)
                position[order[place].unsignedIntegerValue] = place;
            std::vector<std::uint32_t> slotMap = {
                (std::uint32_t)(6 + position[0]),
                (std::uint32_t)(6 + position[inputCount])};
            if (inputCount == 2)
                slotMap.push_back((std::uint32_t)(6 + position[1]));
            taskStream = renumberSurfaceSlots(taskStream, slotMap);
        }
    }
    NSData *task = [NSData dataWithBytes:taskStream.data() length:taskStream.size()];
    NSData *constants = [NSData dataWithBytes:program.constants.data()
                                       length:program.constants.size()];
    // firstTaskByteLength stays zero: the descriptor records the whole text
    // word count at 0x824, not the first task's size. H17 and H18 keep the
    // per-program unresolved word at 0x890, the slot the 0x8a0-byte layout
    // writes as its format code; H14 keeps it at 0x880.
    const BOOL h14 = architecture == HWXObjectArchitectureH14;
    HWXObjectProgramInfo *info = [[HWXObjectProgramInfo alloc]
        initWithTaskCount:program.taskCount
        recordCount:program.programRecordCount
        formatCode:h14 ? 0 : program.unresolvedDescriptorWord
        scratchByteLength:0 descriptorLayout:HWXProgramDescriptorLayoutLinear];
    info.unresolvedDescriptorWord = program.unresolvedDescriptorWord;
    info.h14ScratchDescriptorWord = program.scratchDescriptorWord;
    info.scratchAllocationByteLength = program.scratchAllocationBytes;
    if (!program.kernelTable.empty())
        info.kernelTable = [NSData dataWithBytes:program.kernelTable.data()
                                          length:program.kernelTable.size()];
    return [HWXObjectWriter buildObjectForArchitecture:architecture
        taskDescriptor:task constantRegion:constants bindings:bindings
        kernelRelocationOffsets:@[] programInfo:info error:error];
}

/// One fp16 scalar operand of a mul or add: a constant of type fp16 scalar whose literal has exactly `bits`.
static BOOL scalarOperation(ANEGraphOperation *operation, NSString *name,
                            ANEGraphValue *x, uint16_t bits) {
    ANEGraphValue *y = operation.operands[@"y"].value;
    uint16_t literal = 0;
    return [operation.operationName isEqualToString:name] &&
           operation.arguments.count == 2 && operation.operands[@"x"].value == x &&
           y && constantValue(y) && y.type.kind == ANEValueTypeKindScalar &&
           y.type.elementType == ANEElementTypeFP16 && !y.producer.arguments.count &&
           fp16Scalar(y.producer.attributes[@"val"], &literal) && literal == bits;
}

/// Matches the straight-line scaled exp chain, which Apple compiles to one three-task program:
/// e = exp(x), c = mul(x, 16 K), g = add(c, 16), p = mul(e, g), y = mul(p, 0.0625), with 16 K = fp16 0x1b18, over one fp16 [1, C, 1, 1] input.
/// Every other order, constant or surface is outside the decoded envelope.
static BOOL expScaledChainPlan(ANEGraphFunction *function,
                               NSArray<ANEGraphOperation *> *operations,
                               std::uint32_t *channels) {
    if (operations.count != 5 || function.inputs.count != 1) return NO;
    ANEGraphValue *x = function.inputs[0];
    ane::h14::ElementwiseShape shape{};
    if (!elementwiseShape(x, &shape) || shape.height != 1 || shape.width != 1)
        return NO;
    for (ANEGraphOperation *operation in operations)
        if (!tensor(operation.results[0], x.type.shape)) return NO;
    ANEGraphOperation *exponential = operations[0], *scaled = operations[1],
                      *shifted = operations[2], *product = operations[3],
                      *result = operations[4];
    ANEGraphValue *e = exponential.results[0], *c = scaled.results[0],
                  *g = shifted.results[0], *p = product.results[0];
    if (![exponential.operationName isEqualToString:@"exp"] ||
        exponential.arguments.count != 1 || exponential.operands[@"x"].value != x ||
        !scalarOperation(scaled, @"mul", x, 0x1b18) ||
        !scalarOperation(shifted, @"add", c, 0x4c00) ||
        ![product.operationName isEqualToString:@"mul"] ||
        product.arguments.count != 2 || product.operands[@"x"].value != e ||
        product.operands[@"y"].value != g ||
        !scalarOperation(result, @"mul", p, 0x2c00) ||
        !ane::h14::supportsExpScaledChainParity(shape.channels))
        return NO;
    *channels = shape.channels;
    return YES;
}

static BOOL residualActivationPlan(ANEGraphFunction *function,
                                   NSArray<ANEGraphOperation *> *ops,
                                   ane::h14::UnaryOperation *op,
                                   ane::h14::ElementwiseShape *shape,
                                   BOOL *validShape) {
    if (ops.count != 2 || function.inputs.count != 1) return NO;
    ANEGraphValue *input = function.inputs[0], *activated = ops[0].results[0];
    if (input.type.kind != ANEValueTypeKindTensor ||
        input.type.elementType != ANEElementTypeFP16 ||
        !tensor(activated, input.type.shape) ||
        !tensor(ops[1].results[0], input.type.shape) ||
        !unaryEncoding(ops[0].operationName, op) ||
        (*op != ane::h14::UnaryOperation::Relu &&
         *op != ane::h14::UnaryOperation::Gelu &&
         *op != ane::h14::UnaryOperation::Silu) ||
        ops[0].operands[@"x"].value != input) return NO;
    const BOOL gelu = *op == ane::h14::UnaryOperation::Gelu;
    if (ops[0].arguments.count != (gelu ? 2u : 1u) ||
        (gelu && ![stringArgument(ops[0].arguments[@"mode"]) isEqualToString:@"EXACT"])) return NO;
    ANEGraphValue *x = ops[1].operands[@"x"].value, *y = ops[1].operands[@"y"].value;
    if (![ops[1].operationName isEqualToString:@"add"] || ops[1].arguments.count != 2 ||
        !((x == input && y == activated) || (x == activated && y == input)))
        return NO;
    *validShape = elementwiseShape(input, shape);
    return YES;
}

struct H14ParityPlan {
    BOOL unary;
    BOOL scalarConstant;
    ane::h14::UnaryOperation unaryOperation;
    ane::h14::BinaryOperation binaryOperation;
    uint16_t scalarBits;
    ane::h14::ElementwiseShape shape;
    ane::h14::ElementwiseShape operand;
};

/// Apple emits a different program per gelu mode, so each approximation is its
/// own encoder operation.
static BOOL geluEncoding(NSString *mode, ane::h14::UnaryOperation *encoding) {
    if ([mode isEqualToString:@"EXACT"]) *encoding = ane::h14::UnaryOperation::Gelu;
    else if ([mode isEqualToString:@"SIGMOID_APPROXIMATION"])
        *encoding = ane::h14::UnaryOperation::GeluSigmoidApproximation;
    else if ([mode isEqualToString:@"TANH_APPROXIMATION"])
        *encoding = ane::h14::UnaryOperation::GeluTanhApproximation;
    else return NO;
    return YES;
}

/// Matches the final chain operation a decoded matmul epilogue folds into
/// the producer's compute task: relu, a lookup-table unary (its argument
/// contract is the standalone parity contract, so elu/leaky_relu/rsqrt keep
/// their decoded alpha and epsilon values), or a multiply by an fp16 scalar
/// constant, which the `0xd10` output-scale word carries verbatim. `unary`
/// returns the decoded table operation for a lookup-table consumer and
/// `scaleBits` the fp16 multiplier for a scalar multiply.
static BOOL chainEpilogue(ANEGraphOperation *operation,
                          ane::h14::UnaryOperation *unary,
                          uint16_t *scaleBits) {
    NSString *name = operation.operationName;
    if ([name isEqualToString:@"relu"])
        return operation.arguments.count == 1 && operation.operands[@"x"].value;
    if ([name isEqualToString:@"mul"]) {
        ANEGraphValue *x = operation.operands[@"x"].value;
        ANEGraphValue *y = operation.operands[@"y"].value;
        if (operation.arguments.count != 2 || !x || !y ||
            constantValue(x) == constantValue(y))
            return NO;
        ANEGraphValue *constant = constantValue(x) ? x : y;
        if (constant.type.kind != ANEValueTypeKindScalar ||
            constant.type.elementType != ANEElementTypeFP16 ||
            constant.producer.arguments.count ||
            !fp16Scalar(constant.producer.attributes[@"val"], scaleBits))
            return NO;
        return YES;
    }
    ane::h14::UnaryOperation encoding;
    if (!unaryEncoding(name, &encoding)) return NO;
    BOOL leaky = [name isEqualToString:@"leaky_relu"];
    BOOL elu = [name isEqualToString:@"elu"];
    BOOL gelu = [name isEqualToString:@"gelu"];
    // rsqrt requires NE 0xd04=0x121c08 and epsilon word 0xd0c=0x11 (fp16 1e-6),
    // which fuseMatmulLutPostOperation's 0xd04 |= 0x20000 LUT path does not encode.
    if ([name isEqualToString:@"rsqrt"]) return NO;
    float alpha = 0.0f;
    if (operation.arguments.count != (leaky || elu || gelu ? 2u : 1u) ||
        (leaky && (!fp32Attribute(operation.arguments[@"alpha"], &alpha) ||
                   fp16Bits(alpha) != 0x3000)) ||
        (elu && (!fp32Attribute(operation.arguments[@"alpha"], &alpha) ||
                 fp16Bits(alpha) != 0x3c00)) ||
        (gelu && !geluEncoding(stringArgument(operation.arguments[@"mode"]),
                               &encoding)))
        return NO;
    if (ane::h14::unaryLutTable(encoding).empty()) return NO;
    *unary = encoding;
    return YES;
}

/// Matches a decoded multi-matvec chain: two producers back-to-back, or two
/// producers with a shape-preserving decoded epilogue (relu or a
/// lookup-table unary) folded between them. Sets *pattern and, for the
/// lookup-table pattern, *unary. Weight resolution and the geometry lookup
/// happen at emit time.
static BOOL chainMatvecSequence(NSArray<ANEGraphOperation *> *operations,
                                ane::h14::ChainPattern *pattern,
                                ane::h14::UnaryOperation *unary) {
    auto matvec = [](ANEGraphOperation *operation) {
        NSString *name = operation.operationName;
        return [name isEqualToString:@"matmul"] ||
            [name isEqualToString:@"linear"];
    };
    if (operations.count == 2) {
        if (!matvec(operations[0]) || !matvec(operations[1])) return NO;
        *pattern = ane::h14::ChainPattern::MatvecMatvec;
        return YES;
    }
    if (operations.count == 3) {
        if (!matvec(operations[0]) || !matvec(operations[2])) return NO;
        ANEGraphOperation *middle = operations[1];
        ane::h14::UnaryOperation epilogue{};
        uint16_t scale;
        if (!chainEpilogue(middle, &epilogue, &scale) ||
            [middle.operationName isEqualToString:@"mul"])
            return NO;
        // The epilogue must read the first producer's result and keep its
        // fp16 shape, and the second producer must read the epilogue's
        // result; the second producer's constant-weight check covers the
        // remaining wiring.
        ANEGraphValue *fed = middle.operands[@"x"].value;
        if (fed != operations[0].results[0] ||
            !tensor(operations[0].results[0], middle.results[0].type.shape))
            return NO;
        ANEGraphValue *secondFed = operations[2].operands[@"x"].value;
        if (secondFed != middle.results[0]) return NO;
        *pattern = [middle.operationName isEqualToString:@"relu"]
            ? ane::h14::ChainPattern::MatvecReluMatvec
            : ane::h14::ChainPattern::MatvecLutMatvec;
        *unary = epilogue;
        return YES;
    }
    return NO;
}

/// The decoded shapes a tensor may lower through: its literal NCHW geometry
/// when spatial, and its channel-flattened form, which shares the physical
/// 64-byte row layout the pipeline packs logical tensors into.
static NSUInteger parityShapes(ANEGraphValue *value,
                               ane::h14::ElementwiseShape shapes[2]) {
    NSUInteger elements = 0;
    if (!tensorElementCount(value, &elements) || elements > UINT32_MAX) return 0;
    NSUInteger count = 0;
    ane::h14::ElementwiseShape literal{};
    if (elementwiseShape(value, &literal) &&
        (literal.height != 1 || literal.width != 1))
        shapes[count++] = literal;
    shapes[count++] = {static_cast<std::uint32_t>(elements), 1, 1};
    return count;
}

/// Matches the operations whose `generation` task streams are decoded
/// word-for-word from Apple oracles, so they encode as one whole-tensor
/// program.
static BOOL parityPlan(ANEGraphOperation *operation,
                       ane::h14::Generation generation, H14ParityPlan *plan) {
    ANEGraphValue *x = operation.operands[@"x"].value;
    ANEGraphValue *y = operation.operands[@"y"].value;
    NSString *name = operation.operationName;
    H14ParityPlan candidate{};
    ane::h14::ElementwiseShape shapes[2];
    NSUInteger shapeCount = parityShapes(operation.results[0], shapes);
    if (!shapeCount || !tensor(x, operation.results[0].type.shape)) return NO;
    BOOL leaky = [name isEqualToString:@"leaky_relu"];
    BOOL elu = [name isEqualToString:@"elu"];
    BOOL gelu = [name isEqualToString:@"gelu"];
    BOOL rsqrt = [name isEqualToString:@"rsqrt"];
    if (unaryEncoding(name, &candidate.unaryOperation)) {
        uint16_t alphaBits = 0;
        float epsilon = 0.0f, alpha = 0.0f;
        if (operation.arguments.count != (leaky || elu || gelu || rsqrt ? 2u : 1u) ||
            (leaky && (!fp32Attribute(operation.arguments[@"alpha"], &alpha) ||
                       (alphaBits = fp16Bits(alpha)) != 0x3000)) ||
            (elu && (!fp32Attribute(operation.arguments[@"alpha"], &alpha) ||
                     (alphaBits = fp16Bits(alpha)) != 0x3c00)) ||
            (gelu && !geluEncoding(stringArgument(operation.arguments[@"mode"]),
                                   &candidate.unaryOperation)) ||
            (rsqrt && (!fp32Attribute(operation.arguments[@"epsilon"], &epsilon) ||
                       epsilon != 1e-6f)))
            return NO;
        for (NSUInteger index = 0; index < shapeCount; ++index) {
            if (!ane::h14::supportsElementwise(generation,
                    candidate.unaryOperation, shapes[index])) continue;
            candidate.shape = shapes[index];
            candidate.unary = YES;
            *plan = candidate;
            return YES;
        }
        return NO;
    }
    if (!binaryEncoding(name, &candidate.binaryOperation) ||
        operation.arguments.count != 2 || !y || constantValue(x)) return NO;
    BOOL runtime = !constantValue(y);
    // A runtime operand may be any decoded broadcast surface, not just the
    // result's own; a constant operand is a finite fp16 scalar supported by
    // the target's elementwise scalar encoder.
    ane::h14::ElementwiseShape operands[2];
    NSUInteger operandCount = 0;
    if (runtime) {
        operandCount = parityShapes(y, operands);
        if (!operandCount) return NO;
    } else if (y.type.kind != ANEValueTypeKindScalar ||
               y.type.elementType != ANEElementTypeFP16 ||
               y.producer.arguments.count ||
               !fp16Scalar(y.producer.attributes[@"val"], &candidate.scalarBits)) {
        return NO;
    }
    for (NSUInteger index = 0; index < shapeCount; ++index)
        for (NSUInteger operandIndex = 0;
             operandIndex < (runtime ? operandCount : 1u); ++operandIndex) {
            const ane::h14::ElementwiseShape operand =
                runtime ? operands[operandIndex] : shapes[index];
            if (!ane::h14::supportsElementwise(generation,
                    candidate.binaryOperation, shapes[index], operand, !runtime,
                    candidate.scalarBits))
                continue;
            candidate.shape = shapes[index];
            candidate.operand = operand;
            candidate.scalarConstant = !runtime;
            *plan = candidate;
            return YES;
        }
    return NO;
}

static BOOL boolean(ANEGraphArgument *argument, BOOL expected) {
    if (argument.kind == ANEGraphArgumentKindValue) {
        ANEGraphOperation *producer = argument.value.producer;
        if (![producer.operationName isEqualToString:@"const"] ||
            producer.results[0].type.kind != ANEValueTypeKindScalar ||
            producer.results[0].type.elementType != ANEElementTypeBool) return NO;
        argument = producer.attributes[@"val"];
    }
    if (argument.kind == ANEGraphArgumentKindCall &&
        [argument.calleeName isEqualToString:@"bool"] &&
        argument.callArguments.count == 1)
        argument = argument.callArguments[0].value;
    return argument.kind == ANEGraphArgumentKindBoolean &&
        [argument.text isEqualToString:expected ? @"true" : @"false"];
}

struct AttentionPlan {
    ane::h14::ElementwiseShape geometry;
    std::uint16_t scale = 0x3c00;
    std::array<std::uint32_t, 4> slots;
};

static BOOL attentionMatmul(ANEGraphOperation *op, BOOL transposeY) {
    return [op.operationName isEqualToString:@"matmul"] && op.arguments.count == 4 &&
        boolean(op.arguments[@"transpose_x"], NO) && boolean(op.arguments[@"transpose_y"], transposeY);
}

static BOOL attentionChainPlan(ANEGraphFunction *function, NSArray<ANEGraphOperation *> *ops,
                               AttentionPlan *plan, NSArray<ANEGraphValue *> *__autoreleasing *inputs) {
    if (function.inputs.count != 3 || (ops.count != 3 && ops.count != 4)) return NO;
    ANEGraphOperation *qk = ops[0], *softmax = ops[ops.count - 2], *pv = ops.lastObject;
    ANEGraphValue *q = qk.operands[@"x"].value, *k = qk.operands[@"y"].value;
    ANEGraphValue *v = pv.operands[@"y"].value, *output = pv.results[0];
    if (!attentionMatmul(qk, YES) || !attentionMatmul(pv, NO) || q == k || q == v || k == v ||
        ![function.inputs containsObject:q] || ![function.inputs containsObject:k] ||
        ![function.inputs containsObject:v]) return NO;
    NSArray *shape = q.type.shape;
    NSInteger shift;
    if ((shape.count != 3 && shape.count != 4) || !normSurface(shape, &plan->geometry, &shift) ||
        !tensor(q, shape) || !tensor(k, shape) || !tensor(v, shape) || !tensor(output, shape)) return NO;
    NSMutableArray *scores = [shape mutableCopy];
    scores[shape.count - 1] = shape[shape.count - 2];
    ANEGraphValue *logits = qk.results[0];
    if (!tensor(logits, scores)) return NO;
    if (ops.count == 4) {
        ANEGraphOperation *mul = ops[1];
        ANEGraphValue *x = mul.operands[@"x"].value, *y = mul.operands[@"y"].value;
        ANEGraphValue *scale = x == logits ? y : y == logits ? x : nil;
        if (![mul.operationName isEqualToString:@"mul"] || mul.arguments.count != 2 ||
            !constantValue(scale) || scale.producer.arguments.count ||
            scale.type.kind != ANEValueTypeKindScalar || scale.type.elementType != ANEElementTypeFP16 ||
            !fp16Scalar(scale.producer.attributes[@"val"], &plan->scale) ||
            !tensor(mul.results[0], scores)) return NO;
        logits = mul.results[0];
    }
    ANEGraphValue *axis = softmax.operands[@"axis"].value;
    std::uint32_t mask;
    if (![softmax.operationName isEqualToString:@"softmax"] || softmax.arguments.count != 2 ||
        softmax.operands[@"x"].value != logits || axis.type.kind != ANEValueTypeKindScalar ||
        !constantAxisMask(axis, shape.count, shift, &mask) || mask != 8 ||
        !tensor(softmax.results[0], scores) || pv.operands[@"x"].value != softmax.results[0]) return NO;
    NSArray *names = @[q.name, k.name, v.name, output.name];
    NSArray *sorted = [names sortedArrayUsingSelector:@selector(compare:)];
    for (NSUInteger i = 0; i < names.count; ++i)
        plan->slots[i] = 4 + (std::uint32_t)[sorted indexOfObject:names[i]];
    *inputs = @[q, k, v];
    return YES;
}

/// Matches the softmax, layer_norm, and reduction programs whose whole H14
/// task streams are decoded from Apple oracles. For layer_norm, `epsilon` may
/// be any finite positive value whose fp16 representation is positive and
/// finite (patched into PE word 0x908 when distinct from the decoded 1e-5
/// bits 0x00a8), and layer_norm must carry no gamma or beta: Apple's compiler
/// in this harness rejects every affine form on H14 exactly as it does on H13,
/// so no oracle covers one (17 rejected `h14norm_*_affine` cases).
static BOOL normParityPlan(ANEGraphOperation *operation,
                           ane::h14::NormOperation *operationOut,
                           ane::h14::NormShape *shapeOut,
                           std::uint16_t *epsilonBitsOut) {
    ANEGraphValue *x = operation.operands[@"x"].value;
    NSString *name = operation.operationName;
    ane::h14::NormOperation encoding{};
    ane::h14::NormShape shape{};
    if (!normEncoding(name, &encoding) || !x) return NO;
    const BOOL softmax = encoding == ane::h14::NormOperation::Softmax;
    const BOOL layerNorm = encoding == ane::h14::NormOperation::LayerNorm;
    NSInteger inputShift = 0;
    if (!fp16Tensor(x) || !fp16Tensor(operation.results[0]) ||
        !normSurface(x.type.shape, &shape.input, &inputShift) ||
        !normSurface(operation.results[0].type.shape, &shape.output, nullptr))
        return NO;
    if (!constantAxisMask(operation.operands[softmax ? @"axis" : @"axes"].value,
                          x.type.shape.count, inputShift, &shape.axisMask))
        return NO;
    float epsilon = 0.0f;
    std::uint16_t epsilonBits = 0x00a8u;
    if (softmax) {
        if (operation.arguments.count != 2) return NO;
    } else if (layerNorm) {
        if (operation.arguments.count != 3 ||
            !fp32Attribute(operation.arguments[@"epsilon"], &epsilon) ||
            !std::isfinite(epsilon) || epsilon <= 0.0f) return NO;
        epsilonBits = fp16Bits(epsilon);
    } else {
        if (operation.arguments.count != 3) return NO;
    }
    shape.keepDims = softmax || layerNorm ||
        boolean(operation.arguments[@"keep_dims"], YES);
    if (!shape.keepDims && !boolean(operation.arguments[@"keep_dims"], NO))
        return NO;
    if (!ane::h14::supportsNormParity(encoding, shape, epsilonBits)) return NO;
    *operationOut = encoding;
    *shapeOut = shape;
    *epsilonBitsOut = epsilonBits;
    return YES;
}

/// The logical geometry of a rank-two or higher fp16 matmul. Every leading
/// dimension collapses into `rows`, because Apple's x surface is one dense
/// [1, 1, rows, reduction] plane however the MIL shape spells the batch.
struct H14ConvPlan {
    ane::h14::ConvShape shape;
    ANEGraphValue *weight;
    ANEGraphValue *bias;
};

/// Resolves a rank-1 `int32` constant into its literal values.
static BOOL int32Vector(ANEGraphValue *value, NSUInteger count,
                        long long *values) {
    if (!value || !constantValue(value) || value.producer.arguments.count ||
        value.type.kind != ANEValueTypeKindTensor ||
        value.type.elementType != ANEElementTypeInt32 ||
        value.type.shape.count != 1 ||
        value.type.shape[0].unsignedIntegerValue != count) return NO;
    ANEGraphArgument *literal = value.producer.attributes[@"val"];
    if (literal.kind != ANEGraphArgumentKindCall ||
        ![literal.calleeValueType isEqualToValueType:value.type] ||
        literal.callArguments.count != 1) return NO;
    ANEGraphArgument *payload = literal.callArguments[0].value;
    if (payload.kind != ANEGraphArgumentKindList ||
        payload.elements.count != count) return NO;
    for (NSUInteger index = 0; index < count; ++index)
        if (!int32Literal(payload.elements[index], &values[index])) return NO;
    return YES;
}

static BOOL int32Scalar(ANEGraphValue *value, long long *result) {
    if (!value || !constantValue(value) || value.producer.arguments.count ||
        value.type.kind != ANEValueTypeKindScalar ||
        value.type.elementType != ANEElementTypeInt32) return NO;
    return int32Literal(value.producer.attributes[@"val"], result);
}

/// Matches a two-operation `layer_norm -> matmul/linear` chain whose
/// normalization reduces the last axis with no affine gamma/beta and a
/// positive finite fp16 epsilon.
static BOOL chainLnMatvecSequence(NSArray<ANEGraphOperation *> *operations,
                                  std::uint16_t *epsilonBitsOut) {
    if (operations.count != 2) return NO;
    ANEGraphOperation *ln = operations[0];
    ANEGraphOperation *proj = operations[1];
    if (![ln.operationName isEqualToString:@"layer_norm"]) return NO;
    if (![proj.operationName isEqualToString:@"matmul"] &&
        ![proj.operationName isEqualToString:@"linear"])
        return NO;
    ANEGraphValue *x = ln.operands[@"x"].value;
    ANEGraphValue *normOut = ln.results[0];
    if (!x || !fp16Tensor(x) || !fp16Tensor(normOut) ||
        x.type.shape.count < 2 || !tensor(normOut, x.type.shape) ||
        proj.operands[@"x"].value != normOut)
        return NO;
    // Reject affine layer_norm (gamma/beta) or unexpected attributes.
    if (ln.arguments.count != 3) return NO;
    ANEGraphValue *axesValue = ln.operands[@"axes"].value;
    long long axis = 0;
    if (!int32Vector(axesValue, 1, &axis) && !int32Scalar(axesValue, &axis))
        return NO;
    const long long rank = static_cast<long long>(x.type.shape.count);
    if (axis < 0) axis += rank;
    if (axis != rank - 1) return NO;
    float epsilon = 0.0f;
    if (!fp32Attribute(ln.arguments[@"epsilon"], &epsilon) ||
        !std::isfinite(epsilon) || epsilon <= 0.0f)
        return NO;
    const std::uint16_t bits = fp16Bits(epsilon);
    if ((bits & 0x8000u) != 0 || (bits & 0x7fffu) == 0 ||
        (bits & 0x7c00u) == 0x7c00u)
        return NO;
    *epsilonBitsOut = bits;
    return YES;
}

static BOOL constantString(ANEGraphValue *value, NSString **text) {
    if (!value || !constantValue(value) || value.producer.arguments.count ||
        value.type.elementType != ANEElementTypeString) return NO;
    NSString *resolved = stringArgument(value.producer.attributes[@"val"]);
    if (!resolved) return NO;
    *text = resolved;
    return YES;
}

/// The CHW surface a convolution operand covers: a rank-4 NCHW tensor with a
/// batch of one, which is the only form the decoded corpus carries.
static BOOL convSurface(ANEGraphValue *value, ane::h14::ElementwiseShape *shape) {
    return elementwiseShape(value, shape);
}

/// Matches the convolutions whose whole H14 task stream and constant section
/// are decoded from Apple oracles.
///
/// coremltools 9d9de1aebd4f082fb9e7076c9799a1b5f29ba5e4 defines `conv` with a
/// `[Cout, Cin / groups, kh, kw]` weight, square `strides` and `dilations`
/// vectors, and either an explicit `pad` with `pad_type="custom"` or the
/// `same`, `same_lower` and `valid` spellings. The decoded corpus covers
/// square kernels, unit dilations, `same` and `valid`, and the explicit `pad`
/// vector only when it is all zeroes, which is what those two spellings emit.
static BOOL convParityPlan(ANEGraphOperation *operation, H14ConvPlan *plan) {
    if (![operation.operationName isEqualToString:@"conv"]) return NO;
    ANEGraphValue *x = operation.operands[@"x"].value;
    ANEGraphValue *weight = operation.operands[@"weight"].value;
    ANEGraphValue *bias = operation.operands[@"bias"].value;
    H14ConvPlan candidate{};
    candidate.weight = weight;
    candidate.bias = bias;
    if (!x || !weight || !fp16Tensor(weight) || weight.type.shape.count != 4 ||
        !convSurface(x, &candidate.shape.input) ||
        !convSurface(operation.results[0], &candidate.shape.output)) return NO;
    if (operation.arguments.count != (bias ? 8u : 7u)) return NO;
    NSString *padType = nil;
    long long strides[2] = {0, 0}, dilations[2] = {0, 0}, padding[4] = {0, 0, 0, 0};
    long long groups = 1;
    if (!constantString(operation.operands[@"pad_type"].value, &padType) ||
        !int32Vector(operation.operands[@"strides"].value, 2, strides) ||
        !int32Vector(operation.operands[@"dilations"].value, 2, dilations) ||
        !int32Vector(operation.operands[@"pad"].value, 4, padding) ||
        !int32Scalar(operation.operands[@"groups"].value, &groups)) return NO;
    if (![padType isEqualToString:@"same"] && ![padType isEqualToString:@"valid"])
        return NO;
    if (strides[0] != strides[1] || dilations[0] != 1 || dilations[1] != 1 ||
        strides[0] < 1 || groups < 1) return NO;
    for (NSUInteger index = 0; index < 4; ++index)
        if (padding[index]) return NO;
    const std::uint32_t kernel = weight.type.shape[2].unsignedIntValue;
    if (weight.type.shape[3].unsignedIntValue != kernel || !kernel) return NO;
    if (weight.type.shape[0].unsignedIntValue != candidate.shape.output.channels)
        return NO;
    if (!candidate.shape.input.channels ||
        candidate.shape.input.channels % groups ||
        weight.type.shape[1].unsignedIntValue !=
            candidate.shape.input.channels / groups) return NO;
    // The result surface must be what the pad type asks for: `same` covers
    // ceil(D / stride) and `valid` covers floor((D - kernel) / stride) + 1.
    const std::uint32_t extents[2] = {candidate.shape.input.height,
                                      candidate.shape.input.width};
    const std::uint32_t results[2] = {candidate.shape.output.height,
                                      candidate.shape.output.width};
    for (NSUInteger axis = 0; axis < 2; ++axis) {
        const std::uint32_t stride = static_cast<std::uint32_t>(strides[0]);
        if ([padType isEqualToString:@"same"]) {
            if (results[axis] != (extents[axis] + stride - 1) / stride) return NO;
        } else {
            if (extents[axis] < kernel ||
                results[axis] != (extents[axis] - kernel) / stride + 1) return NO;
        }
    }
    candidate.shape.kernel = kernel;
    candidate.shape.kernelWidth = kernel;
    candidate.shape.stride = static_cast<std::uint32_t>(strides[0]);
    candidate.shape.groups = static_cast<std::uint32_t>(groups);
    candidate.shape.bias = bias != nil;
    if (bias && (!fp16Tensor(bias) || bias.type.shape.count != 1 ||
                 bias.type.shape[0].unsignedIntValue !=
                     candidate.shape.output.channels)) return NO;
    if (!ane::h14::supportsConvParity(candidate.shape)) return NO;
    *plan = candidate;
    return YES;
}

static BOOL matvecGeometry(ANEGraphValue *x, ANEGraphValue *result,
                           NSUInteger *rows, NSUInteger *reduction,
                           NSUInteger *columns) {
    if (!fp16Tensor(x) || !fp16Tensor(result)) return NO;
    NSArray<NSNumber *> *inputShape = x.type.shape;
    NSArray<NSNumber *> *outputShape = result.type.shape;
    NSUInteger rank = inputShape.count;
    if (rank < 2 || outputShape.count != rank) return NO;
    NSUInteger rowCount = 1;
    for (NSUInteger index = 0; index + 1 < rank; ++index) {
        NSUInteger dimension = inputShape[index].unsignedIntegerValue;
        if (!dimension || outputShape[index].unsignedIntegerValue != dimension ||
            rowCount > NSUIntegerMax / dimension) return NO;
        rowCount *= dimension;
    }
    NSUInteger inner = inputShape[rank - 1].unsignedIntegerValue;
    NSUInteger outer = outputShape[rank - 1].unsignedIntegerValue;
    if (!inner || !outer || inner > UINT32_MAX || outer > UINT32_MAX ||
        rowCount > UINT32_MAX || inner > NSUIntegerMax / 2 / outer) return NO;
    *rows = rowCount;
    *reduction = inner;
    *columns = outer;
    return YES;
}

/// Matches the matmul and linear operations whose two-task streams are
/// decoded word-for-word from Apple oracles of `target`, and resolves their
/// weight (and optional H14 linear bias) to the row-major fp16 form the
/// encoder packs.
static BOOL matvecPlan(ANEGraphOperation *operation, const ParityTarget &target,
                       NSURL *modelRoot, ANEDiagnosticEngine *diagnostics,
                       ane::h14::MatvecShape *shape,
                       NSData *__autoreleasing *weightsOut,
                       NSData *__autoreleasing *biasOut, BOOL forChain) {
    BOOL linear = [operation.operationName isEqualToString:@"linear"];
    ANEGraphValue *x = operation.operands[@"x"].value;
    ANEGraphValue *y = linear ? operation.operands[@"weight"].value
                              : operation.operands[@"y"].value;
    ANEGraphValue *bias = linear ? operation.operands[@"bias"].value : nil;
    if (bias && target.generation != ane::h14::Generation::H14)
        return reject(diagnostics, [NSString stringWithFormat:
            @"%@ emits one program per artifact, so a linear bias has no encoder",
            target.name], operation, code(target, @"linear-bias-unsupported"));
    if (!linear && (operation.arguments.count != 4 ||
                    !boolean(operation.arguments[@"transpose_x"], NO)))
        return reject(diagnostics, [NSString stringWithFormat:
            @"%@ matmul requires an explicit transpose_x = false, an explicit transpose_y, x, and y",
            target.name], operation, code(target, @"transpose-x-unsupported"));
    BOOL transposeY = linear || boolean(operation.arguments[@"transpose_y"], YES);
    if (!linear && !transposeY &&
        !boolean(operation.arguments[@"transpose_y"], NO))
        return reject(diagnostics, [NSString stringWithFormat:
            @"%@ matmul requires an explicit transpose_y flag", target.name],
            operation, code(target, @"unsupported-program"));
    NSUInteger rows = 0, reduction = 0, columns = 0;
    if (!x || !y || constantValue(x) || !constantValue(y) ||
        (linear && operation.arguments.count != (bias ? 3u : 2u)) ||
        !matvecGeometry(x, operation.results[0], &rows, &reduction, &columns) ||
        !tensor(y, transposeY ? @[@(columns), @(reduction)]
                              : @[@(reduction), @(columns)]) ||
        (bias && (!constantValue(bias) || !tensor(bias, @[@(columns)]))))
        return reject(diagnostics, [NSString stringWithFormat:
            @"%@ matmul requires a runtime fp16 x, a constant rank-2 weight matching its transpose flag, optional rank-1 fp16 bias (H14 linear), and a matching output shape",
            target.name], operation,
            code(target, @"unsupported-program"));
    ane::h14::MatvecShape candidate{static_cast<std::uint32_t>(rows),
        static_cast<std::uint32_t>(reduction),
        static_cast<std::uint32_t>(columns)};
    // Inside a multi-matvec chain the minted template table is the envelope,
    // so forChain callers skip the two-task matvec lookup.
    if (!forChain &&
        !ane::h14::supportsMatvecParity(target.generation, candidate))
        return reject(diagnostics, [NSString stringWithFormat:
            @"%@ matmul supports only the decoded geometries: rows 1, 2, 8, or 64 with reduction and columns each 256, 512, or 1024%@",
            target.name, target.generation == ane::h14::Generation::H14
                ? @"; also rows 64 with (reduction, columns) (2048, 2048) or (4096, 2048)"
                : @""], operation, code(target, @"outside-parity-envelope"));
    NSUInteger count = reduction * columns;
    NSData *weights = [ANEBlobResolver loadConstantForOperation:y.producer
        expectedBytes:count * 2 modelRoot:modelRoot diagnostics:diagnostics];
    if (!weights) return NO;
    NSData *biasData = nil;
    if (bias) {
        biasData = [ANEBlobResolver loadConstantForOperation:bias.producer
            expectedBytes:columns * 2 modelRoot:modelRoot diagnostics:diagnostics];
        if (!biasData) return NO;
    }
    if (!transposeY) {
        // Apple rejects transpose_y=false, so the exact host transpose of the
        // [reduction, columns] weight feeds the same decoded encoder.
        NSMutableData *rowMajor = [NSMutableData dataWithLength:count * 2];
        const uint16_t *source = static_cast<const uint16_t *>(weights.bytes);
        uint16_t *destination = static_cast<uint16_t *>(rowMajor.mutableBytes);
        for (NSUInteger column = 0; column < columns; ++column)
            for (NSUInteger index = 0; index < reduction; ++index)
                destination[column * reduction + index] =
                    source[index * columns + column];
        weights = rowMajor;
    }
    *shape = candidate;
    *weightsOut = weights;
    *biasOut = biasData;
    return YES;
}

/// Matches a constant per-column bias `add` immediately following an unbiased
/// H14 `matmul`/`linear`: `add(x = producer, y = bias)` (or commutative) where
/// `bias` is a constant fp16 tensor broadcast across leading unit dimensions
/// onto the last axis (`[N]`, `[1, N]`, `[1, 1, N]`, ...).
static BOOL matvecBiasAddPlan(ANEGraphOperation *operation,
                              ANEGraphValue *producerOutput,
                              ANEGraphValue *__autoreleasing *biasOut) {
    if (![operation.operationName isEqualToString:@"add"] ||
        operation.arguments.count != 2)
        return NO;
    ANEGraphValue *x = operation.operands[@"x"].value;
    ANEGraphValue *y = operation.operands[@"y"].value;
    ANEGraphValue *result = operation.results[0];
    if (!x || !y || !fp16Tensor(producerOutput) ||
        !tensor(result, producerOutput.type.shape) ||
        !producerOutput.type.shape.count)
        return NO;
    ANEGraphValue *bias = nil;
    if (x == producerOutput && constantValue(y)) bias = y;
    else if (y == producerOutput && constantValue(x)) bias = x;
    else return NO;
    NSArray<NSNumber *> *outShape = producerOutput.type.shape;
    NSArray<NSNumber *> *biasShape = bias.type.shape;
    if (!fp16Tensor(bias) || !biasShape.count || biasShape.count > outShape.count)
        return NO;
    NSUInteger columns = outShape.lastObject.unsignedIntegerValue;
    if (!columns || biasShape.lastObject.unsignedIntegerValue != columns)
        return NO;
    for (NSUInteger idx = 0; idx + 1 < biasShape.count; ++idx)
        if (biasShape[idx].unsignedIntegerValue != 1) return NO;
    *biasOut = bias;
    return YES;
}

static BOOL writePackage(NSURL *directory, NSString *target, NSDictionary *manifest,
                         NSArray<NSData *> *payloads, NSArray<NSDictionary *> *programs,
                         NSError **error) {
    NSData *metadata = [NSJSONSerialization dataWithJSONObject:manifest
        options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:error];
    if (!metadata) return NO;
    NSFileManager *manager = NSFileManager.defaultManager;
    if ([manager fileExistsAtPath:directory.path]) {
        NSArray *existing = [manager contentsOfDirectoryAtPath:directory.path error:error];
        if (!existing) return NO;
        if (existing.count) {
            if (error) *error = [NSError errorWithDomain:
                [@"dev.maderix." stringByAppendingString:target]
                code:1 userInfo:@{NSLocalizedDescriptionKey:
                    [NSString stringWithFormat:@"%@ output directory must be empty", target]}];
            return NO;
        }
    } else if (![manager createDirectoryAtURL:directory
        withIntermediateDirectories:YES attributes:nil error:error]) return NO;
    for (NSUInteger i = 0; i < payloads.count; ++i)
        if (![payloads[i] writeToURL:[directory URLByAppendingPathComponent:programs[i][@"file"]]
                             options:NSDataWritingAtomic error:error])
            return NO;
    return [metadata writeToURL:[directory URLByAppendingPathComponent:@"manifest.json"]
                        options:NSDataWritingAtomic error:error];
}

/// H18G lowers one elementwise add whose operands share a shape that tiles by
/// 256 on the last dimension. Each (row, column tile) pair emits one oracle
/// 256-elementwise-add ANEP pack. A constant second operand (the bias-add form)
/// embeds from the const blob; a runtime second operand takes its vectors from
/// --input, which concatenates the runtime operand tensors in input order.
static BOOL compileH18GAdd(ANEGraphFunction *function, ANEGraphOperation *op,
                           NSArray<ANEGraphOperation *> *operations,
                           NSData *input, NSURL *modelRoot, NSURL *directory,
                           ANEDiagnosticEngine *diagnostics, NSError **error) {
    using namespace ane::h18g;
    constexpr NSUInteger maxPrograms = 1024;
    ANEGraphValue *x = op.operands[@"x"].value, *y = op.operands[@"y"].value;
    // add commutes: normalize `a` to a runtime operand and `b` to the other.
    ANEGraphValue *a = x, *b = y;
    if (constantValue(x) && !constantValue(y)) { a = y; b = x; }
    const BOOL runtimeB = !constantValue(b);
    const NSUInteger expectedInputs = runtimeB ? 2 : 1;
    if (operations.count != 1 || op.arguments.count != 2 ||
        function.inputs.count != expectedInputs || a != function.inputs[0] ||
        (runtimeB && b != function.inputs[1]))
        return reject(diagnostics, @"H18G lowers one fp16 add of same-shape tensors tiling by 256",
                      op, @"h18g.unsupported-program");
    NSArray<NSNumber *> *aShape = a.type.shape, *bShape = b.type.shape;
    if (!fp16Tensor(a) || !fp16Tensor(b) || !fp16Tensor(op.results[0]) ||
        aShape.count < 1 || aShape.count > 4 ||
        ![aShape isEqualToArray:op.results[0].type.shape])
        return reject(diagnostics, @"H18G add requires same-shape fp16 operands",
                      op, @"h18g.unsupported-program");
    const NSUInteger columns = aShape.lastObject.unsignedIntegerValue;
    // b broadcasts: same shape, or a rank-1 [columns] operand (the bias form).
    const BOOL columnB = bShape.count == 1 &&
        [bShape[0] isEqualToNumber:@(columns)];
    if (!columns || columns % width ||
        (!columnB && ![aShape isEqualToArray:bShape]))
        return reject(diagnostics, @"H18G add requires the last dimension to tile by 256",
                      op, @"h18g.unsupported-program");
    const NSUInteger tiles = columns / width;
    NSUInteger rows = 1;
    for (NSUInteger i = 0; i + 1 < aShape.count; ++i)
        rows *= aShape[i].unsignedIntegerValue;
    if (rows * tiles > maxPrograms)
        return reject(diagnostics, @"H18G emits at most 1024 slot-addressed programs per package",
                      op, @"h18g.unsupported-program");
    const NSUInteger tensorBytes = rows * columns * 2;
    const NSUInteger bBytes = columnB ? columns * 2 : tensorBytes;
    const uint16_t *bBits = nullptr;
    NSData *bData;
    if (runtimeB) {
        if (input.length != tensorBytes + bBytes)
            return reject(diagnostics, [NSString stringWithFormat:
                @"H18G add requires %lu input bytes (both operand tensors, fp16 little-endian)",
                (unsigned long)(tensorBytes + bBytes)], op, @"h18g.invalid-input");
    } else {
        if (input.length != tensorBytes)
            return reject(diagnostics, [NSString stringWithFormat:
                @"H18G add requires %lu input bytes (one operand tensor, fp16 little-endian)",
                (unsigned long)tensorBytes], op, @"h18g.invalid-input");
        bData = [ANEBlobResolver loadConstantForOperation:b.producer
            expectedBytes:bBytes modelRoot:modelRoot diagnostics:diagnostics];
        if (!bData) return NO;
        bBits = static_cast<const uint16_t *>(bData.bytes);
    }
    const uint16_t *inBits = static_cast<const uint16_t *>(input.bytes);
    const uint16_t *bBase = runtimeB ? inBits + tensorBytes / 2 : bBits;
    NSMutableArray<NSData *> *payloads = [NSMutableArray arrayWithCapacity:rows * tiles];
    NSMutableArray<NSDictionary *> *programs = [NSMutableArray arrayWithCapacity:rows * tiles];
    for (NSUInteger row = 0; row < rows; ++row) {
        for (NSUInteger tile = 0; tile < tiles; ++tile) {
            const NSUInteger elem = row * columns + tile * width;
            const NSUInteger bElem = columnB ? tile * width : elem;
            NSMutableData *pack = [NSMutableData dataWithLength:addPackBytes];
            encodeAdd(static_cast<uint8_t *>(pack.mutableBytes),
                      reinterpret_cast<const uint8_t *>(inBits + elem),
                      reinterpret_cast<const uint8_t *>(bBase + bElem));
            [payloads addObject:pack];
            // Add packs carry no kern; a slot is just the io run + text span.
            const NSUInteger slot = programs.count % slotCount;
            const NSUInteger base = slotBase((std::uint32_t)slot, 0x60000);
            NSMutableDictionary *program = [@{
                @"file": [NSString stringWithFormat:@"program-%lu.anep",
                          (unsigned long)(programs.count)],
                @"kind": @"add",
                @"row": @(row), @"columnTile": @(tile),
                @"inputByteOffset": @(elem * 2),
                @"outputColumns": @[@(tile * width), @((tile + 1) * width)],
                @"bytes": @(addPackBytes), @"taskDescriptors": @(1),
                @"slot": @(slot),
                @"runProg": @{@"bufs": @(base), @"text": @(base + 3 * surfaceBytes),
                              @"text_const": @(textConst)},
            } mutableCopy];
            if (runtimeB) program[@"inputBByteOffset"] = @(tensorBytes + bElem * 2);
            [programs addObject:program];
        }
    }
    NSDictionary *manifest = @{
        @"schema": @"mil-hwxc.h18g-anep-package.v1", @"target": @"H18G",
        @"soc": @"T8152", @"artifactFormat": @"anep", @"programs": programs,
        @"rows": @(rows), @"columnTiles": @(tiles), @"columns": @(columns),
        @"iovaLayout": @{@"slotCount": @(slotCount), @"slotStride": @0x60000,
                         @"bufsSpan": @(3 * surfaceBytes), @"textSpan": @(surfaceBytes),
                         @"kernOff": @0, @"kernSpan": @0},
    };
    return writePackage(directory, @"H18G", manifest, payloads, programs, error);
}

/// H18G lowers one unary elu whose flattened fp16 element count fits the
/// LUT pack's input surface ahead of its embedded task copy. The emitted
/// pack is the oracle elu task with the ne-block descriptor write emitted
/// under H18G's own 0x49xx opcode (0x80021240 -> reg 0x4900) and the kern
/// records bound to endpoint 0x44. This encoding also AbortTQ'd on the m6
/// (T8152), the 7th identical candidate: the head block and the preamble
/// parameter table are the open defect, so compileH18G emits it only under
/// MIL_HWXC_H18G_EXPERIMENTAL_ELU=1.
static BOOL compileH18GLut(ANEGraphFunction *function, ANEGraphOperation *op,
                           NSArray<ANEGraphOperation *> *operations,
                           NSData *input, NSURL *directory,
                           ANEDiagnosticEngine *diagnostics, NSError **error) {
    using namespace ane::h18g;
    ANEGraphValue *x = op.operands[@"x"].value;
    float alpha = 0.0f;
    if (operations.count != 1 || op.arguments.count != 2 ||
        !fp32Attribute(op.arguments[@"alpha"], &alpha) || alpha != 1.0f ||
        function.inputs.count != 1 || x != function.inputs[0])
        return reject(diagnostics,
            @"H18G lowers one fp16 elu of a runtime input with alpha 1.0",
                      op, @"h18g.unsupported-program");
    if (!fp16Tensor(x) || !fp16Tensor(op.results[0]) ||
        ![x.type.shape isEqualToArray:op.results[0].type.shape])
        return reject(diagnostics, @"H18G elu requires same-shape fp16 tensors",
                      op, @"h18g.unsupported-program");
    NSUInteger elements = 1;
    for (NSNumber *dim in x.type.shape)
        elements *= dim.unsignedIntegerValue;
    if (!elements || elements > detail::lutSurfaceCopy / rowPitch)
        return reject(diagnostics, [NSString stringWithFormat:
            @"H18G elu fits at most %lu elements per program",
            (unsigned long)(detail::lutSurfaceCopy / rowPitch)],
                      op, @"h18g.unsupported-program");
    if (input.length != elements * 2)
        return reject(diagnostics, [NSString stringWithFormat:
            @"H18G elu requires %lu input bytes (fp16 little-endian)",
            (unsigned long)(elements * 2)], op, @"h18g.invalid-input");
    NSMutableData *pack = [NSMutableData dataWithLength:lutPackBytes];
    encodeLut(static_cast<uint8_t *>(pack.mutableBytes),
              static_cast<const uint8_t *>(input.bytes), elements);
    NSArray<NSDictionary *> *programs = @[@{
        @"file": @"program-0.anep", @"kind": @"elu",
        @"inputByteOffset": @0, @"elements": @(elements),
        @"bytes": @(lutPackBytes), @"taskDescriptors": @(1),
        @"runProg": @{@"bufs": @(bufs), @"text": @(lutText),
                      @"text_const": @(textConst), @"kern": @(lutKern),
                      @"kern_slot": @(kernSlot)},
    }];
    NSDictionary *manifest = @{
        @"schema": @"mil-hwxc.h18g-anep-package.v1", @"target": @"H18G",
        @"soc": @"T8152", @"artifactFormat": @"anep", @"programs": programs,
    };
    return writePackage(directory, @"H18G", manifest, @[pack], programs, error);
}

/// H18G lowers one matmul, one same-shape add, or one linear (biased or not)
/// whose reduction and tile geometry match a supported pack shape. Each (row,
/// column tile) pair emits one ANEP matvec program — byte-for-byte the
/// device-proven 256x256 pack at K=256, or the oracle-synthesized K=1024/N=64
/// pack under MIL_HWXC_H18G_EXPERIMENTAL_MATVEC — and one oracle
/// 256-elementwise-add pack per tile for adds and linear biases; the driver
/// runs the programs independently and their N-wide outputs concatenate into
/// the full result.
static BOOL compileH18G(ANEGraphOperation *op, NSArray<ANEGraphOperation *> *operations,
                        ANEGraphFunction *function, NSData *input, NSURL *modelRoot,
                        NSURL *directory, ANEDiagnosticEngine *diagnostics,
                        NSError **error) {
    using namespace ane::h18g;
    constexpr NSUInteger maxPrograms = 1024;
    const BOOL isAdd = [op.operationName isEqualToString:@"add"];
    if (isAdd) return compileH18GAdd(function, op, operations, input, modelRoot,
                                   directory, diagnostics, error);
    if ([op.operationName isEqualToString:@"elu"]) {
        const char *experimental = std::getenv("MIL_HWXC_H18G_EXPERIMENTAL_ELU");
        if (!experimental || std::strcmp(experimental, "1") != 0)
            return reject(diagnostics,
                @"H18G elu is not supported: its LUT pack aborts the task queue on T8152 "
                @"(set MIL_HWXC_H18G_EXPERIMENTAL_ELU=1 to emit it for device bring-up)",
                op, @"h18g.unsupported-program");
        return compileH18GLut(function, op, operations, input, directory,
                              diagnostics, error);
    }
    ANEGraphValue *x = op.operands[@"x"].value;
    const BOOL linear = [op.operationName isEqualToString:@"linear"];
    ANEGraphValue *weights = linear ? op.operands[@"weight"].value : op.operands[@"y"].value;
    ANEGraphValue *bias = linear ? op.operands[@"bias"].value : nil;
    if (operations.count != 1 || (!linear && ![op.operationName isEqualToString:@"matmul"]) ||
        function.inputs.count != 1 || x != function.inputs[0])
        return reject(diagnostics, @"H18G lowers one fp16 matmul or biased/bias-free linear whose reduction is 256 or 1024 and whose columns tile by the pack width",
                      op, @"h18g.unsupported-program");
    if (linear && bias && (!constantValue(bias) || !fp16Tensor(bias) ||
        bias.type.shape.count != 1))
        return reject(diagnostics,
            @"H18G linear needs a constant rank-1 fp16 bias",
            op, @"h18g.unsupported-program");
    // The leading (row) dimensions flatten into one K-vector per program; the
    // result must keep them and tile its last dimension by the pack width N.
    // (256,256) is the device-proven geometry; (1024,64) is synthesized from
    // the h18 mask-oracle field rules and needs the experimental flag until a
    // pack proves out on the engine.
    NSArray<NSNumber *> *xShape = x.type.shape, *yShape = op.results[0].type.shape;
    if (!fp16Tensor(x) || !fp16Tensor(op.results[0]) || xShape.count < 2 || xShape.count > 4 ||
        yShape.count != xShape.count)
        return reject(diagnostics, @"H18G requires an fp16 x whose last dimension is a supported reduction",
                      op, @"h18g.unsupported-program");
    const NSUInteger kdim = xShape.lastObject.unsignedIntegerValue;
    const NSUInteger columns = yShape.lastObject.unsignedIntegerValue;
    NSUInteger ndim;
    if (kdim == width) {
        ndim = width;
    } else if (kdim == 1024) {
        const char *experimental = std::getenv("MIL_HWXC_H18G_EXPERIMENTAL_MATVEC");
        if (!experimental || std::strcmp(experimental, "1") != 0)
            return reject(diagnostics,
                @"H18G matvec with reduction 1024 emits an oracle-interpolated pack "
                @"(set MIL_HWXC_H18G_EXPERIMENTAL_MATVEC=1 to emit it for device bring-up)",
                op, @"h18g.unsupported-program");
        // Pick the widest N that tiles the output columns (fewest programs);
        // the oracle grid covers 64/256/512/1024 at K=1024 and the encoder's
        // mask rules interpolate between them. MIL_HWXC_H18G_MATVEC_N pins a
        // width for bench sweeps.
        ndim = 64;
        const char *forced = std::getenv("MIL_HWXC_H18G_MATVEC_N");
        if (forced) {
            ndim = (NSUInteger)strtoul(forced, nullptr, 10);
            if (ndim % tileColumns || ndim > 4096 || columns % ndim)
                return reject(diagnostics, [NSString stringWithFormat:
                    @"MIL_HWXC_H18G_MATVEC_N=%s must be a multiple of 16 <= 4096 that tiles the %lu output columns",
                    forced, (unsigned long)columns], op, @"h18g.unsupported-program");
        } else {
            static const NSUInteger candidates[] = {1024, 512, 256};
            for (NSUInteger candidate : candidates)
                if (columns % candidate == 0) { ndim = candidate; break; }
        }
    } else {
        return reject(diagnostics, @"H18G requires an fp16 x whose last dimension is 256 or 1024",
                      op, @"h18g.unsupported-program");
    }
    NSUInteger rows = 1;
    for (NSUInteger i = 0; i + 1 < xShape.count; ++i) {
        if (![xShape[i] isEqualToNumber:yShape[i]])
            return reject(diagnostics, @"H18G requires the result to keep x's leading dimensions",
                          op, @"h18g.unsupported-program");
        if (rows > maxPrograms / xShape[i].unsignedIntegerValue)
            return reject(diagnostics, @"H18G emits at most 1024 slot-addressed programs per package",
                          op, @"h18g.unsupported-program");
        rows *= xShape[i].unsignedIntegerValue;
        if (!rows) return reject(diagnostics, @"H18G requires nonzero x dimensions",
                                 op, @"h18g.unsupported-program");
    }
    if (!columns || columns % ndim)
        return reject(diagnostics, [NSString stringWithFormat:
            @"H18G requires the result's last dimension to tile by %lu",
            (unsigned long)ndim],
                      op, @"h18g.unsupported-program");
    const NSUInteger tiles = columns / ndim;
    if (rows * tiles * (bias ? 2 : 1) > maxPrograms)
        return reject(diagnostics, @"H18G emits at most 1024 slot-addressed programs per package",
                      op, @"h18g.unsupported-program");
    // Multi-slot residency: program p binds slot (p % slotCount) at
    // bufs + slot * slotStride — relocatable per-slot IOVAs so packs
    // co-reside on both engines instead of overlapping one fixed layout.
    const NSUInteger bufsSpan = slotBufsSpan(kdim, ndim);
    const NSUInteger textOff = slotTextOff(kdim, ndim);
    const NSUInteger kernOff = slotKernOff(kdim, ndim);
    const NSUInteger kernSpan = slotKernSpan(matvecWeightBytes(kdim, ndim));
    const NSUInteger slotStride = kernOff + kernSpan;
    // matmul keeps 4 arguments (x, y, transpose_x, transpose_y); a bias-free
    // linear keeps 2 (x, weight). transpose_y=YES means the constant is
    // [columns, reduction] (the linear layout), NO means [reduction, columns].
    const BOOL transposeY = linear ||
        (op.arguments[@"transpose_y"] && boolean(op.arguments[@"transpose_y"], YES));
    const BOOL flags = linear ? (op.arguments.count == (bias ? 3 : 2))
        : (op.arguments.count == 4 && boolean(op.arguments[@"transpose_x"], NO));
    NSArray<NSNumber *> *wShape = weights.type.shape;
    if (!flags || !constantValue(weights) || !fp16Tensor(weights) || wShape.count != 2 ||
        ![wShape[transposeY ? 0 : 1] isEqualToNumber:@(columns)] ||
        ![wShape[transposeY ? 1 : 0] isEqualToNumber:@(kdim)])
        return reject(diagnostics, @"H18G requires a constant rank-2 fp16 weight matching its transpose flag",
                      op, @"h18g.unsupported-program");
    if (bias && ndim != width)
        return reject(diagnostics, @"H18G linear bias requires the 256-column pack geometry",
                      op, @"h18g.unsupported-program");
    if (input.length != rows * kdim * 2)
        return reject(diagnostics, [NSString stringWithFormat:
            @"H18G requires %lu input bytes in little-endian fp16 order (one %lu-byte row vector per program)",
            (unsigned long)(rows * kdim * 2), (unsigned long)(kdim * 2)],
                      op, @"h18g.invalid-input");
    NSData *data = [ANEBlobResolver loadConstantForOperation:weights.producer
        expectedBytes:columns * kdim * 2 modelRoot:modelRoot diagnostics:diagnostics];
    if (!data) return NO;
    const uint16_t *biasBits = nullptr;
    NSData *biasData;
    if (bias) {
        biasData = [ANEBlobResolver loadConstantForOperation:bias.producer
            expectedBytes:columns * 2 modelRoot:modelRoot diagnostics:diagnostics];
        if (!biasData) return NO;
        biasBits = static_cast<const uint16_t *>(biasData.bytes);
    }
    const uint16_t *source = static_cast<const uint16_t *>(data.bytes);
    const uint16_t *xBits = static_cast<const uint16_t *>(input.bytes);
    NSMutableArray<NSData *> *payloads = [NSMutableArray arrayWithCapacity:rows * tiles * 2];
    NSMutableArray<NSDictionary *> *programs = [NSMutableArray arrayWithCapacity:rows * tiles * 2];
    const NSUInteger slabBytes = matvecPackBytes(kdim, ndim);
    std::vector<uint16_t> slab(kdim * ndim);
    for (NSUInteger row = 0; row < rows; ++row) {
        for (NSUInteger tile = 0; tile < tiles; ++tile) {
            // Slice the [K, columns] slab for this tile into the row-major
            // [K,N] weight the encoder packs (transposing first for the
            // [columns,K] layouts).
            for (std::size_t k = 0; k < kdim; ++k)
                for (std::size_t n = 0; n < ndim; ++n)
                    slab[k * ndim + n] = transposeY
                        ? source[(tile * ndim + n) * kdim + k]
                        : source[k * columns + tile * ndim + n];
            NSMutableData *pack = [NSMutableData dataWithLength:slabBytes];
            encodeMatvec(static_cast<uint8_t *>(pack.mutableBytes),
                         static_cast<const uint8_t *>(input.bytes) + row * kdim * 2,
                         reinterpret_cast<const uint8_t *>(slab.data()), kdim, ndim);
            [payloads addObject:pack];
            const NSUInteger slot = programs.count % slotCount;
            const NSUInteger base = slotBase((std::uint32_t)slot, (std::uint32_t)slotStride);
            [programs addObject:@{
                @"file": [NSString stringWithFormat:@"program-%lu.anep",
                          (unsigned long)(programs.count)],
                @"kind": @"matvec",
                @"row": @(row), @"columnTile": @(tile),
                @"inputByteOffset": @(row * kdim * 2),
                @"outputColumns": @[@(tile * ndim), @((tile + 1) * ndim)],
                @"bytes": @(slabBytes), @"taskDescriptors": @(taskCount),
                @"slot": @(slot),
                @"runProg": @{@"bufs": @(base), @"text": @(base + textOff),
                              @"text_const": @(textConst), @"kern": @(base + kernOff),
                              @"kern_slot": @(kernSlot)},
            }];
            if (biasBits) {
                // The bias-add pack for this tile. Its first input is the
                // matvec's fp16 output for the tile, computed here with the
                // engine's round-half-away conversion so the pack's embedded
                // operand equals what a live matvec run produces. Biased
                // linear is rejected unless ndim == width above.
                std::array<uint16_t, width> tileOut;
                for (std::size_t n = 0; n < ndim; ++n) {
                    float sum = 0;
                    for (std::size_t k = 0; k < kdim; ++k)
                        sum += floatFromFp16(xBits[row * kdim + k]) *
                               floatFromFp16(slab[k * ndim + n]);
                    tileOut[n] = fp16FromFloat(sum);
                }
                NSMutableData *addPack = [NSMutableData dataWithLength:addPackBytes];
                encodeAdd(static_cast<uint8_t *>(addPack.mutableBytes),
                          reinterpret_cast<const uint8_t *>(tileOut.data()),
                          reinterpret_cast<const uint8_t *>(biasBits + tile * ndim));
                [payloads addObject:addPack];
                const NSUInteger addSlot = programs.count % slotCount;
                const NSUInteger addBase = slotBase((std::uint32_t)addSlot,
                                                    (std::uint32_t)slotStride);
                [programs addObject:@{
                    @"file": [NSString stringWithFormat:@"program-%lu.anep",
                              (unsigned long)(programs.count)],
                    @"kind": @"add-bias",
                    @"row": @(row), @"columnTile": @(tile),
                    @"addsBiasToProgram": @(programs.count - 1),
                    @"outputColumns": @[@(tile * ndim), @((tile + 1) * ndim)],
                    @"bytes": @(addPackBytes), @"taskDescriptors": @(1),
                    @"slot": @(addSlot),
                    @"runProg": @{@"bufs": @(addBase), @"text": @(addBase + 3 * surfaceBytes),
                                  @"text_const": @(textConst)},
                }];
            }
        }
    }
    NSDictionary *manifest = @{
        @"schema": @"mil-hwxc.h18g-anep-package.v1", @"target": @"H18G",
        @"soc": @"T8152", @"artifactFormat": @"anep", @"programs": programs,
        @"rows": @(rows), @"columnTiles": @(tiles), @"columns": @(columns),
        @"packGeometry": @{@"reduction": @(kdim), @"width": @(ndim)},
        // Top-level runProg keeps the slot-0 canonical layout; per-program
        // records carry slot-addressed addresses for multi-slot residency.
        @"runProg": @{@"bufs": @(bufs), @"text": @(bufs + textOff),
                      @"text_const": @(textConst), @"kern": @(bufs + kernOff),
                      @"kern_slot": @(kernSlot)},
        @"iovaLayout": @{@"slotCount": @(slotCount), @"slotStride": @(slotStride),
                         @"bufsSpan": @(bufsSpan), @"textSpan": @(2 * surfaceBytes),
                         @"kernOff": @(kernOff), @"kernSpan": @(kernSpan)},
    };
    return writePackage(directory, @"H18G", manifest, payloads, programs, error);
}

@implementation ANEH14Compiler
+ (BOOL)compileMILData:(NSData *)milData
             modelRoot:(NSURL *)modelRoot
                target:(NSString *)targetName
                format:(NSString *)format
       outputDirectory:(NSURL *)directory
              schedule:(NSString *)schedule
                 input:(NSData *)input
           diagnostics:(ANEDiagnosticEngine *)diagnostics
                 error:(NSError **)error {
    const BOOL h18g = [targetName isEqualToString:@"H18G"];
    ParityTarget target{};
    if (h18g) {
        target.name = targetName;
        target.prefix = @"h18g";
    } else if (!parityTarget(targetName, &target)) {
        return reject(diagnostics, [NSString stringWithFormat:
            @"parity target must be H14, H17, H18, or H18G, not '%@'", targetName],
            nil, @"parity.unsupported-target");
    }
    const BOOL h14 = !h18g && target.generation == ane::h14::Generation::H14;
    NSString *unsupported = code(target, @"unsupported-program");
    BOOL hwx = [format isEqualToString:@"hwx"];
    BOOL validFormat = h18g ? [format isEqualToString:@"anep"] :
        (hwx || (h14 && [format isEqualToString:@"anec"]));
    if (!validFormat) {
        NSString *message = h14 ? @"H14 artifact format must be 'anec' or 'hwx'" :
            [NSString stringWithFormat:@"%@ artifact format must be '%@'",
                target.name, h18g ? @"anep" : @"hwx"];
        reject(diagnostics, message, nil, code(target, @"unsupported-format"));
        if (error) *error = [NSError errorWithDomain:
            [@"dev.maderix." stringByAppendingString:target.name] code:2
            userInfo:@{NSLocalizedDescriptionKey: message}];
        return NO;
    }
    if (![schedule isEqualToString:@"per-op"] &&
        (!h14 || ![schedule isEqualToString:@"chain"]))
        return reject(diagnostics, h14
            ? @"H14 schedule must be 'per-op' or 'chain'"
            : [NSString stringWithFormat:@"%@ schedule must be 'per-op'",
                  target.name], nil, code(target, @"unsupported-schedule"));
    MILLexer *lexer = [[MILLexer alloc] initWithData:milData
                                         diagnostics:diagnostics];
    MILParser *parser = [[MILParser alloc] initWithTokens:lexer.lexAllTokens
        diagnostics:diagnostics];
    if (diagnostics.errorCount) return NO;
    MILProgramSyntax *syntax = parser.parseProgram;
    ANEGraphModule *module = syntax
        ? [MILGraphImporter importProgram:syntax diagnostics:diagnostics] : nil;
    if (!module || diagnostics.errorCount ||
        ![ANEGraphVerifier verifyModule:module diagnostics:diagnostics])
        return NO;
    if (module.functions.count != 1)
        return reject(diagnostics, [NSString stringWithFormat:
            @"%@ requires exactly one function", target.name], nil, unsupported);
    ANEGraphFunction *function = module.functions[0];
    for (ANEGraphOperation *candidate in function.operations)
        if (candidate.results.count != 1)
            return reject(diagnostics, [NSString stringWithFormat:
                @"%@ does not lower multi-result operations", target.name],
                candidate, code(target, @"unsupported-multi-result-operation"));
    NSMutableArray<ANEGraphOperation *> *sourceOperations = [NSMutableArray array];
    for (ANEGraphOperation *candidate in function.operations)
        if (![candidate.operationName isEqualToString:@"const"])
            [sourceOperations addObject:candidate];
    if (!sourceOperations.count)
        return reject(diagnostics, [NSString stringWithFormat:
            @"%@ requires at least one operation", target.name], nil, unsupported);
    BOOL chain = sourceOperations.count > 1;
    BOOL chainSchedule = [schedule isEqualToString:@"chain"];
    ANEGraphOperation *lastOperation = sourceOperations.lastObject;
    if (function.returnValues.count != 1 ||
        function.returnValues[0] != lastOperation.results[0])
        return reject(diagnostics, [NSString stringWithFormat:chain
                ? @"%@ chains must return only the last operation result"
                : @"%@ requires one operation with its result returned",
                target.name],
            lastOperation, chain ? code(target, @"unsupported-chain")
                                 : unsupported);
    if (h18g)
        return compileH18G(lastOperation, sourceOperations, function, input,
                           modelRoot, directory, diagnostics, error);
    NSMutableSet<NSString *> *inputNames = [NSMutableSet set];
    for (ANEGraphValue *input in function.inputs) {
        [inputNames addObject:input.name];
        BOOL used = NO;
        for (ANEGraphOperation *candidate in sourceOperations)
            for (ANEGraphArgument *operand in candidate.operands.allValues)
                used = used || operand.value == input;
        if (!used)
            return reject(diagnostics, [NSString stringWithFormat:
                @"%@ function inputs must all be used", target.name],
                sourceOperations[0], unsupported);
    }
    for (NSUInteger index = 0; index + 1 < sourceOperations.count; ++index) {
        ANEGraphValue *value = sourceOperations[index].results[0];
        BOOL used = NO;
        for (NSUInteger consumer = index + 1; consumer < sourceOperations.count;
             ++consumer)
            for (ANEGraphArgument *operand in
                    sourceOperations[consumer].operands.allValues)
                used = used || operand.value == value;
        if (!used)
            return reject(diagnostics, [NSString stringWithFormat:
                @"%@ operation results not returned must be consumed later",
                target.name],
                sourceOperations[index], code(target, @"unsupported-chain"));
    }
    std::uint32_t expChainChannels = 0;
    const BOOL expChain = h14 && expScaledChainPlan(function, sourceOperations,
                                                    &expChainChannels);
    if (expChain) chainSchedule = NO;
    ANEGraphOperation *chainBiasAddOp = nil;
    ANEGraphValue *chainBiasValue = nil;
    ANEGraphOperation *chainEpilogueOp = nil;
    ane::h14::ChainPattern chainPattern{};
    ane::h14::UnaryOperation chainUnary{};
    std::uint16_t chainLnEpsilonBits = 0x00a8u;
    ane::h14::ElementwiseShape residualShape{};
    ane::h14::UnaryOperation residualUnary{};
    BOOL residualShapeValid = NO;
    const BOOL residual = chainSchedule && h14 &&
        residualActivationPlan(function, sourceOperations, &residualUnary,
                               &residualShape, &residualShapeValid);
    if (residual && (!residualShapeValid ||
                     !ane::h14::supportsResidualActivation(residualUnary, residualShape)))
        return reject(diagnostics,
            @"h14.chain-outside-envelope: H14 residual activation shape is outside the single-tile envelope",
            sourceOperations[0], @"h14.chain-outside-envelope");
    ane::h14::Program mintedProgram;
    const BOOL mintedChain = chainSchedule &&
        chainMatvecSequence(sourceOperations, &chainPattern, &chainUnary);
    const BOOL mintedLnChain = chainSchedule && !mintedChain &&
        chainLnMatvecSequence(sourceOperations, &chainLnEpsilonBits);
    const BOOL mintedAnyChain = mintedChain || mintedLnChain;
    AttentionPlan attentionPlan{};
    NSArray<ANEGraphValue *> *attentionInputs = nil;
    const BOOL attention = chainSchedule && attentionChainPlan(function, sourceOperations,
                                                              &attentionPlan, &attentionInputs);
    if (chainSchedule && function.inputs.count == 3 && !attention)
        return reject(diagnostics, @"H14 three-input chains require QK^T, optional fp16 scale, last-axis softmax, and PV",
                      lastOperation, @"h14.chain-outside-envelope");
    if (chainSchedule && !attention) {
        if (!chain || function.inputs.count > 2 ||
            (mintedAnyChain && function.inputs.count != 1))
            return reject(diagnostics,
                @"H14 composed scheduling needs at least two operations and at most two boundary inputs",
                sourceOperations[0], @"h14.chain-outside-envelope");
        ANEGraphOperation *first = sourceOperations[0];
        BOOL firstMatvec = [first.operationName isEqualToString:@"matmul"] ||
                           [first.operationName isEqualToString:@"linear"];
        if (!mintedAnyChain && !residual) {
            if (sourceOperations.count == 2) {
                ane::h14::UnaryOperation epilogueUnary;
                uint16_t epilogueScale;
                if (chainEpilogue(lastOperation, &epilogueUnary,
                                  &epilogueScale)) {
                    chainEpilogueOp = lastOperation;
                } else if (firstMatvec &&
                           matvecBiasAddPlan(lastOperation, first.results[0],
                                             &chainBiasValue)) {
                    chainBiasAddOp = lastOperation;
                } else {
                    return reject(diagnostics,
                        @"h14.chain-unrepresentable-edge: only a final relu, lookup-table unary, scalar multiply, or constant matmul bias add has a decoded single-kernel fusion",
                        lastOperation, @"h14.chain-unrepresentable-edge");
                }
            } else if (sourceOperations.count == 3 && firstMatvec &&
                       matvecBiasAddPlan(sourceOperations[1], first.results[0],
                                         &chainBiasValue)) {
                ane::h14::UnaryOperation epilogueUnary;
                uint16_t epilogueScale;
                if (!chainEpilogue(lastOperation, &epilogueUnary,
                                   &epilogueScale))
                    return reject(diagnostics,
                        @"h14.chain-unrepresentable-edge: only a final relu, lookup-table unary, or scalar multiply has a decoded biased-matmul epilogue",
                        lastOperation, @"h14.chain-unrepresentable-edge");
                chainBiasAddOp = sourceOperations[1];
                chainEpilogueOp = lastOperation;
            } else {
                return reject(diagnostics,
                    @"h14.chain-unrepresentable-edge: composed scheduling supports one producer followed by a decoded epilogue, matmul/linear followed by constant bias add (with optional decoded epilogue), or a decoded multi-matvec chain",
                    sourceOperations[0], @"h14.chain-unrepresentable-edge");
            }
        }
        for (ANEGraphValue *input in function.inputs) {
            BOOL firstUse = NO;
            for (ANEGraphArgument *operand in first.operands.allValues)
                firstUse = firstUse || operand.value == input;
            if (!firstUse)
                return reject(diagnostics,
                    @"H14 composed scheduling needs every boundary input resident in the first operation",
                    first, @"h14.chain-outside-envelope");
        }
        for (NSUInteger index = 0; index + 1 < sourceOperations.count; ++index) {
            ANEGraphValue *value = sourceOperations[index].results[0];
            BOOL nextUse = NO, laterUse = NO;
            for (ANEGraphArgument *operand in
                    sourceOperations[index + 1].operands.allValues)
                nextUse = nextUse || operand.value == value;
            for (NSUInteger later = index + 2; later < sourceOperations.count;
                 ++later)
                for (ANEGraphArgument *operand in
                        sourceOperations[later].operands.allValues)
                    laterUse = laterUse || operand.value == value;
            if (!nextUse || laterUse)
                return reject(diagnostics,
                    @"H14 composed scheduling needs a straight-line chain with one live intermediate",
                    sourceOperations[index], @"h14.chain-outside-envelope");
        }
    }

    NSMutableArray<NSDictionary *> *programRecords = [NSMutableArray array];
    NSMutableArray<NSData *> *payloads = [NSMutableArray array];
    NSMutableArray<NSNumber *> *dispatchPlan = [NSMutableArray array];
    NSMutableArray<NSString *> *intermediates = [NSMutableArray array];
    NSMutableDictionary<NSString *, NSDictionary *> *tensors =
        [NSMutableDictionary dictionary];
    for (ANEGraphValue *input in function.inputs)
        tensors[input.name] = @{@"shape": input.type.shape,
            @"logicalBytes": @(logicalBytes(input)), @"role": @"input"};
    std::vector<ane::h14::Program> chainPrograms;
    NSMutableArray<NSDictionary *> *chainOpRecords = [NSMutableArray array];

    if (expChain || attention || residual) {
        ane::h14::Program &program = mintedProgram;
        NSData *payload = nil;
        try {
            static constexpr std::array<std::uint32_t, 4> canonicalAttentionSlots{5, 6, 7, 4};
            program = attention ? ane::h14::encodeAttentionParity(attentionPlan.geometry,
                attentionPlan.scale, hwx ? attentionPlan.slots : canonicalAttentionSlots)
                : residual ? ane::h14::encodeResidualActivation(residualUnary, residualShape,
                    hwx && [function.inputs[0].name compare:lastOperation.results[0].name] == NSOrderedAscending)
                : ane::h14::encodeExpScaledChainParity(expChainChannels);
            if (!hwx) {
                std::vector<std::uint8_t> anec = ane::h14::encodeANEC(program);
                payload = [NSData dataWithBytes:anec.data() length:anec.size()];
            }
        } catch (const std::exception &exception) {
            return reject(diagnostics,
                [NSString stringWithUTF8String:exception.what()], lastOperation,
                attention ? @"h14.chain-outside-envelope" : unsupported);
        }
        NSArray<ANEGraphValue *> *boundary = attention ? attentionInputs : function.inputs;
        if (hwx) {
            NSMutableArray *names = [NSMutableArray array];
            for (ANEGraphValue *value in boundary) [names addObject:value.name];
            [names addObject:lastOperation.results[0].name];
            payload = encodeHWX(program, target.architecture, names, error, residual);
            if (!payload) return NO;
        }
        tensors[lastOperation.results[0].name] = @{
            @"shape": lastOperation.results[0].type.shape,
            @"logicalBytes": @(logicalBytes(lastOperation.results[0])),
            @"role": @"output"};
        NSMutableArray *inputBindings = [NSMutableArray array];
        for (NSUInteger i = 0; i < boundary.count; ++i)
            [inputBindings addObject:binding(boundary[i], program.inputs[i])];
        [programRecords addObject:@{
            @"file": [@"program-0." stringByAppendingString:format],
            @"bytes": @(payload.length), @"taskDescriptors": @(program.taskCount),
            @"encoder": attention ? @"apple-parity-attention" : residual ? @"composed-chain" : @"apple-parity-expchain",
            @"operation": attention ? @"attention" : residual ? @"chain" : @"exp_scaled_chain",
            @"inputs": inputBindings, @"scratchBytes": @(program.scratchAllocationBytes),
            @"constantInputs": @{},
            @"outputs": @[binding(lastOperation.results[0], program.output)],
            @"constantOffset": @(program.constantOffsetBytes),
            @"constantBytes": @(program.constants.size()),
            @"firstTaskBytes": @(program.firstTaskBytes),
        }];
        [payloads addObject:payload];
        [dispatchPlan addObject:@0];
    }

    if (mintedChain) {
        NSData *payload = nil;
        try {
            ane::h14::MatvecShape firstShape, secondShape;
            NSData *firstWeights = nil, *secondWeights = nil;
            NSData *firstBias = nil, *secondBias = nil;
            if (!matvecPlan(sourceOperations[0], target, modelRoot,
                            diagnostics, &firstShape, &firstWeights,
                            &firstBias, YES) ||
                !matvecPlan(lastOperation, target, modelRoot, diagnostics,
                            &secondShape, &secondWeights, &secondBias, YES))
                return NO;
            if (firstBias || secondBias)
                return reject(diagnostics,
                    @"h14.chain-unrepresentable-edge: minted multi-matvec chains carry no bias operand",
                    lastOperation, @"h14.chain-unrepresentable-edge");
            const std::uint8_t *table = nullptr;
            std::vector<std::uint8_t> lut;
            if (chainPattern == ane::h14::ChainPattern::MatvecLutMatvec) {
                lut = ane::h14::unaryLutTable(chainUnary);
                if (lut.empty())
                    return reject(diagnostics,
                        @"h14.chain-unrepresentable-edge: this unary operation carries no decoded lookup table",
                        sourceOperations[1], @"h14.chain-unrepresentable-edge");
                table = lut.data();
            }
            const std::uint16_t lutInputScaleBits =
                (chainPattern == ane::h14::ChainPattern::MatvecLutMatvec &&
                 chainUnary == ane::h14::UnaryOperation::Exponential)
                    ? 0x3dc5u
                    : 0x3c00u;
            mintedProgram = ane::h14::encodeChainParity(chainPattern,
                firstShape, secondShape, table,
                static_cast<const std::uint8_t *>(firstWeights.bytes),
                firstWeights.length,
                static_cast<const std::uint8_t *>(secondWeights.bytes),
                secondWeights.length, lutInputScaleBits);
            if (hwx) {
                payload = encodeHWX(mintedProgram, target.architecture, @[],
                                    error);
                if (!payload) return NO;
            } else {
                std::vector<std::uint8_t> anec =
                    ane::h14::encodeANEC(mintedProgram);
                payload = [NSData dataWithBytes:anec.data()
                                         length:anec.size()];
            }
        } catch (const std::exception &exception) {
            return reject(diagnostics,
                [NSString stringWithUTF8String:exception.what()], lastOperation,
                @"h14.chain-outside-envelope");
        }
        tensors[lastOperation.results[0].name] = @{
            @"shape": lastOperation.results[0].type.shape,
            @"logicalBytes": @(logicalBytes(lastOperation.results[0])),
            @"role": @"output"};
        NSMutableDictionary *record = [@{
            @"file": [@"program-0." stringByAppendingString:format],
            @"bytes": @(payload.length),
            @"taskDescriptors": @(mintedProgram.taskCount),
            @"encoder": @"composed-chain", @"operation": @"chain",
            @"inputs": @[binding(function.inputs[0],
                                 mintedProgram.inputs[0])],
            @"constantInputs": @{},
            @"outputs": @[binding(lastOperation.results[0],
                                  mintedProgram.output)],
            @"constantOffset": @(mintedProgram.constantOffsetBytes),
            @"constantBytes": @(mintedProgram.constants.size()),
            @"firstTaskBytes": @(mintedProgram.firstTaskBytes),
        } mutableCopy];
        if (chainPattern != ane::h14::ChainPattern::MatvecMatvec)
            record[@"fused"] = @[sourceOperations[1].results[0].name];
        [programRecords addObject:record];
        [payloads addObject:payload];
        [dispatchPlan addObject:@0];
    }

    if (mintedLnChain) {
        NSData *payload = nil;
        try {
            ane::h14::MatvecShape projShape;
            NSData *weights = nil;
            NSData *bias = nil;
            if (!matvecPlan(lastOperation, target, modelRoot, diagnostics,
                            &projShape, &weights, &bias, YES))
                return NO;
            if (bias)
                return reject(diagnostics,
                    @"h14.chain-unrepresentable-edge: minted layer_norm->matmul chains carry no bias operand",
                    lastOperation, @"h14.chain-unrepresentable-edge");
            mintedProgram = ane::h14::encodeLnMatvecChainParity(
                projShape, chainLnEpsilonBits,
                static_cast<const std::uint8_t *>(weights.bytes),
                weights.length);
            if (hwx) {
                payload = encodeHWX(mintedProgram, target.architecture, @[],
                                    error);
                if (!payload) return NO;
            } else {
                std::vector<std::uint8_t> anec =
                    ane::h14::encodeANEC(mintedProgram);
                payload = [NSData dataWithBytes:anec.data()
                                         length:anec.size()];
            }
        } catch (const std::exception &exception) {
            return reject(diagnostics,
                [NSString stringWithUTF8String:exception.what()], lastOperation,
                @"h14.chain-outside-envelope");
        }
        tensors[lastOperation.results[0].name] = @{
            @"shape": lastOperation.results[0].type.shape,
            @"logicalBytes": @(logicalBytes(lastOperation.results[0])),
            @"role": @"output"};
        NSMutableDictionary *record = [@{
            @"file": [@"program-0." stringByAppendingString:format],
            @"bytes": @(payload.length),
            @"taskDescriptors": @(mintedProgram.taskCount),
            @"encoder": @"composed-chain", @"operation": @"chain",
            @"inputs": @[binding(function.inputs[0],
                                 mintedProgram.inputs[0])],
            @"constantInputs": @{},
            @"outputs": @[binding(lastOperation.results[0],
                                  mintedProgram.output)],
            @"constantOffset": @(mintedProgram.constantOffsetBytes),
            @"constantBytes": @(mintedProgram.constants.size()),
            @"firstTaskBytes": @(mintedProgram.firstTaskBytes),
        } mutableCopy];
        [programRecords addObject:record];
        [payloads addObject:payload];
        [dispatchPlan addObject:@0];
    }

    for (ANEGraphOperation *operation in
         expChain || attention || mintedAnyChain || residual ? @[] : sourceOperations) {
        NSString *name = operation.operationName;
        if (chainSchedule && operation == chainBiasAddOp) {
            [chainOpRecords addObject:@{
                @"result": operation.results[0].name,
                @"operation": @"add-bias",
                @"encoder": @"apple-parity-matvec",
                @"inputs": @[@{@"name": sourceOperations[0].results[0].name}],
            }];
            tensors[operation.results[0].name] = @{
                @"shape": operation.results[0].type.shape,
                @"logicalBytes": @(logicalBytes(operation.results[0])),
                @"role": operation == lastOperation ? @"output" : @"intermediate",
            };
            continue;
        }
        if (chainSchedule && operation == chainEpilogueOp) {
            ane::h14::UnaryOperation epilogueUnary;
            uint16_t epilogueScale = 0;
            if (!chainEpilogue(operation, &epilogueUnary, &epilogueScale))
                return reject(diagnostics,
                    @"h14.chain-unrepresentable-edge: final operation is not a decoded epilogue consumer",
                    operation, @"h14.chain-unrepresentable-edge");
            NSMutableArray<NSDictionary *> *operandNames = [NSMutableArray array];
            for (NSString *key in operation.operands) {
                ANEGraphValue *value = operation.operands[key].value;
                if (!value)
                    return reject(diagnostics,
                        @"h14.chain-unrepresentable-edge: epilogue operands must be tensor values",
                        operation, @"h14.chain-unrepresentable-edge");
                if (!constantValue(value)) {
                    if (!tensor(operation.results[0], value.type.shape))
                        return reject(diagnostics,
                            @"h14.chain-unrepresentable-edge: epilogue must preserve its fp16 tensor shape",
                            operation, @"h14.chain-unrepresentable-edge");
                    [operandNames addObject:@{@"name": value.name}];
                }
            }
            NSMutableDictionary *epilogueRecord = [@{
                @"result": operation.results[0].name,
                @"operation": operation.operationName,
                @"inputs": operandNames,
            } mutableCopy];
            if ([operation.operationName isEqualToString:@"mul"])
                epilogueRecord[@"scaleBits"] = @(epilogueScale);
            else if (![operation.operationName isEqualToString:@"relu"])
                epilogueRecord[@"unaryOperation"] =
                    @(static_cast<std::uint8_t>(epilogueUnary));
            [chainOpRecords addObject:epilogueRecord];
            tensors[operation.results[0].name] = @{
                @"shape": operation.results[0].type.shape,
                @"logicalBytes": @(logicalBytes(operation.results[0])),
                @"role": @"output",
            };
            continue;
        }
        BOOL matvec = [name isEqualToString:@"matmul"] ||
            [name isEqualToString:@"linear"];
        H14ParityPlan plan{};
        ane::h14::MatvecShape matvecShape{};
        ane::h14::NormOperation normOperation{};
        ane::h14::NormShape normShape{};
        std::uint16_t normEpsilonBits = 0x00a8u;
        NSData *matvecWeights = nil;
        NSData *matvecBias = nil;
        NSData *convWeights = nil;
        NSData *convBias = nil;
        H14ConvPlan convolution{};
        BOOL normalization = NO;
        if (!h14 && ([name isEqualToString:@"conv"] ||
                     normEncoding(name, &normOperation)))
            return reject(diagnostics, [NSString stringWithFormat:
                @"%@ has decoded templates only for elementwise, unary, scalar-constant, and constant-weight matmul operations, not '%@'",
                target.name, name], operation,
                code(target, @"outside-parity-envelope"));
        if (matvec) {
            if (!matvecPlan(operation, target, modelRoot, diagnostics,
                            &matvecShape, &matvecWeights, &matvecBias,
                            NO)) return NO;
            if (chainSchedule && chainBiasAddOp) {
                if (matvecBias)
                    return reject(diagnostics,
                        @"h14.chain-unrepresentable-edge: cannot fold a second constant bias add onto an already biased linear operation",
                        chainBiasAddOp, @"h14.chain-unrepresentable-edge");
                matvecBias = [ANEBlobResolver
                    loadConstantForOperation:chainBiasValue.producer
                    expectedBytes:matvecShape.columns * 2
                    modelRoot:modelRoot diagnostics:diagnostics];
                if (!matvecBias) return NO;
            }
        } else if (convParityPlan(operation, &convolution)) {
            const std::uint32_t reduction = convolution.shape.input.channels /
                convolution.shape.groups * convolution.shape.kernel *
                convolution.shape.kernelWidth;
            convWeights = [ANEBlobResolver
                loadConstantForOperation:convolution.weight.producer
                expectedBytes:convolution.shape.output.channels * reduction * 2
                modelRoot:modelRoot diagnostics:diagnostics];
            if (!convWeights) return NO;
            if (convolution.bias) {
                convBias = [ANEBlobResolver
                    loadConstantForOperation:convolution.bias.producer
                    expectedBytes:convolution.shape.output.channels * 2
                    modelRoot:modelRoot diagnostics:diagnostics];
                if (!convBias) return NO;
            }
        } else if ([name isEqualToString:@"conv"]) {
            return reject(diagnostics,
                @"H14 conv needs a decoded geometry: an fp16 rank-4 input and result with a batch of one, a constant weight, unit dilations, zero explicit padding, supported padding, and a shape inside the oracle parity envelope",
                operation, @"h14.conv-outside-envelope");
        } else if (normParityPlan(operation, &normOperation, &normShape,
                                  &normEpsilonBits)) {
            normalization = YES;
        } else if (normEncoding(name, &normOperation)) {
            return reject(diagnostics, [NSString stringWithFormat:
                @"H14 '%@' needs a decoded geometry inside the normalization parity envelope",
                name], operation, @"h14.norm-outside-envelope");
        } else if (!parityPlan(operation, target.generation, &plan)) {
            return reject(diagnostics, [NSString stringWithFormat:
                @"%@ supports only the decoded fp16 elementwise, scalar-constant, and unary parity envelope",
                target.name], operation, code(target, @"outside-parity-envelope"));
        }

        const BOOL convolutionProgram = convWeights != nil;
        NSUInteger inputCount = matvec || normalization || convolutionProgram ||
            plan.unary || plan.scalarConstant ? 1 : 2;
        ane::h14::Program program;
        try {
            program = convolutionProgram
                ? ane::h14::encodeConvParity(convolution.shape,
                    static_cast<const std::uint8_t *>(convWeights.bytes),
                    convWeights.length,
                    static_cast<const std::uint8_t *>(convBias.bytes),
                    convBias.length)
                : matvec
                ? ane::h14::encodeMatvecParity(target.generation, matvecShape,
                    static_cast<const std::uint8_t *>(matvecWeights.bytes),
                    matvecWeights.length,
                    static_cast<const std::uint8_t *>(matvecBias.bytes),
                    matvecBias.length)
                : (normalization
                    ? ane::h14::encodeNormParity(normOperation, normShape,
                        normEpsilonBits)
                    : (plan.unary
                        ? ane::h14::encodeElementwise(target.generation,
                            plan.unaryOperation, plan.shape)
                        : ane::h14::encodeElementwise(target.generation,
                            plan.binaryOperation, plan.shape, plan.operand,
                            plan.scalarConstant, plan.scalarBits)));
            // H17/H18 matvec oracles name the output `product` and the input
            // `x`, so the decoded stream puts the output on slot 6 and the
            // input on 7. Swap them into the input-6/output-7 convention
            // encodeHWX renumbers from; the kernel table stays on slot 8.
            if (matvec && !h14)
                program.taskStream =
                    renumberSurfaceSlots(program.taskStream, {7, 6});
        } catch (const std::exception &exception) {
            return reject(diagnostics,
                [NSString stringWithUTF8String:exception.what()], operation,
                unsupported);
        }
        if (program.inputs.size() != inputCount)
            return reject(diagnostics, [NSString stringWithFormat:
                @"%@ encoder returned unexpected inputs", target.name],
                operation, unsupported);
        NSData *payload = nil;
        try {
            if (hwx) {
                if (inputCount == 2 && target.architecture != HWXObjectArchitectureH14 &&
                    operation.operands[@"x"].value == operation.operands[@"y"].value)
                    return reject(diagnostics, [NSString stringWithFormat:
                        @"%@ lays one tensor used for both operands out as a single surface, a form no decoded template covers",
                        target.name], operation,
                        code(target, @"outside-parity-envelope"));
                NSMutableArray<NSString *> *names = [NSMutableArray array];
                [names addObject:operation.operands[@"x"].value.name];
                if (inputCount == 2)
                    [names addObject:operation.operands[@"y"].value.name];
                [names addObject:operation.results[0].name];
                payload = encodeHWX(program, target.architecture, names, error);
                if (!payload) return NO;
            } else {
                std::vector<std::uint8_t> anec = ane::h14::encodeANEC(program);
                payload = [NSData dataWithBytes:anec.data() length:anec.size()];
            }
        } catch (const std::exception &exception) {
            return reject(diagnostics,
                [NSString stringWithUTF8String:exception.what()], operation,
                unsupported);
        }

        NSMutableArray<ANEGraphValue *> *inputValues = [NSMutableArray array];
        [inputValues addObject:operation.operands[@"x"].value];
        if (inputCount == 2)
            [inputValues addObject:operation.operands[@"y"].value];
        NSMutableArray<NSDictionary *> *inputRecords = [NSMutableArray array];
        for (NSUInteger index = 0; index < inputCount; ++index) {
            ANEGraphValue *value = inputValues[index];
            NSMutableDictionary *item = [binding(value, program.inputs[index])
                mutableCopy];
            if (![inputNames containsObject:value.name])
                item[@"role"] = @"intermediate";
            [inputRecords addObject:item];
        }
        BOOL final = operation == lastOperation;
        NSMutableDictionary *outputRecord =
            [binding(operation.results[0], program.output) mutableCopy];
        NSString *outputRole = final ? @"output" : @"intermediate";
        if (!final) {
            outputRecord[@"role"] = @"intermediate";
            [intermediates addObject:operation.results[0].name];
        }
        tensors[operation.results[0].name] = @{@"shape": operation.results[0].type.shape,
            @"logicalBytes": @(logicalBytes(operation.results[0])), @"role": outputRole};
        NSUInteger programIndex = programRecords.count;
        NSDictionary *record = @{
            @"file": [NSString stringWithFormat:@"program-%lu.%@",
                (unsigned long)programIndex, format],
            @"bytes": @(payload.length), @"taskDescriptors": @(program.taskCount),
            @"encoder": convolutionProgram ? @"apple-parity-conv"
                : (matvec ? @"apple-parity-matvec"
                : (normalization ? @"apple-parity-norm"
                : [target.prefix stringByAppendingString:@"-oracle-parity"])),
            @"operation": operation.operationName, @"inputs": inputRecords,
            @"constantInputs": @{}, @"outputs": @[outputRecord],
            @"constantOffset": @(program.constantOffsetBytes),
            @"constantBytes": @(program.constants.size()),
            @"firstTaskBytes": @(program.firstTaskBytes),
        };
        [programRecords addObject:record];
        [payloads addObject:payload];
        [dispatchPlan addObject:@(programIndex)];
        if (chainSchedule) {
            chainPrograms.push_back(std::move(program));
            [chainOpRecords addObject:@{
                @"result": operation.results[0].name,
                @"operation": operation.operationName,
                @"encoder": record[@"encoder"],
                @"inputs": record[@"inputs"],
                @"outputs": record[@"outputs"],
            }];
        }
    }

    NSMutableArray<NSDictionary *> *taskRecords = nil;
    NSDictionary *scratch = nil;
    if (chainSchedule) {
        NSDictionary *firstRecord = programRecords.firstObject;
        NSArray *boundaryInputs = firstRecord[@"inputs"];
        NSMutableSet<NSString *> *boundaryNames = [NSMutableSet set];
        for (NSDictionary *item in boundaryInputs)
            [boundaryNames addObject:item[@"name"]];
        if (boundaryInputs.count != function.inputs.count ||
            ![boundaryNames isEqualToSet:inputNames])
            return reject(diagnostics,
                @"H14 first operation bindings differ from the function inputs",
                sourceOperations[0], @"h14.chain-outside-envelope");
        if (mintedAnyChain || attention || residual) {
            NSUInteger count = [firstRecord[@"taskDescriptors"] unsignedIntegerValue];
            taskRecords = [NSMutableArray arrayWithCapacity:count];
            for (NSUInteger index = 0; index < count; ++index)
                [taskRecords addObject:@{@"index": @(index),
                    @"operation": attention ? @"attention" : sourceOperations[residual ? index : 0].operationName}];
            scratch = @{@"bytes": @(attention ? mintedProgram.scratchAllocationBytes : 0), @"regions": @{}};
        } else {
            NSMutableArray<NSString *> *fusedConsumers = [NSMutableArray array];
            ane::h14::Program combined;
            NSData *combinedPayload = nil;
            try {
                for (NSUInteger index = 1; index < chainOpRecords.count; ++index) {
                    NSDictionary *consumer = chainOpRecords[index];
                    NSDictionary *producer = chainOpRecords[index - 1];
                    NSMutableArray<NSString *> *runtimeInputs = [NSMutableArray array];
                    for (NSDictionary *item in consumer[@"inputs"])
                        if (!item[@"binding"]) [runtimeInputs addObject:item[@"name"]];
                    if (runtimeInputs.count != 1 ||
                        ![runtimeInputs.firstObject isEqualToString:producer[@"result"]])
                        return reject(diagnostics,
                            @"h14.chain-unrepresentable-edge: composed scheduling covers a linear producer-consumer path, and this operation does not consume the previous operation's result",
                            lastOperation, @"h14.chain-unrepresentable-edge");
                    if ([consumer[@"operation"] isEqualToString:@"add-bias"]) {
                        [fusedConsumers addObject:consumer[@"result"]];
                        continue;
                    }
                    const NSString *encoder = producer[@"encoder"];
                    NSString *consumerName = consumer[@"operation"];
                    if ([consumerName isEqualToString:@"relu"]) {
                        if ([encoder isEqualToString:@"apple-parity-matvec"])
                            ane::h14::fuseMatmulPostOperation(chainPrograms[0],
                                ane::h14::PostOperation::Relu);
                        else if ([encoder isEqualToString:@"apple-parity-conv"])
                            ane::h14::fuseConvPostOperation(chainPrograms[0],
                                ane::h14::PostOperation::Relu);
                        else if ([encoder isEqualToString:@"h14-oracle-parity"])
                            ane::h14::fuseElementwisePostOperation(chainPrograms[0],
                                ane::h14::PostOperation::Relu);
                        else
                            return reject(diagnostics,
                                @"h14.chain-unrepresentable-edge: this producer encoding carries no decoded post-operation field",
                                lastOperation, @"h14.chain-unrepresentable-edge");
                    } else {
                        if (![encoder isEqualToString:@"apple-parity-matvec"])
                            return reject(diagnostics,
                                @"h14.chain-unrepresentable-edge: only the matvec producer carries a decoded lookup-table or output-scale epilogue",
                                lastOperation, @"h14.chain-unrepresentable-edge");
                        if (consumer[@"scaleBits"])
                            ane::h14::fuseMatmulOutputScale(chainPrograms[0],
                                [consumer[@"scaleBits"] unsignedShortValue]);
                        else {
                            const auto unaryOp =
                                static_cast<ane::h14::UnaryOperation>(
                                    [consumer[@"unaryOperation"] unsignedCharValue]);
                            const std::vector<std::uint8_t> table =
                                ane::h14::unaryLutTable(unaryOp);
                            if (table.empty())
                                return reject(diagnostics,
                                    @"h14.chain-unrepresentable-edge: this unary operation carries no decoded lookup table",
                                    lastOperation, @"h14.chain-unrepresentable-edge");
                            ane::h14::fuseMatmulLutPostOperation(chainPrograms[0],
                                table.data());
                            // Apple's exp LUT evaluates 2^x, so unary_exp and
                            // chain_exp_d4 pre-scale by fp16(log2(e)) = 0x3dc5.
                            if (unaryOp == ane::h14::UnaryOperation::Exponential)
                                ane::h14::fuseMatmulOutputScale(chainPrograms[0],
                                    0x3dc5u);
                        }
                    }
                    [fusedConsumers addObject:consumer[@"result"]];
                }
                combined = ane::h14::composePrograms(chainPrograms);
                if (hwx) {
                    combinedPayload = encodeHWX(combined, target.architecture, @[],
                                                error);
                    if (!combinedPayload) return NO;
                } else {
                    std::vector<std::uint8_t> anec = ane::h14::encodeANEC(combined);
                    combinedPayload = [NSData dataWithBytes:anec.data()
                                                     length:anec.size()];
                }
            } catch (const std::exception &exception) {
                return reject(diagnostics,
                    [NSString stringWithUTF8String:exception.what()], lastOperation,
                    @"h14.chain-outside-envelope");
            }
            taskRecords = [NSMutableArray arrayWithCapacity:combined.taskCount];
            NSString *producerOperation = chainOpRecords.firstObject[@"operation"];
            for (NSUInteger index = 0; index < combined.taskCount; ++index)
                [taskRecords addObject:@{@"index": @(index),
                    @"operation": producerOperation}];
            scratch = @{@"bytes": @0, @"regions": @{}};
            for (NSUInteger index = 0; index + 1 < chainOpRecords.count; ++index) {
                NSString *name = chainOpRecords[index][@"result"];
                [tensors removeObjectForKey:name];
                [intermediates removeObject:name];
            }
            NSMutableDictionary *fusedOutput =
                [chainOpRecords.firstObject[@"outputs"][0] mutableCopy];
            fusedOutput[@"name"] = chainOpRecords.lastObject[@"result"];
            [fusedOutput removeObjectForKey:@"role"];
            NSMutableDictionary *combinedRecord = [@{
                @"file": [@"program-0." stringByAppendingString:format],
                @"bytes": @(combinedPayload.length),
                @"taskDescriptors": @(combined.taskCount),
                @"encoder": @"composed-chain", @"operation": @"chain",
                @"inputs": boundaryInputs, @"constantInputs": @{},
                @"outputs": @[fusedOutput],
                @"constantOffset": @(combined.constantOffsetBytes),
                @"constantBytes": @(combined.constants.size()),
                @"firstTaskBytes": @(combined.firstTaskBytes),
            } mutableCopy];
            if (fusedConsumers.count) combinedRecord[@"fused"] = fusedConsumers;
            [programRecords removeAllObjects];
            [programRecords addObject:combinedRecord];
            [payloads removeAllObjects];
            [payloads addObject:combinedPayload];
            [dispatchPlan removeAllObjects];
            [dispatchPlan addObject:@0];
        }
    }
    NSMutableDictionary *manifest = [@{
        @"schema": [NSString stringWithFormat:@"mil-hwxc.%@-anec-package.v1",
            target.prefix],
        @"target": target.name, @"artifactFormat": format,
        @"programs": programRecords, @"dispatchPlan": dispatchPlan,
        @"intermediates": intermediates, @"tensors": tensors,
    } mutableCopy];
    if (chainSchedule)
        [manifest addEntriesFromDictionary:@{@"schedule": @"chain",
            @"tasks": taskRecords, @"scratch": scratch}];
    if (programRecords.count == 1)
        [manifest addEntriesFromDictionary:programRecords[0]];
    return writePackage(directory, target.name, manifest, payloads, programRecords, error);
}
@end

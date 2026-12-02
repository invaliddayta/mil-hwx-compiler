#import <Foundation/Foundation.h>

#import "ANEDiagnostic.h"
#import "ANEGraphIR.h"
#import "ANEGraphVerifier.h"
#import "ANEOperationGraph.h"
#import "ANEPromoteThroughCastPass.h"
#import "MILLexer.h"
#import "MILGraphImporter.h"
#import "MILParser.h"

#include <stdio.h>

// SUP-89 class 8: the promote-through-cast rewrite pass, at parser level.
// MIL text is lexed, parsed and imported into an ANEOperationGraph; the pass
// is asserted on the graph alone — no ANE hardware, no hwx emission.

static int failures = 0;
static void expect(BOOL condition, NSString *message) {
    if (condition) return;
    fprintf(stderr, "FAIL: %s\n", message.UTF8String);
    failures++;
}

static ANEOperationGraph *importGraph(NSString *mil) {
    ANEDiagnosticEngine *diagnostics = [[ANEDiagnosticEngine alloc] init];
    NSData *data = [mil dataUsingEncoding:NSUTF8StringEncoding];
    MILLexer *lexer = [[MILLexer alloc] initWithData:data
                                      diagnostics:diagnostics];
    MILParser *parser = [[MILParser alloc] initWithTokens:lexer.lexAllTokens
                                            diagnostics:diagnostics];
    MILProgramSyntax *syntax = [parser parseProgram];
    ANEGraphModule *module = syntax
        ? [MILGraphImporter importProgram:syntax diagnostics:diagnostics] : nil;
    if (module && ![ANEGraphVerifier verifyModule:module
                                     diagnostics:diagnostics])
        module = nil;
    if (!module || diagnostics.errorCount) {
        fprintf(stderr, "FAIL: test program did not import (%s)\n",
                mil.UTF8String);
        failures++;
        return nil;
    }
    return [[ANEOperationGraph alloc]
        initWithFunction:module.functions[0] diagnostics:diagnostics];
}

static BOOL runPass(ANEOperationGraph *graph) {
    ANEDiagnosticEngine *diagnostics = [[ANEDiagnosticEngine alloc] init];
    return [ANEPromoteThroughCastPass runOnGraph:graph
                                   diagnostics:diagnostics];
}

static NSArray<NSString *> *operationNames(ANEOperationGraph *graph) {
    NSMutableArray<NSString *> *names = [NSMutableArray array];
    for (ANEOperationNode *node in graph.nodes)
        [names addObject:node.operationName];
    return names;
}

static ANEOperationNode *node(ANEOperationGraph *graph, NSString *name) {
    return [graph nodeForValueName:name];
}

static NSString *header =
    @"program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
    @"  func main<ios18>(tensor<fp16, [1, 64]> x) {\n";
static NSString *headerFp32 =
    @"program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
    @"  func main<ios18>(tensor<fp32, [1, 64]> x) {\n";
static NSString *footer = @"  } -> (y);\n}\n";

// The Parakeet length chain: cast fp16 -> int32, integer arithmetic,
// cast int32 -> fp16. Promotion must turn it into the decoded
// fp16 -> fp32 / fp32 -> fp16 boundary pair.
static void testLengthChainPromoted(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    tensor<int32, [1, 64]> s = add(x = l, y = l)[name = string(\"s\")];\n"
        @"    tensor<fp16, [1, 64]> y = cast(x = s, dtype = string(\"fp16\"))[name = string(\"y\")];\n"
        @"%@", header, footer]);
    expect(graph && runPass(graph), @"pass runs on the length chain");
    expect(graph.nodes.count == 3,
           @"promoted chain keeps one node per source op");
    expect(node(graph, @"l").outputType.elementType == ANEElementTypeFP32,
           @"entry cast promotes its result to fp32");
    expect(node(graph, @"s").outputType.elementType == ANEElementTypeFP32,
           @"interior add is retargeted to fp32");
    ANEOperationNode *exit = node(graph, @"y");
    expect(exit.kind == ANEOperationKindCast &&
           exit.outputType.elementType == ANEElementTypeFP16,
           @"exit cast keeps the declared fp16 surface");
    expect(exit.inputs.count == 1 &&
           exit.inputs[0].outputType.elementType == ANEElementTypeFP32,
           @"exit cast now reads the fp32 interior");
    expect(node(graph, @"l").kind == ANEOperationKindCast &&
           node(graph, @"l").inputs.count == 0 &&
           [node(graph, @"l").externalValueNames isEqualToArray:@[@"x"]],
           @"entry cast keeps the function-input edge");
}

// cast(fp32 -> int32) is identity under promotion: the entry is spliced out
// and the interior op takes the fp32 function input directly.
static void testFp32EntrySpliced(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    tensor<int32, [1, 64]> s = sub(x = l, y = l)[name = string(\"s\")];\n"
        @"    tensor<fp16, [1, 64]> y = cast(x = s, dtype = string(\"fp16\"))[name = string(\"y\")];\n"
        @"%@", headerFp32, footer]);
    expect(graph && runPass(graph), @"pass runs on the fp32 entry chain");
    expect(node(graph, @"l") == nil,
           @"the identity entry cast is removed");
    ANEOperationNode *sub = node(graph, @"s");
    expect(sub.outputType.elementType == ANEElementTypeFP32,
           @"interior sub is retargeted to fp32");
    expect(sub.inputs.count == 0 &&
           [sub.externalValueNames containsObject:@"x"],
           @"sub now reads the fp32 function input directly");
}

// cast(int32 -> fp32) is identity under promotion: the exit is spliced out
// and its fp32 consumers rewire to the promoted interior.
static void testFp32ExitSpliced(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    tensor<int32, [1, 64]> s = sub(x = l, y = l)[name = string(\"s\")];\n"
        @"    tensor<fp32, [1, 64]> w = cast(x = s, dtype = string(\"fp32\"))[name = string(\"w\")];\n"
        @"    tensor<fp32, [1, 64]> y = relu(x = w)[name = string(\"y\")];\n"
        @"%@", header, footer]);
    expect(graph && runPass(graph), @"pass runs on the fp32 exit chain");
    expect(node(graph, @"w") == nil,
           @"the identity exit cast is removed");
    ANEOperationNode *relu = node(graph, @"y");
    expect(relu.inputs.count == 1 && relu.inputs[0] == node(graph, @"s"),
           @"relu consumes the promoted interior directly");
    expect(relu.inputs[0].outputType.elementType == ANEElementTypeFP32,
           @"the rewired edge carries fp32");
}

// cast(int32 -> bool) rewrites through the decoded fp16 link:
// fp32 -> fp16 -> bool.
static void testBoolExitThroughFp16(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    tensor<bool, [1, 64]> y = cast(x = l, dtype = string(\"bool\"))[name = string(\"y\")];\n"
        @"%@", header, footer]);
    expect(graph && runPass(graph), @"pass runs on the bool exit chain");
    ANEOperationNode *exit = node(graph, @"y");
    expect(exit.outputType.elementType == ANEElementTypeBool,
           @"bool surface type is preserved");
    expect(exit.inputs.count == 1 &&
           exit.inputs[0].outputType.elementType == ANEElementTypeFP16 &&
           [exit.inputs[0].identifier
               isEqualToString:@"y.promoted_fp16"],
           @"bool cast is reached through an fp16 link");
    ANEOperationNode *mid = exit.inputs[0];
    expect(mid.inputs.count == 1 &&
           mid.inputs[0] == node(graph, @"l") &&
           node(graph, @"l").outputType.elementType == ANEElementTypeFP32,
           @"the fp16 link reads the promoted entry");
}

// Comparison and mask ops in the mask prelude promote inside the region;
// their bool results keep the bool element type.
static void testMaskOpsPromoted(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    tensor<bool, [1, 64]> b = less(x = l, y = l)[name = string(\"b\")];\n"
        @"    tensor<int32, [1, 64]> m = select(cond = b, x = l, y = l)[name = string(\"m\")];\n"
        @"    tensor<fp16, [1, 64]> y = cast(x = m, dtype = string(\"fp16\"))[name = string(\"y\")];\n"
        @"%@", header, footer]);
    expect(graph && runPass(graph), @"pass runs on the mask chain");
    expect(node(graph, @"b").outputType.elementType == ANEElementTypeBool,
           @"comparison keeps its bool result type");
    expect(node(graph, @"m").outputType.elementType == ANEElementTypeFP32,
           @"select promotes its integer result to fp32");
    expect([operationNames(graph) isEqualToArray:
            @[@"cast", @"less", @"select", @"cast"]],
           @"mask chain structure is preserved");
}

// An owned integer constant inside a region promotes to fp32.
static void testIntConstantPromoted(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    int32 c = const()[name = string(\"c\"), val = int32(1)];\n"
        @"    tensor<int32, [1, 64]> s = add(x = l, y = c)[name = string(\"s\")];\n"
        @"    tensor<fp16, [1, 64]> y = cast(x = s, dtype = string(\"fp16\"))[name = string(\"y\")];\n"
        @"%@", header, footer]);
    expect(graph && runPass(graph), @"pass runs on the const chain");
    ANEOperationNode *constant = node(graph, @"c");
    expect(constant && constant.outputType.elementType == ANEElementTypeFP32,
           @"an owned int32 constant promotes to fp32");
    expect(node(graph, @"s").inputs.count == 2,
           @"add keeps both operands after promotion");
}

// A constant shared between the region and an outside integer consumer is
// not owned: the whole region is refused.
static void testSharedConstantRefused(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    tensor<int32, [1, 64]> c = const()[name = string(\"c\"), val = tensor<int32, [1, 64]>([1])];\n"
        @"    tensor<int32, [1, 64]> s = add(x = l, y = c)[name = string(\"s\")];\n"
        @"    tensor<fp16, [1, 64]> other = cast(x = c, dtype = string(\"fp16\"))[name = string(\"other\")];\n"
        @"    tensor<fp16, [1, 64]> y = cast(x = s, dtype = string(\"fp16\"))[name = string(\"y\")];\n"
        @"%@", header, footer]);
    expect(graph && runPass(graph), @"pass runs on the shared-const chain");
    expect(node(graph, @"l").outputType.elementType == ANEElementTypeInt32,
           @"a shared integer constant refuses the whole region");
    expect(node(graph, @"s").outputType.elementType == ANEElementTypeInt32,
           @"interior stays integer-typed on refusal");
}

// A consumer outside the promotable integer domain leaves the region
// untouched for the legalizer's named refusal.
static void testNonPromotableConsumerRefused(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    tensor<int32, [1, 64]> s = matmul(x = l, y = l)[name = string(\"s\")];\n"
        @"    tensor<fp16, [1, 64]> y = cast(x = s, dtype = string(\"fp16\"))[name = string(\"y\")];\n"
        @"%@", header, footer]);
    expect(graph && runPass(graph), @"pass runs on a refused region");
    expect(node(graph, @"l").outputType.elementType == ANEElementTypeInt32,
           @"entry cast keeps int32 when the region cannot close");
    expect(node(graph, @"s").outputType.elementType == ANEElementTypeInt32,
           @"non-promotable interior is untouched");
}

// An interior cast to another integer type cannot be promoted.
static void testInteriorIntCastRefused(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> l = cast(x = x, dtype = string(\"int32\"))[name = string(\"l\")];\n"
        @"    tensor<int8, [1, 64]> n = cast(x = l, dtype = string(\"int8\"))[name = string(\"n\")];\n"
        @"    tensor<fp16, [1, 64]> y = cast(x = n, dtype = string(\"fp16\"))[name = string(\"y\")];\n"
        @"%@", header, footer]);
    expect(graph && runPass(graph), @"pass runs on the interior-cast chain");
    expect(node(graph, @"l").outputType.elementType == ANEElementTypeInt32,
           @"interior int->int cast refuses the region");
}

// An integer value returned from the function is a package surface and must
// not be promoted away.
static void testIntReturnRefused(void) {
    ANEDiagnosticEngine *diagnostics = [[ANEDiagnosticEngine alloc] init];
    NSString *mil = [NSString stringWithFormat:
        @"%@"
        @"    tensor<int32, [1, 64]> y = cast(x = x, dtype = string(\"int32\"))[name = string(\"y\")];\n"
        @"%@", header, footer];
    ANEOperationGraph *graph = importGraph(mil);
    expect(graph && runPass(graph), @"pass runs on an integer return");
    expect(node(graph, @"y").outputType.elementType == ANEElementTypeInt32,
           @"an integer function return keeps its declared surface");
    (void)diagnostics;
}

// A cast that does not bound an integer region — fp16 -> bool is a decoded
// surface conversion — is not touched.
static void testDecodedCastUntouched(void) {
    ANEOperationGraph *graph = importGraph([NSString stringWithFormat:
        @"%@"
        @"    tensor<bool, [1, 375, 375]> y = cast(x = x, dtype = string(\"bool\"))[name = string(\"y\")];\n"
        @"%@",
        @"program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        @"  func main<ios18>(tensor<fp16, [1, 375, 375]> x) {\n", footer]);
    NSUInteger count = graph.nodes.count;
    expect(graph && runPass(graph), @"pass runs on a decoded cast");
    expect(graph.nodes.count == count &&
           node(graph, @"y").outputType.elementType == ANEElementTypeBool,
           @"fp16 -> bool cast is left alone");
}

// Two entry casts feeding one interior op form one integer region; the
// region must close and promote as a whole.
static void testTwoEntryRegionPromoted(void) {
    ANEOperationGraph *graph = importGraph(
        @"program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
        @"  func main<ios18>(tensor<fp16, [1, 64]> x, tensor<fp16, [1, 64]> z) {\n"
        @"    tensor<int32, [1, 64]> a = cast(x = x, dtype = string(\"int32\"))[name = string(\"a\")];\n"
        @"    tensor<int32, [1, 64]> b = cast(x = z, dtype = string(\"int32\"))[name = string(\"b\")];\n"
        @"    tensor<int32, [1, 64]> s = add(x = a, y = b)[name = string(\"s\")];\n"
        @"    tensor<fp16, [1, 64]> y = cast(x = s, dtype = string(\"fp16\"))[name = string(\"y\")];\n"
        @"  } -> (y);\n}\n");
    expect(graph && runPass(graph), @"pass runs on a two-entry region");
    expect(node(graph, @"a").outputType.elementType == ANEElementTypeFP32 &&
           node(graph, @"b").outputType.elementType == ANEElementTypeFP32,
           @"both entry casts of one region promote to fp32");
    ANEOperationNode *sum = node(graph, @"s");
    expect(sum.outputType.elementType == ANEElementTypeFP32,
           @"interior add fed by two entries is retargeted to fp32");
    expect(sum.inputs.count == 2 &&
           sum.inputs[0].outputType.elementType == ANEElementTypeFP32 &&
           sum.inputs[1].outputType.elementType == ANEElementTypeFP32,
           @"interior add reads both promoted entries");
}

int main(void) {
    testLengthChainPromoted();
    testFp32EntrySpliced();
    testFp32ExitSpliced();
    testBoolExitThroughFp16();
    testMaskOpsPromoted();
    testIntConstantPromoted();
    testSharedConstantRefused();
    testNonPromotableConsumerRefused();
    testInteriorIntCastRefused();
    testIntReturnRefused();
    testDecodedCastUntouched();
    testTwoEntryRegionPromoted();
    if (failures) {
        fprintf(stderr, "promote-through-cast: %d failure(s)\n", failures);
        return 1;
    }
    printf("promote-through-cast: PASS\n");
    return 0;
}

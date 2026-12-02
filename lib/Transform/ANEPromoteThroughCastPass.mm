#import "ANEPromoteThroughCastPass.h"

// SUP-89 class 8 slice: dtype promotion. Parakeet's mask prelude casts the
// length chain fp16 -> int32 and back; Apple rejects every int32 surface, so
// no decoded 'cast' primitive exists for the integer directions. This pass
// eliminates an integer-typed region bounded by cast ops by promoting it to
// fp32: entry casts become cast(F -> fp32), interior integer ops are
// retargeted to fp32, and exits become cast(fp32 -> fp16) or the
// fp32 -> fp16 -> bool chain. Promotion is exact for the values these
// regions carry (integral, |v| < 2^24); a region that cannot be closed
// cleanly is left untouched so the legalizer still emits its named refusal.
//
// A region closes when every integer edge out of it reaches either a
// promotable integer-domain op or an exit cast back to a surface type
// (fp16/fp32/bool). Anything else — an unsupported consumer, an integer
// function input operand, an integer value returned from the function, an
// interior cast to another integer type — aborts that region's promotion.

static BOOL isFloatElement(ANEElementType type) {
    return type == ANEElementTypeFP16 || type == ANEElementTypeFP32;
}

static BOOL isIntegerElement(ANEElementType type) {
    return type == ANEElementTypeInt8 || type == ANEElementTypeInt32 ||
        type == ANEElementTypeUInt64;
}

static BOOL isPromotableName(NSString *name) {
    static NSSet<NSString *> *names = [NSSet setWithArray:@[
        @"add", @"sub", @"mul", @"multiply", @"square", @"max",
        @"maximum", @"min", @"minimum", @"relu", @"abs", @"neg",
        @"floor", @"ceil", @"floor_div", @"mod", @"clip",
        @"less", @"less_equal", @"greater", @"greater_equal",
        @"equal", @"not_equal",
        @"logical_and", @"logical_or", @"logical_not", @"logical_xor",
        @"select",
        @"reduce_sum", @"reduce_max", @"reduce_min", @"reduce_prod",
        @"transpose", @"reshape", @"slice_by_size", @"slice_by_index",
        @"space_to_depth", @"depth_to_space", @"pad", @"tile",
        @"concat", @"gather",
    ]];
    return [names containsObject:name];
}

static ANEValueType *retargeted(ANEValueType *type, ANEElementType element) {
    return [[ANEValueType alloc] initWithKind:type.kind
                                elementType:element
                                      shape:type.shape];
}

static ANEOperationNode *copyNode(ANEOperationNode *source,
                                  ANEValueType *outputType,
                                  NSArray<ANEOperationNode *> *inputs,
                                  NSArray<NSString *> *externals) {
    return [[ANEOperationNode alloc] initWithIdentifier:source.identifier
        operationName:source.operationName kind:source.kind
        outputType:outputType inputs:inputs externalValueNames:externals
        sourceOperation:source.sourceOperation];
}

static ANEElementType functionInputType(ANEOperationGraph *graph,
                                        NSString *name) {
    for (ANEGraphValue *candidate in graph.sourceFunction.inputs)
        if ([candidate.name isEqualToString:name])
            return candidate.type.elementType;
    return ANEElementTypeInvalid;
}

static ANEElementType castSourceType(ANEOperationGraph *graph,
                                     ANEOperationNode *node) {
    ANEGraphValue *value = node.sourceOperation.operands[@"x"].value;
    if (value.producer) {
        ANEOperationNode *input = [graph nodeForValueName:value.name];
        if (input) return input.outputType.elementType;
    }
    return functionInputType(graph, value.name);
}

// One closed integer region discovered in the graph. Entries are
// cast(F -> int) nodes; exits split by destination element type.
@interface PromoteRegion : NSObject
@property(nonatomic) NSMutableSet<ANEOperationNode *> *entries;
@property(nonatomic) NSMutableSet<ANEOperationNode *> *interiors;
@property(nonatomic) NSMutableSet<ANEOperationNode *> *exitsFp16;
@property(nonatomic) NSMutableSet<ANEOperationNode *> *exitsFp32;
@property(nonatomic) NSMutableSet<ANEOperationNode *> *exitsBool;
@property(nonatomic) NSMutableSet<ANEOperationNode *> *constants;
@property(nonatomic) BOOL dirty;
- (BOOL)contains:(ANEOperationNode *)node;
@end

@implementation PromoteRegion
- (instancetype)init {
    self = [super init];
    if (self) {
        _entries = [NSMutableSet set];
        _interiors = [NSMutableSet set];
        _exitsFp16 = [NSMutableSet set];
        _exitsFp32 = [NSMutableSet set];
        _exitsBool = [NSMutableSet set];
        _constants = [NSMutableSet set];
    }
    return self;
}
- (BOOL)contains:(ANEOperationNode *)node {
    return [_entries containsObject:node] || [_interiors containsObject:node] ||
        [_exitsFp16 containsObject:node] || [_exitsFp32 containsObject:node] ||
        [_exitsBool containsObject:node];
}
@end

// What a spliced-out identity cast resolves to: a node or a function-input
// name. Resolution is transitive (a splice can target another splice).
@interface SpliceTarget : NSObject
@property(nonatomic, strong) ANEOperationNode *node;
@property(nonatomic, copy) NSString *externalName;
@end
@implementation SpliceTarget
@end

static SpliceTarget *resolveSplice(ANEOperationNode *node,
                                   NSMapTable *spliceMap) {
    SpliceTarget *target = [spliceMap objectForKey:node];
    while (target && target.node &&
           [spliceMap objectForKey:target.node])
        target = [spliceMap objectForKey:target.node];
    return target;
}

// Rebuilds a node's input/external lists, resolving every operand producer
// through nodeMap (promoted copies) and spliceMap (removed identity casts).
static void rebuildEdges(ANEOperationGraph *graph,
                         ANEOperationNode *node,
                         NSMapTable *nodeMap,
                         NSMapTable *spliceMap,
                         NSMutableArray<ANEOperationNode *> **inputs,
                         NSMutableArray<NSString *> **externals) {
    *inputs = [NSMutableArray array];
    *externals = [NSMutableArray array];
    NSArray<NSString *> *keys = [[node.sourceOperation.operands allKeys]
        sortedArrayUsingSelector:@selector(compare:)];
    for (NSString *key in keys) {
        ANEGraphValue *value = node.sourceOperation.operands[key].value;
        if (!value || !value.producer) {
            if (value) [*externals addObject:value.name];
            continue;
        }
        ANEOperationNode *producer = [graph nodeForValueName:value.name];
        if (!producer) {
            [*externals addObject:value.name];
            continue;
        }
        SpliceTarget *target = resolveSplice(producer, spliceMap);
        if (target) {
            if (target.node) [*inputs addObject:target.node];
            else [*externals addObject:target.externalName];
            continue;
        }
        ANEOperationNode *mapped = [nodeMap objectForKey:producer];
        [*inputs addObject:mapped ?: producer];
    }
}

// Regions are discovered globally: a walk from every entry cast follows
// integer edges both down (users) and up (interior operands), so entries
// that share an interior op join one region. Dirty regions are dropped by
// the caller and left for the legalizer's named refusal.
static NSArray<PromoteRegion *> *discoverRegions(ANEOperationGraph *graph) {
    NSSet<NSString *> *outputs = [NSSet setWithArray:graph.outputValueNames];
    NSMutableArray<ANEOperationNode *> *entries = [NSMutableArray array];
    for (ANEOperationNode *node in graph.nodes)
        if (node.kind == ANEOperationKindCast &&
            isIntegerElement(node.outputType.elementType) &&
            isFloatElement(castSourceType(graph, node)))
            [entries addObject:node];
    NSSet<ANEOperationNode *> *entrySet = [NSSet setWithArray:entries];
    NSMutableSet<ANEOperationNode *> *claimedEntries = [NSMutableSet set];
    NSMutableArray<PromoteRegion *> *regions = [NSMutableArray array];
    for (ANEOperationNode *entry in entries) {
        if ([claimedEntries containsObject:entry]) continue;
        PromoteRegion *region = [[PromoteRegion alloc] init];
        NSMutableArray<ANEOperationNode *> *worklist =
            [NSMutableArray arrayWithObject:entry];
        [region.entries addObject:entry];
        [claimedEntries addObject:entry];
        while (worklist.count) {
            ANEOperationNode *node = worklist.lastObject;
            [worklist removeLastObject];
            if (![region.entries containsObject:node]) {
                for (ANEOperationNode *input in node.inputs) {
                    if ([region contains:input]) continue;
                    if ([entrySet containsObject:input]) {
                        [region.entries addObject:input];
                        [claimedEntries addObject:input];
                        [worklist addObject:input];
                    } else if (input.kind != ANEOperationKindConstant &&
                               isIntegerElement(input.outputType.elementType) &&
                               isPromotableName(input.operationName)) {
                        [region.interiors addObject:input];
                        [worklist addObject:input];
                    }
                }
            }
            if ([outputs containsObject:node.identifier]) {
                // An integer value returned from the function is a surface;
                // promoting it would change the package boundary.
                region.dirty = YES;
            }
            for (ANEOperationNode *user in node.users) {
                if ([region contains:user]) continue;
                if (user.kind == ANEOperationKindCast) {
                    ANEElementType dst = user.outputType.elementType;
                    if (dst == ANEElementTypeFP16)
                        [region.exitsFp16 addObject:user];
                    else if (dst == ANEElementTypeFP32) {
                        // A fp32 exit that is a function output cannot be
                        // spliced without losing its SSA name.
                        if ([outputs containsObject:user.identifier])
                            region.dirty = YES;
                        else
                            [region.exitsFp32 addObject:user];
                    } else if (dst == ANEElementTypeBool)
                        [region.exitsBool addObject:user];
                    else
                        region.dirty = YES;
                } else if (isPromotableName(user.operationName)) {
                    [region.interiors addObject:user];
                    [worklist addObject:user];
                } else {
                    region.dirty = YES;
                }
            }
        }
        [regions addObject:region];
    }
    return regions;
}

// Every interior operand edge must stay inside the region or land on a
// surface type (float/bool); an integer-typed operand may only come from a
// constant the region fully owns.
static void validateRegion(ANEOperationGraph *graph, PromoteRegion *region) {
    if (region.dirty) return;
    for (ANEOperationNode *node in region.interiors) {
        for (NSString *key in node.sourceOperation.operands) {
            ANEGraphValue *value = node.sourceOperation.operands[key].value;
            if (!value) continue;
            ANEOperationNode *producer =
                value.producer ? [graph nodeForValueName:value.name] : nil;
            ANEElementType operandType = producer
                ? producer.outputType.elementType
                : functionInputType(graph, value.name);
            if ((producer && [region contains:producer]) ||
                !isIntegerElement(operandType))
                continue;
            if (producer && producer.kind == ANEOperationKindConstant) {
                BOOL shared = NO;
                for (ANEOperationNode *user in producer.users)
                    if (![region contains:user]) shared = YES;
                if (!shared) {
                    [region.constants addObject:producer];
                    continue;
                }
            }
            // An integer operand from outside the region (function input or
            // another graph node) has no surface under promotion.
            region.dirty = YES;
            return;
        }
    }
}

@implementation ANEPromoteThroughCastPass
+ (BOOL)runOnGraph:(ANEOperationGraph *)graph
       diagnostics:(ANEDiagnosticEngine *)diagnostics {
    NSArray<PromoteRegion *> *discovered = discoverRegions(graph);
    NSMutableSet<ANEOperationNode *> *members = [NSMutableSet set];
    NSMutableSet<ANEOperationNode *> *entries = [NSMutableSet set];
    NSMutableSet<ANEOperationNode *> *exitsFp32 = [NSMutableSet set];
    for (PromoteRegion *region in discovered) {
        validateRegion(graph, region);
        if (region.dirty) continue;
        [members unionSet:region.entries];
        [members unionSet:region.interiors];
        [members unionSet:region.exitsFp16];
        [members unionSet:region.exitsFp32];
        [members unionSet:region.exitsBool];
        [members unionSet:region.constants];
        [entries unionSet:region.entries];
        [exitsFp32 unionSet:region.exitsFp32];
    }
    if (!members.count) return YES;

    NSMapTable *nodeMap = [NSMapTable strongToStrongObjectsMapTable];
    NSMapTable *spliceMap = [NSMapTable strongToStrongObjectsMapTable];
    NSMutableArray<ANEOperationNode *> *removed = [NSMutableArray array];

    for (ANEOperationNode *node in [graph.nodes copy]) {
        if (![members containsObject:node]) continue;
        if ([entries containsObject:node] &&
            castSourceType(graph, node) == ANEElementTypeFP32) {
            // cast(fp32 -> int) is identity under promotion: splice it out
            // and point region consumers at its fp32 source.
            SpliceTarget *target = [[SpliceTarget alloc] init];
            ANEGraphValue *value = node.sourceOperation.operands[@"x"].value;
            target.node = value.producer
                ? [graph nodeForValueName:value.name] : nil;
            target.externalName = value.name;
            [spliceMap setObject:target forKey:node];
            [removed addObject:node];
            continue;
        }
        if ([exitsFp32 containsObject:node]) {
            // cast(int -> fp32) is identity under promotion.
            NSMutableArray<ANEOperationNode *> *inputs;
            NSMutableArray<NSString *> *externals;
            rebuildEdges(graph, node, nodeMap, spliceMap, &inputs, &externals);
            SpliceTarget *target = [[SpliceTarget alloc] init];
            target.node = inputs.count ? inputs[0] : nil;
            target.externalName = externals.count ? externals[0] : nil;
            [spliceMap setObject:target forKey:node];
            [removed addObject:node];
            continue;
        }
        if ([members containsObject:node] &&
            node.kind == ANEOperationKindCast &&
            node.outputType.elementType == ANEElementTypeBool) {
            // cast(int -> bool): rewrite through the decoded fp16 link —
            // cast(fp32 -> fp16) then cast(fp16 -> bool). Exact for the
            // integral values these masks carry.
            NSMutableArray<ANEOperationNode *> *inputs;
            NSMutableArray<NSString *> *externals;
            rebuildEdges(graph, node, nodeMap, spliceMap, &inputs, &externals);
            ANEOperationNode *mid = [[ANEOperationNode alloc]
                initWithIdentifier:[node.identifier
                    stringByAppendingString:@".promoted_fp16"]
                operationName:@"cast" kind:ANEOperationKindCast
                outputType:retargeted(node.outputType, ANEElementTypeFP16)
                inputs:inputs externalValueNames:externals
                sourceOperation:node.sourceOperation];
            ANEOperationNode *exit = [[ANEOperationNode alloc]
                initWithIdentifier:node.identifier
                operationName:@"cast" kind:ANEOperationKindCast
                outputType:node.outputType inputs:@[mid]
                externalValueNames:@[]
                sourceOperation:node.sourceOperation];
            if (![graph replaceNode:node withNodes:@[mid, exit]
                    replacementNode:exit diagnostics:diagnostics])
                return NO;
            continue;
        }
        // Entries cast(fp16 -> int), exits cast(int -> fp16), interior ops,
        // and owned constants all keep their SSA name with the element type
        // retargeted (fp32 for interior, unchanged for exits).
        ANEElementType element = node.outputType.elementType;
        ANEValueType *type = isIntegerElement(element)
            ? retargeted(node.outputType, ANEElementTypeFP32)
            : node.outputType;
        NSMutableArray<ANEOperationNode *> *inputs;
        NSMutableArray<NSString *> *externals;
        rebuildEdges(graph, node, nodeMap, spliceMap, &inputs, &externals);
        ANEOperationNode *copy = copyNode(node, type, inputs, externals);
        if (![graph replaceNode:node withNodes:@[copy]
                replacementNode:copy diagnostics:diagnostics])
            return NO;
        [nodeMap setObject:copy forKey:node];
    }

    // Consumers outside the promoted regions that still hold a spliced
    // producer are rewired in place.
    for (ANEOperationNode *node in [graph.nodes copy]) {
        BOOL stale = NO;
        for (ANEOperationNode *input in node.inputs)
            if (resolveSplice(input, spliceMap)) stale = YES;
        if (!stale) continue;
        NSMutableArray<ANEOperationNode *> *inputs;
        NSMutableArray<NSString *> *externals;
        rebuildEdges(graph, node, nodeMap, spliceMap, &inputs, &externals);
        ANEOperationNode *copy = copyNode(node, node.outputType,
                                        inputs, externals);
        if (![graph replaceNode:node withNodes:@[copy]
                replacementNode:copy diagnostics:diagnostics])
            return NO;
    }

    [graph removeNodes:removed];
    return YES;
}
@end

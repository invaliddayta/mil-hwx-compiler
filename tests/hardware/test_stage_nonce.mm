// Stage-nonce contract test for ANEAppleBaselineRuntime.
//
// aned resolves a staged in-memory model at exactly $TMPDIR/<hexStringIdentifier>.
// The ident is a hash of the descriptor inputs, so two opens of the same model
// -- or, on OS versions where weights are not hashed, two same-structure models
// with different weights -- shared one staging dir: the second open overwrote or
// deleted files the first model's daemon-side compile was reading
// (paoloanzn/ane-native#11). A per-open stage_nonce in optionsPlist yields a
// unique ident and therefore a unique staging dir.
//
// Assertions: two runtimes built from identical MIL get distinct staging
// directories, both stage and compile while both trees are live, and the
// second open leaves the first runtime's staged files untouched.
//
// Build via `make build/test_stage_nonce`; run as ./build/test_stage_nonce
// <fixture.mil>. Exit 0 = PASS, 77 = SKIP (no ANE), 1 = FAIL.
#import "ANEAppleBaselineRuntime.h"

#import <Foundation/Foundation.h>

#import <cstdio>
#import <dlfcn.h>

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 2) {
            std::fprintf(stderr, "usage: %s <fixture.mil>\n", argv[0]);
            return 64;
        }
        if (!dlopen("/System/Library/PrivateFrameworks/"
                    "AppleNeuralEngine.framework/AppleNeuralEngine",
                    RTLD_NOW | RTLD_LOCAL)) {
            std::fprintf(stderr, "SKIP: AppleNeuralEngine unavailable\n");
            return 77;
        }
        NSData *milData = [NSData dataWithContentsOfFile:@(argv[1])];
        if (!milData) {
            std::fprintf(stderr, "cannot read %s\n", argv[1]);
            return 66;
        }
        int fails = 0;
        NSError *error = nil;
        ANEAppleBaselineRuntime *first =
            [[ANEAppleBaselineRuntime alloc] initWithMILData:milData
                                                        qos:21 error:&error];
        if (!first) {
            std::fprintf(stderr, "FAIL: first baseline: %s\n",
                         error.description.UTF8String ?: "unknown failure");
            return 1;
        }
        ANEAppleBaselineRuntime *second =
            [[ANEAppleBaselineRuntime alloc] initWithMILData:milData
                                                        qos:21 error:&error];
        if (!second) {
            std::fprintf(stderr, "FAIL: second baseline (same model): %s\n",
                         error.description.UTF8String ?: "unknown failure");
            return 1;
        }
        if (first.stagingDirectory.length == 0 ||
            second.stagingDirectory.length == 0) {
            std::fprintf(stderr, "FAIL: empty stagingDirectory\n");
            ++fails;
        } else if ([first.stagingDirectory
                       isEqualToString:second.stagingDirectory]) {
            std::fprintf(stderr, "FAIL: identical staging dirs %s\n",
                         first.stagingDirectory.UTF8String);
            ++fails;
        }
        if (![[NSFileManager defaultManager] fileExistsAtPath:
                [first.stagingDirectory
                    stringByAppendingPathComponent:@"model.mil"]] ||
            ![[NSFileManager defaultManager] fileExistsAtPath:
                [second.stagingDirectory
                    stringByAppendingPathComponent:@"model.mil"]]) {
            std::fprintf(stderr, "FAIL: a staged model.mil is missing\n");
            ++fails;
        }
        if (fails) {
            std::fprintf(stderr, "FAIL: %d checks failed\n", fails);
            return 1;
        }
        std::printf("PASS: distinct staging dirs, concurrent compile OK\n");
        return 0;
    }
}

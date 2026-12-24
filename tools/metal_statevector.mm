#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

enum class Kernel {
    Hadamard, ControlledX, RotatePair, RotateQuad, RotateX, ControlledZ,
    SwapPair, RotateZZ, DenseQuad, RotateZZBatch,
};
struct Parameters {
    uint32_t low, high, control;
    float c0, s0, c1, s1;
    vector_float2 coefficients[16];
};
struct PhaseTable {
    uint32_t wire_count, wires[8];
    vector_float2 values[256];
};
struct Operation {
    Kernel kernel;
    Parameters parameters;
    std::unique_ptr<PhaseTable> phase_table = nullptr;
};

static NSInteger checked_index(id value, NSString *name, NSInteger limit) {
    if (![value isKindOfClass:NSNumber.class] || [value doubleValue] < 0 ||
        [value doubleValue] >= limit || [value doubleValue] != [value integerValue]) {
        @throw [NSException exceptionWithName:@"Invalid request" reason:name userInfo:nil];
    }
    return [value integerValue];
}

static NSInteger index_field(NSDictionary *object, NSString *name, NSInteger limit) {
    return checked_index(object[name], name, limit);
}

static std::pair<uint32_t, uint32_t> pair_masks(NSDictionary *gate, NSInteger n) {
    id targets = gate[@"targets"];
    if (![targets isKindOfClass:NSArray.class] || [targets count] != 2) {
        @throw [NSException exceptionWithName:@"Invalid request" reason:@"expected two targets" userInfo:nil];
    }
    auto a = checked_index(targets[0], @"targets[0]", n);
    auto b = checked_index(targets[1], @"targets[1]", n);
    if (a == b) {
        @throw [NSException exceptionWithName:@"Invalid request" reason:@"targets must differ" userInfo:nil];
    }
    return {1u << a, 1u << b};
}

static float matrix_component(id value) {
    if (![value isKindOfClass:NSNumber.class] || !std::isfinite([value floatValue])) {
        @throw [NSException exceptionWithName:@"Invalid request" reason:@"invalid unitary coefficient" userInfo:nil];
    }
    return [value floatValue];
}

static void read_matrix(id matrix, Parameters &p) {
    if (![matrix isKindOfClass:NSArray.class] || [matrix count] != 4) {
        @throw [NSException exceptionWithName:@"Invalid request" reason:@"expected a 4-by-4 complex matrix" userInfo:nil];
    }
    NSUInteger i = 0;
    for (id row in matrix) {
        if (![row isKindOfClass:NSArray.class] || [row count] != 4) {
            @throw [NSException exceptionWithName:@"Invalid request" reason:@"expected four coefficients" userInfo:nil];
        }
        for (id coefficient in row) {
            if (![coefficient isKindOfClass:NSArray.class] || [coefficient count] != 2) {
                @throw [NSException exceptionWithName:@"Invalid request" reason:@"expected a complex pair" userInfo:nil];
            }
            p.coefficients[i++] = {matrix_component(coefficient[0]), matrix_component(coefficient[1])};
        }
    }
}

static bool matches(NSArray *gates, NSUInteger i, NSString *name, NSInteger target) {
    if (i >= gates.count) return false;
    NSDictionary *gate = gates[i];
    return [gate[@"gate"] isEqual:name] && [gate[@"target"] integerValue] == target;
}

static vector_float2 phase(double angle) {
    return {(float)std::cos(angle), (float)std::sin(angle)};
}

static std::unique_ptr<PhaseTable> compile_zz_batch(NSArray *gates, NSUInteger &i, NSInteger n) {
    uint32_t wires = 0;
    std::vector<std::pair<uint32_t, double>> terms;
    NSUInteger next = i;
    for (; next < gates.count && [gates[next][@"gate"] isEqual:@"rzz"]; ++next) {
        auto [a, b] = pair_masks(gates[next], n);
        uint32_t mask = a | b;
        // Eight table wires bound each inline Metal parameter table to 256 entries.
        if (__builtin_popcount(wires | mask) > 8) break;
        wires |= mask;
        terms.emplace_back(mask, [gates[next][@"theta"] doubleValue] / 2);
    }
    i = next - 1;

    auto table = std::make_unique<PhaseTable>();
    for (NSInteger wire = 0; wire < n; ++wire) {
        if (wires & (1u << wire)) table->wires[table->wire_count++] = static_cast<uint32_t>(wire);
    }
    for (uint32_t local = 0; local < (1u << table->wire_count); ++local) {
        uint32_t index = 0;
        for (uint32_t bit = 0; bit < table->wire_count; ++bit) {
            index |= ((local >> bit) & 1u) << table->wires[bit];
        }
        double angle = 0;
        for (auto [mask, half] : terms) {
            angle += __builtin_popcount(index & mask) == 1 ? half : -half;
        }
        table->values[local] = phase(angle);
    }
    return table;
}

static std::vector<Operation> compile_gates(NSArray *gates, NSInteger n, bool fuse) {
    for (NSDictionary *gate in gates) {
        NSString *name = gate[@"gate"];
        if ([name isEqual:@"rzz"] || [name isEqual:@"unitary2"]) {
            pair_masks(gate, n);
        } else {
            index_field(gate, @"target", n);
        }
        if ([name isEqual:@"rx"] || [name isEqual:@"ry"] || [name isEqual:@"rz"] || [name isEqual:@"rzz"]) {
            id theta = gate[@"theta"];
            if (![theta isKindOfClass:NSNumber.class] || !std::isfinite([theta doubleValue])) {
                @throw [NSException exceptionWithName:@"Invalid request" reason:@"angle" userInfo:nil];
            }
        } else if ([name isEqual:@"cx"] || [name isEqual:@"cz"]) {
            if (index_field(gate, @"control", n) == [gate[@"target"] integerValue]) {
                @throw [NSException exceptionWithName:@"Invalid request" reason:@"control equals target" userInfo:nil];
            }
        } else if (![name isEqual:@"h"] && ![name isEqual:@"s"] && ![name isEqual:@"t"] &&
                   ![name isEqual:@"x"] && ![name isEqual:@"y"] && ![name isEqual:@"z"] &&
                   ![name isEqual:@"unitary2"]) {
            @throw [NSException exceptionWithName:@"Invalid request" reason:@"unsupported gate" userInfo:nil];
        }
    }
    std::vector<Operation> operations;
    for (NSUInteger i = 0; i < gates.count; ++i) {
        NSDictionary *gate = gates[i];
        NSString *name = gate[@"gate"];
        Parameters p{};
        if (fuse && [name isEqual:@"rzz"] && i + 1 < gates.count && [gates[i + 1][@"gate"] isEqual:@"rzz"]) {
            operations.push_back({Kernel::RotateZZBatch, p, compile_zz_batch(gates, i, n)});
            continue;
        }
        if ([name isEqual:@"rzz"] || [name isEqual:@"unitary2"]) {
            auto [first, second] = pair_masks(gate, n);
            p.low = std::min(first, second);
            p.high = std::max(first, second);
            if ([name isEqual:@"rzz"]) {
                double half = [gate[@"theta"] doubleValue] / 2;
                p.coefficients[0] = phase(-half);
                p.coefficients[1] = phase(half);
                operations.push_back({Kernel::RotateZZ, p});
            } else {
                p.control = first; // The first target is the local least significant bit.
                read_matrix(gate[@"matrix"], p);
                operations.push_back({Kernel::DenseQuad, p});
            }
            continue;
        }
        NSInteger target = [gate[@"target"] integerValue];
        uint32_t mask = 1u << target;
        p.low = mask;
        if ([name isEqual:@"h"]) {
            operations.push_back({Kernel::Hadamard, p});
        } else if ([name isEqual:@"x"]) {
            operations.push_back({Kernel::SwapPair, p});
        } else if ([name isEqual:@"y"] || [name isEqual:@"z"]) {
            bool y = [name isEqual:@"y"];
            p.c0 = y ? 0 : 1;
            p.s0 = y ? 1 : 0;
            p.coefficients[0] = y ? vector_float2{0, 1} : vector_float2{1, 0};
            p.coefficients[1] = y ? vector_float2{0, 1} : vector_float2{-1, 0};
            operations.push_back({Kernel::RotatePair, p});
        } else if ([name isEqual:@"cx"] || [name isEqual:@"cz"]) {
            uint32_t control = 1u << [gate[@"control"] integerValue];
            p.low = std::min(control, mask);
            p.high = std::max(control, mask);
            p.control = control;
            operations.push_back({[name isEqual:@"cx"] ? Kernel::ControlledX : Kernel::ControlledZ, p});
        } else if ([name isEqual:@"rx"]) {
            double angle = [gate[@"theta"] doubleValue] / 2;
            p.c0 = std::cos(angle);
            p.s0 = std::sin(angle);
            operations.push_back({Kernel::RotateX, p});
        } else if ([name isEqual:@"s"] || [name isEqual:@"t"]) {
            p.c0 = 1;
            p.coefficients[0] = {1, 0};
            p.coefficients[1] = [name isEqual:@"s"] ? vector_float2{0, 1} : phase(std::acos(-1.0) / 4);
            operations.push_back({Kernel::RotatePair, p});
        } else {
            bool ry = [name isEqual:@"ry"];
            double angle = [gate[@"theta"] doubleValue] / 2;
            double y = ry ? angle : 0, z = ry ? 0 : angle;
            if (fuse && ry && matches(gates, i + 1, @"rz", target)) {
                z = [gates[++i][@"theta"] doubleValue] / 2;
                if (i + 2 < gates.count && [gates[i + 1][@"gate"] isEqual:@"ry"]) {
                    NSInteger second = [gates[i + 1][@"target"] integerValue];
                    if (target != second && matches(gates, i + 2, @"rz", second)) {
                        double other_y = [gates[i + 1][@"theta"] doubleValue] / 2;
                        double other_z = [gates[i + 2][@"theta"] doubleValue] / 2;
                        uint32_t other_mask = 1u << second;
                        if (other_mask < mask) {
                            std::swap(y, other_y);
                            std::swap(z, other_z);
                        }
                        p.low = std::min(mask, other_mask);
                        p.high = std::max(mask, other_mask);
                        p.c0 = std::cos(y);
                        p.s0 = std::sin(y);
                        p.c1 = std::cos(other_y);
                        p.s1 = std::sin(other_y);
                        p.coefficients[0] = phase(-z - other_z);
                        p.coefficients[1] = phase(z - other_z);
                        p.coefficients[2] = phase(-z + other_z);
                        p.coefficients[3] = phase(z + other_z);
                        operations.push_back({Kernel::RotateQuad, p});
                        i += 2;
                        continue;
                    }
                }
            }
            p.c0 = std::cos(y);
            p.s0 = std::sin(y);
            p.coefficients[0] = phase(-z);
            p.coefficients[1] = phase(z);
            operations.push_back({Kernel::RotatePair, p});
        }
    }
    return operations;
}

static NSDictionary *simulate(NSDictionary *request, id<MTLDevice> gpu,
                              id<MTLCommandQueue> queue, NSArray *pipelines) {
    if (![request[@"precision"] isEqual:@"f32"] ||
        ![request[@"gates"] isKindOfClass:NSArray.class] ||
        [request[@"include_state"] boolValue] || [request[@"include_norm"] boolValue] ||
        [request[@"optimize"] boolValue] || request[@"benchmark"] || request[@"amplitudes_output"]) {
        return @{@"error": @"Metal prototype requires FP32, probe-only output, and CX compression off"};
    }
    NSInteger n = index_field(request, @"num_qubits", 30);
    NSUInteger count = NSUInteger(1) << n;
    NSUInteger bytes = count * sizeof(vector_float2);
    if (bytes > [request[@"memory_limit_bytes"] unsignedLongLongValue]) {
        return @{@"error": @"Metal state exceeds memory_limit_bytes"};
    }
    if (bytes > gpu.maxBufferLength) {
        return @{@"error": @"Metal state exceeds the device's maximum buffer size"};
    }
    const NSUInteger workingSet = gpu.recommendedMaxWorkingSetSize;
    if (workingSet && bytes > workingSet) {
        return @{@"error": @"Metal state exceeds the device's recommended working set"};
    }
    auto operations = compile_gates(request[@"gates"], n, [request[@"fusion"] boolValue]);
    NSArray *probes = request[@"probe_indices"] ?: @[];
    for (id probe in probes) index_field(@{@"probe": probe}, @"probe", count);
    id<MTLBuffer> buffer = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buffer) return @{@"error": @"Metal buffer allocation failed"};
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    if (!commands) return @{@"error": @"Metal command buffer allocation failed"};
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    [blit fillBuffer:buffer range:NSMakeRange(0, bytes) value:0];
    const vector_float2 one = {1, 0};
    id<MTLBuffer> initial = [gpu newBufferWithBytes:&one length:sizeof(one) options:MTLResourceStorageModeShared];
    if (!initial) return @{@"error": @"Metal initialization buffer allocation failed"};
    [blit copyFromBuffer:initial sourceOffset:0 toBuffer:buffer destinationOffset:0 size:sizeof(one)];
    [blit endEncoding];

    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    NSUInteger quads = 0;
    NSUInteger diagonal_batches = 0;
    for (const auto &operation : operations) {
        id<MTLComputePipelineState> pipeline = pipelines[(NSUInteger)operation.kernel];
        bool quad = operation.kernel == Kernel::RotateQuad;
        quads += quad;
        bool two_wires = quad || operation.kernel == Kernel::ControlledX || operation.kernel == Kernel::ControlledZ ||
                         operation.kernel == Kernel::RotateZZ || operation.kernel == Kernel::DenseQuad;
        NSUInteger work = count >> (two_wires ? 2 : 1);
        NSUInteger group = std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup);
        [encoder setComputePipelineState:pipeline];
        if (operation.phase_table) {
            ++diagonal_batches;
            work = count;
            [encoder setBytes:operation.phase_table.get() length:sizeof(PhaseTable) atIndex:1];
        } else {
            [encoder setBytes:&operation.parameters length:sizeof(Parameters) atIndex:1];
        }
        [encoder dispatchThreads:MTLSizeMake(work, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    }
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        return @{@"error": commands.error.localizedDescription ?: @"Metal execution failed"};
    }
    const vector_float2 *state = static_cast<const vector_float2 *>(buffer.contents);
    NSMutableArray *values = [NSMutableArray arrayWithCapacity:probes.count];
    for (NSNumber *index in probes) {
        vector_float2 value = state[index.unsignedIntegerValue];
        if (!std::isfinite(value.x) || !std::isfinite(value.y)) return @{@"error": @"nonfinite probe"};
        [values addObject:@[@(value.x), @(value.y)]];
    }
    return @{@"probes": values, @"state_bytes": @(bytes), @"operations": @(operations.size()),
             @"structured_blocks": @(quads), @"diagonal_batches": @(diagonal_batches),
             @"gpu_seconds": @(commands.GPUEndTime - commands.GPUStartTime),
             @"device_memory": @{@"max_buffer_bytes": @(gpu.maxBufferLength),
                                 @"recommended_working_set_bytes": @(gpu.recommendedMaxWorkingSetSize)},
             @"device": gpu.name};
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 2) {
            std::cerr << "Usage: metal_statevector tools/metal_statevector.metal\n";
            return 2;
        }
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) {
            std::cerr << "No Metal device available\n";
            return 1;
        }
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
        if (!source) {
            std::cerr << error.localizedDescription.UTF8String << '\n';
            return 1;
        }
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> library = [gpu newLibraryWithSource:source options:options error:&error];
        if (!library) {
            std::cerr << error.localizedDescription.UTF8String << '\n';
            return 1;
        }
        NSMutableArray *pipelines = [NSMutableArray array];
        for (NSString *name in @[@"hadamard", @"controlled_x", @"rotate_pair", @"rotate_quad", @"rotate_x",
                                  @"controlled_z", @"swap_pair", @"rotate_zz", @"dense_quad", @"rotate_zz_batch"]) {
            id<MTLComputePipelineState> pipeline =
                [gpu newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
            if (!pipeline) {
                std::cerr << error.localizedDescription.UTF8String << '\n';
                return 1;
            }
            [pipelines addObject:pipeline];
        }
        id<MTLCommandQueue> queue = [gpu newCommandQueue];
        if (!queue) return 1;
        std::string line;
        while (std::getline(std::cin, line)) {
            @autoreleasepool {
                NSData *data = [NSData dataWithBytes:line.data() length:line.size()];
                id request = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
                NSDictionary *result = nil;
                @try {
                    result = [request isKindOfClass:NSDictionary.class]
                        ? simulate(request, gpu, queue, pipelines) : @{@"error": @"invalid JSON object"};
                } @catch (NSException *exception) {
                    result = @{@"error": exception.reason ?: @"invalid request"};
                }
                NSData *encoded = [NSJSONSerialization dataWithJSONObject:result options:0 error:nil];
                std::cout.write(static_cast<const char *>(encoded.bytes), encoded.length);
                std::cout << std::endl;
            }
        }
    }
}

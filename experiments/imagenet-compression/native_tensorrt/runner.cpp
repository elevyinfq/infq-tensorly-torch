#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t input_count = 3 * 224 * 224;
constexpr std::size_t input_bytes = input_count * sizeof(float);
constexpr std::size_t output_count = 1000;
using Logits = std::array<float, output_count>;
constexpr int modes = 4;
constexpr std::array<const char*, modes> names{
    "direct", "outside_copy", "captured_copy", "update_copy_pointer"
};
thread_local std::string last_error;

void verify(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

bool same_bits(const Logits& expected, const Logits& actual) {
    return std::memcmp(expected.data(), actual.data(), output_count * sizeof(float)) == 0;
}

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kERROR) std::cerr << message << '\n';
    }
};

class Runner {
public:
    void prepare(const char* filename) {
        if (const char* setting = std::getenv("NATIVE_TRT_WAIT_POLICY")) {
            const std::string policy(setting);
            unsigned flags = cudaDeviceScheduleAuto;
            if (policy == "spin") flags = cudaDeviceScheduleSpin;
            else if (policy == "blocking") flags = cudaDeviceScheduleBlockingSync;
            else if (policy != "auto") throw std::invalid_argument("Unknown NATIVE_TRT_WAIT_POLICY");
            verify(cudaSetDeviceFlags(flags), "set CUDA wait policy");
        }
        verify(cudaSetDevice(0), "cudaSetDevice");
        verify(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        if (size <= 0) throw std::runtime_error("Cannot open the engine plan");
        std::vector<char> serialized(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(serialized.data(), size)) throw std::runtime_error("Cannot read the engine plan");
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("Cannot create TensorRT runtime");
        engine.reset(runtime->deserializeCudaEngine(serialized.data(), serialized.size()));
        if (!engine) throw std::runtime_error("Cannot deserialize TensorRT plan");
        verify_tensor("input", nvinfer1::TensorIOMode::kINPUT, {1, 3, 224, 224});
        verify_tensor("output", nvinfer1::TensorIOMode::kOUTPUT, {1, 1000});
        if (engine->getNbIOTensors() != 2) throw std::runtime_error("Expected exactly two I/O tensors");
        context.reset(engine->createExecutionContext());
        if (!context) throw std::runtime_error("Cannot create TensorRT execution context");
        verify(cudaMalloc(&input, input_bytes), "cudaMalloc input");
        verify(cudaMalloc(&output, output_count * sizeof(float)), "cudaMalloc output");
        for (auto& source : sources) verify(cudaMalloc(&source, input_bytes), "cudaMalloc source");
        if (!context->setTensorAddress("input", input) || !context->setTensorAddress("output", output)) {
            throw std::runtime_error("Cannot bind TensorRT tensors");
        }
        std::array<std::vector<float>, 2> host_inputs;
        for (int slot = 0; slot < 2; ++slot) {
            auto& values = host_inputs[slot];
            values.resize(input_count);
            for (std::size_t index = 0; index < values.size(); ++index) {
                values[index] = static_cast<float>(static_cast<int>((index * (17 + slot * 7) + slot * 25) % 101) - 50) / 25.0f;
            }
            verify(cudaMemcpyAsync(sources[slot], values.data(), input_bytes, cudaMemcpyHostToDevice, stream), "upload source");
        }
        copy(0);
        for (int iteration = 0; iteration < 8; ++iteration) enqueue();
        sync();
        verify(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin graph capture");
        const bool submitted = context->enqueueV3(stream);
        verify(cudaStreamEndCapture(stream, &model_graph), "end graph capture");
        if (!submitted) throw std::runtime_error("TensorRT enqueue failed during capture");
        verify(cudaGraphInstantiate(&model_exec, model_graph, 0), "instantiate inference graph");
        for (int slot = 0; slot < 2; ++slot) {
            cudaGraphNode_t node{};
            compose(slot, copied_graphs[slot], node, copied_execs[slot]);
        }
        compose(0, mutable_graph, mutable_copy, mutable_exec);
        Logits first_result;
        for (int slot = 0; slot < 2; ++slot) {
            copy(slot);
            enqueue();
            const auto expected = read_output();
            for (auto value : expected) {
                if (!std::isfinite(value)) throw std::runtime_error("Engine returned nonfinite logits");
            }
            if (slot == 0) first_result = expected;
            if (slot == 1 && same_bits(first_result, expected)) {
                throw std::runtime_error("Distinct inputs gave identical logits");
            }
            for (int mode = 0; mode < modes; ++mode) {
                run(mode, slot);
                if (!same_bits(expected, read_output())) {
                    throw std::runtime_error(std::string(names[mode]) + " changed logit bytes");
                }
            }
        }
    }

    void prepare_timing() {
        // Use identical values while the copied modes alternate source addresses.
        verify(cudaMemcpyAsync(sources[1], sources[0], input_bytes, cudaMemcpyDeviceToDevice, stream), "match timed input values");
        copy(0);
        sync();
    }

    ~Runner() {
        if (stream) cudaStreamSynchronize(stream);
        if (mutable_exec) cudaGraphExecDestroy(mutable_exec);
        for (auto exec : copied_execs) if (exec) cudaGraphExecDestroy(exec);
        if (model_exec) cudaGraphExecDestroy(model_exec);
        if (mutable_graph) cudaGraphDestroy(mutable_graph);
        for (auto graph : copied_graphs) if (graph) cudaGraphDestroy(graph);
        if (model_graph) cudaGraphDestroy(model_graph);
        context.reset();
        engine.reset();
        runtime.reset();
        for (auto source : sources) if (source) cudaFree(source);
        if (input) cudaFree(input);
        if (output) cudaFree(output);
        if (stream) cudaStreamDestroy(stream);
    }

    void* logits_address() const { return output; }

    void sync() const { verify(cudaStreamSynchronize(stream), "synchronize request stream"); }

    void run(int mode, int slot) const {
        cudaGraphExec_t exec = model_exec;
        if (mode == 1) copy(slot);
        if (mode == 2) exec = copied_execs[slot];
        if (mode == 3) {
            verify(cudaGraphExecMemcpyNodeSetParams1D(mutable_exec, mutable_copy, input, sources[slot],
                                                     input_bytes, cudaMemcpyDeviceToDevice), "set graph copy source");
            exec = mutable_exec;
        }
        verify(cudaGraphLaunch(exec, stream), "launch graph");
        sync();
    }

    double measure(int mode, int slot) const {
        sync();
        const auto start = Clock::now();
        run(mode, slot);
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }

    cudaStream_t stream{};
    cudaGraphExec_t model_exec{}, mutable_exec{};
    cudaGraphNode_t mutable_copy{};
    std::array<cudaGraphExec_t, 2> copied_execs{};
    std::array<void*, 2> sources{};
    void* input{};

private:
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaGraph_t model_graph{}, mutable_graph{};
    std::array<cudaGraph_t, 2> copied_graphs{};
    void* output{};

    void verify_tensor(const char* name, nvinfer1::TensorIOMode mode, std::initializer_list<int> requested) {
        const auto shape = engine->getTensorShape(name);
        if (engine->getTensorIOMode(name) != mode || engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||
            engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
            engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE ||
            shape.nbDims != static_cast<int>(requested.size())) {
            throw std::runtime_error(std::string("Expected static linear FP32 I/O for ") + name);
        }
        int index = 0;
        for (auto dimension : requested) {
            if (shape.d[index++] != dimension) throw std::runtime_error(std::string("Unexpected shape for ") + name);
        }
    }

    void enqueue() {
        if (!context->enqueueV3(stream)) throw std::runtime_error("TensorRT enqueue failed");
    }

    void copy(int slot) const {
        verify(cudaMemcpyAsync(input, sources[slot], input_bytes, cudaMemcpyDeviceToDevice, stream), "copy device input");
    }

    void compose(int slot, cudaGraph_t& graph, cudaGraphNode_t& copy_node, cudaGraphExec_t& exec) {
        verify(cudaGraphCreate(&graph, 0), "create copy graph");
        verify(cudaGraphAddMemcpyNode1D(&copy_node, graph, nullptr, 0, input, sources[slot], input_bytes,
                                        cudaMemcpyDeviceToDevice), "add copy node");
        cudaGraphNode_t inference_node{};
        verify(cudaGraphAddChildGraphNode(&inference_node, graph, &copy_node, 1, model_graph), "add inference child graph");
        verify(cudaGraphInstantiate(&exec, graph, 0), "instantiate copy graph");
    }

    Logits read_output() const {
        Logits host;
        verify(cudaMemcpyAsync(host.data(), output, output_count * sizeof(float), cudaMemcpyDeviceToHost, stream), "read logits");
        sync();
        return host;
    }
};

void check_args(Runner* runner, int mode, int slot) {
    if (!runner || mode < 0 || mode >= modes || slot < 0 || slot > 1) throw std::invalid_argument("Invalid request");
}
}

extern "C" {
const char* native_last_error() { return last_error.c_str(); }
Runner* native_create(const char* path) {
    try {
        auto runner = std::make_unique<Runner>();
        runner->prepare(path);
        return runner.release();
    } catch (const std::exception& err) { last_error = err.what(); return nullptr; }
}
void native_destroy(Runner* runner) { delete runner; }
int native_prepare_timing(Runner* runner) {
    try { check_args(runner, 0, 0); runner->prepare_timing(); return 0; }
    catch (const std::exception& err) { last_error = err.what(); return -1; }
}
int native_run(Runner* runner, int mode, int slot) {
    try { check_args(runner, mode, slot); runner->run(mode, slot); return 0; }
    catch (const std::exception& err) { last_error = err.what(); return -1; }
}
double native_measure(Runner* runner, int mode, int slot) {
    try { check_args(runner, mode, slot); return runner->measure(mode, slot); }
    catch (const std::exception& err) { last_error = err.what(); return -1; }
}
void* native_stream(Runner* runner) { return runner->stream; }
void* native_input(Runner* runner) { return runner->input; }
void* native_output(Runner* runner) { return runner->logits_address(); }
void* native_source(Runner* runner, int slot) { return runner->sources[slot]; }
void* native_copy_node(Runner* runner) { return runner->mutable_copy; }
void* native_graph(Runner* runner, int mode, int slot) {
    if (mode == 2) return runner->copied_execs[slot];
    if (mode == 3) return runner->mutable_exec;
    return runner->model_exec;
}
}

#ifdef NATIVE_BENCHMARK_MAIN
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: native-trt ENGINE.plan");
        auto runner = std::make_unique<Runner>();
        runner->prepare(argv[1]);
        runner->prepare_timing();
        for (int i = 0; i < 100; ++i) for (int mode = 0; mode < modes; ++mode) runner->run(mode, i % 2);
        std::array<std::vector<double>, modes> samples;
        for (int i = 0; i < 600; ++i) {
            for (int position = 0; position < modes; ++position) {
                const int mode = (i / modes) % 2 == 0 ? (i + position) % modes : (i + modes - position) % modes;
                samples[mode].push_back(runner->measure(mode, (i / modes) % 2));
            }
        }
        int cuda_runtime{};
        verify(cudaRuntimeGetVersion(&cuda_runtime), "query CUDA version");
        unsigned device_flags{};
        verify(cudaGetDeviceFlags(&device_flags), "query CUDA wait policy");
        std::cout << std::setprecision(10) << "{\"cuda_runtime\":" << cuda_runtime
                  << ",\"tensorrt\":" << getInferLibVersion() << ",\"device_flags\":" << device_flags
                  << ",\"samples_us\":{";
        for (int mode = 0; mode < modes; ++mode) {
            if (mode) std::cout << ',';
            std::cout << '"' << names[mode] << "\":[";
            bool first = true;
            for (auto value : samples[mode]) {
                if (!first) std::cout << ',';
                std::cout << value;
                first = false;
            }
            std::cout << ']';
        }
        std::cout << "}}\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
#endif

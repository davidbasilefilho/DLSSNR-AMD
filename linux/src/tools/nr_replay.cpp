// Runs the network over recorded frames on a device of its own, the way a Vulkan host calls the runtime: its picture for
// comparisons and its GPU time, without a game.
//
//   nr_replay <install root> <network 0-3> <width> <height> <frames.rgba>
//             [--motion <vectors.rg16f>] [--estimate] [--out <answer.rgba>] [--warm N --repeat N] [--reset-every N]
//             [--from <width> <height>] [--every-answer]
//
// The frames are RGBA8 one after the other, the vectors one RG16F image a frame, in pixels, backward. Without --motion
// the vectors are zero (a still camera); --estimate leaves them to the runtime's own estimator. NR_GPU picks the device.
// The hash of the answers covers the first pass over the frames only. --every-answer covers the repeated ones too, for
// faults that show once in thousands of frames; the times are then of no use.
// Built like the product (linux/build/arch/rdna4.sh), with nr_runtime.cpp and nr_native_plan.cpp:
//   c++ "${NR_PRODUCT_DEFINES[@]}" -std=c++17 -O2 -DNR_NO_MAIN=1 -DNR_INT4=1 -Ilinux/src/core linux/src/tools/nr_replay.cpp
//       linux/src/core/nr_runtime.cpp linux/src/core/nr_native_plan.cpp -o nr_replay -lvulkan -pthread
#include "nr_runtime.hpp"
#include "nrvk.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {
std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> bytes(size_t(f.tellg()));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
    return bytes;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 6) {
        std::fprintf(stderr, "usage: nr_replay <install root> <network> <width> <height> <frames.rgba> [options]\n");
        return 2;
    }
    const auto find = [&](const char* name) {
        for (int i = 6; i < argc; ++i) if (!std::strcmp(argv[i], name)) return i;
        return 0;
    };
    const auto value = [&](const char* name) -> const char* {
        const int i = find(name);
        return i && i + 1 < argc ? argv[i + 1] : nullptr;
    };
    const auto number = [&](const char* name) { const char* v = value(name); return v ? std::atoi(v) : 0; };
    const uint32_t w = uint32_t(std::atoi(argv[3])), h = uint32_t(std::atoi(argv[4]));
    const size_t frame_bytes = size_t(w) * h * 4;
    const auto frames = read_file(argv[5]);
    const auto vectors = value("--motion") ? read_file(value("--motion")) : std::vector<uint8_t>(frame_bytes);
    const size_t count = frame_bytes ? frames.size() / frame_bytes : 0, moves = frame_bytes ? vectors.size() / frame_bytes : 0;
    if (!count || !moves) throw std::runtime_error("no whole frame in the input");
    const bool estimate = find("--estimate") != 0, every_answer = find("--every-answer") != 0;
    const size_t warm = size_t(number("--warm")), total = value("--repeat") ? warm + size_t(number("--repeat")) : count;

    if (!std::getenv("NR_GPU")) setenv("NR_GPU", "0", 1);
    nrvk::Context c;
    c.create();
    const auto make = [&](VkFormat format, const uint8_t* bytes) {
        auto im = c.image(w, h, format, true, false);
        c.transition(im, VK_IMAGE_LAYOUT_GENERAL);
        if (bytes) c.upload(im, bytes, frame_bytes);
        return im;
    };
    // Every frame waits on the card, so the uploads stay out of the measurement.
    std::vector<nrvk::Context::Image> inputs, motions;
    for (size_t i = 0; i < count; ++i) inputs.push_back(make(VK_FORMAT_R8G8B8A8_UNORM, &frames[i * frame_bytes]));
    for (size_t i = 0; i < moves; ++i) motions.push_back(make(VK_FORMAT_R16G16_SFLOAT, &vectors[i * frame_bytes]));
    auto picture = make(VK_FORMAT_R8G8B8A8_UNORM, nullptr);

    nr::HostDevice host{};
    host.instance = c.instance; host.physical = c.physical; host.device = c.device;
    host.queue = c.queue; host.queue_family = c.family;
    nr::RuntimeConfig config{};
    config.root = argv[1]; config.width = w; config.height = h;
    config.colour_format = VK_FORMAT_R8G8B8A8_UNORM;
    config.network = std::atoi(argv[2]);
    config.motion_point = true;
    nr::TemporalConfig temporal{};
    temporal.enable = true;
    // --from <width> <height>: first the network at that extent, then this one in its memory, as after a resize.
    std::unique_ptr<nr::Runtime> before;
    if (const int i = find("--from"); i && i + 2 < argc) {
        nr::RuntimeConfig first = config;
        first.width = uint32_t(std::atoi(argv[i + 1])); first.height = uint32_t(std::atoi(argv[i + 2]));
        before = std::make_unique<nr::Runtime>(host, first, nr::ControlMaskConfig{}, temporal);
        nr::RuntimeConfig lowered = config;
        lowered.plan_only = true;
        const nr::Runtime plan(host, lowered, {}, temporal);
        config.share = before->with_slot_of(plan.plan());
        if (!config.share) throw std::runtime_error("the first network's memory does not take this one");
    }
    nr::Runtime runtime(host, config, {}, temporal);

    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 4;
    VkQueryPool queries;
    NRVK_CHECK(vkCreateQueryPool(c.device, &qi, nullptr, &queries));
    const char* out_path = value("--out");
    FILE* out = out_path ? std::fopen(out_path, "wb") : nullptr;
    if (out_path && !out) throw std::runtime_error(std::string("cannot write ") + out_path);

    std::vector<double> whole, network, record;   // record: the processor's time to write the step's commands
    std::vector<uint8_t> answer(frame_bytes);
    uint64_t hash = 14695981039346656037ull;   // FNV-1a of the answers
    size_t answers = 0;
    for (size_t n = 0; n < total; ++n) {
        const size_t i = n % count;
        c.one_shot([&](VkCommandBuffer cmd) {
            const auto stamp = [&](uint32_t q) { vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, q); };
            const auto wait = [&] {
                VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                b.srcAccessMask = b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b,
                                     0, nullptr, 0, nullptr);
            };
            VkImageCopy region{};
            region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.extent = {w, h, 1};
            vkCmdCopyImage(cmd, inputs[i].handle, VK_IMAGE_LAYOUT_GENERAL, picture.handle, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
            wait();
            vkCmdResetQueryPool(cmd, queries, 0, 4);
            stamp(0);
            nr::Controls controls{};
            controls.network_timestamp = [&](VkCommandBuffer, bool begin) { stamp(begin ? 1 : 2); };
            nr::EngineFrame frame{};
            frame.colour.image = picture.handle; frame.colour.format = picture.format;
            frame.colour.width = w; frame.colour.height = h;
            frame.colour.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            frame.motion = frame.colour;
            frame.motion.image = motions[i % moves].handle; frame.motion.format = motions[i % moves].format;
            frame.motion.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            frame.motion_scale_x = 1.0f / float(w); frame.motion_scale_y = 1.0f / float(h);
            const int every = number("--reset-every");
            frame.reset = i == 0 || (every && n % size_t(every) == 0);
            const auto start = std::chrono::steady_clock::now();
            if (estimate) runtime.record_temporal(cmd, frame.colour, controls, {frame.reset, 0});
            else runtime.record_engine(cmd, frame, controls);
            if (n >= warm) record.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            wait();
            stamp(3);
        });
        uint64_t t[4];
        NRVK_CHECK(vkGetQueryPoolResults(c.device, queries, 0, 4, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        if (n >= warm) {
            whole.push_back(double(t[3] - t[0]) * c.timestamp_period * 1e-6);
            network.push_back(double(t[2] - t[1]) * c.timestamp_period * 1e-6);
        }
        if (n >= count && !every_answer) continue;
        ++answers;
        c.download(picture, answer.data(), frame_bytes);
        if (out && n < count && std::fwrite(answer.data(), 1, frame_bytes, out) != frame_bytes) throw std::runtime_error("the answer was not written");
        for (const uint8_t b : answer) hash = (hash ^ b) * 1099511628211ull;
    }
    if (out && std::fclose(out)) throw std::runtime_error("the answer was not written");
    std::printf("%s: %.3f ms a frame, network %.3f ms, recorded in %.3f ms (median of %zu), %zu answers %016llx\n", c.gpu_name.c_str(), median(whole),
                median(network), median(record), whole.size(), answers, static_cast<unsigned long long>(hash));
    std::fflush(stdout);
    std::_Exit(0);   // the runtime outlives the device it was given
} catch (const std::exception& e) {
    std::fprintf(stderr, "nr_replay: %s\n", e.what());
    return 1;
}

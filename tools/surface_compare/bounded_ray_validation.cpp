// Replay fixed world-space rays through Bounded-GPIS' production fast 1D intersector.
// See bounded_ray_validation.cmake for build commands. The scene selects SVLS or
// sparse_1d_mixing and retains its own step size, skip policy and conditioning.
#include "io/JsonDocument.hpp"
#include "io/Scene.hpp"
#include "media/PraticalGaussianProcessMedium.hpp"
#include "sampling/UniformPathSampler.hpp"
#include <openvdb/openvdb.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

using namespace Tungsten;

namespace {

uint64_t mix(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Sample {
    double t;
    Vec3d gradient;
    const char *status = "failed";
    bool hasCandidate = false;
};

Sample replay(const PraticalGaussianProcessMedium &medium, const Ray &ray,
              const std::shared_ptr<GPContextPratical1D> &birth, uint64_t seed)
{
    UniformSampler engine(seed);
    UniformPathSampler sampler(engine);
    Medium::MediumState state{};
    state.reset();
    state.gpContext = birth;
    Sample result{};
    result.t = ray.farT();
    if (!medium.intersectGP(sampler, ray, state, result.t)) {
        result.status = "miss";
        return result;
    }

    auto hit = std::dynamic_pointer_cast<GPContextPratical1D>(state.gpContext);
    if (!hit || hit->enableNEE)
        throw std::runtime_error("expected a sampled 1D gradient (set enable_NEE=false)");
    if (!hit->gradient || !(result.t > 0 && result.t >= ray.nearT() && result.t < ray.farT()))
        return result;
    result.gradient = *hit->gradient;
    if (!std::isfinite(result.gradient.lengthSq()))
        return result;

    // Apply the two renderer checks in GaussianProcessMedium::sampleDistance.
    // Preserve rejected candidates for diagnostics without treating them as hits.
    result.hasCandidate = true;
    result.status = result.gradient.dot(vec_conv<Vec3d>(ray.dir())) > 0 ||
                    result.gradient.lengthSq() < 1e-7f ? "rejected" : "hit";
    return result;
}

} // namespace

int main(int argc, char **argv)
{
    try {
        if (argc != 4)
            throw std::runtime_error("usage: bounded_ray_validation scene.json rays.json output.csv");
        openvdb::initialize();
        const JsonDocument spec{Path(argv[2])};
        const auto seed = spec.castField<uint64>("seed");
        const auto samples = spec.castField<uint32>("samples");
        const auto rays = spec.getRequiredMember("rays");
        uint32 threads = 8;
        spec.getField("threads", threads);
        if (!threads || threads > 256 || !samples || !rays.size())
            throw std::runtime_error("expected positive samples, 1-256 threads and at least one ray");

        const auto scenePath = Path(argv[1]).absolute();
        const JsonDocument json(scenePath);
        const auto media = json.getRequiredMember("media");
        std::unique_ptr<Scene> scene(Scene::load(scenePath));
        std::set<unsigned> ready;
        std::set<std::string> names;
        std::ofstream output(argv[3]);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output << "ray,realization,distance,gx,gy,gz,status\n" << std::setprecision(17);
        std::vector<Sample> results(samples);
        for (unsigned r = 0; r < rays.size(); ++r) {
            const auto row = rays[r];
            const auto name = row.castField<std::string>("name");
            if (name.empty() || name.find_first_of(",\"\r\n") != std::string::npos || !names.insert(name).second)
                throw std::runtime_error("expected simple unique ray names");
            std::string target;
            row.getField("medium", target);
            unsigned m = 0;
            while (m < scene->media().size() && scene->media()[m]->name() != target)
                ++m;
            if (target.empty() && scene->media().size() == 1)
                m = 0;
            if (m >= scene->media().size() || (target.empty() && scene->media().size() != 1))
                throw std::runtime_error(name + ": specify the scene medium by name");
            auto medium = std::dynamic_pointer_cast<PraticalGaussianProcessMedium>(scene->media()[m]);
            if (!medium)
                throw std::runtime_error(name + ": expected pratical_gaussian_process");
            if (ready.insert(m).second) {
                const auto cfg = media[m];
                if (!cfg.castField<bool>("fast") || !cfg.castField<bool>("1d_noise") ||
                    cfg.castField<bool>("enable_NEE") || !(cfg.castField<double>("step_size") > 0))
                    throw std::runtime_error(name + ": require fast=true, 1d_noise=true, enable_NEE=false, step_size>0");
                medium->loadResources();
                medium->prepareForRender();
            }
            // Match scene_ray_validation.cpp: normalize in double, then round to Ray coordinates.
            const auto origin = vec_conv<Vec3f>(row.castField<Vec3d>("origin"));
            const auto direction = vec_conv<Vec3f>(row.castField<Vec3d>("direction").normalized());
            const auto length = row.castField<float>("length");
            float nearT = 0;
            row.getField("near", nearT);
            if (!(nearT >= 0 && length > nearT && std::isfinite(length) &&
                  std::isfinite(direction.length()) && direction.length() > 0 && std::isfinite(origin.length())))
                throw std::runtime_error(name + ": invalid ray geometry");
            const Ray ray(origin, direction, nearT, length);
            std::shared_ptr<GPContextPratical1D> birth;
            double slope = 0;
            Vec3d gradient;
            const bool hasSlope = row.getField("start_derivative", slope);
            const bool hasGradient = row.getField("start_gradient", gradient);
            if (hasSlope || hasGradient) {
                const auto gp = std::dynamic_pointer_cast<GaussianProcess>(medium->_gp);
                if (!gp || media[m].castField<std::string>("correlation_context") != "goldfish")
                    throw std::runtime_error(name + ": start conditions require a standard GP and goldfish");
                const auto ro = vec_conv<Vec3d>(origin);
                const auto rd = vec_conv<Vec3d>(direction).normalized();
                // With slope only, constrain the transverse residual to zero.
                if (!hasGradient) {
                    const auto meanGrad = gp->_mean->dmean_da(ro);
                    gradient = meanGrad + (slope - meanGrad.dot(rd)) * rd;
                }
                if (!std::isfinite(gradient.length()) || !std::isfinite(slope))
                    throw std::runtime_error(name + ": invalid start condition");
                birth = std::make_shared<GPContextPratical1D>();
                birth->intersection = ro;
                birth->gradient = gradient;
            }

            // Indexed seeds and ordered writes make results independent of scheduling.
            std::atomic<size_t> next{0};
            std::vector<std::future<void>> workers;
            for (unsigned w = 0; w < std::min(threads, samples); ++w)
                workers.emplace_back(std::async(std::launch::async, [&] {
                    for (;;) {
                        const size_t i = next.fetch_add(1);
                        if (i >= samples) break;
                        results[i] = replay(*medium, ray, birth, mix(mix(seed) ^ ((uint64_t(r) << 32) | i)));
                    }
                }));
            for (auto &worker : workers) worker.get();
            for (unsigned i = 0; i < samples; ++i) {
                const auto &result = results[i];
                output << name << ',' << i << ',';
                if (result.hasCandidate)
                    output << result.t << ',' << result.gradient.x() << ',' << result.gradient.y()
                           << ',' << result.gradient.z();
                else
                    output << ",,,";
                output << ',' << result.status << '\n';
            }
        }
        output.close();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

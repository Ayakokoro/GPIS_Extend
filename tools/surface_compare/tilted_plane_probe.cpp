// Orthographic first-hit measurement. Both methods run their production CPU
// sampleDistance(), including trilinear mean queries and transverse sampling.
#include "io/Scene.hpp"
#include "media/LatticeCubicGpisMedium.hpp"
#include "media/SparseConvolutionNoiseMedium.hpp"
#include "sampling/IndependentPathSampler.hpp"
#include <nlohmann/json.hpp>
#include <openvdb/openvdb.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <fstream>
#include <future>
#include <iostream>
#include <vector>

using namespace Tungsten;
using Json = nlohmann::json;

// The legacy sparse marcher can return t=0 after its interpolation backoff
// reaches 0.01. Recover only those out-of-range hits in the diagnostic.
// Replay the same jitter, seed and sparse field; never resample a failed ray.
static void recoverSparse(const Ray &ray, Medium::MediumState &state, MediumSample &hit,
                          float step, float jitter) {
    auto &noise = static_cast<GPContextSparseConvNoise &>(*state.gpContext).noise;
    UniformSampler rng;
    RayInfo info = state.info;
    info.t = 0;
    const auto field = [&](double t) {
        int id;
        const auto p = Vec3f(Vec3d(ray.pos())+t*Vec3d(ray.dir()));
        return noise.evaluateValue(p,float(t),ray.dir(),info,rng,id);
    };
    double lo = ray.nearT();
    if (!(field(lo)>0)) throw std::runtime_error("Sparse ray starts inside");
    for (double hi=ray.nearT()+step*jitter; hi<ray.farT(); hi+=step) {
        if (field(hi)>=0) { lo=hi; continue; }
        for (int i=0; i<16; ++i) {
            const double mid = (lo+hi)*0.5;
            if (field(mid)>=0) lo=mid; else hi=mid;
        }
        hit.t = float((lo+hi)*0.5);
        hit.aniso = Vec3d(noise.evaluateGradient(ray.pos()+hit.t*ray.dir(),hit.t,ray.dir(),info,rng));
        return;
    }
    throw std::runtime_error("Sparse ray has no bracket");
}

int main(int argc, char **argv) try {
    if (argc != 3) throw std::runtime_error("Usage: tilted_plane_probe run.json pixels.bin");
    std::ifstream file(argv[1]);
    const Json spec = Json::parse(file);
    const int w = spec.at("width"), h = spec.at("height"), spp = spec.at("spp");
    const int threads = spec.at("threads");
    const uint32 seed = spec.at("seed");
    const bool randomPhase = spec.at("random_phase");
    if (w <= 0 || h <= 0 || uint64(w)*h > 16777216 || threads <= 0 || threads > 256 || spp <= 0)
        throw std::runtime_error("Invalid size or sample count");

    const auto path = spec.at("scene").get<std::string>();
    std::ifstream sceneFile(path);
    const Json cfg = Json::parse(sceneFile).at("media").at(0);
    const auto &cov = cfg.at("gaussian_process").at("covariance");
    const double sigma = cov.at("sigma"), ell = cov.at("lengthScale");
    const double spacing = ell*cfg.value("lattice_spacing_in_ell",0.0);
    openvdb::initialize();
    const std::unique_ptr<Scene> scene(Scene::load(Path(path).absolute()));
    if (scene->media().size()!=1) throw std::runtime_error("Expected one plane medium");
    const auto medium = scene->media().front();
    const auto *lattice = dynamic_cast<const LatticeCubicGpisMedium *>(medium.get());
    if ((!lattice && !dynamic_cast<const SparseConvolutionNoiseMedium *>(medium.get())) ||
        (lattice && (!lattice->hasDiffuseMicroMaterial() || !(spacing>0))) ||
        (randomPhase && !lattice))
        throw std::runtime_error("Expected a Lambert lattice or a sparse medium");
    medium->loadResources();
    medium->prepareForRender();

    // mu = (0.5*x + z)/sqrt(1.25). Parallel rays start at z=0.5.
    // The light is the reflection of the view about n0, so the half vector
    // is n0 everywhere. Variations in response have no lighting falloff.
    const Vec3d normal = Vec3d(0.5,0.,1.).normalized();
    const Vec3d light(0.8,0.,0.6);
    const double depthScale = sigma/normal.z(), margin = 8*depthScale;
    if (!(margin>0 && margin<0.25)) throw std::runtime_error("Invalid plane search window");
    using Pixel = std::array<double,8>;
    std::vector<Pixel> pixels(size_t(w)*h);
    const float sparseStep = cfg.value("step_size",0.f);
    std::atomic<uint64> recovered{0};
    std::atomic<int> nextRow{0};
    std::vector<std::future<void>> workers;
    for (int i=0; i<std::min(h,threads); ++i)
        workers.emplace_back(std::async(std::launch::async,[&]() {
            IndependentPathSampler sampler(seed,false), phase(seed ^ 0x517cc1b7u,false);
            for (;;) {
                const int y = nextRow++;
                if (y>=h) break;
                for (int x=0; x<w; ++x) {
                    const uint32 id = uint32(y*w+x);
                    const float px = float((x+0.5)/w-0.5), py = float((0.5*h-y-0.5)/w);
                    const double t0 = 0.5+0.5*px;
                    if (lattice && std::abs(lattice->meanValue(Vec3d(px,py,-0.5*px)))>1.e-6)
                        throw std::runtime_error("VDB does not match the tilted plane");
                    auto &p = pixels[id];
                    for (int s=0; s<spp; ++s) {
                        sampler.startPath(id,s);
                        phase.startPath(id,s);
                        // Shift the unconditioned flight origin, not the mean, direction
                        // or world-space search window. Undo the shift in the depth.
                        const float z = float(0.5+(randomPhase ? spacing*phase.next1D() : 0.));
                        const double center = t0+(double(z)-0.5);
                        const Ray ray(Vec3f(px,py,z),Vec3f(0.f,0.f,-1.f),
                                      float(center-margin),float(center+margin));
                        Medium::MediumState state{};
                        state.reset();
                        state.info = {Vec4u(uint32(x),uint32(y),uint32(s),0u),seed,0.f};
                        MediumSample hit{};
                        const bool ok = medium->sampleDistance(sampler,ray,state,hit);
                        if (!lattice && state.gpContext && !hit.exited && hit.t==0) {
                            sampler.startPath(id,s);
                            recoverSparse(ray,state,hit,std::min(sparseStep,(ray.farT()-ray.nearT())/8.f),sampler.next1D());
                            ++recovered;
                        } else if (!ok) {
                            throw std::runtime_error("sampleDistance failed");
                        }
                        if (hit.exited ||
                            !(hit.t>=ray.nearT() && hit.t<ray.farT()) ||
                            !(hit.aniso.z()>0 && std::isfinite(hit.aniso.lengthSq())))
                            throw std::runtime_error("Invalid first hit at pixel "+std::to_string(id)+
                                                     ", sample "+std::to_string(s));
                        const auto n = hit.aniso.normalized();
                        const double u = (double(hit.t)-center)/depthScale;
                        const double a = std::clamp(n.dot(normal),0.,1.);
                        p[0] += u;
                        p[1] += u*u;
                        p[2] += n.x();
                        p[3] += n.y();
                        p[4] += n.z();
                        p[5] += std::max(0.,n.dot(light));
                        p[6] += std::pow(a,128);
                        p[7] += 1.-a;
                    }
                    for (auto &v : p) v/=spp;
                }
            }
        }));
    for (auto &f : workers) f.get();
    medium->teardownAfterRender();
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[2],std::ios::binary);
    out.write(reinterpret_cast<const char *>(pixels.data()),pixels.size()*sizeof(Pixel));
    out.close();
    std::cout << Json{{"hits",uint64(w)*h*spp},{"sparse_zero_replays",recovered.load()}}.dump() << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

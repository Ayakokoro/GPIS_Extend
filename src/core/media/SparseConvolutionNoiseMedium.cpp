#include "SparseConvolutionNoiseMedium.hpp"
#include "GpRayBatchBackend.hpp"
#include "GpisSdfCubicRay.hpp"
#include "GpisSdfGrid.hpp"
#if OPENVDB_AVAILABLE
#include "LatticeNonstationaryParameters.hpp"
#endif
#include "WeightSpaceGaussianProcessMedium.hpp"

#include <cfloat>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <optional>

#include "sampling/PathSampleGenerator.hpp"
#include "sampling/UniformPathSampler.hpp"

#include "math/GaussianProcess.hpp"
#include "math/TangentFrame.hpp"
#include "math/Ray.hpp"
#include "grids/VdbGrid.hpp"

#include "io/JsonObject.hpp"
#include "io/Scene.hpp"

namespace Tungsten {
#if OPENVDB_AVAILABLE
    struct SparseConvBand {
        GpisSdfGrid mean;
        LatticeBandIndex index;

        // The mean and variance channels can have different transforms and
        // clamps. Bound the raw trilinear samples on the variance grid before
        // applying its discontinuous surface/volume amplitude mapping.
        void buildVarying(const GridNonstationaryCovariance &cov, int leaf, double width) {
            const auto *grid = dynamic_cast<const VdbGrid *>(cov.varianceGrid());
            VdbGrid::DenseDensity raw;
            if (!grid || !grid->exportLinearDensity(raw))
                throw std::invalid_argument("sparse_conv_noise pruning requires a linear VDB variance grid");
            using V = Eigen::Vector3d;
            Eigen::Matrix3d transform;
            V offset;
            for (int i=0; i<3; ++i) {
                offset[i] = raw.worldToIndex(i,3);
                for (int j=0; j<3; ++j)
                    transform(i,j) = raw.worldToIndex(i,j);
            }
            if (!transform.allFinite() || !offset.allFinite())
                throw std::invalid_argument("sparse_conv_noise pruning requires a finite variance transform");
            auto bound = [&](float lo, float hi) {
                const float pad = 16*FLT_EPSILON*std::max(std::abs(lo),std::abs(hi));
                return cov.sparseConvAmplitudeBound(lo-pad, hi+pad);
            };
            float minimum = FLT_MAX, maximum = -FLT_MAX;
            for (float value : raw.values) {
                if (!std::isfinite(value))
                    throw std::invalid_argument("non-finite sparse_conv_noise variance grid");
                minimum = std::min(minimum,value);
                maximum = std::max(maximum,value);
            }
            const double global = bound(minimum,maximum);
            index.build(mean,global,leaf,[&](const V &lo,const V &hi) {
                const V center = transform*(0.5*(lo+hi))+offset;
                const V half = transform.cwiseAbs()*(0.5*(hi-lo));
                // The renderer transforms positions in float before sampling.
                const V pad = 16*FLT_EPSILON*(transform.cwiseAbs()*lo.cwiseAbs().cwiseMax(hi.cwiseAbs())
                                             +offset.cwiseAbs()+V::Ones());
                if (!center.allFinite() || !half.allFinite() || !pad.allFinite()) return global;
                int a[3], b[3];
                for (int k=0; k<3; ++k) {
                    const double low=raw.clampMin[k], high=raw.clampMax[k];
                    a[k]=int(std::floor(std::clamp(center[k]-half[k]-pad[k],low,high)))-raw.origin[k];
                    b[k]=int(std::ceil(std::clamp(center[k]+half[k]+pad[k],low,high)))-raw.origin[k];
                }
                float lower=FLT_MAX,upper=-FLT_MAX;
                for (int z=a[2]; z<=b[2]; ++z) for (int y=a[1]; y<=b[1]; ++y) {
                    const auto *row=raw.values.data()+(size_t(z)*raw.dimensions.y()+y)*raw.dimensions.x();
                    for (int x=a[0]; x<=b[0]; ++x) {
                        lower=std::min(lower,row[x]);
                        upper=std::max(upper,row[x]);
                    }
                }
                return bound(lower,upper);
            },width);
        }
    };
#endif

    namespace {
    struct GpisCpuProfile {
        bool enabled;
        std::atomic<std::uint64_t> conditioningNs{0}, gradientNs{0}, marchingNs{0};
        std::atomic<std::uint64_t> marchingCalls{0}, steps{0}, skippedSteps{0};
        GpisCpuProfile() {
            const char *flag = std::getenv("TUNGSTEN_GPIS_PROFILE");
            enabled = flag && std::string(flag) == "1";
        }
        ~GpisCpuProfile() {
            if (enabled)
                std::cout << "GPIS CPU profile (sum of worker times): conditioning_ms="
                          << conditioningNs.load()*1e-6 << ", gradient_ms=" << gradientNs.load()*1e-6
                          << ", marching_ms=" << marchingNs.load()*1e-6
                          << ", marching_calls=" << marchingCalls << ", steps=" << steps
                          << ", skipped_steps=" << skippedSteps << '\n';
        }
    };
    GpisCpuProfile &cpuProfile() { static GpisCpuProfile profile; return profile; }
    struct GpisCpuTimer {
        GpisCpuProfile &profile;
        std::atomic<std::uint64_t> &total;
        std::chrono::steady_clock::time_point start;
        const int *steps = nullptr;
        GpisCpuTimer(std::atomic<std::uint64_t> &total, const int *steps = nullptr)
            : profile(cpuProfile()), total(total), steps(steps) {
            if (profile.enabled)
                start = std::chrono::steady_clock::now();
        }
        ~GpisCpuTimer() {
            if (profile.enabled) {
                total += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count();
                if (steps) {
                    ++profile.marchingCalls;
                    profile.steps += *steps;
                }
            }
        }
    };
    }
    SparseConvolutionNoiseMedium::SparseConvolutionNoiseMedium()
            : GaussianProcessMedium(
                    std::make_shared<GaussianProcess>(std::make_shared<SphericalMean>(),
                    std::make_shared<SquaredExponentialCovariance>()),
                    {}, 0.0f, 0.0f, 1.f),
              _rayMarchStepSize(0.01f),
              _rayMarchMinStep(8),
              _globalSeed(0u),
              _impulseDensity(3.0f),
              _useSingleRealization(false),
              _isotropicSpace3DSampling(false),
              _1DSampling(false),
              _1DsamplingScheme(SparseConv1DSamplingScheme::UNI),
              _correlationXY(false),
              _surfVolPhaseSeparate(false),
              _surfVolPhaseAmpThresh(0.0)
    {
    }

    SparseConv1DSamplingScheme SparseConvolutionNoiseMedium::stringToSamplingScheme1D(const std::string& name)
    {
        if (name == "uni" || name == "UNI")
            return SparseConv1DSamplingScheme::UNI;
        else if (name == "nee" || name == "NEE")
            return SparseConv1DSamplingScheme::NEE;
        else if (name == "mis" || name == "MIS")
            return SparseConv1DSamplingScheme::MIS;
        FAIL("Invalid sparse conv sampling scheme: '%s'", name);
    }

    std::string SparseConvolutionNoiseMedium::samplingScheme1DToString(SparseConv1DSamplingScheme val)
    {
        switch (val) {
            default:
            case SparseConv1DSamplingScheme::UNI:  return "uni";
            case SparseConv1DSamplingScheme::NEE:  return "nee";
            case SparseConv1DSamplingScheme::MIS:  return "mis";
        }
    }

    void SparseConvolutionNoiseMedium::fromJson(JsonPtr value, const Scene& scene)
    {
        GaussianProcessMedium::fromJson(value, scene);
        value.getField("step_size", _rayMarchStepSize);
        value.getField("min_step", _rayMarchMinStep);
        value.getField("seed", _globalSeed);
        value.getField("impulse_density", _impulseDensity);
        value.getField("single_realization", _useSingleRealization);
        value.getField("isotropic_3D_sampling", _isotropicSpace3DSampling);
        value.getField("1D_sampling", _1DSampling);
        std::string scheme1DString = "uni";
        value.getField("1D_sampling_scheme", scheme1DString);
        _1DsamplingScheme = stringToSamplingScheme1D(scheme1DString);
        value.getField("1D_gradient_correlationXY", _correlationXY);
        value.getField("surf_vol_phase_separate", _surfVolPhaseSeparate);
        value.getField("surf_vol_phase_amp_thresh", _surfVolPhaseAmpThresh);
        value.getField("geometry_pruning", _geometryPruning);
        std::string mode = "three_sigma";
        value.getField("geometry_pruning_mode", mode);
        value.getField("lattice_leaf_size", _leafSize);
        value.getField("lattice_band_sigma", _bandSigma);
        if (_geometryPruning) {
            if (mode != "three_sigma")
                value.parseError("sparse_conv_noise supports only three_sigma geometry pruning");
            if (_leafSize!=1 && _leafSize!=2 && _leafSize!=4 && _leafSize!=8)
                value.parseError("lattice_leaf_size must be 1, 2, 4 or 8");
            if (!std::isfinite(_bandSigma) || _bandSigma<=0)
                value.parseError("lattice_band_sigma must be finite and positive");
            if (!std::isfinite(_rayMarchStepSize) || _rayMarchStepSize<=0 || !_rayMarchMinStep)
                value.parseError("sparse_conv_noise pruning requires positive step_size and min_step");
        }
    }

    rapidjson::Value SparseConvolutionNoiseMedium::toJson(Allocator& allocator) const
    {
        return JsonObject{ GaussianProcessMedium::toJson(allocator), allocator,
                           "type", "sparse_conv_noise",
                           "step_size", _rayMarchStepSize,
                           "min_step", _rayMarchMinStep,
                           "seed", _globalSeed,
                           "impulse_density", _impulseDensity,
                           "single_realization", _useSingleRealization,
                           "isotropic_3D_sampling", _isotropicSpace3DSampling,
                           "1D_sampling", _1DSampling,
                           "1D_sampling_scheme", samplingScheme1DToString(_1DsamplingScheme),
                           "1D_gradient_correlationXY", _correlationXY,
                           "surf_vol_phase_separate", _surfVolPhaseSeparate,
                           "surf_vol_phase_amp_thresh", _surfVolPhaseAmpThresh,
                           "geometry_pruning", _geometryPruning,
                           "geometry_pruning_mode", "three_sigma",
                           "lattice_leaf_size", _leafSize,
                           "lattice_band_sigma", _bandSigma,
        };
    }

    void SparseConvolutionNoiseMedium::prepareForRender() {
        GaussianProcessMedium::prepareForRender();
        _band.reset();
        if (!_geometryPruning) return;
#if OPENVDB_AVAILABLE
        auto gp = std::dynamic_pointer_cast<GaussianProcess>(_gp);
        if (_intersectMethod!=GPIntersectMethod::GPDiscrete || !gp || gp->_mean_additional ||
            !gp->_globalCondPs.empty() || gp->_embedCov)
            throw std::invalid_argument("sparse_conv_noise pruning requires one standard GP with gp_discrete");
        auto mean = std::dynamic_pointer_cast<TabulatedMean>(gp->_mean);
        auto grid = mean ? std::dynamic_pointer_cast<VdbGrid>(mean->grid()) : nullptr;
        if (!grid || mean->isVolume())
            throw std::invalid_argument("sparse_conv_noise pruning requires a linear VDB mean");
        auto band = std::make_shared<SparseConvBand>();
        band->mean.initialize(*mean,*grid);
        band->mean.buildMacrocells(8,true);
        if (const auto *cov=dynamic_cast<const GridNonstationaryCovariance *>(gp->_cov.get())) {
            band->buildVarying(*cov,_leafSize,_bandSigma);
        } else if (const auto *proc=dynamic_cast<const ProceduralNonstationaryCovariance *>(gp->_cov.get())) {
            const LatticeNonstationaryParameters parameters(*proc);
            LatticeBandIndex::Amplitude maximum;
            if (parameters.maxSigmaGradient>0) {
                maximum=[&parameters](const Eigen::Vector3d &lo,const Eigen::Vector3d &hi) {
                    // Sparse convolution evaluates the ramp at float world positions.
                    return parameters.sigmaInBox(lo.cast<float>().cast<double>(),
                                                 hi.cast<float>().cast<double>());
                };
            }
            band->index.build(band->mean,parameters.maxSigma,_leafSize,maximum,_bandSigma);
        } else if (const auto *se=dynamic_cast<const SquaredExponentialCovariance *>(gp->_cov.get())) {
            band->index.build(band->mean,se->sparseConvNoiseAmplitude(),_leafSize,{},_bandSigma);
        } else {
            throw std::invalid_argument("sparse_conv_noise pruning requires grid_nonstationary, proc_nonstationary or squared_exponential");
        }
        // skipBand only reads the grid layout and macrocells. Actual field
        // samples still use the original VDB, so drop the dense build copy.
        std::vector<float>().swap(band->mean.data.values);
        _band=std::move(band);
#else
        throw std::invalid_argument("sparse_conv_noise pruning requires OpenVDB");
#endif
    }

    bool SparseConvolutionNoiseMedium::sampleGradient(PathSampleGenerator& sampler, const Ray& ray,
                                                      const Vec3d& isect_p, const float& isect_t, MediumState& state, Vec3d& grad) const {
        GpisCpuTimer timer(cpuProfile().gradientNs);
        auto gp = _gp->get_gaussian_process();
        UniformSampler uniformSampler;
        GPContextSparseConvNoise& ctxt = *(GPContextSparseConvNoise*)state.gpContext.get();
        grad = Vec3d(ctxt.noise.evaluateGradient(Vec3f(isect_p), isect_t, ray.dir(), state.info, uniformSampler));
        return true;
    }

    bool SparseConvolutionNoiseMedium::se1DGpuBatchConfig(Se1DGpBatchConfig &config) const {
#if OPENVDB_AVAILABLE
        if (_geometryPruning || _intersectMethod != GPIntersectMethod::GPDiscrete ||
            _ctxt != GPCorrelationContext::RenewalPlus || !_1DSampling ||
            _1DsamplingScheme != SparseConv1DSamplingScheme::UNI ||
            _correlationXY || _useSingleRealization || _surfVolPhaseSeparate ||
            _rayMarchMinStep == 0)
            return false;

        auto gp = std::dynamic_pointer_cast<GaussianProcess>(_gp);
        if (!gp || gp->_mean_additional || !gp->_globalCondPs.empty())
            return false;
        auto covariance = std::dynamic_pointer_cast<SquaredExponentialCovariance>(gp->_cov);
        auto mean = std::dynamic_pointer_cast<TabulatedMean>(gp->_mean);
        if (!covariance || !covariance->isIsotropic() || !mean || mean->isVolume())
            return false;
        auto grid = std::dynamic_pointer_cast<VdbGrid>(mean->grid());
        if (!grid)
            return false;

        config.meanGrid = std::move(grid);
        config.meanOffset = mean->offset();
        config.meanScale = mean->scale();
        config.lengthScale = covariance->lengthScale();
        config.amplitude = covariance->sparseConvNoiseAmplitude();
        config.kernelRadius = covariance->splattingKernelRadius(true, 1.0f);
        config.impulseDensity = _impulseDensity;
        config.maxStepSize = _rayMarchStepSize;
        config.minSteps = _rayMarchMinStep;
        return std::isfinite(config.lengthScale) && config.lengthScale > 0.0f &&
               std::isfinite(config.amplitude) && std::isfinite(config.kernelRadius) &&
               config.kernelRadius > 0.0f && std::isfinite(config.impulseDensity) &&
               config.impulseDensity > 0.0f && config.impulseDensity <= 64.0f &&
               std::isfinite(config.maxStepSize) && config.maxStepSize > 0.0f;
#else
        (void)config;
        return false;
#endif
    }

    bool SparseConvolutionNoiseMedium::intersectGP(PathSampleGenerator &sampler,
        const Ray &ray, MediumState &state, double &t, bool) const
    {
        PreparedGpisSegment prepared;
        prepareGpisSegment(sampler, ray, state, prepared);
        GpRaySegmentReply reply;
        if (state.gpRayBatchBackend)
            reply.valid = state.gpRayBatchBackend->trace(prepared.request, reply.result);
        return finishGpisSegment(ray, state, prepared, reply, t);
    }

    void SparseConvolutionNoiseMedium::prepareGpisSegment(PathSampleGenerator &sampler,
        const Ray &ray, MediumState &state, PreparedGpisSegment &prepared) const
    {
        GpisCpuTimer timer(cpuProfile().conditioningNs);
        auto gp = _gp->get_gaussian_process();
        SparseConvolutionNoiseRealization noise(gp, _ctxt, _globalSeed, _impulseDensity, _useSingleRealization, _isotropicSpace3DSampling, _1DSampling, _1DsamplingScheme, _correlationXY, _surfVolPhaseSeparate, _surfVolPhaseAmpThresh);

        prepared.uniformSampler = UniformSampler();
        auto &uniformSampler = prepared.uniformSampler;
        auto p = vec_conv<Vec3d>(ray.pos());

        if (!state.firstScatter) {
            double targetVal = state.lastVal;
            Vec3d targetGrad = state.lastAniso;
            // Perform conditioning at the start of the secondary ray
            // Supported memory models: Renewal, Renewal+
            noise.conditioning(Vec3f(p), ray.dir(), targetVal, Vec3f(targetGrad), state.info, uniformSampler);
        }

        prepared.context = std::make_shared<GPContextSparseConvNoise>();
        prepared.context->noise = noise;
        prepared.context->conditionedBirth = !state.firstScatter;
        if (!state.firstScatter) {
            prepared.context->birthValue = state.lastVal;
            // conditioning() consumes floats, including after a hybrid hit.
            prepared.context->birthGradient = Vec3d(Vec3f(state.lastAniso));
        }
        prepared.context->birthRayInfo = state.info;
        auto &request = prepared.request;
        request.purpose = GpRaySegmentRequest::Purpose::Path;
        request.medium = this;
        request.origin = ray.pos();
        request.direction = ray.dir();
        request.nearT = ray.nearT();
        request.farT = ray.farT();
        request.jitter = sampler.next1D();
        request.noiseSeed = _globalSeed + MathUtil::xxhash32(state.info.pixelSampleSegment) +
                            MathUtil::xxhash32(state.info.sceneSeed);
        request.normalSeed = MathUtil::xxhash32(state.info.pixelSampleSegment) +
                             MathUtil::xxhash32(state.info.sceneSeed) + 1u;
        request.firstScatter = state.firstScatter;
        request.previousValue = state.firstScatter ? 0.0f : state.lastVal;
        request.previousGradient = state.firstScatter ? Vec3f(0.0f) : Vec3f(state.lastAniso);
        if (state.distanceDiagnostic && state.distanceDiagnostic->collectFlight) {
            using J = nlohmann::json;
            auto vector = [](const auto &v) { return J::array({v.x(),v.y(),v.z()}); };
            double value = prepared.context->birthValue;
            Vec3d gradient = prepared.context->birthGradient;
            if (!prepared.context->conditionedBirth) {
                // Observe a copy of the same realization: never touch the
                // transport RNG or the live realization's mutable cache.
                auto observation = prepared.context->noise;
                UniformSampler diagnosticSampler;
                int id;
                value = observation.evaluateValue(ray.pos(),0,ray.dir(),state.info,diagnosticSampler,id);
                gradient = Vec3d(observation.evaluateGradient(ray.pos(),0,ray.dir(),state.info,diagnosticSampler));
            }
            state.distanceDiagnostic->flight = {
                {"model","sparse_conv_noise"},{"birth_position",vector(ray.pos())},
                {"birth_value",value},{"birth_gradient",vector(gradient)},
                {"conditioned_birth",prepared.context->conditionedBirth},
                {"origin",vector(ray.pos())},{"direction",vector(ray.dir())},
                {"age_at_origin",0.0},{"near_t",ray.nearT()},{"max_distance",ray.farT()}};
        }
    }

    bool SparseConvolutionNoiseMedium::finishGpisSegment(const Ray &ray, MediumState &state,
        PreparedGpisSegment &prepared, const GpRaySegmentReply &reply, double &t) const
    {
        auto gp = _gp->get_gaussian_process();
        auto &noise = prepared.context->noise;
        auto p = vec_conv<Vec3d>(ray.pos());
        auto rd = vec_conv<Vec3d>(ray.dir());
        if (reply.valid) {
            const auto &result = reply.result;
            t = result.t;
            state.gpContext = prepared.context;
            if (result.hit) {
                state.lastGPId = static_cast<int>(gp->mean_weight_space(
                    Vec3d(p + t * rd), Derivative::None)[1]);
                state.sparseConv1DSamplingScheme = noise.samplingScheme(Vec3f(p + t * rd));
                state.lastVal = 0.0f;
            } else {
                state.sparseConv1DSamplingScheme = SparseConv1DSamplingScheme::UNI;
                state.lastVal = result.value;
            }
            return result.hit;
        }
        int step = 0;
        GpisCpuTimer timer(cpuProfile().marchingNs, &step);
        float step_size = (ray.farT() - ray.nearT()) / float(_rayMarchMinStep);
        if (_rayMarchStepSize < step_size)
            step_size = _rayMarchStepSize;
        int GPId;
        auto &uniformSampler = prepared.uniformSampler;
        t = ray.nearT();
        double f0 = noise.evaluateValue(Vec3f(p + t * rd), t, ray.dir(), state.info, uniformSampler, GPId);
        int sign0 = f0 < 0 ? -1 : 1;
        double pf = f0;
        t = ray.nearT() + step_size * prepared.request.jitter;
#if OPENVDB_AVAILABLE
        std::optional<GpisSdfCubicRay> geometry;
        if (_band)
            geometry.emplace(_band->mean, to_eigen3d(p), to_eigen3d(rd));
        double replayUntil = t;
#endif
        // Perform ray marching (with equal step size) to find the first zero-crossing
        while (t < ray.farT()) {
#if OPENVDB_AVAILABLE
            // The first jittered sample sets the sign on continued rays.
            // Skip only same-sign runs, including on shadow and conditioned rays.
            if (geometry && step > 0 && t >= replayUntil) {
                double next = t, last = t;
                int count = 0;
                while (next < ray.farT()) {
                    const double end = geometry->skipBand(next,ray.farT(),_band->index,sign0 < 0);
                    if (!(end > next)) break;
                    // Match the unpruned sequence of additions exactly.
                    do {
                        last = next;
                        next += step_size;
                        ++count;
                        if (!(next > last))
                            throw std::runtime_error("sparse_conv_noise ray step does not advance");
                    } while (next < end);
                }
                if (count > 1) {
                    // Always use an actual field value for the left root bracket.
                    const double previous = noise.evaluateValue(Vec3f(p + last * rd), last,
                            ray.dir(), state.info, uniformSampler, GPId);
                    if ((previous < 0) == (sign0 < 0)) {
                        pf = previous;
                        t = next;
                        ++step;
                        if (timer.profile.enabled) timer.profile.skippedSteps += count-1;
                        continue;
                    }
                    // A tail event reached the exit. Replay the entire run.
                    replayUntil = next;
                }
            }
#endif
            step ++;
            auto p_c = p + t * rd;
            double f_c = noise.evaluateValue(Vec3f(p_c), t, ray.dir(), state.info, uniformSampler, GPId);
            int signc = f_c < 0 ? -1 : 1;

            if (!state.firstScatter && step == 1) {
                sign0 = signc;
            }
            else if (signc != sign0) {
                // Estimate the exact intersect location
                double intp_factor = pf / (pf - f_c);
                double t_test, t_test_prev;
                int sign_test;
                t_test_prev = lerp(t - step_size, t, intp_factor);
                do {
                    t_test = lerp(t - step_size, t, intp_factor); // intp_factor changes in each loop
                    double f_test = noise.evaluateValue(Vec3f(p + t_test * rd), t_test, ray.dir(), state.info, uniformSampler, GPId);
                    sign_test = f_test < 0 ? -1 : 1;
                    if (sign_test == sign0) {
                        break;
                    }
                    intp_factor *= 0.9;
                    if (intp_factor <= 0.01) {
                        t_test_prev = t_test = 0;
                        break;
                    }
                    t_test_prev = t_test;
                } while(true);

                t = t_test_prev;
                state.lastGPId = GPId;
                state.sparseConv1DSamplingScheme = noise.samplingScheme(Vec3f(p + t * rd));
                state.gpContext = prepared.context;
                state.lastVal = 0.0;
                return true;
            }

            pf = f_c;
            t += step_size;
        }

        t = ray.farT();
        state.sparseConv1DSamplingScheme = SparseConv1DSamplingScheme::UNI;
        state.gpContext = prepared.context;
        state.lastVal = noise.evaluateValue(Vec3f(p + t * rd), t, ray.dir(), state.info, uniformSampler, GPId);
        return false;
    }
}

#include "ClassicGlobalMedium.hpp"
#include "bsdfs/Fresnel.hpp"
#include "math/GPFunctions.hpp"
#include "GpisSdfGrid.hpp"
#if OPENVDB_AVAILABLE
#include "GpisSdfCubicRay.hpp"
#include "math/ClassicGlobalGridKernel.hpp"
#include "math/conditional/transport/MajorantOpticalDepth.h"
#endif
#include "io/JsonObject.hpp"
#include "io/Scene.hpp"
#include "phasefunctions/ObservedNormalScattering.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace Tungsten {

// The pointwise cutoff defines the transport approximation. The optional
// octree only rejects segments whose entire interpolant fails that test.
struct ClassicTracking {
    enum class Band { None, Exterior, TwoSided };
    Band mode=Band::None;
    bool octree=false;
    int leaf=1;
    double width=3.0;
    double sigmaFloor=0.0;
#if OPENVDB_AVAILABLE
    std::unique_ptr<ClassicGlobal::GridKernel> grid;
    LatticeBandIndex band;
#endif

    bool outside(double u) const {
        return mode!=Band::None && (u>width || (mode==Band::TwoSided && u < -width));
    }
    double cutoff() const {
        return mode==Band::None ? 0.0 : mode==Band::Exterior ? width : -width;
    }
    void parse(JsonPtr value) {
        value.getField("tracking_octree",octree);
        value.getField("tracking_leaf_size",leaf);
        value.getField("tracking_band_sigma",width);
        value.getField("grid_sigma_floor",sigmaFloor);
        std::string name=octree ? "exterior" : "none";
        value.getField("tracking_band_mode",name);
        if (name=="exterior") mode=Band::Exterior;
        else if (name=="two_sided") mode=Band::TwoSided;
        else if (name=="none") mode=Band::None;
        else value.parseError("classic_global: tracking_band_mode must be none, exterior or two_sided");
        if (octree && mode==Band::None)
            value.parseError("classic_global: tracking_octree requires an exterior or two_sided band");
        if (leaf!=1 && leaf!=2 && leaf!=4 && leaf!=8)
            value.parseError("classic_global: tracking_leaf_size must be 1, 2, 4 or 8");
        if (!(width>0.0) || !std::isfinite(width))
            value.parseError("classic_global: tracking_band_sigma must be finite and positive");
        if (!(sigmaFloor>=0.0) || !std::isfinite(sigmaFloor))
            value.parseError("classic_global: grid_sigma_floor must be finite and nonnegative");
    }
    void save(JsonObject &result) const {
        if (octree) result.add("tracking_octree",true);
        if (mode!=Band::None)
            result.add("tracking_band_mode",std::string(mode==Band::Exterior?"exterior":"two_sided"));
        if (width!=3.0) result.add("tracking_band_sigma",width);
        if (leaf!=1) result.add("tracking_leaf_size",leaf);
        if (sigmaFloor!=0.0) result.add("grid_sigma_floor",sigmaFloor);
    }
};
namespace {
Eigen::Vector3d eigen(const Vec3d &v) { return Eigen::Vector3d(v.x(), v.y(), v.z()); }
Vec3d vec(const Eigen::Vector3d &v) { return Vec3d(v.x(), v.y(), v.z()); }

class ClassicGlobalPhase final : public PhaseFunction {
    const ClassicGlobalMedium &_medium;
public:
    explicit ClassicGlobalPhase(const ClassicGlobalMedium &medium) : _medium(medium) {}
    float pdf(const Vec3f &wi, const Vec3f &wo, const MediumSample &s) const override
    {
        if(_medium.hasDiffuseMicroMaterial()) return observedCosinePdf(wo,s);
        return float(_medium.phasePdf(Vec3d(s.p),
                       eigen(Vec3d(wi)).normalized(), eigen(Vec3d(wo)).normalized()));
    }
    Vec3f eval(const Vec3f &wi, const Vec3f &wo, const MediumSample &s) const override
    {
        if(_medium.hasDiffuseMicroMaterial()) return _medium.reflectance(1)*pdf(wi,wo,s);
        const Eigen::Vector3d a = eigen(Vec3d(wi)).normalized();
        const Eigen::Vector3d b = eigen(Vec3d(wo)).normalized();
        if ((b - a).squaredNorm() == 0.0) return Vec3f(0.0f);
        return _medium.reflectance(std::abs(a.dot((b - a).normalized())))*pdf(wi, wo, s);
    }
    bool sample(PathSampleGenerator &sampler, const Vec3f &wi,
                const MediumSample &s, PhaseSample &result) const override
    {
        if(_medium.hasDiffuseMicroMaterial()) {
            result.w=sampleObservedCosine(sampler,s);
            result.pdf=pdf(wi,result.w,s);
            result.weight=_medium.reflectance(1);
            return result.pdf>0;
        }
        const Eigen::Vector3d w = eigen(Vec3d(wi)).normalized();
        const Eigen::Vector3d n = _medium.sampleVisibleNormal(Vec3d(s.p), w, sampler);
        result.w = Vec3f(vec(w - 2.0*w.dot(n)*n)).normalized();
        result.pdf = pdf(wi, result.w, s);
        result.weight = _medium.reflectance(std::abs(w.dot(n)));
        return result.pdf > 0.0f && std::isfinite(result.pdf);
    }
};
}

ClassicGlobalMedium::ClassicGlobalMedium()
    : _classicTracking(std::make_unique<ClassicTracking>()), _materialType("conductor"), _mirrorAlbedo(1.0),
      _eta(0.2, 0.9, 1.1), _k(3.9, 2.5, 2.2), _forceUnitFresnel(false),
      _sigma(0.0), _lipschitz(0.0), _gradientBound(0.0), _trackingStep(0.0),
      _configuredLipschitz(-1.0), _configuredGradientBound(-1.0)
{
    _phaseFunction = std::make_shared<ClassicGlobalPhase>(*this);
}
ClassicGlobalMedium::~ClassicGlobalMedium() = default;

void ClassicGlobalMedium::fromJson(JsonPtr value, const Scene &scene)
{
    JsonSerializable::fromJson(value, scene);
    std::string mediumType="classic_global";
    value.getField("type",mediumType);
    std::string gradientMode="analytic";
    if (value.getField("sdf_gradient_mode",gradientMode)) {
        if (mediumType!="classic_global" && mediumType!="lattice_cubic_gpis")
            value.parseError("sdf_gradient_mode is supported by classic_global and lattice_cubic_gpis");
        if (gradientMode!="analytic" && gradientMode!="forward_difference")
            value.parseError("sdf_gradient_mode must be analytic or forward_difference");
    }
    _sdfForwardDifference=gradientMode=="forward_difference";
    std::string kernelGradientMode="full";
    if (value.getField("kernel_gradient_mode",kernelGradientMode)) {
        if (mediumType!="classic_global" && mediumType!="lattice_cubic_gpis")
            value.parseError("kernel_gradient_mode is supported by classic_global and lattice_cubic_gpis");
        if (kernelGradientMode!="full" && kernelGradientMode!="frozen")
            value.parseError("kernel_gradient_mode must be full or frozen");
    }
    _freezeKernelGradient=kernelGradientMode=="frozen";
    // These settings would silently change the intended classic_global law.
    if (mediumType!="lattice_cubic_gpis" && value["phase_function"])
        value.parseError("classic_global does not use 'phase_function', use material and gaussian_process");
    for (const char *key : {"transmittance", "density", "density_grid",
                            "majorant_grid", "sigma_a", "sigma_s"})
        if (value[key]) value.parseError(std::string("classic_global does not use '") + key + "'; use material and gaussian_process");
    const auto gp = value.getRequiredMember("gaussian_process");
    std::string type = "standard";
    gp.getField("type", type);
    bool embedded = false;
    gp.getField("embed_cov", embedded);
    if (type != "standard" || embedded || gp["conditioning_data"])
        gp.parseError("classic_global requires an unconditioned standard GP in world coordinates");
    const auto mean = gp.getRequiredMember("mean");
    if (auto grid = mean["grid"]) {
        bool requestSdf = false;
        grid.getField("request_sdf", requestSdf);
        std::string integration;
        grid.getField("integration_method", integration);
        if (requestSdf || integration == "residual_ratio")
            grid.parseError("classic_global reads an existing SDF; set request_sdf=false and integration_method=raymarching (no auxiliary grid baking)");
    }
    _mean = scene.fetchMeanFunction(mean);
    const auto covariance = gp.getRequiredMember("covariance");
    _covariance = scene.fetchCovarianceFunction(covariance);
    // Other GP media share the parameter parser but implement their own tracking.
    _classicTracking=std::make_unique<ClassicTracking>();
    if (mediumType=="classic_global") {
        _classicTracking->parse(value);
        if (dynamic_cast<const GridNonstationaryCovariance *>(_covariance.get())) {
            if ((!covariance["grid"] && !covariance["variance"]) || covariance["aniso"] || covariance["ansio"])
                covariance.parseError("classic_global requires isotropic grid_nonstationary with a variance grid");
        } else if (value["grid_sigma_floor"])
            value.parseError("classic_global: grid_sigma_floor requires grid_nonstationary");
    }
    if (auto material = value["material"]) {
        material.getField("type", _materialType);
        if (_materialType == "mirror" || _materialType == "lambert" || _materialType == "conductor") {
            material.getField("albedo", _mirrorAlbedo);
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite(_mirrorAlbedo[i]) || _mirrorAlbedo[i] < 0.0 || _mirrorAlbedo[i] > 1.0)
                    material.parseError("classic_global: albedo must be finite and in [0,1]");
        }
        if (_materialType == "conductor") {
            material.getField("eta", _eta);
            material.getField("k", _k);
            material.getField("force_unit_fresnel", _forceUnitFresnel);
        } else if (_materialType != "mirror" && _materialType != "lambert") {
            material.parseError("classic_global material type must be conductor, mirror or lambert");
        }
    }
    value.getField("max_bounces", _maxBounce);
    value.getField("tracking_step", _trackingStep);
    if (value.getField("sdf_lipschitz", _configuredLipschitz) &&
        (!std::isfinite(_configuredLipschitz) || _configuredLipschitz < 0.0))
        value.parseError("sdf_lipschitz must be finite and nonnegative");
    if (value.getField("gradient_bound", _configuredGradientBound) &&
        (!std::isfinite(_configuredGradientBound) || _configuredGradientBound < 0.0))
        value.parseError("gradient_bound must be finite and nonnegative");
    if (!std::isfinite(_trackingStep) || _trackingStep < 0.0 || _maxBounce < 0)
        value.parseError("classic_global: invalid tracking_step/max_bounces");
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(_eta[i]) || !std::isfinite(_k[i]) || _eta[i] <= 0.0 || _k[i] < 0.0)
            value.parseError("classic_global: eta must be positive and k nonnegative");
}

rapidjson::Value ClassicGlobalMedium::toJson(Allocator &allocator) const
{
    JsonObject material{allocator, "type", _materialType};
    if (_materialType != "conductor" || _mirrorAlbedo!=Vec3d(1.0))
        material.add("albedo", _mirrorAlbedo);
    if (_materialType == "conductor")
        material.add("eta", _eta, "k", _k, "force_unit_fresnel", _forceUnitFresnel);
    JsonObject result{JsonSerializable::toJson(allocator), allocator,
        "type", "classic_global",
        "gaussian_process", JsonObject{allocator, "type", "standard", "mean", *_mean, "covariance", *_covariance},
        "material", rapidjson::Value(material),
        "tracking_step", _trackingStep, "max_bounces", _maxBounce};
    _classicTracking->save(result);
    if (_sdfForwardDifference) result.add("sdf_gradient_mode",std::string("forward_difference"));
    if (_freezeKernelGradient) result.add("kernel_gradient_mode",std::string("frozen"));
    if (_configuredLipschitz >= 0.0) result.add("sdf_lipschitz", _configuredLipschitz);
    if (_configuredGradientBound >= 0.0) result.add("gradient_bound", _configuredGradientBound);
    return result;
}

void ClassicGlobalMedium::loadResources()
{
    _mean->loadResources();
    _covariance->loadResources();
}

void ClassicGlobalMedium::prepareForRender()
{
    _nonstationary.reset();
    _ndf.reset();
    auto &tracking=*_classicTracking;
#if OPENVDB_AVAILABLE
    tracking.grid.reset();
    tracking.band=LatticeBandIndex{};
#endif
    const auto *tabulated=dynamic_cast<const GridNonstationaryCovariance *>(_covariance.get());
    if (tabulated) {
        _sigma=0.0; // The grid tracker computes cell-local rates, including vacuum cells.
    } else if (auto procedural = dynamic_cast<ProceduralNonstationaryCovariance *>(_covariance.get())) {
        _nonstationary = std::make_unique<ClassicGlobal::NonstationaryKernel>(*procedural,_freezeKernelGradient);
        _sigma = _nonstationary->minimumSigma();
    } else {
        if (!_covariance->isStationaryKernel())
            throw std::runtime_error("classic_global requires a stationary, proc_nonstationary or grid_nonstationary covariance");
        const Vec3d zero(0.0);
        const double variance = (*_covariance)(Derivative::None, Derivative::None, zero, zero, zero, zero);
        if (!(variance > 0.0) || !std::isfinite(variance))
            throw std::runtime_error("classic_global: field variance must be positive and finite");
        _sigma = std::sqrt(variance);
        Eigen::Matrix3d c;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                Vec3d a(0.0), b(0.0); a[i] = 1.0; b[j] = 1.0;
                c(i, j) = (*_covariance)(Derivative::First, Derivative::First, zero, zero, a, b);
            }
        _ndf = std::make_unique<ClassicGlobal::GaussianNdf>(c);
    }
    prepareMeanForRender();
    if ((tabulated || tracking.octree) && !_sdfGrid)
        throw std::runtime_error("classic_global: grid_nonstationary and tracking_octree require a trilinear OpenVDB SDF");
#if OPENVDB_AVAILABLE
    if (tabulated) {
        tracking.grid=std::make_unique<ClassicGlobal::GridKernel>(*tabulated,*_sdfGrid,tracking.sigmaFloor,_freezeKernelGradient);
        _sigma=tracking.grid->minimumSigma();
    }
    if (tracking.octree) {
        _sdfGrid->buildMacrocells(8,true);
        if (tracking.grid) {
            tracking.band.buildFromCells(*_sdfGrid,tracking.grid->maximumSigma(),tracking.leaf,
                [&tracking](const Vec3i &first,int width) {
                    return tracking.grid->sigmaInCells(first,width);
                },tracking.width);
        } else {
            LatticeBandIndex::Amplitude maximum;
            double sigma=_sigma;
            if (_nonstationary) {
                sigma=_nonstationary->maximumSigma();
                if (_nonstationary->minimumSigma()<sigma)
                    maximum=[this](const Eigen::Vector3d &lo,const Eigen::Vector3d &hi) {
                        return _nonstationary->maximumSigmaInBox(vec(lo),vec(hi));
                    };
            }
            tracking.band.build(*_sdfGrid,sigma,tracking.leaf,maximum,tracking.width);
        }
    }
#endif
}

void ClassicGlobalMedium::prepareMeanForRender()
{
    _sdfGrid.reset();
    double automaticBound = -1.0;
    if (dynamic_cast<HomogeneousMean *>(_mean.get())) automaticBound = 0.0;
    if (dynamic_cast<SphericalMean *>(_mean.get())) automaticBound = 1.0;
    if (dynamic_cast<LinearMean *>(_mean.get())) automaticBound = std::abs(_mean->lipschitz());
    if (auto tabulated = dynamic_cast<TabulatedMean *>(_mean.get())) {
        if (tabulated->isVolume()) throw std::runtime_error("classic_global needs an SDF, not a volume density mean");
#if OPENVDB_AVAILABLE
        if (auto vdb = dynamic_cast<VdbGrid *>(tabulated->grid().get())) {
            _sdfGrid = std::make_unique<GpisSdfGrid>();
            automaticBound = _sdfGrid->initialize(*tabulated, *vdb);
        }
#endif
    }
    if (automaticBound < 0.0 && (_configuredLipschitz < 0.0 || _configuredGradientBound < 0.0))
        throw std::runtime_error("classic_global: this mean needs explicit sdf_lipschitz and gradient_bound in world units");
    if ((_configuredLipschitz >= 0.0 && _configuredLipschitz < automaticBound) ||
        (_configuredGradientBound >= 0.0 && _configuredGradientBound < automaticBound))
        throw std::runtime_error("classic_global: supplied bounds are smaller than the certified SDF bounds");
    _lipschitz = _configuredLipschitz >= 0.0 ? _configuredLipschitz : automaticBound;
    _gradientBound = _configuredGradientBound >= 0.0 ? _configuredGradientBound : automaticBound;
    // Each forward difference is bounded by the Lipschitz constant, but
    // the three components can sample different slopes. The trilinear grid
    // already bounds each world component independently using edge extrema.
    if (_sdfForwardDifference && !_sdfGrid)
        _gradientBound=std::max(_gradientBound,std::sqrt(3.0)*_lipschitz);
    if (!std::isfinite(_lipschitz) || !std::isfinite(_gradientBound))
        throw std::runtime_error("classic_global: non-finite SDF bounds");
}

double ClassicGlobalMedium::meanValue(const Vec3d &p) const
{
    if (!eigen(p).allFinite()) throw std::runtime_error("classic_global: non-finite query position");
    double value;
#if OPENVDB_AVAILABLE
    if (_sdfGrid) value = _sdfGrid->evaluate(p, nullptr); else
#endif
    value = (*_mean)(Derivative::None, p, Vec3d(0.0));
    if (!std::isfinite(value)) throw std::runtime_error("classic_global: non-finite SDF value");
    return value;
}

Vec3d ClassicGlobalMedium::meanGradient(const Vec3d &p) const
{
    if (!eigen(p).allFinite()) throw std::runtime_error("classic_global: non-finite query position");
    Vec3d g;
    if (_sdfForwardDifference) {
        // TabulatedMean::dmean_da uses this world-space stencil. Use the
        // same double-precision, clamped field as the cubic ray traversal.
        constexpr double h=0.001;
#if OPENVDB_AVAILABLE
        if (_sdfGrid) {
            for (int i=0;i<3;++i)
                g[i]=_sdfGrid->valueDifference(eigen(p),h*Eigen::Vector3d::Unit(i))/h;
        } else
#endif
        {
            const double m=meanValue(p);
            for (int i=0;i<3;++i) {
                Vec3d q=p;
                q[i]+=h;
                g[i]=(meanValue(q)-m)/h;
            }
        }
    } else {
#if OPENVDB_AVAILABLE
        if (_sdfGrid) _sdfGrid->evaluate(p, &g); else
#endif
        g = _mean->dmean_da(p);
    }
    if (!eigen(g).allFinite()) throw std::runtime_error("classic_global: undefined SDF gradient");
    if (g.length() > _gradientBound*(1.0 + 1e-5) + 1e-12)
        throw std::runtime_error("classic_global: SDF gradient exceeds gradient_bound");
    return g;
}

double ClassicGlobalMedium::extinction(const Vec3d &p, const Vec3d &travelDirection) const
{
    const Eigen::Vector3d w = eigen(travelDirection).normalized();
    if (!_ndf) {
        const auto s = pointStatistics(p);
        if (s.sigma==0.0 || _classicTracking->outside(s.normalizedMean)) return 0.0;
        return ClassicGlobal::density(s.normalizedMean,1.0)*ClassicGlobal::negativePartMean(
            w.dot(s.gradientMean),std::sqrt(w.dot(s.gradientCovariance*w)));
    }
    const double mean=meanValue(p);
    if (_classicTracking->outside(mean/_sigma)) return 0.0;
    return ClassicGlobal::density(mean, _sigma)*ndf().projectedArea(eigen(meanGradient(p)), w);
}

ClassicGlobal::PointStatistics ClassicGlobalMedium::pointStatistics(const Vec3d &p) const
{
#if OPENVDB_AVAILABLE
    if (_classicTracking->grid) {
        Vec3d g;
        const double m=_sdfGrid->evaluate(p,_sdfForwardDifference ? nullptr : &g);
        if (_sdfForwardDifference) g=meanGradient(p);
        return _classicTracking->grid->statistics(p,m,eigen(g));
    }
#endif
    const double mean = meanValue(p);
    const Eigen::Vector3d gradient = eigen(meanGradient(p));
    if (_nonstationary) return _nonstationary->statistics(p,mean,gradient);
    return {_sigma, mean/_sigma, gradient/_sigma, ndf().covariance()/(_sigma*_sigma)};
}

double ClassicGlobalMedium::phasePdf(const Vec3d &p, const Eigen::Vector3d &wi, const Eigen::Vector3d &wo) const
{
    if (_ndf) return ndf().phasePdf(eigen(meanGradient(p)),wi,wo);
    const auto s = pointStatistics(p);
    if (s.sigma==0.0) return 0.0;
    return ClassicGlobal::GaussianNdf(s.gradientCovariance).phasePdf(s.gradientMean,wi,wo);
}

Eigen::Vector3d ClassicGlobalMedium::sampleVisibleNormal(const Vec3d &p, const Eigen::Vector3d &w,
                                                       PathSampleGenerator &sampler) const
{
    if (_ndf) return ndf().sampleVisibleNormal(eigen(meanGradient(p)),w,sampler);
    const auto s = pointStatistics(p);
    if (s.sigma==0.0) throw std::runtime_error("classic_global: no visible normal in vacuum");
    return ClassicGlobal::GaussianNdf(s.gradientCovariance).sampleVisibleNormal(s.gradientMean,w,sampler);
}

double ClassicGlobalMedium::fieldSigma() const
{
    if (!_ndf) throw std::runtime_error("classic_global: fieldSigma requires a stationary field");
    return _sigma;
}
const ClassicGlobal::GaussianNdf &ClassicGlobalMedium::ndf() const
{
    if (!_ndf) throw std::runtime_error("classic_global: no stationary NDF for this field");
    return *_ndf;
}

double ClassicGlobalMedium::track(PathSampleGenerator &sampler, const Ray &ray,
                                  bool sampleCollision, double &eventT) const
{
    const double nearT = ray.nearT(), farT = ray.farT();
    const Vec3d origin(ray.pos()), direction(ray.dir());
    const double speed = direction.length();
    if (!std::isfinite(nearT) || !std::isfinite(farT) || nearT < 0.0 || farT < 0.0 ||
        !(speed > 0.0) || !std::isfinite(speed))
        throw std::runtime_error("classic_global needs a finite ray segment; enclose the medium in a null boundary");
    eventT = farT;
    // A recovered boundary exit can lie inside the geometry epsilon. It must
    // still update the current medium, but contains no sampleable flight.
    if (farT <= nearT) return 1.0;
#if OPENVDB_AVAILABLE
    if (_classicTracking->grid || (_sdfGrid && _classicTracking->mode!=ClassicTracking::Band::None))
        return trackGrid(sampler,ray,sampleCollision,eventT);
#endif
    const Eigen::Vector3d w = eigen(direction)/speed;
    const double areaBound = _nonstationary ? 0.0 : ClassicGlobal::negativePartMean(-_gradientBound,
                              std::sqrt(w.dot(_ndf->covariance()*w)));
    const double baseStep = _trackingStep > 0.0 ? _trackingStep
        : (_lipschitz > 0.0 ? _sigma/_lipschitz : (farT-nearT)*speed);
    double weight = 1.0;
    for (double begin = nearT; begin < farT;) {
        // Longer empty-space segments remain conservative; no SDF threshold
        // truncates the Gaussian tail. Only efficiency depends on this step.
        const double m0 = meanValue(origin + direction*begin);
        const double length = _lipschitz > 0.0
            ? std::max(baseStep, 0.5*std::max(0.0, m0)/_lipschitz) : (farT-begin)*speed;
        const double end = std::min(farT, begin + length/speed);
        if (!(end > begin)) throw std::runtime_error("classic_global: tracking step below floating point resolution");
        const double mid = 0.5*(begin + end);
        const double m = meanValue(origin + direction*mid);
        const double lower = m - _lipschitz*(end-begin)*speed*0.5 - 1e-12*std::max(_sigma, std::abs(m));
        const double majorant = _nonstationary
            ? _nonstationary->majorant(origin+direction*mid, (end-begin)*speed*0.5,
                                       lower, 2.0*m-lower, _gradientBound)
            : ClassicGlobal::density(lower, _sigma)*areaBound*(1.0 + 1e-5);
        if (!std::isfinite(majorant)) throw std::runtime_error("classic_global: non-finite extinction bound");
        if (majorant > 0.0) {
            double t = begin;
            for (;;) {
                const double next = t - std::log(ClassicGlobal::openUniform(sampler))/(majorant*speed);
                if (next >= end) break;
                if (!(next > t)) throw std::runtime_error("classic_global: collision distance below floating point resolution");
                t = next;
                const double acceptance = extinction(origin + direction*t, direction)/majorant;
                if (!std::isfinite(acceptance) || acceptance < 0.0 || acceptance > 1.0)
                    throw std::runtime_error("classic_global: invalid extinction majorant; check SDF bounds");
                if (sampleCollision) {
                    if (ClassicGlobal::openUniform(sampler) < acceptance) { eventT = t; return 1.0; }
                } else {
                    weight *= 1.0 - acceptance;
                    // Unbiased roulette prevents long shadow walks in opaque interiors.
                    if (weight < 0.1) {
                        if (ClassicGlobal::openUniform(sampler) >= weight/0.1) return 0.0;
                        weight = 0.1;
                    }
                }
            }
        }
        begin = end;
    }
    return weight;
}


#if OPENVDB_AVAILABLE
// Traverse clamped SDF cells in ray parameter t. The directional mean inside
// a cell is an exact cubic. Its Bernstein coefficients bound both the value
// and the most negative slope, even if both segment endpoints lie outside.
double ClassicGlobalMedium::trackGrid(PathSampleGenerator &sampler,const Ray &ray,
                                      bool collision,double &eventT) const
{
    const auto &tracking=*_classicTracking;
    const Eigen::Vector3d origin=eigen(Vec3d(ray.pos())),direction=eigen(Vec3d(ray.dir()));
    const double speed=direction.norm(),limit=ray.farT();
    const Eigen::Vector3d w=direction/speed;
    const double deviation=_ndf ? std::sqrt(w.dot(_ndf->covariance()*w)) : 0.0;
    const double cutoff=tracking.cutoff();
    GpisSdfCubicRay geometry(*_sdfGrid,origin,direction);
    ConditionalGpis::Random rng(sampler);
    ConditionalGpis::MajorantOpticalDepth clock;
    double weight=1.0;
    for (double begin=ray.nearT();begin<limit;) {
        if (tracking.octree) {
            double next=geometry.skipBand(begin,limit,tracking.band,false);
            if (next==begin && cutoff<0)
                next=geometry.skipBand(begin,limit,tracking.band,true);
            if (next>begin) { begin=next; continue; }
        }
        double end=std::min(limit,geometry.cellEnd(begin));
        if (_trackingStep>0.0) end=std::min(end,begin+_trackingStep/speed);
        const auto cell=geometry.cellIndices(begin);
        std::array<double,4> c;
        double maximum=0.0;
        for (int depth=0;;++depth) {
            if (!(end>begin)) throw std::runtime_error("classic_global: grid interval cannot advance");
            geometry.polynomial(begin,end,c);
            const double length=(end-begin)*speed;
            const double b0=c[0], b1=b0+c[1]/3.0, b2=b0+(2.0*c[1]+c[2])/3.0;
            const double b3=((c[3]+c[2])+c[1])+c[0];
            const double pad=1e-12*_sdfGrid->magnitudeBound;
            const double low=std::min({b0,b1,b2,b3})-pad;
            const double high=std::max({b0,b1,b2,b3})+pad;
            // Forward samples may cross a voxel face. Only the analytic
            // slope is bounded by this cell's three derivative controls.
            const double descent=_sdfForwardDifference ? _gradientBound :
                std::max({0.0,-c[1],-c[1]-c[2],-c[1]-2*c[2]-3*c[3]})/length
                +1.e-10*_gradientBound;
            const double middle=begin+0.5*(end-begin);
            const Vec3d center=vec(origin+middle*direction);
            if (tracking.grid) {
                maximum=tracking.grid->majorant(center,length*.5,low,high,descent,cutoff,cell);
            } else {
                const double sigma=_nonstationary ? _nonstationary->maximumSigmaInBall(center,length*.5) : _sigma;
                if (low>tracking.width*sigma || (cutoff<0 && high < -tracking.width*sigma)) {
                    maximum=0.0;
                } else if (_nonstationary) {
                    maximum=_nonstationary->majorant(center,length*.5,low,high,descent);
                } else {
                    const double lower=cutoff<0 ? std::max(low,cutoff*_sigma) : low;
                    maximum=ClassicGlobal::density(lower,_sigma)*ClassicGlobal::negativePartMean(-descent,deviation)*(1.+1.e-5);
                }
            }
            if (!(maximum>=0.0)) throw std::runtime_error("classic_global: invalid cell majorant");
            // Refine loose rate bounds near a narrow shell or a vacuum
            // boundary. Never replace a bound by a capped sampling rate.
            if (std::isfinite(maximum*speed) && (maximum*length<=8.0 || depth>=8 || middle==begin || middle==end))
                break;
            if (depth>=48 || middle==begin || middle==end)
                throw std::runtime_error("classic_global: singular grid rate; use a positive grid_sigma_floor");
            end=middle;
        }
        double candidate,offset=0.0;
        while (clock.advanceFromOffset(rng,maximum*speed,begin,end,offset,candidate)) {
            const double u=offset/(end-begin);
            const double mean=((c[3]*u+c[2])*u+c[1])*u+c[0];
            const Vec3d p=vec(origin+candidate*direction);
            const double slope=_sdfForwardDifference ? w.dot(eigen(meanGradient(p))) :
                ((3.0*c[3]*u+2.0*c[2])*u+c[1])/((end-begin)*speed);
            double hazard=0.0;
            if (_ndf) {
                if (!tracking.outside(mean/_sigma))
                    hazard=ClassicGlobal::density(mean,_sigma)*ClassicGlobal::negativePartMean(slope,deviation);
            } else {
                // The projected area uses only the directional derivative.
                // The phase function evaluates the full gradient on collision.
                const auto stats=tracking.grid ? tracking.grid->statistics(p,mean,slope*w,cell)
                                               : _nonstationary->statistics(p,mean,slope*w);
                if (stats.sigma>0.0 && !tracking.outside(stats.normalizedMean))
                    hazard=ClassicGlobal::density(stats.normalizedMean,1.0)*ClassicGlobal::negativePartMean(
                        w.dot(stats.gradientMean),std::sqrt(w.dot(stats.gradientCovariance*w)));
            }
            if (!(hazard>=0.0) || hazard>maximum*(1.0+1.e-10))
                throw std::runtime_error("classic_global: grid extinction exceeds its majorant");
            const double acceptance=std::min(1.0,hazard/maximum);
            if (collision) {
                if (rng.openUniform01()<acceptance) { eventT=candidate; return 1.0; }
            } else {
                weight*=1.0-acceptance;
                if (weight<0.1) {
                    if (rng.openUniform01()>=weight/0.1) return 0.0;
                    weight=0.1;
                }
            }
        }
        begin=end;
    }
    return weight;
}
#endif

bool ClassicGlobalMedium::sampleDistanceEvent(PathSampleGenerator &sampler, const Ray &ray,
                                         MediumState &state, MediumSample &sample) const
{
    if (state.bounce > _maxBounce) return false;
    double eventT;
    track(sampler, ray, true, eventT);
    sample = MediumSample{};
    sample.t = float(eventT);
    sample.exited = eventT == double(ray.farT());
    // Preserve an interior event when conversion rounds onto the geometry endpoint.
    if (!sample.exited && sample.t >= ray.farT())
        sample.t = std::nextafter(ray.farT(), ray.nearT());
    sample.p = ray.pos() + sample.t*ray.dir();
    sample.phase = _phaseFunction.get();
    sample.weight = sample.continuedWeight = Vec3f(1.0f);
    sample.continuedT = sample.t;
    sample.emission = Vec3f(0.0f);
    // Delta tracking cancels the sampled free-flight measure from throughput.
    // A marginalized distance PDF is unavailable; pdf() explicitly rejects BDPT.
    sample.pdf = 1.0f;
    sample.sparseConv1DSamplingScheme = SparseConv1DSamplingScheme::UNI;
    sample.rayInfo = state.info;
    return true;
}

bool ClassicGlobalMedium::sampleDistance(PathSampleGenerator &sampler, const Ray &ray,
                                         MediumState &state, MediumSample &sample) const
{
    if (!sampleDistanceEvent(sampler, ray, state, sample)) return false;
    if (!sample.exited) {
        // Match the per-hit GP tint in GaussianProcessMedium. The phase
        // function applies the micro-material's reflectance separately.
        sample.weight = sample.continuedWeight = Vec3f(_mean->color(Vec3d(sample.p)));
        if(hasDiffuseMicroMaterial())
            sample.aniso=vec(sampleVisibleNormal(Vec3d(sample.p),
                            eigen(Vec3d(ray.dir())).normalized(),sampler));
        state.advance();
    }
    return true;
}

Vec3f ClassicGlobalMedium::transmittance(PathSampleGenerator &sampler, const Ray &ray,
        bool /*startOnSurface*/, bool /*endOnSurface*/, MediumState * /*state*/) const
{
    double unused;
    return Vec3f(float(track(sampler, ray, false, unused)));
}

float ClassicGlobalMedium::pdf(PathSampleGenerator &, const Ray &, bool, bool) const
{
    throw std::runtime_error("classic_global supports path_tracer; marginalized distance PDFs for BDPT are not implemented");
}
Vec3f ClassicGlobalMedium::sigmaA(Vec3f) const { throw std::runtime_error("classic_global uses directional extinction and phase reflectance for absorption"); }
Vec3f ClassicGlobalMedium::sigmaS(Vec3f) const { throw std::runtime_error("classic_global sigmaS requires a travel direction"); }
Vec3f ClassicGlobalMedium::sigmaT(Vec3f) const { throw std::runtime_error("classic_global sigmaT requires a travel direction; use extinction(p, w)"); }

Vec3f ClassicGlobalMedium::reflectance(double cosine) const
{
    return signedReflectance(std::abs(cosine));
}

Vec3f ClassicGlobalMedium::signedReflectance(double incidentCosine) const
{
    // Mirror and Lambert micro-materials return constant albedo. Their angular
    // scattering differs; the conductor retains its angle-dependent Fresnel.
    if (_materialType == "mirror" || _materialType == "lambert") return Vec3f(_mirrorAlbedo);
    const Vec3f tint(_mirrorAlbedo);
    if (_forceUnitFresnel) return tint;
    const double c = std::clamp(incidentCosine, -1.0, 1.0);
    // The native conductor BSDF passes the signed incident cosine to Fresnel
    // even for a reflection sampled on the back of a GP entry event.
    if (c<0) {
        Vec3f weight;
        for (int i=0;i<3;++i) {
            // Index-matched channels have zero reflection. The signed
            // formula would divide by zero for that exact material.
            weight[i]=_eta[i]==1.0 && _k[i]==0.0 ? 0.0f
                : Fresnel::conductorReflectance(float(_eta[i]),float(_k[i]),float(c));
        }
        return tint*weight;
    }
    if (c == 0.0) return tint;
    Vec3f result;
    for (int i = 0; i < 3; ++i) {
        const std::complex<double> index(_eta[i], _k[i]);
        const auto n2 = index*index;
        const auto gamma = std::sqrt(n2 - (1.0-c*c));
        const auto rs = (c-gamma)/(c+gamma);
        const auto rp = (n2*c-gamma)/(n2*c+gamma);
        result[i] = float(0.5*(std::norm(rs) + std::norm(rp)));
    }
    return tint*result;
}
}

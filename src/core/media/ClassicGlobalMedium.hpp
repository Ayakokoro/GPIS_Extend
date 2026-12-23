#ifndef CLASSICGLOBALMEDIUM_HPP_
#define CLASSICGLOBALMEDIUM_HPP_

#include "Medium.hpp"
#include "math/ClassicGlobalMath.hpp"
#include "math/ClassicGlobalNonstationary.hpp"

namespace Tungsten {
class MeanFunction;
class CovarianceFunction;
struct GpisSdfGrid;
struct ClassicTracking;

// Memoryless global_pointwise Gaussian microfacet medium. The SDF and optional
// kernel parameters are tabulated. Directional extinction is evaluated online.
class ClassicGlobalMedium : public Medium {
protected:
    std::shared_ptr<MeanFunction> _mean;
    std::shared_ptr<CovarianceFunction> _covariance;
    std::unique_ptr<GpisSdfGrid> _sdfGrid;
    std::unique_ptr<ClassicTracking> _classicTracking;
    std::unique_ptr<ClassicGlobal::GaussianNdf> _ndf;
    std::unique_ptr<ClassicGlobal::NonstationaryKernel> _nonstationary;
    std::string _materialType;
    Vec3d _mirrorAlbedo;
    Vec3d _eta, _k;
    bool _forceUnitFresnel;
    bool _sdfForwardDifference = false;
    bool _freezeKernelGradient = false;
    double _sigma, _lipschitz, _gradientBound, _trackingStep;
    double _configuredLipschitz, _configuredGradientBound;

    // This initialization is also used by lattice fields with degenerate
    // (zero-amplitude) regions, for which a Gaussian NDF is undefined.
    void prepareMeanForRender();
    double track(PathSampleGenerator &sampler, const Ray &ray,
                 bool sampleCollision, double &eventT) const;
    double trackGrid(PathSampleGenerator &, const Ray &, bool sampleCollision, double &eventT) const;
    // Shared classic distance law, before material/gradient sampling or advance.
    bool sampleDistanceEvent(PathSampleGenerator &, const Ray &, MediumState &, MediumSample &) const;
public:
    ClassicGlobalMedium();
    ~ClassicGlobalMedium() override;
    void fromJson(JsonPtr value, const Scene &scene) override;
    rapidjson::Value toJson(Allocator &allocator) const override;
    void loadResources() override;
    void prepareForRender() override;
    bool isHomogeneous() const override { return false; }
    Vec3f sigmaA(Vec3f p) const override;
    Vec3f sigmaS(Vec3f p) const override;
    Vec3f sigmaT(Vec3f p) const override;
    bool sampleDistance(PathSampleGenerator &sampler, const Ray &ray,
                        MediumState &state, MediumSample &sample) const override;
    Vec3f transmittance(PathSampleGenerator &sampler, const Ray &ray,
                       bool startOnSurface, bool endOnSurface, MediumState *state) const override;
    float pdf(PathSampleGenerator &sampler, const Ray &ray,
              bool startOnSurface, bool endOnSurface) const override;

    double meanValue(const Vec3d &p) const;
    Vec3d meanGradient(const Vec3d &p) const;
    double extinction(const Vec3d &p, const Vec3d &travelDirection) const;
    ClassicGlobal::PointStatistics pointStatistics(const Vec3d &p) const;
    double phasePdf(const Vec3d &p, const Eigen::Vector3d &wi, const Eigen::Vector3d &wo) const;
    Eigen::Vector3d sampleVisibleNormal(const Vec3d &p, const Eigen::Vector3d &w, PathSampleGenerator &sampler) const;
    double fieldSigma() const;
    const ClassicGlobal::GaussianNdf &ndf() const;
    Vec3f reflectance(double cosine) const;
    Vec3f signedReflectance(double incidentCosine) const;
    bool hasDiffuseMicroMaterial() const { return _materialType == "lambert"; }
};
}
#endif

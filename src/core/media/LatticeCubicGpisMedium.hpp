#pragma once

#include "ClassicGlobalMedium.hpp"
#include "math/LatticeGaussianNoise.hpp"
#include <optional>

namespace Tungsten {

struct VaryingLatticeModel;
struct TwoLevelLatticeModel;
struct LatticeAcceleration;
class LatticeMaterialIds;
class LatticeBsdfPhase;

class LatticeCubicGpisMedium final : public ClassicGlobalMedium {
    float _spacingInEll=0.5f, _radiusInEll=3.0f;
    std::optional<float> _multiresRadiusInEll;
    float _entryStepSize=0.01f;
    bool _prune=true, _threeSigmaPruning=false;
    // Existing scene descriptions retain their original traversal unless opted in.
    bool _octree=false, _unified=false;
    int _leafSize=1, _adaptiveSteps=0;
    float _nodeSigma=0.f, _bandSigma=3.f;
    std::unique_ptr<LatticeAcceleration> _acceleration;
    bool _inheritFullGradient=false;
    bool _multiResolution=false, _dyadic=false;
    std::unique_ptr<LatticeGaussianKernel> _kernel;
    std::unique_ptr<VaryingLatticeModel> _varying;
    std::unique_ptr<TwoLevelLatticeModel> _twoLevel;
    std::shared_ptr<PhaseFunction> _deltaPhase;
    std::vector<std::shared_ptr<LatticeBsdfPhase>> _bsdfPhases;
    std::unique_ptr<LatticeMaterialIds> _materialIds;

    std::optional<float> trace(PathSampleGenerator &, const Ray &, MediumState *, MediumSample *, bool visibilityOnly=false) const;
    template<class Noise, class Model>
    std::optional<float> traceField(const Model &, PathSampleGenerator &, const Ray &, MediumState *, MediumSample *, bool visibilityOnly=false) const;
public:
    LatticeCubicGpisMedium();
    ~LatticeCubicGpisMedium() override;
    void fromJson(JsonPtr, const Scene &) override;
    rapidjson::Value toJson(Allocator &) const override;
    void loadResources() override;
    void prepareForRender() override;
    void teardownAfterRender() override;
    const PhaseFunction *phaseFunction(const Vec3f &p) const override;
    // Read the same parameter fields as the CPU flight, including baked grid
    // parameters and one-sided derivatives. Used by offline ray diagnostics.
    struct ParameterSample { double sigma, ell; Vec3d sigmaGradient, ellGradient; };
    ParameterSample parametersAt(Vec3d position, Vec3d direction) const;
    // Geometric first contact in either orientation, including outward crossings.
    std::optional<float> firstHitDistance(PathSampleGenerator &, const Ray &, MediumState *) const;
    bool sampleDistance(PathSampleGenerator &, const Ray &, MediumState &, MediumSample &) const override;
    Vec3f transmittance(PathSampleGenerator &, const Ray &, bool, bool, MediumState *) const override;
    float pdf(PathSampleGenerator &, const Ray &, bool, bool) const override;
};

}

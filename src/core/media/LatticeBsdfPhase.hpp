#pragma once

#include "ClassicGlobalFpGradientMedium.hpp"
#include "phasefunctions/BRDFPhaseFunction.hpp"
#include "io/Scene.hpp"
#include <cmath>
#include <stdexcept>

namespace Tungsten {

// Condition both the BSDF and the direct-light estimator on the same measured
// gradient. This also works for BSDFs without an analytic gradient marginal.
class LatticeBsdfPhase final : public BRDFPhaseFunction {
    bool _inlineBsdf = false;

    static Eigen::Vector3d vector(const Vec3d &v) { return {v.x(),v.y(),v.z()}; }
    static Eigen::Vector3d vector(const Vec3f &v) { return {v.x(),v.y(),v.z()}; }
    static const FpGradientEventContext &event(const MediumSample &s) {
        const auto *e=dynamic_cast<const FpGradientEventContext *>(s.eventContext.get());
        if (!e || !e->gradient) throw std::runtime_error("Missing lattice BSDF collision");
        return *e;
    }
    void setup(const Vec3f &wi,const MediumSample &s,SurfaceScatterEvent &se,IntersectionInfo &info) const {
        setEventIsectInfo(wi,s,se,info);
        // The lattice currently tracks the exterior. Restrict the BSDF query
        // itself so Fresnel reflection retains its proper weight.
        se.requestedLobe=BsdfLobes::ReflectiveLobe;
        se.sampledLobe=BsdfLobes::NullLobe;
        se.sparseConv1DSamplingScheme=SparseConv1DSamplingScheme::UNI;
        se.ctxt=nullptr;
        // Retain the incident cosine at grazing hits after float conversion.
        se.wi.z()=float(-event(s).derivative/s.aniso.length());
    }
public:
    void fromJson(JsonPtr value,const Scene &scene) override {
        if (value.castField<std::string>("type")!="brdf")
            value.parseError("lattice_cubic_gpis requires a brdf phase with a bsdf");
        _inlineBsdf=value.getRequiredMember("bsdf").isObject();
        BRDFPhaseFunction::fromJson(value,scene);
    }
    rapidjson::Value toJson(Allocator &allocator) const override {
        auto result=BRDFPhaseFunction::toJson(allocator);
        if (_inlineBsdf && !_bsdf->unnamed())
            result["bsdf"]=_bsdf->toJson(allocator);
        return result;
    }
    void loadResources() override {
        if (_inlineBsdf) _bsdf->loadResources();
    }
    void prepareForRender() {
        if (_inlineBsdf) _bsdf->prepareForRender();
        if (!_bsdf->lobes().test(BsdfLobes::ReflectiveLobe))
            throw std::invalid_argument("lattice_cubic_gpis requires a BSDF with a reflective lobe");
    }
    void teardownAfterRender() {
        if (_inlineBsdf) _bsdf->teardownAfterRender();
    }
    Vec3f evalGrad(const Vec3f &,const Vec3f &,const MediumSample &s) const override {
        // The generic BRDF implementation would query a sparse-noise context
        // on a mirror. Lattice has already measured the gradient at the hit.
        return Vec3f(s.aniso);
    }
    Vec3f eval(const Vec3f &wi,const Vec3f &wo,const MediumSample &s) const override {
        if (isSpecular() || vector(wo).dot(vector(s.aniso))<=0) return Vec3f(0.f);
        SurfaceScatterEvent se{};
        IntersectionInfo info{};
        setup(wi,s,se,info);
        se.wo=se.frame.toLocal(wo).normalized();
        // Only the continuous part contributes to a light-sampled connection.
        se.requestedLobe=BsdfLobes(BsdfLobes::DiffuseReflectionLobe | BsdfLobes::GlossyReflectionLobe);
        return _bsdf->eval(se);
    }
    float pdf(const Vec3f &wi,const Vec3f &wo,const MediumSample &s) const override {
        if (isSpecular() || vector(wo).dot(vector(s.aniso))<=0) return 0;
        SurfaceScatterEvent se{};
        IntersectionInfo info{};
        setup(wi,s,se,info);
        se.wo=se.frame.toLocal(wo).normalized();
        return _bsdf->pdf(se);
    }
    Vec3f evalConnection(PathSampleGenerator &,const Vec3f &wi,const Vec3f &wo,
            const MediumSample &s,std::shared_ptr<const MediumPathContext> &state) const override {
        Vec3f f=eval(wi,wo,s);
        if (f!=0.f) state=fpGradientSuccessor(event(s),vector(s.aniso),wo,s.p);
        return f;
    }
    bool sample(PathSampleGenerator &sampler,const Vec3f &wi,const MediumSample &s,PhaseSample &r) const override {
        SurfaceScatterEvent se{};
        IntersectionInfo info{};
        setup(wi,s,se,info);
        se.sampler=&sampler;
        if (!_bsdf->sample(se) || !(se.pdf>0) || !std::isfinite(se.pdf)) return false;
        const auto &e=event(s);
        const auto g=vector(s.aniso);
        r.weight=se.weight;
        r.pdf=se.pdf;
        r.sampledDelta=se.sampledLobe.test(BsdfLobes::SpecularReflectionLobe);
        if (r.sampledDelta) {
            // Retain the double-precision reflection and derivative for the
            // next renewal, including directions within one ULP of grazing.
            const Eigen::Vector3d reflected=e.gradient->incomingDirection()-(2*e.derivative/g.squaredNorm())*g;
            r.w=Vec3f(float(reflected.x()),float(reflected.y()),float(reflected.z())).normalized();
            r.pathContext=fpGradientSuccessor(e,g,r.w,s.p,reflected);
        } else {
            r.w=se.frame.toGlobal(se.wo).normalized();
            if (!(vector(r.w).dot(g)>0)) return false;
            r.pathContext=fpGradientSuccessor(e,g,r.w,s.p);
        }
        return true;
    }
};

}

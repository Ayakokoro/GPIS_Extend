#include "TraceBase.hpp"
#include "BounceContributions.hpp"
#include "primitives/Cube.hpp"
#include "media/ClassicGlobalMedium.hpp"
#include "media/LatticeCubicGpisMedium.hpp"
#include "media/LatticeBsdfPhase.hpp"
#include "media/GlobalConditionalMedium.hpp"
#include "media/ClassicLocalMedium.hpp"
#include "media/PoissonEllipsoidMedium.hpp"
#ifdef TUNGSTEN_ENABLE_NEURAL_RENEWAL
#include "media/NeuralRenewalMedium.hpp"
#endif

namespace Tungsten {

namespace {
bool lightOnlyVolumeEstimate(const Medium *medium,const MediumSample &sample) {
    const auto *conditional=dynamic_cast<const GlobalConditionalMedium *>(medium);
    return conditional && conditional->lightOnlyDirectSampling(sample.rayInfo.pixelSampleSegment.z()) &&
        !sample.phase->isSpecular();
}

Vec3f shadowSegmentTransmittance(PathSampleGenerator &sampler,const Ray &ray,const Medium &medium,
        bool startsOnSurface,bool endsOnSurface,Medium::MediumState &state,
        const Primitive *boundary,const Primitive *endCap,const IntersectionTemporary &data) {
    if (const auto *conditional=dynamic_cast<const GlobalConditionalMedium *>(&medium)) {
        // Only a transparent crossing that stays in this medium can consume
        // the endpoint observation. The shadow estimator needs its weight in all cases.
        const bool continues=boundary && boundary!=endCap &&
            boundary->selectMedium(&medium,!boundary->hitBackside(data))==&medium;
        return conditional->shadowTransmittance(sampler,ray,&state,continues);
    }
    return medium.transmittance(sampler,ray,startsOnSurface,endsOnSurface,&state);
}

void beginEllipsoidSurfaceFlight(const Medium *medium,Medium::MediumState &state) {
    const auto *ellipsoid=dynamic_cast<const PoissonEllipsoidMedium *>(medium);
    if (ellipsoid && ellipsoid->hasDensityMultiplier())
        ellipsoid->beginFlight(state,PoissonEllipsoidMedium::FlightOrigin::External);
}

void beginSurfaceShadow(const Medium *medium, Medium::MediumState &branch) {
    branch.firstScatter = true;
    // Dragon's ordinary-surface light and BSDF connections start a fresh GP
    // flight. Only their private copy drops the lattice endpoint observation.
    if (dynamic_cast<const LatticeCubicGpisMedium *>(medium))
        branch.pathContext.reset();
    beginEllipsoidSurfaceFlight(medium,branch);
}
}

TraceBase::TraceBase(TraceableScene *scene, const TraceSettings &settings, uint32 threadId)
: _scene(scene),
  _settings(settings),
  _threadId(threadId)
{
    _scene = scene;
    _lightPdf.resize(scene->lights().size());

    std::vector<float> lightWeights(scene->lights().size());
    for (size_t i = 0; i < scene->lights().size(); ++i) {
        scene->lights()[i]->makeSamplable(*_scene, _threadId);
        lightWeights[i] = 1.0f; // TODO: Use light power here
    }
    _lightSampler.reset(new Distribution1D(std::move(lightWeights)));

    for (const auto &prim : scene->lights())
        prim->makeSamplable(*_scene, _threadId);
    for (const auto &prim : scene->primitives()) {
        auto *cube = dynamic_cast<Cube *>(prim.get());
        if (cube && (dynamic_cast<const GaussianProcessMedium *>(cube->intMedium().get()) ||
                     dynamic_cast<const ClassicLocalMedium *>(cube->intMedium().get()) ||
                     dynamic_cast<const ClassicGlobalMedium *>(cube->intMedium().get()) ||
                     dynamic_cast<const PoissonEllipsoidMedium *>(cube->intMedium().get())
#ifdef TUNGSTEN_ENABLE_NEURAL_RENEWAL
                     || dynamic_cast<const NeuralRenewalMedium *>(cube->intMedium().get())
#endif
                     ) &&
            cube->bsdf(0)->lobes().isForward())
            _gpisBoundaryCubes.push_back(cube);
    }
}

bool TraceBase::intersectScene(Ray &ray, const Medium *medium,
        IntersectionTemporary &data, IntersectionInfo &info) const
{
    bool hit = _scene->intersect(ray, data, info);
    // Near a box edge, world-space BVH bounds and local slab intersections can
    // round to opposite sides of nearT. Recover the current medium's exit.
    if (medium) {
        for (const auto *cube : _gpisBoundaryCubes) {
            if (cube->intMedium().get() == medium && !(hit && info.primitive == cube && cube->hitBackside(data))
                    && cube->intersectMediumExit(ray, data)) {
                info.p = ray.hitpoint();
                info.w = ray.dir();
                info.epsilon = _scene->rayEpsilon();
                cube->intersectionInfo(data, info);
                hit = true;
            }
        }
    }
    return hit;
}

SurfaceScatterEvent TraceBase::makeLocalScatterEvent(IntersectionTemporary &data, IntersectionInfo &info,
        Ray &ray, PathSampleGenerator *sampler) const
{
    TangentFrame frame;
    info.primitive->setupTangentFrame(data, info, frame);

    bool hitBackside = frame.normal.dot(ray.dir()) > 0.0f;
    bool isTransmissive = info.bsdf->lobes().isTransmissive();

    bool flipFrame = _settings.enableTwoSidedShading && hitBackside && !isTransmissive;

    if (flipFrame) {
        // TODO: Should we flip info.Ns here too? It doesn't seem to be used at the moment,
        // but it may be in the future. Modifying the intersection info itself could be a bad
        // idea though
        frame.normal = -frame.normal;
        frame.tangent = -frame.tangent;
    }

    SurfaceScatterEvent event(
        &info,
        sampler,
        frame,
        frame.toLocal(-ray.dir()),
        BsdfLobes::AllLobes,
        flipFrame
    );
    // These are real geometry events. GP phase functions set their own sampling
    // scheme/context explicitly; leaving them uninitialized here makes ordinary
    // mirror/conductor triangles accidentally dereference a GP context.
    event.sparseConv1DSamplingScheme = SparseConv1DSamplingScheme::UNI;
    event.ctxt = nullptr;
    return event;
}

bool TraceBase::isConsistent(const SurfaceScatterEvent &event, const Vec3f &w) const
{
    if (!_settings.enableConsistencyChecks)
        return true;
    bool geometricBackside = (w.dot(event.info->Ng) < 0.0f);
    bool shadingBackside = (event.wo.z() < 0.0f) ^ event.flippedFrame;
    return geometricBackside == shadingBackside;
}

template<bool ComputePdfs>
inline Vec3f TraceBase::generalizedShadowRayImpl(PathSampleGenerator &sampler,
                           Ray &ray,
                           const Medium *medium,
                           const Primitive *endCap,
                           int bounce,
                           bool startsOnSurface,
                           bool endsOnSurface,
                           Medium::MediumState* mediumState,
                           float &pdfForward,
                           float &pdfBackward) const
{
    IntersectionTemporary data;
    IntersectionInfo info;

    float initialFarT = ray.farT();
    Vec3f throughput(1.0f);
    Medium::MediumState mediumStateIter;
    Medium::MediumState mediumStateIterBlank;
    mediumStateIterBlank.reset();
    if (mediumState) {
        mediumStateIter = *mediumState;
        mediumStateIterBlank.info = mediumStateIter.info;
    }

    int count = 0;
    const int connectionIndex = _pathDiagnostics && !_pathDiagnostics->events.empty() &&
        _pathDiagnostics->events.back().value("type",std::string()) == "connection"
        ? int(_pathDiagnostics->events.size())-1 : -1;
    do {
        count ++;
        bool didHit = intersectScene(ray, medium, data, info) && info.primitive != endCap;
        if (didHit) {
            if (!info.bsdf->lobes().hasForward())
                return Vec3f(0.0f);

            SurfaceScatterEvent event = makeLocalScatterEvent(data, info, ray, nullptr);

            // For forward events, the transport direction does not matter (since wi = -wo)
            Vec3f transparency = info.bsdf->eval(event.makeForwardEvent(), false);
            if (transparency == 0.0f)
                return Vec3f(0.0f);

            if (ComputePdfs) {
                float transparencyScalar = transparency.avg();
                pdfForward  *= transparencyScalar;
                pdfBackward *= transparencyScalar;
            }

            throughput *= transparency;
            mediumStateIterBlank.info.pixelSampleSegment.w() ++;
            if (_settings.countForwardBounces) ++bounce;

            if (bounce >= _settings.maxBounces)
                return Vec3f(0.0f);
        }

        if (medium) {
            Medium::DistanceDiagnostic diagnostic;
            auto *previousDiagnostic = mediumStateIter.distanceDiagnostic;
            if (_pathDiagnostics && !ComputePdfs) {
                diagnostic.collectFlight = true;
                mediumStateIter.distanceDiagnostic = &diagnostic;
            }
            const Vec3f throughputBefore = throughput;
            if (ComputePdfs) {
                float forward, backward;
                throughput *= medium->transmittanceAndPdfs(sampler, ray, startsOnSurface, didHit || endsOnSurface, mediumState, forward, backward);
                pdfForward *= forward;
                pdfBackward *= backward;
            } else {
                throughput *= shadowSegmentTransmittance(sampler,ray,*medium,startsOnSurface,
                    endsOnSurface,mediumStateIter,info.primitive,endCap,data);
            }
            mediumStateIter.distanceDiagnostic = previousDiagnostic;
            if (_pathDiagnostics && !ComputePdfs) {
                using D = PathTraceDiagnostics;
                _pathDiagnostics->add("shadow_segment",{{"connection_index",connectionIndex},
                    {"origin",D::vector(ray.pos())},{"outgoing",D::vector(ray.dir())},
                    {"length",ray.farT()},{"bounce",bounce},{"flight",diagnostic.flight},
                    {"throughput_before",D::vector(throughputBefore)},{"throughput_after",D::vector(throughput)}});
            }
        }
        if (!ComputePdfs && throughput == 0.0f) return Vec3f(0.0f);
        if (info.primitive == nullptr || info.primitive == endCap)
            return bounce >= _settings.minBounces ? throughput : Vec3f(0.0f);
        const Medium *nextMedium = info.primitive->selectMedium(medium, !info.primitive->hitBackside(data));
        if (nextMedium != medium || !mediumStateIter.pathContext)
            mediumStateIter = mediumStateIterBlank;
        medium = nextMedium;
        mediumStateIter.startsAtScatteringSurface = false;
        startsOnSurface = true;

        ray.setPos(ray.hitpoint());
        initialFarT -= ray.farT();
        ray.setNearT(info.epsilon);
        ray.setFarT(initialFarT);
    } while(true);
    return Vec3f(0.0f);
}

Vec3f TraceBase::generalizedShadowRay(PathSampleGenerator &sampler, Ray &ray, const Medium *medium,
            const Primitive *endCap, bool startsOnSurface, bool endsOnSurface, int bounce, Medium::MediumState* mediumState) const
{
    float dummyA, dummyB;
    return generalizedShadowRayImpl<false>(sampler, ray, medium, endCap, bounce,
            startsOnSurface, endsOnSurface, mediumState, dummyA, dummyB);
}

Vec3f TraceBase::generalizedShadowRayAndPdfs(PathSampleGenerator &sampler, Ray &ray, const Medium *medium,
           const Primitive *endCap, int bounce, bool startsOnSurface, bool endsOnSurface, Medium::MediumState* mediumState,
           float &pdfForward, float &pdfBackward) const
{
    pdfForward = pdfBackward = 1.0f;
    return generalizedShadowRayImpl<true>(sampler, ray, medium, endCap, bounce,
            startsOnSurface, endsOnSurface, mediumState, pdfForward, pdfBackward);
}

void TraceBase::beginShadow(ShadowState &shadow, const Ray &ray, const Medium *medium,
        const Primitive *endCap, int bounce, bool startsOnSurface,
        const Medium::MediumState &state)
{
    shadow = ShadowState();
    shadow.ray = ray;
    shadow.initialFarT = ray.farT();
    shadow.medium = medium;
    shadow.endCap = endCap;
    shadow.bounce = bounce;
    shadow.startsOnSurface = startsOnSurface;
    shadow.state = state;
    shadow.state.gpRayBatchBackend = nullptr;
    shadow.blankState.reset();
    shadow.blankState.info = state.info;
}

bool TraceBase::advanceShadow(ShadowState &shadow, PathSampleGenerator &sampler,
        PreparedGpisSegment &prepared, const GpRaySegmentReply &reply, bool &replyReady) const
{
    using Stage = ShadowState::Stage;
    using Status = GaussianProcessMedium::TransmittanceStatus;
    while (shadow.stage != Stage::Finished) {
        if (shadow.stage == Stage::Segment) {
            shadow.didHit = intersectScene(shadow.ray, shadow.medium, shadow.data, shadow.info) &&
                shadow.info.primitive != shadow.endCap;
            if (shadow.didHit) {
                if (!shadow.info.bsdf->lobes().hasForward()) {
                    shadow.throughput = Vec3f(0.0f);
                    shadow.stage = Stage::Finished;
                    break;
                }
                auto event = makeLocalScatterEvent(shadow.data, shadow.info, shadow.ray, nullptr);
                Vec3f transparency = shadow.info.bsdf->eval(event.makeForwardEvent(), false);
                if (_settings.countForwardBounces) ++shadow.bounce;
                if (transparency == 0.0f || shadow.bounce >= _settings.maxBounces) {
                    shadow.throughput = Vec3f(0.0f);
                    shadow.stage = Stage::Finished;
                    break;
                }
                shadow.throughput *= transparency;
                shadow.blankState.info.pixelSampleSegment.w()++;
            }
            shadow.stage = Stage::Medium;
        }
        if (shadow.stage == Stage::Medium) {
            shadow.sparse = dynamic_cast<const SparseConvolutionNoiseMedium *>(shadow.medium);
            Se1DGpBatchConfig config;
            if (shadow.ray.farT() <= shadow.ray.nearT()) {
                shadow.stage = Stage::Boundary;
            } else if (shadow.sparse && shadow.sparse->se1DGpuBatchConfig(config)) {
                shadow.sparse->beginTransmittance(shadow.ray, shadow.transmittance);
                shadow.stage = Stage::Intersection;
            } else {
                if (shadow.medium)
                    shadow.throughput *= shadowSegmentTransmittance(sampler,shadow.ray,*shadow.medium,
                        shadow.startsOnSurface,true,shadow.state,shadow.info.primitive,shadow.endCap,shadow.data);
                shadow.stage = Stage::Boundary;
            }
        }
        if (shadow.stage == Stage::Waiting) {
            if (!replyReady)
                return false;
            double t = shadow.transmittance.t;
            bool hit = shadow.sparse->finishGpisSegment(shadow.transmittance.ray,
                shadow.state, prepared, reply, t);
            replyReady = false;
            auto status = shadow.sparse->resumeTransmittance(sampler, shadow.ray,
                shadow.state, shadow.transmittance, t, hit);
            prepared.context.reset();
            if (status == Status::NeedIntersection)
                shadow.stage = Stage::Intersection;
            else {
                shadow.throughput *= shadow.transmittance.value;
                shadow.stage = Stage::Boundary;
            }
        }
        if (shadow.stage == Stage::Intersection) {
            shadow.sparse->prepareGpisSegment(sampler, shadow.transmittance.ray,
                shadow.state, prepared);
            prepared.request.purpose = GpRaySegmentRequest::Purpose::Shadow;
            shadow.stage = Stage::Waiting;
            return false;
        }
        if (shadow.stage == Stage::Boundary) {
            if (shadow.throughput == 0.0f) {
                shadow.stage = Stage::Finished;
                break;
            }
            if (!shadow.info.primitive || shadow.info.primitive == shadow.endCap) {
                if (shadow.bounce < _settings.minBounces)
                    shadow.throughput = Vec3f(0.0f);
                shadow.stage = Stage::Finished;
                break;
            }
            const Medium *nextMedium = shadow.info.primitive->selectMedium(shadow.medium,
                !shadow.info.primitive->hitBackside(shadow.data));
            if (nextMedium != shadow.medium || !shadow.state.pathContext)
                shadow.state = shadow.blankState;
            shadow.medium = nextMedium;
            shadow.state.startsAtScatteringSurface = false;
            shadow.startsOnSurface = true;
            shadow.ray.setPos(shadow.ray.hitpoint());
            shadow.initialFarT -= shadow.ray.farT();
            shadow.ray.setNearT(shadow.info.epsilon);
            shadow.ray.setFarT(shadow.initialFarT);
            shadow.stage = Stage::Segment;
        }
    }
    return true;
}

void TraceBase::beginDirectLighting(DirectLightingState &direct, PathSampleGenerator &sampler,
        const Vec3f &p, const Medium::MediumState &state, int bounce, bool surface)
{
    direct = DirectLightingState();
    direct.surface = surface;
    direct.bounce = bounce;
    direct.state = state;
    direct.state.info.pixelSampleSegment.w()++;
    direct.light = chooseLight(sampler, p, direct.lightWeight);
    if (!direct.light)
        direct.stage = DirectLightingState::Stage::Finished;
}

bool TraceBase::beginLightShadow(DirectLightingState &direct, Ray ray, const Medium *medium,
        float expectedDist, bool startsOnSurface, const Medium::MediumState &state)
{
    const auto &light = *direct.light;
    if (light.isDirac())
        ray.setFarT(expectedDist);
    else if (!light.intersect(ray, direct.lightData) || ray.farT()*(1.0f + 1e-3f) < expectedDist)
        return false;
    direct.lightInfo.p = ray.pos() + ray.dir()*ray.farT();
    direct.lightInfo.w = ray.dir();
    light.intersectionInfo(direct.lightData, direct.lightInfo);
    beginShadow(direct.shadow, ray, medium, &light, direct.bounce, startsOnSurface, state);
    return true;
}

bool TraceBase::advanceDirectLighting(DirectLightingState &direct, PathSampleGenerator &sampler,
        MediumSample &sample, SurfaceScatterEvent &event, const Medium *medium,
        const Ray &parentRay, PreparedGpisSegment &prepared, const GpRaySegmentReply &reply,
        bool &replyReady)
{
    using Stage = DirectLightingState::Stage;
    while (direct.stage != Stage::Finished) {
        const auto &light = *direct.light;
        if (direct.stage == Stage::LightSample) {
            direct.stage = Stage::ScatterSample;
            if (direct.surface && (event.info->bsdf->lobes().isPureSpecular() ||
                                  event.info->bsdf->lobes().isForward())) {
                direct.stage = Stage::Finished;
                break;
            }
            if (!direct.surface && sample.phase->isSpecular() &&
                sample.sparseConv1DSamplingScheme == SparseConv1DSamplingScheme::UNI)
                continue;
            const Vec3f p = direct.surface ? event.info->p : sample.p;
            if (!light.sampleDirect(_threadId, p, sampler, direct.lightSample))
                continue;
            auto &ls = direct.lightSample;
            const Medium *shadowMedium = medium;
            auto shadowState = direct.state;
            if (direct.surface) {
                event.wo = event.frame.toLocal(ls.d);
                if (!isConsistent(event, ls.d))
                    continue;
                shadowMedium = event.info->primitive->selectMedium(medium, ls.d.dot(event.info->Ng) < 0.0f);
                event.requestedLobe = BsdfLobes::AllButSpecular;
                direct.f = event.info->bsdf->eval(event, false);
                beginSurfaceShadow(shadowMedium,shadowState);
            } else {
                direct.f = sample.phase->evalConnection(sampler, parentRay.dir(), ls.d, sample, shadowState.pathContext);
                if (sample.phase->isSpecular())
                    shadowState.lastAniso = Vec3d(sample.phase->evalGrad(parentRay.dir(), ls.d, sample));
            }
            if (direct.f == 0.0f)
                continue;
            auto ray = parentRay.scatter(p, ls.d, direct.surface ? event.info->epsilon : 0.0f);
            ray.setPrimaryRay(false);
            if (beginLightShadow(direct, ray, shadowMedium, ls.dist, direct.surface, shadowState))
                direct.stage = Stage::LightShadow;
        }
        if (direct.stage == Stage::LightShadow) {
            if (!advanceShadow(direct.shadow, sampler, prepared, reply, replyReady))
                return false;
            direct.visibility = direct.shadow.throughput;
            if (direct.visibility != 0.0f) {
                Vec3f e = direct.visibility*light.evalDirect(direct.lightData, direct.lightInfo);
                if (e != 0.0f) {
                    direct.firstResult = direct.f*e/direct.lightSample.pdf;
                    if (direct.surface) {
                        if (!light.isDirac())
                            direct.firstResult *= SampleWarp::powerHeuristic(direct.lightSample.pdf,
                                event.info->bsdf->pdf(event));
                    } else {
                        bool disableMIS = lightOnlyVolumeEstimate(medium,sample) ||
                            (sample.phase->isSpecular() && sample.sparseConv1DSamplingScheme == SparseConv1DSamplingScheme::NEE);
                        if (!light.isDirac() && !disableMIS)
                            direct.firstResult *= SampleWarp::powerHeuristic(direct.lightSample.pdf,
                                sample.phase->pdf(parentRay.dir(), direct.lightSample.d, sample));
                    }
                }
            }
            direct.stage = Stage::ScatterSample;
        }
        if (direct.stage == Stage::ScatterSample) {
            if (!direct.surface && lightOnlyVolumeEstimate(medium,sample)) {
                direct.stage=Stage::Finished;
                break;
            }
            direct.stage = Stage::Finished;
            if (light.isDirac())
                break;
            const Medium *shadowMedium = medium;
            auto shadowState = direct.state;
            Vec3f p, wo;
            if (direct.surface) {
                event.requestedLobe = BsdfLobes::AllButSpecular;
                if (!event.info->bsdf->sample(event, false) || event.weight == 0.0f)
                    break;
                wo = event.frame.toGlobal(event.wo);
                if (!isConsistent(event, wo))
                    break;
                p = event.info->p;
                shadowMedium = event.info->primitive->selectMedium(medium, wo.dot(event.info->Ng) < 0.0f);
                beginSurfaceShadow(shadowMedium,shadowState);
            } else {
                if (sample.phase->isSpecular() &&
                    sample.sparseConv1DSamplingScheme == SparseConv1DSamplingScheme::NEE)
                    break;
                if (!sample.phase->sample(sampler, parentRay.dir(), sample, direct.phaseSample))
                    break;
                p = sample.p;
                wo = direct.phaseSample.w;
                if (direct.phaseSample.pathContext) shadowState.pathContext = direct.phaseSample.pathContext;
            }
            auto ray = parentRay.scatter(p, wo, direct.surface ? event.info->epsilon : 0.0f);
            ray.setPrimaryRay(false);
            if (beginLightShadow(direct, ray, shadowMedium, -1.0f, direct.surface, shadowState))
                direct.stage = Stage::ScatterShadow;
        }
        if (direct.stage == Stage::ScatterShadow) {
            if (!advanceShadow(direct.shadow, sampler, prepared, reply, replyReady))
                return false;
            Vec3f shadow = direct.shadow.throughput;
            if (shadow != 0.0f) {
                Vec3f e = shadow*light.evalDirect(direct.lightData, direct.lightInfo);
                if (e != 0.0f) {
                    if (direct.surface) {
                        direct.result = e*event.weight;
                        direct.result *= SampleWarp::powerHeuristic(event.pdf,
                            light.directPdf(_threadId, direct.lightData, direct.lightInfo, event.info->p));
                    } else {
                        direct.result = e*direct.phaseSample.weight;
                        if (!direct.phaseSample.sampledDelta)
                            direct.result *= float(volumeScatterMisWeight(medium,sample,parentRay.dir(),
                                direct.phaseSample.w,direct.phaseSample.pdf,
                                light.directPdf(_threadId,direct.lightData,direct.lightInfo,sample.p)));
                    }
                }
            }
            direct.stage = Stage::Finished;
        }
    }
    direct.result = (direct.firstResult + direct.result)*direct.lightWeight;
    return true;
}

Vec3f TraceBase::attenuatedEmission(PathSampleGenerator &sampler,
                         const Primitive &light,
                         const Medium *medium,
                         float expectedDist,
                         IntersectionTemporary &data,
                         IntersectionInfo &info,
                         int bounce,
                         bool startsOnSurface,
                         Ray &ray,
                         Medium::MediumState* mediumState,
                         Vec3f *transmittance)
{
    using D = PathTraceDiagnostics;
    size_t diagnosticIndex = 0;
    if (_pathDiagnostics)
        diagnosticIndex = _pathDiagnostics->add("connection", {{"position", D::vector(ray.pos())},
            {"outgoing", D::vector(ray.dir())}, {"bounce", bounce},
            {"strategy", expectedDist < 0.0f ? "scatter_sample" : "light_sample"},
            {"light", light.name()}, {"infinite_light", light.isInfinite()}, {"from_surface", startsOnSurface}});
    CONSTEXPR float fudgeFactor = 1.0f + 1e-3f;

    if (light.isDirac()) {
        ray.setFarT(expectedDist);
    } else {
        if (!light.intersect(ray, data) || ray.farT()*fudgeFactor < expectedDist) {
            if (_pathDiagnostics) _pathDiagnostics->events[diagnosticIndex]["status"] = "missed_selected_light";
            return Vec3f(0.0f);
        }
    }
    info.p = ray.pos() + ray.dir()*ray.farT();
    info.w = ray.dir();
    light.intersectionInfo(data, info);
    if (_pathDiagnostics && !light.isInfinite())
        _pathDiagnostics->events[diagnosticIndex]["endpoint"] = D::vector(info.p);

    Vec3f shadow = generalizedShadowRay(sampler, ray, medium, &light, startsOnSurface, true, bounce, mediumState);
    if (_pathDiagnostics) {
        auto &event = _pathDiagnostics->events[diagnosticIndex];
        event["transmittance"] = D::vector(shadow);
        event["status"] = shadow == 0.0f ? "zero_transmittance" : "connected";
    }
    if (transmittance)
        *transmittance = shadow;
    if (shadow == 0.0f)
        return Vec3f(0.0f);

    return shadow*light.evalDirect(data, info);
}

bool TraceBase::volumeLensSample(const Camera &camera,
                                 PathSampleGenerator &sampler,
                                 MediumSample &mediumSample,
                                 const Medium::MediumState &mediumState,
                                 const Medium *medium,
                                 int bounce,
                                 const Ray &parentRay,
                                 Vec3f &weight,
                                 Vec2f &pixel)
{
    LensSample lensSample;
    if (!camera.sampleDirect(mediumSample.p, sampler, lensSample))
        return false;

    auto shadowState=mediumState;
    Vec3f f = mediumSample.phase->evalConnection(sampler, parentRay.dir(), lensSample.d,
                                                 mediumSample, shadowState.pathContext);
    if (f == 0.0f)
        return false;

    Ray ray = parentRay.scatter(mediumSample.p, lensSample.d, 0.0f);
    ray.setPrimaryRay(false);
    ray.setFarT(lensSample.dist);


    Vec3f transmittance = generalizedShadowRay(sampler, ray, medium, nullptr, false, true, bounce, &shadowState);
    if (transmittance == 0.0f)
        return false;

    weight = f*transmittance*lensSample.weight;
    pixel = lensSample.pixel;

    return true;
}

bool TraceBase::surfaceLensSample(const Camera &camera,
                                  SurfaceScatterEvent &event,
                                  const Medium *medium,
                                  int bounce,
                                  const Ray &parentRay,
                                  Vec3f &weight,
                                  Vec2f &pixel)
{
    LensSample sample;
    if (!camera.sampleDirect(event.info->p, *event.sampler, sample))
        return false;

    event.wo = event.frame.toLocal(sample.d);
    if (!isConsistent(event, sample.d))
        return false;

    bool geometricBackside = (sample.d.dot(event.info->Ng) < 0.0f);
    medium = event.info->primitive->selectMedium(medium, geometricBackside);

    event.requestedLobe = BsdfLobes::AllButSpecular;

    Vec3f f = event.info->bsdf->eval(event, true);
    if (f == 0.0f)
        return false;

    Ray ray = parentRay.scatter(event.info->p, sample.d, event.info->epsilon);
    ray.setPrimaryRay(false);
    ray.setFarT(sample.dist);

    Vec3f transmittance = generalizedShadowRay(*event.sampler, ray, medium, nullptr, true, true, bounce, nullptr);
    if (transmittance == 0.0f)
        return false;

    weight = f*transmittance*sample.weight;
    pixel = sample.pixel;

    return true;
}

Vec3f TraceBase::lightSample(const Primitive &light,
                             SurfaceScatterEvent &event,
                             Medium::MediumState* mediumState,
                             const Medium *medium,
                             int bounce,
                             const Ray &parentRay,
                             Vec3f *transmittance)
{
    LightSample sample;
    if (!light.sampleDirect(_threadId, event.info->p, *event.sampler, sample))
        return Vec3f(0.0f);

    event.wo = event.frame.toLocal(sample.d);
    if (!isConsistent(event, sample.d))
        return Vec3f(0.0f);

    bool geometricBackside = (sample.d.dot(event.info->Ng) < 0.0f);
    medium = event.info->primitive->selectMedium(medium, geometricBackside);

    event.requestedLobe = BsdfLobes::AllButSpecular;

    Vec3f f = event.info->bsdf->eval(event, false);
    if (f == 0.0f)
        return Vec3f(0.0f);

    Ray ray = parentRay.scatter(event.info->p, sample.d, event.info->epsilon);
    ray.setPrimaryRay(false);

    IntersectionTemporary data;
    IntersectionInfo info;
    Medium::MediumState mediumStateReplicate;
    mediumStateReplicate = *mediumState;
    beginSurfaceShadow(medium,mediumStateReplicate);
    Vec3f e = attenuatedEmission(*event.sampler, light, medium, sample.dist, data, info, bounce, true, ray, &mediumStateReplicate, transmittance);
    if (e == 0.0f)
        return Vec3f(0.0f);

    Vec3f lightF = f*e/sample.pdf;

    if (!light.isDirac())
        lightF *= SampleWarp::powerHeuristic(sample.pdf, event.info->bsdf->pdf(event));

    return lightF;
}

Vec3f TraceBase::bsdfSample(const Primitive &light,
                            SurfaceScatterEvent &event,
                            Medium::MediumState* mediumState,
                            const Medium *medium,
                            int bounce,
                            const Ray &parentRay)
{
    event.requestedLobe = BsdfLobes::AllButSpecular;
    if (!event.info->bsdf->sample(event, false))
        return Vec3f(0.0f);
    if (event.weight == 0.0f)
        return Vec3f(0.0f);

    Vec3f wo = event.frame.toGlobal(event.wo);
    if (!isConsistent(event, wo))
        return Vec3f(0.0f);

    bool geometricBackside = (wo.dot(event.info->Ng) < 0.0f);
    medium = event.info->primitive->selectMedium(medium, geometricBackside);

    Ray ray = parentRay.scatter(event.info->p, wo, event.info->epsilon);
    ray.setPrimaryRay(false);

    IntersectionTemporary data;
    IntersectionInfo info;
    Medium::MediumState mediumStateReplicate;
    mediumStateReplicate = *mediumState;
    beginSurfaceShadow(medium,mediumStateReplicate);
    Vec3f e = attenuatedEmission(*event.sampler, light, medium, -1.0f, data, info, bounce, true, ray, &mediumStateReplicate, nullptr);

    if (e == Vec3f(0.0f))
        return Vec3f(0.0f);

    Vec3f bsdfF = e*event.weight;

    bsdfF *= SampleWarp::powerHeuristic(event.pdf, light.directPdf(_threadId, data, info, event.info->p));

    return bsdfF;
}

bool TraceBase::sampleMediumDistance(PathSampleGenerator &sampler,const Ray &ray,const Medium *medium,
    Medium::MediumState &state,MediumSample &sample,int bounce,bool enableDirect,Vec3f &directEmission)
{
    // A reused sample must not carry the previous medium's normal law.
    sample.eventContext.reset();
    directEmission=Vec3f(0.f);
    const auto *ellipsoid=dynamic_cast<const PoissonEllipsoidMedium *>(medium);
    if (!ellipsoid || !enableDirect || bounce>=_settings.maxBounces-1 || _scene->lights().empty())
        return medium->sampleDistance(sampler,ray,state,sample);
    const auto illuminate=[&](const LocalEllipsoid::Candidate &candidate) {
        const Vec3f p(float(candidate.position.x()),float(candidate.position.y()),float(candidate.position.z()));
        float lightWeight;
        const Primitive *light=chooseLight(sampler,p,lightWeight);
        if (!light) return;
        LightSample ls;
        if (!light->sampleDirect(_threadId,p,sampler,ls) || !(ls.pdf>0)) return;
        double scatterDensity;
        const Vec3f f=ellipsoid->candidateScattering(candidate,ray.dir(),ls.d,scatterDensity);
        if (f==0.f) return;
        auto shadowState=state;
        shadowState.advance();
        // A light candidate is a virtual real collision even if the main
        // path subsequently rejects it. Its outgoing flight has the particle
        // origin law, independently of the incoming flight's latent scale.
        ellipsoid->beginFlight(shadowState,PoissonEllipsoidMedium::FlightOrigin::ParticleCollision);
        ++shadowState.info.pixelSampleSegment.w();
        Ray shadow=ray.scatter(p,ls.d,0.f);
        shadow.setPrimaryRay(false);
        IntersectionTemporary lightData;
        IntersectionInfo lightInfo;
        const Vec3f e=attenuatedEmission(sampler,*light,medium,ls.dist,lightData,lightInfo,
            bounce+1,false,shadow,&shadowState,nullptr);
        if (e==0.f) return;
        const double mis=light->isDirac() ? 1.0 : LocalEllipsoid::Model::misWeight(ls.pdf,scatterDensity);
        directEmission+=f*e*float(lightWeight*mis/ls.pdf);
    };
    return ellipsoid->sampleDistance(sampler,ray,state,sample,illuminate);
}

double TraceBase::volumeScatterMisWeight(const Medium *medium,const MediumSample &sample,
        const Vec3f &travel,const Vec3f &outgoing,double phasePdf,float lightPdf) const
{
    const auto *ellipsoid=dynamic_cast<const PoissonEllipsoidMedium *>(medium);
    if (ellipsoid && ellipsoid->hasCandidateLighting(sample)) {
        // Compete using K(direction)/selectedCandidateRate.
        // This is an intensity ratio, not a normalized phase PDF. Its complementary
        // light weight was applied at ALL selected candidates, including nulls.
        return LocalEllipsoid::Model::misWeight(
            ellipsoid->candidateDirectionPdf(sample,travel,outgoing),lightPdf);
    }
    if (sample.phase->isSpecular() && sample.sparseConv1DSamplingScheme==SparseConv1DSamplingScheme::UNI)
        return 1;
    return SampleWarp::powerHeuristic(phasePdf,lightPdf);
}

Vec3f TraceBase::volumeLightSample(PathSampleGenerator &sampler,
                    MediumSample &mediumSample,
                    Medium::MediumState* mediumState,
                    const Primitive &light,
                    const Medium *medium,
                    int bounce,
                    const Ray &parentRay)
{
    if (mediumSample.phase->isSpecular() && mediumSample.sparseConv1DSamplingScheme == SparseConv1DSamplingScheme::UNI)
        return Vec3f(0.f);

    LightSample lightSample;
    if (!light.sampleDirect(_threadId, mediumSample.p, sampler, lightSample))
        return Vec3f(0.0f);

    Medium::MediumState mediumStateCorrectNormal = *mediumState;
    Vec3f f = mediumSample.phase->evalConnection(sampler, parentRay.dir(), lightSample.d, mediumSample, mediumStateCorrectNormal.pathContext);
    if (f == 0.0f)
        return Vec3f(0.0f);

    Ray ray = parentRay.scatter(mediumSample.p, lightSample.d, 0.0f);
    ray.setPrimaryRay(false);

    IntersectionTemporary data;
    IntersectionInfo info;
    if (mediumSample.phase->isSpecular()) {
        mediumStateCorrectNormal.lastAniso = Vec3d(mediumSample.phase->evalGrad(parentRay.dir(), lightSample.d, mediumSample));
    }
    Vec3f e = attenuatedEmission(sampler, light, medium, lightSample.dist, data, info, bounce, false, ray, &mediumStateCorrectNormal, nullptr);
    if (e == 0.0f)
        return Vec3f(0.0f);

    Vec3f lightF = f*e/lightSample.pdf;

    bool disableMIS = lightOnlyVolumeEstimate(medium,mediumSample) ||
        (mediumSample.phase->isSpecular() && mediumSample.sparseConv1DSamplingScheme == SparseConv1DSamplingScheme::NEE);
    if (!light.isDirac() && !disableMIS) {
        lightF *= SampleWarp::powerHeuristic(lightSample.pdf, mediumSample.phase->pdf(parentRay.dir(), lightSample.d, mediumSample));
    }

    return lightF;
}

Vec3f TraceBase::volumePhaseSample(const Primitive &light,
                    PathSampleGenerator &sampler,
                    MediumSample &mediumSample,
                    Medium::MediumState* mediumState,
                    const Medium *medium,
                    int bounce,
                    const Ray &parentRay)
{
    if (mediumSample.phase->isSpecular() && mediumSample.sparseConv1DSamplingScheme == SparseConv1DSamplingScheme::NEE)
        return Vec3f(0.f);

    PhaseSample phaseSample;
    if (!mediumSample.phase->sample(sampler, parentRay.dir(), mediumSample, phaseSample))
        return Vec3f(0.0f);

    Ray ray = parentRay.scatter(mediumSample.p, phaseSample.w, 0.0f);
    ray.setPrimaryRay(false);

    IntersectionTemporary data;
    IntersectionInfo info;
    auto branchState = *mediumState;
    if (phaseSample.pathContext) branchState.pathContext = phaseSample.pathContext;
    Vec3f e = attenuatedEmission(sampler, light, medium, -1.0f, data, info, bounce, false, ray, &branchState, nullptr);

    if (e == Vec3f(0.0f))
        return Vec3f(0.0f);

    Vec3f phaseF = e*phaseSample.weight;

    if (!phaseSample.sampledDelta)
        phaseF *= float(volumeScatterMisWeight(medium,mediumSample,parentRay.dir(),phaseSample.w,
            phaseSample.pdf,light.directPdf(_threadId,data,info,mediumSample.p)));

    return phaseF;
}

Vec3f TraceBase::sampleDirect(const Primitive &light,
                              SurfaceScatterEvent &event,
                              Medium::MediumState* mediumState,
                              const Medium *medium,
                              int bounce,
                              const Ray &parentRay,
                              Vec3f *transmittance)
{
    Vec3f result(0.0f);

    if (event.info->bsdf->lobes().isPureSpecular() || event.info->bsdf->lobes().isForward())
        return Vec3f(0.0f);
    
    result += lightSample(light, event, mediumState, medium, bounce, parentRay, transmittance);
    if (!light.isDirac())
        result += bsdfSample(light, event, mediumState, medium, bounce, parentRay);

    return result;
}

Vec3f TraceBase::volumeSampleDirect(const Primitive &light,
                    PathSampleGenerator &sampler,
                    MediumSample &mediumSample,
                    Medium::MediumState* mediumState,
                    const Medium *medium,
                    int bounce,
                    const Ray &parentRay)
{
    Vec3f result = volumeLightSample(sampler, mediumSample, mediumState, light, medium, bounce, parentRay);
    if (!light.isDirac() && !lightOnlyVolumeEstimate(medium,mediumSample))
        result += volumePhaseSample(light, sampler, mediumSample, mediumState, medium, bounce, parentRay);

    return result;
}

const Primitive *TraceBase::chooseLight(PathSampleGenerator &sampler, const Vec3f &p, float &weight)
{
    if (_scene->lights().empty())
        return nullptr;
    if (_scene->lights().size() == 1) {
        weight = 1.0f;
        return _scene->lights()[0].get();
    }

    float total = 0.0f;
    unsigned numNonNegative = 0;
    for (size_t i = 0; i < _lightPdf.size(); ++i) {
        _lightPdf[i] = _scene->lights()[i]->approximateRadiance(_threadId, p);
        if (_lightPdf[i] >= 0.0f) {
            total += _lightPdf[i];
            numNonNegative++;
        }
    }
    if (numNonNegative == 0) {
        for (size_t i = 0; i < _lightPdf.size(); ++i)
            _lightPdf[i] = 1.0f;
        total = _lightPdf.size();
    } else if (numNonNegative < _lightPdf.size()) {
        for (size_t i = 0; i < _lightPdf.size(); ++i) {
            float uniformWeight = (total == 0.0f ? 1.0f : total)/numNonNegative;
            if (_lightPdf[i] < 0.0f) {
                _lightPdf[i] = uniformWeight;
                total += uniformWeight;
            }
        }
    }
    if (total == 0.0f)
        return nullptr;
    float t = sampler.next1D()*total;
    for (size_t i = 0; i < _lightPdf.size(); ++i) {
        if (t < _lightPdf[i] || i == _lightPdf.size() - 1) {
            weight = total/_lightPdf[i];
            return _scene->lights()[i].get();
        } else {
            t -= _lightPdf[i];
        }
    }
    return nullptr;
}

const Primitive *TraceBase::chooseLightAdjoint(PathSampleGenerator &sampler, float &pdf)
{
    float u = sampler.next1D();
    int lightIdx;
    _lightSampler->warp(u, lightIdx);
    pdf = _lightSampler->pdf(lightIdx);
    return _scene->lights()[lightIdx].get();
}

Vec3f TraceBase::volumeEstimateDirect(PathSampleGenerator &sampler,
                    MediumSample &mediumSample,
                    Medium::MediumState* mediumState,
                    const Medium *medium,
                    int bounce,
                    const Ray &parentRay)
{
    float weight;
    const Primitive *light = chooseLight(sampler, mediumSample.p, weight);
    if (light == nullptr)
        return Vec3f(0.0f);
    return volumeSampleDirect(*light, sampler, mediumSample, mediumState, medium, bounce, parentRay)*weight;
}

Vec3f TraceBase::estimateDirect(SurfaceScatterEvent &event,
                                Medium::MediumState* mediumState,
                                const Medium *medium,
                                int bounce,
                                const Ray &parentRay,
                                Vec3f *transmittance)
{
    float weight;
    const Primitive *light = chooseLight(*event.sampler, event.info->p, weight);
    if (light == nullptr)
        return Vec3f(0.0f);
    return sampleDirect(*light, event, mediumState, medium, bounce, parentRay, transmittance)*weight;
}

bool TraceBase::handleVolume(PathSampleGenerator &sampler, MediumSample &mediumSample, 
                             Medium::MediumState& mediumState,
           const Medium *&medium, int bounce, bool adjoint, bool enableLightSampling,
           Ray &ray, Vec3f &throughput, Vec3f &emission, bool &wasSpecular, bool directLightingDone)
{
    using D = PathTraceDiagnostics;
    wasSpecular = !enableLightSampling;

    if (!directLightingDone && !adjoint && enableLightSampling && bounce < _settings.maxBounces - 1) {
        Medium::MediumState mediumStateBounceIncr = mediumState;
        mediumStateBounceIncr.info.pixelSampleSegment.w() += 1;
        const Vec3f emissionBefore = emission;
        emission += throughput*volumeEstimateDirect(sampler, mediumSample, &mediumStateBounceIncr, medium, bounce + 1, ray);
        recordBounceContribution(bounce + 1, emission - emissionBefore);
        if (_pathDiagnostics)
            _pathDiagnostics->add("direct_estimate", {{"position", D::vector(mediumSample.p)},
                {"bounce", bounce}, {"medium_scatter_order", _pathDiagnostics->mediumScatters + 1},
                {"surface_reflections_before", _pathDiagnostics->surfaceReflections},
                {"emission_added", D::vector(emission - emissionBefore)}});
    }

    PhaseSample phaseSample;
    if (!mediumSample.phase->sample(sampler, ray.dir(), mediumSample, phaseSample)) {
        // A lattice BSDF can legitimately reject a sampled microfacet.
        if (!dynamic_cast<const LatticeBsdfPhase *>(mediumSample.phase))
            std::cout << "Wrong normal direction in sampling phase function!\n";
        return false;
    }

    if (phaseSample.pathContext) mediumState.pathContext = phaseSample.pathContext;
    if (_pathDiagnostics) {
        ++_pathDiagnostics->mediumScatters;
        auto index = _pathDiagnostics->add("medium_scatter", {{"position", D::vector(mediumSample.p)},
            {"incoming", D::vector(ray.dir())}, {"outgoing", D::vector(phaseSample.w)},
            {"scatter_weight", D::vector(phaseSample.weight)},
            {"throughput_before", D::vector(throughput)}, {"throughput_after", D::vector(throughput*phaseSample.weight)},
            {"medium_scatter_order", _pathDiagnostics->mediumScatters}, {"bounce", bounce}});
        Vec3d gradient;
        bool observed = false;
        if (auto c=std::dynamic_pointer_cast<const ConditionalPathContext>(phaseSample.pathContext)) {
            gradient=Vec3d(c->birth.birthGradient.x(),c->birth.birthGradient.y(),c->birth.birthGradient.z());
            observed=true;
        } else if (dynamic_cast<const GaussianProcessMedium *>(medium)) {
            gradient=mediumSample.aniso;
            observed=true;
        }
        if (observed) {
            _pathDiagnostics->events[index]["gradient"]=D::vector(gradient);
            _pathDiagnostics->events[index]["normal"]=D::vector(gradient.normalized());
        }
    }
    ray = ray.scatter(mediumSample.p, phaseSample.w, 0.f);
    ray.setPrimaryRay(false);
    throughput *= phaseSample.weight;

    return true;
}

void TraceBase::beginSurface(SurfaceState &surface, SurfaceScatterEvent &event,
        const Ray &ray, Vec3f &throughput, const Medium *medium,
        Medium::MediumState &mediumState) const
{
    Vec3f transparency = event.info->bsdf->eval(event.makeForwardEvent(), false);
    float transparencyScalar = transparency.avg();
    surface.forward = event.sampler->nextBoolean(transparencyScalar);
    mediumState.startsAtScatteringSurface = !surface.forward;
    if (surface.forward) {
        surface.wo = ray.dir();
        event.pdf = transparencyScalar;
        event.weight = transparency/transparencyScalar;
        event.sampledLobe = BsdfLobes::ForwardLobe;
        throughput *= event.weight;
    } else if (const auto *conditional = dynamic_cast<const GlobalConditionalMedium *>(medium)) {
        // Apply one surface policy before direct-light branches copy the state
        // and before BSDF continuation. Forward boundaries keep their context.
        conditional->prepareNonGpSurface(*event.sampler, event.info->p, ray.dir(), mediumState);
    }
}

bool TraceBase::finishSurface(SurfaceState &surface, SurfaceScatterEvent &event,
        IntersectionTemporary &data, IntersectionInfo &info, const Medium *&medium,
        int bounce, bool adjoint, bool enableLightSampling, Ray &ray,
        Vec3f &throughput, Vec3f &emission, bool &wasSpecular,
        Medium::MediumState &mediumState) const
{
    if (!surface.forward) {
        if (!adjoint && info.primitive->isEmissive() && bounce >= _settings.minBounces) {
            if (!enableLightSampling || wasSpecular || !info.primitive->isSamplable()) {
                const Vec3f emissionBefore = emission;
                emission += info.primitive->evalDirect(data, info)*throughput;
                recordBounceContribution(bounce, emission - emissionBefore);
            }
        }
        event.requestedLobe = BsdfLobes::AllLobes;
        if (!info.bsdf->sample(event, adjoint))
            return false;
        surface.wo = event.frame.toGlobal(event.wo);
        if (!isConsistent(event, surface.wo))
            return false;
        throughput *= event.weight;
        wasSpecular = event.sampledLobe.hasSpecular();
        if (!wasSpecular)
            ray.setPrimaryRay(false);
    }
    Vec3f wi = event.frame.toGlobal(event.wi);
    bool geometricBackside = (surface.wo.dot(info.Ng) < 0.0f);
    const Medium *previousMedium = medium;
    medium = info.primitive->selectMedium(medium, geometricBackside);
    if (mediumState.pathContext ? medium != previousMedium : geometricBackside != (wi.dot(info.Ng) < 0.0f))
        mediumState.reset();
    mediumState.startsAtScatteringSurface = !surface.forward;
    if (!surface.forward)
        beginEllipsoidSurfaceFlight(medium,mediumState);
    ray = ray.scatter(ray.hitpoint(), surface.wo, info.epsilon);
    return true;
}

bool TraceBase::handleSurface(SurfaceScatterEvent &event, IntersectionTemporary &data,
        IntersectionInfo &info, const Medium *&medium, int bounce, bool adjoint,
        bool enableLightSampling, Ray &ray, Vec3f &throughput, Vec3f &emission,
        bool &wasSpecular, Medium::MediumState &mediumState, Vec3f *transmittance)
{
    SurfaceState surface;
    beginSurface(surface, event, ray, throughput, medium, mediumState);
    if (!surface.forward && !adjoint && enableLightSampling && bounce < _settings.maxBounces - 1) {
        Medium::MediumState mediumStateBounceIncr = mediumState;
        mediumStateBounceIncr.info.pixelSampleSegment.w() += 1;
        const Vec3f emissionBefore = emission;
        emission += estimateDirect(event, &mediumStateBounceIncr, medium, bounce + 1,
            ray, transmittance)*throughput;
        recordBounceContribution(bounce + 1, emission - emissionBefore);
    }
    return finishSurface(surface, event, data, info, medium, bounce, adjoint,
        enableLightSampling, ray, throughput, emission, wasSpecular, mediumState);
}

void TraceBase::handleInfiniteLights(IntersectionTemporary &data,
        IntersectionInfo &info, bool enableLightSampling, Ray &ray,
        Vec3f throughput, bool wasSpecular, Vec3f &emission)
{
    if (_scene->intersectInfinites(ray, data, info)) {
        if (!enableLightSampling || wasSpecular || !info.primitive->isSamplable())
            emission += throughput*info.primitive->evalDirect(data, info);
    }
}

}

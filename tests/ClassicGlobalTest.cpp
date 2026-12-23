#include "media/ClassicGlobalMedium.hpp"
#include "media/GlobalConditionalMedium.hpp"
#include "math/ClassicGlobalMath.hpp"
#include "io/JsonDocument.hpp"
#include "io/Scene.hpp"
#include "sampling/IndependentPathSampler.hpp"
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>
#if OPENVDB_AVAILABLE
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#endif
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace Tungsten;
namespace {
constexpr double Pi = 3.14159265358979323846;
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}
void close(double actual, double expected, double tolerance, const char *message)
{
    if (!(std::abs(actual-expected) <= tolerance)) {
        std::cerr << message << ": " << actual << " vs " << expected << '\n';
        throw std::runtime_error(message);
    }
}
std::shared_ptr<ClassicGlobalMedium> loadMedium(const std::string &json)
{
    JsonDocument document(Path("classic-global-test.json"), json);
    Scene scene;
    auto medium = std::dynamic_pointer_cast<ClassicGlobalMedium>(scene.fetchMedium(document));
    require(bool(medium), "factory registration");
    medium->loadResources();
    medium->prepareForRender();
    return medium;
}
std::shared_ptr<ClassicGlobalMedium> makeMedium(const std::string &mean, const std::string &extra = "",
        const std::string &material = R"({"force_unit_fresnel":true})", const std::string &type = "classic_global")
{
    const std::string json = "{\"type\":\"" + type + R"(","gaussian_process":{
        "type":"standard","mean":)" + mean + R"(,
        "covariance":{"type":"squared_exponential","sigma":1,"lengthScale":1}},
        "material":)" + material + extra + "}";
    return loadMedium(json);
}
void coefficients()
{
    close(ClassicGlobal::density(0.0, 2.0), std::sqrt(2.0/Pi)/2.0, 1e-14, "density at zero");
    close(ClassicGlobal::density(-40.0, 1.0), 40.024968847207264, 1e-12, "stable density tail");
    // High-precision integral fixtures, not obtained from the implementation.
    close(ClassicGlobal::logPositiveMoment(1, -10.0, 1.0), -55.553122036122355, 1e-11, "first tail moment");
    close(ClassicGlobal::logPositiveMoment(3, -10.0, 1.0), -58.432500457047366, 1e-10, "third tail moment");
    auto m = makeMedium(R"({"type":"linear","direction":[0,0,1],"scale":2})");
    close(m->meanGradient(Vec3d(0.0)).z(), 2.0, 0.0, "global gradient must retain magnitude");
    const double expectedArea = 2.0*0.5*std::erfc(-2.0/std::sqrt(2.0)) + std::exp(-2.0)/std::sqrt(2.0*Pi);
    close(m->extinction(Vec3d(0.0), Vec3d(0.0,0.0,-1.0)), std::sqrt(2.0/Pi)*expectedArea, 1e-12, "directional extinction");
    require(m->extinction(Vec3d(0.0), Vec3d(0.0,0.0,-1.0)) > 100*m->extinction(Vec3d(0.0), Vec3d(0.0,0.0,1.0)), "extinction depends on direction");
    rapidjson::Document doc;
    auto value = m->toJson(doc.GetAllocator());
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    value.Accept(writer);
    JsonDocument roundTrip(Path("classic-global-roundtrip.json"), buffer.GetString());
    Scene scene;
    auto copy = std::dynamic_pointer_cast<ClassicGlobalMedium>(scene.fetchMedium(roundTrip));
    copy->loadResources(); copy->prepareForRender();
    close(copy->extinction(Vec3d(0.0), Vec3d(0.0,0.0,-1.0)), m->extinction(Vec3d(0.0), Vec3d(0.0,0.0,-1.0)), 0.0, "round trip");
}
void kernelGradientMode()
{
    auto make=[](const std::string &options) {
        return loadMedium(R"({"type":"classic_global","gaussian_process":{"type":"standard",
            "mean":{"type":"linear","direction":[0,0,1],"scale":2},
            "covariance":{"type":"proc_nonstationary","multiResolutionGrid":true,
                "cov":{"type":"squared_exponential","sigma":1,"lengthScale":0.5},
                "var":{"type":"noise","noise":"left_right","min":0.5,"max":1,"start":0,"end":1},
                "ls":{"type":"noise","noise":"bottom_top","min":0.5,"max":2,"start":0,"end":1}}})"+options+"}");
    };
    const auto full=make(R"(,"kernel_gradient_mode":"full")");
    const auto frozen=make(R"(,"kernel_gradient_mode":"frozen")");
    const Vec3d p(.25,.5,.125);
    const auto a=full->pointStatistics(p), b=frozen->pointStatistics(p), d=make("")->pointStatistics(p);
    require(a.gradientMean==d.gradientMean && a.gradientCovariance==d.gradientCovariance,
            "full kernel gradients are the default");
    require(b.sigma==a.sigma && b.normalizedMean==a.normalizedMean,"freeze only kernel derivatives");
    require(a.gradientMean.x()!=0 && (b.gradientMean-Eigen::Vector3d(0,0,2/b.sigma)).norm()<1e-10,
            "frozen procedural amplitude retains the SDF gradient");
    // Only the Y component of the full covariance includes the width derivative.
    require(a.gradientCovariance(1,1)>a.gradientCovariance(0,0) &&
            (b.gradientCovariance-a.gradientCovariance(0,0)*Eigen::Matrix3d::Identity()).norm()<1e-10,
            "frozen procedural length retains the single-scale variance");
    rapidjson::Document doc;
    require(!full->toJson(doc.GetAllocator()).HasMember("kernel_gradient_mode"),"omit full kernel mode");
    const auto saved=frozen->toJson(doc.GetAllocator());
    require(saved.HasMember("kernel_gradient_mode") && std::string(saved["kernel_gradient_mode"].GetString())=="frozen" &&
            !saved.HasMember("sdf_gradient_mode"),"serialize kernel mode independently of SDF mode");
    bool rejected=false;
    try { make(R"(,"kernel_gradient_mode":"invalid")"); }
    catch (const std::exception &) { rejected=true; }
    require(rejected,"reject invalid kernel gradient mode");
}
void flights()
{
    auto m = makeMedium(R"({"type":"linear","direction":[0,0,1]})");
    IndependentPathSampler rng(481, false);
    // Deliberately non-unit ray: geometry parameter t and physical distance
    // differ. The finite endpoint represents the nearest triangle.
    const Ray ray(Vec3f(0.0f,0.0f,1.0f), Vec3f(0.0f,0.0f,-2.0f), 0.125f, 0.875f);
    const double area = std::exp(-0.5)/std::sqrt(2.0*Pi) + 0.5*std::erfc(-1.0/std::sqrt(2.0));
    const double cdfStart = 0.5*std::erfc(-0.75/std::sqrt(2.0));
    const double cdfEnd = 0.5*std::erfc(0.75/std::sqrt(2.0));
    const double expectedT = std::exp(-area*std::log(cdfStart/cdfEnd));
    int exits = 0;
    double tr = 0.0;
    constexpr int count = 40000;
    for (int i = 0; i < count; ++i) {
        rng.startPath(0, i);
        Medium::MediumState state{}; state.reset();
        MediumSample s{};
        require(m->sampleDistance(rng, ray, state, s), "sampleDistance failed");
        require(s.t >= ray.nearT() && s.t <= ray.farT(), "event escaped finite segment");
        close(s.weight.x(), 1.0, 0.0, "delta tracking weight");
        if (s.exited) { ++exits; close(s.t, ray.farT(), 0.0, "surface endpoint"); }
        tr += m->transmittance(rng, ray, false, true, &state).x();
    }
    close(double(exits)/count, expectedT, 0.009, "free-flight survival vs analytic integral");
    close(tr/count, expectedT, 0.009, "ratio tracking vs analytic integral");
    Medium::MediumState state{}; state.reset();
    MediumSample s{};
    const Ray empty(Vec3f(0.0f), Vec3f(0.0f,0.0f,1.0f), 0.5f, 0.5f);
    m->sampleDistance(rng, empty, state, s);
    require(s.exited && state.bounce == 0, "zero segment produces no collision");
    close(m->transmittance(rng, empty, true, true, &state).x(), 1.0, 0.0, "empty transmittance");
    const Ray shortExit(Vec3f(0.0f), Vec3f(0.0f,0.0f,1.0f), 0.001f, 0.00001f);
    m->sampleDistance(rng, shortExit, state, s);
    require(s.exited && s.t == shortExit.farT(), "boundary exit inside geometry epsilon");
    bool rejected = false;
    try { m->transmittance(rng, Ray(Vec3f(0.0f), Vec3f(0.0f,0.0f,1.0f)), false, false, &state); }
    catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "unbounded segment must be rejected");
    rejected = false;
    try { m->pdf(rng, ray, false, true); } catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "unsupported distance PDF must not silently return 1");
    std::cout << "flight survival=" << double(exits)/count << ", transmittance=" << tr/count << ", expected=" << expectedT << '\n';
}
void phase()
{
    const Eigen::Vector3d mean(0.2, -0.1, 0.8);
    Eigen::Matrix3d c;
    c << 0.7,0.1,0.05, 0.1,0.9,-0.1, 0.05,-0.1,0.6;
    ClassicGlobal::GaussianNdf ndf(c);
    IndependentPathSampler rng(7383, false);
    for (const Eigen::Vector3d &w : {Eigen::Vector3d(0,0,-1), Eigen::Vector3d(0,0,1), Eigen::Vector3d(1,0,0)}) {
        Eigen::Vector3d integrated = Eigen::Vector3d::Zero(), sampled = Eigen::Vector3d::Zero();
        double mass = 0.0;
        constexpr int nz = 100, nphi = 160, count = 30000;
        for (int z = 0; z < nz; ++z) for (int p = 0; p < nphi; ++p) {
            const double cosine = -1.0 + 2.0*(z+0.5)/nz, phi = 2.0*Pi*(p+0.5)/nphi;
            const double sine = std::sqrt(1.0-cosine*cosine);
            const Eigen::Vector3d wo(sine*std::cos(phi), sine*std::sin(phi), cosine);
            const double prob = ndf.phasePdf(mean,w,wo)*4.0*Pi/(nz*nphi);
            mass += prob; integrated += prob*wo;
        }
        for (int i = 0; i < count; ++i) {
            rng.startPath(0, i);
            const Eigen::Vector3d n = ndf.sampleVisibleNormal(mean,w,rng);
            require(w.dot(n) < 0.0, "visible normal support");
            sampled += w - 2.0*w.dot(n)*n;
        }
        close(mass, 1.0, 0.002, "phase PDF normalization");
        require((sampled/count - integrated).norm() < 0.018, "VNDF samples disagree with integrated phase PDF");
    }
    auto m = makeMedium(R"({"type":"linear","direction":[0,0,1]})");
    MediumSample ms{}; ms.p = Vec3f(0.0f);
    const auto *p = m->phaseFunction(ms.p);
    for (int i = 0; i < 500; ++i) {
        rng.startPath(1, i);
        PhaseSample s;
        require(p->sample(rng, Vec3f(0.0f,0.0f,-1.0f), ms, s), "phase sample");
        close(s.weight.x(), 1.0, 0.0, "unit-Fresnel furnace weight");
        close(p->eval(Vec3f(0.0f,0.0f,-1.0f), s.w, ms).x(), s.pdf, 1e-6, "phase eval/pdf consistency");
    }
}
void mirrorMaterial()
{
    auto mirror = makeMedium(R"({"type":"linear","direction":[0,0,1]})", "",
        R"({"type":"mirror","albedo":[0.15,0.8,0.5]})");
    auto white = makeMedium(R"({"type":"linear","direction":[0,0,1]})");
    const Vec3f albedo(0.15f, 0.8f, 0.5f);
    MediumSample ms{}; ms.p = Vec3f(0.0f);
    const auto *phase = mirror->phaseFunction(ms.p);
    IndependentPathSampler rng(917, false);
    for (const Vec3f &wi : {Vec3f(0.0f,0.0f,-1.0f), Vec3f(1.0f,0.0f,0.0f), Vec3f(0.0f,0.0f,1.0f)}) {
        close(mirror->extinction(Vec3d(ms.p), Vec3d(wi)), white->extinction(Vec3d(ms.p), Vec3d(wi)),
              0.0, "mirror material must not change free-flight law");
        for (int i = 0; i < 200; ++i) {
            rng.startPath(0, i);
            PhaseSample s;
            require(phase->sample(rng, wi, ms, s), "mirror phase sampling");
            const Vec3f energy = phase->eval(wi, s.w, ms);
            close(s.pdf, white->phaseFunction(ms.p)->pdf(wi, s.w, ms), 0.0, "mirror keeps VNDF PDF");
            for (int channel = 0; channel < 3; ++channel) {
                close(s.weight[channel], albedo[channel], 0.0, "mirror tint at every angle");
                close(energy[channel], albedo[channel]*s.pdf, 1e-6, "mirror NEE eval/sample agreement");
            }
        }
    }
    rapidjson::Document document;
    auto value = mirror->toJson(document.GetAllocator());
    require(std::string(value["material"]["type"].GetString()) == "mirror", "serialize mirror type");
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    value.Accept(writer);
    JsonDocument json(Path("classic-global-mirror-roundtrip.json"), buffer.GetString());
    Scene scene;
    auto copy = std::dynamic_pointer_cast<ClassicGlobalMedium>(scene.fetchMedium(json));
    copy->loadResources(); copy->prepareForRender();
    require(copy->reflectance(0.3) == albedo, "mirror round trip preserves tint");
    // Existing configs without material.type must retain conductor Fresnel.
    auto conductor = makeMedium(R"({"type":"homogeneous"})", "", R"({"eta":[0.2,0.9,1.1],"k":[3.9,2.5,2.2]})");
    const double f0 = ((0.2-1)*(0.2-1)+3.9*3.9)/((0.2+1)*(0.2+1)+3.9*3.9);
    close(conductor->reflectance(1.0).x(), f0, 1e-7, "legacy conductor normal-incidence Fresnel");
    close(conductor->reflectance(0.0).x(), 1.0, 0.0, "legacy conductor grazing Fresnel");
}

void diffuseMaterial()
{
    for(const std::string type : {"classic_global","global_conditional"}) {
        auto m=makeMedium(R"({"type":"linear","direction":[0,0,1]})", "",
                          R"({"type":"lambert","albedo":0.7})",type);
        IndependentPathSampler rng(9017,false);
        const Vec3f wi(0.0f,0.0f,-1.0f);
        const Ray ray(Vec3f(0.0f,0.0f,3.0f),wi,0,6);
        MediumSample event{};
        for(int i=0;i<100;++i) {
            rng.startPath(0,i);
            Medium::MediumState state{}; state.reset();
            require(m->sampleDistance(rng,ray,state,event),"diffuse flight");
            if(!event.exited) break;
        }
        require(!event.exited && event.aniso.dot(Vec3d(wi))<0,"sampled visible diffuse normal");
        const auto n=event.aniso.normalized();
        const auto *phase=event.phase;
        double mass=0;
        constexpr int nz=100,np=200;
        for(int iz=0;iz<nz;++iz) for(int ip=0;ip<np;++ip) {
            const double z=-1+2*(iz+.5)/nz,phi=2*Pi*(ip+.5)/np;
            const double r=std::sqrt(1-z*z);
            const Vec3f wo(float(r*std::cos(phi)),float(r*std::sin(phi)),float(z));
            mass+=phase->pdf(wi,wo,event)*4*Pi/(nz*np);
        }
        close(mass,1,2e-4,"observed-normal diffuse PDF integrates to one");
        Vec3d average(0.0);
        for(int i=0;i<10000;++i) {
            rng.startPath(1,i);
            PhaseSample s{};
            require(phase->sample(rng,wi,event,s),"diffuse direction sample");
            require(Vec3d(s.w).dot(n)>0,"diffuse positive hemisphere");
            close(s.weight.x(),.7,1e-7,"diffuse albedo throughput");
            close(phase->eval(wi,s.w,event).x(),.7*s.pdf,1e-7,"diffuse eval/pdf");
            close(s.pdf,phase->pdf(wi,s.w,event),0,"diffuse continuation MIS PDF");
            average+=Vec3d(s.w);
            std::shared_ptr<const MediumPathContext> connection;
            const auto value=phase->evalConnection(rng,wi,s.w,event,connection);
            close(value.x(),phase->eval(wi,s.w,event).x(),0,"diffuse NEE value");
            if(type=="global_conditional") {
                for(const auto &context : {s.pathContext,connection}) {
                    const auto *c=dynamic_cast<const ConditionalPathContext *>(context.get());
                    require(c && c->owner==m.get(),"diffuse conditional branch context");
                    const auto &g=c->birth.birthGradient;
                    require(g.x()==event.aniso.x() && g.y()==event.aniso.y() && g.z()==event.aniso.z(),
                            "NEE and continuation must keep the same full collision gradient");
                    require(c->birth.direction.dot(g)>0,"diffuse outward conditional birth");
                }
            }
        }
        require((average/10000-n*(2./3)).length()<.025,"cosine sample first moment");
        rapidjson::Document document;
        const auto saved=m->toJson(document.GetAllocator());
        require(std::string(saved["material"]["type"].GetString())=="lambert","diffuse material serialization");
        std::cout<<type<<": diffuse normalization, cosine moment, NEE/MIS and birth observation passed\n";
    }
}
#if OPENVDB_AVAILABLE
void gridNonstationary(const std::filesystem::path &directory)
{
    const auto path = directory / "classic-global-parameters.vdb";
    auto mean = openvdb::FloatGrid::create(0.0f), amp = openvdb::FloatGrid::create(0.0f);
    mean->setName("mean");
    amp->setName("variance");
    auto m = mean->getAccessor(), a = amp->getAccessor();
    for (int z=0; z<32; ++z) for (int y=0; y<12; ++y) for (int x=0; x<24; ++x) {
        const openvdb::Coord node(x,y,z);
        m.setValue(node, (z-12.5f)*0.5f);
        a.setValue(node, z>=20 ? 0.0f : float(x+4));
    }
    openvdb::io::File file(path.string());
    file.write(openvdb::GridPtrVec{mean,amp}); file.close();
    auto grid = [&](const std::string &channel) {
        return R"({"type":"vdb","file":")"+path.generic_string()+R"(","density_name":")"+channel+
            R"(","emission_name":"","interpolate":"linear","normalize_size":false,"request_sdf":false,
                 "integration_method":"raymarching","transform":{"scale":0.25}})";
    };
    auto make = [&](const std::string &options) {
        return loadMedium(R"({"type":"classic_global","gaussian_process":{"type":"standard",
            "mean":{"type":"tabulated","grid":)"+grid("mean")+R"(},
            "covariance":{"type":"grid_nonstationary","scale":0.00390625,"grid":)"+grid("variance")+R"(,
              "cov":{"type":"squared_exponential","sigma":0.5,"lengthScale":0.5},
              "surf_vol_amp_separate":true,"surf_vol_amp_thresh":0.0625,
              "surf_amp_scale":0.5,"vol_amp_scale":1,"surf_ls_scale":0.25,"vol_ls_scale":0.5}},
            "material":{"type":"mirror","albedo":1})"+options+"}");
    };
    const auto full = make("");
    const auto tree = make(R"(,"tracking_octree":true)");
    const auto plain = make(R"(,"tracking_band_mode":"exterior","tracking_octree":false)");
    const auto shell = make(R"(,"tracking_octree":true,"tracking_band_mode":"two_sided",
                               "tracking_band_sigma":2.5,"tracking_leaf_size":2)");
    const auto forward = make(R"(,"tracking_octree":true,"sdf_gradient_mode":"forward_difference")");
    const auto frozen = make(R"(,"tracking_octree":true,"tracking_band_mode":"two_sided",
                                "sdf_gradient_mode":"forward_difference","kernel_gradient_mode":"frozen")");
    constexpr double z0=3.125, sigma=12./1024., ell=0.125;
    const Vec3d center(2.0,1.5,z0), w(0.0,0.0,-1.0);
    close(full->pointStatistics(center).sigma,sigma,1e-12,"surface amplitude");
    // The positive-Z difference crosses the low clamp face at z=0.5.
    const Vec3d edge(2.0,1.5,0.4995);
    close(full->pointStatistics(edge).gradientMean.z(),0.,1e-9,"analytic slope outside clamp");
    close(forward->pointStatistics(edge).gradientMean.z(),1./sigma,1e-8,"grid statistics use forward SDF slope");
    close(frozen->pointStatistics(edge).gradientMean.z(),1./sigma,1e-8,"frozen grid honors forward SDF mode");
    close(full->pointStatistics(Vec3d(3,1.5,z0)).sigma,16./512.,1e-12,"threshold uses volume amplitude");
    close(full->extinction(Vec3d(2,1.5,5.5),w),0,0,"zero amplitude in positive exterior is vacuum");

    const auto floored=make(R"(,"grid_sigma_floor":0.015625)");
    close(floored->pointStatistics(center).sigma,1./64.,1e-12,"floor applied in physical units");

    // x=11.5 in index space straddles the two branches. Interpolate the
    // classified endpoints and differentiate in world units (4 cells/unit).
    const Vec3d p(2.875,1.5,z0+1./64.);
    const double mu=1./32., s=(15./1024.+16./512.)/2, ds=4*(16./512.-15./1024.);
    const double l=(.125+.25)/2, dl=4*(.25-.125);
    const auto jet=tree->pointStatistics(p);
    close(jet.sigma,s,1e-12,"interpolated branch amplitude");
    close(jet.normalizedMean,mu/s,1e-10,"normalized mean");
    const Eigen::Vector3d expectedMean(-mu*ds/(s*s),0,2/s);
    Eigen::Matrix3d expectedCov=Eigen::Matrix3d::Identity()/(l*l);
    expectedCov(0,0)+=1.5*dl*dl/(l*l);
    require((jet.gradientMean-expectedMean).norm()<1e-8,"amplitude derivative and world SDF gradient");
    require((jet.gradientCovariance-expectedCov).norm()<1e-8,"length derivative in conditional covariance");
    const auto fd=forward->pointStatistics(p);
    require((fd.gradientMean-expectedMean).norm()<1e-8 && (fd.gradientCovariance-expectedCov).norm()<1e-8,
            "forward SDF mode retains amplitude and length gradients");
    const auto fixed=frozen->pointStatistics(p);
    require(fixed.sigma==jet.sigma && fixed.normalizedMean==jet.normalizedMean,
            "frozen grid retains interpolated field values");
    require((fixed.gradientMean-Eigen::Vector3d(0,0,2/s)).norm()<1e-8 &&
            (fixed.gradientCovariance-Eigen::Matrix3d::Identity()/(l*l)).norm()<1e-8,
            "frozen grid omits both parameter derivatives at the split");
    const Eigen::Vector3d wi(0,0,-1), wo(0,0,1);
    const ClassicGlobal::GaussianNdf expectedNdf(expectedCov);
    close(tree->phasePdf(p,wi,wo),expectedNdf.phasePdf(expectedMean,wi,wo),1e-8,"grid VNDF at split");
    close(tree->extinction(p,w),ClassicGlobal::density(mu/s,1)*expectedNdf.projectedArea(expectedMean,wi),
          1e-8,"grid directional extinction at split");

    const Vec3d outside=center-2*sigma*w, inside=center+2*sigma*w; // +/-4 sigma
    require(full->extinction(outside,w)>0 && tree->extinction(outside,w)==0 &&
            plain->extinction(outside,w)==0,"unclipped tail and default exterior pruning");
    require(tree->extinction(inside,w)>0 && shell->extinction(inside,w)==0,"optional interior truncation");
    require(frozen->extinction(outside,w)==0 && frozen->extinction(inside,w)==0 &&
            frozen->extinction(center,w)>0,"frozen grid retains two-sided clipping");
    const Vec3d fringe=center-1.375*sigma*w;
    require(tree->extinction(fringe,w)>0 && shell->extinction(fringe,w)==0,"configurable cutoff");
    rapidjson::Document doc;
    const auto saved=shell->toJson(doc.GetAllocator());
    // Six-decimal serialization of 1/256 would reclassify the threshold node.
    close(saved["gaussian_process"]["covariance"]["scale"].GetDouble(),1./256.,0,
          "preserve grid threshold scale");
    require(saved.HasMember("tracking_octree") && saved["tracking_octree"].GetBool() &&
            saved.HasMember("tracking_leaf_size") && saved["tracking_leaf_size"].GetInt()==2,
            "grid traversal options serialized");
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    saved.Accept(writer);
    const auto restored=loadMedium(buffer.GetString());
    close(restored->extinction(p,w),shell->extinction(p,w),1e-8,"grid round trip");
    require(restored->extinction(inside,w)==0 && restored->extinction(fringe,w)==0,
            "two-sided cutoff survives round trip");

    // The interior segment has optical depth >1000 before two-sided clipping.
    // Check traversal as well as point queries so a signed node skip is visible.
    const Ray interior(Vec3f(2.0f,1.5f,2.5f),Vec3f(0.0f,0.0f,-1.0f),0,.125f);
    for (const auto &medium : {tree,shell}) {
        IndependentPathSampler rng(217,false);
        rng.startPath(0,0);
        Medium::MediumState state{}; state.reset();
        MediumSample event{};
        require(medium->sampleDistance(rng,interior,state,event) && event.exited==(medium==shell),
                "interior collision retained by exterior-only tree");
        const float t=medium->transmittance(rng,interior,false,true,&state).x();
        require(medium==shell ? t==1 : t<1,"interior shadow follows the selected band");
    }

    // Both +/-0.25 SDF endpoints are outside 3 sigma, but the ray ends
    // exactly at the interior zero. The one-dimensional hazard integrates
    // to A/2 * log(Phi(3)/Phi(0)), with A=E[max(2+sigma/ell*N,0)].
    const Ray ray(Vec3f(2.0f,1.5f,3.5f),Vec3f(0.0f,0.0f,-2.0f),.03125f,.1875f);
    const double sd=sigma/ell;
    const double area=std::erfc(-2/std::sqrt(2.*sd*sd))+sd*std::exp(-2/(sd*sd))/std::sqrt(2*Pi);
    const double expected=std::pow(1./std::erfc(-3/std::sqrt(2.)),area/2);
    for (const auto &medium : {plain,tree}) {
        IndependentPathSampler rng(8517,false);
        int exits=0;
        double transmission=0;
        constexpr int count=4096;
        for (int i=0; i<count; ++i) {
            rng.startPath(0,i);
            Medium::MediumState state{}; state.reset();
            MediumSample event{};
            require(medium->sampleDistance(rng,ray,state,event),"thin-band sample");
            require(event.exited || (event.p.z()>=z0 && event.p.z()<=z0+1.5*sigma),
                    "hit inside the target interval");
            exits+=event.exited;
            transmission+=medium->transmittance(rng,ray,false,true,&state).x();
        }
        close(double(exits)/count,expected,0.04,"thin-band survival");
        close(transmission/count,expected,0.04,"thin-band ratio tracking");
    }
}

void sdfGrid(const std::filesystem::path &directory)
{
    std::filesystem::create_directories(directory);
    const auto path = directory / "classic-global-test-sdf.vdb";
    auto grid = openvdb::FloatGrid::create(0.0f);
    grid->setName("sdf");
    auto accessor = grid->getAccessor();
    for (int z=0; z<10; ++z) for (int y=0; y<10; ++y) for (int x=0; x<10; ++x)
        accessor.setValue(openvdb::Coord(x,y,z), float(x+2*y-3*z));
    openvdb::io::File file(path.string());
    file.write(openvdb::GridPtrVec{grid}); file.close();
    const std::string mean = R"({"type":"tabulated","scale":2,"offset":0.5,"grid":{
      "type":"vdb","file":")" + path.generic_string() + R"(","density_name":"sdf","emission_name":"",
      "normalize_size":false,"request_sdf":false,"interpolate":"linear","density_scale":1,
      "transform":{"position":[1,-2,3],"scale":[2,3,4]}}})";
    auto medium = makeMedium(mean);
    // Index position (4.25, 4.5, 4.75), then the grid's world transform.
    const Vec3d p(9.5,11.5,22.0);
    close(medium->meanValue(p), -1.0, 1e-5, "SDF interpolation/offset/transform");
    const Vec3d g = medium->meanGradient(p);
    close(g.x(), 1.0, 1e-6, "SDF world gradient x");
    close(g.y(), 4.0/3.0, 1e-6, "SDF world gradient y");
    close(g.z(), -1.5, 1e-6, "SDF world gradient z");
    close(medium->meanGradient(Vec3d(-100.0,11.5,22.0)).x(), 0.0, 0.0, "clamped SDF derivative");
    const auto fd=makeMedium(mean,R"(,"sdf_gradient_mode":"forward_difference")");
    close(fd->meanGradient(Vec3d(4.9995,11.5,22.0)).x(),0.5,1e-8,"forward step is in world units");
    close(fd->meanGradient(p).z(),-1.5,1e-8,"forward SDF scale and transform");
    bool rejected=false;
    try { makeMedium(mean,R"(,"sdf_gradient_mode":"invalid")"); }
    catch (const std::exception &) { rejected=true; }
    require(rejected,"reject invalid SDF gradient mode");
    // Only this generated SDF is an input resource; no density or majorant file.
}

void forwardTracking(const std::filesystem::path &directory)
{
    // The ray stays in a flat cell, but the forward stencil reaches the
    // adjacent ramp. A bound from the flat cubic alone would be invalid.
    const auto path=directory/"classic-forward-ramp.vdb";
    auto grid=openvdb::FloatGrid::create(0.f);
    grid->setName("sdf");
    auto access=grid->getAccessor();
    for (int z=0;z<10;++z) for (int y=0;y<10;++y) for (int x=0;x<10;++x)
        access.setValue(openvdb::Coord(x,y,z),float(std::max(0,z-5)));
    openvdb::io::File file(path.string());
    file.write(openvdb::GridPtrVec{grid}); file.close();
    const std::string mean=R"({"type":"tabulated","grid":{"type":"vdb","file":")"+
        path.generic_string()+R"(","density_name":"sdf","emission_name":"","normalize_size":false,
        "request_sdf":false,"interpolate":"linear","transform":{"scale":0.001}}})";
    const auto m=makeMedium(mean,R"(,"sdf_gradient_mode":"forward_difference",
        "tracking_octree":true,"tracking_band_mode":"two_sided","tracking_leaf_size":1)");
    rapidjson::Document doc;
    const auto saved=m->toJson(doc.GetAllocator());
    require(std::string(saved["sdf_gradient_mode"].GetString())=="forward_difference","serialize forward mode");
    const Vec3d p(.005,.005,.0045),w(0.,0.,-1.);
    close(m->meanGradient(p).z(),500.,.002,"forward slope reaches the next cell");
    close(m->extinction(p,w),500.*std::sqrt(2./Pi),.003,"forward slope in extinction");
    const Ray ray(Vec3f(.005f),Vec3f(w),0,.001f);
    IndependentPathSampler rng(173,false);
    constexpr int count=4096;
    double exits=0,transmission=0;
    for (int i=0;i<count;++i) {
        rng.startPath(0,i);
        Medium::MediumState state{}; state.reset();
        MediumSample hit{};
        require(m->sampleDistance(rng,ray,state,hit),"sample across forward stencil");
        exits+=hit.exited;
        transmission+=m->transmittance(rng,ray,false,true,&state).x();
    }
    // Mean descent is 500 over length 0.001. Unit Gaussian smoothing of
    // the positive part changes the integrated rate by less than 0.001.
    const double expected=std::exp(-.5*std::sqrt(2./Pi));
    close(exits/count,expected,.035,"forward gradient in collision tracking");
    close(transmission/count,expected,.035,"forward gradient in shadow tracking");
}
#endif
}
int main(int argc, char **argv)
{
    try {
        coefficients(); kernelGradientMode(); flights(); phase(); mirrorMaterial(); diffuseMaterial();
#if OPENVDB_AVAILABLE
        openvdb::initialize();
        const auto directory = argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::current_path();
        sdfGrid(directory);
        gridNonstationary(directory);
        forwardTracking(directory);
#endif
        std::cout << "classic_global tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "classic_global test failed: " << e.what() << '\n';
        return 1;
    }
}

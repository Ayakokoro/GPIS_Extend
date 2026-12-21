// Capture *inputs* to production CPU flights, then replay independent realizations.
// Optional diagnostics only. No film is produced and no post-hit pixel filtering is used.
#include "integrators/path_tracer/PathTraceIntegrator.hpp"
#include "integrators/path_tracer/PathTracer.hpp"
#include "sampling/IndependentPathSampler.hpp"
#include "io/Scene.hpp"
#include "thread/ThreadUtils.hpp"
#include "thread/ThreadPool.hpp"
#include "media/ClassicGlobalFpGradientMedium.hpp"
#include "media/LatticeCubicGpisMedium.hpp"
#include "media/SparseConvolutionNoiseMedium.hpp"
#include <openvdb/openvdb.h>
#include <array>
#include <atomic>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

using namespace Tungsten;
using Json = nlohmann::json;
using Lattice = LatticeCubicGpisMedium;
using Sparse = SparseConvolutionNoiseMedium;
using V = Eigen::Vector3d;
static void check(bool cond,const char *msg) {
    if (!cond) throw std::runtime_error(msg);
}
static Vec3d vec(const Json &a) {
    return Vec3d(a.at(0).get<double>(),a.at(1).get<double>(),a.at(2).get<double>());
}
static V ev(Vec3d v) { return V(v.x(),v.y(),v.z()); }

static void capture(Scene &scene,const Json &spec,std::ostream &out) {
    const uint32 seed=spec.at("seed");
    std::unique_ptr<TraceableScene> traceable(scene.makeTraceable(seed));
    auto *integrator=dynamic_cast<PathTraceIntegrator *>(scene.integrator());
    check(integrator && integrator->settings().independentPathSampling &&
          !integrator->settings().wavefrontGpis,"Need CPU path tracer, independent_path_sampling, no wavefront");
    PathTracer tracer(traceable.get(),integrator->settings(),0);
    IndependentPathSampler sampler(seed,scene.rendererSettings().useSobol());
    const auto res=scene.camera()->resolution();
    std::mt19937 gen(seed ^ 0x17a724cu);
    std::uniform_int_distribution<uint32> xs(0,res.x()-1),ys(0,res.y()-1);
    const int paths=spec.at("paths");
    std::map<std::string,int> excluded;
    Json candidates=Json::array();
    int verified=0;
    for (int s=0;s<paths;++s) {
        const uint32 x=xs(gen), y=ys(gen);
        PathTraceDiagnostics diag;
        tracer.setPathDiagnostics(&diag);
        sampler.startPath(x+y*res.x(),s);
        const Vec3f c=tracer.traceSample(Vec2u(x,y),sampler,s);
        tracer.setPathDiagnostics(nullptr);
        if (s<spec.value("verify",16)) {
            const float next=sampler.next1D();
            sampler.startPath(x+y*res.x(),s);
            const auto plain=tracer.traceSample(Vec2u(x,y),sampler,s);
            check(c==plain && next==sampler.next1D(),"Recording changed the path or RNG");
            ++verified;
        }
        bool scattered=false;
        for (const auto &e:diag.events) {
            const std::string type=e.at("type");
            if (e.contains("flight") && e["flight"].is_object() &&
                    e["flight"].value("model","")=="lattice_cubic_gpis") {
                auto f=e["flight"];
                const double a=f.at("near"), b=f.at("length");
                // Only resettable flights are reproducible without hidden history.
                if (f.at("continuation").get<bool>()) ++excluded["continued_noise"];
                else if (!(a>=0 && b>a && std::isfinite(b))) ++excluded["invalid_range"];
                else if (f.at("conditioned").get<bool>() &&
                         (f.at("full_gradient").get<bool>() || f.at("start_value")!=0 ||
                          !(f.at("start_derivative").get<double>()>0)))
                    ++excluded["unsupported_birth"];
                else {
                    f["kind"]=type=="shadow_segment" ? "shadow" : (scattered ? "secondary" : "primary");
                    f["pixel"]={x,y}; f["sample"]=s; f["event"]=e.at("index");
                    f["bounce"]=e.value("bounce",0);
                    candidates.push_back(std::move(f));
                }
            }
            if (type=="surface" || type=="medium_collision" || type=="medium_scatter") scattered=true;
        }
    }
    out<<Json{{"paths",paths},{"seed",seed},{"verified",verified},{"excluded",excluded},
              {"resolution",{res.x(),res.y()}},{"candidates",std::move(candidates)}}.dump();
}

using Media = std::map<std::string,Medium *>;
static void profiles(const Media &media,const Json &spec,std::ostream &out) {
    const int density=spec.value("steps_per_ell",32), cap=spec.value("max_intervals",8192);
    check(density>0 && cap>=256 && cap%2==0,"Need a positive density and an even interval cap >= 256");
    for (const auto &r:spec.at("rays")) {
        auto *m=dynamic_cast<Lattice *>(media.at(r.at("medium").get<std::string>()));
        check(m,"Profile needs a lattice medium");
        const Vec3d o=vec(r.at("origin")), d=vec(r.at("direction")).normalized();
        const double nearT=r.at("near"), farT=r.at("length");
        // A conditioned field includes its birth even if the transport ray has an epsilon.
        const double begin=r.contains("start_derivative") ? 0 : nearT;
        const double len=farT-begin;
        double ell=std::numeric_limits<double>::infinity();
        for (int i=0;i<=256;i++)
            ell=std::min(ell,m->parametersAt(o+d*(begin+len*i/256),d).ell);
        check(len>0 && ell>0 && std::isfinite(ell),"Invalid flight or length scale");
        const uint32 n=uint32(std::clamp(2*std::ceil(len*density/(2*ell)),256.,double(cap)));
        out.write(reinterpret_cast<const char *>(&n),sizeof(n));
        for (uint32 i=0;i<=n;++i) {
            const double t=len*i/n;
            const Vec3d p=o+d*(begin+t);
            auto par=m->parametersAt(p,d);
            Vec3d g=m->meanGradient(p);
            if (i==0) {
                const auto h=64*std::numeric_limits<double>::epsilon()*std::max(1.,o.length());
                g=3.*(m->meanGradient(p+h*d)-m->meanGradient(p+(2*h)*d))+m->meanGradient(p+(3*h)*d);
            }
            const auto &s=par.sigmaGradient, &l=par.ellGradient;
            const double row[]={t,m->meanValue(p),par.sigma,par.ell,
                g.x(),g.y(),g.z(),s.x(),s.y(),s.z(),l.x(),l.y(),l.z(),d.x(),d.y(),d.z()};
            out.write(reinterpret_cast<const char *>(row),sizeof(row));
        }
    }
}

static std::string replayRay(const Json &r,Medium *m,uint32 index,int count,uint32 seed) {
    const auto *lattice=dynamic_cast<Lattice *>(m);
    const auto *sparse=dynamic_cast<Sparse *>(m);
    check(lattice || sparse,"Unsupported medium");
    const auto name=r.at("name").get<std::string>();
    check(name.size() && name.find_first_of(",\r\n\"")==std::string::npos,"Invalid ray name");
    const Vec3f o(vec(r.at("origin"))), d(vec(r.at("direction")).normalized());
    const Ray ray(o,d,r.at("near").get<float>(),r.at("length").get<float>());
    check(ray.farT()>ray.nearT() && std::isfinite(ray.farT()),"Invalid segment");
    std::shared_ptr<FpGradientPathContext> birth;
    if (r.contains("start_derivative")) {
        birth=std::make_shared<FpGradientPathContext>();
        birth->owner=m;
        birth->rayOrigin=o;
        birth->origin=ev(Vec3d(o));
        birth->direction=ev(Vec3d(d)).normalized();
        birth->gradient=ev(vec(r.at("start_gradient")));
        birth->derivative=r.at("start_derivative");
    }
    IndependentPathSampler sampler(seed,false);
    std::ostringstream csv;
    csv<<std::setprecision(12);
    for (int i=0;i<count;++i) {
        sampler.startPath(index,i);
        Medium::MediumState state{};
        state.reset();
        state.info={Vec4u(index,0u,uint32(i),0u),seed,0.f};
        double t=ray.farT();
        Vec3d g(0.);
        bool found=false, hasGradient=false;
        if (lattice) {
            state.pathContext=birth;
            MediumSample hit{};
            const bool ok=m->sampleDistance(sampler,ray,state,hit);
            t=hit.t;
            found=!hit.exited;
            if (ok && found) {
                if (lattice->hasDiffuseMicroMaterial()) g=hit.aniso;
                else {
                    // Draw from the event law BEFORE BSDF, lighting and path survival.
                    auto *ctx=dynamic_cast<const FpGradientEventContext *>(hit.eventContext.get());
                    check(ctx && ctx->gradient,"Missing event distribution");
                    ConditionalGpis::Random rng(sampler);
                    const auto v=ctx->gradient->sample(rng);
                    g=Vec3d(v.x(),v.y(),v.z());
                }
                hasGradient=true;
            }
        } else {
            if (birth) {
                state.firstScatter=false;
                state.lastVal=0;
                state.lastAniso=vec(r.at("start_gradient"));
            }
            found=sparse->intersectGP(sampler,ray,state,t,true);
            if (found && t>0 && t>=ray.nearT() && t<ray.farT())
                hasGradient=sparse->sampleGradient(sampler,ray,Vec3d(o)+t*Vec3d(d),float(t),state,g);
        }
        csv<<name<<','<<i<<',';
        if (!found) csv<<",,,,miss\n";
        // A legacy sparse backoff can return t=0. Never resample or silently turn it into a miss.
        else if (!(t>0 && t>=ray.nearT() && t<ray.farT())) csv<<",,,,failed\n";
        else if (!hasGradient || !(g.lengthSq()>0 && std::isfinite(g.lengthSq())))
            csv<<t<<",,,,rejected\n";
        else csv<<t<<','<<g.x()<<','<<g.y()<<','<<g.z()<<','
                <<(g.dot(Vec3d(d))<0 ? "hit" : "rejected")<<'\n';
    }
    return csv.str();
}

static void replay(const Media &media,const Json &spec,std::ostream &out) {
    const auto &rays=spec.at("rays");
    const int n=int(rays.size()), samples=spec.at("samples"), threads=spec.at("threads");
    const uint32 seed=spec.at("seed");
    check(samples>0 && threads>0 && threads<=256 && n>0,"Bad replay size");
    std::vector<std::string> rows(n);
    std::atomic<int> next{0};
    std::vector<std::future<void>> pool;
    for (int i=0;i<std::min(threads,n);++i) pool.emplace_back(std::async(std::launch::async,[&]{
        for (;;) {
            const int k=next++;
            if (k>=n) break;
            rows[k]=replayRay(rays[k],media.at(rays[k].at("medium").get<std::string>()),k,samples,seed);
        }
    }));
    for (auto &w:pool) w.get();
    out<<"ray,realization,distance,gx,gy,gz,status\n";
    for (const auto &row:rows) out<<row;
}

int main(int argc,char **argv) try {
    check(argc==5,"Usage: scene_ray_validation capture|profile|replay scene.json spec.json output");
    std::ifstream input(argv[3]);
    Json spec=Json::parse(input);
    openvdb::initialize();
    ThreadUtils::startThreads(1);
    EmbreeUtil::initDevice();
    std::unique_ptr<Scene> scene(Scene::load(Path(argv[2]).absolute()));
    check(bool(scene),"Scene failed to load");
    const std::string mode=argv[1];
    std::ofstream out(argv[4],std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    if (mode=="capture") {
        scene->loadResources();
        capture(*scene,spec,out);
    } else {
        Media media;
        for (const auto &m:scene->media()) {
            if (!dynamic_cast<Lattice *>(m.get()) && !dynamic_cast<Sparse *>(m.get())) continue;
            m->loadResources();
            m->prepareForRender();
            check(media.emplace(m->name(),m.get()).second,"Ambiguous GP medium name");
        }
        if (mode=="profile") profiles(media,spec,out);
        else if (mode=="replay") replay(media,spec,out);
        else throw std::runtime_error("Invalid mode");
    }
    out.close();
    scene.reset();
    delete ThreadUtils::pool;
    ThreadUtils::pool=nullptr;
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

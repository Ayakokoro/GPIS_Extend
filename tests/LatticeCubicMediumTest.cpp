#include "bsdfs/Fresnel.hpp"
#include "io/JsonDocument.hpp"
#include "io/Scene.hpp"
#include "integrators/TraceBase.hpp"
#include "media/ClassicGlobalFpGradientMedium.hpp"
#include "media/LatticeCubicGpisMedium.hpp"
#include "media/LatticeNonstationaryParameters.hpp"
#include "media/TwoLevelLatticeRayField.hpp"
#include "math/CubicDowncrossing.hpp"
#include "media/GridLatticeRayField.hpp"
#include "primitives/Cube.hpp"
#include "sampling/IndependentPathSampler.hpp"
#include "thread/ThreadUtils.hpp"
#include <nlohmann/json.hpp>
#include <openvdb/io/File.h>
#include <openvdb/openvdb.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>

using namespace Tungsten;
namespace fs = std::filesystem;
namespace {
constexpr float Ell=0.25f, Sigma=0.02f;
const std::string Mirror=R"({"type":"mirror","albedo":1})";
void require(bool ok,const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void close(double a,double b,double tolerance,const char *message) {
    if (!(std::abs(a-b)<=tolerance)) {
        std::cerr<<message<<" ("<<a<<" vs "<<b<<")\n";
        throw std::runtime_error(message);
    }
}
double mean(double z) { return std::min(z,4-z); }

void testProcessBoxExit() {
    const Cube box(Vec3f(0.f,1.001f,0.f),Vec3f(4.f,2.f,2.f),Mat4f(),"processBox",nullptr);
    // Dragon's failed path starts on the -Z face and exits through +Y just past nearT.
    const Vec3f origin(0.929988623f,2.0007081f,-1.f), direction(0.626499593f,0.583716333f,0.516501248f);
    const float nearT=0.000500000024f;
    Ray exiting(origin,direction,nearT);
    IntersectionTemporary data{};
    require(box.intersectMediumExit(exiting,data),"recover Dragon process box exit past nearT");
    require(exiting.farT()>nearT && data.primitive==&box && box.hitBackside(data),"recovered exit is a backside intersection");
    close(exiting.farT(),0.0005001463f,1e-9,"Dragon process box exit distance");
    IntersectionInfo info{};
    info.p=exiting.hitpoint();
    box.intersectionInfo(data,info);
    require(info.Ng==Vec3f(0.f,1.f,0.f),"recovered exit uses the top face");

    const Cube blocker;
    data.primitive=&blocker;
    const float closer=(nearT+exiting.farT())*.5f;
    Ray occluded(origin,direction,nearT,closer);
    require(!box.intersectMediumExit(occluded,data) && occluded.farT()==closer && data.primitive==&blocker,
            "preserve a closer hit between nearT and the box exit");
    Ray outside(Vec3f(3.f,1.f,0.f),Vec3f(-1.f,0.f,0.f),nearT);
    require(!box.intersectMediumExit(outside,data) && outside.farT()==Ray::infinity() && data.primitive==&blocker,
            "an incoming exterior ray must not recover the far exit");
    Ray onFace(origin,Vec3f(0.f,0.f,-1.f),nearT);
    require(box.intersectMediumExit(onFace,data) && onFace.farT()==0.f && box.hitBackside(data),
            "an outward ray on the box face exits inside nearT");
}

void writeMeanGrid(const fs::path &path,std::optional<float> constant=std::nullopt) {
    auto vdb=openvdb::FloatGrid::create(constant.value_or(0.f));
    vdb->setName("sdf");
    vdb->setTransform(openvdb::math::Transform::createLinearTransform(1./16));
    auto access=vdb->getAccessor();
    for (int z=-16; z<=80; ++z)
        for (int y=-8; y<=8; ++y)
            for (int x=-8; x<=8; ++x)
                access.setValue(openvdb::Coord(x,y,z),constant.value_or(float(mean(z/16.))));
    openvdb::io::File file(path.string());
    file.write(openvdb::GridPtrVec{vdb});
    file.close();
}
std::shared_ptr<LatticeCubicGpisMedium> loadJson(const std::string &json,const Scene &scene=Scene()) {
    JsonDocument document(Path("lattice-medium-test.json"),json);
    auto medium=std::dynamic_pointer_cast<LatticeCubicGpisMedium>(scene.fetchMedium(document));
    require(bool(medium),"medium factory");
    medium->loadResources();
    medium->prepareForRender();
    return medium;
}
std::shared_ptr<LatticeCubicGpisMedium> load(const fs::path &path,bool prune,bool varying=false,
                                             const std::string &pruningMode="",
                                             const std::string &correlation="",
                                             std::optional<float> stepSize=std::nullopt,
                                             const std::string &material=R"({"type":"mirror","albedo":1})",
                                             bool inheritFullGradient=false,
                                             const std::string &extraFields="",
                                             const std::string &customCovariance="") {
    const std::string covariance=!customCovariance.empty() ? customCovariance : varying
        ? R"({"type":"proc_nonstationary","cov":{"type":"squared_exponential","sigma":1,"lengthScale":1},"var":{"type":"noise","noise":"left_right","min":0.012,"max":0.035,"start":-0.25,"end":0.23},"ls":{"type":"noise","noise":"front_back","min":0.09,"max":0.25,"start":0.018,"end":1.38}})"
        : R"({"type":"squared_exponential","sigma":0.02,"lengthScale":0.25})";
    const std::string json="{"+extraFields+R"("type":"lattice_cubic_gpis","geometry_pruning":)"+
        std::string(prune ? "true" : "false")+
        (pruningMode.empty() ? "" : ",\"geometry_pruning_mode\":\""+pruningMode+"\"")+
        (correlation.empty() ? "" : ",\"correlation_context\":\""+correlation+"\"")+
        (inheritFullGradient ? ",\"inherit_full_gradient\":true" : "")+
        (stepSize ? ",\"step_size\":"+std::to_string(*stepSize) : "")+
        ",\"material\":"+material+R"(,"gaussian_process":{"type":"standard",
            "covariance":)"+covariance+R"(,"mean":{"type":"tabulated","scale":1,"grid":{"type":"vdb","file":")"+
        path.generic_string()+R"(","density_name":"sdf","emission_name":"","request_sdf":false,
            "interpolate":"linear","normalize_size":false,"integration_method":"raymarching"}}}})";
    return loadJson(json);
}
Medium::MediumState freshState() {
    Medium::MediumState state{};
    state.reset();
    return state;
}
IndependentPathSampler sampler(unsigned sample) {
    IndependentPathSampler rng(317,false);
    rng.startPath(3,sample);
    return rng;
}

nlohmann::json serialize(const JsonSerializable &object) {
    rapidjson::Document doc;
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    object.toJson(doc.GetAllocator()).Accept(writer);
    return nlohmann::json::parse(buffer.GetString());
}

void testVdbTextures(const fs::path &path) {
    using Json=nlohmann::json;
    using Conversion=TexelConversion;
    const auto file=path.parent_path()/"lattice-textures.vdb";
    // On this one cell, trilinear interpolation gives rgb=(u,v,w), ratio=u*v*w.
    // Give it a different transform from the plates and nonzero sparse backgrounds.
    auto transform=openvdb::math::Transform::createLinearTransform(.5);
    transform->postScale(openvdb::Vec3d(1.,.5,1.));
    transform->postTranslate(openvdb::Vec3d(-.125,-.125,-.25));
    auto color=openvdb::Vec3SGrid::create(openvdb::Vec3f(-.5f,1.5f,2.f));
    auto mask=openvdb::FloatGrid::create(-.25f);
    auto invalid=openvdb::Int32Grid::create(0);
    color->setName("color"); mask->setName("mask"); invalid->setName("integer");
    color->setTransform(transform); mask->setTransform(transform->copy());
    for (int z=0;z<=1;++z) for (int y=0;y<=1;++y) for (int x=0;x<=1;++x) {
        const openvdb::Coord p(x,y,z);
        color->tree().setValue(p,openvdb::Vec3f(float(x),float(y),float(z)));
        mask->tree().setValue(p,float(x*y*z));
    }
    openvdb::io::File(file.string()).write(openvdb::GridPtrVec{color,mask,invalid});

    Json rgb={{"type","vdb"},{"file",file.generic_string()},{"grid_name","color"},{"interpolate","linear"}};
    Json ratio=rgb;
    ratio["grid_name"]="mask";
    auto fetch=[](const Scene &scene,const Json &config,Conversion conversion=Conversion::REQUEST_RGB) {
        JsonDocument doc(Path("texture-test.json"),config.dump());
        return scene.fetchTexture(doc,conversion);
    };
    Scene scene;
    auto albedo=fetch(scene,rgb),coverage=fetch(scene,ratio);
    auto gray=fetch(scene,rgb,Conversion::REQUEST_AVERAGE),green=fetch(scene,rgb,Conversion::REQUEST_GREEN);
    Json point=rgb;
    point["interpolate"]="point";
    point["transform"]={{"position",{3,4,5}}};
    auto nearest=fetch(scene,point);
    scene.loadResources();
    IntersectionInfo info{};
    info.p=Vec3f(0.f,.0625f,0.f);
    info.uv=Vec2f(.7f,.4f);
    require((*albedo)[info]==Vec3f(.25f,.75f,.5f) && (*coverage)[info]==Vec3f(.09375f),
            "VDB interpolation in native world coordinates");
    require((*gray)[info]==Vec3f(.5f) && (*green)[info]==Vec3f(.75f),
            "VDB texel conversion uses the requested channels");
    require(albedo->average()==Vec3f(.5f) && coverage->average()==Vec3f(.125f) &&
            coverage->minimum()==Vec3f(-.25f) && coverage->maximum()==Vec3f(1.f),
            "active voxel averages and bounds including the sparse background");
    std::unique_ptr<Texture> scaled(coverage->clone());
    scaled->scaleValues(-2.f);
    require((*scaled)[info]==Vec3f(-.1875f) && (*coverage)[info]==Vec3f(.09375f) &&
            scaled->maximum()==Vec3f(.5f) && scaled->minimum()==Vec3f(-2.f),
            "cloned VDB texture scales independently of its source");
    info.p=Vec3f(-.375f,0.f,0.f);
    require((*albedo)[info]==Vec3f(-.25f,1.f,1.25f) && (*coverage)[info]==Vec3f(-.125f),
            "trilinear interpolation includes inactive background values");
    info.p=Vec3f(-100.f);
    require((*albedo)[info]==Vec3f(-.5f,1.5f,2.f) && (*coverage)[info]==Vec3f(-.25f),
            "VDB backgrounds retain their raw signed and HDR values");
    info.p=Vec3f(3.f,4.0625f,5.0625f);
    Scene restored;
    auto restoredPoint=fetch(restored,serialize(*nearest));
    restored.loadResources();
    require((*nearest)[info]==Vec3f(0.f,1.f,1.f) && (*restoredPoint)[info]==(*nearest)[info],
            "VDB point sampling and texture transform survive serialization");

    auto reject=[&](const char *key,const Json &value) {
        Json bad=rgb;
        bad[key]=value;
        try {
            Scene isolated;
            auto texture=fetch(isolated,bad);
            isolated.loadResources();
        } catch (const std::exception &) { return; }
        throw std::runtime_error("invalid VDB texture accepted");
    };
    reject("grid_name","absent");
    reject("grid_name","integer");
    reject("interpolate","invalid");
    reject("transform",Json{{"scale",{1,0,1}}});

    // Exercise resource loading, mixed BSDF sampling and NEE with real lattice
    // intersections. The texture coordinates include the stochastic hit depth.
    Json config=serialize(*load(path,true));
    config.erase("material");
    Json blend={{"type","mixed"},{"ratio",ratio},{"bsdf0",{{"type","lambert"},{"albedo",rgb}}},
                {"bsdf1",{{"type","lambert"},{"albedo",0.25}}}};
    config["phase_function"]={{"type","brdf"},{"bsdf",blend}};
    Scene textured;
    JsonDocument doc(Path("lattice-texture-test.json"),Json{{"media",Json::array({config})}}.dump());
    textured.fromJson(doc,textured);
    textured.loadResources();
    const auto medium=textured.media().at(0);
    medium->prepareForRender();
    const Vec3f down(0.f,0.f,-1.f);
    for (float x : {0.f,.25f}) {
        auto rng=sampler(7);
        auto state=freshState();
        MediumSample hit;
        const Ray ray(Vec3f(x,.0625f,2.f),down,0,3);
        require(medium->sampleDistance(rng,ray,state,hit) && !hit.exited && hit.phase,"VDB texture hit");
        const Vec3f tint(.25f+2*x,.75f,.5f+2*hit.p.z());
        const float a=tint.x()*tint.y()*tint.z();
        const Vec3f expected=tint*a+Vec3f(.25f)*(1-a);
        PhaseSample scatter;
        require(hit.phase->sample(rng,down,hit,scatter) && scatter.pdf>0 &&
                (scatter.weight-expected).length()<1e-6f,"VDB color and ratio at the lattice hit");
        std::shared_ptr<const MediumPathContext> shadow;
        const auto f=hit.phase->evalConnection(rng,down,scatter.w,hit,shadow);
        require(shadow && (f-expected*float(scatter.pdf)).length()<1e-6f,"VDB texture on the NEE branch");
    }
    medium->teardownAfterRender();

    // A physical water/foam mixture has a discrete reflection on only one
    // child. Its probability mass must exclude the other child's cosine PDF.
    config["phase_function"]["bsdf"]["bsdf1"]={{"type","mirror"},{"albedo",.7}};
    Scene specular;
    JsonDocument mirrorDoc(Path("texture-delta.json"),Json{{"media",Json::array({config})}}.dump());
    specular.fromJson(mirrorDoc,specular);
    specular.loadResources();
    auto reflective=specular.media().at(0);
    reflective->prepareForRender();
    auto rng=sampler(7);
    auto state=freshState();
    MediumSample hit;
    const Ray ray(Vec3f(.25f,.0625f,2.f),down,0,3);
    require(reflective->sampleDistance(rng,ray,state,hit) && !hit.exited && hit.phase,"VDB reflection hit");
    const float a=.75f*.75f*(.5f+2*hit.p.z());
    bool delta=false;
    for (int i=0;i<32 && !delta;++i) {
        PhaseSample scatter;
        require(hit.phase->sample(rng,down,hit,scatter),"VDB reflection sample");
        if ((delta=scatter.sampledDelta)) {
            close(scatter.pdf,1-a,1e-6,"VDB mixture keeps the discrete mirror probability");
            require(scatter.weight==Vec3f(.7f),"VDB mixture preserves discrete reflectance");
        }
    }
    require(delta,"VDB mixture sampled a reflection");
    reflective->teardownAfterRender();

    // The ordinary GP phase must also tell the direct-light estimator when
    // its mixed BSDF sampled the discrete lobe rather than the continuous one.
    Scene reference;
    Json water=config["phase_function"]["bsdf"];
    water["name"]="water";
    JsonDocument materials(Path("sparse-texture-test.json"),Json{{"bsdfs",Json::array({water})}}.dump());
    reference.fromJson(materials,reference);
    reference.loadResources();
    for (const auto &bsdf : reference.bsdfs()) bsdf->prepareForRender();
    JsonDocument descriptor(Path("water-phase.json"),R"({"type":"brdf","bsdf":"water"})");
    const auto phase=reference.fetchPhase(descriptor);
    hit.sparseConv1DSamplingScheme=SparseConv1DSamplingScheme::UNI;
    bool sawMirror=false,sawDiffuse=false;
    for (int i=0;i<64 && !(sawMirror && sawDiffuse);++i) {
        PhaseSample scatter;
        require(phase->sample(rng,down,hit,scatter),"sample mixed water phase");
        if (scatter.sampledDelta) {
            close(scatter.pdf,1-a,1e-6,"water reflection uses discrete probability");
            sawMirror=true;
        } else {
            require(scatter.weight!=Vec3f(.7f),"water mirror classified as diffuse");
            sawDiffuse=true;
        }
    }
    require(sawMirror && sawDiffuse,"both water phase sampling laws were exercised");
    for (const auto &bsdf : reference.bsdfs()) bsdf->teardownAfterRender();
}

void testLatticeBsdfs(const fs::path &path) {
    using Json=nlohmann::json;
    using Coord=openvdb::Coord;
    const auto idsPath=path.parent_path()/"lattice-materials.vdb";
    // The labels have a different pitch and origin from the SDF. The split
    // between centres 0 and 1 is at world x=1/8, only on the lower plate.
    auto ids=openvdb::FloatGrid::create(0.f);
    auto transform=openvdb::math::Transform::createLinearTransform(1./8);
    transform->postTranslate(openvdb::Vec3d(1./16,0.,0.));
    ids->setTransform(transform);
    ids->setName("labels");
    ids->fill(openvdb::CoordBBox(Coord(-4,-4,-4),Coord(4,4,36)),0.f);
    ids->fill(openvdb::CoordBBox(Coord(1,-4,-4),Coord(4,4,4)),1.f);
    ids->fill(openvdb::CoordBBox(Coord(-4,-4,-4),Coord(-1,4,4)),2.f);
    openvdb::GridPtrVec grids{ids};
    auto invalid=[&](const char *name,float label) {
        auto grid=ids->deepCopy();
        grid->setName(name);
        grid->tree().setValue(Coord(1,0,0),label);
        grids.push_back(grid);
    };
    invalid("negative",-1.f);
    invalid("fractional",.5f);
    invalid("out_of_range",3.f);
    invalid("nonfinite",std::numeric_limits<float>::quiet_NaN());
    openvdb::io::File(idsPath.string()).write(grids);

    const auto legacy=load(path,true);
    Json config=serialize(*legacy);
    config.erase("material");
    Scene scene;
    JsonDocument library(Path("lattice-bsdfs.json"),R"({"bsdfs":[
        {"name":"paint","type":"lambert","albedo":[0.75,0.5,0.25]}]})");
    scene.fromJson(library,scene);
    config["phase_function"]={{"type","brdf"},{"bsdf","paint"}};
    config["additional_phase_functions"]=Json::parse(R"([
        {"type":"brdf","bsdf":{"type":"mirror","albedo":[0.25,0.5,0.75]}},
        {"type":"brdf","bsdf":{"type":"rough_plastic","distribution":"ggx",
                              "roughness":0.35,"albedo":[0.75,0.25,0.125]}}])");
    config["material_id_grid"]={{"type","vdb"},{"file",idsPath.generic_string()},
        {"density_name","labels"},{"emission_name",""},{"interpolate","point"},
        {"normalize_size",false},{"request_sdf",false},{"integration_method","raymarching"}};
    const auto multi=loadJson(config.dump(),scene);
    const auto restored=loadJson(serialize(*multi).dump(),scene);
    const Vec3f down(0.f,0.f,-1.f);
    // Coast uses the same label field in the unpruned sparse reference.
    // The label selects the phase, but the conditioning history keeps GP 0.
    {
        Json sparse={{"type","sparse_conv_noise"},{"sigma_s",1.},{"step_size",.02},
                     {"correlation_context","renewal+"},{"1D_sampling",true},
                     {"geometry_pruning",false}};
        for (const auto *key : {"gaussian_process","phase_function","additional_phase_functions","material_id_grid"})
            sparse[key]=config.at(key);
        sparse["gaussian_process"]["id"]=0;
        JsonDocument doc(Path("sparse-material-test.json"),sparse.dump());
        const auto medium=scene.fetchMedium(doc);
        medium->loadResources();
        medium->prepareForRender();
        const auto saved=serialize(*medium);
        require(saved.at("additional_phase_functions").size()==2 &&
                saved.at("material_id_grid").at("interpolate")=="point","save sparse material selection");
        for (int id=0;id<2;++id) {
            auto rng=sampler(7);
            auto state=freshState();
            MediumSample hit{};
            const Ray ray(Vec3f(id ? .15625f : .09375f,0.f,2.f),down,0,3);
            require(medium->sampleDistance(rng,ray,state,hit) && !hit.exited && hit.phase &&
                    hit.phase->isSpecular()==(id==1),"sparse hit selects the nearest material label");
            require(state.lastGPId==0 && hit.gpId==0,"sparse material labels preserve the GP index");
        }
        medium->teardownAfterRender();
    }
    for (const auto &medium : {multi,restored}) for (int id=0;id<2;++id) {
        const Ray ray(Vec3f(id ? .15625f : .09375f,0.f,2.f),down,0,3);
        auto rng=sampler(7),ref=rng;
        auto state=freshState();
        MediumSample hit;
        const auto first=legacy->firstHitDistance(ref,ray,nullptr);
        require(first && medium->sampleDistance(rng,ray,state,hit) && !hit.exited && hit.t==*first,
                "material lookup must preserve the geometry and realization");
        require(hit.gpId==id && hit.phase && hit.phase==medium->phaseFunction(hit.p),
                "nearest label at the hit selects the phase");
        require(state.lastGPId==id && (medium->phaseFunction(Vec3f(100.f))==hit.phase)==(id==0),
                "state stores the label and out-of-grid queries use the background");
        PhaseSample scatter;
        require(hit.phase->sample(rng,down,hit,scatter) && scatter.pdf>0,"sample lattice BSDF");
        require(hit.phase->evalGrad(down,scatter.w,hit)==Vec3f(hit.aniso),"query measured lattice gradient");
        require(scatter.sampledDelta==(id==1),"only the mirror selects a delta reflection");
        const Vec3f tint=id ? Vec3f(.25f,.5f,.75f) : Vec3f(.75f,.5f,.25f);
        require(scatter.weight==tint,"BSDF weight for selected label");
        const auto birth=std::dynamic_pointer_cast<const FpGradientPathContext>(scatter.pathContext);
        require(birth && birth->owner==medium.get() && birth->value==0 && birth->derivative>0,
                "BSDF must condition the outgoing lattice ray");
        const Eigen::Vector3d n=birth->gradient.normalized();
        if (id) {
            close((birth->direction-(2*n.z()*n-Eigen::Vector3d::UnitZ())).norm(),0,1e-6,
                  "mirror reflects about the sampled gradient");
        } else {
            close(scatter.pdf,n.dot(birth->direction)*INV_PI,1e-6,"Lambert samples the observed hemisphere");
            std::shared_ptr<const MediumPathContext> shadow;
            const auto f=hit.phase->evalConnection(rng,down,scatter.w,hit,shadow);
            require(shadow && (f-tint*float(scatter.pdf)).length()<1e-6f,
                    "Lambert light connection uses the selected BSDF");
            const auto branch=std::dynamic_pointer_cast<const FpGradientPathContext>(shadow);
            require(branch && branch->gradient==birth->gradient,"connection preserves the observed gradient");
        }
    }

    // A third label selects an inline glossy BSDF which requires preparation.
    const Ray plasticRay(Vec3f(-.125f,0.f,2.f),down,0,3);
    auto glossyRng=sampler(3);
    auto glossyState=freshState();
    MediumSample glossy;
    require(restored->sampleDistance(glossyRng,plasticRay,glossyState,glossy) &&
            !glossy.exited && glossy.phase && glossy.gpId==2,"rough plastic hit");
    std::shared_ptr<const MediumPathContext> connection;
    const auto f=glossy.phase->evalConnection(glossyRng,down,-down,glossy,connection);
    const auto pdf=glossy.phase->pdf(down,-down,glossy);
    require(connection && pdf>0 && std::isfinite(pdf) && f.x()>f.y() && f.y()>f.z() && f.z()>0,
            "rough plastic evaluates its diffuse substrate and glossy lobe");

    auto reject=[&](const Json &bad,const char *message) {
        try { loadJson(bad.dump(),scene); }
        catch (const std::exception &) { return; }
        throw std::runtime_error(message);
    };
    for (const char *channel : {"negative","fractional","out_of_range","nonfinite"}) {
        auto bad=config;
        bad["material_id_grid"]["density_name"]=channel;
        reject(bad,"invalid material ID accepted");
    }
    auto bad=config;
    bad["material_id_grid"]["interpolate"]="linear";
    reject(bad,"material IDs must be discrete");
    config.erase("material_id_grid");
    reject(config,"multiple BSDFs without a material selection rule");
    config.erase("additional_phase_functions");
    bad=config;
    bad["material"]={{"type","mirror"}};
    reject(bad,"conflicting legacy material and BSDF");
    bad=config;
    bad["phase_function"]["bsdf"]={{"type","forward"}};
    reject(bad,"forward-only BSDF lacks reflection");

    // A single dielectric needs no ID grid. In reflection-only transport it
    // must keep the Fresnel factor and never transmit into the solid.
    const Ray ray(Vec3f(0.f,0.f,2.f),down,0,3);
    config["phase_function"]["bsdf"]={{"type","dielectric"},{"ior",1.34}};
    const auto water=loadJson(config.dump());
    for (unsigned i=0;i<8;++i) {
        auto rng=sampler(i);
        auto state=freshState();
        MediumSample hit;
        PhaseSample scatter;
        require(water->sampleDistance(rng,ray,state,hit) && !hit.exited && hit.gpId==0 &&
                hit.phase && hit.phase->sample(rng,down,hit,scatter),"single dielectric BSDF");
        const auto birth=std::dynamic_pointer_cast<const FpGradientPathContext>(scatter.pathContext);
        require(birth && birth->derivative>0,"dielectric must reflect outward");
        const float F=Fresnel::dielectricReflectance(1.f/1.34f,float(birth->gradient.normalized().z()));
        close((scatter.weight-Vec3f(F)).length(),0,1e-5,"reflection-only Fresnel weight");
    }

    // The same BSDF can sample both a continuous and a delta lobe. Only the
    // continuous lobe competes with light sampling.
    config["phase_function"]["bsdf"]={{"type","plastic"},{"ior",2.5},{"albedo",.5}};
    const auto plastic=loadJson(config.dump());
    auto rng=sampler(11);
    auto state=freshState();
    MediumSample hit;
    require(plastic->sampleDistance(rng,ray,state,hit) && !hit.exited && hit.phase &&
            !hit.phase->isSpecular(),"mixed BSDF permits light sampling");
    bool delta=false,diffuse=false;
    for (unsigned i=0;i<100 && !(delta && diffuse);++i) {
        PhaseSample scatter;
        require(hit.phase->sample(rng,down,hit,scatter) && scatter.pdf>0,"plastic sample");
        const auto birth=std::dynamic_pointer_cast<const FpGradientPathContext>(scatter.pathContext);
        require(birth && birth->derivative>0,"plastic must reflect outward");
        const auto n=birth->gradient.normalized();
        const Eigen::Vector3d reflection=2*n.z()*n-Eigen::Vector3d::UnitZ();
        if (scatter.sampledDelta) {
            delta=true;
            close((birth->direction-reflection).norm(),0,1e-6,"plastic delta direction");
        } else {
            diffuse=true;
            close(hit.phase->pdf(down,scatter.w,hit),scatter.pdf,1e-6,"plastic continuous density");
        }
    }
    require(delta && diffuse,"plastic sampled both lobes");
}

class SurfaceLightingProbe : public TraceBase {
public:
    using TraceBase::bsdfSample;
    using TraceBase::lightSample;
    explicit SurfaceLightingProbe(TraceableScene *scene) : TraceBase(scene,TraceSettings{},0) {}

    Vec3f queued(PathSampleGenerator &rng, SurfaceScatterEvent &event, const Medium &medium,
                 const Ray &incoming, const Medium::MediumState &state) {
        DirectLightingState direct;
        beginDirectLighting(direct,rng,event.info->p,state,1,true);
        MediumSample sample{};
        PreparedGpisSegment prepared;
        GpRaySegmentReply reply{};
        bool ready=false;
        require(advanceDirectLighting(direct,rng,sample,event,&medium,incoming,prepared,reply,ready),
                "CPU lattice direct-light queries should finish synchronously");
        return direct.result;
    }
};

void testOrdinaryDirectLighting(const fs::path &zeroMean) {
    const auto medium=load(zeroMean,false);
    if (!ThreadUtils::pool) ThreadUtils::startThreads(1);
    if (!EmbreeUtil::getDevice()) EmbreeUtil::initDevice();
    Scene scene;
    JsonDocument geometry(Path("surface-lighting-test.json"),R"({"primitives":[
        {"type":"quad","bsdf":{"type":"lambert","albedo":1}},
        {"type":"quad","emission":1,"bsdf":{"type":"lambert","albedo":1},
         "transform":{"position":[0,0.2,0],"rotation":[180,0,0]}}]})");
    scene.fromJson(geometry,scene);
    scene.loadResources();
    std::unique_ptr<TraceableScene> traceable(scene.makeTraceable());
    SurfaceLightingProbe probe(traceable.get());
    const auto &floor=*scene.primitives().front();
    const auto &light=*traceable->lights().front();
    Ray incoming(Vec3f(0.f,.1f,0.f),Vec3f(0.f,-1.f,0.f),0,1);
    IntersectionTemporary intersection;
    require(floor.intersect(incoming,intersection),"incoming ray must reach the ordinary floor");
    IntersectionInfo info{};
    floor.intersectionInfo(intersection,info);
    info.epsilon=1e-5f;
    int clear[3]={}, blocked[3]={}, endpointChangesVisibility=0;
    for (unsigned i=0;i<128;++i) {
        auto retained=freshState();
        auto prefixRng=sampler(i);
        MediumSample prefix;
        if (!medium->sampleDistance(prefixRng,incoming,retained,prefix) || !prefix.exited) continue;
        retained.startsAtScatteringSurface=true;
        require(bool(retained.pathContext),"a surviving incoming path has a floor observation");
        const auto endpoint=retained.pathContext;
        auto fresh=retained;
        fresh.pathContext.reset();
        // Establish that retaining this observation would visibly change the
        // actual floor-to-light transmittance for some matched seeds.
        auto controlRng=sampler(3000+i);
        LightSample lightSample;
        require(light.sampleDirect(0,info.p,controlRng,lightSample),"sample floor-to-light control");
        Ray shadow(info.p,lightSample.d,info.epsilon,lightSample.dist);
        auto conditioned=retained, independent=fresh;
        auto pairedRng=controlRng;
        if (medium->transmittance(controlRng,shadow,true,true,&conditioned)!=
            medium->transmittance(pairedRng,shadow,true,true,&independent))
            ++endpointChangesVisibility;
        for (unsigned strategy=0;strategy<3;++strategy) {
            auto evaluate=[&](Medium::MediumState &state) {
                auto rng=sampler(3000+i);
                auto event=probe.makeLocalScatterEvent(intersection,info,incoming,&rng);
                if (strategy==0) return probe.lightSample(light,event,&state,medium.get(),1,incoming,nullptr);
                if (strategy==1) return probe.bsdfSample(light,event,&state,medium.get(),1,incoming);
                return probe.queued(rng,event,*medium,incoming,state);
            };
            const auto expected=evaluate(fresh);
            require(evaluate(retained)==expected,"ordinary direct lighting must match a fresh GP shadow");
            require(retained.pathContext==endpoint,"lighting must preserve the main path endpoint");
            if (expected==0.f) ++blocked[strategy]; else ++clear[strategy];
        }
    }
    for (unsigned i=0;i<3;++i)
        require(clear[i]>0 && blocked[i]>0,"direct-light check must exercise clear and blocked paths");
    require(endpointChangesVisibility>0,"a stale floor observation must change some control shadows");
}

void testGridParameters(const fs::path &path) {
    using V=Eigen::Vector3d;
    const std::string description=R"({"type":"grid_nonstationary","offset":1.5,"scale":0.02,
        "surf_vol_amp_separate":true,"surf_vol_amp_thresh":0.045,"vol_amp_scale":0.5,
        "surf_amp_scale":0.1,"vol_ls_scale":2,"surf_ls_scale":1,
        "cov":{"type":"squared_exponential","sigma":1,"lengthScale":0.125},
        "grid":{"type":"vdb","file":")"+path.generic_string()+R"(","density_name":"sdf","emission_name":"",
        "request_sdf":false,"interpolate":"linear","normalize_size":false,"integration_method":"raymarching"}})";
    JsonDocument doc(Path("grid-parameters.json"),description);
    Scene scene;
    const auto cov=std::dynamic_pointer_cast<GridNonstationaryCovariance>(scene.fetchCovarianceFunction(doc));
    require(bool(cov),"grid covariance loader");
    cov->loadResources();
    rapidjson::Document allocator;
    const auto exported=cov->toJson(allocator.GetAllocator());
    require(std::string(exported["type"].GetString())=="grid_nonstationary" &&
            exported.HasMember("variance") && exported.HasMember("multiResolutionGrid"),
            "grid covariance must serialize with a registered type");
    GpisSdfGrid g;
    g.data.dimensions=Vec3i(4,4,34);
    g.data.clampMin=Vec3f(0.f);
    g.data.clampMax=Vec3f(2.f,2.f,32.f);
    g.worldToIndex=16.*Eigen::Matrix3d::Identity();
    g.translation=V(1,1,0);
    const GridLatticeModel model(*cov,g,.5f,3.f);
    require(model.minEll<model.maxEll,"grid test did not span threshold");
    bool testedWidthChange=false;
    for (int z=0;z<32;++z) {
        GridLatticeRayField field(model,V(0,0,(z+.5)/16.),V::UnitZ(),743);
        const auto p=field.at(0.,1);
        if (p.ellSlope==0.) continue;
        const auto birth=field.condition(.01,-.15,true);
        const auto first=field.piece(0.);
        const auto c=field.segment(first);
        V response=V::Zero();
        double sd;
        field.transverse(first,0.,response,sd);
        const auto reference=field.realization.segment(first.start,first.end,p,field.at(first.end,-1));
        require(c==reference && birth.value==c[0] && birth.slope*first.width()==c[1],
                "frozen grid caches the full outgoing jet");
        close(birth.parameterSlope,response.z(),0.,"frozen grid reuses parameter derivatives");
        close(c[0],.01,1e-9,"frozen grid birth value");
        close(c[1]/first.width()-response.z(),-.15,1e-8,"frozen grid birth derivative");
        testedWidthChange=true;
    }
    require(testedWidthChange,"frozen grid test must cross a length scale transition");
    // A leaf uses all its interpolation nodes, with no neighbouring halo.
    // The last leaf can run past the clamp in any of the three axes.
    for (int width : {1,2,4,8}) for (int z=0;z<=32;z+=width) {
        double peak=0.;
        for (int k=z;k<=std::min(32,z+width-1);++k)
            for (int j=0;j<std::min(3,width);++j) for (int i=0;i<std::min(3,width);++i)
                peak=std::max(peak,model.cellBounds({i,j,k}).maxSigma);
        const double bound=model.sigmaInCells(Vec3i(0,0,z),width);
        require(bound>=peak && bound<=peak*(1.+1.e-8),"wrong grid amplitude extent for leaf");
    }
    for (int side : {-1,1}) {
        GridLatticeRayField field(model,V(0,0,side<0 ? 2. : 0.),side*V::UnitZ(),743);
        for (int pass=0;pass<2;++pass) {
            if (pass) field.condition(0.,.01);
            for (int i=0;i<40;++i) {
                const auto piece=field.piece((i%33)/16.);
                const auto left=field.leftJet(piece);
                const auto c=field.segment(piece);
                close(left[0],c[0],1.e-12,"grid predictor left value");
                close(left[1]*piece.width(),c[1],1.e-12,"grid predictor outgoing slope");
                const auto ref=field.realization.segment(piece.start,piece.end,
                    field.at(piece.start,1),field.at(piece.end,-1));
                for (int k=0;k<4;++k) close(c[k],ref[k],1.e-12,"grid one-sided jet reuse");
            }
        }
    }
}
void testAcceleratedTraversal(const fs::path &path) {
    const std::string flags=R"("lattice_octree":true,"lattice_leaf_size":1,"lattice_node_sigma":6,"lattice_adaptive_steps":4,)";
    const std::string tint=R"({"type":"conductor","force_unit_fresnel":true,"albedo":[0.3,0.6,1]})";
    const auto accelerated=load(path,true,false,"three_sigma","",std::nullopt,tint,false,flags);
    require(accelerated->signedReflectance(.5)==Vec3f(.3f,.6f,1.f),"chess conductor tint");
    rapidjson::Document doc;
    const auto js=accelerated->toJson(doc.GetAllocator());
    require(js["lattice_octree"].GetBool() && js["lattice_leaf_size"].GetInt()==1 &&
            js["lattice_adaptive_steps"].GetInt()==4 && js["lattice_node_sigma"].GetFloat()==6,
            "lattice acceleration serialization");
    for (const std::string extra : {R"("lattice_leaf_size":3,)",R"("lattice_node_sigma":-1,)",
            R"("lattice_adaptive_steps":3,)",R"("lattice_adaptive_steps":4,)"}) {
        bool rejected=false;
        try { load(path,true,false,"conservative","",std::nullopt,Mirror,false,extra); }
        catch (const std::exception &) { rejected=true; }
        require(rejected,"reject invalid or approximate conservative acceleration");
    }
    const std::string unifiedFlags=flags+R"("lattice_unified_skip":true,)";
    const auto unified=load(path,true,false,"three_sigma","",std::nullopt,tint,false,unifiedFlags);
    const auto unifiedJson=unified->toJson(doc.GetAllocator());
    require(unifiedJson["lattice_unified_skip"].GetBool(),"unified skip serialization");
    require(unifiedJson["lattice_adaptive_steps"].GetInt()==0,
            "unified traversal must disable endpoint look-ahead in older scenes");
    bool invalid=false;
    try { load(path,true,false,"three_sigma","",std::nullopt,Mirror,false,R"("lattice_unified_skip":true,)"); }
    catch (const std::exception &) { invalid=true; }
    require(invalid,"unified mode without a statistical bound");
    // Exact checks for resolution, derivative constraints and the two-step guard.
    // On the blank half of a zero-amplitude ramp the ray is deterministic.
    const std::string ramp=R"({"type":"proc_nonstationary","cov":{"type":"squared_exponential","sigma":1,"lengthScale":0.0125},"var":{"type":"noise","noise":"left_right","min":0,"max":0.01,"start":-0.25,"end":0.25}})";
    const std::string fixed=R"({"type":"squared_exponential","sigma":0.01,"lengthScale":0.0125})";
    for (const auto &cov : {fixed,ramp}) {
        const auto plain=load(path,false,false,"","",std::nullopt,Mirror,false,"",cov);
        const auto exact=load(path,true,false,"conservative","",std::nullopt,Mirror,false,
                              R"("lattice_adaptive_steps":2,)",cov);
        const auto fast=load(path,true,false,"three_sigma","",std::nullopt,Mirror,false,flags,cov);
        const auto joint=load(path,true,false,"three_sigma","",std::nullopt,Mirror,false,unifiedFlags,cov);
        const auto early=load(path,true,false,"three_sigma","",std::nullopt,Mirror,false,
            R"("lattice_octree":true,"lattice_node_sigma":6,"lattice_unified_skip":true,)",cov);
        for (unsigned i=0;i<32;++i) {
            const bool zero=i%4==0 && cov==ramp;
            const Ray r(Vec3f(zero ? -.375f : -.15f,0,2.f),Vec3f(zero ? 0.f : .083f,.013f,-1.f),0,3);
            auto a=sampler(i),b=sampler(i),c=sampler(i);
            const auto ref=plain->firstHitDistance(a,r,nullptr);
            const auto tight=exact->firstHitDistance(b,r,nullptr);
            const auto approx=fast->firstHitDistance(c,r,nullptr);
            require(ref && tight && approx,"plate traversal missed");
            close(*ref,*tight,1.e-6,"conservative two-step prediction changed a hit");
            if (zero) close(*approx,2.,1.e-6,"zero-noise plate hit");
            auto d=sampler(i);
            const auto jointHit=joint->firstHitDistance(d,r,nullptr);
            require(bool(jointHit),"unified skip missed the plate");
            close(*jointHit,*approx,1.e-6,"unified skips changed the paired plate hit");
            auto e=sampler(i);
            const auto earlyHit=early->firstHitDistance(e,r,nullptr);
            require(bool(earlyHit),"early skip without predictor missed the plate");
            close(*earlyHit,*approx,1.e-6,"early skips changed the paired plate hit");
            // A non-knot entry has already evaluated both endpoints for
            // its sign. Check its cached cubic against the plain tracer.
            const Ray inside(Vec3f(zero ? -.375f : -.15f,0,1.01f),r.dir(),.001f,.5f);
            auto f=sampler(i),g=sampler(i);
            const auto baseHit=plain->firstHitDistance(f,inside,nullptr);
            const auto insideHit=joint->firstHitDistance(g,inside,nullptr);
            require(bool(baseHit)==bool(insideHit),"interior entry changed visibility");
            if (baseHit) close(*insideHit,*baseHit,1.e-6,"interior entry changed the paired root");
        }
    }
}

void testPruningModes(const fs::path &path) {
    // The flat mean exceeds 3 times the stationary sigma, but is below
    // 3 times the maximum sigma of the spatially varying model.
    constexpr float plateau=.061f;
    writeMeanGrid(path,plateau);
    const Ray ray(Vec3f(.3f,0.f,0.f),Vec3f(0.f,0.f,1.f),0,4);
    for (bool varying : {false,true}) {
        const auto conservative=load(path,true,varying);
        const auto approximate=load(path,true,varying,"three_sigma");
        const auto disabled=load(path,false,varying,"three_sigma");
        rapidjson::Document document;
        auto &allocator=document.GetAllocator();
        require(std::string(conservative->toJson(allocator)["geometry_pruning_mode"].GetString())=="conservative",
                "default pruning mode serialization");
        require(std::string(approximate->toJson(allocator)["geometry_pruning_mode"].GetString())=="three_sigma",
                "three-sigma pruning mode serialization");
        if (!varying) {
            // This realization starts in the negative tail on the >3 sigma plateau.
            constexpr unsigned tailSeed=2753;
            auto oracle=sampler(tailSeed), plain=sampler(tailSeed), pruned=sampler(tailSeed);
            const LatticeGaussianKernel kernel(Sigma,Ell);
            const LatticeGaussianRay noise(kernel,oracle.uniformGenerator().nextI());
            require(plateau+noise.segment(0)[0]<0,"entry must lie in the negative tail");
            const auto unprunedHit=disabled->firstHitDistance(plain,ray,nullptr);
            const auto prunedHit=approximate->firstHitDistance(pruned,ray,nullptr);
            require(unprunedHit && prunedHit && *unprunedHit>0,"negative tail must have a later upcrossing");
            close(*prunedHit,*unprunedHit,1e-7,"three-sigma pruning changed the upcrossing");
        }
        bool testedHit=false;
        for (unsigned i=0; i<4096 && !testedHit; ++i) {
            auto a=sampler(i), b=sampler(i), c=sampler(i);
            auto sa=freshState(), sb=freshState(), sc=freshState();
            MediumSample x,y,z;
            const bool scattered=conservative->sampleDistance(a,ray,sa,x);
            if (!scattered || x.exited) continue;
            require(approximate->sampleDistance(b,ray,sb,y),"three-sigma flight");
            require(disabled->sampleDistance(c,ray,sc,z) && !z.exited,"disabled pruning lost a tail hit");
            close(z.t,x.t,1e-6,"disabled pruning changed a tail hit");
            if (varying) {
                require(!y.exited,"three-sigma threshold must use the global physical maximum");
                close(y.t,x.t,1e-6,"three-sigma changed an unskipped root");
            } else {
                require(y.exited,"three-sigma must skip the positive plateau above 3 sigma");
            }
            testedHit=true;
        }
        require(testedHit,"expected a reference downcrossing on the plateau");
    }
}
// Independent scalar sign scan and bisection for these separated planar
// crossings. This uses neither the geometry traversal nor the cubic root solver.
double reference(const LatticeGaussianRay &noise,double z,double dz,double spacing,double limit,
                 double left=1e-4) {
    const auto value=[&](double t) {
        const int cell=int(std::floor(t/spacing));
        const double u=t/spacing-cell;
        const auto p=noise.segment(cell);
        return mean(z+dz*t)+p[0]+u*(p[1]+u*(p[2]+u*p[3]));
    };
    const bool inside=value(left)<0;
    for (double right=left+1./128; right<=limit; right+=1./128) {
        if ((value(right)<0)!=inside) {
            double hi=right;
            for (int i=0; i<32; ++i) {
                const double mid=(left+hi)/2;
                if ((value(mid)<0)==inside) left=mid; else hi=mid;
            }
            return (left+hi)/2;
        }
        left=right;
    }
    throw std::runtime_error("reference missed the opposing plate");
}

void testFreshEntry(const fs::path &path) {
    constexpr float step=.0625f;
    const auto medium=load(path,true,false,"","",step);
    rapidjson::Document document;
    close(medium->toJson(document.GetAllocator())["step_size"].GetFloat(),step,0,
          "custom entry step must survive serialization");
    const LatticeGaussianKernel kernel(Sigma,Ell);
    const Ray ray(Vec3f(0.f,0.f,.0234375f),Vec3f(0.f,0.f,-1.f),.00390625f,.25f);
    unsigned negative=0,positive=0;
    for (unsigned i=0;i<64;++i) {
        auto oracle=sampler(i), draw=sampler(i), shadow=sampler(i);
        const LatticeGaussianRay noise(kernel,oracle.uniformGenerator().nextI());
        const auto p=noise.segment(0);
        const double u=ray.nearT()/kernel.spacing;
        const double value=ray.pos().z()-ray.nearT()+p[0]+u*(p[1]+u*(p[2]+u*p[3]));
        auto state=freshState();
        MediumSample hit;
        require(medium->sampleDistance(draw,ray,state,hit),"descending plate ray");
        const auto geometric=medium->firstHitDistance(shadow,ray,nullptr);
        if (value<0) {
            ++negative;
            require(hit.exited && !geometric,"a ray remaining inside has no crossing");
        } else {
            ++positive;
            const double root=reference(noise,ray.pos().z(),-1,kernel.spacing,ray.farT(),ray.nearT());
            require(!hit.exited && geometric,"both queries must find the downcrossing");
            close(hit.t,root,1e-6,"fresh ray downcrossing");
            close(*geometric,hit.t,1e-7,"shadow downcrossing");
        }
    }
    require(negative && positive,"exercise both signs at nearT");

    // The whole ray exits the negative plate. Transparent cuts on either side
    // of nearT must preserve its original sign test, direction and distance.
    const Ray whole(Vec3f(0.f,0.f,-.25f),Vec3f(0.f,0.f,2.f),.015625f,.25f);
    for (bool varying : {false,true}) {
        const auto bounded=load(path,true,varying,"three_sigma","",step);
        for (unsigned i=0;i<8;++i) {
            auto query=sampler(i), main=sampler(i);
            const auto root=bounded->firstHitDistance(query,whole,nullptr);
            require(root && *root>.08f && *root<.18f,"geometric ray must reach the upper side of the plate");
            if (!varying) {
                auto oracle=sampler(i);
                const LatticeGaussianRay noise(kernel,oracle.uniformGenerator().nextI());
                close(*root,reference(noise,-.25,1,kernel.spacing,.5,2*whole.nearT())/2,1e-6,
                      "upcrossing on a non-unit ray");
            }
            auto state=freshState();
            Medium::DistanceDiagnostic diagnostic;
            state.distanceDiagnostic=&diagnostic;
            MediumSample hit;
            require(!bounded->sampleDistance(main,whole,state,hit) && !hit.exited &&
                    std::string(diagnostic.failure)=="outward_crossing_rejected","reject outward main path");
            close(hit.t,*root,1e-7,"main path and geometry must select the same outward root");
            for (float cut : {.0078125f,.0625f}) {
                const Ray prefix(whole.pos(),whole.dir(),whole.nearT(),cut);
                const Ray suffix(prefix.hitpoint(),whole.dir(),.0125f,whole.farT()-cut);
                auto shadow=sampler(i), split=sampler(i);
                auto shadowState=freshState(), splitState=freshState();
                require(bounded->transmittance(shadow,prefix,false,true,&shadowState)==1.f &&
                        bounded->transmittance(shadow,suffix,true,false,&shadowState)==0.f,
                        "only the segment with the outward root occludes");
                require(bounded->sampleDistance(split,prefix,splitState,hit) && hit.exited,"clear prefix");
                splitState.distanceDiagnostic=&diagnostic;
                require(!bounded->sampleDistance(split,suffix,splitState,hit) && !hit.exited,
                        "transparent cut must retain outward rejection");
                close(cut+hit.t,*root,1e-6,"transparent cut moved the upcrossing");
            }
        }
    }
}

void testBackfaceScattering(const fs::path &path) {
    constexpr float step=.0625f;
    const Ray incoming(Vec3f(0.f,0.f,.5f),Vec3f(0.f,0.f,1.f),0,.25f);
    // An inward GPIS birth still uses an occupancy probe. Its field can
    // already be increasing while the probe is on the negative side.
    auto inwardState=[&](const LatticeCubicGpisMedium &medium) {
        auto birth=std::make_shared<FpGradientPathContext>();
        birth->owner=&medium; birth->rayOrigin=incoming.pos();
        birth->origin=Eigen::Vector3d(0,0,.5); birth->direction=Eigen::Vector3d::UnitZ();
        birth->value=0; birth->derivative=-.12; birth->gradient=birth->derivative*birth->direction;
        auto state=freshState();
        state.pathContext=birth;
        return state;
    };
    unsigned diffuseSeed=0;
    const std::string mirror=R"({"type":"mirror","albedo":1})";
    const std::string copper=R"({"type":"conductor","eta":[0.200438,0.924033,1.10221],"k":[3.91295,2.45285,2.14219]})";
    for (const auto &material : {mirror,copper}) {
        const auto medium=load(path,true,material==copper,"","",step,material);
        unsigned backfaces=0;
        for (unsigned i=0;i<2048 && backfaces<8;++i) {
            auto oracle=sampler(i), query=sampler(i), draw=sampler(i), shadow=sampler(i);
            oracle.uniformGenerator().nextI();
            const double probe=step*oracle.next1D();
            auto state=inwardState(*medium), shadowState=state, queryState=state;
            MediumSample surface;
            require(medium->sampleDistance(draw,incoming,state,surface),"conditioned specular flight");
            const auto event=std::dynamic_pointer_cast<const FpGradientEventContext>(surface.eventContext);
            if (!event || event->derivative<=0) continue;
            ++backfaces;
            if (material==mirror) diffuseSeed=i;
            const auto hit=medium->firstHitDistance(query,incoming,&queryState);
            require(hit.has_value(),"negative back face must give a geometric intersection");
            close(*hit,probe,1e-7,"back-face first-hit distance");
            require(medium->transmittance(shadow,incoming,false,false,&shadowState)==0.f,
                    "back face must still block shadows");
            require(!surface.exited,"conditioned specular probe can scatter on the back face");
            close(surface.t,probe,1e-7,"scattering distance at a negative probe");
            close(surface.p.z(),incoming.pos().z()+probe,1e-7,"back-face collision position");

            PhaseSample reflected;
            require(surface.phase->sample(draw,incoming.dir(),surface,reflected),"sample back-face reflection");
            const auto birth=std::dynamic_pointer_cast<const FpGradientPathContext>(reflected.pathContext);
            require(birth && birth->value==0 && birth->owner==medium.get(),"renew at the reflected GP contact");
            close(birth->gradient.z(),event->derivative,1e-11,"the phase must retain the physical gradient");
            close(birth->derivative,-event->derivative,1e-11,"signed reflected slope at a back face");
            close(birth->gradient.dot(birth->direction),birth->derivative,1e-11,"reflected gradient projection");
            const Eigen::Vector3d normal=birth->gradient.normalized();
            const Eigen::Vector3d expected=Eigen::Vector3d::UnitZ()-2*normal.z()*normal;
            const Eigen::Vector3d outgoing(reflected.w.x(),reflected.w.y(),reflected.w.z());
            require((expected-outgoing).norm()<2e-7,"back-face mirror direction");
            require(reflected.pdf>0 && std::isfinite(reflected.pdf),"finite sampled back-face density");
            close(surface.phase->pdf(incoming.dir(),reflected.w,surface)/reflected.pdf,1,5e-4,
                  "directional PDF matches the sampled back-face density");
            const Vec3f expectedWeight=material==mirror ? Vec3f(1.f) : Fresnel::conductorReflectance(
                Vec3f(.200438f,.924033f,1.10221f),Vec3f(3.91295f,2.45285f,2.14219f),-float(normal.z()));
            for (int c=0;c<3;++c)
                close(reflected.weight[c],expectedWeight[c],1e-5,"bounded's signed micro-material weight");

            std::shared_ptr<const MediumPathContext> connection;
            require(surface.phase->evalConnection(draw,incoming.dir(),reflected.w,surface,connection)==0.f &&
                    !connection,"a light connection cannot be constructed from a back-facing gradient");

            // The signed reflection starts towards the negative region. Bounded
            // tests its first interior probe after the geometry epsilon.
            const Ray next(surface.p,reflected.w,.00390625f,.15f);
            auto resume=sampler(i+700), offsetOracle=resume, visibility=resume;
            offsetOracle.uniformGenerator().nextI();
            const double nextProbe=double(next.nearT())+step*offsetOracle.next1D()/outgoing.norm();
            state.pathContext=birth;
            shadowState=state;
            MediumSample follow;
            require(medium->sampleDistance(resume,next,state,follow),"trace conditioned interior continuation");
            require(follow.exited || follow.t+1e-7>=nextProbe,"conditioned hit precedes its probe");
            require(medium->transmittance(visibility,next,true,false,&shadowState)==(follow.exited ? 1.f : 0.f),
                    "shadow and sampled flights agree on an interior continuation");
        }
        require(backfaces==8,"exercise conditioned back-face scattering");
    }
    const auto diffuse=load(path,true,false,"","",step,R"({"type":"lambert","albedo":1})");
    auto state=inwardState(*diffuse);
    auto draw=sampler(diffuseSeed);
    MediumSample surface;
    const bool accepted=diffuse->sampleDistance(draw,incoming,state,surface);
    require(!surface.exited,"a diffuse back face still gives a geometric hit");
    if (accepted) {
        PhaseSample sample;
        require(!surface.phase->sample(draw,incoming.dir(),surface,sample),"Lambert rejects the back hemisphere");
    }
    const auto mixed=load(path,true,false,"","",step,
        R"({"type":"conductor","eta":[1,0.924033,1.10221],"k":[0,2.45285,2.14219]})");
    const auto weight=mixed->signedReflectance(-.75);
    close(weight.x(),0,0,"index-matched channel has zero reflection at signed incidence");
    close(weight.y(),Fresnel::conductorReflectance(.924033f,2.45285f,-.75f),1e-5,
          "mixed-material green channel retains signed copper Fresnel");
    close(weight.z(),Fresnel::conductorReflectance(1.10221f,2.14219f,-.75f),1e-5,
          "mixed-material blue channel retains signed copper Fresnel");
}

void testInwardZeroOffset(const fs::path &path) {
    constexpr float step=.0625f,cut=step*.5f;
    const auto medium=load(path,true,false,"","",step);
    const Ray ray(Vec3f(0.f),Vec3f(0.f,0.f,-1.f),0,2*step);
    auto contact=std::make_shared<FpGradientPathContext>();
    contact->owner=medium.get();
    contact->origin.setZero();
    contact->rayOrigin=ray.pos();
    contact->value=0;
    contact->gradient=Eigen::Vector3d::UnitZ();
    contact->direction=-Eigen::Vector3d::UnitZ();
    contact->derivative=contact->gradient.dot(contact->direction);
    auto fullState=freshState();
    fullState.pathContext=contact;
    auto splitState=fullState;
    auto full=sampler(11043206), split=full, oracle=full;
    oracle.uniformGenerator().nextI();
    require(oracle.next1D()==0.f,"inward boundary case must draw exactly zero jitter");

    const auto wholeHit=medium->firstHitDistance(full,ray,&fullState);
    require(wholeHit.has_value(),"inward birth must reach the negative field at the first distinct probe");
    close(*wholeHit,step,1e-7,"zero jitter must skip the observed zero and advance one step");

    const Ray prefix(ray.pos(),ray.dir(),0,cut), suffix(prefix.hitpoint(),ray.dir(),.001f,2*step-cut);
    require(!medium->firstHitDistance(split,prefix,&splitState),"transparent prefix ends before the distinct probe");
    const auto suffixHit=medium->firstHitDistance(split,suffix,&splitState);
    require(suffixHit.has_value(),"transparent continuation must reach the pending interior probe");
    close(*suffixHit+cut,*wholeHit,1e-7,"transparent split must preserve the distinct probe position");
}

void testOrdinarySurfaceRenewal(const LatticeCubicGpisMedium &medium) {
    const Vec3f start(0.f,0.f,2.f), direction(0.f,0.f,-1.f);
    constexpr float cut=1.875f;
    const Ray prefix(start,direction,0,cut);
    const Ray suffix(prefix.hitpoint(),direction,0,1);
    const LatticeGaussianKernel kernel(Sigma,Ell);
    bool distinct=false;
    for (unsigned i=0;i<16;++i) {
        auto draw=sampler(i), initialSeed=sampler(i);
        const LatticeGaussianRay initial(kernel,initialSeed.uniformGenerator().nextI());
        auto state=freshState();
        MediumSample sample;
        require(medium.sampleDistance(draw,prefix,state,sample) && sample.exited,"ordinary surface reached");
        const auto endpoint=state;
        auto forward=sampler(i+500);
        require(medium.sampleDistance(forward,suffix,state,sample) && !sample.exited,"transparent continuation");
        const double original=reference(initial,2,-1,kernel.spacing,3)-cut;
        close(sample.t,original,1e-6,"transparent continuation keeps the same flight");

        // The cut is exactly a noise knot. An ordinary scatter along the same
        // direction observes the old nonzero field and its axial derivative.
        const auto old=initial.segment(int(cut/kernel.spacing));
        const double oldValue=mean(2-cut)+old[0];
        require(oldValue>0.04,"ordinary surface must be away from the zero level");
        auto oracle=sampler(i+500), transport=sampler(i+500);
        LatticeGaussianRay renewed(kernel,oracle.uniformGenerator().nextI());
        renewed.condition(float(old[0]),float(old[1]/kernel.spacing));
        const double expected=reference(renewed,2-cut,-1,kernel.spacing,1);
        state=endpoint;
        state.startsAtScatteringSurface=true;
        require(medium.sampleDistance(transport,suffix,state,sample) && !sample.exited,"ordinary surface continuation");
        close(sample.t,expected,1e-6,"ordinary surface renews at its actual value and projected derivative");
        distinct|=std::abs(original-expected)>1e-4;
    }
    require(distinct,"ordinary and transparent continuations must exercise distinct realizations");
}

void testInheritedOrdinaryTurn(const LatticeCubicGpisMedium &medium,const LatticeGaussianKernel &kernel,
        const Ray &prefix,Medium::MediumState plus,Medium::MediumState minus) {
    // The birth gradients differ by 2 along X. Both the incident Z ray and the
    // scattered Y ray are perpendicular to X, so their axial fields match.
    plus.startsAtScatteringSurface=minus.startsAtScatteringSurface=true;
    const Ray turn(prefix.hitpoint(),Vec3f(0.f,1.f,0.f),0,.25f);
    auto gain=[&](double t) {
        const int cell=int(t/kernel.spacing);
        return kernel.conditionedTransverse(cell,t/kernel.spacing-cell).meanScale;
    };
    for (unsigned i=0;i<64;++i) {
        auto a=plus,b=minus;
        auto ra=sampler(i+9000),rb=ra;
        MediumSample x,y;
        require(medium.sampleDistance(ra,turn,a,x) && medium.sampleDistance(rb,turn,b,y) &&
                x.exited==y.exited && x.t==y.t,"ordinary turn must retain the same new axial observations");
        if (x.exited) continue;
        PhaseSample hx,hy;
        require(x.phase->sample(ra,turn.dir(),x,hx) && y.phase->sample(rb,turn.dir(),y,hy),
                "sample reflected gradients after the ordinary turn");
        const auto gx=std::dynamic_pointer_cast<const FpGradientPathContext>(hx.pathContext);
        const auto gy=std::dynamic_pointer_cast<const FpGradientPathContext>(hy.pathContext);
        require(gx && gy,"collision after ordinary turn has full gradients");
        const Eigen::Vector3d expected(2*gain(prefix.farT())*gain(gx->origin.y()),0,0);
        require((gx->gradient-gy->gradient-expected).norm()<1e-8,
                "ordinary endpoint and next GPIS hit must both propagate transverse memory");
        return;
    }
    require(false,"ordinary turn must reach a new GPIS hit");
}

void testTransverseMemory(const fs::path &path) {
    writeMeanGrid(path,0.f);
    const LatticeGaussianKernel kernel(Sigma,Ell);
    for (bool varying : {false,true}) {
        const auto medium=load(path,true,varying,"","renewal+");
        const auto inherited=varying ? nullptr : load(path,true,false,"","renewal+",std::nullopt,Mirror,true);
        const auto inheritedThreeSigma=varying ? nullptr : load(path,true,false,"three_sigma","renewal+",std::nullopt,Mirror,true);
        rapidjson::Document doc;
        require(!medium->toJson(doc.GetAllocator())["inherit_full_gradient"].GetBool(),
                "projected birth gradient must be the default");
        if (inherited)
            require(inherited->toJson(doc.GetAllocator())["inherit_full_gradient"].GetBool(),
                    "full gradient selection must survive serialization");
        const Vec3f dir(0.f,0.f,1.f);
        const Ray ray(Vec3f(0.f),dir,0,.12f);
        auto birth=[&](const LatticeCubicGpisMedium &owner,double tangent) {
            auto contact=std::make_shared<FpGradientPathContext>();
            contact->owner=&owner;
            contact->rayOrigin=ray.pos();
            contact->origin.setZero();
            contact->value=0;
            contact->direction=Eigen::Vector3d::UnitZ();
            if (tangent<0) contact->direction=-Eigen::Vector3d::UnitX();
            contact->gradient=Eigen::Vector3d(tangent,0,.02);
            contact->derivative=contact->gradient.dot(contact->direction);
            auto state=freshState();
            state.advance();
            state.pathContext=contact;
            return state;
        };
        unsigned collisions=0, visible=0;
        for (unsigned i=0;i<256 && (collisions<4 || !visible);++i) {
            auto a=birth(*medium,1), b=birth(*medium,-1), shadow=b;
            auto da=sampler(i), db=sampler(i), ds=sampler(i);
            MediumSample x,y;
            require(medium->sampleDistance(da,ray,a,x) && medium->sampleDistance(db,ray,b,y),
                    "sample both surface-conditioned flights");
            require(x.exited==y.exited && x.t==y.t,"equal projected observations must give the same free flight");
            require(medium->transmittance(ds,ray,true,true,&shadow)==(x.exited ? 1.f : 0.f),
                    "GPIS shadow samples the surface-conditioned flight");
            MediumSample conditioned;
            if (inherited) {
                auto state=birth(*inherited,1);
                auto draw=sampler(i);
                require(inherited->sampleDistance(draw,ray,state,conditioned) &&
                        conditioned.exited==x.exited && conditioned.t==x.t,
                        "full gradient inheritance must preserve the matched first hit");
            }
            if (x.exited) { ++visible; continue; }
            require(x.t>0,"the first root after the observed GPIS surface must be distinct");
            PhaseSample px,py;
            da=sampler(i+8000); db=da;
            require(x.phase->sample(da,dir,x,px) && y.phase->sample(db,dir,y,py),"sample renewed mirror gradients");
            const auto gx=std::dynamic_pointer_cast<const FpGradientPathContext>(px.pathContext);
            const auto gy=std::dynamic_pointer_cast<const FpGradientPathContext>(py.pathContext);
            require(gx && gy && px.w==py.w && (gx->gradient-gy->gradient).squaredNorm()<1e-22,
                    "short-flight collision gradient must forget the transverse birth gradient");
            if (inherited) {
                auto normalAtHit=[&](const MediumSample &hit) -> Eigen::Vector3d {
                    auto draw=sampler(i+8000);
                    PhaseSample reflected;
                    require(hit.phase->sample(draw,dir,hit,reflected),"sample inherited collision gradient");
                    const auto context=std::dynamic_pointer_cast<const FpGradientPathContext>(reflected.pathContext);
                    require(bool(context),"full gradient must survive the reflection");
                    return context->gradient;
                };
                const auto actual=normalAtHit(conditioned);
                if (collisions==0) {
                    // The zero mean fixture is inside the coarse three-sigma bound.
                    auto selected=birth(*inheritedThreeSigma,1);
                    auto paired=sampler(i);
                    MediumSample threeSigma;
                    require(inheritedThreeSigma->sampleDistance(paired,ray,selected,threeSigma) &&
                            !threeSigma.exited && threeSigma.t==conditioned.t &&
                            (normalAtHit(threeSigma)-actual).norm()<1e-12,
                            "three-sigma pruning must use the same conditional hit gradient");
                }
                const double index=gx->origin.z()/kernel.spacing;
                const int cell=int(std::floor(index));
                const double u=index-cell;
                const auto law=kernel.conditionedTransverse(cell,u);
                const double scale=law.stddev/kernel.transverseStddev(u);
                close(actual.x(),law.meanScale+scale*gx->gradient.x(),1e-9,"inherited transverse mean and spread");
                close(actual.y(),scale*gx->gradient.y(),1e-9,"independent transverse noise with conditional spread");
                close(actual.z(),gx->gradient.z(),1e-12,"axial derivative belongs to the traced flight");

                const float cut=.5f*conditioned.t;
                const Ray prefix(ray.pos(),dir,0,cut), suffix(prefix.hitpoint(),dir,0,ray.farT()-cut);
                auto state=birth(*inherited,1);
                auto draw=sampler(i);
                MediumSample part;
                require(inherited->sampleDistance(draw,prefix,state,part) && part.exited,
                        "prefix before the first crossing must reach an ordinary endpoint");
                if (collisions==0) {
                    auto other=birth(*inherited,-1);
                    auto paired=sampler(i);
                    require(inherited->sampleDistance(paired,prefix,other,part) && part.exited,
                            "opposite transverse birth must reach the same ordinary endpoint");
                    testInheritedOrdinaryTurn(*inherited,kernel,prefix,state,other);
                }
                require(inherited->sampleDistance(draw,suffix,state,part) && !part.exited,
                        "a cut before the collision must continue the inherited flight");
                close(cut+part.t,conditioned.t,1e-6,"split full-gradient flight collision distance");
                require((normalAtHit(part)-actual).norm()<1e-7,
                        "splitting a flight must retain its original transverse birth and age");
            }
            ++collisions;
        }
        require(collisions>=4 && visible,"exercise both visibility outcomes next to the GPIS birth");
    }
    bool rejected=false;
    try { load(path,true,true,"","renewal+",std::nullopt,Mirror,true); }
    catch (const std::exception &) { rejected=true; }
    require(rejected,"full gradient inheritance must reject the unsupported nonstationary kernel");
}

void test(const LatticeCubicGpisMedium &plain,const LatticeCubicGpisMedium &pruned) {
    const Vec3f start(0.f,0.f,2.f),down(0.f,0.f,-1.f);
    const Ray whole(start,down,0,3);
    const LatticeGaussianKernel kernel(Sigma,Ell);
    for (unsigned i=0; i<32; ++i) {
        auto a=sampler(i), b=sampler(i), c=sampler(i), oracle=sampler(i);
        auto sa=freshState(), sb=freshState(), sc=freshState();
        MediumSample x,y,prefix,suffix;
        require(plain.sampleDistance(a,whole,sa,x) && !x.exited,"first plate collision");
        require(pruned.sampleDistance(b,whole,sb,y) && !y.exited,"pruned collision");
        const LatticeGaussianRay initial(kernel,oracle.uniformGenerator().nextI());
        close(x.t,reference(initial,2,-1,kernel.spacing,3),1e-6,"first downcrossing");
        close(y.t,x.t,1e-6,"pruning changed first downcrossing");

        const float cut=x.t-0.002f;
        const Ray first(start,down,0,cut), second(first.hitpoint(),down,0.01f,3-cut);
        require(pruned.sampleDistance(c,first,sc,prefix) && prefix.exited && sc.pathContext,
                "same-medium boundary should carry the positive flight");
        require(pruned.sampleDistance(c,second,sc,suffix) && !suffix.exited,
                "root inside geometry epsilon after a transparent cut");
        close(cut+suffix.t,x.t,1e-6,"split distance changed the realization");
        for (const auto *medium:{&plain,&pruned}) {
            auto r=sampler(i);
            auto state=freshState();
            require(medium->transmittance(r,first,false,true,&state)==1.f,"visible prefix");
            require(medium->transmittance(r,second,true,false,&state)==0.f,"occluded suffix");
            auto full=sampler(i);
            state=freshState();
            require(medium->transmittance(full,whole,false,false,&state)==0.f,"occluded whole ray");
        }

        PhaseSample phase;
        require(y.phase->sample(b,down,y,phase),"sampled reflection");
        const auto birth=std::dynamic_pointer_cast<const FpGradientPathContext>(phase.pathContext);
        require(birth && birth->owner==&pruned && birth->value==0 && birth->derivative>0,
                "phase must retain the zero value and outgoing surface gradient");
        std::shared_ptr<const MediumPathContext> connection;
        require(y.phase->evalConnection(b,down,phase.w,y,connection).max()>0 && connection,
                "a front-facing reflection supports the sampled light direction");
        const Ray outgoing(y.p,phase.w,0,8);
        const double speed=Eigen::Vector3d(phase.w.x(),phase.w.y(),phase.w.z()).norm();
        // Trace freshly seeded continuations through exactly the phase context
        // installed by the integrator. The opposite plate gives a second hit.
        auto transport=sampler(i+300), shadow=sampler(i+300), ref=sampler(i+300);
        sb.pathContext=phase.pathContext;
        auto branch=sb;
        MediumSample continuation;
        require(pruned.sampleDistance(transport,outgoing,sb,continuation) && !continuation.exited,
                "reflected ray reaches the other plate");
        require(pruned.transmittance(shadow,outgoing,false,false,&branch)==0.f,"continuation visibility");
        LatticeGaussianRay next(kernel,ref.uniformGenerator().nextI());
        const double z=birth->origin.z(), dz=birth->direction.z();
        next.condition(float(-mean(z)),float(birth->derivative-dz));
        close(continuation.t,reference(next,z,dz,kernel.spacing,8)/speed,2e-6,
              "conditioned second downcrossing");
    }
}

void testParameterFields() {
    using V=Eigen::Vector3d;
    auto loadCovariance=[](const std::string &json) {
        Scene scene;
        JsonDocument doc(Path("lattice-covariance.json"),json);
        return std::dynamic_pointer_cast<ProceduralNonstationaryCovariance>(scene.fetchCovarianceFunction(doc));
    };
    const auto k=loadCovariance(R"({"type":"proc_nonstationary","cov":{"type":"squared_exponential","sigma":2,"lengthScale":0.5},"var":{"type":"noise","noise":"left_right","min":0.4,"max":0.7,"start":-1,"end":1},"ls":{"type":"noise","noise":"front_back","min":0.2,"max":0.5,"start":0.1234567890123,"end":0.75}})");
    const LatticeNonstationaryParameters params(*k);
    const V origin=V::Zero(), forward=V::UnitZ();
    const auto split=params.cuts(origin,forward);
    close(split[0],0.1234567890123,1e-15,"precise right-hand width ramp plane");
    close(split[1],0.75,1e-15,"width ramp exit plane");
    require(!std::isfinite(split[2]),"transverse amplitude ramp adds no ray cut");
    const auto left=params.at(origin,forward,split[0],-1);
    const auto right=params.at(origin,forward,split[0],1);
    close(left.ell,right.ell,1e-15,"value continuity at a ramp split");
    close(right.ell,0.1,1e-12,"local physical length includes stationary base");
    close(right.sigma,2*(std::sqrt(1.4*1.7)-1),1e-12,"local physical amplitude includes stationary base");
    const double slope=.5*1.2*std::log(1.5/1.2)/(.75-split[0]);
    close(left.ellSlope,0,0,"outside width derivative");
    close(right.ellSlope,slope,1e-12,"inside width derivative");
    const V reverseOrigin(0,0,1);
    const auto back=params.cuts(reverseOrigin,-forward);
    close(params.at(reverseOrigin,-forward,back[1],-1).ellSlope,-slope,1e-12,"reverse width derivative");
    close(params.at(reverseOrigin,-forward,back[1],1).ellSlope,0,0,"reverse exterior derivative");

    const TwoLevelLatticeModel twoLevel(*k,0.5);
    require(twoLevel.levelPlanes.size()==1,"test ramp crosses exactly one sparse convolution octave");
    const auto &plane=twoLevel.levelPlanes.front();
    close(plane.ell,0.5*0.4,1e-12,"octave scale includes the stationary base length");
    for (int sign : {1,-1}) {
        const V o=sign==1 ? origin : reverseOrigin;
        const V d=double(sign)*forward;
        const double cut=(plane.coordinate-o.z())/d.z();
        TwoLevelLatticeRayField field(twoLevel,o,d,711);
        const auto before=field.piece(cut-1e-8), after=field.piece(cut);
        close(before.end,cut,1e-14,"left piece ends at octave transition");
        close(after.start,cut,1e-14,"right piece starts at octave transition");
        const auto l=field.segment(before), r=field.segment(after);
        close(l[0]+l[1]+l[2]+l[3],r[0],1e-12,"mixed realization continuous at octave boundary");
        const auto coldSegment=[&](const LatticeNoisePiece &piece) {
            return TwoLevelLatticeRayField(twoLevel,o,d,711).segment(piece);
        };
        require(r==coldSegment(after),"shared octave endpoint must use the outgoing octave derivative");

        const auto first=field.piece(0), second=field.piece(first.end);
        field.segment(first);
        require(field.segment(second)==coldSegment(second),"shared lattice knot changed the cubic");
        for (double crease:params.cuts(o,d)) {
            if (!std::isfinite(crease)) continue;
            const auto entering=field.piece(crease-1e-8), leaving=field.piece(crease);
            require(entering.end==crease && leaving.start==crease,"width ramp crease must split the pieces");
            field.segment(entering);
            require(field.segment(leaving)==coldSegment(leaving),"shared ramp endpoint must use the outgoing slope");
        }
        // Just below the octave plane, rounding can already select the octave
        // boundary rule. The two sides still need their own derivative.
        const double nearCut=std::nextafter(cut,before.start);
        const LatticeNoisePiece nearLeft{before.cell,before.start,nearCut}, nearRight{before.cell,nearCut,cut};
        field.segment(nearLeft);
        require(field.segment(nearRight)==coldSegment(nearRight),"one-sided octave derivative near the plane");

        field.segment(first);
        field.condition(0.042,-0.51);
        TwoLevelLatticeRayField conditioned(twoLevel,o,d,711);
        conditioned.condition(0.042,-0.51);
        require(field.segment(second)==conditioned.segment(second),"conditioning must discard the prior endpoint");
        const auto c=field.segment(first);
        close(c[0],0.042,1e-6,"two-level field conditions on the total value");
        close(c[1]/first.width(),-0.51,1e-5,"two-level field conditions on the total axial derivative");
    }
    // A descending ramp also exercises the anchor at its far end. Its binary
    // transition is at physical length 0.18, distinct from the old 0.2.
    const auto descending=loadCovariance(R"({"type":"proc_nonstationary",
        "cov":{"type":"squared_exponential","sigma":1,"lengthScale":0.5},
        "ls":{"type":"noise","noise":"front_back","min":0.5,"max":0.18,"start":0,"end":1}})");
    const TwoLevelLatticeModel dyadic(*descending,.5,TwoLevelLatticeKernel::DefaultRadiusInEll,true);
    const auto &dk=dyadic.kernel;
    const double h=dk.spacingForLevel(0);
    close(h,.045,1e-12,"dyadic anchor uses the physical minimum");
    require(dk.spacingForLevel(1)==2*h && dk.spacingForLevel(2)==4*h,"nested spacings");
    require(dyadic.levelPlanes.size()==1,"one interior dyadic transition");
    const auto &boundary=dyadic.levelPlanes.front();
    close(boundary.ell,.18,1e-12,"first dyadic transition");
    close(dyadic.parameters.at(origin,forward,boundary.coordinate,1).ell,boundary.ell,1e-12,"invert length ramp");
    // At an exact level transition the frozen observation and the outgoing
    // curve can use different octave pairs. Compare to an uncached ray.
    for (const auto *model : {&twoLevel,&dyadic}) for (int sign : {-1,1}) {
        const V o(0.,0.,model->levelPlanes.front().coordinate), d=sign*forward;
        TwoLevelLatticeRayField field(*model,o,d,711);
        const auto first=field.piece(0.);
        const auto p=field.at(0.,1);
        TwoLevelLatticeRay reference(model->kernel,711);
        reference.condition(p.forGradient(true),.042,-.51);
        const auto jet=reference.endpoint(0.,p,1);
        const auto birth=field.condition(.042,-.51,true);
        require(birth.value==jet.value && birth.slope==jet.slope,"cache outgoing side at octave crease");
        V response=V::Zero();
        double sd;
        field.transverse(first,0.,response,sd);
        close(birth.parameterSlope,response.dot(d),0.,"frozen octave derivative projection");
        const auto c=field.segment(first);
        require(c[0]==jet.value && c[1]==jet.slope*first.width(),"frozen crease geometry");
    }
    for (int sign : {1,-1}) {
        const V o=sign==1 ? origin : reverseOrigin;
        const V d=double(sign)*forward;
        const double cut=(boundary.coordinate-o.z())/d.z();
        TwoLevelLatticeRayField field(dyadic,o,d,711);
        const auto a=field.piece(cut-1e-8), b=field.piece(cut);
        require(a.end==cut && b.start==cut,"dyadic traversal splits at octave change");
        const auto l=field.segment(a), r=field.segment(b);
        close(l[0]+l[1]+l[2]+l[3],r[0],1e-12,"dyadic value continuity");
        require(r==TwoLevelLatticeRayField(dyadic,o,d,711).segment(b),"dyadic crease evaluated on correct side");
    }
    // Hold ell and sigma constant between levels. Compare independent layer
    // cubics to the mixed field at knots, midpoints and non-knot probes.
    const double z=std::log(1.27/1.5)/std::log(1.18/1.5);
    const V fixed(0,0,z), tangent=V::UnitY();
    TwoLevelLatticeRayField nested(dyadic,fixed,tangent,711);
    const auto p=nested.at(0,1);
    close(p.ell,3*h,1e-12,"equal weights on two adjacent dyadic levels");
    const LatticeGaussianKernel shape(1,1,.5f,TwoLevelLatticeKernel::DefaultRadiusInEll);
    LatticeGaussianRay fine(shape,711),coarse(shape,712);
    for (int i : {0,1,2,3,19,11,12}) {
        const auto cell=nested.piece(i*h);
        require(cell.start==i*h && cell.end==(i+1)*h,"dyadic piece uses the fine grid");
        const auto c=nested.segment(cell), f=fine.segment(i), g=coarse.segment(i/2);
        for (double u : {0.,.37,1.}) {
            const double v=((i%2)+u)*.5;
            const double scale=p.sigma/std::sqrt(2.);
            close(CubicDowncrossing::value(c,u),scale*(CubicDowncrossing::value(f,u)+
                  CubicDowncrossing::value(g,v)),1e-11,"dyadic mixed cubic value");
            close(CubicDowncrossing::slope(c,u),scale*(CubicDowncrossing::slope(f,u)+
                  .5*CubicDowncrossing::slope(g,v)),1e-11,"dyadic mixed cubic slope");
        }
    }

    // This ray crosses only amplitude creases, with constant octave weights.
    const V amplitudeOrigin(-1.27,0,0), alongX=V::UnitX();
    TwoLevelLatticeRayField alongRamp(twoLevel,amplitudeOrigin,alongX,711);
    for (double crease:params.cuts(amplitudeOrigin,alongX)) {
        if (!std::isfinite(crease)) continue;
        alongRamp.segment(alongRamp.piece(crease-1e-8));
        const auto outgoing=alongRamp.piece(crease);
        TwoLevelLatticeRayField cold(twoLevel,amplitudeOrigin,alongX,711);
        require(alongRamp.segment(outgoing)==cold.segment(outgoing),"shared amplitude crease must use the outgoing slope");
    }

    const NonstationaryLatticeGaussianKernel kernel(params.minEll,params.maxEll,params.maxSigma,
        params.maxSigmaGradient,params.maxEllGradient);
    const NonstationaryLatticeGaussianRay noise(kernel,175);
    V mean=V::Zero();
    double sd;
    params.transverse(kernel,noise,origin,forward,0.,mean,sd);
    const auto atBirth=params.at(origin,forward,0.,1);
    close(sd,noise.originStddev(atBirth)/atBirth.ell,1e-12,"finite transverse birth variance");
    mean.setZero();
    params.transverse(kernel,noise,origin,forward,.3,mean,sd);
    auto value=[&](double x) {
        const auto local=params.at(V(x,0,0),forward,.3,1);
        double sum=0;
        kernel.forEachKnot(.3,local,[&](std::int64_t i,double b,double,double,double) {
            sum+=noise.coefficient(i)*b;
        });
        return sum;
    };
    close(mean.x(),(value(1e-5)-value(-1e-5))/(2e-5),1e-8,"transverse derivative includes amplitude variation");
    require(sd>0 && std::isfinite(sd),"finite transverse residual variance");
    const auto anisotropic=loadCovariance(R"({"type":"proc_nonstationary","cov":{"type":"squared_exponential"},"ls":{"type":"constant","val":[1,1,1.1]}})");
    bool rejected=false;
    try { LatticeNonstationaryParameters unsupported(*anisotropic); }
    catch (const std::invalid_argument &) { rejected=true; }
    require(rejected,"unequal local widths must be rejected");
}

void testForwardGradient(const LatticeCubicGpisMedium &twoLevel) {
    auto config=serialize(twoLevel);
    require(!config.contains("sdf_gradient_mode"),"analytic gradient is implicit");
    // Move the zero just below the crease at z=2. The ray hits the same
    // cubic, but the forward stencil reaches across the crease.
    config["gaussian_process"]["mean"]["offset"]=-1.99925;
    config["gaussian_process"]["mean"]["scale"]=1000;
    config["sdf_gradient_mode"]="analytic";
    auto analytic=loadJson(config.dump());
    config["sdf_gradient_mode"]="forward_difference";
    const auto saved=serialize(*loadJson(config.dump()));
    require(saved.at("sdf_gradient_mode")=="forward_difference","forward gradient serialization");
    auto forward=loadJson(saved.dump());
    const Vec3d p(0.,0.,1.99925);
    close(analytic->meanGradient(p).z(),1000.,1e-7,"analytic slope at crease");
    close(forward->meanGradient(p).z(),500.,1e-6,"forward slope across crease");
    const Ray ray(Vec3f(0.f,0.f,2.f),Vec3f(.6f,0.f,-.8f),0,.01f);
    auto a=sampler(12), b=sampler(12);
    auto stateA=freshState(),stateB=freshState();
    MediumSample hitA,hitB;
    require(analytic->sampleDistance(a,ray,stateA,hitA) && !hitA.exited &&
            forward->sampleDistance(b,ray,stateB,hitB) && !hitB.exited,"forward-gradient test surface");
    const auto ea=std::dynamic_pointer_cast<const FpGradientEventContext>(hitA.eventContext);
    const auto eb=std::dynamic_pointer_cast<const FpGradientEventContext>(hitB.eventContext);
    require(ea && eb && ea->position==eb->position,"forward gradients preserve first intersection");
    const Vec3d point(eb->position.x(),eb->position.y(),eb->position.z());
    const Vec3d delta=forward->meanGradient(point)-analytic->meanGradient(point);
    require(delta.z()<-100.,"stencil must cross the crease");
    ConditionalGpis::Random randomA(a),randomB(b);
    const Eigen::Vector3d change=eb->gradient->sample(randomB)-ea->gradient->sample(randomA);
    require((change-Eigen::Vector3d(delta.x(),delta.y(),delta.z())).norm()<1.e-6,
            "forward SDF gradient applies to both axial and transverse components");
}

void testFrozenGradient(const LatticeCubicGpisMedium &twoLevel) {
    using V=Eigen::Vector3d;
    auto config=serialize(twoLevel);
    require(!config.contains("kernel_gradient_mode"),"full kernel gradient is implicit");
    // At this crossing sigma changes across the ray and ell along it.
    config["gaussian_process"]["mean"]["offset"]=-.6;
    config["kernel_gradient_mode"]="full";
    const auto full=loadJson(config.dump());
    config["kernel_gradient_mode"]="frozen";
    const auto saved=serialize(*loadJson(config.dump()));
    require(saved.at("kernel_gradient_mode")=="frozen" && !saved.contains("sdf_gradient_mode"),
            "frozen kernel gradient serializes independently");
    const auto frozen=loadJson(saved.dump());
    Scene scene;
    JsonDocument doc(Path("lattice-frozen.json"),config["gaussian_process"]["covariance"].dump());
    const auto cov=std::dynamic_pointer_cast<ProceduralNonstationaryCovariance>(scene.fetchCovarianceFunction(doc));
    const TwoLevelLatticeModel model(*cov,.5);
    const V origin(0,0,2), direction(0,0,-1);
    const Ray ray(Vec3f(0.f,0.f,2.f),Vec3f(0.f,0.f,-1.f),0,3);
    for (unsigned i=0;i<8;++i) {
        auto a=sampler(i),b=sampler(i),ref=sampler(i);
        auto stateA=freshState(),stateB=freshState();
        MediumSample hitA,hitB;
        require(full->sampleDistance(a,ray,stateA,hitA) && !hitA.exited &&
                frozen->sampleDistance(b,ray,stateB,hitB) && !hitB.exited,"frozen gradient collision");
        const auto ea=std::dynamic_pointer_cast<const FpGradientEventContext>(hitA.eventContext);
        const auto eb=std::dynamic_pointer_cast<const FpGradientEventContext>(hitB.eventContext);
        require(ea && eb && ea->position==eb->position,"freezing gradients preserves first intersection");
        TwoLevelLatticeRayField field(model,origin,direction,ref.uniformGenerator().nextI());
        const double t=origin.z()-ea->position.z();
        V response=V::Zero();
        double sd;
        field.transverse(field.piece(t),t,response,sd);
        require(std::abs(response.x())>1e-9 && std::abs(response.z())>1e-9,"test both parameter gradients");
        ConditionalGpis::Random ra(a),rb(b);
        const V change=ea->gradient->sample(ra)-eb->gradient->sample(rb);
        require((change-response).norm()<1e-9,"remove only the two parameter gradients");
    }
    TwoLevelLatticeRayField field(model,V(0,0,.6),direction,711);
    const auto birth=field.condition(.01,-.15,true);
    const auto first=field.piece(0.);
    const auto c=field.segment(first);
    V response=V::Zero();
    double sd;
    field.transverse(first,0.,response,sd);
    require(birth.value==c[0] && birth.slope*first.width()==c[1],"frozen geometric birth jet");
    close(birth.parameterSlope,response.dot(direction),0.,"frozen birth projection");
    close(c[0],.01,1e-6,"frozen conditioning preserves the value");
    close(c[1]/first.width()-response.dot(direction),-.15,1e-5,"condition on the frozen derivative");
}

void testVarying(const LatticeCubicGpisMedium &plain,const LatticeCubicGpisMedium &pruned) {
    const Ray whole(Vec3f(0.f,0.f,2.f),Vec3f(0.f,0.f,-1.f),0,3);
    for (unsigned i=0;i<64;++i) {
        auto a=sampler(i), b=sampler(i), split=sampler(i), vis=sampler(i);
        auto stateA=freshState(), stateB=freshState(), stateSplit=freshState(), stateVis=freshState();
        MediumSample h0,h1,prefix,suffix;
        require(plain.sampleDistance(a,whole,stateA,h0) && !h0.exited,"nonstationary first collision");
        require(pruned.sampleDistance(b,whole,stateB,h1) && !h1.exited,"nonstationary pruned collision");
        close(h0.t,h1.t,1e-6,"nonstationary pruning changed collision");
        const float cut=0.7f;
        const Ray first(whole.pos(),whole.dir(),0,cut), second(first.hitpoint(),whole.dir(),0,3-cut);
        require(pruned.sampleDistance(split,first,stateSplit,prefix) && prefix.exited,"nonstationary exterior prefix");
        require(pruned.sampleDistance(split,second,stateSplit,suffix) && !suffix.exited,"nonstationary suffix");
        close(h0.t,cut+suffix.t,1e-6,"nonstationary cut changed the original flight");
        require(pruned.transmittance(vis,whole,false,true,&stateVis)==0.f,"nonstationary visibility");

        PhaseSample phase;
        require(h1.phase->sample(b,whole.dir(),h1,phase),"nonstationary mirror phase");
        const auto birth=std::dynamic_pointer_cast<const FpGradientPathContext>(phase.pathContext);
        require(birth && birth->derivative>0 && birth->gradient.allFinite(),"nonstationary outgoing gradient");
        const Ray next(h1.p,phase.w,0,10);
        stateA.pathContext=phase.pathContext;
        auto stateShadow=stateA;
        auto r=sampler(700+i),shadow=sampler(700+i);
        MediumSample outgoing;
        require(pruned.sampleDistance(r,next,stateA,outgoing),"nonstationary conditioned free flight");
        require(outgoing.exited || outgoing.t>0,"nonstationary surface birth self-hit");
        require(pruned.transmittance(shadow,next,true,true,&stateShadow)==(outgoing.exited ? 1.f : 0.f),
                "nonstationary conditioned visibility");
    }
}
}

int main(int argc,char **argv) try {
    const auto dir=argc>1 ? fs::absolute(argv[1]) : fs::current_path();
    fs::create_directories(dir);
    const auto path=dir/"lattice-test-plates.vdb";
    openvdb::initialize();
    testProcessBoxExit();
    testParameterFields();
    writeMeanGrid(path);
    testLatticeBsdfs(path);
    testVdbTextures(path);
    testGridParameters(path);
    testAcceleratedTraversal(path);
    testFreshEntry(path);
    testBackfaceScattering(path);
    testInwardZeroOffset(path);
    const auto plain=load(path,false), pruned=load(path,true);
    rapidjson::Document doc;
    require(std::string(plain->toJson(doc.GetAllocator())["correlation_context"].GetString())=="renewal+",
            "default correlation context is renewal+");
    require(plain->toJson(doc.GetAllocator())["step_size"].GetFloat()==0.01f,
            "default entry probe step matches the Dragon scene");
    bool rejected=false;
    try { load(path,false,false,"","global"); }
    catch (const std::exception &) { rejected=true; }
    require(rejected,"unsupported correlation context must be rejected");
    test(*plain,*pruned);
    testOrdinarySurfaceRenewal(*pruned);
    const auto varyingPlain=load(path,false,true),varyingPruned=load(path,true,true);
    testVarying(*varyingPlain,*varyingPruned);
    const auto loadTwoLevel=[&](bool prune,const std::string &extra="") {
        return load(path,prune,true,"","",std::nullopt,Mirror,false,
                    R"("lattice_multiresolution":true,)"+extra);
    };
    const auto twoLevelPlain=loadTwoLevel(false),twoLevelPruned=loadTwoLevel(true);
    testVarying(*twoLevelPlain,*twoLevelPruned);
    testForwardGradient(*twoLevelPlain);
    testFrozenGradient(*twoLevelPlain);
    const std::string forwardMode=R"("sdf_gradient_mode":"forward_difference",)";
    testVarying(*loadTwoLevel(false,forwardMode),*loadTwoLevel(true,forwardMode));
    const std::string frozenMode=R"("kernel_gradient_mode":"frozen",)";
    testVarying(*loadTwoLevel(false,forwardMode+frozenMode),*loadTwoLevel(true,forwardMode+frozenMode));
    testVarying(*load(path,false,true,"","",std::nullopt,Mirror,false,frozenMode),
                *load(path,true,true,"","",std::nullopt,Mirror,false,frozenMode));
    require(!varyingPlain->toJson(doc.GetAllocator()).HasMember("lattice_multiresolution"),
            "existing single-resolution scenes retain their serialization");
    require(twoLevelPruned->toJson(doc.GetAllocator())["lattice_multiresolution"].GetBool(),
            "two-level opt-in serialization");
    rejected=false;
    try { loadTwoLevel(false,R"("kernel_radius_in_ell":4,)"); }
    catch (const std::exception &) { rejected=true; }
    require(rejected,"two-level mode must explain an incompatible support override");
    const std::string dyadicOption=R"("lattice_dyadic":true,)";
    const auto nested=loadTwoLevel(false,dyadicOption), nestedPruned=loadTwoLevel(true,dyadicOption);
    testVarying(*nested,*nestedPruned);
    const auto nestedJson=nested->toJson(doc.GetAllocator());
    require(nestedJson["lattice_dyadic"].GetBool() &&
            !twoLevelPlain->toJson(doc.GetAllocator()).HasMember("lattice_dyadic"),"opt-in dyadic serialization");
    rapidjson::StringBuffer nestedBuffer;
    rapidjson::Writer<rapidjson::StringBuffer> nestedWriter(nestedBuffer);
    nestedJson.Accept(nestedWriter);
    const auto nestedRestored=loadJson(nestedBuffer.GetString());
    testVarying(*nestedRestored,*nestedPruned);
    const auto shortKernel=loadTwoLevel(false,R"("multires_kernel_radius_in_ell":1.5,)");
    const auto description=shortKernel->toJson(doc.GetAllocator());
    require(description["multires_kernel_radius_in_ell"].GetFloat()==1.5f,"serialize custom octave radius");
    require(!twoLevelPlain->toJson(doc.GetAllocator()).HasMember("multires_kernel_radius_in_ell"),
            "implicit octave radius stays implicit");
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    description.Accept(writer);
    const auto restored=loadJson(buffer.GetString());
    const Ray ray(Vec3f(0.f,0.f,2.f),Vec3f(0.f,0.f,-1.f),0,3);
    auto shortSampler=sampler(0), restoredSampler=shortSampler, defaultSampler=shortSampler;
    const auto shortHit=shortKernel->firstHitDistance(shortSampler,ray,nullptr);
    require(shortHit && shortHit==restored->firstHitDistance(restoredSampler,ray,nullptr),
            "round-tripping the octave radius preserves the hit");
    require(shortHit!=twoLevelPlain->firstHitDistance(defaultSampler,ray,nullptr),
            "the custom octave radius changes the sampled hit");
    auto radiusRejected=[&](bool varying,const std::string &fields) {
        try { load(path,false,varying,"","",std::nullopt,Mirror,false,fields); }
        catch (const std::exception &) { return true; }
        return false;
    };
    require(radiusRejected(true,dyadicOption),"dyadic option requires a two-level lattice");
    require(radiusRejected(false,R"("lattice_multiresolution":true,)"+dyadicOption),
            "dyadic option requires procedural covariance");
    require(radiusRejected(true,R"("multires_kernel_radius_in_ell":1.5,)"),"reject an unused single-level override");
    require(radiusRejected(false,R"("lattice_multiresolution":true,"multires_kernel_radius_in_ell":1.5,)"),
            "reject an unused stationary override");
    require(radiusRejected(true,R"("lattice_multiresolution":true,"multires_kernel_radius_in_ell":0.5,)"),
            "octave radius must resolve both value and slope");
    testTransverseMemory(dir/"lattice-test-zero.vdb");
    testOrdinaryDirectLighting(dir/"lattice-test-zero.vdb");
    testPruningModes(dir/"lattice-test-plateau.vdb");
    std::cout<<"stationary and nonstationary lattice distance, visibility, split rays and reflection passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr<<"lattice medium test failed: "<<e.what()<<'\n';
    return 1;
}

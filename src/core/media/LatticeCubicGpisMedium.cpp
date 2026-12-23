#include "LatticeCubicGpisMedium.hpp"
#include "ClassicGlobalFpGradientMedium.hpp"
#include "LatticeBsdfPhase.hpp"
#include "LatticeMaterialIds.hpp"
#include "GpisSdfGrid.hpp"
#include "GpisSdfCubicRay.hpp"
#include "LatticeNonstationaryParameters.hpp"
#if OPENVDB_AVAILABLE
#include "GridLatticeRayField.hpp"
#endif
#include "TwoLevelLatticeRayField.hpp"
#include "io/JsonObject.hpp"
#include "math/CubicDowncrossing.hpp"
#include "math/NonstationaryLatticeGaussianNoise.hpp"
#include <type_traits>
#include "math/LatticeIntervalPredictor.hpp"
#include <atomic>
#include <Eigen/LU>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace Tungsten {
namespace cg = ConditionalGpis;

// Immutable after prepareForRender, except for opt-in diagnostic counters.
// Worker flights accumulate locally so the default path has no shared writes.
struct LatticeAcceleration {
#if OPENVDB_AVAILABLE
    LatticeBandIndex band;
    GpisSdfCubicRay::SlopeFactors factors;
    std::unique_ptr<GridLatticeModel> gridModel;
#endif
    LatticeIntervalPredictor predictor[2];
    double plateau[2]{};
    double maxSigma=0;
    double noiseSlope=std::numeric_limits<double>::infinity();
    int maxSteps=0;
    bool profile=false;
    enum Counter { Flights, Renewals, Pieces, Cubics, BandJumps, SignedJumps, NodeTests,
        NodeJumps, ConditionedJumps, KnotJumps, KnotsPassed, Tried2, Tried4, Skipped2, Skipped4, Knots,
        AxialConvolutions, CrossKnots, CrossBoth, EarlyTests, EarlyJumps,
        EarlyPartialJumps, EarlyInteriorKnots, BezierTests, BezierRejects, RootRefinements, Count };
    std::atomic<std::uint64_t> totals[Count]{};
    LatticeAcceleration() {
        const char *env=std::getenv("TUNGSTEN_LATTICE_STATS");
        profile=env && std::string(env)=="1";
        for (auto &i : totals) i.store(0,std::memory_order_relaxed);
    }
    struct Stats {
        LatticeAcceleration *dest;
        std::uint64_t counts[Count]{};
        std::uint64_t *previous=nullptr;
        explicit Stats(LatticeAcceleration *data) : dest(data->profile ? data : nullptr) {
            if (dest) {
                previous=NonstationaryLatticeGaussianRay::evaluationCounter;
                NonstationaryLatticeGaussianRay::evaluationCounter=&counts[AxialConvolutions];
            }
        }
        ~Stats() {
            if (dest) NonstationaryLatticeGaussianRay::evaluationCounter=previous;
            if (dest) for (int i=0;i<Count;++i)
                if (counts[i]) dest->totals[i].fetch_add(counts[i],std::memory_order_relaxed);
        }
    };
    ~LatticeAcceleration() {
        if (!profile || !totals[Flights].load()) return;
        const char *keys[]={"flights","conditioned","noise_pieces","tested_cubics","band_jumps",
            "negative_band_jumps","node_tests","node_jumps","conditioned_jumps","knot_jumps","knots_passed","tried_two",
            "tried_four","accepted_two","accepted_four","predictor_knots",
            "nonstationary_axial_convolutions","node_cross_knot","node_cross_both",
            "early_tests","early_jumps","early_partial_jumps","early_interior_knots",
            "bezier_tests","bezier_rejections","root_refinements"};
        static_assert(sizeof(keys)/sizeof(*keys)==Count,"profile keys");
        std::ostringstream s;
        s<<"LATTICE_STATS {";
        for (int i=0;i<Count;++i) s<<(i?",":"")<<'"'<<keys[i]<<"\":"<<totals[i].load();
#if OPENVDB_AVAILABLE
        s<<",\"blocks8\":"<<band.nodes.size()<<",\"refined_bricks\":"<<band.bricks.size();
#endif
        s<<"}\n";
        std::fputs(s.str().c_str(),stdout);
    }
};

struct VaryingLatticeModel {
    LatticeNonstationaryParameters parameters;
    NonstationaryLatticeGaussianKernel kernel;
    VaryingLatticeModel(const ProceduralNonstationaryCovariance &cov, float spacing, float radius)
    : parameters(cov), kernel(parameters.minEll,parameters.maxEll,parameters.maxSigma,
            parameters.maxSigmaGradient,parameters.maxEllGradient,spacing,radius) {
        const auto widths=parameters.plateaus();
        kernel.cachePlateaus(widths[0],widths[1]);
    }
};

namespace {
using Cubic = CubicDowncrossing::Cubic;
using Vector = Eigen::Vector3d;
Vector eigen(const Vec3f &p) { return {p.x(),p.y(),p.z()}; }
Vector eigen(const Vec3d &p) { return {p.x(),p.y(),p.z()}; }
Vec3d vec(const Vector &p) { return Vec3d(p.x(),p.y(),p.z()); }

using NoisePiece = LatticeNoisePiece;

using Acc=LatticeAcceleration;

// For a stationary noise cubic the three derivative Bezier coefficients
// are linear forms in the same standard normals. Their largest Euclidean
// norm bounds the RMS slope at every phase by convexity.
double stationarySlopeBound(const LatticeGaussianKernel &kernel) {
    std::vector<std::array<double,2>> left;
    kernel.forEachWeight(0,0.,[&](std::int64_t,double b,double d){ left.push_back({b,d}); });
    std::size_t i=0;
    double v[3]={};
    kernel.forEachWeight(0,1.,[&](std::int64_t,double b,double d) {
        const auto a=left[i++];
        const double mid=3*(b-a[0])/kernel.spacing-a[1]-d;
        v[0]+=a[1]*a[1]; v[1]+=mid*mid; v[2]+=d*d;
    });
    return (1.+1.e-5)*std::sqrt(std::max({v[0],v[1],v[2]}));
}

// Upper envelope for the tapered continuous knot-weight derivative.
// A Hermite piece has middle derivative control 3*(B1-B0)/h-D0-D1,
// bounded by 5L when the underlying weight derivative is bounded by L.
template<class Params> double varyingSlopeBound(const Params &p,const NonstationaryLatticeGaussianKernel &kernel,
                                                  double factor=5.001) {
    const double s=kernel.spacing/p.minEll, radius=kernel.radiusInEll;
    const double taper=std::min(.5,.5*radius), edge=radius-taper;
    const double strip=.894*(1.5/taper)*std::exp(-edge*edge)*std::sqrt(2*(taper+s));
    const double value=std::sqrt(1.+.799*s);
    const double shift=std::sqrt(1.+1.175*s)+strip;
    const double length=std::sqrt(.5+.725*s)+radius*strip;
    return factor*(p.maxSigmaGradient*value + (p.maxSigma/p.minEll)*(shift+p.maxEllGradient*length));
}

#if OPENVDB_AVAILABLE
// Statistics are stored separately so stationary fields pay no per-node cost.
// For tabulated parameters jets are split at every face. Procedural endpoints
// can straddle a block, so extend that block by one complete lattice spacing.
void prepareNodeSlopes(Acc &a,const GpisSdfGrid &g,const VaryingLatticeModel *proc,double slopeFactor) {
    if (!(a.noiseSlope>0. && std::isfinite(a.noiseSlope)) || (!proc && !a.gridModel)) return;
    const auto dim=g.macrocellDimensions,parents=g.parentDimensions;
    a.factors[0].resize(g.macrocells.size());
    a.factors[1].assign(g.parents.size(),0.);
    const Eigen::Matrix3d inv=g.worldToIndex.inverse();
    const Vector half=inv.cwiseAbs()*Vector::Constant(4.);
    for (int z=0;z<dim.z();++z) for (int y=0;y<dim.y();++y) for (int x=0;x<dim.x();++x) {
        const auto i=(std::size_t(z)*dim.y()+y)*dim.x()+x;
        double rate=a.noiseSlope;
        if (a.gridModel) {
            const auto bounds=a.gridModel->brickBounds(Vec3i(x,y,z)*8);
            rate=varyingSlopeBound(bounds,a.gridModel->kernel,slopeFactor);
        } else if (x && y && z && x+1<dim.x() && y+1<dim.y() && z+1<dim.z() && inv.allFinite()) {
            const auto &p=proc->parameters;
            const Vec3i q=g.macrocellOrigin+Vec3i(x,y,z)*8+Vec3i(4);
            const Vector c=inv*(Vector(q.x(),q.y(),q.z())-g.translation);
            const double pad=proc->kernel.spacing*1.00001+1.e-9*(1.+c.norm()+half.norm());
            const Vector h=half+Vector::Constant(pad);
            const auto lo=p.at(c-h,Vector::Zero(),0.,1),hi=p.at(c+h,Vector::Zero(),0.,1);
            const double width=std::max(p.minEll,std::min(lo.ell,hi.ell)*(1.-1.e-7));
            const GridLatticeModel::LocalBounds bounds{width,p.sigmaInBox(c-h,c+h),
                                                      p.maxSigmaGradient,p.maxEllGradient};
            rate=varyingSlopeBound(bounds,proc->kernel,slopeFactor);
        }
        const double factor=std::min(1.,rate/a.noiseSlope*(1.+1.e-7));
        a.factors[0][i]=factor;
        auto &parent=a.factors[1][(std::size_t(z/2)*parents.y()+y/2)*parents.x()+x/2];
        parent=std::max(parent,factor);
    }
}
#endif
using NoiseJet=std::array<double,2>;
struct StationaryRayNoise;
struct IntervalWindow {
    // A failed four-step test leaves actual jets at +4 and possibly +2.
    // These slots are keyed by absolute lattice index, so jumps are free.
    struct Entry { int index=-1; double width=0.; NoiseJet jet{}; };
    Entry entries[5];
    template<class N> NoiseJet get(const N &noise,int i,Acc::Stats &stats,double width=0.) {
        auto &slot=entries[i%5];
        if (slot.index!=i || slot.width!=width) {
            if (stats.dest) ++stats.counts[Acc::Knots];
            slot.width=width;
            if constexpr (std::is_same_v<N,StationaryRayNoise>) slot.jet=noise.jet(i);
            else if (width>0.) {
                const double h=noise.kernelSpacing();
                slot.jet=noise.realization.knot(i*h,{1.,width,0.,0.});
                slot.jet[1]*=h;
            } else slot.jet=noise.jet(i);
            slot.index=i;
        }
        return slot.jet;
    }
};

struct StationaryRayNoise {
    const LatticeGaussianKernel &kernel;
    LatticeGaussianRay realization;
    std::optional<Vector> birthTransverseResidual;
    StationaryRayNoise(const LatticeGaussianKernel &k, const Vector &, const Vector &, uint32 seed)
    : kernel(k), realization(k,seed) {}
    NoiseJet jet(int i) const { return realization.knot(i); }
    NoiseJet leftJet(const NoisePiece &p) const { return jet(p.cell); }
    double correctionEnd() const { return realization.correctionEnd(); }
    double kernelSpacing() const { return kernel.spacing; }
    NoisePiece piece(double t) const {
        return NoisePiece::containing(t,kernel.spacing);
    }
    Cubic segment(const NoisePiece &p) const { return realization.segment(p.cell); }
    double absoluteBound() const { return realization.absoluteBound(); }
    double boundUntil(double,double limit,double &end) const { end=limit; return absoluteBound(); }
    void transverse(const NoisePiece &p,double t,Vector &mean,double &sd) const {
        const double u=(t-p.start)/p.width();
        if (birthTransverseResidual) {
            const auto law=kernel.conditionedTransverse(p.cell,u);
            mean+=law.meanScale * *birthTransverseResidual;
            sd=law.stddev;
        } else {
            sd=kernel.transverseStddev(u);
        }
    }
};

struct VaryingRayNoise {
    const VaryingLatticeModel &model;
    NonstationaryLatticeGaussianRay realization;
    Vector origin, direction;
    std::array<double,4> cuts;
    VaryingRayNoise(const VaryingLatticeModel &m,const Vector &o,const Vector &d,uint32 seed)
    : model(m), realization(m.kernel,seed), origin(o), direction(d), cuts(m.parameters.cuts(o,d)) {}
    // When the local ell is many times the global spacing, a face-only
    // jump misses most of the work. Bound the underlying knot process over
    // a short part of this macrocell, then land on a *real* knot. For each
    // Hermite control, |N(t)-N(a)| + h |N'(t)|/3 <= k L (t-a+h/3)
    // on the event that all relevant derivative errors are within k RMS.
    // This is statistical, not a deterministic certificate for the flight.
    double skipKnots(const NoisePiece &piece,double limit,double margin,bool negative,
                     GpisSdfCubicRay &geometry) const {
        const double h=model.kernel.spacing, a=piece.start;
        if (piece.cell<=0 || a!=piece.cell*h || !(a+3*h<limit)) return a;
        const auto p=at(a,1);
        if (p.ell<8*h) return a;
        const auto &g=model.parameters;
        double stop=std::min(limit,a+p.ell*std::min(1.,.2/std::max(g.maxEllGradient,1.e-30)));
        for (const double x : cuts) if (x>a) { stop=std::min(stop,x); break; }
        const double floor=geometry.orientedMeanFloor(a,negative,stop);
        if (stop<=a+3*h) return a;
        const double start=realization.knot(a,p)[0];
        const double slack=floor+(negative ? -start : start);
        if (!(slack>1.e-10*(std::abs(floor)+std::abs(start)))) return a;
        struct Local { double minEll,maxSigma,maxSigmaGradient,maxEllGradient; };
        const Local bounds{std::max(g.minEll,p.ell-(stop-a)*g.maxEllGradient),
            std::min(g.maxSigma,p.sigma+(stop-a)*g.maxSigmaGradient),g.maxSigmaGradient,g.maxEllGradient};
        const double rate=margin*varyingSlopeBound(bounds,model.kernel,1.001);
        const double target=std::min(stop,a+.99999*slack/std::max(rate,1.e-300)-.334*h);
        if (target<a+2*h) return a;
        const double knot=std::floor(target/h)*h;
        return knot<=target && knot>a+h ? knot : a;
    }
    NoiseJet leftJet(const NoisePiece &p) const {
        // Ramp cuts can split lattice intervals. Use the outgoing side.
        return realization.knot(p.start,at(p.start,1));
    }
    Cubic fromLeft(const NoisePiece &p,const NoiseJet &left) const {
        return realization.segmentFromLeft(p.start,p.end,left,at(p.end,-1));
    }
    NoiseJet jet(int i) const {
        const double t=i*model.kernel.spacing;
        auto v=realization.knot(t,at(t,1));
        v[1]*=model.kernel.spacing;
        return v;
    }
    double correctionEnd() const {
        return model.kernel.radiusInEll*(at(0.,1).ell+model.parameters.maxEll)+2*model.kernel.spacing;
    }
    double kernelSpacing() const { return model.kernel.spacing; }
    NoisePiece piece(double t) const {
        NoisePiece p=NoisePiece::containing(t,model.kernel.spacing);
        for (double cut : cuts) {
            if (cut>=p.end) break;
            if (cut<=t) p.start=std::max(p.start,cut);
            else { p.end=cut; break; }
        }
        return p;
    }
    LatticeNoiseParameters at(double t,int side) const { return model.parameters.at(origin,direction,t,side); }
    Cubic segment(const NoisePiece &p) const { return fromLeft(p,leftJet(p)); }
    double absoluteBound() const { return realization.absoluteBound(); }
    double boundUntil(double begin,double limit,double &end) const {
        end=limit;
        for (double cut : cuts)
            if (cut>begin) { end=std::min(end,cut); break; }
        if (!model.parameters.constantAlongRay(origin,direction,begin)) return absoluteBound();
        const auto p=at(begin,1);
        return realization.absoluteBound(p.ell,p.ell,p.sigma,0,0);
    }
    LatticeBirthJet condition(double value,std::optional<double> derivative,bool frozen) {
        const auto s=model.parameters.sample(origin,direction,0.,1).projected(direction);
        return s.condition(realization,direction,value,derivative,frozen);
    }
    void transverse(const NoisePiece &,double t,Vector &mean,double &sd) const {
        model.parameters.transverse(model.kernel,realization,origin,direction,t,mean,sd);
    }
};

template<class Noise> struct Flight {
    Vector origin, direction;
    Noise noise;
    bool freezeKernelGradient;
    // Absolute arclength from birth. A short transparent prefix can end before
    // the first probe, in which case its continuation inherits the same probe.
    std::optional<double> entryProbe;
    bool unconditioned=false;
    bool seekUpcrossing=false;
    // Round the two imposed observations only once, at the shared birth
    // knot. A Hermite correction vanishes with its slope at the next knot.
    double valueCorrection=0, slopeCorrection=0;

    Cubic segment(const NoisePiece &piece) const {
        Cubic c=noise.segment(piece);
        if (piece.start==0) {
            c[0]+=valueCorrection; c[1]+=slopeCorrection;
            c[2]-=3*valueCorrection+2*slopeCorrection;
            c[3]+=2*valueCorrection+slopeCorrection;
        }
        return c;
    }
    // The nonstationary transverse sampler adds both kernel responses in
    // world space, before projection. Remove their axial component from
    // the realized cubic slope and keep the same transverse variance.
    double gradient(const NoisePiece &piece,double t,Vector &mean,double &axial) const {
        double sd;
        if (freezeKernelGradient) {
            Vector response=Vector::Zero();
            if constexpr (std::is_same_v<Noise,TwoLevelLatticeRayField>)
                noise.transverse(piece,t,response,sd,true);
            else noise.transverse(piece,t,response,sd);
            axial-=response.dot(direction);
        } else noise.transverse(piece,t,mean,sd);
        return sd;
    }
    void condition(const NoisePiece &first,double residual,double derivative) {
        if constexpr (std::is_same_v<Noise,StationaryRayNoise>) {
            noise.realization.condition(float(residual),float(derivative));
            const auto left=noise.leftJet(first); // slope already in interval units
            valueCorrection=residual-left[0];
            slopeCorrection=derivative*first.width()-left[1];
        } else {
            const auto birth=noise.condition(residual,derivative,freezeKernelGradient);
            valueCorrection=residual-birth.value;
            // The observation omits the parameter response when frozen.
            // Restore it before correcting the full geometric slope.
            slopeCorrection=(derivative+birth.parameterSlope)*first.width()-birth.slope*first.width();
        }
    }
};

// A forward subdivision continues this flight. An ordinary scattering
// surface can observe the endpoint gradient before starting a new flight.
template<class Noise> struct Endpoint : MediumPathContext {
    const Medium *owner;
    Flight<Noise> flight;
    Vec3f rayOrigin, rayDirection;
    double age;
    uint32 transverseSeed;
    Endpoint(const Medium *m, Flight<Noise> &&f, const Ray &ray, double t, uint32 seed)
        : owner(m), flight(std::move(f)), rayOrigin(ray.hitpoint()), rayDirection(ray.dir()),
          age(t), transverseSeed(seed) {}
};

} // namespace

LatticeCubicGpisMedium::LatticeCubicGpisMedium() {
    _phaseFunction=makeFixedGradientPhase(*this,false);
    _deltaPhase=makeFixedGradientPhase(*this,true);
}
LatticeCubicGpisMedium::~LatticeCubicGpisMedium() = default;
void LatticeCubicGpisMedium::fromJson(JsonPtr value, const Scene &scene) {
    ClassicGlobalMedium::fromJson(value,scene);
    _bsdfPhases.clear();
    _materialIds.reset();
    const auto primary=value["phase_function"];
    const auto additional=value["additional_phase_functions"];
    const auto labels=value["material_id_grid"];
    if (primary) {
        if (value["material"])
            value.parseError("lattice_cubic_gpis accepts either material or phase_function");
        auto addPhase=[&](JsonPtr phase) {
            auto entry=std::make_shared<LatticeBsdfPhase>();
            entry->fromJson(phase,scene);
            _bsdfPhases.emplace_back(std::move(entry));
        };
        addPhase(primary);
        if (additional) {
            if (!additional.isArray()) additional.parseError("additional_phase_functions must be an array");
            for (unsigned i=0;i<additional.size();++i) addPhase(additional[i]);
        }
        if (labels) {
            _materialIds=std::make_unique<LatticeMaterialIds>();
            _materialIds->fromJson(labels,scene);
        } else if (_bsdfPhases.size()>1)
            value.parseError("multiple lattice BSDFs require material_id_grid");
    } else if (additional || labels)
        value.parseError("material_id_grid and additional_phase_functions require phase_function");
    if (dynamic_cast<const GridNonstationaryCovariance *>(_covariance.get())) {
        auto c=value["gaussian_process"]["covariance"];
        if ((!c["grid"] && !c["variance"]) || c["ansio"] || c["aniso"])
            value.parseError("lattice_cubic_gpis requires an isotropic grid_nonstationary covariance with a variance grid");
    }
    std::string correlationContext="renewal+";
    value.getField("correlation_context",correlationContext);
    if (correlationContext!="renewal+")
        value.parseError("lattice_cubic_gpis supports only correlation_context renewal+");
    value.getField("inherit_full_gradient",_inheritFullGradient);
    value.getField("lattice_spacing_in_ell",_spacingInEll);
    value.getField("kernel_radius_in_ell",_radiusInEll);
    value.getField("lattice_multiresolution",_multiResolution);
    value.getField("lattice_dyadic",_dyadic);
    if (_dyadic && (!_multiResolution || !dynamic_cast<const ProceduralNonstationaryCovariance *>(_covariance.get())))
        value.parseError("lattice_dyadic requires lattice_multiresolution and proc_nonstationary covariance");
    if (_multiResolution && _radiusInEll!=3.0f)
        value.parseError("use multires_kernel_radius_in_ell for a custom two-level support radius");
    _multiresRadiusInEll.reset();
    if (auto radius=value["multires_kernel_radius_in_ell"]) {
        if (!_multiResolution || !dynamic_cast<const ProceduralNonstationaryCovariance *>(_covariance.get()))
            radius.parseError("multires_kernel_radius_in_ell requires lattice_multiresolution and proc_nonstationary covariance");
        _multiresRadiusInEll=radius.cast<float>();
    }
    value.getField("step_size",_entryStepSize);
    if (!std::isfinite(_entryStepSize) || _entryStepSize<=0)
        value.parseError("lattice_cubic_gpis step_size must be finite and positive");
    value.getField("geometry_pruning",_prune);
    std::string mode="conservative";
    value.getField("geometry_pruning_mode",mode);
    if (mode!="conservative" && mode!="three_sigma")
        value.parseError("geometry_pruning_mode must be conservative or three_sigma");
    _threeSigmaPruning=mode=="three_sigma";
    value.getField("lattice_octree",_octree);
    value.getField("lattice_leaf_size",_leafSize);
    value.getField("lattice_node_sigma",_nodeSigma);
    value.getField("lattice_unified_skip",_unified);
    value.getField("lattice_band_sigma",_bandSigma);
    if (!std::isfinite(_bandSigma) || _bandSigma<=0)
        value.parseError("lattice_band_sigma must be finite and positive");
    value.getField("lattice_adaptive_steps",_adaptiveSteps);
    if (_leafSize!=1 && _leafSize!=2 && _leafSize!=4 && _leafSize!=8)
        value.parseError("lattice_leaf_size must be 1, 2, 4 or 8");
    if (!std::isfinite(_nodeSigma) || _nodeSigma<0)
        value.parseError("lattice_node_sigma must be finite and nonnegative");
    if (_adaptiveSteps!=0 && _adaptiveSteps!=2 && _adaptiveSteps!=4)
        value.parseError("lattice_adaptive_steps must be 0, 2 or 4");
    if (_unified && (!_prune || _multiResolution || !(_nodeSigma>0)))
        value.parseError("lattice_unified_skip requires single-level pruning and positive lattice_node_sigma");
    // Older unified scenes may also request 4/2 look-ahead. That predictor
    // evaluates remote endpoints, so unified traversal takes precedence.
    if (_unified) _adaptiveSteps=0;
    if (_multiResolution && _adaptiveSteps)
        value.parseError("lattice_adaptive_steps requires the single lattice");
    if (_prune && !_threeSigmaPruning && (_adaptiveSteps==4 || _nodeSigma>0))
        value.parseError("statistical node or four-step prediction requires geometry_pruning_mode three_sigma");
}
rapidjson::Value LatticeCubicGpisMedium::toJson(Allocator &allocator) const {
    auto value=ClassicGlobalMedium::toJson(allocator);
    value["type"].SetString("lattice_cubic_gpis",allocator);
    value.RemoveMember("tracking_step");
    if (!_bsdfPhases.empty()) {
        value.RemoveMember("material");
        value.AddMember("phase_function",_bsdfPhases.front()->toJson(allocator),allocator);
        if (_bsdfPhases.size()>1) {
            rapidjson::Value additional(rapidjson::kArrayType);
            for (size_t i=1;i<_bsdfPhases.size();++i)
                additional.PushBack(_bsdfPhases[i]->toJson(allocator),allocator);
            value.AddMember("additional_phase_functions",additional,allocator);
        }
        if (_materialIds)
            value.AddMember("material_id_grid",_materialIds->toJson(allocator),allocator);
    }
    value.AddMember("correlation_context","renewal+",allocator);
    value.AddMember("inherit_full_gradient",_inheritFullGradient,allocator);
    value.AddMember("lattice_spacing_in_ell",_spacingInEll,allocator);
    if (_multiResolution) value.AddMember("lattice_multiresolution",true,allocator);
    else value.AddMember("kernel_radius_in_ell",_radiusInEll,allocator);
    if (_dyadic) value.AddMember("lattice_dyadic",true,allocator);
    if (_multiresRadiusInEll) value.AddMember("multires_kernel_radius_in_ell",*_multiresRadiusInEll,allocator);
    value.AddMember("step_size",_entryStepSize,allocator);
    value.AddMember("geometry_pruning",_prune,allocator);
    value.AddMember("lattice_octree",_octree,allocator);
    value.AddMember("lattice_leaf_size",_leafSize,allocator);
    value.AddMember("lattice_node_sigma",_nodeSigma,allocator);
    if (_unified) value.AddMember("lattice_unified_skip",true,allocator);
    value.AddMember("lattice_band_sigma",_bandSigma,allocator);
    value.AddMember("lattice_adaptive_steps",_adaptiveSteps,allocator);
    value.AddMember("geometry_pruning_mode",
        JsonUtils::toJson(std::string(_threeSigmaPruning ? "three_sigma" : "conservative"),allocator),allocator);
    return value;
}
void LatticeCubicGpisMedium::loadResources() {
    ClassicGlobalMedium::loadResources();
    if (_materialIds) _materialIds->loadResources();
    for (const auto &phase : _bsdfPhases) phase->loadResources();
}
void LatticeCubicGpisMedium::teardownAfterRender() {
    for (const auto &phase : _bsdfPhases) phase->teardownAfterRender();
    ClassicGlobalMedium::teardownAfterRender();
}
const PhaseFunction *LatticeCubicGpisMedium::phaseFunction(const Vec3f &p) const {
    if (_bsdfPhases.empty()) return ClassicGlobalMedium::phaseFunction(p);
    return _bsdfPhases[_materialIds ? _materialIds->lookup(p) : 0].get();
}
void LatticeCubicGpisMedium::prepareForRender() {
    if (_materialIds) _materialIds->prepareForRender(_bsdfPhases.size());
    for (const auto &phase : _bsdfPhases) phase->prepareForRender();
    const auto *se=dynamic_cast<const SquaredExponentialCovariance *>(_covariance.get());
    const auto *varying=dynamic_cast<const ProceduralNonstationaryCovariance *>(_covariance.get());
    const auto *tabulated=dynamic_cast<const GridNonstationaryCovariance *>(_covariance.get());
    if (tabulated && _multiResolution)
        throw std::invalid_argument("grid_nonstationary requires a single lattice");
    if (!varying && !tabulated && (!se || !se->isIsotropic() || !se->isStationaryKernel()))
        throw std::invalid_argument("lattice_cubic_gpis requires isotropic squared_exponential, proc_nonstationary or grid_nonstationary SE covariance");
    if (_inheritFullGradient && (varying || tabulated))
        throw std::invalid_argument("lattice_cubic_gpis: inherit_full_gradient requires stationary isotropic squared_exponential covariance");
    _kernel.reset();
    _varying.reset();
    _twoLevel.reset();
    if (varying && _multiResolution)
        _twoLevel=std::make_unique<TwoLevelLatticeModel>(*varying,_spacingInEll,
            _multiresRadiusInEll.value_or(TwoLevelLatticeKernel::DefaultRadiusInEll),_dyadic);
    else if (varying) _varying=std::make_unique<VaryingLatticeModel>(*varying,_spacingInEll,_radiusInEll);
    const auto *params=_varying ? &_varying->parameters : _twoLevel ? &_twoLevel->parameters : nullptr;
    if (tabulated || (params && params->minSigma==0.)) {
        _nonstationary.reset();
        _ndf.reset();
        prepareMeanForRender();
        // Used only as a scale for the specular Jacobian floor. The actual
        // amplitudes, including zeros, are evaluated by the lattice model.
        _sigma=params && params->maxSigma>0. ? params->maxSigma : 1.;
    } else ClassicGlobalMedium::prepareForRender();
    if (!_sdfGrid) throw std::invalid_argument("lattice_cubic_gpis requires a trilinear OpenVDB SDF");
    if (se) _kernel=std::make_unique<LatticeGaussianKernel>(float(_sigma),se->lengthScale(),_spacingInEll,_radiusInEll);
    _acceleration=std::make_unique<LatticeAcceleration>();
#if OPENVDB_AVAILABLE
    auto &a=*_acceleration;
    a.maxSigma=params ? params->maxSigma : _sigma;
    if (tabulated) {
        a.gridModel=std::make_unique<GridLatticeModel>(*tabulated,*_sdfGrid,_spacingInEll,_radiusInEll);
        a.maxSigma=a.gridModel->maxSigma;
        if (a.maxSigma>0.) _sigma=a.maxSigma;
    }
    if (!_prune) return;
    _sdfGrid->buildMacrocells(8,true);
    if (_octree && _threeSigmaPruning) {
        if (a.gridModel) {
            a.band.buildFromCells(*_sdfGrid,a.maxSigma,_leafSize,[&a](const Vec3i &first,int width) {
                return a.gridModel->sigmaInCells(first,width);
            },_bandSigma);
        } else {
            LatticeBandIndex::Amplitude maximum;
            if (params && params->maxSigmaGradient>0)
                maximum=[params](const Vector &lo,const Vector &hi) { return params->sigmaInBox(lo,hi); };
            a.band.build(*_sdfGrid,a.maxSigma,_leafSize,maximum,_bandSigma);
        }
    }
    if (_nodeSigma>0) {
        if (_kernel) a.noiseSlope=stationarySlopeBound(*_kernel);
        // For unified traversal the Hermite overshoot is accounted for in
        // skipBeforeEndpoint. Use the same raw RMS convention for local bounds.
        const double factor=_unified ? 1.001 : 5.001;
        if (_varying) a.noiseSlope=varyingSlopeBound(*params,_varying->kernel,factor);
        if (a.gridModel) a.noiseSlope=varyingSlopeBound(*a.gridModel,a.gridModel->kernel,factor);
        prepareNodeSlopes(a,*_sdfGrid,_varying.get(),factor);
        // A two-level field uses only the realized bound on each common
        // piece. A single-scale statistical bound would not apply there.
    }
    if (_adaptiveSteps && !_twoLevel) {
        const auto *variable=_varying ? &_varying->kernel : a.gridModel ? &a.gridModel->kernel : nullptr;
        const double spacing=variable ? variable->spacing : _kernel->spacing;
        // The input is affine and need not be axis-aligned. This is an
        // upper bound on the world-space diameter of one voxel.
        const auto inv=_sdfGrid->worldToIndex.inverse().eval();
        const double diagonal=(inv.cwiseAbs()*Vector::Ones()).norm();
        if (diagonal>2*spacing) {
            if (variable) {
                const auto widths=params ? params->plateaus() :
                    std::array<double,2>{a.gridModel->minEll,a.gridModel->maxEll};
                for (int i=0;i<2;++i) {
                    a.plateau[i]=widths[i];
                    if (!i || widths[0]!=widths[1])
                        a.predictor[i].prepare(*variable,widths[i]);
                }
            } else a.predictor[0].prepare(*_kernel);
            if (a.predictor[0].enabled() || a.predictor[1].enabled()) a.maxSteps=_adaptiveSteps;
        }
    }
#endif
}

LatticeCubicGpisMedium::ParameterSample LatticeCubicGpisMedium::parametersAt(Vec3d p,Vec3d d) const {
#if OPENVDB_AVAILABLE
    if (const auto &grid=_acceleration->gridModel) {
        const auto q=GridLatticeRayField(*grid,eigen(p),eigen(d),0).parameterSample(0.);
        return {q.p.sigma,q.p.ell,vec(q.sigmaGradient),vec(q.ellGradient)};
    }
#endif
    if (_twoLevel || _varying) {
        const auto &field=_twoLevel ? _twoLevel->parameters : _varying->parameters;
        const auto q=field.sample(eigen(p),eigen(d),0.,1);
        return {q.sigma.value,q.ell.value,q.sigma.gradient,q.ell.gradient};
    }
    const auto &se=dynamic_cast<const SquaredExponentialCovariance &>(*_covariance);
    return {_sigma,se.lengthScale(),Vec3d(0.),Vec3d(0.)};
}

std::optional<float> LatticeCubicGpisMedium::trace(PathSampleGenerator &sampler, const Ray &ray,
                                   MediumState *state, MediumSample *sample,bool visibilityOnly) const {
#if OPENVDB_AVAILABLE
    if (const auto &grid=_acceleration->gridModel)
        return traceField<GridLatticeRayField>(*grid,sampler,ray,state,sample,visibilityOnly);
#endif
    if (_twoLevel) return traceField<TwoLevelLatticeRayField>(*_twoLevel,sampler,ray,state,sample,visibilityOnly);
    if (_varying) return traceField<VaryingRayNoise>(*_varying,sampler,ray,state,sample,visibilityOnly);
    return traceField<StationaryRayNoise>(*_kernel,sampler,ray,state,sample,visibilityOnly);
}

template<class Noise,class Model>
std::optional<float> LatticeCubicGpisMedium::traceField(const Model &model,PathSampleGenerator &sampler,
                                       const Ray &ray,MediumState *state,MediumSample *sample,bool visibilityOnly) const {
#if OPENVDB_AVAILABLE
    if (!std::isfinite(ray.farT()) || !std::isfinite(ray.nearT()) || ray.farT()<0)
        throw std::invalid_argument("lattice_cubic_gpis requires a finite boundary-enclosed ray");
    if (ray.farT()==0) return std::nullopt;
    const Vector travel=eigen(ray.dir());
    const double speed=travel.norm();
    if (!(speed>0) || !std::isfinite(speed)) throw std::invalid_argument("invalid lattice ray direction");
    Acc::Stats stats(_acceleration.get());
    const Vector direction=travel/speed;
    cg::Random rng(sampler);
    const auto *context=state ? state->pathContext.get() : nullptr;
    auto *end=dynamic_cast<const Endpoint<Noise> *>(context);
    if (end && (end->owner!=this || end->rayOrigin!=ray.pos())) end=nullptr;
    const auto *hit=dynamic_cast<const FpGradientPathContext *>(context);
    if (hit && (hit->owner!=this || hit->rayOrigin!=ray.pos())) hit=nullptr;
    const bool straight=end && !state->startsAtScatteringSurface && end->rayDirection==ray.dir();
    if (state) state->startsAtScatteringSurface=false;
    const double age=straight ? end->age : 0;
    // Parameter fields and their breakpoints are evaluated on the same
    // physical line as the SDF, including the phase's unrounded reflection.
    const Vector origin=hit ? hit->origin : end ? end->flight.origin+end->age*end->flight.direction : eigen(ray.pos());
    const bool retainedDirection=hit && (hit->direction-direction).squaredNorm()<1e-12;
    const Vector axis=retainedDirection ? hit->direction : direction;
    Flight<Noise> flight=straight ? end->flight : Flight<Noise>{origin,axis,
        Noise(model,origin,axis,sampler.uniformGenerator().nextI()),
        _freezeKernelGradient && !std::is_same_v<Noise,StationaryRayNoise>};
    if (!straight) {
        flight.unconditioned=!end && !hit;
        bool inwardBirth=false;
        if (end || hit) {
            double observedValue=0, observedDerivative=0;
            Vector observedGradient;
            Vec3d birthMeanGradient;
            const Vec3d birth=vec(flight.origin);
            const double m=_sdfGrid->evaluate(birth,!_sdfForwardDifference && (end || _inheritFullGradient)
                                                   ? &birthMeanGradient : nullptr);
            if (_sdfForwardDifference) birthMeanGradient=meanGradient(birth);
            if (end) {
                // A seed lookup may fill a cache. Keep those writes local
                // when several branches turn at the same immutable endpoint.
                Flight<Noise> prev=end->flight;
                const auto piece=prev.noise.piece(end->age);
                const double u=(end->age-piece.start)/piece.width();
                const Cubic p=prev.segment(piece);
                observedValue=m+CubicDowncrossing::value(p,u);
                double axial=eigen(birthMeanGradient).dot(prev.direction)+CubicDowncrossing::slope(p,u)/piece.width();
                Vector mean=eigen(birthMeanGradient), axis1, axis2;
                const double sd=prev.gradient(piece,end->age,mean,axial);
                cg::orthonormalComplement(prev.direction,axis1,axis2);
                UniformSampler gen(end->transverseSeed);
                const double r=sd*std::sqrt(-2*std::log((double(gen.nextI())+1)/4294967296.0));
                const double angle=2*cg::kPi*(double(gen.nextI())/4294967296.0);
                observedGradient=mean+(axial-mean.dot(prev.direction))*prev.direction
                    +r*(std::cos(angle)*axis1+std::sin(angle)*axis2);
                observedDerivative=observedGradient.dot(direction);
            } else {
                // The phase retains its unrounded reflection at grazing hits.
                observedValue=hit->value;
                observedGradient=hit->gradient;
                observedDerivative=retainedDirection ? hit->derivative : observedGradient.dot(direction);
                inwardBirth=observedDerivative<0;
            }
            if constexpr (std::is_same_v<Noise,StationaryRayNoise>) {
                if (_inheritFullGradient) {
                    const Vector residual=observedGradient-eigen(birthMeanGradient);
                    flight.noise.birthTransverseResidual=residual-axis*axis.dot(residual);
                }
            }
            // Subtract the same SDF gradient used for the observation.
            // For analytic derivatives, use the outgoing side at voxel faces.
            const auto first=flight.noise.piece(0);
            double meanSlope;
            if (_sdfForwardDifference) {
                meanSlope=eigen(birthMeanGradient).dot(flight.direction);
            } else {
                GpisSdfCubicRay birthGeometry(*_sdfGrid,flight.origin,flight.direction);
                Cubic birthMean;
                const double width=birthGeometry.polynomial(0,first.end,birthMean);
                meanSlope=birthMean[1]/width;
            }
            flight.condition(first,observedValue-m,observedDerivative-meanSlope);
        }
        // A turn before the old direction's first probe retains its endpoint
        // observations, and schedules the first sign test on the new flight.
        if (inwardBirth || (!hit && (!end || end->flight.entryProbe))) {
            const double nearDistance=std::max(0.0,double(ray.nearT())*speed);
            // Reserve the same entry-jitter dimension for both birth rules.
            const double offset=double(_entryStepSize)*sampler.next1D();
            flight.entryProbe=flight.unconditioned ? nearDistance : nearDistance+offset;
            // An inward reflection starts at an observed zero. For U=0,
            // the next marching point is the first distinct occupancy probe.
            if (inwardBirth && *flight.entryProbe==0) flight.entryProbe=_entryStepSize;
        }
    }
    // Snapshot the input, before tracing. In particular a hit must not
    // shorten the interval used when replaying other independent samples.
    if (state && state->distanceDiagnostic && state->distanceDiagnostic->collectFlight) {
        auto &out=state->distanceDiagnostic->flight;
        out={{"model","lattice_cubic_gpis"},{"medium",name()},
             {"origin",{origin.x(),origin.y(),origin.z()}},
             {"direction",{axis.x(),axis.y(),axis.z()}},
             {"near",ray.nearT()*speed},{"length",ray.farT()*speed},
             {"continuation",end!=nullptr},{"age",age},{"conditioned",hit!=nullptr},
             {"full_gradient",_inheritFullGradient}};
        if (hit) {
            out["start_value"]=hit->value;
            out["start_gradient"]={hit->gradient.x(),hit->gradient.y(),hit->gradient.z()};
            out["start_derivative"]=retainedDirection ? hit->derivative : hit->gradient.dot(axis);
        }
    }
    const double limit=age+double(ray.farT())*speed;
    GpisSdfCubicRay geometry(*_sdfGrid,flight.origin,flight.direction);
    bool positiveOnLeft=true;
    double bound=0, boundEnd=0;
    if (_prune && _threeSigmaPruning) {
        // This scene-wide cutoff can discard tail crossings, including on
        // conditioned flights. Octree masks use the same multiplier with
        // local amplitude bounds at the configured leaf resolution.
        bound=_bandSigma*_acceleration->maxSigma;
        boundEnd=limit;
    }
    NoisePiece piece{0,0,0};
    Cubic noise{};
    double cellBound=0;
    double begin=flight.entryProbe.value_or(age);
    bool checkEntry=flight.entryProbe && begin<limit;
    if (checkEntry) {
        flight.entryProbe.reset();
        if (flight.unconditioned) {
            const auto first=flight.noise.piece(begin);
            const double u=(begin-first.start)/first.width();
            // At a knot the outgoing left value suffices for the entry sign.
            // An interior probe needs both endpoints. Keep its cubic and
            // never issue an early prediction on an already evaluated piece.
            double entryNoise;
            if constexpr (!std::is_same_v<Noise,TwoLevelLatticeRayField>) {
                if (_unified && begin==first.start) {
                    entryNoise=flight.noise.leftJet(first)[0];
                } else if (_unified) {
                    piece=first;
                    noise=flight.segment(first);
                    if (stats.dest) ++stats.counts[Acc::Pieces];
                    entryNoise=CubicDowncrossing::value(noise,u);
                } else entryNoise=CubicDowncrossing::value(flight.segment(first),u);
            } else entryNoise=CubicDowncrossing::value(flight.segment(first),u);
            const double field=_sdfGrid->evaluate(vec(flight.origin+begin*flight.direction),nullptr)
                +entryNoise;
            flight.seekUpcrossing=field<0;
            checkEntry=false;
        } else if (_prune) {
            // Only a certified bound can decide the occupancy probe's sign.
            const double boundAtEntry=flight.noise.absoluteBound()
                +std::abs(flight.valueCorrection)+std::abs(flight.slopeCorrection);
            const double skipped=geometry.skipPositive(begin,limit,boundAtEntry);
            if (skipped>begin) { begin=skipped; checkEntry=false; }
        }
    }
    const auto &acc=*_acceleration;
    if (stats.dest) {
        ++stats.counts[Acc::Flights];
        if (!flight.unconditioned) ++stats.counts[Acc::Renewals];
    }
    double activeUntil=0.;
    const bool signedBand=!acc.band.nodes.empty();
    const bool negative=flight.seekUpcrossing;
    const double orientation=negative ? -1. : 1.;
    const bool prunePositive=_prune && !negative;
    const bool useNodes=_prune && _nodeSigma>0;
    const bool legacyNodes=useNodes && !_unified;
    const bool usePieceBound=!_unified && (prunePositive || signedBand);
    IntervalWindow window;
    double correctionEnd=0.,correctionNorm=0.;
    if constexpr (!std::is_same_v<Noise,TwoLevelLatticeRayField>) {
        if (!flight.unconditioned && (acc.maxSteps || useNodes)) {
            correctionEnd=flight.noise.correctionEnd();
            if (useNodes) correctionNorm=flight.noise.realization.correctionNorm();
        }
    }

    while (begin<limit) {
        if (!checkEntry && (prunePositive || signedBand) &&
            !(signedBand && begin==0 && !flight.unconditioned)) {
            if (begin>=boundEnd) {
                bound=flight.noise.boundUntil(begin,limit,boundEnd)
                    +std::abs(flight.valueCorrection)+std::abs(flight.slopeCorrection);
            }
            // A negative start seeks an upcrossing. Only reject regions
            // predicted to remain on that same side, including after a turn.
            double skipped=begin;
            if (!signedBand) skipped=geometry.skipSigned(begin,boundEnd,bound,negative);
            else if (begin>=activeUntil) {
                skipped=geometry.skipBand(begin,limit,acc.band,negative);
                if (skipped==begin) activeUntil=geometry.cellEnd(begin);
            }
            if (skipped>begin) {
                if (stats.dest) {
                    ++stats.counts[Acc::BandJumps];
                    if (negative) ++stats.counts[Acc::SignedJumps];
                }
                begin=skipped; positiveOnLeft=true; continue;
            }
        }
        GpisSdfCubicRay::MeanPiece meanPiece;
        if (begin>=piece.end) {
            piece=flight.noise.piece(begin);
            if constexpr (std::is_same_v<Noise,VaryingRayNoise>) {
                if (legacyNodes && !checkEntry && begin==piece.start && model.parameters.maxEll>=8*model.kernel.spacing) {
                    const double margin=double(_nodeSigma)+(begin<correctionEnd ? correctionNorm : 0.);
                    const double jumped=flight.noise.skipKnots(piece,limit,margin,negative,geometry);
                    if (jumped>begin) {
                        if (stats.dest) {
                            ++stats.counts[Acc::KnotJumps];
                            stats.counts[Acc::KnotsPassed]+=std::uint64_t(std::llround((jumped-begin)/model.kernel.spacing));
                            if (!flight.unconditioned) ++stats.counts[Acc::ConditionedJumps];
                        }
                        begin=jumped; positiveOnLeft=true; continue;
                    }
                }
            }
            bool usedJets=false;
            if constexpr (!std::is_same_v<Noise,TwoLevelLatticeRayField>) {
                // Unified traversal tests only before requesting the right
                // endpoint. Never bridge an unresolved entry sign
                // or the special Hermite correction on the launch piece.
                const double step=flight.noise.kernelSpacing();
                if (_unified && !checkEntry && (piece.start>0. || flight.unconditioned)) {
                    const double nextKnot=(piece.cell+1.)*step;
                    const double firstKnot=piece.end<nextKnot ? nextKnot : (piece.cell+2.)*step;
                    if (firstKnot<=limit) {
                        const auto left=flight.noise.leftJet(piece);
                        meanPiece.limit=piece.end;
                        const double margin=double(_nodeSigma)+(piece.start<correctionEnd ? correctionNorm : 0.);
                        const double target=geometry.skipBeforeEndpoint(begin,limit,negative,piece.start,left[0],
                            firstKnot,step,margin*acc.noiseSlope,acc.factors[0].empty() ? nullptr : &acc.factors,&meanPiece);
                        if (stats.dest) ++stats.counts[Acc::EarlyTests];
                        if (target>piece.end) {
                            if (stats.dest) {
                                ++stats.counts[Acc::EarlyJumps];
                                if (begin>piece.start) ++stats.counts[Acc::EarlyPartialJumps];
                                stats.counts[Acc::EarlyInteriorKnots]+=
                                    std::uint64_t(std::llround(target/step))-std::uint64_t(piece.cell)-1;
                                if (!flight.unconditioned) ++stats.counts[Acc::ConditionedJumps];
                            }
                            begin=target;
                            positiveOnLeft=true;
                            continue;
                        }
                        // No correction on this piece. Consume the left jet
                        // directly instead of resampling its ramp parameters.
                        if constexpr (std::is_same_v<Noise,VaryingRayNoise>) {
                            noise=flight.noise.fromLeft(piece,left);
                            usedJets=true;
                        }
                    }
                }
                // Predict only whole intervals in a single trilinear cell.
                // Never bridge the corrected birth, a parameter kink, or a
                // partial noise interval. Failed tests retain their real jets.
                if (acc.maxSteps && !checkEntry && begin>=correctionEnd &&
                    piece.cell<std::numeric_limits<int>::max()-5 && begin==piece.cell*step &&
                    piece.end==(piece.cell+1.)*step) {
                    const double stop=std::min(limit,geometry.cellEnd(begin));
                    const int base=piece.cell;
                    const auto *predictor=&acc.predictor[0];
                    double sigma=_sigma,unitWidth=0.;
                    double endOfPlateau=stop;
                    if constexpr (!std::is_same_v<Noise,StationaryRayNoise>) {
                        double width=0.;
                        if (stop>(base+2.)*step) {
                            if constexpr (std::is_same_v<Noise,VaryingRayNoise>) {
                                if (model.parameters.constantAlongRay(flight.origin,flight.direction,begin,true)) {
                                    const auto p=flight.noise.at(begin,1);
                                    width=p.ell;
                                    if (model.parameters.constantAlongRay(flight.origin,flight.direction,begin))
                                        sigma=p.sigma;
                                    else unitWidth=width;
                                    for (double cut : flight.noise.cuts)
                                        if (cut>begin) { endOfPlateau=std::min(endOfPlateau,cut); break; }
                                }
                            } else unitWidth=width=flight.noise.constantWidth(begin);
                        }
                        if (width==acc.plateau[1] && width!=acc.plateau[0]) ++predictor;
                        else if (!(width>0.) || width!=acc.plateau[0]) endOfPlateau=begin;
                    }
                    if (predictor->enabled() && sigma>0. && (base+2.)*step<endOfPlateau) {
                        const auto left=window.get(flight.noise,base,stats,unitWidth);
                        bool accepted=false;
                        for (int count=acc.maxSteps;count>=2;count/=2) {
                            const double last=(base+count)*step;
                            if (last>=endOfPlateau) continue;
                            Cubic mean;
                            if (geometry.polynomial(begin,last,mean)!=last) continue;
                            if (stats.dest) ++stats.counts[count==4 ? Acc::Tried4 : Acc::Tried2];
                            const auto right=window.get(flight.noise,base+count,stats,unitWidth);
                            bool empty=false;
                            if (unitWidth==0.) empty=predictor->empty(count,mean,left,right,orientation,sigma);
                            else if constexpr (!std::is_same_v<Noise,StationaryRayNoise>) {
                                const auto amplitude=[&](int offset) {
                                    const auto p=flight.noise.at((base+offset)*step,1);
                                    return NoiseJet{p.sigma,step*p.sigmaSlope};
                                };
                                empty=predictor->emptyVarying(count,mean,left,right,orientation,amplitude);
                            }
                            if (empty) {
                                if (stats.dest) ++stats.counts[count==4 ? Acc::Skipped4 : Acc::Skipped2];
                                begin=last;
                                positiveOnLeft=true;
                                accepted=true;
                                break;
                            }
                        }
                        if (accepted) continue;
                        // Both endpoints are strictly inside one plateau. The
                        // jet slopes are already in single-interval units.
                        // Avoid an extra convolution when a prediction fails.
                        if (unitWidth==0. && piece.start>0 && piece.width()==step) {
                            const auto right=window.get(flight.noise,base+1,stats);
                            const double d=right[0]-left[0];
                            noise={left[0],left[1],3*d-2*left[1]-right[1],left[1]+right[1]-2*d};
                            usedJets=true;
                        }
                    }
                }
            }
            if (!usedJets) noise=flight.segment(piece);
            if (stats.dest) ++stats.counts[Acc::Pieces];
            // Only the legacy traversal bounds a noise-only piece. In
            // unified mode the total-field Bezier test handles this cut.
            if (usePieceBound) {
                const double b1=noise[0]+noise[1]/3;
                const double b2=noise[0]+(2*noise[1]+noise[2])/3;
                const double b3=CubicDowncrossing::value(noise,1);
                // In the new signed path retain the direction of the realized
                // polynomial. The legacy control uses the original absolute bound.
                if (signedBand || useNodes)
                    cellBound=std::max({-orientation*noise[0],-orientation*b1,-orientation*b2,-orientation*b3});
                else cellBound=std::max({std::abs(noise[0]),std::abs(b1),std::abs(b2),std::abs(b3)});
                cellBound+=16*std::numeric_limits<double>::epsilon()*
                    (std::abs(noise[0])+std::abs(noise[1])+std::abs(noise[2])+std::abs(noise[3]));
            }
        }
        const double cellEnd=std::min(limit,piece.end);
        if (usePieceBound && !checkEntry) {
            const double skipped=geometry.skipSigned(begin,cellEnd,cellBound,negative);
            if (skipped>begin) { begin=skipped; positiveOnLeft=true; continue; }
        }
        Cubic &c=meanPiece.c;
        const double next=meanPiece.end>begin ? meanPiece.end : geometry.polynomial(begin,cellEnd,c);
        if (!(next>begin)) throw std::runtime_error("lattice_cubic_gpis: voxel traversal stalled");
        if (legacyNodes && !checkEntry && !(begin==0 && hit) && geometry.cellEnd(begin)<limit) {
            // Tighten the stochastic node bound with the *realized* cubic.
            // Its derivative is a quadratic Bezier curve on this piece.
            const double r=-orientation/piece.width();
            const double slope=std::max({0.,r*noise[1],r*(noise[1]+noise[2]),
                                          r*CubicDowncrossing::slope(noise,1.)});
            const double field=c[0]+CubicDowncrossing::value(noise,(begin-piece.start)/piece.width());
            const double margin=double(_nodeSigma)+(begin<correctionEnd ? correctionNorm : 0.);
            // The tiny correction applied only to the launch polynomial is
            // outside the Gaussian stencil. Use its realized slope there.
            const double estimate=piece.start==0. && !flight.unconditioned
                ? std::numeric_limits<double>::infinity() : margin*acc.noiseSlope;
            const double skipped=geometry.skipAdaptive(begin,limit,negative,c[0],field,
                                                       slope,cellEnd,estimate,
                                                       acc.factors[0].empty() ? nullptr : &acc.factors);
            if (stats.dest) ++stats.counts[Acc::NodeTests];
            if (skipped>begin) {
                if (stats.dest) {
                    ++stats.counts[Acc::NodeJumps];
                    if (skipped>(piece.cell+1.)*flight.noise.kernelSpacing()) {
                        ++stats.counts[Acc::CrossKnots];
                        if (skipped>geometry.cellEnd(begin)) ++stats.counts[Acc::CrossBoth];
                    }
                    if (!flight.unconditioned) ++stats.counts[Acc::ConditionedJumps];
                }
                begin=skipped; positiveOnLeft=true; continue;
            }
        }
        if (stats.dest) ++stats.counts[Acc::Cubics];
        CubicDowncrossing::addRestricted(c,noise,(begin-piece.start)/piece.width(),(next-begin)/piece.width());
        if (begin==0 && hit) {
            c[0]=0;
            positiveOnLeft=false;
        }
        const bool negativeEntry=checkEntry && c[0]<0;
        if (!_unified && checkEntry && !negativeEntry && _prune && _threeSigmaPruning) {
            const double skipped=geometry.skipPositive(begin,limit,bound);
            if (skipped>begin) { begin=skipped; checkEntry=false; continue; }
        }
        checkEntry=false;
        double u=0;
        if (flight.seekUpcrossing) {
            for (double &coefficient : c) coefficient=-coefficient;
        }
        bool crossing=negativeEntry;
        if (!negativeEntry) {
            CubicDowncrossing::Stage stage;
            crossing=CubicDowncrossing::first(c,positiveOnLeft,u,visibilityOnly,stats.dest ? &stage : nullptr);
            if (stats.dest) {
                ++stats.counts[Acc::BezierTests];
                if (stage==CubicDowncrossing::Stage::Bezier) ++stats.counts[Acc::BezierRejects];
                if (stage==CubicDowncrossing::Stage::Refinement) ++stats.counts[Acc::RootRefinements];
            }
        }
        if (crossing) {
            if (visibilityOnly) return 0.f;
            const double t=begin+u*(next-begin);
            float hitT=float((t-age)/speed);
            if (hitT>=ray.farT()) hitT=std::nextafter(ray.farT(),0.f);
            if (!sample) return hitT;
            const Vector position=flight.origin+t*flight.direction;
            sample->p=Vec3f(vec(position));
            Vector mean=eigen(meanGradient(vec(position)));
            double axial;
            if (_sdfForwardDifference) {
                // The transverse sampler projects out the axial component.
                // Replace that component too, retaining the realized noise slope.
                const double s=(t-piece.start)/piece.width();
                axial=mean.dot(flight.direction)+CubicDowncrossing::slope(noise,s)/piece.width();
            } else {
                const double orientedSlope=CubicDowncrossing::slope(c,u)/(next-begin);
                axial=flight.seekUpcrossing ? -orientedSlope : orientedSlope;
            }
            const double sd=flight.gradient(piece,t,mean,axial);
            // Forward differences and frozen parameter gradients can face
            // outwards at a downcrossing. Do not clamp to an inward grazing event.
            if (axial>0 && (flight.unconditioned || ((_sdfForwardDifference || flight.freezeKernelGradient) && !negativeEntry))) {
                if (state->distanceDiagnostic)
                    state->distanceDiagnostic->failure="outward_crossing_rejected";
                // The shadow query already returned the hit. No scattering event
                // is created, so sampleDistance ends the main path at this root.
                return hitT;
            }
            const bool backface=negativeEntry && axial>0;
            const bool observedNormal=!_bsdfPhases.empty() || hasDiffuseMicroMaterial();
            if (backface && observedNormal) return hitT;
            // bounded applies its front-face check immediately to an observed
            // deterministic normal. A nondegenerate specular event defers the
            // normal to the NEE phase, whose material can reflect either side.
            if (backface && sd==0) return hitT;
            auto event=std::make_shared<FpGradientEventContext>();
            event->owner=this;
            event->position=position;
            // Protect the specular Jacobian at flat crossings, preserving
            // orientation for negative probes with an outward gradient.
            const double minSpeed=std::numeric_limits<double>::epsilon()*_sigma/flight.noise.kernelSpacing();
            event->derivative=backface ? std::max(axial,minSpeed) : std::min(axial,-minSpeed);
            event->gradient.emplace(flight.direction,event->derivative,mean,sd);
            sample->eventContext=event;
            if (_bsdfPhases.empty()) {
                sample->phase=event->gradient->isDelta() ? _deltaPhase.get() : _phaseFunction.get();
            } else {
                const auto id=_materialIds ? _materialIds->lookup(sample->p) : 0;
                sample->gpId=state->lastGPId=int(id);
                sample->phase=_bsdfPhases[id].get();
            }
            if (observedNormal) sample->aniso=vec(event->gradient->sample(rng));
            state->pathContext.reset();
            state->advance();
            return hitT;
        }
        begin=next;
    }
    if (state) state->pathContext=std::make_shared<Endpoint<Noise>>(this,std::move(flight),ray,limit,
                                                             sampler.uniformGenerator().nextI());
    return std::nullopt;
#else
    throw std::runtime_error("lattice_cubic_gpis requires OpenVDB support");
#endif
}

bool LatticeCubicGpisMedium::sampleDistance(PathSampleGenerator &sampler,const Ray &ray,
                                            MediumState &state,MediumSample &sample) const {
    if (state.bounce>_maxBounce) return false;
    sample=MediumSample{};
    sample.t=ray.farT(); sample.p=ray.hitpoint(); sample.phase=_phaseFunction.get();
    sample.pdf=1; sample.weight=sample.continuedWeight=Vec3f(1.0f);
    sample.emission=Vec3f(0.f);
    sample.sparseConv1DSamplingScheme=SparseConv1DSamplingScheme::UNI;
    sample.rayInfo=state.info;
    const auto hit=trace(sampler,ray,&state,&sample);
    sample.exited=!hit;
    sample.t=hit.value_or(ray.farT());
    sample.continuedT=sample.t;
    if (sample.eventContext)
        sample.weight=sample.continuedWeight=Vec3f(_mean->color(Vec3d(sample.p)));
    return sample.exited || bool(sample.eventContext);
}

std::optional<float> LatticeCubicGpisMedium::firstHitDistance(
        PathSampleGenerator &sampler,const Ray &ray,MediumState *state) const {
    return trace(sampler,ray,state,nullptr);
}

Vec3f LatticeCubicGpisMedium::transmittance(PathSampleGenerator &sampler,const Ray &ray,
                                            bool,bool,MediumState *state) const {
    return Vec3f(trace(sampler,ray,state,nullptr,true) ? 0.f : 1.f);
}

float LatticeCubicGpisMedium::pdf(PathSampleGenerator &,const Ray &,bool,bool) const {
    throw std::runtime_error("lattice_cubic_gpis supports unidirectional path tracing");
}
}

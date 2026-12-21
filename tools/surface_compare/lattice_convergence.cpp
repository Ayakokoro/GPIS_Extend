// Export Hermite coefficient Grams and independently realized CPU samples.
// Build with -DTUNGSTEN_BUILD_LATTICE_CUBIC_TESTS=ON, then run lattice_convergence.py.
#include "math/TwoLevelLatticeGaussianNoise.hpp"
#include "math/CubicDowncrossing.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <type_traits>
#include <string>

using namespace Tungsten;
namespace fs = std::filesystem;
namespace {
using Pair = std::array<double,2>;
using Row = std::map<std::pair<int,std::int64_t>,Pair>;
constexpr double kEnd = 8.;
const double rate = std::log(2.)/kEnd;
constexpr double lags[] = {0.,.1,.5,1.,2.};
constexpr double probe = .84;
enum Model { SE, SVLS, Mix25, Mix2 };
const char *names[] = {"se","svls","mix25","mix2"};

// Unit-amplitude affine-log length ramp, matching the procedural parameter law.
// Only points t>=0 are used. Choose the inward slope at the right end of a piece.
LatticeNoiseParameters at(double t, int side) {
    const double q = 2*std::exp(rate*std::min(t,kEnd));
    return {1.,q-1.,0.,(t<kEnd || (t==kEnd && side<0)) ? rate*q : 0.};
}

struct Piece { double lo,hi,u; int cell; };

struct ModelData {
    const Model mode;
    const double h;
    LatticeGaussianKernel se;
    NonstationaryLatticeGaussianKernel sv;
    TwoLevelLatticeKernel mix;

    ModelData(Model kind, double fraction, bool wide)
        : mode(kind), h(fraction), se(1,1,float(h),wide ? 5.f : 3.f),
          sv(1.,3.,1.,0.,4*rate,h,wide ? 5. : 3.),
          mix(1.,1.,3.,1.,0.,4*rate,h,wide ? 5.f : TwoLevelLatticeKernel::DefaultRadiusInEll,kind==Mix2) {}

    // Intersect the valid intervals of both layers, the ramp and its scale cuts.
    Piece piece(double t) const {
        double step=h;
        if (mode>=Mix25) step*=mix.blend(at(t,1).ell,1).lowEll;
        const int cell=int(std::floor(t/step));
        double lo=cell*step, hi=(cell+1)*step;
        auto split=[&](double cut) {
            if (t<cut) hi=std::min(hi,cut); else lo=std::max(lo,cut);
        };
        if (mode!=SE) split(kEnd);
        if (mode>=Mix25) {
            split(std::log((1+mix.levelRatio())/2.)/rate);
            if (mode==Mix25) {
                const double coarse=step*mix.levelRatio();
                const double first=std::floor(t/coarse)*coarse;
                lo=std::max(lo,first);
                hi=std::min(hi,first+coarse);
            }
        }
        if (!(lo<=t && t<hi)) throw std::runtime_error("Bad cubic interval");
        return {lo,hi,(t-lo)/(hi-lo),cell};
    }

    // Build the two actual coefficient rows of the reconstructed jet.
    Row rows(double t) const {
        Row r;
        const auto p=piece(t);
        if (mode==SE) {
            se.forEachWeight(p.cell,p.u,[&](auto j,double w,double d) { r[{0,j}]={w,d}; });
            return r;
        }
        auto endpoint=[&](double s,int side,double a,double b,double da,double db) {
            auto add=[&](int level,auto j,double v,double d) {
                auto &pair=r[{level,j}];
                pair[0]+=a*v+b*d;
                pair[1]+=da*v+db*d;
            };
            if (mode==SVLS)
                sv.forEachKnot(s,at(s,side),[&](auto j,double v,double d,double,double) { add(0,j,v,d); });
            else mix.forEachWeight(s,at(s,side),side,add);
        };
        const double u=p.u, v=1-u, w=p.hi-p.lo;
        endpoint(p.lo,1,(1+2*u)*v*v,u*v*v*w,-6*u*v/w,v*(1-3*u));
        endpoint(p.hi,-1,(1+2*v)*u*u,-v*u*u*w,6*u*v/w,u*(3*u-2));
        return r;
    }

    template<class RayType>
    Pair jet(const RayType &ray, double t) const {
        const auto p=piece(t);
        CubicDowncrossing::Cubic c;
        if constexpr (std::is_same_v<RayType,LatticeGaussianRay>)
            c=ray.segment(p.cell);
        else
            c=ray.segment(p.lo,p.hi,at(p.lo,1),at(p.hi,-1));
        return {CubicDowncrossing::value(c,p.u),CubicDowncrossing::slope(c,p.u)/(p.hi-p.lo)};
    }
};

void emit(std::ostream &out,const ModelData &m,double x,int wide) {
    const auto a=m.rows(x);
    for (double lag:lags) {
        const auto b=m.rows(x+lag);
        double gram[2][2]={};
        for (const auto &item:a) {
            auto it=b.find(item.first);
            if (it==b.end()) continue;
            for (int i=0;i<2;++i) for (int j=0;j<2;++j)
                gram[i][j]+=item.second[i]*it->second[j];
        }
        out<<names[m.mode]<<','<<m.h<<','<<wide<<','<<x<<','<<lag;
        for (auto &row:gram) for (double v:row) out<<','<<v;
        Pair diagonal{};
        for (const auto &v:b) for (int i=0;i<2;++i)
            diagonal[i]+=v.second[i]*v.second[i];
        out<<','<<diagonal[0]<<','<<diagonal[1]<<'\n';
    }
}

// Permute draw indices so neighboring pairs of octave seeds are rarely reused.
std::uint32_t seed(std::uint32_t x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu;
    return x^(x>>16);
}

void sample(std::ostream &out,const ModelData &m,int draws) {
    auto record=[&](const auto &ray) {
        for (double lag:lags) {
            const auto jet=m.jet(ray,probe+lag);
            out.write(reinterpret_cast<const char *>(jet.data()),sizeof(double)*2);
        }
    };
    for (int i=0; i<draws; ++i) {
        const auto key=seed(std::uint32_t(i)+0xb23db55du);
        if (m.mode==SE) record(LatticeGaussianRay(m.se,key));
        else if (m.mode==SVLS) record(NonstationaryLatticeGaussianRay(m.sv,key));
        else record(TwoLevelLatticeRay(m.mix,key));
    }
}
}

int main(int argc,char **argv) try {
    if (argc!=3) throw std::runtime_error("Usage: lattice_convergence output_dir draws");
    const int draws=std::stoi(argv[2]);
    if (draws<1024 || draws>1000000) throw std::runtime_error("Invalid draw count");
    const fs::path root(argv[1]);
    fs::create_directories(root);
    std::ofstream out(root/"gram.csv"), data(root/"draws.bin",std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    data.exceptions(std::ios::failbit|std::ios::badbit);
    out<<"model,h,wide,x,lag,k,ks,kt,kts,var_y,dvar_y\n"<<std::setprecision(17);
    for (auto mode:{SE,SVLS,Mix25,Mix2}) for (double h:{2.,1.,.5,.25}) {
        for (int wide:{0,1}) {
            ModelData m(mode,h,wide!=0);
            emit(out,m,probe,wide);
            for (int i=0;i<257;++i) emit(out,m,kEnd*(i+.5)/257,wide);
            if (!wide) sample(data,m,draws);
        }
    }
    out.close();
    data.close();
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

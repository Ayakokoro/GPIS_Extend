#include "math/NonstationaryLatticeGaussianNoise.hpp"
#include "math/TwoLevelLatticeGaussianNoise.hpp"
#include <iostream>
#include <map>
#include <stdexcept>

using namespace Tungsten;
using Kernel = NonstationaryLatticeGaussianKernel;
using Params = LatticeNoiseParameters;
using RayNoise = NonstationaryLatticeGaussianRay;

namespace {
void check(bool ok,const char *message) {
    if (!ok) throw std::runtime_error(message);
}

std::map<std::int64_t,double> weights(const Kernel &kernel,double t,const Params &p) {
    std::map<std::int64_t,double> b;
    kernel.forEachKnot(t,p,[&](std::int64_t j,double value,double,double,double) { b[j]=value; });
    return b;
}

Params parameters(double t) {
    return {.045+.023*t,.077-.031*t,.023,-.031};
}

void checkWeights(const Kernel &kernel) {
    const double t=.083, h=3e-8;
    const auto p=parameters(t);
    auto earlier=weights(kernel,t-h,parameters(t-h)), later=weights(kernel,t+h,parameters(t+h));
    Params wider=p, narrower=p;
    wider.ell+=h; narrower.ell-=h;
    auto up=weights(kernel,t,wider), down=weights(kernel,t,narrower);
    int tapers=0;
    kernel.forEachKnot(t,p,[&](std::int64_t j,double b,double slope,double ds,double de) {
        const double z=(t-j*kernel.spacing)/p.ell;
        check(std::abs(z)<3.,"tap outside support");
        const double v=std::clamp((3-std::abs(z))/.5,0.,1.);
        if (v>0 && v<1) ++tapers;
        const double window=v*v*(3-2*v);
        const double normalization=std::pow(2./3.14159265358979323846,.25);
        const double reference=normalization*std::sqrt(kernel.spacing/p.ell)*std::exp(-z*z)*window;
        check(std::abs(ds-reference)<1e-13 && std::abs(b-p.sigma*reference)<1e-14,
              "normalized variable-width/tapered basis");
        check(std::abs(slope-(later[j]-earlier[j])/(2*h))<4e-9, "total knot directional derivative");
        check(std::abs(de-(up[j]-down[j])/(2*h))<4e-9, "knot width partial derivative");
    });
    check(tapers>=2, "taper test did not exercise both sides");
}

// Reference the uncached scalar generator directly. A ring hit, a reversed
// walk and a jump across disjoint supports must all return this same sample.
float referencePrior(std::uint32_t seed,std::int64_t j) {
    auto mix=[](std::uint64_t x) {
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x=(x^(x>>27))*0x94d049bb133111ebULL;
        return x^(x>>31);
    };
    const auto hash=mix(std::uint64_t(j)+mix(std::uint64_t(seed)+0x9e3779b97f4a7c15ULL));
    constexpr float unit=1.f/4294967296.f;
    const float u=(float(std::uint32_t(hash))+1)*unit;
    const float a=float(hash>>32)*(6.28318530718f*unit);
    return std::sqrt(-2*std::log(u))*std::cos(a);
}

void checkRollingWindow() {
    const Kernel direct(.03125,1.25,.9,.5,.3);
    Kernel cached=direct;
    // Width .25 needs 95 taps and width 1.25 needs 479. The first fits in
    // the enlarged inline ring and the second exercises growth and wrap.
    cached.cachePlateaus(.25,1.25);
    constexpr unsigned seed=8371;
    RayNoise ray(cached,seed);
    check(ray.correctionNorm()==0.,"unconditioned coefficient norm");
    int visits=0;
    for (double cell : {0.,1.,-2.,127.,128.,381.5,572.,-211.,-212.,7152.75,2.,0.}) {
        const double t=cell*direct.spacing;
        for (double ell : {.25,.03125,1.25,.625,.25}) {
            const Params p{.42,ell,.07,-.02};
            std::array<double,2> expected{};
            direct.forEachKnot(t,p,[&](std::int64_t j,double b,double d,double,double) {
                const double z=referencePrior(seed,j);
                check(ray.coefficient(j)==z,"prior changed under cache eviction");
                expected[0]+=z*b;
                expected[1]+=z*d;
                ++visits;
            });
            check(ray.knot(t,p)==expected,"cached value or world slope differs from direct convolution");
            const auto c=ray.segment(t,t+direct.spacing,p,p);
            check(c[0]==expected[0] && c[1]==direct.spacing*expected[1],"cached Hermite jet scaling");
        }
    }
    check(visits>5000,"wide-stencil coverage");

    for (double ell : {.25,1.25,.03125}) {
        const Params p{.32,ell,0.,.01};
        ray.condition(p,.07,.185);
        double norm2=0;
        for (int j=-256;j<=256;++j) {
            const double d=ray.coefficient(j)-referencePrior(seed,j);
            norm2+=d*d;
        }
        check(norm2>0 && std::abs(ray.correctionNorm()-std::sqrt(norm2))<1e-12,
              "actual coefficient correction norm");
        const auto branch=ray;
        const auto first=branch.knot(0,p);
        check(std::abs(first[0]-.07)<1e-12 && std::abs(first[1]-.185)<1e-11,
              "wide conditioned birth jet");
        const auto later=ray.segment(.125,.25,p,p);
        ray.condition(p,-.44,std::nullopt);
        check(branch.segment(.125,.25,p,p)==later,"a new condition changed a copied continuation");
    }

    const LatticeGaussianKernel fixed(.3f,.4f,.03125f,3.f);
    LatticeGaussianRay a(fixed,seed),b(fixed,seed);
    check(a.correctionNorm()==0 && a.correctionEnd()==0,"stationary unconditioned correction");
    a.condition(.01f,.2f);
    const int end=int(std::ceil(a.correctionEnd()/fixed.spacing));
    check(a.correctionNorm()>0 && end>0 && a.segment(end)==b.segment(end),
          "stationary correction has finite support");
}

template<class Noise, class K>
void checkZeroBirth(const K &kernel) {
    constexpr unsigned seed=149;
    const Params plateau{0.,.077,0.,.02}, visible{.06,.077,.01,.02};
    const double h=.0078125;
    Noise prior(kernel,seed),ray(kernel,seed);
    const auto sample=[&](const Noise &r) { return r.segment(0.,h,visible,visible); };
    const auto untouched=sample(prior);
    ray.condition(visible,.03,.1);
    ray.condition(plateau,0.,0.);
    check(sample(ray)==untouched && ray.absoluteBound()==prior.absoluteBound(),
          "rank-zero birth must restore the prior");
    check(ray.segment(0.,h,plateau,plateau)==std::array<double,4>{},
          "zero-amplitude plateau must be deterministic");

    // At the zero end of an amplitude ramp the only stochastic row is
    // F' = sigma' Z. Check both ray orientations against a unit-field
    // observation with the very same seed.
    for (double rate : {.03125,-.03125}) {
        const Params crease{0.,.077,rate,.02}, unit{1.,.077,0.,.02};
        constexpr double target=.375;
        Noise expected(kernel,seed);
        expected.condition(unit,target,std::nullopt);
        ray.condition(crease,0.,rate*target);
        const auto piece=ray.segment(0.,h,crease,visible);
        check(piece[0]==0. && std::abs(piece[1]/h-rate*target)<1e-7,
              "rank-one derivative observation at zero amplitude");
        check(sample(ray)==sample(expected) && std::isfinite(ray.absoluteBound()),
              "zero-amplitude derivative must project only the unit-field value");
        ray.condition(crease,0.,std::nullopt);
        check(sample(ray)==untouched,"deterministic value alone cannot constrain a ramp slope");
    }
    bool rejected=false;
    try { ray.condition({-1.e-20,.077,0.,0.},0.,0.); }
    catch (const std::runtime_error &) { rejected=true; }
    check(rejected,"negative amplitude must not be interpreted as zero");
}

void checkZeroAmplitude(const Kernel &kernel) {
    checkZeroBirth<RayNoise>(kernel);
    const TwoLevelLatticeKernel two(.05,.032,.1,.08,.04,.05);
    checkZeroBirth<TwoLevelLatticeRay>(two);
    const Params crease{0.,.077,.03125,-.02};
    RayNoise ray(kernel,149);
    check(ray.originStddev(crease)==0.,"ramp endpoint variance");
    int taps=0;
    kernel.forEachKnot(0.,crease,[&](std::int64_t,double b,double d,double ds,double de) {
        check(b==0. && de==0. && d==crease.sigmaSlope*ds,"zero-amplitude kernel partials");
        if (ds>0.) ++taps;
    });
    check(taps>0,"nonzero amplitude derivative on a ramp plane");
    ray.condition(crease,0.,.012);
    check(ray.correctionNorm()>0.,"ramp observation changed no coefficients");
    ray.condition({0.,.077,0.,0.},0.,0.);
    check(ray.correctionNorm()==0.,"plateau must clear a previous observation");
    TwoLevelLatticeRay mixed(two,149);
    mixed.condition(crease,0.,.012);
    double ds,de,sd;
    mixed.transverse(0.,crease,ds,de,sd);
    check(sd==0. && de==0. && std::abs(ds*crease.sigmaSlope-.012)<1e-7,
          "transverse amplitude response at zero variance");
    LatticeParameterResponse response;
    const auto birth=ray.birthKnot(crease,response);
    check(birth==RayNoise(kernel,149).knot(0.,crease) &&
          birth[1]==response.sigma*crease.sigmaSlope && response.ell==0.,
          "single-level birth keeps the ramp slope at zero amplitude");
    const auto jet=mixed.endpoint(0.,crease,1,&response);
    check(response.sigma==ds && response.ell==de && jet.slope==ds*crease.sigmaSlope,
          "two-level birth must retain the amplitude response at zero variance");
    const Params tangent{0.,crease.ell,0.,crease.ellSlope};
    mixed.endpoint(0.,tangent,1,&response);
    check(response.sigma==ds && response.ell==0.,"a full response survives a tangent ray");
    mixed.transverse(0.,tangent,ds,de,sd,true);
    check(ds==0. && de==0. && sd==0.,"a frozen tangent has no axial response");
    const Params plateau{.03,.077,0.,0.};
    double spread;
    mixed.transverse(.03,plateau,ds,de,spread);
    mixed.transverse(.03,plateau,ds,de,sd,true);
    check(sd==spread && sd>0. && ds==0. && de==0.,"frozen plateau keeps transverse variance");
    const Kernel zero(.032,.1,0.,0.,.05);
    const TwoLevelLatticeKernel zeroTwo(.05,.032,.1,0.,0.,.05);
    check(RayNoise(zero,149).absoluteBound()==0. && TwoLevelLatticeRay(zeroTwo,149).absoluteBound()==0.,
          "identically zero noise needs zero bounds");
}

void checkRays(const Kernel &kernel) {
    const auto p=parameters(0);
    double var=0,cov=0,varSlope=0;
    kernel.forEachKnot(0,p,[&](std::int64_t,double b,double d,double,double) {
        var+=b*b; cov+=b*d; varSlope+=d*d;
    });
    check(cov/std::sqrt(var*varSlope)>.015, "test requires correlated birth observations");
    for (unsigned seed=0;seed<18;++seed) {
        RayNoise ray(kernel,seed);
        const double spacing=kernel.spacing;
        const auto polynomial=[&](double t) {
            return ray.segment(t,t+spacing,parameters(t),parameters(t+spacing));
        };
        const auto start=polynomial(0), middle=polynomial(.08), far=polynomial(1);
        check(polynomial(0)==start && polynomial(.08)==middle, "out-of-order deterministic coefficients");
        check(std::abs(ray.originStddev(p)-std::sqrt(var))<1e-15, "local marginal at birth");
        const double value=-.09, slope=.34;
        // Independently predict the corrected field using cross-covariances
        // at a non-birth evaluation. This detects an incorrect diagonal solve.
        auto remoteWeights=weights(kernel,.08,parameters(.08));
        double bv=0,bd=0;
        kernel.forEachKnot(0,p,[&](std::int64_t j,double b,double d,double,double) {
            bv+=remoteWeights[j]*b; bd+=remoteWeights[j]*d;
        });
        const double dv=value-start[0], dd=slope-start[1]/spacing;
        const double det=var*varSlope-cov*cov;
        const double expected=middle[0]+((bv*varSlope-bd*cov)*dv+(bd*var-bv*cov)*dd)/det;
        ray.condition(p,value,slope);
        const auto birth=polynomial(0);
        check(std::abs(birth[0]-value)<1e-12 && std::abs(birth[1]/spacing-slope)<1e-11,
              "conditioned birth value and slope");
        check(std::abs(polynomial(.08)[0]-expected)<1e-12, "conditional remote value");
        check(polynomial(1)==far, "compact birth update independent of distant coefficients");
        for (int i=0;i<55;++i) {
            const double t=i*spacing;
            const auto left=parameters(t), right=parameters(t+spacing);
            const double localBound=ray.absoluteBound(right.ell,left.ell,right.sigma,.023,.031);
            check(localBound<=ray.absoluteBound(), "a restricted bound should tighten the global bound");
            const auto c=polynomial(t);
            const double controls[]={c[0],c[0]+c[1]/3,c[0]+(2*c[1]+c[2])/3,c[0]+c[1]+c[2]+c[3]};
            for (const double v:controls) check(std::abs(v)<=localBound,"local Hermite noise bound");
        }
        // A constant exterior plateau should benefit from a small relative
        // amplitude even if conditioned coefficients have a large magnitude.
        const Params plateau{.002,.032,0,0};
        const double plateauBound=ray.absoluteBound(plateau.ell,plateau.ell,plateau.sigma,0,0);
        check(plateauBound<ray.absoluteBound()*.05, "low-amplitude plateau bound");
        for (int i=0;i<25;++i) {
            const auto c=ray.segment(i*spacing,(i+1)*spacing,plateau,plateau);
            const double controls[]={c[0],c[0]+c[1]/3,c[0]+(2*c[1]+c[2])/3,c[0]+c[1]+c[2]+c[3]};
            for (const double v:controls) check(std::abs(v)<=plateauBound,"constant plateau bound");
        }
        ray.condition(p,value,std::nullopt);
        const auto valueOnly=polynomial(0);
        check(std::abs(valueOnly[0]-value)<1e-12, "value-only update");
        check(std::abs(valueOnly[1]/spacing-(start[1]/spacing+cov/var*dv))<1e-11,
              "value-only update retains correct correlated slope");
    }
}

}

int main() try {
    const Kernel kernel(.032,.1,.08,.04,.05,.5,3);
    checkWeights(kernel);
    checkRays(kernel);
    checkRollingWindow();
    checkZeroAmplitude(kernel);
    std::cout<<"nonstationary lattice noise checks passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

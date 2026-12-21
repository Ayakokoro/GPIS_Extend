#include "math/LatticeGaussianNoise.hpp"
#include "math/LatticeIntervalPredictor.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>

using namespace Tungsten;

namespace {
void require(bool ok, const char *message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
double eval(const std::array<double,4> &p, double u) {
    return p[0]+u*(p[1]+u*(p[2]+u*p[3]));
}
double derivative(const std::array<double,4> &p, double u) {
    return p[1]+u*(2*p[2]+3*u*p[3]);
}

void testIntervalPredictor() {
    using Row=std::array<double,4>;
    using Jet=std::array<double,2>;
    LatticeIntervalPredictor predictor;
    const Row safe{100,0,0,0};
    const Jet zero{};
    require(!predictor.enabled() && !predictor.empty(4,safe,zero,zero,1,1),
            "uninitialized prediction must revert to fine traversal");
    auto checkControls=[&]() {
        require(predictor.enabled(),"expected a resolved stencil");
        for (int n : {2,4}) {
            require(predictor.empty(n,safe,zero,zero,1,1) &&
                    predictor.empty(n,{-100,0,0,0},zero,zero,-1,1),
                    "empty spans on both sides of the surface");
            require(!predictor.empty(n,safe,zero,zero,-1,1) &&
                    !predictor.empty(n,safe,{0,-350},zero,1,1) &&
                    !predictor.empty(n,safe,zero,{0,350},1,1),
                    "endpoint values and both inward control handles are required");
            require(!predictor.empty(n,{242.5,-1000,1000,0},zero,zero,1,1),
                    "hidden crossing at the midpoint");
        }
        require(!predictor.empty(4,{55,-500,1000,0},zero,zero,1,1) &&
                !predictor.empty(4,{555,-1500,1000,0},zero,zero,1,1),
                "hidden crossing at either quarter point");
        require(!predictor.empty(3,safe,zero,zero,1,1) &&
                !predictor.empty(2,safe,zero,zero,1,0),"unsupported predictor inputs");
    };

    // Compare every accepted two-step test with all eight controls of the
    // actual fine cubics. The four-step test has only a statistical margin.
    auto checkPairs=[&](auto segment, double sigma) {
        int accepted=0, declined=0;
        for (int i=0; i<512; ++i) {
            const Row p=segment(i), q=segment(i+1);
            const Jet left{p[0],p[1]}, right{eval(q,1),derivative(q,1)};
            for (double side : {-1.,1.}) {
                const Row mean{side*sigma*(i%7),-.4*sigma,.2*sigma,.3*sigma};
                if (!predictor.empty(2,mean,left,right,side,sigma)) {
                    ++declined;
                    continue;
                }
                ++accepted;
                for (int j=0; j<2; ++j) {
                    const Row &noise=j ? q : p;
                    for (double u : {0.,1.}) {
                        const double t=(j+u)*.5;
                        const double value=eval(mean,t)+eval(noise,u);
                        const double slope=.5*derivative(mean,t)+derivative(noise,u);
                        require(side*value>0 && side*(value+(1-2*u)*slope/3)>0,
                                "accepted two-step span contains a control on the wrong side");
                    }
                }
            }
        }
        require(accepted>0 && declined>0,"two-step regression should exercise both branches");
    };
    const LatticeGaussianKernel base(.37f,.3f,.5f,2.5f);
    predictor.prepare(base);
    checkControls();
    LatticeGaussianRay ray(base,197);
    checkPairs([&](int i) { return ray.segment(i); },.37f);

    const NonstationaryLatticeGaussianKernel varying(.3,.7,1.,0.,0.,.5,2.7);
    predictor.prepare(varying,.7);
    checkControls();
    NonstationaryLatticeGaussianRay plate(varying,309);
    const LatticeNoiseParameters jet{.023,.7,0.,0.};
    checkPairs([&](int i) {
        return plate.segment(i*varying.spacing,(i+1)*varying.spacing,jet,jet);
    },jet.sigma);
    predictor.prepare(varying,0.);
    require(!predictor.enabled(),"invalid plateau should disable previous predictors");
    predictor.prepare(LatticeGaussianKernel(0.f,1.f));
    require(!predictor.enabled(),"zero amplitude needs no predictor");
}

void testAmplitudePrediction() {
    using Row=std::array<double,4>;
    using Jet=std::array<double,2>;
    const double ell=.7;
    const NonstationaryLatticeGaussianKernel kernel(.3,ell,1.,8.,0.,.5,2.7);
    LatticeIntervalPredictor predictor;
    predictor.prepare(kernel,ell);
    const Jet zero{},unit{1.,0.};
    const Row safe{100,0,0,0};
    for (int n:{2,4}) {
        for (double side:{-1.,1.}) {
            const auto ramp=[](int i) { return Jet{.2+.1*i,.1}; };
            require(predictor.emptyVarying(n,{100*side,0,0,0},unit,unit,side,ramp),
                    "varying amplitude should admit empty spans on both sides");
        }
        for (int j=0;j<=n;++j) {
            const auto flatZero=[&](int i) { return Jet{double(i!=j),0}; };
            const auto steep=[&](int i) { return Jet{1.,i==j ? (j==0 ? -500. : 500.) : 0.}; };
            require(!predictor.emptyVarying(n,safe,zero,zero,1,flatZero),
                    "zero amplitude must fall back to fine traversal");
            require(!predictor.emptyVarying(n,safe,unit,unit,1,steep),
                    "amplitude derivative must contribute to the control handle");
            if (j>0 && j<n) {
                const auto uncertain=[&](int i) { return Jet{1.,i==j ? 1.e9 : 0.}; };
                require(!predictor.emptyVarying(n,safe,zero,zero,1,uncertain),
                        "amplitude derivative must scale the hidden jet residual margin");
            }
        }
    }
    // Independent physical convolutions check the two-step control bound.
    // This local quadratic amplitude stays positive with nonzero slope.
    NonstationaryLatticeGaussianRay ray(kernel,851);
    int accepted=0,declined=0;
    for (int i=0;i<512;++i) {
        const auto amplitude=[&](int j) {
            const double u=(i&1) ? j : 2-j;
            const double slope=.1+.2*u;
            return Jet{.2+.1*u+.1*u*u,(i&1) ? slope : -slope};
        };
        const auto knot=[&](int j,Jet s) {
            auto p=ray.knot((i+j)*kernel.spacing,{s[0],ell,s[1]/kernel.spacing,0});
            p[1]*=kernel.spacing;
            return p;
        };
        const Jet left=knot(0,unit),right=knot(2,unit);
        for (double side:{-1.,1.}) {
            const Row mean{side*(i%6),-.2,.5,-.3};
            if (!predictor.emptyVarying(2,mean,left,right,side,amplitude)) {
                ++declined;
                continue;
            }
            ++accepted;
            for (int j=0;j<=2;++j) {
                const auto p=knot(j,amplitude(j));
                const double value=eval(mean,.5*j)+p[0];
                const double slope=.5*derivative(mean,.5*j)+p[1];
                require(side*value>0 && (j==0 || side*(value-slope/3)>0) &&
                        (j==2 || side*(value+slope/3)>0),
                        "varying prediction skipped an unsafe fine control");
            }
        }
    }
    require(accepted>0 && declined>0,"varying prediction should exercise both branches");
}

void testSharedKnotReuse() {
    const LatticeGaussianKernel kernel(.7f,.3f,.5f,2.5f);
    constexpr unsigned seed=1234;
    LatticeGaussianRay ray(kernel,seed);
    LatticeGaussianRay knotRay(kernel,seed);
    auto checkAgainstColdSegments = [&](const LatticeGaussianRay &reference) {
        for (int cell : {0,1,2,73,74,1,std::numeric_limits<int>::max(),
                         std::numeric_limits<int>::min(),-2,-1}) {
            auto cold=reference;
            const auto segment=cold.segment(cell);
            require(ray.segment(cell)==segment,
                    "segment coefficients depend on prior knot access");
            const auto knot=knotRay.knot(cell);
            require(knot[0]==segment[0] && knot[1]==segment[1] &&
                    knotRay.segment(cell)==segment,
                    "direct knot query must agree with cold and cached segments");
        }
    };
    checkAgainstColdSegments(LatticeGaussianRay(kernel,seed));
    for (bool withSlope : {false,true}) {
        // The last query for cell -1 cached knot zero. Conditioning changes
        // that knot immediately before the next query for cell zero.
        const float value=withSlope ? -.4f : .2f;
        LatticeGaussianRay reference(kernel,seed);
        reference.condition(value,.8f,withSlope);
        ray.condition(value,.8f,withSlope);
        knotRay.condition(value,.8f,withSlope);
        checkAgainstColdSegments(reference);
    }
}

void testTransverseConditioning() {
    // With this coarse stencil, the three nonzero weights at a knot are
    // proportional to (e^-1, 1, e^-1). Its covariance differs from the SE limit.
    const LatticeGaussianKernel kernel(1.f,1.f,1.f,2.f);
    const auto birth=kernel.conditionedTransverse(0,0);
    require(birth.meanScale==1 && birth.stddev==0,"full gradient reproduced at birth");
    const double v=std::exp(-1.), norm=1+2*v*v;
    const double gain=2*v/norm;
    const double marginal=kernel.transverseStddev(0);
    const auto next=kernel.conditionedTransverse(1,0);
    require(std::abs(next.meanScale-gain)<1e-7 &&
            std::abs(next.stddev-marginal*std::sqrt(1-gain*gain))<1e-7,
            "full gradient regression must use the finite knot covariance");
    const double u=1e-10;
    const auto near=kernel.conditionedTransverse(0,u);
    // The derivative row has weights proportional to (-2e^-1, 0, 2e^-1)
    // and is orthogonal to the birth value. Even here the variance is positive.
    require(std::abs(near.stddev/u-marginal*std::sqrt(8*v*v/norm))<1e-6,
            "short-flight conditional transverse spread lost to cancellation");
    const auto far=kernel.conditionedTransverse(1000000,.37);
    require(far.meanScale==0 && far.stddev==kernel.transverseStddev(.37),
            "finite support restores the marginal at the current knot phase");
}
}

int main() {
    testIntervalPredictor();
    testAmplitudePrediction();
    testSharedKnotReuse();
    testTransverseConditioning();
    constexpr float ell = 0.2f, sigma = 0.02f;
    const LatticeGaussianKernel kernel(sigma,ell);
    require(std::abs(kernel.originStddev()/sigma-1)<1e-4, "SE variance at birth");
    for (unsigned seed=0; seed<64; ++seed) {
        LatticeGaussianRay ray(kernel,seed);
        const auto near = ray.segment(0), far = ray.segment(1000000);
        require(near==ray.segment(0) && far==ray.segment(1000000), "out-of-order seeds");
        ray.condition(-0.05f,-0.13f);
        require(far==ray.segment(1000000), "conditioning must have compact support");
        const auto birth = ray.segment(0);
        require(std::abs(birth[0]+0.05f)<2e-7f &&
                std::abs(birth[1]/kernel.spacing+0.13f)<2e-6f, "birth constraints");
        for (int cell=-16; cell<20; ++cell) {
            const auto a = ray.segment(cell), b = ray.segment(cell+1);
            require(std::abs(eval(a,1)-b[0])<1e-14 &&
                    std::abs(derivative(a,1)-b[1])<1e-14, "continuity of value and derivative");
            for (int k=0; k<=16; ++k)
                require(std::abs(eval(a,k/16.f))<=ray.absoluteBound(), "ray amplitude bound");
        }
    }
    require(std::abs(kernel.transverseStddev(0)-kernel.originStddev()/ell)<1e-7,
            "transverse variance at a scalar-conditioned birth");
    for (double u : {0.,0.25,0.5,0.75,1.})
        require(std::abs(kernel.transverseStddev(u)/(sigma/ell)-1)<0.005,
                "transverse variance across one lattice interval");

    // Estimated correlations and conditioned variance against the actual SE
    // target detect both weight normalization and coefficient reuse mistakes.
    double xx=0, yy=0, xy=0, conditionedSecond=0;
    constexpr int samples=65536;
    for (int seed=0; seed<samples; ++seed) {
        LatticeGaussianRay ray(kernel,seed);
        const double x = ray.segment(0)[0]/sigma;
        const double y = eval(ray.segment(2),0.5f)/sigma; // t = 1.25 ell
        xx+=x*x; yy+=y*y; xy+=x*y;
        ray.condition(0,0,true);
        const double z = eval(ray.segment(2),0.5f)/sigma;
        conditionedSecond+=z*z;
    }
    const double rho=std::exp(-0.5*1.25*1.25);
    require(std::abs(xx/samples-1)<0.025 && std::abs(yy/samples-1)<0.025 &&
            std::abs(xy/samples-rho)<0.015, "sampled SE moments");
    require(std::abs(conditionedSecond/samples-(1-rho*rho*(1+1.25*1.25)))<0.014,
            "sampled conditioned SE variance");
    std::cout << "lattice Gaussian noise checks passed\n";
}

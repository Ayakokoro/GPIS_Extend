#pragma once

#include "LatticeGaussianNoise.hpp"
#include <optional>

namespace Tungsten {

// Partials of the realized noise value at a fixed ray distance.
struct LatticeParameterResponse {
    double sigma=0., ell=0.;
};

// Physical amplitude and length scale, with their one-sided derivatives per
// unit world distance on this ray.
struct LatticeNoiseParameters {
    double sigma, ell, sigmaSlope, ellSlope;

    LatticeNoiseParameters forGradient(bool frozen) const {
        return frozen ? LatticeNoiseParameters{sigma,ell,0.,0.} : *this;
    }

    bool hasAxialResponse() const {
        return sigmaSlope!=0. || (sigma!=0. && ellSlope!=0.);
    }

    bool valid() const {
        return ell>0 && sigma>=0 && std::isfinite(ell) && std::isfinite(sigma) &&
               std::isfinite(sigmaSlope) && std::isfinite(ellSlope);
    }

    // Reduce a copy of the birth observation to its stochastic rows. For
    // F = sigma Z, sigma=0 forces F=0. At a ramp crease F'=sigma' Z can
    // still constrain the unit field's value. On a plateau both rows
    // vanish and the posterior is the prior. The flight's Hermite endpoint
    // correction handles residual roundoff in deterministic observations.
    bool reduceBirth(double &value, std::optional<double> &slope) {
        if (!valid()) throw std::runtime_error("invalid lattice birth parameters");
        if (sigma>0) return true;
        if (!slope || sigmaSlope==0) return false;
        value=*slope/sigmaSlope;
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite lattice ramp observation");
        sigma=1.;
        sigmaSlope=0.;
        slope.reset();
        return true;
    }
};

class NonstationaryLatticeGaussianKernel {
    static constexpr double Normalization = 0.8932438417380023; // (2/pi)^(1/4)
    double _taperWidth, _boundPerCoefficient;
    struct Tap {
        std::int64_t offset;
        double ds, dz, width;
    };
    struct Stencil {
        double ell=0;
        std::vector<Tap> taps;
    };
    std::array<Stencil,2> _plateaus;
public:
    const double spacing, radiusInEll;

    NonstationaryLatticeGaussianKernel(double minEll, double maxEll, double maxSigma,
            double maxSigmaSlope, double maxEllSlope, double spacingInEll=.5, double radius=3.)
        : _taperWidth(std::min(.5,radius*.5)), spacing(spacingInEll*minEll), radiusInEll(radius)
    {
        if (!(minEll>0 && maxEll>=minEll && maxSigma>=0 && maxSigmaSlope>=0 && maxEllSlope>=0 &&
              spacing>0 && radius*minEll>spacing && std::isfinite(maxSigma) &&
              std::isfinite(maxSigmaSlope) && std::isfinite(maxEllSlope) &&
              std::isfinite(spacing) && std::isfinite(radius) &&
              radius*maxEll/spacing<std::numeric_limits<int>::max()/2))
            throw std::invalid_argument("invalid nonstationary lattice amplitude, spacing, or support");
        _boundPerCoefficient=boundPerCoefficient(minEll,maxEll,maxSigma,maxSigmaSlope,maxEllSlope);
        if (!std::isfinite(_boundPerCoefficient))
            throw std::invalid_argument("nonfinite nonstationary lattice bound");
    }

    double boundPerCoefficient() const { return _boundPerCoefficient; }

    // A sampled unimodal Gaussian exp(-c*z^2) has sum at most
    // 1 + sqrt(pi/c)*ell/spacing, at every lattice phase. Bound the value and
    // slope independently; Hermite Bezier controls add at most spacing*slope/3.
    double boundPerCoefficient(double minEll, double maxEll, double maxSigma,
                               double maxSigmaSlope, double maxEllSlope) const {
        constexpr double sqrtPi=1.7724538509055161, sqrtTwoPi=2.5066282746310005;
        const double scale=std::sqrt(spacing/minEll);
        const double valueSum=scale+sqrtPi*std::sqrt(maxEll/spacing);
        const double slopeSum=scale+sqrtTwoPi*std::sqrt(maxEll/spacing);
        const double inverseLengthSum=(scale+sqrtTwoPi*std::sqrt(minEll/spacing))/minEll;
        // exp(-z^2/2)*2|z| <= 2/sqrt(e), exp(-z^2/2)*2z^2 <= 4/e.
        // The taper's derivative is zero below radius-taperWidth.
        const double taperStart=radiusInEll-_taperWidth;
        const double taperSlope=(1.5/_taperWidth)*std::exp(-.5*taperStart*taperStart);
        const double maxShapeSlope=1.214+1.472*maxEllSlope+
            taperSlope*(1+radiusInEll*maxEllSlope)+.5*maxEllSlope;
        const double slope=maxSigmaSlope*slopeSum+maxSigma*maxShapeSlope*inverseLengthSum;
        // The endpoints of a nominal cell are rounded separately even at
        // large lattice indices (the renderer supports signed 32-bit cells).
        return (1.+2e-6)*Normalization*(maxSigma*valueSum+spacing*slope/3.);
    }

private:
    template<typename Callback>
    void basis(std::int64_t cell,double fraction,double ell,Callback &&visit) const {
        const double h=spacing/ell, amplitude=Normalization*std::sqrt(h);
        const double ratioStep=std::exp(-2*h*h);
        // Walk outwards from the Gaussian's peak. The ratio of successive
        // Gaussian values itself forms a geometric progression on each side.
        for (int side : {-1,1}) {
            const double start=(side<0 ? fraction : 1-fraction)*h;
            const auto first=side<0 ? cell : cell+1;
            double gaussian=0, ratio=0;
            for (int k=0;;++k) {
                const double x=start+k*h;
                if (x>=radiusInEll) break;
                if ((k&63)==0) {
                    gaussian=amplitude*std::exp(-x*x);
                    ratio=std::exp(-(2*x+h)*h);
                }
                const double z=-side*x;
                double window=1, windowSlope=0;
                if (x>radiusInEll-_taperWidth) {
                    const double v=(radiusInEll-x)/_taperWidth;
                    window=v*v*(3-2*v);
                    windowSlope=side*6*v*(1-v)/_taperWidth;
                }
                const double ds=gaussian*window;
                const double dz=gaussian*(windowSlope-2*z*window);
                visit(first+std::int64_t(side)*k,ds,dz,-.5*ds-z*dz);
                gaussian*=ratio;
                ratio*=ratioStep;
            }
        }
    }

public:
    // Compile the actual values at the ends of procedural ramps, whose
    // outward-rounded bounds can differ from the plateaus. Call once before
    // sharing this kernel. Off-grid evaluations always use the general path.
    void cachePlateaus(double ellA, double ellB) {
        for (int i=0;i<2;++i) {
            auto &table=_plateaus[i];
            table.taps.clear();
            table.ell=0;
            const double ell=i==0 ? ellA : ellB;
            if (!(ell>0 && std::isfinite(ell)) || (i==1 && ellA==ellB) ||
                radiusInEll*ell/spacing>32768.) continue;
            basis(0,0,ell,[&](std::int64_t index,double ds,double dz,double width) {
                table.taps.push_back({index,ds,dz,width});
            });
            table.ell=ell;
        }
    }

    // Pass each active coefficient's value weight, directional derivative,
    // partial derivative w.r.t. amplitude, and partial w.r.t. width.
    template<typename Callback>
    void forEachKnot(double t, const LatticeNoiseParameters &p, Callback &&visit) const {
        const double grid=t/spacing;
        if (!p.valid() || !(std::abs(grid)<0x1p52))
            throw std::runtime_error("invalid nonstationary lattice knot");
        const auto cell=static_cast<std::int64_t>(std::floor(grid));
        const double fraction=grid-double(cell);
        const double amplitudeOverEll=p.sigma/p.ell;
        auto accumulate=[&](std::int64_t j,double ds,double dz,double width) {
            const double de=width*amplitudeOverEll;
            const double slope=p.sigmaSlope*ds+p.ellSlope*de+dz*amplitudeOverEll;
            visit(j,p.sigma*ds,slope,ds,de);
        };
        if (fraction==0) {
            for (const auto &table:_plateaus) {
                if (p.ell!=table.ell) continue;
                for (const auto &tap:table.taps)
                    accumulate(cell+tap.offset,tap.ds,tap.dz,tap.width);
                return;
            }
        }
        basis(cell,fraction,p.ell,accumulate);
    }
};

class NonstationaryLatticeGaussianRay : private LatticeGaussianSamples {
    const NonstationaryLatticeGaussianKernel &_kernel;
    std::int64_t _first=0;
    Buffer<double,96> _conditioned;
    double _correctionNormSq=0;
    double _maxCoefficient=PriorCoefficientBound;
    struct Endpoint { double value=0, slope=0; };
    mutable double _lastT=std::numeric_limits<double>::quiet_NaN();
    mutable LatticeNoiseParameters _lastParameters{};
    mutable Endpoint _lastEndpoint;

    Endpoint evaluate(double t, const LatticeNoiseParameters &p) const {
        if (_lastT==t && p.sigma==_lastParameters.sigma && p.ell==_lastParameters.ell &&
            p.sigmaSlope==_lastParameters.sigmaSlope && p.ellSlope==_lastParameters.ellSlope)
            return _lastEndpoint;
        // This shortcut applies to the axial jet only. Transverse queries
        // still need the amplitude partial derivative on a ramp plane.
        if (p.sigma==0 && p.sigmaSlope==0 && p.valid() && std::abs(t/_kernel.spacing)<0x1p52)
            return {};
        return convolve(t,p,[](double,double,double) {});
    }

    template<class Partial>
    Endpoint convolve(double t,const LatticeNoiseParameters &p,Partial &&accumulate) const {
        if (evaluationCounter) ++*evaluationCounter;
        Endpoint e;
        // Variable-width kernels can expand at either side of the active
        // window. Include the possible extra tap at either support edge.
        const double span=2*_kernel.radiusInEll*p.ell/_kernel.spacing;
        if (span>125.) reserveWindow(std::size_t(std::min(65536.,span+3.)));
        _kernel.forEachKnot(t,p,[&](std::int64_t j,double b,double d,double ds,double de) {
            const double z=coefficient(j);
            e.value+=b*z;
            e.slope+=d*z;
            accumulate(ds,de,z);
        });
        _lastT=t; _lastParameters=p; _lastEndpoint=e;
        return e;
    }
public:
    // Per-worker profiling, shared by copies of a flight. Count only actual
    // axial convolutions, after the endpoint cache and zero-amplitude checks.
    inline static thread_local std::uint64_t *evaluationCounter=nullptr;
    NonstationaryLatticeGaussianRay(const NonstationaryLatticeGaussianKernel &kernel,std::uint32_t seed)
        : LatticeGaussianSamples(seed), _kernel(kernel) {}

    double coefficient(std::int64_t index) const {
        const auto offset=std::uint64_t(index)-std::uint64_t(_first);
        return offset<_conditioned.size() ? _conditioned[size_t(offset)] : prior(index);
    }

    double originStddev(const LatticeNoiseParameters &p) const {
        double variance=0;
        _kernel.forEachKnot(0,p,[&](std::int64_t,double b,double,double,double) { variance+=b*b; });
        return std::sqrt(variance);
    }

    // Orthogonalize the derivative row against the value row. This realizes
    // A^T(AA^T)^-1 without subtracting nearly equal squared norms.
    void condition(const LatticeNoiseParameters &birth, double value, std::optional<double> slope) {
        auto p=birth;
        if (!p.reduceBirth(value,slope)) {
            _conditioned.reset(0);
            _first=0;
            _maxCoefficient=PriorCoefficientBound;
            _correctionNormSq=0;
            _lastT=std::numeric_limits<double>::quiet_NaN();
            return;
        }
        struct Weight { double b=0,d=0; };
        const double reach=_kernel.radiusInEll*p.ell/_kernel.spacing;
        if (!(reach>0 && reach<std::numeric_limits<int>::max()/2))
            throw std::runtime_error("invalid nonstationary lattice support at birth");
        const int radius=int(std::ceil(reach));
        _first=-radius;
        const size_t count=2*size_t(radius)+1;
        reserveWindow(count);
        double *conditioned=_conditioned.reset(count);
        Buffer<Weight,96> scratch;
        Weight *rows=scratch.reset(count);
        double variance=0,cross=0,oldValue=0;
        // The two extreme indices can have zero weight at t=0 but contribute
        // just beyond the birth. Preserve their prior samples as well.
        for (size_t i=0;i<count;++i) conditioned[i]=prior(_first+std::int64_t(i));
        _kernel.forEachKnot(0,p,[&](std::int64_t j,double b,double d,double,double) {
            const size_t i=size_t(j-_first);
            rows[i]={b,d};
            variance+=b*b;
            cross+=b*d;
            oldValue+=b*conditioned[i];
        });
        if (!(variance>0)) throw std::runtime_error("zero lattice variance at conditioned birth");
        const double valueGain=(value-oldValue)/variance;
        double slopeGain=0;
        if (slope) {
            const double projection=cross/variance;
            double norm=0,oldOrthogonalSlope=0;
            for (size_t i=0;i<count;++i) {
                rows[i].d-=projection*rows[i].b;
                norm+=rows[i].d*rows[i].d;
                oldOrthogonalSlope+=rows[i].d*conditioned[i];
            }
            if (!(norm>0)) throw std::runtime_error("singular lattice slope at conditioned birth");
            slopeGain=(*slope-projection*value-oldOrthogonalSlope)/norm;
        }
        _maxCoefficient=PriorCoefficientBound;
        _correctionNormSq=0;
        for (size_t i=0;i<count;++i) {
            const double before=conditioned[i];
            conditioned[i]+=valueGain*rows[i].b+slopeGain*rows[i].d;
            const double delta=conditioned[i]-before;
            _correctionNormSq+=delta*delta;
            _maxCoefficient=std::max(_maxCoefficient,std::abs(conditioned[i]));
        }
        _lastT=std::numeric_limits<double>::quiet_NaN();
    }

    double correctionNorm() const { return std::sqrt(_correctionNormSq); }

    // Total slope is per unit world distance, before Hermite scaling.
    std::array<double,2> knot(double t,const LatticeNoiseParameters &p) const {
        const auto e=evaluate(t,p);
        return {e.value,e.slope};
    }

    // At birth the observation may omit parameter derivatives, but the
    // outgoing cubic still needs the full jet. Accumulate both in one pass.
    std::array<double,2> birthKnot(const LatticeNoiseParameters &p,LatticeParameterResponse &response) const {
        response={};
        const auto e=convolve(0.,p,[&](double ds,double de,double z) {
            response.sigma+=ds*z;
            response.ell+=de*z;
        });
        return {e.value,e.slope};
    }

    double absoluteBound() const { return _maxCoefficient*_kernel.boundPerCoefficient(); }
    // The supplied extrema must cover both endpoint jets of every cubic
    // intersecting the span, including the enclosing lattice knots.
    double absoluteBound(double minEll,double maxEll,double maxSigma,
                         double maxSigmaSlope,double maxEllSlope) const {
        return _maxCoefficient*_kernel.boundPerCoefficient(minEll,maxEll,maxSigma,maxSigmaSlope,maxEllSlope);
    }

    std::array<double,4> segment(double lo,double hi,const LatticeNoiseParameters &left,
                                const LatticeNoiseParameters &right) const {
        return segmentFromLeft(lo,hi,knot(lo,left),right);
    }
    std::array<double,4> segmentFromLeft(double lo,double hi,const std::array<double,2> &a,
                                        const LatticeNoiseParameters &right) const {
        const auto b=evaluate(hi,right);
        const double width=hi-lo, da=width*a[1], db=width*b.slope, delta=b.value-a[0];
        return {a[0],da,3*delta-2*da-db,da+db-2*delta};
    }
};

}

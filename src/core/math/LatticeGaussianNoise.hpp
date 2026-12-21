#pragma once

#include "../Platform.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace Tungsten {

// The convolution kernel is tabulated in units of ell. Its Hermite knots
// coincide with the coefficient lattice. Its two outer knots have zero value
// and slope, so the compactly supported kernel is continuously differentiable.
class LatticeGaussianKernel {
    friend class LatticeGaussianRay;
    using Cubic = std::array<float,4>;
    struct Knot { float value, slope; }; // slope per lattice interval
    int _radius;
    float _sigma, _originStddev, _invValueVariance, _invSlopeVariance, _boundPerCoefficient;
    float _transverseScale;
    double _originWeightNormSq;
    float _originSlopeVariance, _slopeBoundPerCoefficient;
    std::vector<Knot> _origin;
    std::vector<Cubic> _weights;

public:
    const float spacing;
    float originStddev() const { return _originStddev; }
    float originSlopeVariance() const { return _originSlopeVariance; }

    template<typename Callback>
    void forEachWeight(int cell, double u, Callback &&visit) const {
        const double v=1-u;
        const double a=(1+2*u)*v*v, da=u*v*v, b=(1+2*v)*u*u, db=-v*u*u;
        for (std::size_t j=0;j<_weights.size();++j) {
            const auto &w=_weights[j];
            visit(std::int64_t(cell)+1-_radius+std::int64_t(j),
                  _sigma*(a*w[0]+da*w[1]+b*w[2]+db*w[3]),
                  _sigma*(6*u*v*(w[2]-w[0])+v*(1-3*u)*w[1]+u*(3*u-2)*w[3])/spacing);
        }
    }

    LatticeGaussianKernel(float sigma, float ell, float spacingInEll=0.5f, float radiusInEll=3.0f)
        : _sigma(sigma), _transverseScale(sigma/ell), spacing(ell*spacingInEll)
    {
        const float cells = std::ceil(radiusInEll/spacingInEll);
        if (!std::isfinite(sigma) || sigma < 0 || !std::isfinite(ell) || ell <= 0 ||
            !std::isfinite(spacing) || spacing <= 0 || !(cells >= 2 && cells <= 32768))
            throw std::invalid_argument("lattice_gaussian: invalid amplitude, spacing or kernel support");
        _radius = int(cells);
        // sqrt(Delta) * (2 / (pi * ell^2))^(1/4). Keep sigma outside
        // the convolution so the conditioning solve uses dimensionless rows.
        const float amplitude = std::sqrt(spacingInEll)*0.893243841738f;
        auto knot = [&](int offset) -> Knot {
            if (std::abs(offset) == _radius) return {0,0};
            const float x = offset*spacingInEll;
            const float value = amplitude*std::exp(-x*x);
            return {value,-2*x*spacingInEll*value};
        };

        double originNormSq = 0;
        float slopeVariance = 0, powerNorm = 0;
        Cubic controlNorm{};
        std::array<double,3> derivativeNorm{};
        for (int j=1-_radius; j<=_radius; ++j) {
            // For segment i, coefficient i+j contributes this same polynomial.
            const Knot a = knot(-j), b = knot(1-j);
            const float delta = b.value-a.value;
            Cubic w{a.value, a.slope, 3*delta-2*a.slope-b.slope,
                    a.slope+b.slope-2*delta};
            _weights.push_back({a.value,a.slope,b.value,b.slope});
            if (j<_radius) {
                _origin.push_back(a);
                originNormSq += double(a.value)*a.value;
                slopeVariance += a.slope*a.slope;
            }
            Cubic controls{a.value,a.value+a.slope/3,b.value-b.slope/3,b.value};
            derivativeNorm[0]+=std::abs(a.slope);
            derivativeNorm[1]+=std::abs(3.*delta-a.slope-b.slope);
            derivativeNorm[2]+=std::abs(b.slope);
            for (int k=0; k<4; ++k) {
                controlNorm[k] += std::abs(controls[k]);
                powerNorm += std::abs(w[k]);
            }
        }
        _originStddev = sigma*float(std::sqrt(originNormSq));
        _originWeightNormSq = originNormSq;
        _invValueVariance = float(1/originNormSq);
        _invSlopeVariance = 1/slopeVariance;
        _originSlopeVariance = sigma*sigma*slopeVariance/(spacing*spacing);
        if (!std::isfinite(_invValueVariance) || !std::isfinite(_invSlopeVariance))
            throw std::invalid_argument("lattice_gaussian: kernel cannot resolve both origin observations");
        // Convex hull in Bernstein form, padded for float dot products,
        // basis conversion and evaluation of the assembled power polynomial.
        const float roundoff = (4*_weights.size()+32)*std::numeric_limits<float>::epsilon();
        _boundPerCoefficient = sigma*(*std::max_element(controlNorm.begin(),controlNorm.end()) + roundoff*powerNorm);
        _slopeBoundPerCoefficient = float(sigma*(*std::max_element(derivativeNorm.begin(),derivativeNorm.end())
                                  + 6*roundoff*powerNorm)/spacing);
    }

    // Renewal+ observes only the value and axial slope. The two independent
    // transverse components each have variance K_lattice(t,t)/ell^2.
    double transverseStddev(double u) const {
        const double v = 1-u;
        const double h00 = (1+2*u)*v*v, h10 = u*v*v;
        const double h01 = (1+2*v)*u*u, h11 = -v*u*u;
        double variance = 0;
        for (const auto &w : _weights) {
            const double weight = h00*w[0] + h10*w[1] + h01*w[2] + h11*w[3];
            variance += weight*weight;
        }
        return _transverseScale*std::sqrt(variance);
    }

    struct TransverseCondition {
        double meanScale;
        double stddev;
    };

    // Each transverse residual has covariance K_lattice(t,s)/ell^2.
    // Condition it on its observed residual at the birth knot (cell 0, u=0).
    TransverseCondition conditionedTransverse(int cell, double u) const {
        if (_sigma == 0) return {0,0};
        const int originCount = int(_origin.size()), width = int(_weights.size());
        if (cell >= originCount || cell <= -width) return {0,transverseStddev(u)};

        const double v = 1-u;
        const double h00 = (1+2*u)*v*v, h10 = u*v*v;
        const double h01 = (1+2*v)*u*u, h11 = -v*u*u;
        // Both rows use the same source indices. The hit row starts 'cell'
        // indices later than the birth row, even when a flight was subdivided.
        double cross = 0;
        for (int k=std::max(0,-cell); k<std::min(width,originCount-cell); ++k) {
            const auto &w = _weights[k];
            const double weight = h00*w[0] + h10*w[1] + h01*w[2] + h11*w[3];
            cross += weight*_origin[cell+k].value;
        }
        const double gain = cross/_originWeightNormSq;

        // Take the norm of the perpendicular row directly. Subtracting the
        // two marginal variances would lose the small variance near birth.
        double variance = 0;
        for (int j=std::min(0,cell); j<std::max(originCount,cell+width); ++j) {
            const double birth = j>=0 && j<originCount ? _origin[j].value : 0.0;
            const int k = j-cell;
            double residual = -gain*birth;
            if (k>=0 && k<width) {
                const auto &w = _weights[k];
                // w(0)-gain*birth is exactly zero at birth. Keep the small
                // Hermite increment separate so it survives this subtraction.
                residual = (w[0]-gain*birth) + h10*w[1]
                         + h01*(double(w[2])-w[0]) + h11*w[3];
            }
            variance += residual*residual;
        }
        return {gain,_transverseScale*std::sqrt(variance)};
    }
};

// Consecutive knots touch overlapping intervals of coefficient indices. Keep
// the active interval in a circular buffer. An eviction or an octree jump
// changes only which normals are recomputed, never the (seed,index) mapping.
class LatticeGaussianSamples {
    std::uint64_t _key;
    static constexpr unsigned InlineSize = 128;
    mutable std::array<float,InlineSize> _local{};
    mutable std::vector<float> _large;
    mutable std::uint64_t _begin=0;
    mutable std::size_t _count=0;

    static std::uint64_t mix(std::uint64_t x) {
        // SplitMix64 finalizer. The two halves supply radius and angle.
        x = (x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x = (x^(x>>27))*0x94d049bb133111ebULL;
        return x^(x>>31);
    }

protected:
    // A flight can be copied when a transparent path branches. Do not keep
    // pointers into its own inline storage across calls.
    template<class T,std::size_t N>
    class Buffer {
        std::array<T,N> _small{};
        std::vector<T> _large;
        std::size_t _size=0;
    public:
        T *reset(std::size_t n) {
            if (n>N) _large.resize(n);
            _size=n;
            return n<=N ? _small.data() : _large.data();
        }
        std::size_t size() const { return _size; }
        const T &operator[](std::size_t i) const {
            return _size<=N ? _small[i] : _large[i];
        }
    };

    void reserveWindow(std::size_t n) const {
        if (n<=InlineSize || n<=_large.size()) return;
        // Very wide procedural kernels can exceed any useful cache budget.
        // A bounded window remains correct even if taps must be regenerated.
        constexpr std::size_t maxSize=65536;
        if (_large.size()==maxSize) return;
        std::size_t size=InlineSize;
        while (size<n && size<maxSize) size*=2;
        std::vector<float> next(size);
        const float *data=_large.empty() ? _local.data() : _large.data();
        const std::size_t mask=(_large.empty() ? InlineSize : _large.size())-1;
        for (std::size_t i=0;i<_count;++i)
            next[(_begin+i)&(size-1)]=data[(_begin+i)&mask];
        _large.swap(next);
    }

    // U >= 2^-32 in Box-Muller, so sqrt(-2 log(U)) <= 6.661.
    static constexpr float PriorCoefficientBound = 6.67f;
    FORCE_INLINE float prior(std::int64_t index) const {
        const std::uint64_t i=std::uint64_t(index);
        const std::size_t mask=(_large.empty() ? InlineSize : _large.size())-1;
        float &value=(_large.empty() ? _local.data() : _large.data())[i&mask];
        const std::uint64_t offset=i-_begin;
        if (offset<_count) return value;
        // The nonstationary stencil walks away from the peak on both sides.
        // Extend at either end, discarding just the opposite tap if full.
        if (offset==_count) {
            if (_count==mask+1) ++_begin;
            else ++_count;
        } else if (i+1==_begin) {
            _begin=i;
            if (_count<mask+1) ++_count;
        } else {
            _begin=i;
            _count=1;
        }
        const std::uint64_t hash = mix(i+_key);
        constexpr float unit = 1.0f/4294967296.0f;
        const float u = (float(std::uint32_t(hash))+1)*unit;
        const float angle = float(hash>>32)*(6.28318530718f*unit);
        value = std::sqrt(-2*std::log(u))*std::cos(angle);
        return value;
    }
    explicit LatticeGaussianSamples(std::uint32_t seed)
        : _key(mix(std::uint64_t(seed)+0x9e3779b97f4a7c15ULL)) {}
};

class LatticeGaussianRay : private LatticeGaussianSamples {
    const LatticeGaussianKernel &_kernel;
    Buffer<float,16> _conditioned;
    double _correctionNormSq=0;
    float _maxCoefficient = PriorCoefficientBound;
    static constexpr std::int64_t NoKnot = std::numeric_limits<std::int64_t>::min();
    mutable std::int64_t _cachedKnot = NoKnot;
    mutable LatticeGaussianKernel::Knot _cachedJet{};

    float coefficient(std::int64_t offset) const {
        // Offsets are relative to the first coefficient affected by condition().
        return std::uint64_t(offset)<_conditioned.size() ?
            _conditioned[std::size_t(offset)] : prior(offset+1-_kernel._radius);
    }

    LatticeGaussianKernel::Knot convolveKnot(std::int64_t index) const {
        LatticeGaussianKernel::Knot result{};
        // Every lattice knot has the same stencil as the origin.
        const auto &knots = _kernel._origin;
        for (std::size_t k=0; k<knots.size(); ++k) {
            const float z = coefficient(index+std::int64_t(k));
            result.value += knots[k].value*z;
            result.slope += knots[k].slope*z;
        }
        return result;
    }
public:
    LatticeGaussianRay(const LatticeGaussianKernel &kernel, std::uint32_t seed)
        : LatticeGaussianSamples(seed), _kernel(kernel) {
        reserveWindow(_kernel._weights.size());
    }

    // Both observations are residuals after subtracting the mean. At the
    // birth knot the value row is even and the derivative row is odd. Thus
    // AA^T is diagonal for this very spline, including the compact cutoff.
    void condition(float valueNoise, float directionalDerivativeNoise, bool includeDerivative=true) {
        _cachedKnot = NoKnot;
        if (_kernel._sigma == 0) return;
        const auto &rows = _kernel._origin;
        float *conditioned=_conditioned.reset(rows.size());
        float value = 0, slope = 0;
        for (std::size_t k=0; k<rows.size(); ++k) {
            const float z = prior(std::int64_t(k)+1-_kernel._radius);
            conditioned[k] = z;
            value += rows[k].value*z;
            slope += rows[k].slope*z;
        }
        const float valueScale = (valueNoise/_kernel._sigma-value)*_kernel._invValueVariance;
        const float slopeScale = includeDerivative ?
            (directionalDerivativeNoise*_kernel.spacing/_kernel._sigma-slope)*_kernel._invSlopeVariance : 0;
        _maxCoefficient = PriorCoefficientBound;
        _correctionNormSq=0;
        for (std::size_t k=0; k<rows.size(); ++k) {
            const double before=conditioned[k];
            conditioned[k] += rows[k].value*valueScale + rows[k].slope*slopeScale;
            const double delta=conditioned[k]-before;
            _correctionNormSq+=delta*delta;
            _maxCoefficient = std::max(_maxCoefficient,std::abs(conditioned[k]));
        }
    }

    double correctionNorm() const { return std::sqrt(_correctionNormSq); }
    // The last affected source is radius-1. Its right support edge is
    // 2*radius-1, so this pads the last affected piece by another interval.
    double correctionEnd() const {
        return _conditioned.size() ? 2.*_kernel._radius*_kernel.spacing : 0.;
    }

    float absoluteBound() const { return _maxCoefficient*_kernel._boundPerCoefficient; }
    float absoluteSlopeBound() const { return _maxCoefficient*_kernel._slopeBoundPerCoefficient; }

    // Value and slope per lattice interval, with the same float scaling as segment().
    std::array<double,2> knot(int index) const {
        if (_kernel._sigma == 0) return {};
        if (_cachedKnot != index) {
            _cachedJet = convolveKnot(index);
            _cachedKnot = index;
        }
        return {_cachedJet.value*_kernel._sigma,_cachedJet.slope*_kernel._sigma};
    }

    // For t in [cell*spacing,(cell+1)*spacing], evaluate in u=t/spacing-cell.
    std::array<double,4> segment(int cell) const {
        if (_kernel._sigma == 0) return {};
        const auto nextKnot = std::int64_t(cell)+1;
        std::array<float,4> endpoints{};
        if (_cachedKnot == cell) {
            endpoints[0] = _cachedJet.value;
            endpoints[1] = _cachedJet.slope;
            const auto right = convolveKnot(nextKnot);
            endpoints[2] = right.value;
            endpoints[3] = right.slope;
        } else {
            const auto &weights = _kernel._weights;
            for (std::size_t k=0; k<weights.size(); ++k) {
                const float z = coefficient(std::int64_t(cell)+std::int64_t(k));
                for (int d=0; d<4; ++d) endpoints[d] += weights[k][d]*z;
            }
        }
        _cachedKnot = nextKnot;
        _cachedJet = {endpoints[2],endpoints[3]};
        // Adjacent cells sum their shared knot in the same order. Convert to
        // powers once, after the dot products, to preserve C1 knot agreement.
        for (float &v : endpoints) v *= _kernel._sigma;
        const double a=endpoints[0], b=endpoints[2], da=endpoints[1], db=endpoints[3];
        return {a,da,3*(b-a)-2*da-db,da+db-2*(b-a)};
    }
};

}

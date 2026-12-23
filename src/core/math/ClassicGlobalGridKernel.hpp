#pragma once

#if OPENVDB_AVAILABLE
#include "ClassicGlobalMath.hpp"
#include "ClassicGlobalNonstationary.hpp"
#include "media/GpisGridParameters.hpp"

namespace Tungsten { namespace ClassicGlobal {

// The input fields are the same trilinear sigma and ell as in the lattice.
// Extinction and conditional normal statistics are evaluated at query points.
class GridKernel {
    using V=Eigen::Vector3d;
    using Cell=std::array<int,3>;
    using Sample=GpisGridParameters::Sample;
    GpisGridParameters _grid;
    double _floor;
    bool _freezeKernelGradient;

    Sample parameters(const Vec3d &p,const Cell *owner=nullptr) const {
        const auto &m=_grid.mean;
        const V q=m.worldToIndex*V(p.x(),p.y(),p.z())+m.translation;
        if (!q.allFinite()) throw std::runtime_error("classic_global: nonfinite parameter query");
        V fraction,mask;
        Cell cell;
        for (int k=0;k<3;++k) {
            const double lo=m.data.clampMin[k],hi=m.data.clampMax[k];
            const double x=std::clamp(q[k],lo,hi);
            // A candidate rounded onto a face uses the same one-sided
            // gradient as the DDA segment for which the bound was built.
            cell[k]=owner ? (*owner)[k] : int(std::floor(x));
            fraction[k]=std::clamp(x-cell[k],0.,1.);
            mask[k]=q[k]>=lo && q[k]<=hi ? 1. : 0.;
        }
        auto sample=_grid.sample(cell,fraction,mask);
        if (sample.sigma<=_floor) {
            sample.sigma=_floor;
            sample.sigmaGradient.setZero();
        }
        return sample;
    }

    PointStatistics conditional(const Sample &a,double mean,const V &gradient) const {
        if (a.sigma==0.) {
            if (mean>0.) return {0.,std::numeric_limits<double>::infinity(),V::Zero(),Eigen::Matrix3d::Identity()};
            throw std::runtime_error("classic_global: zero sigma at nonpositive mean, set grid_sigma_floor");
        }
        PointStatistics s;
        s.sigma=a.sigma;
        s.normalizedMean=mean/a.sigma;
        if (_freezeKernelGradient) {
            s.gradientMean=gradient/a.sigma;
            s.gradientCovariance=Eigen::Matrix3d::Identity()/(a.ell*a.ell);
        } else {
            s.gradientMean=(gradient-s.normalizedMean*a.sigmaGradient)/a.sigma;
            // Isotropic length repeated on three axes in the process convolution
            // kernel. Each axis contributes 1/2 grad(log ell) grad(log ell)^T.
            s.gradientCovariance=(Eigen::Matrix3d::Identity()+1.5*a.ellGradient*a.ellGradient.transpose())/
                                 (a.ell*a.ell);
        }
        if (!std::isfinite(s.normalizedMean) || !s.gradientMean.allFinite() || !s.gradientCovariance.allFinite())
            throw std::runtime_error("classic_global: nonfinite grid statistics");
        return s;
    }

public:
    GridKernel(const GridNonstationaryCovariance &cov,const GpisSdfGrid &grid,double floor=0.,
               bool freezeKernelGradient=false)
        : _grid(cov,grid),_floor(floor),_freezeKernelGradient(freezeKernelGradient) {
        if (!(_floor>=0.) || !std::isfinite(_floor))
            throw std::invalid_argument("classic_global: grid_sigma_floor must be finite and nonnegative");
    }

    double minimumSigma() const { return std::max(_floor,_grid.minSigma); }
    double maximumSigma() const { return std::max(_floor,_grid.maxSigma); }
    double sigmaInBox(const V &lo,const V &hi) const { return std::max(_floor,_grid.sigmaInBox(lo,hi)); }
    double sigmaInCells(const Vec3i &first,int width) const {
        return std::max(_floor,_grid.sigmaInCells(first,width));
    }
    double sigma(const Vec3d &p) const { return parameters(p).sigma; }
    PointStatistics statistics(const Vec3d &p,double mean,const V &gradient) const {
        return conditional(parameters(p),mean,gradient);
    }
    PointStatistics statistics(const Vec3d &p,double mean,const V &gradient,const Cell &cell) const {
        return conditional(parameters(p,&cell),mean,gradient);
    }

    // Segment entirely in one DDA cell. cutoff=0 retains both tails,
    // cutoff>0 trims the exterior only, cutoff<0 trims both sides.
    double majorant(const Vec3d &center,double radius,double meanLower,double meanUpper,
                    double meanGradientBound,double cutoff,const Cell &cell) const {
        const auto b=_grid.cellBounds(cell);
        const double band=std::abs(cutoff);
        const double ds=_floor>=b.maxSigma ? 0. : b.maxSigmaGradient;
        const double de=b.maxEllGradient;
        const auto mid=parameters(center,&cell);
        // Intersect the corner extrema with the midpoint Lipschitz intervals.
        const double sigmaPad=1.e-10*std::max(_floor,b.maxSigma);
        const double ellPad=1.e-10*_grid.maxEll;
        double sMin=std::max(_floor,std::max(b.minSigma,mid.sigma-ds*radius)-sigmaPad);
        const double sMax=std::min(std::max(_floor,b.maxSigma),mid.sigma+ds*radius)+sigmaPad;
        const double eMin=std::max(_grid.minEll,std::max(b.minEll,mid.ell-de*radius)-ellPad);
        if (cutoff!=0. && meanLower>band*sMax) return 0.;
        if (cutoff<0. && meanUpper<-band*sMax) return 0.;
        if (sMax==0. && meanLower>0.) return 0.;
        if (cutoff<0. && meanUpper<0.) sMin=std::max(sMin,-meanUpper/band);
        if (cutoff!=0. && meanLower>0.) sMin=std::max(sMin,meanLower/band);

        const double sd=std::sqrt(1.+1.5*de*de)/eMin;
        constexpr double margin=1.+1.e-5;
        // For a strictly positive mean, zero-amplitude vertices are vacuum.
        // Write u=m/sigma. Then |grad u| <= (G*u + D*u^2)/m_min.
        // Bound each u^k phi(u) by its maximum at max(u_min,sqrt(k))
        // and bound 1/Phi(u) by 1/Phi(u_min). This avoids dividing by
        // tiny sigma in the positive tail even without a band cutoff.
        double limit=std::numeric_limits<double>::infinity();
        if (meanLower>0.) {
            const double t=meanLower/sMax;
            if (t>=40.) return 0.; // normalPdf in density() underflows to zero
            const double h=density(t,1.);
            const double peak1=t>=1. ? t : std::exp(.5*(t*t-1.));
            const double peak2=t*t>=2. ? t*t : 2.*std::exp(.5*(t*t-2.));
            constexpr double invSqrtTwoPi=.39894228040143268;
            limit=h*((meanGradientBound*peak1+ds*peak2)/meanLower+sd*invSqrtTwoPi);
        }
        // A zero minimum with potentially nonpositive mean needs subdivision
        // or a user-provided floor. Never silently discard a deterministic wall.
        if (!(sMin>0.)) return margin*limit;
        double uMin=meanLower/(meanLower>=0. ? sMax : sMin);
        double uMax=meanUpper/(meanUpper>=0. ? sMin : sMax);
        if (cutoff<0.) uMin=std::max(uMin,-band);
        if (cutoff!=0.) uMax=std::min(uMax,band);
        const double slope=(meanGradientBound+std::max(std::abs(uMin),std::abs(uMax))*ds)/sMin;
        return margin*std::min(limit,density(uMin,1.)*negativePartMean(-slope,sd));
    }
};
}}
#endif

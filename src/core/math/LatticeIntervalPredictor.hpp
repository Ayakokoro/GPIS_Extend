#pragma once

#include "NonstationaryLatticeGaussianNoise.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace Tungsten {

// Rejection only. A failed test must descend to the original fine cubics.
// The caller supplies whole intervals within one mean polynomial, with
// constant ell, outside the support of the birth correction.
class LatticeIntervalPredictor {
    using Jet = std::array<double,2>; // value, spacing * directional derivative
    using Row = std::array<double,4>;
    using Stencil = std::vector<Jet>;

    struct Prediction {
        Row value{}, slope{};
        double margin = 0;
    };
    Prediction _mid2, _mid4, _quarter4;
    bool _two = false, _four = false;
    double _fixedScale = 0;

    static double dot(const Row &a, const Row &b) {
        return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
    }

    // Each knot uses a translation of the actual finite convolution rows.
    // A contains the two observed endpoint jets. Orthogonalize its four rows
    // once per span, keeping the row operations T, so Q = T A. For a hidden
    // jet B, the linear conditional mean given A z is B Q^T T (A z).
    static bool fit(const Stencil &s, unsigned count, const Jet &roundoff,
                    Prediction &mid, Prediction *quarter) {
        auto tap = [&](std::size_t i, unsigned shift) -> Jet {
            return i>=shift && i-shift<s.size() ? s[i-shift] : Jet{};
        };
        auto column = [&](std::size_t i) -> Row {
            const Jet a=tap(i,0), b=tap(i,count);
            return {a[0],a[1],b[0],b[1]};
        };
        std::vector<Row> q(s.size()+count);
        for (std::size_t i=0; i<q.size(); ++i) q[i]=column(i);
        std::array<Row,4> transform{};
        for (unsigned i=0; i<4; ++i) {
            transform[i][i]=1;
            for (unsigned j=0; j<i; ++j) {
                double proj=0;
                for (const auto &v : q) proj+=v[i]*v[j];
                for (auto &v : q) v[i]-=proj*v[j];
                for (unsigned k=0; k<4; ++k) transform[i][k]-=proj*transform[j][k];
            }
            double norm2=0;
            for (const auto &v : q) norm2+=v[i]*v[i];
            if (!(norm2>1.e-18) || !std::isfinite(norm2)) return false;
            const double inv=1/std::sqrt(norm2);
            for (auto &v : q) v[i]*=inv;
            for (auto &v : transform[i]) v*=inv;
        }

        auto project = [&](unsigned offset, Prediction &p) {
            p={};
            for (unsigned j=0; j<4; ++j) {
                Jet inner{};
                for (std::size_t i=0; i<q.size(); ++i) {
                    const auto b=tap(i,offset);
                    inner[0]+=b[0]*q[i][j];
                    inner[1]+=b[1]*q[i][j];
                }
                for (unsigned k=0; k<4; ++k) {
                    p.value[k]+=inner[0]*transform[j][k];
                    p.slope[k]+=inner[1]*transform[j][k];
                }
            }
            // Test the value and both adjacent fine Bezier handles. For
            // two steps use the finite Box-Muller coefficient bound from
            // LatticeGaussianSamples. Four steps use a statistical margin
            // for each control, not a guarantee on a ray's first crossing.
            for (double c : {-1./3.,0.,1./3.}) {
                Row w;
                double pad=roundoff[0]+std::abs(c)*roundoff[1];
                for (unsigned j=0; j<4; ++j) {
                    w[j]=p.value[j]+c*p.slope[j];
                    pad+=std::abs(w[j])*roundoff[j%2];
                }
                double sum=0;
                for (std::size_t i=0; i<q.size(); ++i) {
                    const Jet b=tap(i,offset);
                    const double r=b[0]+c*b[1]-dot(w,column(i));
                    sum+=count==2 ? std::abs(r) : r*r;
                }
                const double e=pad+(count==2 ? 6.67*sum : 4.25*std::sqrt(sum));
                if (!std::isfinite(e)) return false;
                p.margin=std::max(p.margin,e);
            }
            return true;
        };
        return project(count/2,mid) && (!quarter || project(1,*quarter));
    }

    void build(const Stencil &s, double eps, Jet shiftError={}) {
        // Roundoff from both the observations and the hidden dot products.
        const double gamma=(2.*s.size()+8)*eps;
        Jet pad{};
        for (const auto &w : s)
            for (unsigned i=0; i<2; ++i) pad[i]+=std::abs(w[i]);
        for (unsigned i=0; i<2; ++i)
            pad[i]=6.67*(gamma*pad[i]+s.size()*shiftError[i])/(1-gamma);
        _two=fit(s,2,pad,_mid2,nullptr);
        _four=_two && fit(s,4,pad,_mid4,&_quarter4);
    }

    template<class Test>
    bool checkInterior(int count, const Jet &left, const Jet &right, Test test) const {
        const Row z{left[0],left[1],right[0],right[1]};
        if (count==2) return test(1,dot(_mid2.value,z),dot(_mid2.slope,z),_mid2.margin);
        if (!test(2,dot(_mid4.value,z),dot(_mid4.slope,z),_mid4.margin) ||
            !test(1,dot(_quarter4.value,z),dot(_quarter4.slope,z),_quarter4.margin)) return false;
        // The 3/4 knot follows from the 1/4 predictor under ray reversal.
        const Row reverse{right[0],-right[1],left[0],-left[1]};
        return test(3,dot(_quarter4.value,reverse),-dot(_quarter4.slope,reverse),_quarter4.margin);
    }

public:
    LatticeIntervalPredictor() = default;

    void prepare(const LatticeGaussianKernel &k) {
        *this=LatticeIntervalPredictor{};
        // forEachWeight already includes sigma. Normalize by the discrete
        // knot SD for the solve, and put this same factor back on the margin.
        _fixedScale=k.originStddev();
        if (!(_fixedScale>0) || !std::isfinite(_fixedScale)) return;
        Stencil s;
        s.reserve(32);
        k.forEachWeight(0,0.,[&](std::int64_t, double b, double d) {
            s.push_back({b/_fixedScale,d*k.spacing/_fixedScale});
        });
        build(s,std::numeric_limits<float>::epsilon());
    }

    void prepare(const NonstationaryLatticeGaussianKernel &k, double ell) {
        *this=LatticeIntervalPredictor{};
        if (!(ell>0) || !std::isfinite(ell)) return;
        const double h=k.spacing/ell;
        const double radius=std::ceil(k.radiusInEll/h);
        if (!(radius>=2 && radius<=32768)) return;
        const int reach=int(radius);
        Stencil s(2*reach+1);
        k.forEachKnot(0.,{1.,ell,0.,0.},[&](std::int64_t j,double b,double d,double,double) {
            s[std::size_t(j+reach)]={b,d*k.spacing};
        });
        // A rounded knot t divided by spacing can differ from its integer
        // index by up to 1e-6 for the supported int32 indices. Bound the
        // shift of the tapered Gaussian and of its derivative using the
        // maxima of the taper derivatives, 1.5/a and 6/a^2.
        const double a=std::min(.5,.5*k.radiusInEll);
        const double g=1.e-6*h*.894*std::sqrt(h);
        build(s,std::numeric_limits<double>::epsilon(),
              {g*(1+1.5/a),g*h*(2+3/a+6/(a*a))});
    }

    bool enabled() const { return _two; }

    // mean is in powers of u normalized to the entire candidate span.
    // Both noise jets are in field units, with slopes scaled by ONE spacing.
    // sign specifies the required side, +1 outside or -1 inside.
    bool empty(int count, const Row &mean, const Jet &left, const Jet &right,
               double sign, double sigma) const {
        if (!(count==2 ? _two : count==4 && _four) || !(sigma>0) ||
            !std::isfinite(sigma) || std::abs(sign)!=1.) return false;
        const double step=count==2 ? .5 : .25;
        const double scale=_fixedScale>0 ? _fixedScale : sigma;
        const double a=mean[0], b=mean[1], c=mean[2], d=mean[3];
        const double pad=8.e-6*(std::abs(a)+std::abs(b)+std::abs(c)+std::abs(d)+
                std::abs(left[0])+std::abs(left[1])+std::abs(right[0])+std::abs(right[1]));
        // Endpoint control handles point into the candidate span.
        const double l=sign*(a+left[0]), r=sign*(a+b+c+d+right[0]);
        if (!(l>pad && l+sign*(step*b+left[1])/3>pad &&
              r>pad && r-sign*(step*(b+2*c+3*d)+right[1])/3>pad)) return false;
        return checkInterior(count,left,right,[&](int i,double w,double dw,double error) {
            const double u=i*step;
            const double v=a+u*(b+u*(c+u*d))+w;
            const double slope=step*(b+u*(2*c+3*d*u))+dw;
            return sign*v>std::abs(slope)/3+scale*error+pad;
        });
    }

    // The nonstationary stencil is prepared at unit amplitude. Its input
    // jets are (W, spacing*W'), with constant ell and no amplitude factors.
    // amplitudeJet(i) supplies (sigma, spacing*sigma') at knot i.
    template<class AmplitudeJet>
    bool emptyVarying(int count, const Row &mean, const Jet &unitLeft, const Jet &unitRight,
                      double sign, AmplitudeJet &&amplitudeJet) const {
        if (!(count==2 ? _two : count==4 && _four) || _fixedScale>0 || std::abs(sign)!=1.)
            return false;
        const double step=count==2 ? .5 : .25;
        const double a=mean[0], b=mean[1], c=mean[2], d=mean[3];
        const double meanSize=std::abs(a)+std::abs(b)+std::abs(c)+std::abs(d);
        const double unitSize=std::abs(unitLeft[0])+std::abs(unitLeft[1])+
                              std::abs(unitRight[0])+std::abs(unitRight[1]);
        const auto clear=[&](int i,double w,double dw,double error) {
            const Jet s=amplitudeJet(i);
            if (!(s[0]>0) || !std::isfinite(s[0]) || !std::isfinite(s[1])) return false;
            const double u=i*step;
            const double value=a+u*(b+u*(c+u*d))+s[0]*w;
            const double slope=step*(b+u*(2*c+3*d*u))+s[0]*dw+s[1]*w;
            if (!std::isfinite(value) || !std::isfinite(slope)) return false;
            // Only the inward handle is needed at an observed endpoint.
            const double loss=i==0 ? std::max(0.,-sign*slope) :
                i==count ? std::max(0.,sign*slope) : std::abs(slope);
            // error bounds both W and W +/- dW/3. The noise part of a
            // handle is sigma*(W +/- dW/3) +/- dSigma*W/3.
            const double scale=s[0]+std::abs(s[1])/3;
            const double pad=8.e-6*(meanSize+scale*(unitSize+std::abs(w)+std::abs(dw)));
            return sign*value>loss/3+scale*error+pad;
        };
        return clear(0,unitLeft[0],unitLeft[1],0.) &&
               clear(count,unitRight[0],unitRight[1],0.) &&
               checkInterior(count,unitLeft,unitRight,clear);
    }
};
}

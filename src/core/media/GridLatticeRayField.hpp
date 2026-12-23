#pragma once

#if OPENVDB_AVAILABLE
#include "GpisGridParameters.hpp"
#include "GpisSdfCubicRay.hpp"
#include "TwoLevelLatticeRayField.hpp"

namespace Tungsten {

class GridLatticeModel : public GpisGridParameters {
public:
    NonstationaryLatticeGaussianKernel kernel;

    GridLatticeModel(const GridNonstationaryCovariance &cov,const GpisSdfGrid &grid,
                     float spacingInEll,float radiusInEll)
    : GpisGridParameters(cov,grid),
      kernel(minEll,maxEll,maxSigma,maxSigmaGradient,maxEllGradient,spacingInEll,radiusInEll) {
        kernel.cachePlateaus(minEll,maxEll);
    }
};

class GridLatticeRayField {
    using V=Eigen::Vector3d;
    const GridLatticeModel &_model;
    GpisSdfCubicRay _cells;
    V _q, _v, _direction;
    using Jet=std::array<double,2>;
    mutable double _nextTime=std::numeric_limits<double>::quiet_NaN();
    mutable Jet _nextJet{};
    struct Sample {
        LatticeNoiseParameters p;
        V sigmaGradient,ellGradient;
    };

    // A cell owns its outgoing left jet and incoming right jet. The probe
    // only determines which side supplies the gradient. Both jets evaluate
    // at the same t, including a face coincident with a lattice knot.
    Sample sample(double t,int side) const {
        const double probe=side<0 ? std::nextafter(t,-std::numeric_limits<double>::infinity()) : t;
        const auto cell=_cells.cellIndices(probe);
        const auto &g=_model.mean;
        V f, mask;
        for (int k=0;k<3;++k) {
            const double lo=g.data.clampMin[k],hi=g.data.clampMax[k];
            const double q=_q[k],v=_v[k];
            double pos=std::clamp(q+t*v,lo,hi);
            if (v!=0.) {
                const double enter=((v>0 ? lo : hi)-q)/v;
                const double exit=((v>0 ? hi : lo)-q)/v;
                mask[k]=double(probe>=enter && probe<exit);
                if (t==enter) pos=v>0 ? lo : hi;
                else if (t==exit) pos=v>0 ? hi : lo;
                else if (t==(cell[k]-q)/v) pos=cell[k];
                else if (t==(cell[k]+1.-q)/v) pos=cell[k]+1.;
            } else mask[k]=double(q>=lo && q<=hi);
            f[k]=std::clamp(pos-cell[k],0.,1.);
        }
        const auto p=_model.sample(cell,f,mask);
        return {{p.sigma,p.ell,p.sigmaGradient.dot(_direction),p.ellGradient.dot(_direction)},
                p.sigmaGradient,p.ellGradient};
    }

    // Return the incoming endpoint and cache the outgoing one. A parameter
    // face changes the one-sided gradients but shares the coefficient row at
    // this t. Evaluate its three partial derivatives once per coefficient,
    // combining them in the same order as the ordinary convolution for each
    // side. This also works at zero amplitude with a nonzero outgoing slope.
    Jet endpoint(const LatticeNoisePiece &piece) const {
        const double t=piece.end;
        const bool face=_cells.cellEnd(piece.start)==t;
        const auto in=at(t,-1);
        _nextTime=std::numeric_limits<double>::quiet_NaN();
        if (face) {
            const auto out=at(t,1);
            // Never reuse a stencil on a numerical tie with different
            // parameter values. The next piece will evaluate its own row.
            if (in.sigma!=out.sigma || in.ell!=out.ell)
                return realization.knot(t,in);
            if (in.sigmaSlope!=out.sigmaSlope || in.ellSlope!=out.ellSlope) {
                const LatticeNoiseParameters fixed{in.sigma,in.ell,0.,0.};
                double value=0.,left=0.,right=0.;
                if (realization.evaluationCounter) ++*realization.evaluationCounter;
                _model.kernel.forEachKnot(t,fixed,[&](std::int64_t j,double b,double axial,
                                                      double ds,double de) {
                    const double z=realization.coefficient(j);
                    value+=b*z;
                    left+=(in.sigmaSlope*ds+in.ellSlope*de+axial)*z;
                    right+=(out.sigmaSlope*ds+out.ellSlope*de+axial)*z;
                });
                _nextJet={value,right};
                _nextTime=t;
                return {value,left};
            }
        }
        _nextJet=realization.knot(t,in);
        _nextTime=t;
        return _nextJet;
    }
public:
    NonstationaryLatticeGaussianRay realization;
    GridLatticeRayField(const GridLatticeModel &model,const V &origin,const V &direction,
                        std::uint32_t seed)
    : _model(model),_cells(model.mean,origin,direction),
      _q(model.mean.worldToIndex*origin+model.mean.translation),
      _v(model.mean.worldToIndex*direction),_direction(direction),realization(model.kernel,seed) {}

    auto parameterSample(double t) const { return sample(t,1); }
    double constantWidth(double t) const {
        return _model.constantWidth(_cells.cellIndices(t));
    }
    LatticeNoiseParameters at(double t,int side) const { return sample(t,side).p; }
    double kernelSpacing() const { return _model.kernel.spacing; }
    double correctionEnd() const {
        return _model.kernel.radiusInEll*(at(0.,1).ell+_model.maxEll)+2*kernelSpacing();
    }
    LatticeNoisePiece piece(double t) const {
        auto p=LatticeNoisePiece::containing(t,kernelSpacing());
        p.start=std::max(p.start,_cells.cellBegin(t));
        p.end=std::min(p.end,_cells.cellEnd(t));
        return p;
    }
    std::array<double,2> jet(int i) const {
        const double t=i*kernelSpacing();
        auto result=realization.knot(t,at(t,1));
        result[1]*=kernelSpacing();
        return result;
    }
    Jet leftJet(const LatticeNoisePiece &p) const {
        if (_nextTime!=p.start) {
            _nextJet=realization.knot(p.start,at(p.start,1));
            _nextTime=p.start;
        }
        return _nextJet;
    }
    std::array<double,4> segment(const LatticeNoisePiece &p) const {
        const Jet a=leftJet(p);
        const Jet b=endpoint(p);
        const double da=p.width()*a[1],db=p.width()*b[1],delta=b[0]-a[0];
        return {a[0],da,3*delta-2*da-db,da+db-2*delta};
    }
    double absoluteBound() const { return realization.absoluteBound(); }
    double boundUntil(double,double limit,double &end) const {
        // Local amplitudes are already in the signed band. Use a global
        // rigorous convolution bound so exact jumps may span many cells.
        end=limit;
        return absoluteBound();
    }
    void condition(double value,std::optional<double> derivative,bool frozen=false) {
        _nextTime=std::numeric_limits<double>::quiet_NaN();
        realization.condition(at(0.,1).forGradient(frozen),value,derivative);
    }
    void transverse(const LatticeNoisePiece &piece,double t,V &mean,double &sd) const {
        const auto s=sample(t,t==piece.end ? -1 : 1);
        double ds=0,de=0,variance=0;
        _model.kernel.forEachKnot(t,s.p,[&](std::int64_t j,double b,double,double dbds,double dbde) {
            const double z=realization.coefficient(j);
            ds+=dbds*z;
            de+=dbde*z;
            const double w=b/s.p.ell;
            variance+=w*w;
        });
        mean+=ds*s.sigmaGradient+de*s.ellGradient;
        sd=std::sqrt(variance);
    }
};
}
#endif

#pragma once

#if OPENVDB_AVAILABLE
#include "GpisSdfGrid.hpp"
#include "GpisSdfCubicRay.hpp"
#include "TwoLevelLatticeRayField.hpp"
#include "thread/ThreadPool.hpp"
#include "thread/ThreadUtils.hpp"
#include <Eigen/LU>

namespace Tungsten {

// Explicit lattice approximation of grid_nonstationary. Bake the native
// amplitude and length multipliers (including the surface/volume threshold)
// at mean-grid vertices. Interpolating the two resulting parameter fields
// smooths a threshold inside a cell. It does not reproduce a discontinuous
// classification of the interpolated variance at every query.
class GridLatticeModel {
    using V=Eigen::Vector3d;
    friend class GridLatticeRayField;
    // Both multipliers returned by GridNonstationaryCovariance come from
    // float arithmetic. Apply the base kernel scales in double precision.
    struct Node { float amplitude, width; };
    std::vector<Node> _nodes;
    int _first[3]{}, _count[3]{};
    std::size_t _stride[3]{};
    double _baseSigma=0., _baseEll=0.;
public:
    const GpisSdfGrid &mean;
    double minSigma=0., maxSigma=0., minEll=0., maxEll=0.;
    double maxSigmaGradient=0., maxEllGradient=0.;
    NonstationaryLatticeGaussianKernel kernel;

    GridLatticeModel(const GridNonstationaryCovariance &cov,const GpisSdfGrid &grid,
                     float spacingInEll,float radiusInEll)
    : mean(grid),kernel(bake(cov,spacingInEll,radiusInEll)) {
        kernel.cachePlateaus(minEll,maxEll);
    }

    struct LocalBounds { double minEll,maxSigma,maxSigmaGradient,maxEllGradient; };
    LocalBounds brickBounds(const Vec3i &first) const {
        V ds=V::Zero(),de=V::Zero();
        double sigma=0.,ell=maxEll;
        const Vec3i end(std::min(first.x()+8,_count[0]-1),
            std::min(first.y()+8,_count[1]-1),std::min(first.z()+8,_count[2]-1));
        for (int z=first.z();z<=end.z();++z) for (int y=first.y();y<=end.y();++y)
            for (int x=first.x();x<=end.x();++x) {
                const auto index=z*_stride[2]+y*_stride[1]+x;
                const auto &v=_nodes[index];
                sigma=std::max(sigma,_baseSigma*v.amplitude);
                ell=std::min(ell,_baseEll*v.width);
                const int coord[]={x,y,z};
                for (int k=0;k<3;++k) if (coord[k]>first[k]) {
                    const auto &u=_nodes[index-_stride[k]];
                    ds[k]=std::max(ds[k],std::abs(double(v.amplitude)-u.amplitude));
                    de[k]=std::max(de[k],std::abs(double(v.width)-u.width));
                }
            }
        return {ell,sigma,gradientLimit(ds,_baseSigma,sigma),gradientLimit(de,_baseEll,maxEll)};
    }

    // Transform the whole world box to an enclosing index-space box. Every
    // trilinear value is bounded by the largest participating vertex.
    double sigmaInBox(const V &lo,const V &hi) const {
        const V center=mean.worldToIndex*(.5*(lo+hi))+mean.translation;
        const V half=mean.worldToIndex.cwiseAbs()*(.5*(hi-lo));
        if (!center.allFinite() || !half.allFinite() || half.minCoeff()<0.) return maxSigma;
        int a[3], b[3];
        for (int k=0;k<3;++k) {
            const double low=mean.data.clampMin[k],high=mean.data.clampMax[k];
            const double pad=1.e-9*(1.+std::abs(center[k])+half[k]);
            a[k]=int(std::floor(std::clamp(center[k]-half[k]-pad,low,high)))-_first[k];
            b[k]=int(std::ceil(std::clamp(center[k]+half[k]+pad,low,high)))-_first[k];
        }
        float m=0;
        for (int z=a[2];z<=b[2];++z) for (int y=a[1];y<=b[1];++y) {
            const auto *row=&_nodes[z*_stride[2]+y*_stride[1]];
            for (int x=a[0];x<=b[0];++x) m=std::max(m,row[x].amplitude);
        }
        return std::min(maxSigma,_baseSigma*m*(1.+1.e-10));
    }

private:
    double gradientLimit(const V &edges,double scale,double maximum) const {
        const V limit=scale*edges+V::Constant(maximum*128*std::numeric_limits<double>::epsilon());
        return (mean.worldToIndex.cwiseAbs().transpose()*limit).norm()*(1.+1.e-10);
    }
    NonstationaryLatticeGaussianKernel bake(const GridNonstationaryCovariance &cov,
                                            double spacing,double radius) {
        const auto *base=dynamic_cast<const SquaredExponentialCovariance *>(cov.stationaryCovariance().get());
        if (!base || !base->isIsotropic() || cov.isNonstationaryAnisotropicKernel())
            throw std::invalid_argument("lattice_cubic_gpis: grid_nonstationary requires isotropic squared_exponential");
        const Vec3d zero(0.);
        _baseSigma=std::sqrt((*base)(Derivative::None,Derivative::None,zero,zero,zero,zero));
        _baseEll=base->lengthScale();
        if (!(_baseSigma>0 && _baseEll>0 && std::isfinite(_baseSigma) && std::isfinite(_baseEll)) ||
            mean.worldToIndex.determinant()==0.)
            throw std::invalid_argument("lattice_cubic_gpis: invalid grid base kernel or singular mean transform");
        const Eigen::Matrix3d indexToWorld=mean.worldToIndex.inverse();
        if (!indexToWorld.allFinite())
            throw std::invalid_argument("lattice_cubic_gpis: nonfinite inverse mean transform");

        // Only the vertices reachable after the original SDF clamp are needed.
        std::size_t size=1;
        for (int k=0;k<3;++k) {
            _first[k]=int(std::floor(mean.data.clampMin[k]));
            _count[k]=int(std::floor(mean.data.clampMax[k]))-_first[k]+2;
            if (_count[k]<2 || _count[k]>mean.data.dimensions[k] ||
                size>_nodes.max_size()/std::size_t(_count[k]))
                throw std::invalid_argument("lattice_cubic_gpis: invalid parameter grid extent");
            _stride[k]=size;
            size*=_count[k];
        }
        _nodes.resize(size);
        const auto workers=ThreadUtils::pool ? std::max(1u,ThreadUtils::pool->threadCount()) : 1u;
        ThreadUtils::parallelFor(0,uint32(_count[2]),std::min(workers,uint32(_count[2])),[&](uint32 z) {
            for (int y=0;y<_count[1];++y) for (int x=0;x<_count[0];++x) {
                const V q(_first[0]+x,_first[1]+y,_first[2]+int(z));
                const V world=indexToWorld*(q-mean.translation);
                const Vec3d p(world.x(),world.y(),world.z());
                // getVariance is the amplitude factor also used by native
                // sparse convolution. Its name does not imply a square root.
                _nodes[z*_stride[2]+y*_stride[1]+x]={
                    float(cov.getVariance(p)),cov.getKernelScale(Vec3f(p))};
            }
        });

        V ds=V::Zero(),de=V::Zero();
        minSigma=minEll=std::numeric_limits<double>::infinity();
        for (int z=0;z<_count[2];++z) for (int y=0;y<_count[1];++y) for (int x=0;x<_count[0];++x) {
            const auto i=z*_stride[2]+y*_stride[1]+x;
            const auto v=_nodes[i];
            if (!(v.amplitude>=0 && v.width>0 && std::isfinite(v.amplitude) && std::isfinite(v.width)))
                throw std::invalid_argument("lattice_cubic_gpis: invalid grid amplitude or length multiplier");
            minSigma=std::min(minSigma,_baseSigma*v.amplitude);
            maxSigma=std::max(maxSigma,_baseSigma*v.amplitude);
            minEll=std::min(minEll,_baseEll*v.width);
            maxEll=std::max(maxEll,_baseEll*v.width);
            const int index[]={x,y,z};
            for (int k=0;k<3;++k) if (index[k]) {
                const auto u=_nodes[i-_stride[k]];
                ds[k]=std::max(ds[k],std::abs(double(u.amplitude)-v.amplitude));
                de[k]=std::max(de[k],std::abs(double(u.width)-v.width));
            }
        }
        // Each partial derivative is bilinear in edge differences. Include
        // the full affine transform, and pad the arithmetic of interpolation.
        maxSigmaGradient=gradientLimit(ds,_baseSigma,maxSigma);
        maxEllGradient=gradientLimit(de,_baseEll,maxEll);
        return {minEll,maxEll,maxSigma,maxSigmaGradient,maxEllGradient,spacing,radius};
    }
};

class GridLatticeRayField {
    using V=Eigen::Vector3d;
    using Pair=Eigen::Vector2d;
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

    static Pair mix(const Pair &a,const Pair &b,double u) {
        if (u==1.) return b;
        return a+u*(b-a);
    }

    // A cell owns its outgoing left jet and incoming right jet. The probe
    // only determines which side supplies the gradient. Both jets evaluate
    // at the same t, including a face coincident with a lattice knot.
    Sample sample(double t,int side) const {
        const double probe=side<0 ? std::nextafter(t,-std::numeric_limits<double>::infinity()) : t;
        const auto cell=_cells.cellIndices(probe);
        const auto &g=_model.mean;
        V f, mask;
        std::size_t first=0;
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
            first+=(cell[k]-_model._first[k])*_model._stride[k];
        }
        Pair x[2][2], dx[2][2];
        for (int z=0;z<2;++z) for (int y=0;y<2;++y) {
            const auto *row=&_model._nodes[first+z*_model._stride[2]+y*_model._stride[1]];
            const Pair a(row[0].amplitude,row[0].width),b(row[1].amplitude,row[1].width);
            x[z][y]=mix(a,b,f.x());
            dx[z][y]=b-a;
        }
        const Pair a=mix(x[0][0],x[0][1],f.y()),b=mix(x[1][0],x[1][1],f.y());
        const Pair raw=mix(a,b,f.z());
        const Pair gx=mix(mix(dx[0][0],dx[0][1],f.y()),mix(dx[1][0],dx[1][1],f.y()),f.z());
        const Pair gy=mix(x[0][1]-x[0][0],x[1][1]-x[1][0],f.z());
        const Pair gz=b-a;
        const auto gradient=[&](int j,double scale)->V {
            return scale*(g.worldToIndex.transpose()*V(gx[j],gy[j],gz[j]).cwiseProduct(mask));
        };
        const V ds=gradient(0,_model._baseSigma),de=gradient(1,_model._baseEll);
        const double sigma=std::clamp(_model._baseSigma*raw[0],_model.minSigma,_model.maxSigma);
        const double ell=std::clamp(_model._baseEll*raw[1],_model.minEll,_model.maxEll);
        return {{sigma,ell,ds.dot(_direction),de.dot(_direction)},ds,de};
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
        const auto cell=_cells.cellIndices(t);
        std::size_t first=0;
        for (int k=0;k<3;++k)
            first+=(cell[k]-_model._first[k])*_model._stride[k];
        const float width=_model._nodes[first].width;
        for (int z=0;z<2;++z) for (int y=0;y<2;++y) {
            const auto *r=&_model._nodes[first+z*_model._stride[2]+y*_model._stride[1]];
            if (r[0].width!=width || r[1].width!=width) return 0.;
        }
        return width*_model._baseEll;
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
    std::array<double,4> segment(const LatticeNoisePiece &p) const {
        const Jet a=_nextTime==p.start ? _nextJet : realization.knot(p.start,at(p.start,1));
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
    void condition(double value,std::optional<double> derivative) {
        _nextTime=std::numeric_limits<double>::quiet_NaN();
        realization.condition(at(0.,1),value,derivative);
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

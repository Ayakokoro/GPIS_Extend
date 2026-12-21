#pragma once

#if OPENVDB_AVAILABLE
#include "GpisSdfGrid.hpp"
#include <array>
#include "thread/ThreadPool.hpp"
#include "thread/ThreadUtils.hpp"
#include <Eigen/LU>

namespace Tungsten {

// Lattice and Classic Global share the same grid_nonstationary field. Bake the
// amplitude and length multipliers (including the surface/volume threshold)
// at mean-grid vertices. Interpolating the two resulting parameter fields
// smooths a threshold inside a cell. It does not reproduce a discontinuous
// classification of the interpolated variance at every query.
class GpisGridParameters {
    using V=Eigen::Vector3d;
    using Pair=Eigen::Vector2d;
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
    explicit GpisGridParameters(const GridNonstationaryCovariance &cov, const GpisSdfGrid &grid)
    : mean(grid) { bake(cov); }

    struct LocalBounds { double minEll,maxSigma,maxSigmaGradient,maxEllGradient,minSigma=0.; };
    LocalBounds brickBounds(const Vec3i &first) const {
        const Vec3i end(std::min(first.x()+8,_count[0]-1),
            std::min(first.y()+8,_count[1]-1),std::min(first.z()+8,_count[2]-1));
        return bounds(first,end);
    }
    LocalBounds cellBounds(const std::array<int,3> &cell) const {
        const Vec3i first(cell[0]-_first[0],cell[1]-_first[1],cell[2]-_first[2]);
        return bounds(first,first+Vec3i(1));
    }

    struct Sample {
        double sigma,ell;
        V sigmaGradient,ellGradient;
    };

    // The caller picks the one-sided cell and clamp derivative at a grid face.
    Sample sample(const std::array<int,3> &cell,const V &f,const V &mask) const {
        const auto first=offset(cell);
        Pair x[2][2], dx[2][2];
        for (int z=0;z<2;++z) for (int y=0;y<2;++y) {
            const auto *row=&_nodes[first+z*_stride[2]+y*_stride[1]];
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
            return scale*(mean.worldToIndex.transpose()*V(gx[j],gy[j],gz[j]).cwiseProduct(mask));
        };
        const V ds=gradient(0,_baseSigma),de=gradient(1,_baseEll);
        const double sigma=std::clamp(_baseSigma*raw[0],minSigma,maxSigma);
        const double ell=std::clamp(_baseEll*raw[1],minEll,maxEll);
        return {sigma,ell,ds,de};
    }
    double constantWidth(const std::array<int,3> &cell) const {
        const auto first=offset(cell);
        const float width=_nodes[first].width;
        for (int z=0;z<2;++z) for (int y=0;y<2;++y) {
            const auto *r=&_nodes[first+z*_stride[2]+y*_stride[1]];
            if (r[0].width!=width || r[1].width!=width) return 0.;
        }
        return width*_baseEll;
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
        return vertexSigmaBound(a,b);
    }

    // The SDF and parameter grid share their index transform and clamp.
    // A width-w leaf needs exactly its (w+1)^3 vertices, even on a rotated
    // grid. A world AABB round trip would also include adjacent cells.
    double sigmaInCells(const Vec3i &first,int width) const {
        int a[3], b[3];
        for (int k=0;k<3;++k) {
            a[k]=std::clamp(first[k]-_first[k],0,_count[k]-1);
            b[k]=std::clamp(first[k]-_first[k]+width,0,_count[k]-1);
        }
        return vertexSigmaBound(a,b);
    }

private:
    double vertexSigmaBound(const int a[3],const int b[3]) const {
        float m=0;
        for (int z=a[2];z<=b[2];++z) for (int y=a[1];y<=b[1];++y) {
            const auto *row=&_nodes[z*_stride[2]+y*_stride[1]];
            for (int x=a[0];x<=b[0];++x) m=std::max(m,row[x].amplitude);
        }
        return std::min(maxSigma,_baseSigma*m*(1.+1.e-10));
    }

    std::size_t offset(const std::array<int,3> &cell) const {
        std::size_t first=0;
        for (int k=0;k<3;++k)
            first+=(cell[k]-_first[k])*_stride[k];
        return first;
    }
    static Pair mix(const Pair &a,const Pair &b,double u) {
        if (u==1.) return b;
        return a+u*(b-a);
    }

    LocalBounds bounds(const Vec3i &first,const Vec3i &end) const {
        V ds=V::Zero(),de=V::Zero();
        double sigma=0.,ell=maxEll,lower=maxSigma;
        for (int z=first.z();z<=end.z();++z) for (int y=first.y();y<=end.y();++y)
            for (int x=first.x();x<=end.x();++x) {
                const auto index=z*_stride[2]+y*_stride[1]+x;
                const auto &v=_nodes[index];
                sigma=std::max(sigma,_baseSigma*v.amplitude);
                lower=std::min(lower,_baseSigma*v.amplitude);
                ell=std::min(ell,_baseEll*v.width);
                const int coord[]={x,y,z};
                for (int k=0;k<3;++k) if (coord[k]>first[k]) {
                    const auto &u=_nodes[index-_stride[k]];
                    ds[k]=std::max(ds[k],std::abs(double(v.amplitude)-u.amplitude));
                    de[k]=std::max(de[k],std::abs(double(v.width)-u.width));
                }
            }
        return {ell,sigma,gradientLimit(ds,_baseSigma,sigma),gradientLimit(de,_baseEll,maxEll),lower};
    }

    double gradientLimit(const V &edges,double scale,double maximum) const {
        const V limit=scale*edges+V::Constant(maximum*128*std::numeric_limits<double>::epsilon());
        return (mean.worldToIndex.cwiseAbs().transpose()*limit).norm()*(1.+1.e-10);
    }
    void bake(const GridNonstationaryCovariance &cov) {
        const auto *base=dynamic_cast<const SquaredExponentialCovariance *>(cov.stationaryCovariance().get());
        if (!base || !base->isIsotropic() || cov.isNonstationaryAnisotropicKernel())
            throw std::invalid_argument("grid_nonstationary: expected isotropic squared_exponential");
        const Vec3d zero(0.);
        _baseSigma=std::sqrt((*base)(Derivative::None,Derivative::None,zero,zero,zero,zero));
        _baseEll=base->lengthScale();
        if (!(_baseSigma>0 && _baseEll>0 && std::isfinite(_baseSigma) && std::isfinite(_baseEll)) ||
            mean.worldToIndex.determinant()==0.)
            throw std::invalid_argument("grid_nonstationary: invalid grid base kernel or singular mean transform");
        const Eigen::Matrix3d indexToWorld=mean.worldToIndex.inverse();
        if (!indexToWorld.allFinite())
            throw std::invalid_argument("grid_nonstationary: nonfinite inverse mean transform");

        // Only the vertices reachable after the original SDF clamp are needed.
        std::size_t size=1;
        for (int k=0;k<3;++k) {
            _first[k]=int(std::floor(mean.data.clampMin[k]));
            _count[k]=int(std::floor(mean.data.clampMax[k]))-_first[k]+2;
            if (_count[k]<2 || _count[k]>mean.data.dimensions[k] ||
                size>_nodes.max_size()/std::size_t(_count[k]))
                throw std::invalid_argument("grid_nonstationary: invalid parameter grid extent");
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
                throw std::invalid_argument("grid_nonstationary: invalid grid amplitude or length multiplier");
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
    }
};
}
#endif

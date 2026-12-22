#pragma once

#if OPENVDB_AVAILABLE
#include "math/Vec.hpp"
#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace Tungsten {
struct GpisSdfGrid;

// The existing 16/8-cell hierarchy is shared with the exact bound test.
// Only active 8^3 bricks need the two signed 4/2/1 subtrees. One 64-bit
// word stores one 4^3 octant, with each 2^3 subtree in a contiguous byte.
struct LatticeBandIndex {
    struct Brick { std::uint64_t mask[2][8]{}; };
    struct Node {
        // -1 mixed; >=0 sparse brick. Other negatives encode the largest
        // homogeneous ancestor as -(width + negativeSide), width >= 8.
        int index=-1;
        float sigma=0;
    };
    int leafSize=1;
    std::vector<Node> nodes;
    std::vector<Brick> bricks;
    using Amplitude=std::function<double(const Eigen::Vector3d &,const Eigen::Vector3d &)>;
    // Bounds are queried during construction only. A sampled parameter grid
    // shares the SDF index space and can use the exact leaf vertices.
    using CellAmplitude=std::function<double(const Vec3i &first,int width)>;
    void build(const GpisSdfGrid &grid, double maxSigma, int leaf,
               const Amplitude &maxInBox=Amplitude(),double bandSigma=3.);
    void buildFromCells(const GpisSdfGrid &grid,double maxSigma,int leaf,
                        const CellAmplitude &maxInCells,double bandSigma);
};

class GpisSdfCubicRay {
    const GpisSdfGrid &_grid;
    Eigen::Vector3d _q, _v;
    struct Block {
        double begin=0,end=0,lower=0,upper=0;
        double decrease[2]{};
        std::size_t index=0;
    };
    std::array<Block,2> _blocks;
    Block &block(double begin,int level);
    // Cache face times and the eight input values across noise knots. A
    // backwards seek or an octree jump only recomputes the affected cell.
    mutable double _cellBegin=0,_cellEnd=0;
    mutable std::array<int,3> _cell{};
    mutable Eigen::Vector3d _step=Eigen::Vector3d::Zero();
    mutable bool _haveCorners=false;
    mutable double _left[2][2]{},_dx[2][2]{};
    void locate(double begin) const;
    double endOfCube(double begin,int width) const;
    double lastFace(double target) const;
public:
    GpisSdfCubicRay(const GpisSdfGrid &grid,const Eigen::Vector3d &origin,
                    const Eigen::Vector3d &direction);

    double skipPositive(double begin,double end,double noiseBound);
    double skipSigned(double begin,double end,double noiseBound,bool negative);
    double orientedMeanFloor(double begin,bool negative,double &stop) {
        auto &b=block(begin,0);
        stop=std::min(stop,b.end);
        return negative ? -b.upper : b.lower;
    }
    double skipBand(double begin,double end,const LatticeBandIndex &index,bool negative);
    // Slopes are nonnegative upper bounds for decreases of the oriented
    // noise: realized within the cached piece, statistical past its end.
    using SlopeFactors=std::array<std::vector<double>,2>;
    // A failed early test may already have restricted the mean to the
    // current segment. The caller supplies its right cut in limit.
    struct MeanPiece {
        double limit=0.,end=0.;
        std::array<double,4> c;
    };
    // Only the outgoing noise at anchor is known. firstKnot is the first
    // original lattice knot strictly beyond the as-yet unbuilt piece.
    double skipBeforeEndpoint(double begin,double limit,bool negative,double anchor,double left,
                              double firstKnot,double spacing,double statisticalSlope,
                              const SlopeFactors *factors=nullptr,MeanPiece *reuse=nullptr);
    double skipAdaptive(double begin,double limit,bool negative,double mean,double field,
                        double realizedSlope,double pieceEnd,double statisticalSlope,
                        const SlopeFactors *factors=nullptr);
    std::array<int,3> cellIndices(double t) const { locate(t); return _cell; }
    double cellBegin(double t) const { locate(t); return _cellBegin; }
    double cellEnd(double begin) const { locate(begin); return _cellEnd; }
    // Restrict the clamped trilinear mean to [begin, min(limit, next face)].
    double polynomial(double begin,double limit,std::array<double,4> &coefficients) const;
};
}
#endif

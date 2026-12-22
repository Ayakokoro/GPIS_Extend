#include "media/GpisSdfCubicRay.hpp"
#include "media/GpisSdfGrid.hpp"
#include <iostream>
#include <limits>

#if OPENVDB_AVAILABLE
using namespace Tungsten;
using V = Eigen::Vector3d;

static void require(bool ok,const char *message)
{
    if (!ok) throw std::runtime_error(message);
}

static void checkRay(const GpisSdfGrid &grid,const V &q,const V &v)
{
    const V o=grid.worldToIndex.inverse()*(q-grid.translation),w=grid.worldToIndex.inverse()*v;
    GpisSdfCubicRay ray(grid,o,w);
    std::vector<double> faces{0,40};
    grid.appendRayBreakpoints(o,w,0,40,faces);
    std::sort(faces.begin(),faces.end());
    faces.erase(std::unique(faces.begin(),faces.end()),faces.end());
    for (double t=0;t<40;) {
        const double limit=std::min(t+0.73,40.0);
        const double expected=std::min(limit,*std::upper_bound(faces.begin(),faces.end(),t));
        std::array<double,4> c;
        const double end=ray.polynomial(t,limit,c);
        require(end==expected && end>t,"ray must clip at the first forward face or clamp");
        require(std::min(limit,ray.cellEnd(t))==end,"cached cell end does not match polynomial interval");
        for (int i=0;i<=12;++i) {
            const double u=i/12.0;
            const double actual=c[0]+u*(c[1]+u*(c[2]+u*c[3]));
            const double reference=grid.evaluateValue(o+(t+u*(end-t))*w);
            require(std::abs(actual-reference)<1e-11*(1+std::abs(reference)),
                "ray cubic differs from pointwise trilinear interpolation");
        }
        t=end;
    }
    for (double t:{0.,14.,2.,20.,14.,0.}) {
        for (double bound:{0.,3.,1000.}) {
            const double end=ray.skipPositive(t,40,bound);
            GpisSdfCubicRay fresh(grid,o,w);
            require(end==fresh.skipPositive(t,40,bound),"cached hierarchy differs after a backwards seek");
            require(end>=t && end<=40,"skip outside query interval");
            if (end>t)
                for (int i=0;i<=128;++i)
                    require(grid.evaluateValue(o+(t+(end-t)*i/128)*w)>bound,
                        "hierarchy skipped a candidate surface");
        }
    }
}

static void checkBand(GpisSdfGrid &grid)
{
    constexpr double sigma=0.5,threshold=3*sigma;
    // Beside the isolated opposite-sign node, add a node exactly at 3 sigma.
    grid.offset=0.25;
    grid.data.values[(8*20+9)*22+18]=-3.25f;
    const Eigen::Matrix3d inverse=grid.worldToIndex.inverse();
    const V start(-25,5,7),forward(1,0,0);
    LatticeBandIndex band;
    for (bool negative:{false,true}) {
        grid.scale=negative ? 0.5 : -0.5;
        grid.initializeMagnitudeBounds();
        grid.buildMacrocells(8,true);
        for (int leaf:{1,2,4,8}) {
            band.build(grid,sigma,leaf);
            const V w=inverse*forward;
            GpisSdfCubicRay along(grid,inverse*(start-grid.translation),w);
            require(along.skipBand(0,40,band,negative)>0,"band failed to skip exterior");
            require(along.skipBand(22.125,40,band,negative)==22.125,"band missed hidden sign change");
            require(along.skipBand(29.25,40,band,negative)==29.25,"band skipped a 3 sigma boundary");
            // The node at local (11,9,8) invalidates progressively smaller
            // ancestors. The neighbouring cubes below are clear at 4, 2, 1.
            require((along.skipBand(24.25,40,band,negative)>24.25)==(leaf<=4),"4-cell leaf mask");
            require((along.skipBand(20.25,40,band,negative)>20.25)==(leaf<=2),"2-cell leaf mask");
            GpisSdfCubicRay adjacent(grid,inverse*(V(-2.75,5,8.25)-grid.translation),w);
            require((adjacent.skipBand(0,40,band,negative)>0)==(leaf==1),"1-cell leaf mask");

            const auto check=[&](const V &q,const V &v) {
                const V o=inverse*(q-grid.translation),d=inverse*v;
                GpisSdfCubicRay ray(grid,o,d);
                // Seek forwards and backwards through clamps, tied faces and
                // the steep slope discontinuities around both isolated nodes.
                for (double t:{0.,14.,2.,20.25,21.,22.,22.125,23.,24.25,29.,30.,39.,10.,0.}) {
                    for (bool up:{false,true}) {
                        GpisSdfCubicRay fresh(grid,o,d);
                        const double jump=ray.skipBand(t,40,band,up);
                        require(jump==fresh.skipBand(t,40,band,up),"stale signed band after seek");
                        const double bound=ray.skipSigned(t,40,threshold,up);
                        if (!up) require(bound==ray.skipPositive(t,40,threshold),"positive skip changed");
                        for (double end:{jump,bound}) {
                            require(end>=t && end<=40,"signed skip outside query interval");
                            if (end>t) for (int i=0;i<=128;++i) {
                                const double mean=grid.evaluateValue(o+(t+(end-t)*i/128)*d);
                                require((up ? -mean : mean)>threshold,"signed skip entered 3 sigma band");
                            }
                        }
                    }
                    std::array<double,4> c;
                    ray.polynomial(t,40,c);
                    require(std::abs(c[0]-grid.evaluateValue(o+t*d))<1.e-10,"stale corners after jump");
                }
            };
            check(start,forward);
            check(V(15,5,7),-forward);
            check(V(-12,-5,-3),V(1,1,1));
            check(V(5.75,12.75,15.75),V(-0.75,-0.25,-0.5));
        }
    }
}

static void checkLocalBand()
{
    GpisSdfGrid grid;
    grid.data.origin=Vec3i(0);
    grid.data.dimensions=Vec3i(25,33,25);
    grid.data.clampMin=Vec3f(0.f);
    grid.data.clampMax=Vec3f(23.75f,31.75f,23.75f);
    grid.worldToIndex.setIdentity();
    grid.worldToIndex(0,0)=2.;
    grid.translation=V(8,0,0);
    grid.offset=0.;
    grid.data.values.assign(25*33*25,1.f);
    // A second interior brick has an opposite-sign corner in its first cell.
    grid.data.values[(9*33+17)*25+9]=-1.f;
    for (bool negative:{false,true}) {
        grid.scale=negative ? -1. : 1.;
        grid.initializeMagnitudeBounds();
        grid.buildMacrocells(8,true);
        for (int leaf:{1,2,4,8}) {
            // The brick spans world x in [0,4]. Only its first 1, 2 or 4
            // cells have sigma=1/8 throughout. The full brick reaches 1.
            const double edge=0.5*std::min(leaf,4);
            const auto amplitude=[edge](const V &lo,const V &hi) {
                const double rise=std::max({0.,hi.x()-edge,-1.-lo.y(),hi.y()-33.});
                return std::min(1.,0.125+2*rise);
            };
            LatticeBandIndex band;
            band.build(grid,1.,leaf,amplitude);
            const auto skip=[&](double x,double y,bool up) {
                GpisSdfCubicRay ray(grid,V(x,y,8.25),V(1,0,0));
                return ray.skipBand(0.,4.,band,up);
            };
            require(skip(0.125,8.25,negative)==(leaf==8 ? 0. : edge-0.125),
                "local amplitude must clear only the low-sigma cells");
            require(skip(0.125,8.25,!negative)==0.,"local band skipped the wrong side");
            require(skip(edge,8.25,negative)==0.,"band ignored the high-sigma side of a leaf");
            require(skip(0.125,16.25,negative)==0.,"local band skipped a mixed-sign cell");
            // The mean clamps along y, but the amplitude can grow outside the grid.
            for (double y:{-2.,34.})
                require(skip(0.125,y,negative)==0.,"clamped band needs the global amplitude");
        }
    }

    // Both individual cells clear their own thresholds. In a 2-cell leaf
    // the smaller mean must also clear the larger amplitude of its neighbour.
    grid.scale=1.;
    for (int z=0;z<25;++z) for (int y=0;y<33;++y) for (int x=0;x<25;++x)
        grid.data.values[(z*33+y)*25+x]=1.6f+.75f*(x-8);
    grid.initializeMagnitudeBounds();
    grid.buildMacrocells(8,true);
    const auto ramp=[](const V &,const V &hi) { return std::clamp(.25+.5*hi.x(),.25,1.); };
    for (int leaf:{1,2,4,8}) {
        LatticeBandIndex band;
        band.build(grid,1.,leaf,ramp);
        GpisSdfCubicRay ray(grid,V(.125,8.25,8.25),V(1,0,0));
        require((ray.skipBand(0.,4.,band,false)>0.)==(leaf==1),
                "a larger leaf must use a single amplitude bound for the whole region");
    }
}

static void checkAdaptive(GpisSdfGrid &grid)
{
    // A sloping mean with a derivative discontinuity at x=6. The worst
    // allowed noise decrease is attained by a linear function of ray length.
    for (int z=0;z<18;++z) for (int y=0;y<20;++y) for (int x=0;x<22;++x)
        grid.data.values[(z*20+y)*22+x]=float(12-0.5*x+0.01*y-0.25*std::max(0,x-6));
    grid.offset=0.25;
    const V o=grid.worldToIndex.inverse()*(V(-12.25,5,7)-grid.translation);
    constexpr double t=0.05,limit=16,pieceEnd=11;
    const double inf=std::numeric_limits<double>::infinity();
    for (bool up:{false,true}) {
        const double side=up ? -1. : 1.;
        grid.scale=side*0.5;
        grid.initializeMagnitudeBounds();
        grid.buildMacrocells(8,true);
        for (const V &w:{V(1,0,0),V(0.8,0.6,0)}) {
            GpisSdfCubicRay ray(grid,o,w);
            std::vector<double> faces;
            grid.appendRayBreakpoints(o,w,t,limit,faces);
            const double mean=grid.evaluateValue(o+t*w),field=mean-side*2.5;
            require(ray.skipAdaptive(t,limit,up,mean,-field,0,pieceEnd,inf)==t,"wrong side skipped");
            require(ray.skipAdaptive(t,limit,up,mean,field,0,t+0.01,inf)==t,"escaped noise piece");
            double previous=pieceEnd;
            for (double slope:{0.,0.25,1.,4.,100.}) {
                const double end=ray.skipAdaptive(t,limit,up,mean,field,slope,pieceEnd,inf);
                require(end>=t && end<=previous,"more noise slope increased adaptive skip distance");
                if (slope==0) require(end>ray.cellEnd(t),"adaptive skip never crossed a cell");
                if (end>t) require(std::find(faces.begin(),faces.end(),end)!=faces.end(),
                        "adaptive skip did not land on a face");
                for (int i=0;i<=128;++i) {
                    const double s=t+(end-t)*i/128;
                    const double f=grid.evaluateValue(o+s*w)+(field-mean)-side*slope*(s-t);
                    require(side*f>0,"adaptive skip crossed the realized field");
                }
                previous=end;
            }
            require(previous==t,"steep noise must disable this skip");
            // The anchored test must also account for the decline of the
            // mean *after* t. The noise anchor here is at 0, not t.
            for (double slope : {0.,0.25,1.,4.,100.}) {
                GpisSdfCubicRay::MeanPiece cached;
                cached.limit=.125;
                const double end=ray.skipBeforeEndpoint(t,limit,up,0.,field-mean,.25,.125,slope,nullptr,&cached);
                const double uncached=ray.skipBeforeEndpoint(t,limit,up,0.,field-mean,.25,.125,slope);
                require(end==uncached,"cached mean changed the anchor test");
                if (cached.end>t) {
                    std::array<double,4> expected;
                    const double cut=ray.polynomial(t,.125,expected);
                    require(cut==cached.end && expected==cached.c,"stale mean after prediction");
                }
                require(end==t || (end>=.25 && end<=limit && end*8==std::floor(end*8)),
                        "early jump off lattice");
                if (slope==0.) require(end>ray.cellEnd(t),"early jump missed the sloping cell");
                if (slope==100.) require(end==t,"early jump ignored high slope");
                if (end>t) for (int i=0;i<=128;++i) {
                    const double s=t+(end-t)*i/128;
                    const double f=grid.evaluateValue(o+s*w)+(field-mean)-side*slope*s;
                    require(side*f>0,"early jump crossed a sloping field");
                }
            }
        }
    }
}
// The early test can start inside a piece but must land on a knot.
static void checkUnified(GpisSdfGrid &grid)
{
    grid.scale=1.;
    grid.offset=0.;
    std::fill(grid.data.values.begin(),grid.data.values.end(),0.f);
    grid.initializeMagnitudeBounds();
    grid.buildMacrocells(8,true);
    const V o=grid.worldToIndex.inverse()*(V(0.08,5,7)-grid.translation);
    const V v=grid.worldToIndex.inverse()*V(1.,0.,0.);
    const double inf=std::numeric_limits<double>::infinity();
    for (bool up : {false,true}) {
        const double t=0.03125, h=0.125, sign=up ? -1. : 1.;
        GpisSdfCubicRay ray(grid,o,v);
        // A full Hermite piece can overshoot by (5 sqrt(10)-14)/27.
        // Test from a voxel face inside the first interval. Dropping the
        // offset t-a or using the face value as a new knot fails here.
        auto early=[&](double left,double cap,double rate,double anchor=0.) {
            return ray.skipBeforeEndpoint(t,cap,up,anchor,sign*left,2*h,h,rate);
        };
        require(early(2.0670*h,3.,1.)==t,"left-anchor overshoot guard failed");
        require(early(2.0672*h,3.,1.)==2*h,"early skip missed a valid knot");
        require(early(2.*h,3.,1.,t)==2*h,"parameter cut must reset the anchor");
        require(early(2.*h,3.,1.)==t,"partial interval consumed no margin");
        require(early(.4,3.,1.)==3*h,"early skip failed inside a voxel");
        require(early(1.27,3.,1.)==10*h,"early skip failed across voxels");
        require(early(1.,.6,0.)==4*h,"truncated ray end used as a knot");
        require(early(1.,.24,0.)==t,"short tail reached no useful knot");
        require(early(-1.,3.,1.)==t && early(1.,3.,inf)==t,"invalid early bound");
        require(ray.skipBeforeEndpoint(0.,3.,up,0.,sign*.4,2*h,h,1.)==3*h,
                "early skip failed at a knot");
        GpisSdfCubicRay::SlopeFactors factors;
        factors[0].assign(grid.macrocells.size(),.5);
        factors[1].assign(grid.parents.size(),.5);
        require(ray.skipBeforeEndpoint(t,3.,up,0.,sign*.4,2*h,h,2.,&factors)==3*h,
                "early skip ignored local slope factor");
    }
}
#endif

int main()
{
#if OPENVDB_AVAILABLE
    GpisSdfGrid grid;
    grid.data.origin=Vec3i(-13,-4,-1);
    grid.data.dimensions=Vec3i(22,20,18);
    grid.data.clampMin=Vec3f(-12.5f,-3.75f,-0.5f);
    grid.data.clampMax=Vec3f(5.75f,12.75f,15.75f);
    grid.scale=-0.6;
    grid.offset=0.15;
    grid.worldToIndex << 1.25,0.125,0., 0.,1.,0.25, 0.,0.,0.5;
    grid.translation=V(-2,1,4);
    for (int z=0;z<18;++z) for (int y=0;y<20;++y) for (int x=0;x<22;++x) {
        // One negative mean node can hide between the eight outer block corners.
        const double value=x==11 && y==9 && z==8 ? 20 : -8+0.01*x*y-0.002*x*y*z;
        grid.data.values.push_back(float(value));
    }
    const V start(-25,5,7),crossing(1,0,0);
    for (int size:{0,2,8}) {
        grid.buildMacrocells(size,true);
        for (const V &q:{start,V(15,5,7),V(-12.5,-3.75,-0.5),V(-8,4,8),V(5.75,12.75,15.75)}) {
            for (const V &v:{crossing,V(-1,0,0),V(0,1,0),V(1,1,1),V(-0.75,0.25,-0.5),V::Zero().eval()})
                checkRay(grid,q,v);
        }
        const V o=grid.worldToIndex.inverse()*(start-grid.translation),w=grid.worldToIndex.inverse()*crossing;
        GpisSdfCubicRay ray(grid,o,w);
        require((ray.skipPositive(0,40,0)>0)==(size!=0),"hierarchy should skip strictly positive exterior");
        require(ray.skipPositive(23,40,0)==23,"hierarchy missed an interior negative node");
    }
    checkBand(grid);
    checkLocalBand();
    checkAdaptive(grid);
    checkUnified(grid);
    std::cout<<"SDF ray cubics, clamp/face traversal, signed band and adaptive skips passed\n";
#endif
    return 0;
}

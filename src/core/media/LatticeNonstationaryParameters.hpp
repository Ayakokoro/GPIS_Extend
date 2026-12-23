#pragma once

#include "math/GPFunctions.hpp"
#include "math/NonstationaryLatticeGaussianNoise.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace Tungsten {

struct LatticeBirthJet {
    double value, slope; // Full geometric derivative per unit world distance.
    double parameterSlope; // Contribution omitted from a frozen observation.
};

// Shared by trilinear grid and procedural noise.
struct LatticeParameterSample {
    using V=Eigen::Vector3d;
    LatticeNoiseParameters p;
    V sigmaGradient,ellGradient;

    double parameterSlope(const LatticeParameterResponse &r,const V &direction) const {
        // Match the order of the world-space projection at a scattering event.
        return (r.sigma*sigmaGradient+r.ell*ellGradient).dot(direction);
    }

    LatticeBirthJet condition(NonstationaryLatticeGaussianRay &ray,const V &direction,
                              double value,std::optional<double> derivative,bool frozen) const {
        ray.condition(p.forGradient(frozen),value,derivative);
        if (!frozen || !derivative || (sigmaGradient.isZero(0.) && ellGradient.isZero(0.))) {
            const auto left=ray.knot(0.,p);
            return {left[0],left[1],0.};
        }
        LatticeParameterResponse r;
        const auto left=ray.birthKnot(p,r);
        return {left[0],left[1],parameterSlope(r,direction)};
    }

    void transverse(const NonstationaryLatticeGaussianKernel &kernel,
                    const NonstationaryLatticeGaussianRay &ray,double t,V &mean,double &sd) const {
        const bool varying=!sigmaGradient.isZero(0.) || !ellGradient.isZero(0.);
        double ds=0.,de=0.,variance=0.;
        kernel.forEachKnot(t,p,[&](std::int64_t j,double b,double,double dbds,double dbde) {
            if (varying) {
                const double z=ray.coefficient(j);
                ds+=dbds*z;
                de+=dbde*z;
            }
            const double w=b/p.ell;
            variance+=w*w;
        });
        mean+=ds*sigmaGradient+de*ellGradient;
        sd=std::sqrt(variance);
    }
};

// World-space covariance parameters along a ray.
class LatticeNonstationaryParameters {
    using V = Eigen::Vector3d;

    static Eigen::Vector3d eigen(const Vec3d &v) { return {v.x(),v.y(),v.z()}; }
    static ParameterJet fieldJet(const ProceduralScalar &f, const Vec3d &p) {
        return f.parameterJet(p);
    }
    static ParameterJet fieldJet(const ProceduralVector &f, const Vec3d &p) {
        return f.parameterJet(p)[0];
    }

    template<class Field> struct Parameter {
        const Field *source=nullptr;
        ParameterBounds bounds{};
        double multiplier=1, constant=1, start=0, end=0, logSlope=0;
        double startValue=1, endValue=1;
        int axis=-1;

        void prepare(const Field *field, double scale, const ParameterBounds &b, bool amplitude=false) {
            source=field;
            multiplier=scale;
            bounds={b.minimum*scale,b.maximum*scale,b.gradientNorm*scale};
            rapidjson::Document doc;
            const auto j=field ? field->toJson(doc.GetAllocator()) : rapidjson::Value{};
            const bool ramp=j.IsObject() && j.HasMember("noise");
            if (amplitude && ramp) {
                // rampBounds rounds the lower endpoint outwards, even for
                // ChessSet's exact zero. Check the actual inputs before any
                // clamping, including negatives lost in the log(1+x) ramp.
                if (!j.HasMember("min") || !j.HasMember("max") ||
                    !(j["min"].GetDouble()>=0 && j["max"].GetDouble()>=0))
                    throw std::invalid_argument("lattice_cubic_gpis needs nonnegative amplitude endpoints");
                bounds.minimum=std::max(bounds.minimum,0.);
                if (j["min"].GetDouble()==0 && j["max"].GetDouble()==0) bounds.maximum=0.;
            } else if (amplitude && !(b.minimum>=0)) {
                throw std::invalid_argument("lattice_cubic_gpis needs nonnegative amplitude");
            }
            if (!(scale>0 && (amplitude ? bounds.minimum>=0 : bounds.minimum>0) &&
                  bounds.maximum>=bounds.minimum && bounds.gradientNorm>=0) ||
                !std::isfinite(bounds.maximum) || !std::isfinite(bounds.gradientNorm))
                throw std::invalid_argument("lattice_cubic_gpis needs finite nonnegative amplitude and positive width");
            if (!field || !b.gradientNorm) {
                constant=scale*(field ? fieldJet(*field, Vec3d(0.0)).value : 1.);
                return;
            }
            // The supported varying procedural fields expose their clamp
            // planes via their scene descriptors. Read this once at load time.
            if (!ramp || !j.HasMember("start") || !j.HasMember("end"))
                throw std::invalid_argument("lattice_cubic_gpis needs covariance fields with known derivative breaks");
            const std::string n=j["noise"].GetString();
            if (n=="left_right") axis=0;
            else if (n=="bottom_top") axis=1;
            else if (n=="front_back") axis=2;
            else throw std::invalid_argument("lattice_cubic_gpis supports constant and single-axis covariance fields");
            start=j["start"].GetDouble();
            end=j["end"].GetDouble();
            Vec3d p(0.);
            p[axis]=start;
            startValue=amplitude && j["min"].GetDouble()==0 ? 0. : fieldJet(*field,p).value;
            p[axis]=end;
            endValue=amplitude && j["max"].GetDouble()==0 ? 0. : fieldJet(*field,p).value;
            p[axis]=0.5*start+0.5*end;
            const auto interior=fieldJet(*field,p);
            logSlope=interior.gradient[axis]/(1.+interior.value);
        }

        ParameterJet sample(const V &origin, const V &direction, double t, int side) const {
            if (axis<0) return {constant,Vec3d(0.)};
            const V world=origin+t*direction;
            Vec3d p(world.x(),world.y(),world.z());
            // Reconstruct the ramp value on its plane even if the ray multiply
            // rounds to the neighboring side. At a crease use the chosen
            // segment's one-sided derivative; tangent rays use the exterior jet.
            bool onStart=p[axis]==start, onEnd=p[axis]==end;
            if (direction[axis]!=0.) {
                onStart=t==(start-origin[axis])/direction[axis];
                onEnd=t==(end-origin[axis])/direction[axis];
            }
            if (onStart || onEnd) {
                const bool enters=side*direction[axis]*(end-start)>0;
                const bool leaves=side*direction[axis]*(end-start)<0;
                const double value=onStart ? startValue : endValue;
                Vec3d gradient(0.);
                if ((onStart && enters) || (onEnd && leaves))
                    gradient[axis]=multiplier*(value+1.)*logSlope;
                return {multiplier*value,gradient};
            }
            if ((end>start && p[axis]<start) || (start>end && p[axis]>start))
                return {multiplier*startValue,Vec3d(0.)};
            if ((end>start && p[axis]>end) || (start>end && p[axis]<end))
                return {multiplier*endValue,Vec3d(0.)};
            const auto jet=fieldJet(*source,p);
            return {multiplier*jet.value,jet.gradient*multiplier};
        }
    };
    Parameter<ProceduralScalar> _amplitude;
    Parameter<ProceduralVector> _width;

public:
    struct Jet {
        ParameterJet sigma,ell;
        LatticeNoiseParameters along(const V &dir) const {
            return {sigma.value,ell.value,eigen(sigma.gradient).dot(dir),eigen(ell.gradient).dot(dir)};
        }
        LatticeParameterSample projected(const V &dir) const {
            return {along(dir),eigen(sigma.gradient),eigen(ell.gradient)};
        }
    };
    Jet sample(const V &origin, const V &dir, double t, int side) const {
        return {_amplitude.sample(origin,dir,t,side),_width.sample(origin,dir,t,side)};
    }

    double minEll, maxEll, minSigma, maxSigma, maxSigmaGradient, maxEllGradient;
    double baseEll() const { return _width.multiplier; }
    explicit LatticeNonstationaryParameters(const ProceduralNonstationaryCovariance &covariance) {
        const auto *base=dynamic_cast<const SquaredExponentialCovariance *>(covariance.stationaryCovariance().get());
        if (!base || !base->isIsotropic() || covariance.isNonstationaryAnisotropicKernel())
            throw std::invalid_argument("lattice_cubic_gpis needs a locally isotropic squared_exponential covariance");
        const Vec3d zero(0.);
        const double baseSigma=std::sqrt((*base)(Derivative::None,Derivative::None,zero,zero,zero,zero));
        ParameterBounds a{1,1,0};
        const auto &amp=covariance.amplitudeField();
        if (amp && !amp->parameterBounds(a))
            throw std::invalid_argument("lattice_cubic_gpis var needs a known nonnegative bound and gradient");
        _amplitude.prepare(amp.get(),baseSigma,a,true);
        VectorParameterBounds scales;
        scales.fill({1,1,0});
        const auto &ls=covariance.lengthScaleField();
        if (ls && !ls->parameterBounds(scales))
            throw std::invalid_argument("lattice_cubic_gpis ls needs a bounded constant or scalar axis ramp");
        // Constant vectors and single-axis ramps are the only supported
        // fields with bounds. The latter produce three identical components.
        for (int k=1;k<3;++k) {
            if (scales[k].minimum!=scales[0].minimum || scales[k].maximum!=scales[0].maximum ||
                scales[k].gradientNorm!=scales[0].gradientNorm)
                throw std::invalid_argument("lattice_cubic_gpis needs equal length scales on all three axes");
        }
        _width.prepare(ls.get(),base->lengthScale(),scales[0]);
        minEll=_width.bounds.minimum;
        maxEll=_width.bounds.maximum;
        minSigma=_amplitude.bounds.minimum;
        maxSigma=_amplitude.bounds.maximum;
        maxSigmaGradient=_amplitude.bounds.gradientNorm;
        maxEllGradient=_width.bounds.gradientNorm;
    }

    LatticeNoiseParameters at(const V &origin, const V &direction, double t, int side) const {
        return sample(origin,direction,t,side).along(direction);
    }

    std::array<double,2> plateaus() const {
        if (_width.axis<0) return {_width.constant,_width.constant};
        return {_width.startValue*_width.multiplier,_width.endValue*_width.multiplier};
    }
    // Supported amplitude fields are either constant or monotone along
    // exactly one world axis. Sampling both extremes covers either ramp order.
    double sigmaInBox(const V &lo,const V &hi) const {
        if (_amplitude.axis<0) return maxSigma;
        const double a=_amplitude.sample(lo,V::Zero(),0.,1).value;
        const double b=_amplitude.sample(hi,V::Zero(),0.,1).value;
        return std::min(maxSigma,std::max(a,b)*(1.+1.e-7)+1.e-12*maxSigma);
    }

    struct WidthPlane { int axis; double coordinate, ell; };

    // Anchor dyadic levels at the actual shortest plateau. The conservative
    // minEll may be rounded down and would introduce a spurious tiny level.
    double shortestEll() const {
        const auto widths=plateaus();
        return std::min(widths[0],widths[1]);
    }

    // Invert the log(1 + ls) ramp in dimensionless procedural coordinates.
    std::vector<WidthPlane> levelPlanes(double levelRatio,bool anchorAtMinimum=false) const {
        std::vector<WidthPlane> planes;
        if (_width.axis<0 || _width.startValue==_width.endValue) return planes;
        const double low=std::min(_width.startValue,_width.endValue);
        const double high=std::max(_width.startValue,_width.endValue);
        const double anchor=anchorAtMinimum ? low : 1.;
        const int first=anchorAtMinimum ? 1 : int(std::floor(std::log(low)/std::log(levelRatio)));
        for (int level=first;; ++level) {
            const double scale=anchor*std::pow(levelRatio,level);
            if (scale>=high) break;
            if (scale<=low) continue;
            const double coordinate=_width.start+
                    (std::log1p(scale)-std::log1p(_width.startValue))/_width.logSlope;
            planes.push_back({_width.axis,coordinate,scale*baseEll()});
        }
        return planes;
    }

    // On a plateau, the whole Hermite piece (including its endpoint jets)
    // uses constant parameters. A tangent line also has zero axial slope.
    bool constantAlongRay(const V &origin,const V &direction,double t,bool widthOnly=false) const {
        const auto varying=[&](const auto &field) {
            if (field.axis<0 || direction[field.axis]==0) return false;
            const double a=(field.start-origin[field.axis])/direction[field.axis];
            const double b=(field.end-origin[field.axis])/direction[field.axis];
            return t>=std::min(a,b) && t<std::max(a,b);
        };
        return (widthOnly || !varying(_amplitude)) && !varying(_width);
    }

    std::array<double,4> cuts(const V &origin, const V &direction) const {
        std::array<double,4> result;
        result.fill(std::numeric_limits<double>::infinity());
        int count=0;
        auto add=[&](const auto &field) {
            if (field.axis<0 || direction[field.axis]==0.) return;
            for (double plane:{field.start,field.end}) {
                const double t=(plane-origin[field.axis])/direction[field.axis];
                if (t>0. && std::isfinite(t)) result[count++]=t;
            }
        };
        add(_amplitude);
        add(_width);
        std::sort(result.begin(),result.end());
        return result;
    }

    // Local parameter derivatives act on the current flight's coefficients.
    // The transverse residuals are independent of its two birth observations.
    void transverse(const NonstationaryLatticeGaussianKernel &kernel,
                    const NonstationaryLatticeGaussianRay &ray,
                    const V &origin, const V &direction, double t, V &mean, double &sd) const {
        sample(origin,direction,t,1).projected(direction).transverse(kernel,ray,t,mean,sd);
    }
};
}

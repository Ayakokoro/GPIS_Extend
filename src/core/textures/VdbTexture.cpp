#include "VdbTexture.hpp"

#if OPENVDB_AVAILABLE
#include "io/JsonObject.hpp"
#include "io/Scene.hpp"
#include "math/MathUtil.hpp"
#include "primitives/IntersectionInfo.hpp"

#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <openvdb/tools/Interpolation.h>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace Tungsten {
namespace {

Vec3f rgb(float v) { return Vec3f(v); }
Vec3f rgb(const openvdb::Vec3s &v) { return Vec3f(v.x(), v.y(), v.z()); }

template<typename Grid>
Vec3f lookup(const Grid &grid, const Vec3f &p, bool linear)
{
    // Use OpenVDB's complete native transform, including anisotropic voxel
    // sizes. Sampling the const tree avoids sharing a mutable accessor.
    const auto q = grid.worldToIndex(openvdb::Vec3d(p.x(), p.y(), p.z()));
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(q[i]))
            throw std::runtime_error("Nonfinite VDB texture coordinate");
        if (q[i] < std::numeric_limits<int32>::min() || q[i] >= std::numeric_limits<int32>::max())
            return rgb(grid.background());
    }
    if (linear)
        return rgb(openvdb::tools::BoxSampler::sample(grid.tree(), q));
    return rgb(openvdb::tools::PointSampler::sample(grid.tree(), q));
}

[[noreturn]] void missingPosition()
{
    throw std::runtime_error("VDB textures require a world-space hit position and cannot be used for UV-only queries");
}

}

struct VdbTexture::Data
{
    std::once_flag once;
    openvdb::FloatGrid::ConstPtr scalar;
    openvdb::Vec3SGrid::ConstPtr color;
    Vec3f mean, low, high;
    float lowGray, highGray;

    template<typename Grid>
    void measure(const Grid &grid)
    {
        Vec3d sum(0.0);
        double count = 0.0;
        low = high = rgb(grid.background());
        lowGray = highGray = low.avg();
        auto include = [&](Vec3f v) {
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite(v[i]))
                    throw std::runtime_error("Nonfinite VDB texture value");
            low = min(low, v);
            high = max(high, v);
            lowGray = std::min(lowGray, v.avg());
            highGray = std::max(highGray, v.avg());
        };
        include(low);
        // Active tiles represent many voxels. Keep them sparse while computing
        // the mean used by BSDF sampling. Inactive values also affect bounds.
        for (auto it = grid.cbeginValueAll(); it; ++it) {
            const Vec3f v = rgb(*it);
            include(v);
            if (it.isValueOn()) {
                const double weight = double(it.getVoxelCount());
                sum += Vec3d(v)*weight;
                count += weight;
            }
        }
        mean = count ? Vec3f(sum/count) : rgb(grid.background());
    }
};

void VdbTexture::fromJson(JsonPtr value, const Scene &scene)
{
    Texture::fromJson(value, scene);
    _path = scene.fetchResource(value.getRequiredMember("file"));
    _gridName = value.castField<std::string>("grid_name");
    if (_gridName.empty())
        value.parseError("VDB texture needs a nonempty grid_name");
    std::string method = "linear";
    value.getField("interpolate", method);
    if (method != "linear" && method != "point")
        value.parseError("VDB texture interpolate must be linear or point");
    _linear = method == "linear";
    _scale = 1.0f;
    value.getField("scale", _scale);
    if (!std::isfinite(_scale))
        value.parseError("Invalid VDB texture scale");
    _transform = Mat4f();
    value.getField("transform", _transform);
    if (_transform[12] != 0 || _transform[13] != 0 || _transform[14] != 0 || _transform[15] != 1 ||
            _transform.right().cross(_transform.up()).dot(_transform.fwd()) == 0)
        value.parseError("VDB texture transform must be affine and invertible");
    _inverse = _transform.invert();
    for (int i = 0; i < 16; ++i)
        if (!std::isfinite(_transform[i]) || !std::isfinite(_inverse[i]))
            value.parseError("Nonfinite VDB texture transform");
    _data = std::make_shared<Data>();
}

rapidjson::Value VdbTexture::toJson(Allocator &allocator) const
{
    JsonObject result{Texture::toJson(allocator), allocator,
        "type", "vdb", "file", *_path, "grid_name", _gridName,
        "interpolate", std::string(_linear ? "linear" : "point"),
        "scale", _scale
    };
    // Preserve shear and sub-voxel translations without Euler decomposition.
    rapidjson::Value matrix(rapidjson::kArrayType);
    for (int i = 0; i < 16; ++i)
        matrix.PushBack(_transform[i], allocator);
    result.add("transform", std::move(matrix));
    return result;
}

void VdbTexture::loadResources()
{
    if (!_data)
        throw std::runtime_error("Unconfigured VDB texture");
    std::call_once(_data->once, [this] {
        openvdb::initialize();
        const std::string fileName = _path->absolute().asString();
        try {
            openvdb::io::File file(fileName);
            file.open();
            auto grid = file.readGrid(_gridName);
            file.close();
            if (auto scalar = openvdb::gridPtrCast<openvdb::FloatGrid>(grid)) {
                _data->measure(*scalar);
                _data->scalar = scalar;
            } else if (auto color = openvdb::gridPtrCast<openvdb::Vec3SGrid>(grid)) {
                _data->measure(*color);
                _data->color = color;
            } else {
                throw std::runtime_error("Expected a FloatGrid or Vec3SGrid");
            }
        } catch (const std::exception &e) {
            throw std::runtime_error("Cannot load VDB texture '" + _gridName + "' from '" + fileName + "': " + e.what());
        }
    });
}

const VdbTexture::Data &VdbTexture::data() const
{
    if (!_data || (!_data->scalar && !_data->color))
        throw std::runtime_error("VDB texture '" + _gridName + "' must be loaded before use");
    return *_data;
}

Vec3f VdbTexture::convert(Vec3f v) const
{
    if (_data->color) {
        switch (_conversion) {
        case TexelConversion::REQUEST_RGB: break;
        case TexelConversion::REQUEST_RED:   v = Vec3f(v.x()); break;
        case TexelConversion::REQUEST_GREEN: v = Vec3f(v.y()); break;
        case TexelConversion::REQUEST_BLUE:  v = Vec3f(v.z()); break;
        case TexelConversion::REQUEST_ALPHA: v = Vec3f(1.0f); break;
        case TexelConversion::REQUEST_AUTO:
        case TexelConversion::REQUEST_AVERAGE: v = Vec3f(v.avg()); break;
        }
    }
    return v*_scale;
}

Vec3f VdbTexture::sampleWorld(const Vec3f &p) const
{
    const auto &d = data();
    const Vec3f local = _inverse*p;
    return convert(d.scalar ? lookup(*d.scalar, local, _linear) : lookup(*d.color, local, _linear));
}

Vec3f VdbTexture::operator[](const IntersectionInfo &info) const { return sampleWorld(info.p); }
Vec3f VdbTexture::average() const { return convert(data().mean); }

Vec3f VdbTexture::minimum() const
{
    const auto &d = data();
    if (d.color && (_conversion == TexelConversion::REQUEST_AVERAGE || _conversion == TexelConversion::REQUEST_AUTO))
        return Vec3f((_scale < 0 ? d.highGray : d.lowGray)*_scale);
    return convert(_scale < 0 ? d.high : d.low);
}

Vec3f VdbTexture::maximum() const
{
    const auto &d = data();
    if (d.color && (_conversion == TexelConversion::REQUEST_AVERAGE || _conversion == TexelConversion::REQUEST_AUTO))
        return Vec3f((_scale < 0 ? d.lowGray : d.highGray)*_scale);
    return convert(_scale < 0 ? d.low : d.high);
}

void VdbTexture::scaleValues(float factor)
{
    if (!std::isfinite(_scale*factor))
        throw std::invalid_argument("Invalid VDB texture scale");
    _scale *= factor;
}

Vec3f VdbTexture::operator[](const Vec2f &) const { missingPosition(); }
void VdbTexture::derivatives(const Vec2f &, Vec2f &) const { missingPosition(); }
void VdbTexture::makeSamplable(TextureMapJacobian) { missingPosition(); }
Vec2f VdbTexture::sample(TextureMapJacobian, const Vec2f &) const { missingPosition(); }
Vec2f VdbTexture::invert(TextureMapJacobian, const Vec2f &) const { missingPosition(); }
float VdbTexture::pdf(TextureMapJacobian, const Vec2f &) const { missingPosition(); }

}
#endif

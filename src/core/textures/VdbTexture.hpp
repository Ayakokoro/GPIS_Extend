#pragma once

#if OPENVDB_AVAILABLE
#include "Texture.hpp"
#include "io/ImageIO.hpp"
#include "math/Mat4f.hpp"

namespace Tungsten {

// World-space data texture. Multiple views of a grid (e.g. RGB albedo and
// scalar roughness) can share its immutable sparse tree.
class VdbTexture final : public Texture
{
    friend class TextureCache;
    struct Data;
    std::shared_ptr<Data> _data;
    PathPtr _path;
    std::string _gridName;
    Mat4f _transform, _inverse;
    TexelConversion _conversion = TexelConversion::REQUEST_RGB;
    float _scale = 1.0f;
    bool _linear = true;

    Vec3f convert(Vec3f rgb) const;
    const Data &data() const;
public:
    void fromJson(JsonPtr value, const Scene &scene) override;
    rapidjson::Value toJson(Allocator &allocator) const override;
    void loadResources() override;

    Vec3f sampleWorld(const Vec3f &p) const;
    Vec3f operator[](const IntersectionInfo &info) const override;
    Vec3f operator[](const Vec2f &uv) const override;
    bool isConstant() const override { return false; }
    Vec3f minimum() const override;
    Vec3f maximum() const override;
    Vec3f average() const override;
    void scaleValues(float factor) override;
    Texture *clone() const override { return new VdbTexture(*this); }

    void derivatives(const Vec2f &uv, Vec2f &derivs) const override;
    void makeSamplable(TextureMapJacobian jacobian) override;
    Vec2f sample(TextureMapJacobian jacobian, const Vec2f &uv) const override;
    Vec2f invert(TextureMapJacobian jacobian, const Vec2f &uv) const override;
    float pdf(TextureMapJacobian jacobian, const Vec2f &uv) const override;
};

}
#endif

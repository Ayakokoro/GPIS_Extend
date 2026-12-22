#pragma once

#include "grids/Grid.hpp"
#include "grids/VdbGrid.hpp"
#include "io/Scene.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace Tungsten {

// A label field can have a different transform and resolution from the mean.
// Only a confirmed hit needs a lookup. Keep the VDB sparse and read-only.
class LatticeMaterialIds final : public JsonSerializable {
    std::shared_ptr<Grid> _source;
#if OPENVDB_AVAILABLE
    openvdb::FloatGrid::ConstPtr _labels;
    Mat4f _worldToIndex;
#endif
public:
    void fromJson(JsonPtr value, const Scene &scene) override {
        if (!value.isObject() || value.castField<std::string>("type")!="vdb")
            value.parseError("lattice_cubic_gpis material_id_grid requires a VDB grid object");
        value.getRequiredMember("file");
        if (auto method=value["interpolate"])
            if (method.cast<std::string>()!="point")
                method.parseError("material_id_grid requires point interpolation for discrete IDs");
        if (auto sdf=value["request_sdf"])
            if (sdf.cast<bool>())
                sdf.parseError("material_id_grid cannot convert material IDs to an SDF");
#if OPENVDB_AVAILABLE
        _source=scene.fetchGrid(value);
#else
        (void)scene;
        value.parseError("lattice_cubic_gpis material_id_grid requires OpenVDB");
#endif
    }

    rapidjson::Value toJson(Allocator &allocator) const override {
        auto result=_source->toJson(allocator);
        // VdbGrid defaults to linear if omitted, but ID queries always round.
        result["interpolate"].SetString("point",allocator);
        return result;
    }

    void loadResources() override { _source->loadResources(); }

    void prepareForRender(std::size_t phaseCount) {
#if OPENVDB_AVAILABLE
        const auto grid=std::dynamic_pointer_cast<VdbGrid>(_source);
        if (!grid || !grid->densityGrid())
            throw std::runtime_error("material_id_grid requires a loaded VDB FloatGrid");
        _worldToIndex=grid->invNaturalTransform();
        for (int i=0;i<16;++i)
            if (!std::isfinite(_worldToIndex[i]))
                throw std::invalid_argument("material_id_grid has a nonfinite world-to-index transform");

        // A point sample can also return an inactive tile or voxel. Validate
        // all stored labels once, without expanding constant tiles.
        auto validate=[phaseCount](float id) {
            if (!std::isfinite(id) || id<0 || std::floor(id)!=id || double(id)>=double(phaseCount))
                throw std::invalid_argument(tfm::format(
                    "material_id_grid ID %g must be a finite integer in [0, %d)",id,phaseCount));
        };
        const auto labels=grid->densityGrid();
        validate(labels->background());
        for (auto it=labels->cbeginValueAll(); it; ++it) validate(*it);
        _labels=labels;
#else
        (void)phaseCount;
        throw std::runtime_error("lattice_cubic_gpis material_id_grid requires OpenVDB");
#endif
    }

    std::size_t lookup(Vec3f p) const {
#if OPENVDB_AVAILABLE
        const Vec3f q=_worldToIndex*p;
        for (int i=0;i<3;++i) {
            if (!std::isfinite(q[i]))
                throw std::invalid_argument("material_id_grid received a nonfinite hit coordinate");
            if (double(q[i])<std::numeric_limits<int32>::min() || double(q[i])>std::numeric_limits<int32>::max())
                return std::size_t(_labels->background());
        }
        const auto node=openvdb::Coord::round(openvdb::Vec3d(q.x(),q.y(),q.z()));
        return std::size_t(_labels->tree().getValue(node));
#else
        (void)p;
        throw std::runtime_error("lattice_cubic_gpis material_id_grid requires OpenVDB");
#endif
    }
};

}

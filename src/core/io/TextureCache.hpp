#ifndef TEXTURECACHE_HPP_
#define TEXTURECACHE_HPP_

#include "ImageIO.hpp"

#include <rapidjson/document.h>
#include <functional>
#include <utility>
#include <memory>
#include <string>
#include <set>
#include <vector>

namespace Tungsten {

class BitmapTexture;
class IesTexture;
class VdbTexture;
class JsonPtr;
class Scene;

class TextureCache
{
    typedef std::shared_ptr<BitmapTexture> BitmapKeyType;
    typedef std::shared_ptr<IesTexture> IesKeyType;

    std::set<BitmapKeyType, std::function<bool(const BitmapKeyType &, const BitmapKeyType &)>> _textures;
    std::set<IesKeyType, std::function<bool(const IesKeyType &, const IesKeyType &)>> _iesTextures;
    std::vector<std::shared_ptr<VdbTexture>> _vdbTextures;

public:
    TextureCache();

    std::shared_ptr<BitmapTexture> fetchTexture(JsonPtr value, TexelConversion conversion, const Scene *scene);
    std::shared_ptr<BitmapTexture> fetchTexture(PathPtr path, TexelConversion conversion,
            bool gammaCorrect = true, bool linear = true, bool clamp = false);

    std::shared_ptr<IesTexture> fetchIesTexture(JsonPtr value, const Scene *scene);
    std::shared_ptr<IesTexture> fetchIesTexture(PathPtr path, int resolution);
#if OPENVDB_AVAILABLE
    std::shared_ptr<VdbTexture> fetchVdbTexture(JsonPtr value, TexelConversion conversion, const Scene &scene);
#endif

    void loadResources();
    void prune();
};

}

#endif /* TEXTURECACHE_HPP_ */

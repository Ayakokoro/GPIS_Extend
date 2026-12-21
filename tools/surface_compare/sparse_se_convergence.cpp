// Unconditioned 1D stationary SE. Query all offsets of one realization with
// the same RayInfo. Read the projected production gradient before shading.
#include "math/SparseConvolutionNoise.hpp"
#include "io/JsonDocument.hpp"
#include "io/Scene.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace Tungsten;
namespace fs = std::filesystem;

int main(int argc,char **argv) try {
    if (argc!=3) throw std::runtime_error("Usage: sparse_se_convergence output_dir draws");
    const int count=std::stoi(argv[2]);
    if (count<1024 || count>1000000) throw std::runtime_error("Invalid draw count");
    const fs::path out(argv[1]);
    fs::create_directories(out);
    JsonDocument doc(Path("sparse-se-probe.json"),R"({
        "type":"standard","id":0,"mean":{"type":"homogeneous","offset":0},
        "covariance":{"type":"squared_exponential","sigma":1,"lengthScale":1}
    })");
    Scene scene;
    auto gp=scene.fetchGaussianProcess(doc)->get_gaussian_process();
    gp->loadResources();
    const Vec3f d(0.f,0.f,1.f);
    const float radius=gp->_cov->splattingKernelRadius(true,1.f);
    const float scale=gp->_cov->transformPosDirWorldtoLocal(d,1.f).length();
    std::ofstream raw(out/"sparse_se.bin",std::ios::binary),meta(out/"sparse_se_config.csv");
    raw.exceptions(std::ios::failbit | std::ios::badbit);
    meta.exceptions(std::ios::failbit | std::ios::badbit);
    meta<<"impulses,draws,radius_local,scale,normalization_sq\n"<<std::setprecision(15);
    for (int n:{1,3,10,30}) {
        SparseConvolutionNoiseRealization noise(gp,GPCorrelationContext::RenewalPlus,
            17429,float(n),false,false,true,SparseConv1DSamplingScheme::UNI,false,false,0);
        const float normSq=gp->_cov->sparseConvNoiseVariance1D(Vec3f(0.f),float(n),radius);
        meta<<n<<','<<count<<','<<radius<<','<<scale<<','<<normSq<<'\n';
        for (int i=0;i<count;++i) {
            RayInfo info{};
            info.pixelSampleSegment=Vec4u(3u,7u,unsigned(i),0u);
            info.sceneSeed=172094;
            info.t=0;
            UniformSampler rng;
            for (double lag:{0.,.1,.5,1.,2.}) {
                const float t=float(.84+lag);
                const auto p=d*t;
                int id=0;
                const float value=noise.evaluateValue(p,t,d,info,rng,id);
                const float slope=noise.evaluateGradient(p,t,d,info,rng).dot(d);
                if (!std::isfinite(value) || !std::isfinite(slope))
                    throw std::runtime_error("Nonfinite sparse SE sample");
                const double pair[]={value,slope};
                raw.write(reinterpret_cast<const char*>(pair),sizeof(pair));
            }
        }
    }
    raw.close(); meta.close();
    std::cout<<"SE 1D samples per group: "<<count<<", world support radius: "<<radius/scale<<'\n';
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

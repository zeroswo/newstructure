#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "phaseenhancement.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include <chrono>
namespace {
constexpr int kThreadCount=256,kFrequencyCount=3;
void setError(std::string* error,const std::string& message) { if(error)*error=message; }
bool checkCuda(cudaError_t code,const char* operation,std::string* error) {
    if(code==cudaSuccess)return true; setError(error,std::string(operation)+": "+cudaGetErrorString(code));return false;
}
void require(bool ok,const std::string& message) { if(!ok)throw std::runtime_error(message); }
void cudaRequire(cudaError_t code) { require(code==cudaSuccess,cudaGetErrorString(code)); }
template<class T> class DeviceBuffer {
public:
    ~DeviceBuffer(){if(p_)cudaFree(p_);}
    bool allocate(std::size_t n,std::string* error) {
        if(p_)cudaFree(p_);p_=nullptr;n_=0;
        if(!checkCuda(cudaMalloc(reinterpret_cast<void**>(&p_),n*sizeof(T)),"allocate",error))return false;
        n_=n;return true;
    }
    T* data(){return p_;} const T* data()const{return p_;} std::size_t count()const{return n_;}
private:T* p_=nullptr;std::size_t n_=0;
};
#include "wrappedphasetv.cuh"
#include "wrappedphaseswt.cuh"
#include "complexphasefilter.cuh"
#include "wrappedphasedtcwt.cuh"
std::vector<float2> read(const std::string& path,int n) {
    std::vector<float2> out(n);std::ifstream f(path,std::ios::binary);
    f.read(reinterpret_cast<char*>(out.data()),n*sizeof(float2));require(bool(f),"read "+path);return out;
}
std::vector<float2> download(const float2* src,int n,cudaStream_t stream) {
    std::vector<float2> out(n);cudaRequire(cudaMemcpyAsync(out.data(),src,n*sizeof(float2),cudaMemcpyDeviceToHost,stream));
    cudaRequire(cudaStreamSynchronize(stream));return out;
}
double compare(const std::vector<float2>& a,const std::vector<float2>& b,const std::string& label,double tolerance=3e-5) {
    require(a.size()==b.size(),label+" size"); double e=0;
    for(std::size_t i=0;i<a.size();++i) {
        require(std::isfinite(a[i].x)&&std::isfinite(a[i].y),label+" nonfinite");
        e=std::max(e,double(std::max(std::abs(a[i].x-b[i].x),std::abs(a[i].y-b[i].y))));
    }
    require(e<tolerance,label+" max error="+std::to_string(e));return e;
}
void oracle(const std::string& dir,cudaStream_t stream) {
    std::ifstream manifest(dir+"/manifest.txt");require(bool(manifest),"missing oracle manifest");
    int id,w,h,levels,bank,norm,count=0;double worst=0;
    DtcwtWorkspace workspace;DeviceBuffer<float2> device;std::string error;
    while(manifest>>id>>w>>h>>levels>>bank>>norm) {
        const auto prefix=dir+"/"+std::to_string(id);
        auto input=read(prefix+"-input.bin",w*h);
        require(csEnsure(device,w*h,&error),error);
        cudaRequire(cudaMemcpyAsync(device.data(),input.data(),w*h*sizeof(float2),cudaMemcpyHostToDevice,stream));
        PhaseEnhancementOptions o;o.enableSwt=true;o.waveletMethod=WaveletMethod::Dtcwt;
        auto& d=o.dtcwt;d.levels=levels;d.filterBank=DtcwtFilterBank(bank);d.inputSource=SwtInputSource(norm);
        d.automaticNoise=false;d.noiseSigma=.03;
        require(workspace.analyze(device.data(),w,h,d,stream,&error),error);
        const int last=workspace.levelWidth(levels-1)*workspace.levelHeight(levels-1);
        worst=std::max(worst,compare(download(workspace.lowpass(),last,stream),read(prefix+"-low.bin",last),prefix+" lowpass"));
        for(int j=0;j<levels;++j)for(int b=0;b<3;++b) {
            const int n=workspace.levelWidth(j)*workspace.levelHeight(j);
            worst=std::max(worst,compare(download(workspace.detail(j,b),n,stream),
                read(prefix+"-detail-"+std::to_string(j)+"-"+std::to_string(b)+".bin",n),prefix+" detail"));
        }
        require(workspace.synthesize(stream,&error),error);
        const int pw=workspace.paddedWidth(),ph=workspace.paddedHeight();
        auto rebuilt=download(workspace.lowpass(),pw*ph,stream);
        std::vector<float2> cropped(w*h),expected=input;
        for(int y=0;y<h;++y)for(int x=0;x<w;++x) {
            const int p=y*w+x;cropped[p]=rebuilt[y*pw+x];
            if(norm){const float r=std::hypot(expected[p].x,expected[p].y);expected[p].x/=r;expected[p].y/=r;}
        }
        worst=std::max(worst,compare(cropped,expected,prefix+" reconstruction"));
        require(workspace.filter(device.data(),w,h,o,stream,&error),error);
        worst=std::max(worst,compare(download(device.data(),w*h,stream),read(prefix+"-filtered.bin",w*h),prefix+" shrinkage"));
        // Exact bypass must not depend on either bank or old workspace contents.
        d.strength=0;auto before=download(device.data(),w*h,stream);
        require(workspace.filter(device.data(),w,h,o,stream,&error),error);
        compare(download(device.data(),w*h,stream),before,"exact bypass",1e-20);
        ++count;
    }
    require(count==60,"oracle coverage");std::cout<<"PASS "<<count<<" oracle cases, max error "<<worst<<"\n";
}
void denoise(cudaStream_t stream) {
    const int w=193,h=129,n=w*h;
    std::mt19937 rng(194);std::normal_distribution<float> noise(0,.08F);
    std::vector<float2> input(n);std::vector<float> truth(n);
    double before=0;
    for(int y=0;y<h;++y)for(int x=0;x<w;++x) {
        const int p=y*w+x;const float phase=3.0F+.008F*x+.006F*y;
        const float noisy=phase+noise(rng);const float radius=.5F+.002F*x;
        truth[p]=phase;input[p]=make_float2(radius*cosf(noisy),radius*sinf(noisy));
        before+=std::pow(std::remainder(double(noisy-phase),6.283185307179586),2);
    }
    DeviceBuffer<float2> device;std::string error;require(device.allocate(n,&error),error);
    cudaRequire(cudaMemcpyAsync(device.data(),input.data(),n*sizeof(float2),cudaMemcpyHostToDevice,stream));
    PhaseEnhancementOptions o;o.enableSwt=true;o.waveletMethod=WaveletMethod::Dtcwt;
    DtcwtWorkspace workspace;require(workspace.filter(device.data(),w,h,o,stream,&error),error);
    const auto result=download(device.data(),n,stream);double after=0;
    for(int p=0;p<n;++p) {
        require(std::isfinite(result[p].x)&&std::isfinite(result[p].y),"automatic MAD finite");
        after+=std::pow(std::remainder(std::atan2(double(result[p].y),double(result[p].x))-truth[p],6.283185307179586),2);
    }
    require(after<before*.7,"automatic MAD does not improve circular phase");
    std::cout<<"PASS automatic MAD circular RMSE "<<std::sqrt(before/n)<<" -> "<<std::sqrt(after/n)<<"\n";
    // Same normalized signal with a different amplitude must restore that scale.
    for(auto& v:input){v.x*=7;v.y*=7;}
    cudaRequire(cudaMemcpyAsync(device.data(),input.data(),n*sizeof(float2),cudaMemcpyHostToDevice,stream));
    require(workspace.filter(device.data(),w,h,o,stream,&error),error);
    auto scaled=download(device.data(),n,stream);for(auto& v:scaled){v.x/=7;v.y/=7;}
    compare(scaled,result,"amplitude restoration",5e-5);
    std::cout<<"PASS normalized C/S amplitude restoration\n";
    // Whole-stage bypass by weights and method dispatch.
    o.dtcwt.layerWeights.fill(0);require(!hasActiveDtcwt(o),"zero weights active");
    o.waveletMethod=WaveletMethod::Swt;require(hasActiveSwt(o)&&!hasActiveDtcwt(o),"mutual exclusion");
    o.waveletMethod=WaveletMethod::Dtcwt;o.dtcwt.levels=7;require(!validatePhaseEnhancement(o,&error),"invalid levels accepted");
}
}
int main(int argc,char** argv) {
    cudaStream_t stream=nullptr;
    try {
        require(argc==2,"usage: dtcwt_cuda_test <reference cases directory>");
        cudaRequire(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        oracle(argv[1],stream);denoise(stream);
        cudaRequire(cudaStreamDestroy(stream));return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";if(stream)cudaStreamDestroy(stream);return 1;}
}

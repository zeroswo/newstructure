// CUDA implementation of the separable Kingsbury dual-tree transform.
// Filter alignment follows dtcwt 0.14.0 colfilter/coldfilt/colifilt/q2c;
// attribution and upstream terms: docs/dtcwt-license.txt.
// float2 stores two REAL signals (C,S), not one wavelet complex coefficient.
#include "dtcwtfilters.h"

__device__ int dtReflect(int x, int n)
{
    x %= 2 * n;
    if (x < 0) x += 2 * n;
    return x < n ? x : 2 * n - 1 - x;
}

__device__ float2 dtRead(const float2* src, int w, int h, int x, int y, int coordinate, bool horizontal)
{
    return horizontal ? src[y * w + dtReflect(coordinate, w)]
                      : src[dtReflect(coordinate, h) * w + x];
}

// mode 0: odd-length first-level convolution; 1: paired decimation;
// 2: paired interpolation. Each output thread gathers, so no atomics are needed.
__global__ void dtAxisKernel(const float2* src, float2* dst, int w, int h,
                            DtcwtTaps taps, int mode, bool horizontal, bool add)
{
    const int ow = horizontal ? (mode == 1 ? w / 2 : mode == 2 ? w * 2 : w) : w;
    const int oh = horizontal ? h : (mode == 1 ? h / 2 : mode == 2 ? h * 2 : h);
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= ow * oh) return;
    const int x = p % ow, y = p / ow, o = horizontal ? x : y;
    float2 v = make_float2(0, 0);
    const int m = taps.length, half = m / 2;
    if (mode == 0) {
        for (int k = 0; k < m; ++k)
            v = csAdd(v, csScale(dtRead(src, w, h, x, y, o + half - k, horizontal), taps.a[k]));
    } else if (mode == 1) {
        const bool branchA = (o % 2) == (taps.positive ? 0 : 1);
        const float* f = branchA ? taps.a : taps.b;
        for (int k = 0; k < half; ++k) {
            const int t = 4 * (o / 2) + m - 4 * k + (branchA ? 0 : 1);
            v = csAdd(v, csScale(dtRead(src, w, h, x, y, t, horizontal), f[2*k]));
            v = csAdd(v, csScale(dtRead(src, w, h, x, y, t-2, horizontal), f[2*k+1]));
        }
    } else {
        const int phase = o % 4;
        const bool branchA = (phase % 2) == 0;
        const float* f = branchA ? taps.a : taps.b;
        const int shift = branchA ? (taps.positive ? -1 : 0) : (taps.positive ? 0 : -1);
        const int tapParity = (half % 2 == 0) ? (phase < 2 ? 1 : 0) : (phase < 2 ? 0 : 1);
        for (int k = 0; k < half; ++k) {
            const int t = half + 2 * (o / 4) - 2*k + shift
                + (half % 2 == 0 ? (phase < 2 ? -1 : 1) : 0);
            v = csAdd(v, csScale(dtRead(src, w, h, x, y, t, horizontal), f[2*k + tapParity]));
        }
    }
    dst[p] = add ? csAdd(dst[p], v) : v;
}

__global__ void dtPrepareKernel(const float2* src, float2* dst, int w, int h, int pw, int ph, bool normalized)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pw * ph) return;
    float2 v = src[dtReflect(p / pw, h) * w + dtReflect(p % pw, w)];
    const float r = hypotf(v.x, v.y);
    if (!isfinite(r)) v = make_float2(0, 0);
    else if (normalized) v = r > 1e-12F ? csScale(v, 1.0F/r) : make_float2(0,0);
    dst[p] = v;
}

__global__ void dtRecoverKernel(const float2* src, float2* dst, int w, int h, int pw, bool normalized)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w*h) return;
    const float2 v = src[(p/w)*pw + p%w];
    const float r = hypotf(dst[p].x, dst[p].y), s = hypotf(v.x, v.y);
    if (!isfinite(r) || r <= 1e-12F || !isfinite(s) || s <= 1e-12F) return;
    const float2 out = csScale(v, normalized ? r : 1.0F);
    if (isfinite(out.x) && isfinite(out.y)) dst[p] = out;
}

// Real and imaginary parts are each float2(C,S). This is two complex wavelet
// coefficients, one per physical signal; the gain is shared by all four reals.
__device__ void dtQuad(const float2* src, int width, int p, float2& rp, float2& ip, float2& rm, float2& im)
{
    const int base = (p/(width/2))*2*width + (p%(width/2))*2;
    const float2 a=src[base], b=src[base+1], c=src[base+width], d=src[base+width+1];
    constexpr float s=0.7071067811865475F;
    rp=csScale(csAdd(a,csScale(d,-1)),s); ip=csScale(csAdd(b,c),s);
    rm=csScale(csAdd(a,d),s); im=csScale(csAdd(b,csScale(c,-1)),s);
}

__global__ void dtNoiseSampleKernel(const float2* src, int w, int h, int columns, int rows,
                                   int direction, int component, float* samples)
{
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= columns*rows) return;
    const int2 xy=swtSamplePosition(p,w/2,h/2,columns,rows);
    float2 rp,ip,rm,im; dtQuad(src,w,xy.y*(w/2)+xy.x,rp,ip,rm,im);
    const float2 v=direction ? (component<2 ? rm:im) : (component<2 ? rp:ip);
    samples[p]=(component%2) ? v.y:v.x;
}
__global__ void dtNoiseCombineKernel(const float* mad, float floor, float* sigma)
{
    float sum=0; for(int c=0;c<4;++c) sum+=mad[c]*mad[c];
    *sigma=fmaxf(floor,sqrtf(sum)*0.5F/0.6744897502F);
}
__global__ void dtShrinkKernel(float2* src, int w, int h, const float* sigma, float multiplier)
{
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p >= (w/2)*(h/2)) return;
    float2 rp,ip,rm,im; dtQuad(src,w,p,rp,ip,rm,im);
    const float np=hypotf(hypotf(rp.x,rp.y),hypotf(ip.x,ip.y));
    const float nm=hypotf(hypotf(rm.x,rm.y),hypotf(im.x,im.y));
    const float gp=fmaxf(0.0F,1.0F-2.0F*multiplier*sigma[0]/fmaxf(np,1e-20F));
    const float gm=fmaxf(0.0F,1.0F-2.0F*multiplier*sigma[1]/fmaxf(nm,1e-20F));
    rp=csScale(rp,gp); ip=csScale(ip,gp); rm=csScale(rm,gm); im=csScale(im,gm);
    const int base=(p/(w/2))*2*w + (p%(w/2))*2;
    constexpr float s=0.7071067811865475F;
    src[base]=csScale(csAdd(rp,rm),s);
    src[base+1]=csScale(csAdd(ip,im),s);
    src[base+w]=csScale(csAdd(ip,csScale(im,-1)),s);
    src[base+w+1]=csScale(csAdd(rm,csScale(rp,-1)),s);
}

class DtcwtWorkspace
{
public:
    bool filter(float2* components,int width,int height,const PhaseEnhancementOptions& options,
                cudaStream_t stream,std::string* error)
    {
        if(!validatePhaseEnhancement(options,error)) return false;
        if(!hasActiveDtcwt(options) || width*static_cast<long long>(height)==1) return true;
        const auto& o=options.dtcwt;
        if(!analyze(components,width,height,o,stream,error)) return false;
        for(int j=0;j<levels_;++j) {
            const float multiplier=static_cast<float>(o.strength*o.layerWeights[j]);
            if(multiplier==0) continue;
            for(int band=0;band<3;++band) {
                if(!noise(details_[j][band].data(),widths_[j],heights_[j],o,stream,error)) return false;
                dtShrinkKernel<<<blocks(widths_[j]*heights_[j]/4),kThreadCount,0,stream>>>(
                    details_[j][band].data(),widths_[j],heights_[j],sigma_.data(),multiplier);
                if(!checkCuda(cudaGetLastError(),"DTCWT joint C/S soft shrinkage",error)) return false;
            }
        }
        if(!synthesize(stream,error)) return false;
        dtRecoverKernel<<<blocks(width*height),kThreadCount,0,stream>>>(approx_[current_].data(),components,
            width,height,pw_,o.inputSource==SwtInputSource::NormalizedComponents);
        return checkCuda(cudaGetLastError(),"DTCWT C/S recovery",error);
    }

    // Exposed internally for numerical transform tests, independent of bypass.
    bool analyze(const float2* src,int w,int h,const DtcwtOptions& o,cudaStream_t stream,std::string* error)
    {
        if(w<=0 || h<=0 || o.levels<1 || o.levels>kMaximumDtcwtLevels) {
            setError(error,"Invalid DTCWT dimensions/levels."); return false;
        }
        const long long step=1LL<<o.levels;
        const long long pw=(w+step-1)/step*step, ph=(h+step-1)/step*step;
        if(pw*ph>INT_MAX-kThreadCount) { setError(error,"DTCWT image is too large."); return false; }
        pw_=int(pw); ph_=int(ph); levels_=o.levels; current_=0;
        selectFilters(o.filterBank);
        for(auto& b:approx_) if(!csEnsure(b,pw_*ph_,error)) return false;
        for(auto& b:scratch_) if(!csEnsure(b,pw_*ph_,error)) return false;
        for(int j=0;j<levels_;++j) {
            widths_[j]=pw_>>(j==0?0:j); heights_[j]=ph_>>(j==0?0:j);
            for(auto& b:details_[j]) if(!csEnsure(b,widths_[j]*heights_[j],error)) return false;
        }
        dtPrepareKernel<<<blocks(pw_*ph_),kThreadCount,0,stream>>>(src,approx_[0].data(),w,h,pw_,ph_,
            o.inputSource==SwtInputSource::NormalizedComponents);
        if(!checkCuda(cudaGetLastError(),"DTCWT symmetric padding",error)) return false;
        int iw=pw_,ih=ph_;
        for(int j=0;j<levels_;++j) {
            const int mode=j?1:0, oh=j?ih/2:ih;
            const auto lo=j?al_:dt_near_sym_a_h0o(), hi=j?ah_:dt_near_sym_a_h1o();
            if(!axis(approx_[current_].data(),scratch_[0].data(),iw,ih,lo,mode,false,false,stream,error)
                || !axis(approx_[current_].data(),scratch_[1].data(),iw,ih,hi,mode,false,false,stream,error)) return false;
            if(!axis(scratch_[0].data(),approx_[1-current_].data(),iw,oh,lo,mode,true,false,stream,error)
                || !axis(scratch_[0].data(),details_[j][0].data(),iw,oh,hi,mode,true,false,stream,error)
                || !axis(scratch_[1].data(),details_[j][1].data(),iw,oh,lo,mode,true,false,stream,error)
                || !axis(scratch_[1].data(),details_[j][2].data(),iw,oh,hi,mode,true,false,stream,error)) return false;
            current_=1-current_; iw=widths_[j]; ih=heights_[j];
        }
        return true;
    }
    bool synthesize(cudaStream_t stream,std::string* error)
    {
        for(int j=levels_-1;j>=0;--j) {
            const int w=widths_[j],h=heights_[j], mode=j?2:0, oh=j?h*2:h;
            const auto lo=j?sl_:dt_near_sym_a_g0o(), hi=j?sh_:dt_near_sym_a_g1o();
            if(!axis(approx_[current_].data(),scratch_[0].data(),w,h,lo,mode,false,false,stream,error)
                || !axis(details_[j][1].data(),scratch_[0].data(),w,h,hi,mode,false,true,stream,error)
                || !axis(details_[j][0].data(),scratch_[1].data(),w,h,lo,mode,false,false,stream,error)
                || !axis(details_[j][2].data(),scratch_[1].data(),w,h,hi,mode,false,true,stream,error)
                || !axis(scratch_[0].data(),approx_[1-current_].data(),w,oh,lo,mode,true,false,stream,error)
                || !axis(scratch_[1].data(),approx_[1-current_].data(),w,oh,hi,mode,true,true,stream,error)) return false;
            current_=1-current_;
        }
        return true;
    }
    const float2* lowpass() const { return approx_[current_].data(); }
    const float2* detail(int level,int band) const { return details_[level][band].data(); }
    int paddedWidth() const { return pw_; }
    int paddedHeight() const { return ph_; }
    int levelWidth(int j) const { return widths_[j]; }
    int levelHeight(int j) const { return heights_[j]; }
private:
    static int blocks(int n) { return (n+kThreadCount-1)/kThreadCount; }
    static DtcwtTaps reverseTrees(DtcwtTaps t) {
        for(int i=0;i<t.length;++i) std::swap(t.a[i],t.b[i]); return t;
    }
    void selectFilters(DtcwtFilterBank bank) {
        const bool b=bank==DtcwtFilterBank::NearSymA_QshiftB;
        al_=reverseTrees(b?dt_qshift_b_h0a():dt_qshift_a_h0a());
        ah_=reverseTrees(b?dt_qshift_b_h1a():dt_qshift_a_h1a());
        sl_=reverseTrees(b?dt_qshift_b_g0a():dt_qshift_a_g0a());
        sh_=reverseTrees(b?dt_qshift_b_g1a():dt_qshift_a_g1a());
    }
    bool axis(const float2* src,float2* dst,int w,int h,DtcwtTaps t,int mode,bool horizontal,bool add,
              cudaStream_t stream,std::string* error) {
        const int n=mode==1?w*h/2:mode==2?w*h*2:w*h;
        dtAxisKernel<<<blocks(n),kThreadCount,0,stream>>>(src,dst,w,h,t,mode,horizontal,add);
        return checkCuda(cudaGetLastError(),"DTCWT separable filter bank",error);
    }
    bool median(int n,float* out,cudaStream_t stream,std::string* error) {
        if(!checkCuda(cub::DeviceRadixSort::SortKeys(temporary_.data(),temporaryBytes_,samples_.data(),sorted_.data(),
            n,0,32,stream),"DTCWT MAD sort",error)) return false;
        csNoiseMedianKernel<<<1,1,0,stream>>>(sorted_.data(),n,out);
        return checkCuda(cudaGetLastError(),"DTCWT MAD median",error);
    }
    bool noise(const float2* src,int w,int h,const DtcwtOptions& o,cudaStream_t stream,std::string* error) {
        if(!csEnsure(sigma_,2,error)) return false;
        if(!o.automaticNoise) {
            for(int d=0;d<2;++d) csFixedNoiseKernel<<<1,1,0,stream>>>(float(o.noiseSigma),sigma_.data()+d);
            return checkCuda(cudaGetLastError(),"DTCWT manual coefficient noise",error);
        }
        const int cw=w/2,ch=h/2;
        const int columns=std::min(cw,std::max(1,std::min(4096,int(std::sqrt(4096.0*cw/ch)))));
        const int rows=std::min(ch,4096/columns),n=columns*rows;
        if(!csEnsure(samples_,n,error)||!csEnsure(sorted_,n,error)||!csEnsure(stats_,5,error)) return false;
        if(sortCount_!=n) {
            if(!checkCuda(cub::DeviceRadixSort::SortKeys(nullptr,temporaryBytes_,samples_.data(),sorted_.data(),n,0,32,stream),
                "DTCWT MAD workspace",error)||!csEnsure(temporary_,temporaryBytes_,error)) return false;
            sortCount_=n;
        }
        for(int d=0;d<2;++d) {
            for(int c=0;c<4;++c) {
                dtNoiseSampleKernel<<<blocks(n),kThreadCount,0,stream>>>(src,w,h,columns,rows,d,c,samples_.data());
                if(!median(n,stats_.data()+4,stream,error)) return false;
                csNoiseDeviationsKernel<<<blocks(n),kThreadCount,0,stream>>>(samples_.data(),n,stats_.data()+4);
                if(!median(n,stats_.data()+c,stream,error)) return false;
            }
            dtNoiseCombineKernel<<<1,1,0,stream>>>(stats_.data(),float(o.noiseFloor),sigma_.data()+d);
        }
        return checkCuda(cudaGetLastError(),"DTCWT per-direction coefficient MAD",error);
    }
    int pw_=0,ph_=0,levels_=0,current_=0,sortCount_=0;
    std::array<int,kMaximumDtcwtLevels> widths_{},heights_{};
    DtcwtTaps al_{},ah_{},sl_{},sh_{};
    std::array<DeviceBuffer<float2>,2> approx_,scratch_;
    std::array<std::array<DeviceBuffer<float2>,3>,kMaximumDtcwtLevels> details_;
    DeviceBuffer<float> samples_,sorted_,stats_,sigma_;
    DeviceBuffer<std::uint8_t> temporary_;
    std::size_t temporaryBytes_=0;
};

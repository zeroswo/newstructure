// Independent CPU transforms plus production GPU integration checks.
using Complex = std::complex<double>;
template<class Workspace> std::vector<float2> complexFilter(const std::vector<float2>& input,
    int width, int height, const PhaseEnhancementOptions& options, Workspace& workspace, cudaStream_t stream) {
    DeviceBuffer<float2> device; std::string error;
    require(device.allocate(input.size(), &error), error);
    cudaRequire(cudaMemcpyAsync(device.data(), input.data(), input.size()*sizeof(float2), cudaMemcpyHostToDevice, stream));
    require(workspace.filter(device.data(), width, height, options, stream, &error), error);
    std::vector<float2> out(input.size());
    cudaRequire(cudaMemcpyAsync(out.data(), device.data(), out.size()*sizeof(float2), cudaMemcpyDeviceToHost, stream));
    cudaRequire(cudaStreamSynchronize(stream)); return out;
}
int cpuReflect(int p, int n) {
    if (n == 1) return 0;
    while (p < 0 || p >= n) { if (p < 0) p = -p; if (p >= n) p = 2*n-2-p; }
    return p;
}
std::vector<float2> cpuWff(const std::vector<float2>& input, int width, int height, const ComplexWffOptions& w) {
    const int kw=2*int(std::ceil(w.sigmaX*w.truncate))+1, kh=2*int(std::ceil(w.sigmaY*w.truncate))+1, n=w.fftSize;
    std::vector<double> window(kw*kh); double norm=0, sum=0;
    for(int y=0;y<kh;++y) for(int x=0;x<kw;++x) {
        const double v=std::exp(-.5*(std::pow((x-kw/2)/w.sigmaX,2)+std::pow((y-kh/2)/w.sigmaY,2)));
        window[y*kw+x]=v; norm+=v*v;
    }
    for(double& v:window) { v/=std::sqrt(norm); sum+=v; }
    std::vector<Complex> numerator(input.size()); std::vector<double> denominator(input.size());
    const int columns=(width-1+w.windowStep-1)/w.windowStep+1, rows=(height-1+w.windowStep-1)/w.windowStep+1;
    for(int cy=0;cy<rows*w.windowStep;cy+=w.windowStep) for(int cx=0;cx<columns*w.windowStep;cx+=w.windowStep) {
        Complex mean=0; std::vector<Complex> patch(kw*kh), spectrum(n*n);
        for(int y=0;y<kh;++y) for(int x=0;x<kw;++x) {
            auto v=input[cpuReflect(cy+y-kh/2,height)*width+cpuReflect(cx+x-kw/2,width)];
            patch[y*kw+x]=Complex(v.x,v.y); if(w.removeLocalMean) mean+=patch[y*kw+x]*window[y*kw+x]/sum;
        }
        for(int v=0;v<n;++v) for(int u=0;u<n;++u) {
            Complex value=0;
            for(int y=0;y<kh;++y) for(int x=0;x<kw;++x)
                value+=(patch[y*kw+x]-mean)*window[y*kw+x]*std::polar(1.,-2*kPhaseFilterPi*(double(u*x+v*y)/n));
            bool keep=!w.restrictFrequencies;
            const double ox=2*kPhaseFilterPi*(u<n/2?u:u-n)/n, oy=2*kPhaseFilterPi*(v<n/2?v:v-n)/n;
            for(const auto& b:w.bands) if(w.restrictFrequencies)
                keep=keep||(ox>=b.xMin&&ox<=b.xMax&&oy>=b.yMin&&oy<=b.yMax);
            keep=keep&&std::abs(value)>=w.thresholdFactor*std::sqrt(2.)*w.noiseSigma;
            if(u==0&&v==0&&w.preserveDc) keep=true;
            spectrum[v*n+u]=keep?value:Complex(0,0);
        }
        for(int y=0;y<kh;++y) for(int x=0;x<kw;++x) {
            const int px=cx+x-kw/2,py=cy+y-kh/2; if(px<0||py<0||px>=width||py>=height) continue;
            Complex v=0;
            for(int j=0;j<n;++j) for(int i=0;i<n;++i) v+=spectrum[j*n+i]*std::polar(1.,2*kPhaseFilterPi*(double(i*x+j*y)/n));
            const double win=window[y*kw+x]; const int p=py*width+px;
            numerator[p]+=v/double(n*n)*win+mean*win*win; denominator[p]+=win*win;
        }
    }
    auto out=input;
    for(std::size_t i=0;i<out.size();++i) if(denominator[i]>0) {
        const Complex v=numerator[i]/denominator[i];
        if(std::abs(v)>1e-12&&std::hypot(input[i].x,input[i].y)>1e-12) out[i]=make_float2(float(v.real()),float(v.imag()));
    }
    return out;
}
std::vector<Complex> cpuDct(const std::vector<Complex>& patch, int b, bool inverse) {
    std::vector<Complex> out(b*b);
    const auto a=[b](int k,int x){return std::sqrt((k?2.:1.)/b)*std::cos(kPhaseFilterPi*(2*x+1)*k/(2*b));};
    for(int y=0;y<b;++y) for(int x=0;x<b;++x) for(int j=0;j<b;++j) for(int i=0;i<b;++i)
        out[y*b+x]+=patch[j*b+i]*(inverse?a(j,y)*a(i,x):a(y,j)*a(x,i));
    return out;
}
double cpuI0(double x) { double sum=1, term=1; for(int k=1;k<40;++k) {term*=x*x/(4*k*k);sum+=term;} return sum; }
// Exact group-size=1 reference, including two-stage overlapping aggregation.
std::vector<float2> cpuBmSingleGroup(const std::vector<float2>& input,int width,int height,const ComplexBm3dOptions& b) {
    const int size=b.blockSize; auto basic=input,final=input;
    for(int stage=0;stage<2;++stage) {
        std::vector<Complex> numerator(input.size()); std::vector<double> denominator(input.size());
        const int columns=(width-size+b.blockStep-1)/b.blockStep+1, rows=(height-size+b.blockStep-1)/b.blockStep+1;
        for(int ry=0;ry<rows;++ry) for(int rx=0;rx<columns;++rx) {
            const int x=std::min(width-size,rx*b.blockStep),y=std::min(height-size,ry*b.blockStep);
            std::vector<Complex> noisy(size*size),pilot(size*size);
            for(int j=0;j<size;++j) for(int i=0;i<size;++i) {
                auto v=input[(y+j)*width+x+i],p=basic[(y+j)*width+x+i];
                noisy[j*size+i]=Complex(v.x,v.y); pilot[j*size+i]=Complex(p.x,p.y);
            }
            noisy=cpuDct(noisy,size,false); pilot=cpuDct(pilot,size,false); double energy=0;
            for(int k=0;k<size*size;++k) {
                const double gain=k==0?1:stage?std::norm(pilot[k])/(std::norm(pilot[k])+2*b.noiseSigma*b.noiseSigma)
                    :std::abs(noisy[k])>=b.hardThreshold*std::sqrt(2.)*b.noiseSigma?1:0;
                noisy[k]*=gain; energy+=stage?gain*gain:gain;
            }
            const auto patch=cpuDct(noisy,size,true);
            for(int j=0;j<size;++j) for(int i=0;i<size;++i) {
                const double xx=2.*i/(size-1)-1, yy=2.*j/(size-1)-1;
                const double weight=cpuI0(b.kaiserBeta*std::sqrt(std::max(0.,1-xx*xx)))
                    *cpuI0(b.kaiserBeta*std::sqrt(std::max(0.,1-yy*yy)))/std::pow(cpuI0(b.kaiserBeta),2)/energy;
                const int p=(y+j)*width+x+i; numerator[p]+=patch[j*size+i]*weight; denominator[p]+=weight;
            }
        }
        auto& out=stage?final:basic;
        for(std::size_t i=0;i<out.size();++i) if(denominator[i]>0) {auto v=numerator[i]/denominator[i];out[i]=make_float2(float(v.real()),float(v.imag()));}
    }
    return final;
}
std::vector<float2> untiledBm(const std::vector<float2>& input,int width,int height,
                            const PhaseEnhancementOptions& options,cudaStream_t stream) {
    const auto& b=options.bm3d; const int pixels=width*height, size=b.blockSize;
    const int count=(width-size+1)*(height-size+1), columns=(width-size+b.blockStep-1)/b.blockStep+1;
    const int refs=columns*((height-size+b.blockStep-1)/b.blockStep+1);std::string error;
    DeviceBuffer<float2> raw,noisy,pilot,basic,numerator,output;DeviceBuffer<float> denominator,spatial,group,window,sigma;
    DeviceBuffer<int> groups;DeviceBuffer<std::uint8_t> sizes;
    require(raw.allocate(pixels,&error)&&noisy.allocate(count*size*size,&error)&&pilot.allocate(count*size*size,&error)
        &&basic.allocate(pixels,&error)&&numerator.allocate(pixels,&error)&&output.allocate(pixels,&error)
        &&denominator.allocate(pixels,&error)&&spatial.allocate(80,&error)&&group.allocate(1365,&error)
        &&window.allocate(80,&error)&&sigma.allocate(1,&error)&&groups.allocate(refs*32,&error)&&sizes.allocate(refs,&error),error);
    cudaRequire(cudaMemcpyAsync(raw.data(),input.data(),pixels*sizeof(float2),cudaMemcpyHostToDevice,stream));
    csFixedNoiseKernel<<<1,1,0,stream>>>(float(b.noiseSigma),sigma.data());
    csBm3dMatricesKernel<<<6,256,0,stream>>>(spatial.data(),group.data(),window.data(),float(b.kaiserBeta));
    csBm3dFeaturesKernel<<<count,64,0,stream>>>(raw.data(),width,height,size,spatial.data(),noisy.data());
    for(int stage=0;stage<2;++stage) {
        if(stage)csBm3dFeaturesKernel<<<count,64,0,stream>>>(basic.data(),width,height,size,spatial.data(),pilot.data());
        csBm3dMatchKernel<<<(refs+3)/4,128,0,stream>>>(stage?pilot.data():noisy.data(),width,height,size,
            b.blockStep,b.searchStep,columns,refs,b.searchWindow/2,stage?b.maxGroupSizeWiener:b.maxGroupSizeHard,
            sigma.data(),float(stage?b.matchThresholdWienerFactor:b.matchThresholdHardFactor),float(stage?0:b.prefilterThreshold),groups.data(),sizes.data());
        cudaRequire(cudaMemsetAsync(numerator.data(),0,pixels*sizeof(float2),stream));cudaRequire(cudaMemsetAsync(denominator.data(),0,pixels*sizeof(float),stream));
        if(stage)csBm3dCollaborativeKernel<true><<<refs,64,0,stream>>>(noisy.data(),pilot.data(),groups.data(),sizes.data(),width,size,sigma.data(),0,
            spatial.data(),group.data(),window.data(),numerator.data(),denominator.data());
        else csBm3dCollaborativeKernel<false><<<refs,64,0,stream>>>(noisy.data(),nullptr,groups.data(),sizes.data(),width,size,sigma.data(),float(b.hardThreshold),
            spatial.data(),group.data(),window.data(),numerator.data(),denominator.data());
        csBm3dNormalizeKernel<<<(pixels+255)/256,256,0,stream>>>(raw.data(),numerator.data(),denominator.data(),pixels,stage?output.data():basic.data());
    }
    std::vector<float2> result(pixels);cudaRequire(cudaMemcpyAsync(result.data(),output.data(),pixels*sizeof(float2),cudaMemcpyDeviceToHost,stream));
    std::vector<std::uint8_t> selected(refs);
    cudaRequire(cudaMemcpyAsync(selected.data(),sizes.data(),refs*sizeof(std::uint8_t),cudaMemcpyDeviceToHost,stream));
    cudaRequire(cudaStreamSynchronize(stream));
    if(b.maxGroupSizeWiener==32&&b.searchWindow==25)
        require(*std::max_element(selected.begin(),selected.end())==32,"32-member group was not exercised");
    return result;
}
void testComplexFilters(cudaStream_t stream) {
    ComplexBm3dWorkspace bm; ComplexWffWorkspace wff;
    PhaseEnhancementOptions o; o.enableBm3d=true;o.enableWff=true;
    o.bm3d.inputSource=o.wff.inputSource=ComplexInputSource::RawComponents;
    o.bm3d.blockSize=4;o.bm3d.searchWindow=9;o.bm3d.blockStep=2;o.bm3d.searchStep=3;
    o.bm3d.maxGroupSizeHard=o.bm3d.maxGroupSizeWiener=1;o.bm3d.noiseSigma=.08;
    o.wff.sigmaX=o.wff.sigmaY=1;o.wff.truncate=2;o.wff.fftSize=16;o.wff.windowStep=3;o.wff.batchWindows=7;o.wff.noiseSigma=.08;
    std::vector<float2> input(9*7);
    for(int i=0;i<int(input.size());++i) input[i]=make_float2(float(.7+.15*std::sin(i*1.8)),float(.4+.1*std::cos(i*.8)));
    require(maximumError(complexFilter(input,9,7,o,bm,stream),cpuBmSingleGroup(input,9,7,o.bm3d))<3e-5,"BM3D independent two-stage DCT reference");
    require(maximumError(complexFilter(input,9,7,o,wff,stream),cpuWff(input,9,7,o.wff))<3e-5,"WFF independent complex DFT reference");
    o.wff.removeLocalMean=false;o.wff.preserveDc=false;o.wff.restrictFrequencies=true;
    o.wff.bands={{.2,2.9,-2.9,2.9},{-2.9,-.7,-2.9,-.2}};
    require(maximumError(complexFilter(input,9,7,o,wff,stream),cpuWff(input,9,7,o.wff))<3e-5,"complex asymmetric frequency-band union");
    o.wff.restrictFrequencies=false;o.wff.removeLocalMean=true;o.wff.preserveDc=true;
    std::cout<<"PASS BM3D CPU DCT / WFF CPU DFT, asymmetric bands, partial FFT batches\n";
    std::vector<float2> tiled(273*13);
    for(int i=0;i<int(tiled.size());++i) tiled[i]=make_float2(float(.7+.13*std::sin(i*1.71)),float(.4+.11*std::cos(i*.9)));
    require(maximumError(complexFilter(tiled,273,13,o,bm,stream),cpuBmSingleGroup(tiled,273,13,o.bm3d))<5e-5,"BM3D tile halo/seam versus untiled CPU reference");
    o.bm3d.maxGroupSizeHard=8;o.bm3d.maxGroupSizeWiener=16;
    require(maximumError(complexFilter(tiled,273,13,o,bm,stream),untiledBm(tiled,273,13,o,stream))<8e-5,"multi-member BM3D tile halo versus untiled GPU reference");
    o.bm3d.maxGroupSizeHard=o.bm3d.maxGroupSizeWiener=1;
    std::cout<<"PASS BM3D multiple tile seams versus independent untiled CPU reference\n";
    const auto original=o;
    for(bool isBm:{false,true}) {
        o=original; o.bm3d.maxGroupSizeHard=8;o.bm3d.maxGroupSizeWiener=16;
        const auto run=[&](const std::vector<float2>& v,int w,int h){return isBm?complexFilter(v,w,h,o,bm,stream):complexFilter(v,w,h,o,wff,stream);};
        std::vector<float2> constant(31*25,make_float2(.6F,.8F));
        require(maximumError(run(constant,31,25),constant)<1e-5,"complex constant drift");
        std::mt19937 rng(23); std::normal_distribution<float> noise(0,.08F);auto noisy=constant,rotated=constant;
        for(auto& v:noisy) {v.x+=noise(rng);v.y+=noise(rng);}
        const auto a=run(noisy,31,25); double before=0,after=0;
        for(int i=0;i<int(noisy.size());++i) {before+=std::pow(noisy[i].x-.6,2)+std::pow(noisy[i].y-.8,2);after+=std::pow(a[i].x-.6,2)+std::pow(a[i].y-.8,2);}
        require(after<before*.8,"complex filter did not reduce synthetic noise");
        const float c=std::cos(.71F),s=std::sin(.71F);
        for(int i=0;i<int(noisy.size());++i) rotated[i]=make_float2(c*noisy[i].x-s*noisy[i].y,s*noisy[i].x+c*noisy[i].y);
        auto expected=a;for(auto& v:expected) v=make_float2(c*v.x-s*v.y,s*v.x+c*v.y);
        require(maximumError(run(rotated,31,25),expected)<8e-5,"complex joint rotation equivariance");
        if(isBm)o.bm3d.inputSource=ComplexInputSource::NormalizedComponents;else o.wff.inputSource=ComplexInputSource::NormalizedComponents;
        const auto unit=run(noisy,31,25);auto scaled=noisy;
        for(int i=0;i<int(scaled.size());++i) {scaled[i].x*=1+i%7;scaled[i].y*=1+i%7;}
        auto restored=run(scaled,31,25);
        for(int i=0;i<int(restored.size());++i) {restored[i].x/=1+i%7;restored[i].y/=1+i%7;}
        require(maximumError(restored,unit)<8e-5,"complex normalized amplitude restoration");
        if(isBm)o.bm3d.automaticNoise=true;else o.wff.automaticNoise=true;
        const auto automatic=run(noisy,31,25);
        for(auto v:automatic) require(std::isfinite(v.x)&&std::isfinite(v.y),"automatic MAD nonfinite output");
        if(isBm) {o.bm3d.automaticNoise=false;o.bm3d.noiseSigma=0;} else {o.wff.automaticNoise=false;o.wff.noiseSigma=0;}
        const auto bypass=run(noisy,31,25);
        require(std::memcmp(bypass.data(),noisy.data(),noisy.size()*sizeof(float2))==0,"complex zero noise exact bypass");
        std::cout<<"PASS "<<(isBm?"BM3D":"WFF")<<" groups, noise reduction, C/S rotation, normalization, auto MAD, bypass\n";
    }
    o=original;o.wff.restrictFrequencies=true;o.wff.thresholdFactor=0;o.wff.noiseSigma=0;
    for(auto shape:std::array<std::pair<int,int>,4>{{{1,17},{17,1},{3,2},{9,7}}}) {
        std::vector<float2> v(shape.first*shape.second,make_float2(.3F,.7F));
        require(maximumError(complexFilter(v,shape.first,shape.second,o,wff,stream),v)<2e-6,"WFF FFT identity/degenerate dimensions");
    }
    o=original;o.bm3d.blockSize=8;o.bm3d.maxGroupSizeHard=16;o.bm3d.maxGroupSizeWiener=32;
    o.bm3d.searchWindow=25;o.bm3d.matchThresholdHardFactor=o.bm3d.matchThresholdWienerFactor=100;
    std::vector<float2> bigger(31*25);for(int i=0;i<int(bigger.size());++i)bigger[i]=make_float2(float(.6+.12*std::sin(i*1.1)),float(.8+.1*std::cos(i*1.7)));
    require(maximumError(complexFilter(bigger,31,25,o,bm,stream),untiledBm(bigger,31,25,o,stream))<8e-5,"8x8/32-member groups reference");
    o.bm3d.kaiserBeta=12;for(auto v:complexFilter(bigger,31,25,o,bm,stream))require(std::isfinite(v.x)&&std::isfinite(v.y),"large Kaiser beta");
    // Every interior sample is selected on this small image; compare independent MAD.
    DeviceBuffer<float2> samples;std::string noiseError;require(samples.allocate(bigger.size(),&noiseError),noiseError);
    cudaRequire(cudaMemcpyAsync(samples.data(),bigger.data(),bigger.size()*sizeof(float2),cudaMemcpyHostToDevice,stream));
    CsNoiseWorkspace estimate;require(estimate.resolve(samples.data(),31,25,true,0,0,stream,&noiseError),noiseError);
    float measured=0;cudaRequire(cudaMemcpyAsync(&measured,estimate.data(),sizeof(float),cudaMemcpyDeviceToHost,stream));cudaRequire(cudaStreamSynchronize(stream));
    double mad[2];for(int c=0;c<2;++c) {
        std::vector<double> values;for(int y=1;y<24;++y)for(int x=1;x<30;++x) {
            double v=0;for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx) {
                const auto p=bigger[(y+dy)*31+x+dx];v+=(dy?1:-2)*(dx?1:-2)*(c?p.y:p.x);
            } values.push_back(v);
        }
        const auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return v.size()%2?v[v.size()/2]:.5*(v[v.size()/2-1]+v[v.size()/2]);};
        const double center=median(values);for(auto& v:values)v=std::abs(v-center);mad[c]=median(values);
    }
    require(std::abs(measured-std::hypot(mad[0],mad[1])/(6*.6744897502*std::sqrt(2.)))<2e-6,"automatic complex MAD reference");
    o=original;auto invalid=input;invalid[6]=make_float2(0,0);invalid[18]=make_float2(std::numeric_limits<float>::quiet_NaN(),0);
    for(bool isBm:{false,true}) {
        const auto out=isBm?complexFilter(invalid,9,7,o,bm,stream):complexFilter(invalid,9,7,o,wff,stream);
        require(out[6].x==0&&out[6].y==0&&std::isnan(out[18].x),"complex invalid input fallback");
        for(int i=0;i<int(out.size());++i)if(i!=18)require(std::isfinite(out[i].x)&&std::isfinite(out[i].y),"nonfinite propagation");
    }
    std::cout<<"PASS 8x8/32-group BM3D, Kaiser, independent MAD, invalid inputs and degenerate WFF dimensions\n";
    std::string error; o.order[0]=PhaseEnhancementStage::Wff;
    require(!validatePhaseEnhancement(o,&error),"duplicate order accepted");o=original;o.wff.fftSize=16;o.wff.sigmaX=10;
    require(!validatePhaseEnhancement(o,&error),"undersized WFF FFT accepted");
}
void testPipelinePermutations(cudaStream_t stream, bool useDtcwt = false) {
    const int width=9,height=7,pixels=width*height;std::vector<float2> input(3*pixels);
    for(int i=0;i<int(input.size());++i) {float a=float(.04*(i%width)+.16*std::sin(i*1.7));input[i]=make_float2(2*std::cos(a),2*std::sin(a));}
    PhaseEnhancementOptions o;o.enableSwt=o.enableTv=o.enableBm3d=o.enableWff=true;o.swtLevels=1;o.swtStrength=.4;o.tvIterations=20;
    if(useDtcwt) { o.waveletMethod=WaveletMethod::Dtcwt; o.dtcwt.levels=3; }
    o.bm3d.blockSize=4;o.bm3d.searchWindow=9;o.bm3d.maxGroupSizeHard=4;o.bm3d.maxGroupSizeWiener=8;
    o.wff.sigmaX=o.wff.sigmaY=1;o.wff.truncate=2;o.wff.fftSize=16;o.wff.batchWindows=7;o.wff.windowStep=3;
    DeviceBuffer<float2> combined,reference;DeviceBuffer<float> phases;std::string error;
    require(combined.allocate(input.size(),&error)&&reference.allocate(input.size(),&error)&&phases.allocate(input.size(),&error),error);
    SwtWorkspace swt;TvWorkspace tv;ComplexBm3dWorkspace bm;ComplexWffWorkspace wff;DtcwtWorkspace dtcwt;
    std::array<int,4> order{{0,1,2,3}};std::vector<float2> first;
    int different=0;
    do {
        for(int i=0;i<4;++i)o.order[i]=static_cast<PhaseEnhancementStage>(order[i]);
        cudaRequire(cudaMemcpyAsync(combined.data(),input.data(),input.size()*sizeof(float2),cudaMemcpyHostToDevice,stream));
        cudaRequire(cudaMemcpyAsync(reference.data(),input.data(),input.size()*sizeof(float2),cudaMemcpyHostToDevice,stream));
        require(enhancePhaseComponents(combined.data(),phases.data(),width,height,o,swt,tv,bm,wff,stream,&error,&dtcwt),error);
        for(int stage:order) for(int f=0;f<3;++f) {
            auto* p=reference.data()+f*pixels;
            if(stage==0) {
                if(useDtcwt) require(dtcwt.filter(p,width,height,o,stream,&error),error);
                else {require(swt.initialize(width,height,o.swtLevels,&error,0,o.swtWavelet),error);require(swt.filter(p,o,stream,&error),error);}
            }
            if(stage==1)require(tv.filter(p,width,height,o,stream,&error),error);
            if(stage==2)require(bm.filter(p,width,height,o,stream,&error),error);
            if(stage==3)require(wff.filter(p,width,height,o,stream,&error),error);
        }
        std::vector<float2> a(input.size()),b(input.size());std::vector<float> recovered(input.size());
        cudaRequire(cudaMemcpyAsync(a.data(),combined.data(),a.size()*sizeof(float2),cudaMemcpyDeviceToHost,stream));
        cudaRequire(cudaMemcpyAsync(b.data(),reference.data(),b.size()*sizeof(float2),cudaMemcpyDeviceToHost,stream));
        cudaRequire(cudaMemcpyAsync(recovered.data(),phases.data(),recovered.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        cudaRequire(cudaStreamSynchronize(stream));require(maximumError(a,b)<8e-5,"selected pipeline order mismatch");
        if(first.empty())first=a;else if(maximumError(first,a)>1e-4)++different;
        for(int i=0;i<int(a.size());++i) {double p=std::atan2(a[i].y,a[i].x);if(p<0)p+=2*kPhaseFilterPi;require(std::abs(p-recovered[i])<1e-6,"premature phase recovery");}
    } while(std::next_permutation(order.begin(),order.end()));
    require(different>0,"all pipeline permutations had identical output");
    std::cout<<"PASS "<<(useDtcwt?"DTCWT":"SWT")<<" all 24 stage orders versus explicit GPU stages, final atan2, nonlinear order effect\n";
}

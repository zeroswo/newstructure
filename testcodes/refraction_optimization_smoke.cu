// Functional tests, not a dataset ablation. Compile with nvcc -std=c++17 -I
// modules/algorithm testcodes/refraction_optimization_smoke.cu -o <output>.
#include "threefrequencyfourstepcuda_p.h"
#include "rectifiedraymapping.h"
#include "glassrefraction.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace three_frequency_four_step_cuda {
struct DeviceCameraModel : RectifiedRayMapping { double rectificationH[9]; };
struct GlassDeviceModel { double normal[2][3]; double eta, thickness; bool enabled; };
__constant__ DeviceCameraModel g_cameraModels[2];
__constant__ GlassDeviceModel g_glassModel;
__constant__ double g_stereoRotationTranspose[9],g_stereoTranslation[3],g_leftRectificationRotation[9];
constexpr double kMaximumReconstructionDepth=2000;
__device__ float bilinearImageValue(const float* values,double x,double y,int width,int height)
{
    if(!isfinite(x)||!isfinite(y)||x<0||y<0||x>width-1||y>height-1)return nanf("");
    int ix=int(floor(x)),iy=int(floor(y)),jx=min(ix+1,width-1),jy=min(iy+1,height-1);
    double u=x-ix,v=y-iy,weights[4]={(1-u)*(1-v),u*(1-v),(1-u)*v,u*v};
    int indices[4]={iy*width+ix,iy*width+jx,jy*width+ix,jy*width+jx};double out=0;
    for(int k=0;k<4;++k)if(weights[k]>0){if(!isfinite(values[indices[k]]))return nanf("");out+=weights[k]*values[indices[k]];}
    return float(out);
}
__device__ std::uint32_t reserveCompactedIndices(std::uint32_t* count){return atomicAdd(count,1u);}
#include "refractiveoptimization.cuh"

__global__ void roundTrip(const float* x,const float* y,int width,int height,int* failures)
{
    for(int side=0;side<2;++side) {
        const double px=74.25,py=69.5;double o[3],v[3],p[3],q[2];
        if(!refractiveRay(side,px,py,x,y,width,height,o,v)){atomicAdd(failures,1);continue;}
        for(int k=0;k<3;++k)p[k]=o[k]+150*v[k];
        if(!refractiveProject(p,side,q)||fabs(q[0]-px)>1e-5||fabs(q[1]-py)>1e-5)atomicAdd(failures,1);
    }
}

__global__ void integerSupport(RefractiveFields fields,int* failures)
{
    RefractiveOptimizationOptions options;double code[2];
    const double integerPixel[2]={74,69},nearInteger[2]={74-1e-10,69+1e-10},fractional[2]={74.25,69.25};
    if(!refractiveSample(fields,0,integerPixel,options,code)||fabs(code[0]-500)>1e-12)atomicAdd(failures,1);
    if(!refractiveSample(fields,0,nearInteger,options,code)||fabs(code[0]-500)>1e-12)atomicAdd(failures,1);
    if(refractiveSample(fields,0,fractional,options,code))atomicAdd(failures,1);
}

__global__ void retainAcceptedStepAtBoundary(RefractiveFields fields, int* failures)
{
    const double anchors[2][2] = {{64, 64}, {44, 64}};
    const double target[2] = {55, 0};
    const double origin[3] = {0, 0, 0};
    const double direction[3] = {0, 0, 1};
    RefractiveOptimizationOptions options;
    options.maximumPixelOffset = 10;
    options.maximumIterations = 2;

    // At Z=105 the right projection is x=44.95, and at Z=110 it is
    // x=45.82. The latter falls outside the ROI (last column x=45).
    double point[3] = {0, 0, 100};
    if (!refractiveOptimize(fields, point, anchors, target, 0, origin, direction, options)
        || fabs(point[2] - 105) > 1e-9) {
        atomicAdd(failures, 1);
    }

    options.maximumIterations = 1;
    point[2] = 105;
    if (refractiveOptimize(fields, point, anchors, target, 0, origin, direction, options)) {
        // An invalid first trial must not make an untouched seed a success.
        atomicAdd(failures, 1);
    }
    point[2] = 100;
    if (refractiveOptimize(fields, point, anchors, target, 0, origin, direction, options)) {
        // A normal iteration limit with valid support still requires convergence.
        atomicAdd(failures, 1);
    }
}
}

void check(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));}
template<class T> T* upload(const std::vector<T>& values){T* out;check(cudaMalloc(&out,values.size()*sizeof(T)));check(cudaMemcpy(out,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice));return out;}

int main()
{
    using namespace three_frequency_four_step_cuda;
    try {
        constexpr int w=128,h=128,count=w*h;
        DeviceCameraModel cameras[2]{};
        for(auto& c:cameras){c.fx=c.fy=100;c.cx=c.cy=64;c.inverseRectificationH[0]=c.inverseRectificationH[4]=.01;
            c.inverseRectificationH[2]=c.inverseRectificationH[5]=-.64;c.inverseRectificationH[8]=1;}
        const double angle=.05,c=cos(angle),s=sin(angle);
        const double rotationT[9]={c,0,-s,0,1,0,s,0,c},translation[3]={-20,0,0},identity[9]={1,0,0,0,1,0,0,0,1};
        GlassDeviceModel glass{};glass.eta=1/1.4585;glass.thickness=10;glass.enabled=true;
        const double normal[3]={-.1,.1,sqrt(.98)};
        for(int k=0;k<3;++k){glass.normal[0][k]=normal[k];for(int j=0;j<3;++j)glass.normal[1][k]+=rotationT[j*3+k]*normal[j];}
        check(cudaMemcpyToSymbol(g_cameraModels,cameras,sizeof(cameras)));
        check(cudaMemcpyToSymbol(g_glassModel,&glass,sizeof(glass)));
        check(cudaMemcpyToSymbol(g_stereoRotationTranspose,rotationT,sizeof(rotationT)));
        check(cudaMemcpyToSymbol(g_stereoTranslation,translation,sizeof(translation)));
        check(cudaMemcpyToSymbol(g_leftRectificationRotation,identity,sizeof(identity)));
        std::vector<float> rectX(count),rectY(count),codeX[2],codeY[2];
        for(int side=0;side<2;++side){codeX[side].resize(count);codeY[side].resize(count);
            glassrefraction::Plate plate;plate.eta=glass.eta;plate.thickness=glass.thickness;
            for(int k=0;k<3;++k)plate.normal[k]=glass.normal[side][k];
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){int i=y*w+x;rectX[i]=float(x);rectY[i]=float(y);
                double v[3]={(x-64)/100.,(y-64)/100.,1},o[3];double n=sqrt(v[0]*v[0]+v[1]*v[1]+1);
                for(auto& value:v)value/=n;
                if(!glassrefraction::emergentRay(plate,v,o)){codeX[side][i]=codeY[side][i]=NAN;continue;}
                if(side){double a[3],b[3];glassrefraction::transformToLeft(rotationT,translation,o,a);glassrefraction::applyMatrix3(rotationT,v,b);
                    for(int k=0;k<3;++k){o[k]=a[k];v[k]=b[k];}}
                const double distance=(120-o[2])/v[2];
                codeX[side][i]=float(500+o[0]+distance*v[0]);codeY[side][i]=float(500+o[1]+distance*v[1]);
            }}
        float* dx=upload(rectX);float* dy=upload(rectY);
        int* failures=upload(std::vector<int>(1,0));
        roundTrip<<<1,1>>>(dx,dy,w,h,failures);check(cudaDeviceSynchronize());int fail=0;check(cudaMemcpy(&fail,failures,sizeof(int),cudaMemcpyDeviceToHost));
        if(fail)throw std::runtime_error("refractive ray/projection round trip failed");
        for(auto& camera:cameras){camera.distortion[0]=.2;camera.distortion[1]=.05;camera.distortion[2]=.001;camera.distortion[3]=-.002;}
        check(cudaMemcpyToSymbol(g_cameraModels,cameras,sizeof(cameras)));
        roundTrip<<<1,1>>>(dx,dy,w,h,failures);check(cudaDeviceSynchronize());check(cudaMemcpy(&fail,failures,sizeof(int),cudaMemcpyDeviceToHost));
        if(fail)throw std::runtime_error("distorted camera round trip failed");
        for(auto& camera:cameras)for(auto& value:camera.distortion)value=0;
        check(cudaMemcpyToSymbol(g_cameraModels,cameras,sizeof(cameras)));
        std::vector<float> isolated(count,NAN);isolated[69*w+74]=500;
        float* isolatedMap=upload(isolated);RefractiveFields isolatedFields{};
        isolatedFields.x[0]=isolatedFields.y[0]=isolatedMap;isolatedFields.region[0]=ImageRegion{0,0,w,h};
        integerSupport<<<1,1>>>(isolatedFields,failures);check(cudaDeviceSynchronize());check(cudaMemcpy(&fail,failures,sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaFree(isolatedMap));if(fail)throw std::runtime_error("zero-weight NaN support regression failed");
        // Coarse phase nearest neighbor gives a deterministic seed on a known plane.
        const int left=69*w+74;int right=-1;double best=1e30;
        for(int j=0;j<count;++j){double a=codeX[0][left]-codeX[1][j],b=codeY[0][left]-codeY[1][j];
            if(a*a+b*b<best){best=a*a+b*b;right=j;}}
        std::vector<std::int32_t> forward(count,-1),reverse(count,-1);forward[left]=right;reverse[right]=left;
        auto* df=upload(forward);auto* dr=upload(reverse);RefractiveFields fields{};
        for(int side=0;side<2;++side){fields.x[side]=upload(codeX[side]);fields.y[side]=upload(codeY[side]);fields.region[side]=ImageRegion{0,0,w,h};}
        Point3D* points;check(cudaMalloc(&points,count*sizeof(Point3D)));
        auto* counts=upload(std::vector<std::uint32_t>(2,0));
        for(auto method:{SubpixelRefinementMethod::RefractedRayDistance,SubpixelRefinementMethod::BidirectionalRayMean}) {
            check(cudaMemset(counts,0,2*sizeof(std::uint32_t)));RefractiveOptimizationOptions options;options.maximumPixelOffset=2;options.maximumIterations=80;
            optimizeRefractedMatchesKernel<<<(count+127)/128,128>>>(df,dr,fields,dx,dy,dx,dy,w,h,count,method,options,points,counts,nullptr,nullptr,counts+1);
            check(cudaDeviceSynchronize());std::uint32_t n[2];check(cudaMemcpy(n,counts,sizeof(n),cudaMemcpyDeviceToHost));
            Point3D point{};if(n[0])check(cudaMemcpy(&point,points,sizeof(point),cudaMemcpyDeviceToHost));
            if(n[0]!=1||n[1]!=1||fabs(point.z-120)>.05) {std::printf("method=%d count=%u z=%.9g\n",int(method),n[0],point.z);throw std::runtime_error("solver functional check failed");}
        }
        auto* diagnostics=upload(std::vector<std::uint32_t>(kRefractiveDiagnosticCount,0));
        const auto checkStage=[&](std::uint32_t rayCount,std::uint32_t symmetricCount) {
            check(cudaMemset(counts,0,2*sizeof(std::uint32_t)));
            check(cudaMemset(diagnostics,0,kRefractiveDiagnosticCount*sizeof(std::uint32_t)));
            optimizeRefractedMatchesKernel<<<(count+127)/128,128>>>(df,nullptr,fields,dx,dy,dx,dy,w,h,count,
                SubpixelRefinementMethod::SymmetricRefractedLM,RefractiveOptimizationOptions{},
                points,counts,nullptr,nullptr,counts+1,diagnostics);
            check(cudaDeviceSynchronize());
            std::uint32_t n[2],d[kRefractiveDiagnosticCount];
            check(cudaMemcpy(n,counts,sizeof(n),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(d,diagnostics,sizeof(d),cudaMemcpyDeviceToHost));
            Point3D point{};
            if(n[0])check(cudaMemcpy(&point,points,sizeof(point),cudaMemcpyDeviceToHost));
            if(n[0]!=1||n[1]!=rayCount||d[3]!=rayCount||d[6]!=symmetricCount||!std::isfinite(point.z)
                || (rayCount && fabs(point.z-120)>.05)) {
                std::printf("expected ray=%u symmetric=%u, output=%u refined=%u ray=%u symmetric=%u z=%.9g\n",
                    rayCount,symmetricCount,n[0],n[1],d[3],d[6],point.z);
                throw std::runtime_error("staged refinement or fallback failed");
            }
        };
        checkStage(1,1);
        // Give a distant alias the same phase. Its reciprocal association fails,
        // so a retry must recover the original candidate without emitting twice.
        const int alias=right+6*w;
        for (int axis=0; axis<2; ++axis) {
            auto* map=const_cast<float*>(axis==0?fields.x[1]:fields.y[1]);
            const float value=axis==0?codeX[0][left]:codeY[0][left];
            check(cudaMemcpy(map+alias,&value,sizeof(value),cudaMemcpyHostToDevice));
        }
        auto* offsets=upload(std::vector<std::uint32_t>{0,2});
        auto* indices=upload(std::vector<std::uint32_t>{static_cast<std::uint32_t>(alias),static_cast<std::uint32_t>(right)});
        const RefractiveCandidateGrid grid{offsets,indices,{0.0,0.0},{1024.0,1024.0},{1,1},{1,1},{3.5,3.5}};
        const auto checkCandidates=[&](int first,std::uint32_t expectedChanges) {
            check(cudaMemcpy(df+left,&first,sizeof(first),cudaMemcpyHostToDevice));
            check(cudaMemset(counts,0,2*sizeof(std::uint32_t)));
            check(cudaMemset(diagnostics,0,kRefractiveDiagnosticCount*sizeof(std::uint32_t)));
            optimizeRefractedMatchesKernel<<<(count+127)/128,128>>>(df,dr,fields,dx,dy,dx,dy,w,h,count,
                SubpixelRefinementMethod::SymmetricRefractedLM,RefractiveOptimizationOptions{},
                points,counts,nullptr,nullptr,counts+1,diagnostics,grid);
            check(cudaDeviceSynchronize());
            std::uint32_t d[kRefractiveDiagnosticCount];
            int selected=-1;
            check(cudaMemcpy(d,diagnostics,sizeof(d),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&selected,df+left,sizeof(selected),cudaMemcpyDeviceToHost));
            if (selected!=right || d[9]!=1 || d[kCoarseCandidateRetries]!=1
                || d[kCoarseCandidateReplacements]!=expectedChanges || d[kCoarseCandidateRescues]!=expectedChanges)
                throw std::runtime_error("coarse alternative recovery or fallback failed");
        };
        checkCandidates(alias,1);
        checkCandidates(right,0);
        check(cudaFree(offsets));
        check(cudaFree(indices));
        // A flat left phase field removes the independent information needed by
        // symmetric refinement. The right gradients still constrain the ray.
        const std::vector<float> flatLeftX(count,codeX[0][left]),flatLeftY(count,codeY[0][left]);
        check(cudaMemcpy(const_cast<float*>(fields.x[0]),flatLeftX.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaMemcpy(const_cast<float*>(fields.y[0]),flatLeftY.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        checkStage(1,0);
        check(cudaMemcpy(const_cast<float*>(fields.x[1]),flatLeftX.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaMemcpy(const_cast<float*>(fields.y[1]),flatLeftY.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        checkStage(0,0);
        check(cudaFree(diagnostics));
        // A failed reciprocal association must be rejected even inside valid maps.
        check(cudaMemset(dr,255,count*sizeof(std::int32_t)));
        refractiveReciprocalKernel<<<(count+127)/128,128>>>(df,dr,count,fields.region[0],fields.region[1],1,nullptr);
        check(cudaDeviceSynchronize());std::int32_t rejected;check(cudaMemcpy(&rejected,df+left,sizeof(rejected),cudaMemcpyDeviceToHost));
        if(rejected!=-1)throw std::runtime_error("reciprocal rejection failed");
        const double axialTranslation[3] = {-20, 0, 0};
        check(cudaMemcpyToSymbol(g_stereoRotationTranspose, identity, sizeof(identity)));
        check(cudaMemcpyToSymbol(g_stereoTranslation, axialTranslation, sizeof(axialTranslation)));
        glass.eta = 1;
        glass.thickness = 0;
        check(cudaMemcpyToSymbol(g_glassModel, &glass, sizeof(glass)));
        std::vector<float> rowX(46), rowY(46, 0);
        for (int x = 0; x < 46; ++x) rowX[x] = float(x);
        RefractiveFields edge{};
        edge.x[1] = upload(rowX);
        edge.y[1] = upload(rowY);
        edge.region[1] = ImageRegion{0, 64, 46, 1};
        retainAcceptedStepAtBoundary<<<1,1>>>(edge, failures);
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(&fail, failures, sizeof(fail), cudaMemcpyDeviceToHost));
        check(cudaFree(const_cast<float*>(edge.x[1])));
        check(cudaFree(const_cast<float*>(edge.y[1])));
        if(fail)throw std::runtime_error("last accepted point at the ROI boundary was not handled correctly");
        check(cudaFree(dx));check(cudaFree(dy));check(cudaFree(df));check(cudaFree(dr));check(cudaFree(failures));check(cudaFree(counts));check(cudaFree(points));
        for(int side=0;side<2;++side){check(cudaFree(const_cast<float*>(fields.x[side])));check(cudaFree(const_cast<float*>(fields.y[side])));}
        std::puts("PASS: refractive projection, staged refinement and fallback, reciprocal rejection, and ROI-boundary rollback");
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}

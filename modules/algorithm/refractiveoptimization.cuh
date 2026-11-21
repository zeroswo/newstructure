// Included inside the CUDA backend namespace, after the legacy triangulation.
// Experimental solvers share decoded maps and calibration with the baseline.
#ifndef REFRACTIVEOPTIMIZATION_CUH
#define REFRACTIVEOPTIMIZATION_CUH

__device__ double refractiveLength(const double a[3])
{ return sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]); }

__device__ bool refractiveRay(int side, double x, double y,
    const float* rectX, const float* rectY, int width, int height,
    double origin[3], double direction[3])
{
    // Invert physical camera distortion directly in double precision. A float
    // rectification-LUT round trip moves an integer anchor across a NaN cell
    // boundary and incorrectly rejects otherwise valid phase observations.
    const auto& camera = g_cameraModels[side];
    const double yd = (y-camera.cy)/camera.fy;
    const double xd = (x-camera.cx-camera.skew*yd)/camera.fx;
    double u=xd,v=yd;
    bool inverseConverged=false;
    for(int iteration=0;iteration<30;++iteration) {
        const double r2=u*u+v*v;
        const double radial=1+camera.distortion[0]*r2+camera.distortion[1]*r2*r2+camera.distortion[4]*r2*r2*r2;
        const double slope=camera.distortion[0]+2*camera.distortion[1]*r2+3*camera.distortion[4]*r2*r2;
        const double p1=camera.distortion[2],p2=camera.distortion[3];
        const double rx=u*radial+2*p1*u*v+p2*(r2+2*u*u)-xd;
        const double ry=v*radial+p1*(r2+2*v*v)+2*p2*u*v-yd;
        if(max(fabs(rx),fabs(ry))<1e-14) { inverseConverged=true; break; }
        const double a=radial+2*u*u*slope+2*p1*v+6*p2*u;
        const double b=2*u*v*slope+2*p1*u+2*p2*v;
        const double d=radial+2*v*v*slope+6*p1*v+2*p2*u;
        const double determinant=a*d-b*b;
        if(!isfinite(determinant)||fabs(determinant)<1e-16)return false;
        u-=(d*rx-b*ry)/determinant;
        v-=(a*ry-b*rx)/determinant;
    }
    if(!inverseConverged)return false;
    const double length=sqrt(u*u+v*v+1);
    if(!isfinite(length))return false;
    direction[0]=u/length;direction[1]=v/length;direction[2]=1/length;
    glassrefraction::Plate plate;
    plate.eta = g_glassModel.eta; plate.thickness = g_glassModel.thickness;
    for (int k=0;k<3;++k) plate.normal[k] = g_glassModel.normal[side][k];
    if (!glassrefraction::emergentRay(plate, direction, origin)) return false;
    if (side == 1) {
        double o[3], v[3];
        glassrefraction::transformToLeft(g_stereoRotationTranspose, g_stereoTranslation, origin, o);
        glassrefraction::applyMatrix3(g_stereoRotationTranspose, direction, v);
        for (int k=0;k<3;++k) { origin[k]=o[k]; direction[k]=v[k]; }
    }
    return true;
}

// Invert the axial-camera line X=s(v)n+tau*v. This fixed-point inversion is
// verified by its final perpendicular line error; it is NOT pinhole projection.
__device__ bool refractiveProject(const double point[3], int side, double pixel[2])
{
    double p[3];
    for (int k=0;k<3;++k) {
        p[k] = side == 0 ? point[k] : g_stereoTranslation[k];
        if (side == 1) for(int j=0;j<3;++j) p[k] += g_stereoRotationTranspose[j*3+k]*point[j];
    }
    if (!isfinite(p[2]) || p[2] <= 0.0) return false;
    const double* n = g_glassModel.normal[side];
    double v[3] = {p[0],p[1],p[2]};
    double length = refractiveLength(v);
    if (!isfinite(length) || length <= 1e-12) return false;
    for(int k=0;k<3;++k) v[k]/=length;
    double shift = 0.0;
    for(int iteration=0;iteration<30;++iteration) {
        const double c1=v[0]*n[0]+v[1]*n[1]+v[2]*n[2];
        if (c1 <= 0.0) return false;
        const double c2=sqrt(1-g_glassModel.eta*g_glassModel.eta*(1-c1*c1));
        shift=g_glassModel.thickness*(1-g_glassModel.eta*c1/c2);
        double next[3]={p[0]-shift*n[0],p[1]-shift*n[1],p[2]-shift*n[2]};
        length=refractiveLength(next);
        if (!isfinite(length) || length <= 1e-12) return false;
        double change=0;
        for(int k=0;k<3;++k) { next[k]/=length; change+=fabs(next[k]-v[k]); v[k]=next[k]; }
        if(change<1e-13) break;
    }
    const double c1=v[0]*n[0]+v[1]*n[1]+v[2]*n[2];
    shift=g_glassModel.thickness*(1-g_glassModel.eta*c1/sqrt(1-g_glassModel.eta*g_glassModel.eta*(1-c1*c1)));
    double w[3]={p[0]-shift*n[0],p[1]-shift*n[1],p[2]-shift*n[2]};
    const double along=w[0]*v[0]+w[1]*v[1]+w[2]*v[2];
    for(int k=0;k<3;++k) w[k]-=along*v[k];
    if(along<=0 || refractiveLength(w)>1e-9*refractiveLength(p) || v[2]<=1e-12) return false;
    const auto& camera=g_cameraModels[side];
    const double x=v[0]/v[2], y=v[1]/v[2], r2=x*x+y*y;
    const double radial=1+camera.distortion[0]*r2+camera.distortion[1]*r2*r2+camera.distortion[4]*r2*r2*r2;
    const double xd=x*radial+2*camera.distortion[2]*x*y+camera.distortion[3]*(r2+2*x*x);
    const double yd=y*radial+camera.distortion[2]*(r2+2*y*y)+2*camera.distortion[3]*x*y;
    pixel[0]=camera.fx*xd+camera.skew*yd+camera.cx;
    pixel[1]=camera.fy*yd+camera.cy;
    return isfinite(pixel[0]) && isfinite(pixel[1]);
}

struct RefractiveFields {
    const float* x[2]; const float* y[2]; ImageRegion region[2];
};

__device__ bool refractiveSample(const RefractiveFields& fields, int side,
    const double pixel[2], const RefractiveOptimizationOptions& options, double code[2])
{
    const auto region=fields.region[side];
    double x=pixel[0]-region.x, y=pixel[1]-region.y;
    if(!isfinite(x)||!isfinite(y))return false;
    // Numerical projection noise must not turn an exact integer sample into
    // an interpolation involving zero-support NaNs on the other side.
    if(fabs(x-round(x))<1e-7)x=round(x);
    if(fabs(y-round(y))<1e-7)y=round(y);
    if(x<0||y<0||x>region.width-1||y>region.height-1) return false;
    const int ix=static_cast<int>(floor(x)), iy=static_cast<int>(floor(y));
    const int jx=min(ix+1,region.width-1),jy=min(iy+1,region.height-1);
    const int indices[4]={iy*region.width+ix,iy*region.width+jx,
        jy*region.width+ix,jy*region.width+jx};
    const double u=x-ix,v=y-iy;
    const double weights[4]={(1-u)*(1-v),u*(1-v),(1-u)*v,u*v};
    for(int d=0;d<2;++d) {
        const float* map=d==0?fields.x[side]:fields.y[side];
        double lo=DBL_MAX, hi=-DBL_MAX;code[d]=0;
        for(int k=0;k<4;++k) {
            if(weights[k]<=0)continue;
            const double value=map[indices[k]];
            if(!isfinite(value)) return false;
            lo=min(lo,value);hi=max(hi,value);code[d]+=weights[k]*value;
        }
        if(hi-lo>options.maximumCoordinateJump) return false;
    }
    return true;
}

__device__ bool refractiveResidual(const RefractiveFields& fields, const double point[3],
    const double anchors[2][2], const double target[2], int fixedSide,
    const RefractiveOptimizationOptions& options, double residual[4], double* cost)
{
    *cost=0.0;
    int row=0;
    for(int side=0;side<2;++side) {
        if(side==fixedSide) continue;
        double pixel[2],code[2];
        if(!refractiveProject(point,side,pixel)
            ||fabs(pixel[0]-anchors[side][0])>options.maximumPixelOffset
            ||fabs(pixel[1]-anchors[side][1])>options.maximumPixelOffset
            ||!refractiveSample(fields,side,pixel,options,code)) return false;
        // Fixed-side objective uses the noise of the phase difference. Symmetric
        // objective has four residuals about one fixed arithmetic-mean code.
        const double sigma=fixedSide>=0?sqrt(options.leftPhaseSigma*options.leftPhaseSigma
            +options.rightPhaseSigma*options.rightPhaseSigma)
            :(side==0?options.leftPhaseSigma:options.rightPhaseSigma);
        for(int d=0;d<2;++d) {
            residual[row]=(code[d]-target[d])/sigma;
            *cost+=residual[row]*residual[row]; ++row;
        }
    }
    return isfinite(*cost);
}

__device__ bool refractiveSolve3(double matrix[3][3], double rhs[3], double result[3])
{
    for(int k=0;k<3;++k) {
        int pivot=k;for(int j=k+1;j<3;++j) if(fabs(matrix[j][k])>fabs(matrix[pivot][k])) pivot=j;
        if(!isfinite(matrix[pivot][k])||fabs(matrix[pivot][k])<1e-20) return false;
        if(pivot!=k) {for(int j=0;j<3;++j){double t=matrix[k][j];matrix[k][j]=matrix[pivot][j];matrix[pivot][j]=t;}
            double t=rhs[k];rhs[k]=rhs[pivot];rhs[pivot]=t;}
        for(int i=k+1;i<3;++i) {const double ratio=matrix[i][k]/matrix[k][k];
            for(int j=k;j<3;++j) matrix[i][j]-=ratio*matrix[k][j];rhs[i]-=ratio*rhs[k];}
    }
    for(int i=2;i>=0;--i){double v=rhs[i];for(int j=i+1;j<3;++j)v-=matrix[i][j]*result[j];result[i]=v/matrix[i][i];if(!isfinite(result[i]))return false;}
    return true;
}

__device__ bool refractiveFailure(std::uint32_t* diagnostics, int reason)
{ if(diagnostics) atomicAdd(diagnostics+reason,1u); return false; }

// fixedSide >=0: one scalar ray distance. fixedSide==-1: three world coordinates.
__device__ bool refractiveOptimize(const RefractiveFields& fields, double point[3],
    const double anchors[2][2], const double target[2], int fixedSide,
    const double origin[3], const double direction[3], const RefractiveOptimizationOptions& options,
    std::uint32_t* diagnostics = nullptr)
{
    const int dimensions=fixedSide>=0?1:3, rows=fixedSide>=0?2:4;
    double distance=0;
    if(fixedSide>=0) {for(int k=0;k<3;++k)distance+=(point[k]-origin[k])*direction[k];
        if(distance<=0)return refractiveFailure(diagnostics,10);for(int k=0;k<3;++k)point[k]=origin[k]+distance*direction[k];}
    double residual[4],cost;
    if(!refractiveResidual(fields,point,anchors,target,fixedSide,options,residual,&cost)) {
        // The closest-ray initializer can land inside a phase-mask hole. Find
        // a feasible start ON the same ray, keeping all pixel/support bounds.
        // No invalid phase is filled and no acceptance threshold is relaxed.
        if(fixedSide<0)return refractiveFailure(diagnostics,11);
        if(diagnostics)atomicAdd(diagnostics+17,1u);
        double bestCost=DBL_MAX,bestDistance=distance,bestPoint[3],bestResidual[4];
        for(int sample=0;sample<options.initialSearchSamples;++sample) {
            const double offset=options.initialSearchSamples==1?0.0:options.initialSearchRadius
                *(2.0*sample/(options.initialSearchSamples-1)-1.0);
            const double trialDistance=distance+offset;
            if(trialDistance<=0)continue;
            double trial[3],trialResidual[4],trialCost;
            for(int k=0;k<3;++k)trial[k]=origin[k]+trialDistance*direction[k];
            if(refractiveResidual(fields,trial,anchors,target,fixedSide,options,trialResidual,&trialCost)
                &&trialCost<bestCost) {
                bestCost=trialCost;bestDistance=trialDistance;
                for(int k=0;k<3;++k)bestPoint[k]=trial[k];
                for(int row=0;row<rows;++row)bestResidual[row]=trialResidual[row];
            }
        }
        if(bestCost==DBL_MAX)return refractiveFailure(diagnostics,11);
        distance=bestDistance;cost=bestCost;
        for(int k=0;k<3;++k)point[k]=bestPoint[k];
        for(int row=0;row<rows;++row)residual[row]=bestResidual[row];
        if(diagnostics)atomicAdd(diagnostics+18,1u);
    }
    double damping=options.initialDamping;
    bool converged=false;
    bool acceptedStep=false;
    bool invalidTrialSinceAcceptance=false;
    for(int iteration=0;iteration<options.maximumIterations&&!converged;++iteration) {
        double jacobian[4][3]{};
        bool derivatives=true;
        for(int d=0;d<dimensions;++d) {
            double plus[3],minus[3],rp[4],rm[4],cp,cm;
            for(int k=0;k<3;++k) {
                const double step=options.differenceStep*(fixedSide>=0?direction[k]:(k==d?1.0:0.0));
                plus[k]=point[k]+step;minus[k]=point[k]-step;
            }
            const bool vp=refractiveResidual(fields,plus,anchors,target,fixedSide,options,rp,&cp);
            const bool vm=refractiveResidual(fields,minus,anchors,target,fixedSide,options,rm,&cm);
            if(!vp&&!vm) {derivatives=false;break;}
            for(int row=0;row<rows;++row)jacobian[row][d]=vp&&vm?(rp[row]-rm[row])/(2*options.differenceStep)
                :vp?(rp[row]-residual[row])/options.differenceStep:(residual[row]-rm[row])/options.differenceStep;
        }
        if(!derivatives) {
            return acceptedStep || refractiveFailure(diagnostics,12);
        }
        double hessian[3][3]{},gradient[3]{},delta[3]{};
        for(int i=0;i<dimensions;++i)for(int row=0;row<rows;++row) {
            gradient[i]-=jacobian[row][i]*residual[row];
            for(int j=0;j<dimensions;++j)hessian[i][j]+=jacobian[row][i]*jacobian[row][j];
        }
        if(dimensions==1) {
            if(hessian[0][0]<1e-16)return refractiveFailure(diagnostics,13);
        }else{
            const double determinant=hessian[0][0]*(hessian[1][1]*hessian[2][2]-hessian[1][2]*hessian[2][1])
                -hessian[0][1]*(hessian[1][0]*hessian[2][2]-hessian[1][2]*hessian[2][0])
                +hessian[0][2]*(hessian[1][0]*hessian[2][1]-hessian[1][1]*hessian[2][0]);
            const double diagonalProduct=hessian[0][0]*hessian[1][1]*hessian[2][2];
            if(!isfinite(determinant)||diagonalProduct<=1e-30||determinant<=1e-10*diagonalProduct)return refractiveFailure(diagnostics,13);
        }
        double gradientMax=0;for(int i=0;i<dimensions;++i)gradientMax=max(gradientMax,fabs(gradient[i]));
        if(cost<1e-16||gradientMax<1e-10){converged=true;break;}
        for(int i=0;i<dimensions;++i)hessian[i][i]+=damping*max(hessian[i][i],1e-12);
        if(dimensions==1)delta[0]=gradient[0]/hessian[0][0];
        else if(!refractiveSolve3(hessian,gradient,delta))return refractiveFailure(diagnostics,14);
        double stepLength=dimensions==1?fabs(delta[0]):refractiveLength(delta);
        // A tiny damped step alone is NOT evidence of convergence.
        const double scale=min(1.0,options.maximumStep/max(stepLength,1e-30));
        for(int d=0;d<dimensions;++d)delta[d]*=scale;
        stepLength*=scale;
        double proposed[3];
        for(int k=0;k<3;++k)proposed[k]=point[k]+(dimensions==1?delta[0]*direction[k]:delta[k]);
        double nextResidual[4],nextCost;
        const bool valid=(dimensions!=1||distance+delta[0]>0)
            &&refractiveResidual(fields,proposed,anchors,target,fixedSide,options,nextResidual,&nextCost);
        if(valid&&nextCost<=cost) {
            const double decrease=cost-nextCost;
            for(int k=0;k<3;++k)point[k]=proposed[k];
            for(int row=0;row<rows;++row)residual[row]=nextResidual[row];
            cost=nextCost;if(dimensions==1)distance+=delta[0];
            acceptedStep=true;
            invalidTrialSinceAcceptance=false;
            converged=stepLength<options.stepTolerance||cost<1e-16||decrease<1e-14;
            damping=max(1e-12,damping/3);
        } else {
            invalidTrialSinceAcceptance = invalidTrialSinceAcceptance || !valid;
            damping *= 10;
            if (damping > 1e12) {
                return (acceptedStep && invalidTrialSinceAcceptance) || refractiveFailure(diagnostics,15);
            }
        }
    }
    // Invalid trials never overwrite point. If sampling constraints cut the
    // iterations short, return the last accepted point for final validation.
    return converged || (acceptedStep && invalidTrialSinceAcceptance) || refractiveFailure(diagnostics,16);
}

__device__ bool refractiveReciprocalValid(std::size_t left, int right, const std::int32_t* reverse,
    int width, int radius)
{
    if (!reverse) return true;
    const int back=reverse[right];
    return back>=0&&abs(back%width-static_cast<int>(left%width))<=radius
        &&abs(back/width-static_cast<int>(left/width))<=radius;
}

__global__ void refractiveReciprocalKernel(std::int32_t* forward, const std::int32_t* reverse,
    std::size_t count, ImageRegion left, ImageRegion right, int radius, float* costs)
{
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count||forward[i]<0)return;
    if(!refractiveReciprocalValid(i,forward[i],reverse,left.width,radius)) {
        forward[i]=-1;if(costs)costs[i]=FLT_MAX;
    }
}

__device__ bool refractiveOutputPoint(const double point[3], Point3D& output,
    bool limitDepth = true)
{
    double rectified[3];
    glassrefraction::applyMatrix3(g_leftRectificationRotation,point,rectified);
    if(!isfinite(rectified[0])||!isfinite(rectified[1])||!isfinite(rectified[2])
        ||rectified[2]<=0||(limitDepth&&rectified[2]>kMaximumReconstructionDepth))return false;
    output=Point3D{float(rectified[0]),float(rectified[1]),float(rectified[2])};
    return isfinite(output.x)&&isfinite(output.y)&&isfinite(output.z);
}

enum class RefractedStage { Invalid, Coarse, Ray, Symmetric };

// Each optimizer owns a trial point. Publish it only once that stage succeeds.
__device__ RefractedStage refineRefractedInStages(const RefractiveFields& fields,
    const double coarse[3], const double anchors[2][2], const double codeL[2],
    const double codeR[2], const double origin[3], const double direction[3],
    RefractiveOptimizationOptions options, Point3D& output,
    float& matchCost, std::uint32_t* diagnostics)
{
    const bool coarseValid=refractiveOutputPoint(coarse,output,options.enableQualityGates);
    options.maximumPixelOffset=DBL_MAX;
    options.maximumCoordinateJump=DBL_MAX;
    options.leftPhaseSigma=options.rightPhaseSigma=1.0;

    double point[3]={coarse[0],coarse[1],coarse[2]};
    double residual[4],cost;
    Point3D candidate;
    if(!refractiveOptimize(fields,point,anchors,codeL,0,origin,direction,options,diagnostics)
        ||!refractiveOutputPoint(point,candidate,options.enableQualityGates)
        ||!refractiveResidual(fields,point,anchors,codeL,0,options,residual,&cost)) {
        return coarseValid ? RefractedStage::Coarse : RefractedStage::Invalid;
    }
    output=candidate;
    matchCost=float(sqrt(cost));

    const double target[2]={.5*(codeL[0]+codeR[0]),.5*(codeL[1]+codeR[1])};
    if(refractiveOptimize(fields,point,anchors,target,-1,origin,direction,options,diagnostics)
        &&refractiveOutputPoint(point,candidate,options.enableQualityGates)
        &&refractiveResidual(fields,point,anchors,target,-1,options,residual,&cost)) {
        output=candidate;
        matchCost=float(sqrt(cost));
        return RefractedStage::Symmetric;
    }
    return RefractedStage::Ray;
}

struct RefractiveCandidateGrid {
    const std::uint32_t* offsets = nullptr;
    const std::uint32_t* indices = nullptr;
    double minimum[2];
    double binSize[2];
    int binCount[2];
    int searchBins[2];
    double phaseRadius[2];
};

constexpr int kMaximumCoarseCandidates = 4;
constexpr int kCoarseSeparationPixels = 2;
constexpr double kCoarseAmbiguityPixels = 0.5;
constexpr double kCoarseSuspectRayGap = 1.0;
constexpr double kCoarseRayGapWeight = 1.0;
constexpr double kCoarseMinimumGain = 0.05;

// One candidate represents a neighborhood of the right image. Greedy selection
// in phase order keeps an adjacent sample of the same surface from using a slot.
__device__ int nextCoarseCandidate(const RefractiveCandidateGrid& grid,
    const RefractiveFields& fields, const double leftCode[2],
    const int* tried, int triedCount, double& phaseError)
{
    const int width = fields.region[1].width;
    const int col = static_cast<int>(floor((leftCode[0]-grid.minimum[0])/grid.binSize[0]));
    const int row = static_cast<int>(floor((leftCode[1]-grid.minimum[1])/grid.binSize[1]));
    double best = DBL_MAX;
    int winner = -1;
    for (int y=max(0,row-grid.searchBins[1]); y<min(grid.binCount[1],row+grid.searchBins[1]+1); ++y) {
        for (int x=max(0,col-grid.searchBins[0]); x<min(grid.binCount[0],col+grid.searchBins[0]+1); ++x) {
            const int key=y*grid.binCount[0]+x;
            for (std::uint32_t j=grid.offsets[key]; j<grid.offsets[key+1]; ++j) {
                const int index=static_cast<int>(grid.indices[j]);
                const double dx=leftCode[0]-fields.x[1][index], dy=leftCode[1]-fields.y[1][index];
                if (fabs(dx)>grid.phaseRadius[0] || fabs(dy)>grid.phaseRadius[1]) continue;
                const double nx=dx/grid.phaseRadius[0], ny=dy/grid.phaseRadius[1];
                const double score=nx*nx+ny*ny;
                if (score>best || (score==best && index>=winner)) continue;
                bool excluded=false;
                for (int i=0; i<triedCount; ++i) {
                    if (abs(index%width-tried[i]%width)<=kCoarseSeparationPixels
                        && abs(index/width-tried[i]/width)<=kCoarseSeparationPixels) {
                        excluded=true;
                        break;
                    }
                }
                if (excluded) continue;
                winner=index;
                best=score;
                phaseError=sqrt(dx*dx+dy*dy);
            }
        }
    }
    return winner;
}

struct RefractedCandidate {
    RefractedStage stage = RefractedStage::Invalid;
    Point3D point{};
    float matchCost = FLT_MAX;
    double rayGap = DBL_MAX;
    double score = DBL_MAX;
};

__device__ RefractedCandidate evaluateCoarseCandidate(std::size_t left, int right,
    const std::int32_t* reverse, const RefractiveFields& fields, const double leftPixel[2],
    const double leftCode[2], const double origin[3], const double direction[3],
    const RefractiveOptimizationOptions& options, float coarseCost, std::uint32_t* diagnostics,
    bool primary)
{
    RefractedCandidate candidate;
    if (!refractiveReciprocalValid(left,right,reverse,fields.region[0].width,options.reciprocalRadiusPixels))
        return candidate;
    const auto region=fields.region[1];
    const double anchors[2][2]={{leftPixel[0],leftPixel[1]},
        {double(region.x+right%region.width),double(region.y+right/region.width)}};
    double rightCode[2], rightOrigin[3], rightDirection[3], coarse[3];
    if (!refractiveSample(fields,1,anchors[1],options,rightCode)) return candidate;
    if (diagnostics && primary) atomicAdd(diagnostics+1,1u);
    if (!refractiveRay(1,anchors[1][0],anchors[1][1],nullptr,nullptr,0,0,rightOrigin,rightDirection)
        || !glassrefraction::intersectRays(origin,direction,rightOrigin,rightDirection,coarse,
                                         &candidate.rayGap,options.enableQualityGates)) return candidate;
    if (diagnostics && primary) atomicAdd(diagnostics+2,1u);
    const double dx=leftCode[0]-rightCode[0], dy=leftCode[1]-rightCode[1];
    candidate.score=sqrt(dx*dx+dy*dy)+kCoarseRayGapWeight*candidate.rayGap;
    candidate.matchCost=coarseCost;
    candidate.stage=refineRefractedInStages(fields,coarse,anchors,leftCode,rightCode,origin,direction,
                                           options,candidate.point,candidate.matchCost,diagnostics);
    return candidate;
}

__global__ void optimizeRefractedMatchesKernel(std::int32_t* forward,
    const std::int32_t* reverse, RefractiveFields fields,
    const float* rectXL,const float* rectYL,const float* rectXR,const float* rectYR,
    int width,int height,std::size_t count,SubpixelRefinementMethod method,
    RefractiveOptimizationOptions options,Point3D* compact,std::uint32_t* compactCount,
    Point3D* organized,float* matchedCost,std::uint32_t* optimizedCount,
    std::uint32_t* diagnostics = nullptr, RefractiveCandidateGrid candidateGrid = {})
{
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count)return;
    if(organized)organized[i]=Point3D{nanf(""),nanf(""),nanf("")};
    const int right=forward[i];if(right<0)return;
    if(diagnostics)atomicAdd(diagnostics,1u);
    const float coarseCost=matchedCost?matchedCost[i]:FLT_MAX;
    if(matchedCost)matchedCost[i]=FLT_MAX;
    const auto L=fields.region[0],R=fields.region[1];
    const bool staged=method==SubpixelRefinementMethod::SymmetricRefractedLM;
    if (staged) {
        const double leftPixel[2]={double(L.x+i%L.width),double(L.y+i/L.width)};
        double leftCode[2], origin[3], direction[3];
        if (!refractiveSample(fields,0,leftPixel,options,leftCode)
            || !refractiveRay(0,leftPixel[0],leftPixel[1],rectXL,rectYL,width,height,origin,direction)) return;
        auto best=evaluateCoarseCandidate(i,right,reverse,fields,leftPixel,leftCode,origin,direction,
                                          options,coarseCost,diagnostics,true);
        const bool firstValid=best.stage!=RefractedStage::Invalid;
        int winner=right;
        if (candidateGrid.offsets) {
            int tried[kMaximumCoarseCandidates]={right};
            double phaseError=DBL_MAX;
            int alternative=nextCoarseCandidate(candidateGrid,fields,leftCode,tried,1,phaseError);
            const double firstPhase=hypot(leftCode[0]-fields.x[1][right],leftCode[1]-fields.y[1][right]);
            if (alternative>=0 && (best.stage<RefractedStage::Ray || best.rayGap>kCoarseSuspectRayGap
                                    || phaseError-firstPhase<=kCoarseAmbiguityPixels)) {
                if (diagnostics) atomicAdd(diagnostics+kCoarseCandidateRetries,1u);
                for (int count=1; count<kMaximumCoarseCandidates && alternative>=0; ++count) {
                    tried[count]=alternative;
                    const double dx=(leftCode[0]-fields.x[1][alternative])/candidateGrid.phaseRadius[0];
                    const double dy=(leftCode[1]-fields.y[1][alternative])/candidateGrid.phaseRadius[1];
                    const auto trial=evaluateCoarseCandidate(i,alternative,reverse,fields,leftPixel,leftCode,origin,
                        direction,options,float(hypot(dx,dy)),diagnostics,false);
                    const auto minimumStage=best.stage==RefractedStage::Invalid ? RefractedStage::Coarse
                        : (best.stage==RefractedStage::Coarse ? RefractedStage::Ray : best.stage);
                    if (trial.stage>=minimumStage
                        && (best.stage==RefractedStage::Invalid || trial.score+kCoarseMinimumGain<best.score)) {
                        winner=alternative;
                        best=trial;
                    }
                    if (count+1<kMaximumCoarseCandidates)
                        alternative=nextCoarseCandidate(candidateGrid,fields,leftCode,tried,count+1,phaseError);
                }
            }
        }
        if (best.stage==RefractedStage::Invalid) {
            if (!refractiveReciprocalValid(i,right,reverse,L.width,options.reciprocalRadiusPixels)) forward[i]=-1;
            return;
        }
        forward[i]=winner;
        if (diagnostics) {
            atomicAdd(diagnostics+9,1u);
            if (best.stage>=RefractedStage::Ray) atomicAdd(diagnostics+3,1u);
            if (best.stage==RefractedStage::Symmetric) atomicAdd(diagnostics+6,1u);
            if (winner!=right) atomicAdd(diagnostics+kCoarseCandidateReplacements,1u);
            if (!firstValid) atomicAdd(diagnostics+kCoarseCandidateRescues,1u);
        }
        compact[reserveCompactedIndices(compactCount)]=best.point;
        if (organized) organized[i]=best.point;
        if (matchedCost) matchedCost[i]=best.matchCost;
        if (best.stage>=RefractedStage::Ray) reserveCompactedIndices(optimizedCount);
        return;
    }
    double anchors[2][2]={{double(L.x+i%L.width),double(L.y+i/L.width)},
        {double(R.x+right%R.width),double(R.y+right/R.width)}};
    double codeL[2],codeR[2];
    if(!refractiveSample(fields,0,anchors[0],options,codeL)
        ||!refractiveSample(fields,1,anchors[1],options,codeR))return;
    if(diagnostics)atomicAdd(diagnostics+1,1u);
    double oL[3],vL[3],oR[3],vR[3],point[3];
    if(!refractiveRay(0,anchors[0][0],anchors[0][1],rectXL,rectYL,width,height,oL,vL)
        ||!refractiveRay(1,anchors[1][0],anchors[1][1],rectXR,rectYR,width,height,oR,vR)
        ||!glassrefraction::intersectRays(oL,vL,oR,vR,point))return;
    if(diagnostics)atomicAdd(diagnostics+2,1u);
    const bool symmetric=method!=SubpixelRefinementMethod::RefractedRayDistance;
    double target[2]={codeL[0],codeL[1]};
    if(!refractiveOptimize(fields,point,anchors,target,0,oL,vL,options,diagnostics))return;
    if(diagnostics)atomicAdd(diagnostics+3,1u);
    if(symmetric) {
        if(!reverse||reverse[right]<0)return;
        const int back=reverse[right];
        double reverseAnchors[2][2]={{double(L.x+back%L.width),double(L.y+back/L.width)},
            {anchors[1][0],anchors[1][1]}};
        double oBack[3],vBack[3],other[3];
        if(!refractiveRay(0,reverseAnchors[0][0],reverseAnchors[0][1],rectXL,rectYL,width,height,oBack,vBack)
            ||!glassrefraction::intersectRays(oBack,vBack,oR,vR,other)
            ||!refractiveOptimize(fields,other,reverseAnchors,codeR,1,oR,vR,options,diagnostics))return;
        if(diagnostics)atomicAdd(diagnostics+4,1u);
        double difference[3];for(int k=0;k<3;++k)difference[k]=point[k]-other[k];
        if(refractiveLength(difference)>options.maximumInitializationDistance)return;
        if(diagnostics)atomicAdd(diagnostics+5,1u);
        for(int k=0;k<3;++k)point[k]=.5*(point[k]+other[k]);
        for(int d=0;d<2;++d)target[d]=.5*(codeL[d]+codeR[d]); // fixed sampling code
    }
    if(diagnostics)atomicAdd(diagnostics+6,1u);
    double residual[4],cost;
    if(!refractiveResidual(fields,point,anchors,target,symmetric?-1:0,options,residual,&cost))return;
    if(diagnostics)atomicAdd(diagnostics+7,1u);
    for(int side=0;side<2;++side) {
        double pixel[2],code[2];
        if(!refractiveProject(point,side,pixel)||!refractiveSample(fields,side,pixel,options,code))return;
        for(int d=0;d<2;++d)if(fabs(code[d]-target[d])>options.maximumPhaseResidual)return;
    }
    if(diagnostics)atomicAdd(diagnostics+8,1u);
    Point3D output;
    if(!refractiveOutputPoint(point,output))return;
    if(diagnostics)atomicAdd(diagnostics+9,1u);
    const std::uint32_t index=reserveCompactedIndices(compactCount);
    compact[index]=output;
    if(organized)organized[i]=compact[index];
    if(matchedCost)matchedCost[i]=float(sqrt(cost));
    reserveCompactedIndices(optimizedCount);
}
#endif

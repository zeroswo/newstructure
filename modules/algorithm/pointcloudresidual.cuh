// XYZ = a0 + a1*u + a2*v + a3*u^2 + a4*u*v + a5*v^2,
// where u/v are normalized offsets in the ORIGINAL LEFT pixel grid.
// Included inside the CUDA anonymous namespace after DeviceBuffer.
struct PointResidualQuadraticFit
{
    double matrix[6][6]{}, rhs[3][6]{};
    int count = 0;

    __device__ void add(const double basis[6], const double value[3], double weight)
    {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) matrix[i][j] += weight * basis[i] * basis[j];
            for (int k = 0; k < 3; ++k) rhs[k][i] += weight * basis[i] * value[k];
        }
        ++count;
    }

    __device__ bool solve(double coefficients[3][6]) const
    {
        double lower[6][6]{};
        if (!isfinite(matrix[0][0]) || matrix[0][0] <= 0.0) return false;
        for (int i = 0; i < 6; ++i) for (int j = 0; j <= i; ++j) {
            double value = matrix[i][j];
            for (int k = 0; k < j; ++k) value -= lower[i][k] * lower[j][k];
            if (!isfinite(value)) return false;
            if (i == j) {
                if (value <= 1.0e-8 * matrix[0][0]) return false;
                lower[i][j] = sqrt(value);
            } else lower[i][j] = value / lower[j][j];
        }
        for (int k = 0; k < 3; ++k) {
            double forward[6]{};
            for (int i = 0; i < 6; ++i) {
                double value = rhs[k][i];
                for (int j = 0; j < i; ++j) value -= lower[i][j] * forward[j];
                forward[i] = value / lower[i][i];
            }
            for (int i = 5; i >= 0; --i) {
                double value = forward[i];
                for (int j = i + 1; j < 6; ++j) value -= lower[j][i] * coefficients[k][j];
                coefficients[k][i] = value / lower[i][i];
                if (!isfinite(coefficients[k][i])) return false;
            }
        }
        return true;
    }
};

__device__ bool pointResidualFinite(Point3D point)
{ return isfinite(point.x) && isfinite(point.y) && isfinite(point.z); }

__device__ bool pointResidualNormal(const double coefficients[3][6], double normal[3])
{
    const double ax = coefficients[0][1], ay = coefficients[1][1], az = coefficients[2][1];
    const double bx = coefficients[0][2], by = coefficients[1][2], bz = coefficients[2][2];
    normal[0] = ay * bz - az * by;
    normal[1] = az * bx - ax * bz;
    normal[2] = ax * by - ay * bx;
    const double squared = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    const double tangentProduct = (ax * ax + ay * ay + az * az) * (bx * bx + by * by + bz * bz);
    if (!isfinite(squared) || !isfinite(tangentProduct) || tangentProduct <= 1.0e-24
        || squared <= 1.0e-12 * tangentProduct) return false;
    const double inverse = 1.0 / sqrt(squared);
    for (int k = 0; k < 3; ++k) normal[k] *= inverse;
    return true;
}

__device__ double pointResidualPredictionError(const double coefficients[3][6],
    const double basis[6], const double value[3], const double normal[3])
{
    double residual = 0.0;
    for (int k = 0; k < 3; ++k) {
        double prediction = 0.0;
        for (int j = 0; j < 6; ++j) prediction += coefficients[k][j] * basis[j];
        residual += (value[k] - prediction) * normal[k];
    }
    return fabs(residual);
}

__global__ void pointCloudResidualKernel(const Point3D* points, int width, int height,
    PointCloudResidualOptions options, float* residuals, std::uint8_t* statuses, Point3D* normals = nullptr)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= static_cast<std::size_t>(width) * height) return;
    residuals[p] = nanf("");
    if (normals) normals[p] = {nanf(""), nanf(""), nanf("")};
    statuses[p] = static_cast<std::uint8_t>(PointCloudFitStatus::NoPoint);
    const Point3D center = points[p];
    if (!pointResidualFinite(center)) return;
    const int x = p % width, y = p / width, radius = options.windowSize / 2;
    const double inverseRadius = 1.0 / radius;
    const double inverseTwoSigmaSquared = 0.5 / (options.spatialSigmaPixels * options.spatialSigmaPixels);
    double coefficients[3][6]{}, normal[3]{};
    double cutoff = 0.0;
    for (int iteration = 0; iteration < (options.enableRobustFit ? 3 : 1); ++iteration) {
        PointResidualQuadraticFit fit;
        for (int dy = -radius; dy <= radius; ++dy) for (int dx = -radius; dx <= radius; ++dx) {
            if ((dx == 0 && dy == 0) || x + dx < 0 || x + dx >= width || y + dy < 0 || y + dy >= height) continue;
            const Point3D neighbor = points[static_cast<std::size_t>(y + dy) * width + x + dx];
            if (!pointResidualFinite(neighbor)) continue;
            const double u = dx * inverseRadius, v = dy * inverseRadius;
            const double basis[6] = {1.0, u, v, u * u, u * v, v * v};
            // Center subtraction is only a numerical translation. The center
            // never enters any fit observation or noise-scale estimate.
            const double value[3] = {static_cast<double>(neighbor.x) - center.x,
                                    static_cast<double>(neighbor.y) - center.y,
                                    static_cast<double>(neighbor.z) - center.z};
            double weight = exp(-(dx * dx + dy * dy) * inverseTwoSigmaSquared);
            if (iteration) {
                const double error = pointResidualPredictionError(coefficients, basis, value, normal);
                if (error > cutoff) weight *= cutoff / error;
            }
            fit.add(basis, value, weight);
        }
        if (fit.count < options.minimumNeighbors) {
            statuses[p] = static_cast<std::uint8_t>(PointCloudFitStatus::InsufficientNeighbors);
            return;
        }
        if (!fit.solve(coefficients) || !pointResidualNormal(coefficients, normal)) {
            statuses[p] = static_cast<std::uint8_t>(PointCloudFitStatus::DegenerateFit);
            return;
        }
        if (!options.enableRobustFit || iteration == 2) break;
        double squareSum = 0.0, weightSum = 0.0;
        for (int dy = -radius; dy <= radius; ++dy) for (int dx = -radius; dx <= radius; ++dx) {
            if ((dx == 0 && dy == 0) || x + dx < 0 || x + dx >= width || y + dy < 0 || y + dy >= height) continue;
            const Point3D neighbor = points[static_cast<std::size_t>(y + dy) * width + x + dx];
            if (!pointResidualFinite(neighbor)) continue;
            const double u = dx * inverseRadius, v = dy * inverseRadius;
            const double basis[6] = {1.0, u, v, u * u, u * v, v * v};
            const double value[3] = {static_cast<double>(neighbor.x) - center.x,
                                    static_cast<double>(neighbor.y) - center.y,
                                    static_cast<double>(neighbor.z) - center.z};
            const double error = pointResidualPredictionError(coefficients, basis, value, normal);
            const double weight = exp(-(dx * dx + dy * dy) * inverseTwoSigmaSquared);
            squareSum += weight * error * error; weightSum += weight;
        }
        const double scale = sqrt(squareSum / weightSum);
        if (!isfinite(scale)) { statuses[p] = static_cast<std::uint8_t>(PointCloudFitStatus::DegenerateFit); return; }
        if (scale <= 1.0e-10) break;
        cutoff = options.huberFactor * scale;
    }
    const double residual = fabs(coefficients[0][0] * normal[0]
        + coefficients[1][0] * normal[1] + coefficients[2][0] * normal[2]);
    if (!isfinite(residual) || residual > FLT_MAX) {
        statuses[p] = static_cast<std::uint8_t>(PointCloudFitStatus::DegenerateFit); return;
    }
    residuals[p] = static_cast<float>(residual);
    if (normals) normals[p] = {float(normal[0]), float(normal[1]), float(normal[2])};
    statuses[p] = static_cast<std::uint8_t>(PointCloudFitStatus::Evaluated);
}

struct PointCloudResidualWorkspace
{
    DeviceBuffer<float> residuals;
    DeviceBuffer<std::uint8_t> statuses;
    DeviceBuffer<Point3D> normals;
    bool apply(const Point3D* points, int width, int height, const PointCloudResidualOptions& options,
               cudaStream_t stream, std::vector<float>* output, std::vector<std::uint8_t>* state,
               std::string* error, std::vector<Point3D>* normalOutput = nullptr)
    {
        if (!validatePointCloudResidualOptions(options, error)) return false;
        const std::size_t count = static_cast<std::size_t>(width) * height;
        if ((residuals.count() < count && !residuals.allocate(count, error))
            || (statuses.count() < count && !statuses.allocate(count, error))) return false;
        if (normalOutput && normals.count() < count && !normals.allocate(count, error)) return false;
        constexpr int threads = 128;
        pointCloudResidualKernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(
            points, width, height, options, residuals.data(), statuses.data(), normalOutput ? normals.data() : nullptr);
        if (!checkCuda(cudaGetLastError(), "left-pixel quadratic point residual", error)) return false;
        output->resize(count); state->resize(count);
        if (normalOutput) {
            normalOutput->resize(count);
            if (!checkCuda(cudaMemcpyAsync(normalOutput->data(), normals.data(), count * sizeof(Point3D),
                cudaMemcpyDeviceToHost, stream), "download fit normals", error)) return false;
        }
        if (!checkCuda(cudaMemcpyAsync(output->data(), residuals.data(), count * sizeof(float),
                cudaMemcpyDeviceToHost, stream), "download point residuals", error)
            || !checkCuda(cudaMemcpyAsync(state->data(), statuses.data(), count,
                cudaMemcpyDeviceToHost, stream), "download point fit status", error)
            || !checkCuda(cudaStreamSynchronize(stream), "wait for point residual evaluation", error)) {
            output->clear(); state->clear(); return false;
        }
        return true;
    }
};

#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#endif
#include <stdio.h>

#define CHECK(call) do { status = (call); if (status) goto done; } while (0)

int dynolig_bounds(const char *source, const cl_ulong *profit, const cl_ulong *cutoff,
                   cl_uint *counts, cl_uint firms, cl_uint draws, size_t candidates) {
    cl_int status;
    cl_platform_id platform;
    cl_device_id gpu;
    cl_context ctx = NULL;
    cl_command_queue queue = NULL;
    cl_program program = NULL;
    cl_kernel kernel = NULL;
    cl_mem p = NULL, s = NULL, c = NULL;
    size_t profiles = (size_t)1 << firms;
    size_t bytes = sizeof(cl_uint) * candidates * (2 * profiles + 1);
    size_t dims[] = {candidates, draws};
    CHECK(clGetPlatformIDs(1, &platform, NULL));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &gpu, NULL));
    ctx = clCreateContext(NULL, 1, &gpu, NULL, NULL, &status);
    if (status) goto done;
    queue = clCreateCommandQueue(ctx, gpu, 0, &status);
    if (status) goto done;
    program = clCreateProgramWithSource(ctx, 1, &source, NULL, &status);
    if (status) goto done;
    status = clBuildProgram(program, 1, &gpu, NULL, NULL, NULL);
    if (status) {
        char log[4096] = {0};
        clGetProgramBuildInfo(program, gpu, CL_PROGRAM_BUILD_LOG, sizeof log - 1, log, NULL);
        fprintf(stderr, "%s\n", log);
        goto done;
    }
    kernel = clCreateKernel(program, "bounds", &status);
    if (status) goto done;
    p = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                       sizeof(cl_ulong) * candidates * profiles * firms, (void *)profit, &status);
    if (status) goto done;
    s = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                       sizeof(cl_ulong) * draws * firms, (void *)cutoff, &status);
    if (status) goto done;
    c = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes, counts, &status);
    if (status) goto done;
    CHECK(clSetKernelArg(kernel, 0, sizeof p, &p));
    CHECK(clSetKernelArg(kernel, 1, sizeof s, &s));
    CHECK(clSetKernelArg(kernel, 2, sizeof c, &c));
    CHECK(clSetKernelArg(kernel, 3, sizeof firms, &firms));
    CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, dims, NULL, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(queue, c, CL_TRUE, 0, bytes, counts, 0, NULL, NULL));
done:
    if (c) clReleaseMemObject(c);
    if (s) clReleaseMemObject(s);
    if (p) clReleaseMemObject(p);
    if (kernel) clReleaseKernel(kernel);
    if (program) clReleaseProgram(program);
    if (queue) clReleaseCommandQueue(queue);
    if (ctx) clReleaseContext(ctx);
    return status;
}

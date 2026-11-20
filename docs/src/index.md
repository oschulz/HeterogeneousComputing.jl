# HeterogeneousComputing.jl

HeterogeneousComputing.jl provides tools to ease heterogeneous computing in Julia.

The package provides [`AbstractComputeUnit`](@ref) and [`GenContext`](@ref) which allow for determining which compute unit given content is currently located on, moving it to other compute units, and generating new data on specific compute units.

Compute units are based on [MLDataDevices](https://github.com/LuxDL/MLDataDevices.jl) devices, so CPUs, CUDA, AMDGPU, Metal, oneAPI and OpenCL GPUs and [Reactant](https://github.com/EnzymeAD/Reactant.jl) are supported. [JLArrays](https://github.com/JuliaGPU/GPUArrays.jl/tree/master/lib/JLArrays) are supported as well, for testing GPU code paths without a GPU.

The idea is that an `AbstractComputeUnit` or a `GenContext` (which combines a compute unit with a random number generator and a desired numerical precision) can be passed around and propagate through an application, so that the computational context is always available.

Example:

```julia
using HeterogeneousComputing
using Random, Adapt, CUDA, MLDataDevices, StructArrays, Tables

# Generate some data on the CPU:
cpu_data = StructArray((
    a = rand(Float32, 1000),
    b = rand(Float32, 1000),
))

# Verify data is on the CPU:
cpu_unit = CPUnit()
get_compute_unit(cpu_data) == cpu_unit

# Get compute unit for the current CUDA device:
gpu_unit = AbstractComputeUnit(CUDADevice())

# Move the data to the GPU:
gpu_data = adapt(gpu_unit, cpu_data)
get_compute_unit(gpu_data) == gpu_unit

# Specify a context for content generation, it uses the default random
# number generator of the compute unit:
gpu_ctx = GenContext{Float32}(gpu_unit)

# Generate new data columns on the GPU and add them to the data. A context
# can be used directly for random number generation, so we can generate
# random data of the desired numerical precision on the desired compute unit
# very conveniently:
c = rand!(gpu_ctx, allocate_array(gpu_ctx, 1000))
d = randn(gpu_ctx, 1000)

new_gpu_data = StructArray(merge(Tables.columns(gpu_data), (c = c, d = d)))

# Move the data back to the CPU:
new_cpu_data = adapt(cpu_unit, new_gpu_data)
```

Moving data to a compute unit via `adapt` never changes its numerical precision, the precision of generated content is specified by the `GenContext`.

# Support for KernelAbstractions

HeterogeneousComputing also has support for
[`KernelAbstractions`](https://github.com/JuliaGPU/KernelAbstractions.jl),
a `KernelAbstractions.Backend` can be derived from an `AbstractComputeUnit`:

```julia
using KernelAbstractions
ka_backend = KernelAbstractions.Backend(gpu_unit)
```

This way, KernelAbstractions backends don't need to be tracked independently through an application.

# Migrating from 0.2 to 0.3

Unit discovery in 0.3 skips existing two-argument methods such as `get_compute_unit_impl(::Type, x::MyBuffer)`. Define [`HeterogeneousComputing.get_compute_unit_impl`](@ref) for the value alone and return its compute unit. For a buffer that stores its MLDataDevices device, use

```julia
HeterogeneousComputing.get_compute_unit_impl(x::MyBuffer) = DeviceUnit(x.device)
```

Use [`DeviceUnit(dev)`](@ref DeviceUnit) to wrap an MLDataDevices device. For example, replace the old `CUDAUnit` constructor for a given `CUDA.CuDevice` with `DeviceUnit(CUDADevice(dev))`. For code that used `AbstractComputeAccelerator` or `AbstractGPUnit` to choose a host implementation, use [`is_host_unit(unit)`](@ref is_host_unit). Obtain the kernel backend with `KernelAbstractions.Backend(unit)` in place of version-specific calls such as `CUDA.CUDABackend(unit)` or `convert(KernelAbstractions.GPU, unit)`.

For a custom compute unit, `GenContext{T}(unit)` calls `MLDataDevices.default_device_rng(unit)`. Define that method for your unit type or pass a suitable RNG explicitly with `GenContext{T}(unit, rng)`.

The device overload of [`on_device`](@ref) no longer applies the device's element-type preference to its arguments. Convert explicitly when a computation requires a particular precision.

```julia
using HeterogeneousComputing, MLDataDevices

x = [1.0, 2.0]
dev = cpu_device(Float32)
on_device(eltype, dev, x)(x)                  # Float64
on_device(x -> sum(Float32.(x)), dev, x)(x)   # 3.0f0
```

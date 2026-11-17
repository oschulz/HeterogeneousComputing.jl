# This file is a part of HeterogeneousComputing.jl, licensed under the MIT License (MIT).

module HeterogeneousComputingGPUArraysExt

import GPUArrays

using HeterogeneousComputing: AbstractComputeUnit
import HeterogeneousComputing: get_compute_unit_impl, _rng_cunit, _seeded_rng_like
import HeterogeneousComputing: _rng_snapshot, _commit_seed_draw!

using MLDataDevices: get_device


# GPUArrays.RNG isn't tied to a specific device, its compute unit is the
# currently active device of its array type:
get_compute_unit_impl(::GPUArrays.RNG{AT}) where AT = _rng_cunit(get_device(AT))

# The state of a GPUArrays.RNG is a seed and a call counter of 64 bits each:
function _seeded_rng_like(::Type{GPUArrays.RNG{AT}}, ::AbstractComputeUnit, seeds::NTuple{4,UInt64}) where AT
    return GPUArrays.RNG{AT}(seeds[1], seeds[2])
end
function _seeded_rng_like(rng::GPUArrays.RNG, cunit::AbstractComputeUnit, seeds::NTuple{4,UInt64})
    return _seeded_rng_like(typeof(rng), cunit, seeds)
end

# GPUArrays.RNG doesn't support `copy`:
_rng_snapshot(rng::GPUArrays.RNG) = typeof(rng)(rng.seed, rng.counter)
function _commit_seed_draw!(rng::GPUArrays.RNG, staged::GPUArrays.RNG, ::AbstractComputeUnit)
    rng.counter = staged.counter
    return rng
end

end # module HeterogeneousComputingGPUArraysExt

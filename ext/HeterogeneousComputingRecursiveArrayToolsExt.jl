# This file is a part of HeterogeneousComputing.jl, licensed under the MIT License (MIT).

module HeterogeneousComputingRecursiveArrayToolsExt

import Adapt
using HeterogeneousComputing: DeviceUnit, get_compute_unit, merge_compute_units
import HeterogeneousComputing: get_compute_unit_impl
using RecursiveArrayTools: DiffEqArray

# Scalar states share one buffer. Otherwise the host vector holds state arrays.
function get_compute_unit_impl(x::DiffEqArray)
    eltype(x.u) <: Number && return get_compute_unit(x.u)
    return mapreduce(get_compute_unit, merge_compute_units, x.u; init = merge_compute_units())
end

function Adapt.adapt_structure(unit::DeviceUnit, x::DiffEqArray{T,N,A,B,P,S}) where {T,N,A,B,P,S}
    u = if eltype(x.u) <: Number
        Adapt.adapt(unit, x.u)
    else
        map(Adapt.adapt(unit), x.u)
    end
    # Only the state storage changes. RecursiveArrayTools added discrete
    # parameters and interpolation metadata in successive releases.
    D = DiffEqArray{T,N,typeof(u),B,P,S}
    if hasfield(typeof(x), :interp)
        return D{typeof(x.discretes),typeof(x.interp)}(u, x.t, x.p, x.sys, x.discretes, x.interp, x.dense)
    elseif hasfield(typeof(x), :discretes)
        return D{typeof(x.discretes)}(u, x.t, x.p, x.sys, x.discretes)
    else
        return D(u, x.t, x.p, x.sys)
    end
end

end # module HeterogeneousComputingRecursiveArrayToolsExt

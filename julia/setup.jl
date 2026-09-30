using Pkg
Pkg.activate(@__DIR__)
Pkg.add(PackageSpec(name="REopt", rev="master"))
Pkg.add(["HiGHS", "JSON", "JuMP"])
Pkg.instantiate()
Pkg.precompile()
using REopt
println("REopt OK")

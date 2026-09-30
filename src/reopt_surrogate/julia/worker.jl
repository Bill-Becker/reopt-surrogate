# Persistent REopt worker: reads one JSON request per line on stdin, writes one JSON response per line on stdout.
# Request : {"id": "...", "inputs": {...}, "time_limit": 300, "mip_gap": 0.01}
# Response: {"id": "...", "status": "ok|infeasible|error|...", "outputs": {...}, "solve_s": 1.2, "error": "..."}
# Special request: {"cmd": "ping"} -> {"status": "ready", "reopt_version": "...", "reopt_rev": "..."}
using JSON, JuMP, HiGHS, REopt, Logging, Pkg

const OUT = stdout  # protocol channel; everything else is redirected away from it
global_logger(ConsoleLogger(stderr))

function reopt_info()
    ver = string(pkgversion(REopt))
    rev = ""
    try
        for (_, p) in Pkg.dependencies()
            if p.name == "REopt"
                rev = something(p.git_revision, "")
                if isempty(rev) && p.is_tracking_path
                    rev = "path:" * p.source
                end
            end
        end
    catch
    end
    return ver, rev
end

function tou_profile(energy_rate, ratio)
    rates = fill(energy_rate, 8760)
    if ratio > 1.0
        for h in 1:8760
            hod = (h - 1) % 24
            if 12 <= hod < 20
                rates[h] = energy_rate * ratio
            end
        end
    end
    return rates
end

# Offline PV production (per kW-DC, hourly, 8760): clear-sky model for a south-facing array with tilt = latitude,
# scaled by a latitude-dependent clearness index and a 0.80 system derate. Used when no NLR/NREL developer API key
# is set (PVWatts needs network + key). With a key, PVWatts is used instead.
function synthetic_pv_profile(lat::Float64)
    phi = deg2rad(lat)
    days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    kt = clamp(0.72 - 0.004 * abs(lat - 30.0), 0.45, 0.72)
    prof = zeros(8760)
    h = 0
    for m in 1:12, d in 1:days[m]
        n = sum(days[1:m-1]) + d
        dec = deg2rad(23.45) * sin(2pi * (284 + n) / 365)
        for hod in 0:23
            h += 1
            ha = deg2rad(15.0 * (hod + 0.5 - 12.0))
            cosz = sin(phi) * sin(dec) + cos(phi) * cos(dec) * cos(ha)
            cosi = cos(dec) * cos(ha)  # tilt = latitude, due south
            if cosz > 0.05 && cosi > 0
                am = 1 / cosz
                beam = 1000.0 * 0.7^(am^0.678) * cosi
                diffuse = 0.1 * 1000.0 * cosz
                prof[h] = clamp(kt / 0.72 * (beam + diffuse) / 1000.0 * 0.80 * 0.85, 0.0, 1.0)
            end
        end
    end
    return prof
end

const HAS_PV_KEY = !isempty(get(ENV, "NLR_DEVELOPER_API_KEY", get(ENV, "NREL_DEVELOPER_API_KEY", "")))

function build_scenario(x::Dict)
    tariff = Dict{String,Any}(
        "tou_energy_rates_per_kwh" => tou_profile(x["energy_rate"], x["tou_ratio"]),
        "blended_annual_demand_rate" => x["demand_rate"],
        "wholesale_rate" => x["energy_rate"] * x["export_rate_frac"],
    )
    return Dict{String,Any}(
        "Site" => Dict("latitude" => x["latitude"], "longitude" => x["longitude"]),
        "ElectricLoad" => Dict(
            "doe_reference_name" => x["building_type"],
            "city" => x["city"],
            "annual_kwh" => x["annual_kwh"],
        ),
        "ElectricTariff" => tariff,
        "Financial" => Dict(
            "analysis_years" => Int(round(x["analysis_years"])),
            "offtaker_discount_rate_fraction" => x["discount_rate"],
            "elec_cost_escalation_rate_fraction" => x["elec_escalation"],
            "offtaker_tax_rate_fraction" => x["tax_rate"],
        ),
        "PV" => merge(Dict(
            "installed_cost_per_kw" => x["pv_cost_per_kw"],
            "federal_itc_fraction" => x["itc_pv"],
            "max_kw" => x["annual_kwh"] / 1000.0,
        ), HAS_PV_KEY ? Dict() : Dict("production_factor_series" => synthetic_pv_profile(Float64(x["latitude"])))),
        "ElectricStorage" => Dict(
            "installed_cost_per_kw" => x["batt_cost_per_kw"],
            "installed_cost_per_kwh" => x["batt_cost_per_kwh"],
            "total_itc_fraction" => x["itc_storage"],
            "max_kw" => x["annual_kwh"] / 8760.0 * 5.0,
            "max_kwh" => x["annual_kwh"] / 8760.0 * 20.0,
        ),
    )
end

getpath(d, keys...) = begin
    cur = d
    for k in keys
        (cur isa AbstractDict && haskey(cur, k)) || return nothing
        cur = cur[k]
    end
    cur
end

num(v) = v isa Real ? (abs(Float64(v)) < 1e-9 ? 0.0 : Float64(v)) : nothing

function extract(res::Dict)
    bill = num(getpath(res, "ElectricTariff", "year_one_bill_before_tax"))
    bill_bau = num(getpath(res, "ElectricTariff", "year_one_bill_before_tax_bau"))
    return Dict{String,Any}(
        "pv_kw" => something(num(getpath(res, "PV", "size_kw")), 0.0),
        "storage_kw" => something(num(getpath(res, "ElectricStorage", "size_kw")), 0.0),
        "storage_kwh" => something(num(getpath(res, "ElectricStorage", "size_kwh")), 0.0),
        "lcc" => num(getpath(res, "Financial", "lcc")),
        "npv" => num(getpath(res, "Financial", "npv")),
        "capex" => num(getpath(res, "Financial", "initial_capital_costs")),
        "year1_utility_cost" => bill,
        "year1_savings" => (bill === nothing || bill_bau === nothing) ? nothing : bill_bau - bill,
    )
end

function solve(req::Dict)
    tl = get(req, "time_limit", 300)
    gap = get(req, "mip_gap", 0.01)
    mk() = Model(optimizer_with_attributes(HiGHS.Optimizer,
        "time_limit" => Float64(tl), "mip_rel_gap" => Float64(gap),
        "output_flag" => false, "log_to_console" => false))
    d = build_scenario(req["inputs"])
    t0 = time()
    res = redirect_stdout(devnull) do
        run_reopt([mk(), mk()], d)
    end
    dt = time() - t0
    status = lowercase(string(get(res, "status", "error")))
    if status == "optimal"
        return Dict("status" => "ok", "outputs" => extract(res), "solve_s" => dt)
    end
    return Dict("status" => status, "outputs" => Dict(), "solve_s" => dt,
                "error" => string(get(res, "Messages", "")))
end

function main()
    ver, rev = reopt_info()
    println(OUT, JSON.json(Dict("status" => "ready", "reopt_version" => ver, "reopt_rev" => rev)))
    flush(OUT)
    for line in eachline(stdin)
        isempty(strip(line)) && continue
        req = JSON.parse(line)
        resp = try
            if get(req, "cmd", "") == "ping"
                Dict("status" => "ready", "reopt_version" => ver, "reopt_rev" => rev)
            elseif get(req, "cmd", "") == "quit"
                break
            else
                solve(req)
            end
        catch e
            Dict("status" => "error", "outputs" => Dict(), "solve_s" => 0.0,
                 "error" => first(sprint(showerror, e), 2000))
        end
        resp["id"] = get(req, "id", nothing)
        println(OUT, JSON.json(resp))
        flush(OUT)
    end
end

main()

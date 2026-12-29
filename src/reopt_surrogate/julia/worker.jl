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

# --- Full scenarios (a normal REopt inputs.json) ---------------------------------------------------------------
# {"cmd": "full", "scenario": {...}, "optimize": true|false}. Returns the values REopt used after applying its own
# defaults, read back from the built structs (as the REopt API does), plus sizes when optimize is true.
# optimize=false solves only the business-as-usual bill, which is quick.

plain(x) = x isa AbstractDict ? Dict{String,Any}(string(k) => plain(v) for (k, v) in x) :
           x isa AbstractVector ? [plain(v) for v in x] : x
avg(v) = v isa AbstractVector ? (isempty(v) ? nothing : sum(v) / length(v)) : v
field(x, k) = hasproperty(x, k) ? getproperty(x, k) : nothing
fields(x, ks) = Dict{String,Any}(string(k) => avg(field(x, k)) for k in ks)

const PV_FIELDS = (:min_kw, :max_kw, :existing_kw, :installed_cost_per_kw, :om_cost_per_kw, :federal_itc_fraction,
    :macrs_option_years, :macrs_bonus_fraction, :state_ibi_fraction, :utility_ibi_fraction,
    :production_incentive_per_kwh, :can_net_meter, :location, :acres_per_kw, :kw_per_square_foot)
const BATT_FIELDS = (:min_kw, :max_kw, :min_kwh, :max_kwh, :installed_cost_per_kw, :installed_cost_per_kwh,
    :installed_cost_constant, :replace_cost_per_kwh, :om_cost_fraction_of_installed_cost, :total_itc_fraction,
    :macrs_option_years, :can_grid_charge)
const FIN_FIELDS = (:analysis_years, :elec_cost_escalation_rate_fraction, :offtaker_discount_rate_fraction,
    :owner_discount_rate_fraction, :offtaker_tax_rate_fraction, :owner_tax_rate_fraction, :third_party_ownership,
    :value_of_lost_load_per_kwh)
const OTHER_TECHS = ("CHP", "GHP", "Boiler", "SteamTurbine", "ElectricHeater", "ASHPSpaceHeater", "ASHPWaterHeater",
    "CST", "AbsorptionChiller", "HotThermalStorage", "ColdThermalStorage", "HighTempThermalStorage")

function resolved_inputs(d::Dict, p)
    s, u = p.s, p.s.electric_utility
    batt = get(s.storage.attr, "ElectricStorage", nothing)
    outage = u.outage_end_time_step > 0 ? u.outage_end_time_step - u.outage_start_time_step + 1 : 0
    outage = max(outage, isempty(u.outage_durations) ? 0 : maximum(u.outage_durations))
    pvs = [merge(fields(pv, PV_FIELDS), Dict("cf" => avg(collect(p.production_factor[pv.name, :])))) for pv in s.pvs]
    return Dict{String,Any}(
        "latitude" => s.site.latitude, "longitude" => s.site.longitude,
        "land_acres" => s.site.land_acres, "roof_squarefeet" => s.site.roof_squarefeet,
        "re_min_frac" => s.site.renewable_electricity_min_fraction,
        "co2_min_frac" => s.site.CO2_emissions_reduction_min_fraction,
        "off_grid" => s.settings.off_grid_flag, "steps_per_hour" => s.settings.time_steps_per_hour,
        "climate_obj" => s.settings.include_climate_in_objective, "health_obj" => s.settings.include_health_in_objective,
        "loads_kw" => collect(Float64, s.electric_load.loads_kw),
        "critical_kwh" => sum(s.electric_load.critical_loads_kw) / s.settings.time_steps_per_hour,
        "month_steps" => [[first(m), last(m)] for m in p.months .|> (i -> s.electric_tariff.time_steps_monthly[i])],
        "wholesale_rate" => avg(get(get(d, "ElectricTariff", Dict()), "wholesale_rate", 0.0)),
        "nem_limit_kw" => u.net_metering_limit_kw, "outage_steps" => outage,
        "financial" => fields(s.financial, FIN_FIELDS), "pvs" => pvs,
        "battery" => (haskey(d, "ElectricStorage") && batt !== nothing) ? fields(batt, BATT_FIELDS) : nothing,
        "gen_allowed" => haskey(d, "Generator") && s.generator.max_kw > 0,
        "wind_allowed" => haskey(d, "Wind") && s.wind.max_kw > 0,
        "other_techs" => any(k -> haskey(d, k), OTHER_TECHS))
end

function full(req::Dict)
    d = plain(req["scenario"])
    given = deepcopy(d)  # REopt changes the dict it is handed
    synthetic = false
    if haskey(d, "PV") && !HAS_PV_KEY
        for pv in (d["PV"] isa AbstractVector ? d["PV"] : [d["PV"]])
            if isempty(get(pv, "production_factor_series", []))
                pv["production_factor_series"] = synthetic_pv_profile(Float64(d["Site"]["latitude"]))
                synthetic = true
            end
        end
    end
    mk() = Model(optimizer_with_attributes(HiGHS.Optimizer, "time_limit" => Float64(get(req, "time_limit", 300)),
        "mip_rel_gap" => Float64(get(req, "mip_gap", 0.01)), "output_flag" => false, "log_to_console" => false))
    t0 = time()
    p = redirect_stdout(() -> REopt.REoptInputs(d), devnull)
    p isa AbstractDict && return Dict("status" => "error", "error" => string(get(p, "Messages", p)))
    res = redirect_stdout(devnull) do
        get(req, "optimize", true) ? run_reopt([mk(), mk()], p) : run_reopt(mk(), REopt.BAUInputs(p))
    end
    status = lowercase(string(get(res, "status", "error")))
    status == "optimal" || return Dict("status" => status, "error" => string(get(res, "Messages", "")))
    sfx = get(req, "optimize", true) ? "_bau" : ""
    tariff(k) = something(num(getpath(res, "ElectricTariff", k * sfx)), 0.0)
    r = resolved_inputs(given, p)
    r["energy_rates"] = getpath(res, "ElectricTariff", "energy_rate_average_series")
    r["demand_cost_bau"] = tariff("year_one_demand_cost_before_tax") + tariff("year_one_coincident_peak_cost_before_tax")
    r["bill_bau"] = tariff("year_one_bill_before_tax")
    r["lcc_bau"] = num(getpath(res, "Financial", "lcc" * sfx))
    r["synthetic_pv"] = synthetic
    out = Dict{String,Any}("status" => "ok", "resolved" => r, "solve_s" => time() - t0)
    if get(req, "optimize", true)
        pv = get(res, "PV", Dict())
        kw = pv isa AbstractVector ? sum(num(x["size_kw"]) for x in pv; init=0.0) : num(getpath(pv, "size_kw"))
        out["results"] = Dict("pv_kw" => something(kw, 0.0),
            "batt_kw" => something(num(getpath(res, "ElectricStorage", "size_kw")), 0.0),
            "batt_kwh" => something(num(getpath(res, "ElectricStorage", "size_kwh")), 0.0),
            "lcc" => num(getpath(res, "Financial", "lcc")), "capex" => num(getpath(res, "Financial", "initial_capital_costs")))
    end
    return out
end

# A failed PVWatts or URDB request can quote its web address, which includes the API key.
function hide_key(msg::String)
    for k in ("NLR_DEVELOPER_API_KEY", "NREL_DEVELOPER_API_KEY", "URDB_API_KEY")
        v = get(ENV, k, "")
        isempty(v) || (msg = replace(msg, v => "<API key>"))
    end
    return msg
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
            elseif get(req, "cmd", "") == "full"
                full(plain(req))
            else
                solve(plain(req))
            end
        catch e
            Dict("status" => "error", "outputs" => Dict(), "solve_s" => 0.0,
                 "error" => first(sprint(showerror, e), 2000))
        end
        resp = Dict{String,Any}(resp)
        haskey(resp, "error") && (resp["error"] = hide_key(string(resp["error"])))
        resp["id"] = get(req, "id", nothing)
        println(OUT, JSON.json(resp))
        flush(OUT)
    end
end

main()

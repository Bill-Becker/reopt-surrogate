-- One row per run in the shared record format (schema.py). Reads only. {since} is filled in by api_source.py.
-- Run IDs are hashed; user IDs, API keys, descriptions and addresses are not read. Coordinates: whole degrees.
with m as (
  select id, run_uuid, created, status, reopt_version from reopt_api.reoptjl_apimeta where created >= '{since}'
), pvi as (
  select p.meta_id, sum(p.min_kw) as min_kw, sum(p.max_kw) as max_kw, sum(coalesce(p.existing_kw, 0)) as existing_kw,
         avg(p.installed_cost_per_kw) as cost, avg(p.om_cost_per_kw) as om, avg(p.federal_itc_fraction) as itc,
         avg(p.macrs_option_years) as macrs, avg(p.macrs_bonus_fraction) as bonus, avg(p.state_ibi_fraction) as sibi,
         avg(p.utility_ibi_fraction) as uibi, avg(p.production_incentive_per_kwh) as pbi,
         max(p.can_net_meter::int) as nem, bool_or(p.location in ('roof', 'both')) as roof,
         bool_or(p.location in ('ground', 'both')) as ground,
         avg(p.acres_per_kw) as acres_per_kw, avg(p.kw_per_square_foot) as kw_per_sqft
  from reopt_api.reoptjl_pvinputs p join m on m.id = p.meta_id group by p.meta_id
), pvo as (
  select o.meta_id, sum(o.size_kw) as kw, avg(o.installed_cost_per_kw) as cost,
         avg((select avg(v) from unnest(o.production_factor_series) v)) as cf
  from reopt_api.reoptjl_pvoutputs o join m on m.id = o.meta_id group by o.meta_id
), other as (
  select distinct meta_id from (
    select meta_id from reopt_api.reoptjl_chpinputs union all select meta_id from reopt_api.reoptjl_ghpinputs
    union all select meta_id from reopt_api.reoptjl_boilerinputs union all select meta_id from reopt_api.reoptjl_steamturbineinputs
    union all select meta_id from reopt_api.reoptjl_electricheaterinputs union all select meta_id from reopt_api.reoptjl_ashpspaceheaterinputs
    union all select meta_id from reopt_api.reoptjl_ashpwaterheaterinputs union all select meta_id from reopt_api.reoptjl_cstinputs
    union all select meta_id from reopt_api.reoptjl_absorptionchillerinputs union all select meta_id from reopt_api.reoptjl_hotthermalstorageinputs
    union all select meta_id from reopt_api.reoptjl_coldthermalstorageinputs union all select meta_id from reopt_api.reoptjl_hightempthermalstorageinputs) x
)
select
  'api-' || md5(m.run_uuid::text) as run_id, 'api' as source, m.reopt_version,
  to_char(m.created at time zone 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') as created,
  case when m.status = 'optimal' then 'ok' when m.status in ('Optimizing...', 'Validating...') then 'unfinished' else 'error' end as status,
  left(md5(to_char(s.latitude::numeric, 'FM990.000') || '|' || to_char(s.longitude::numeric, 'FM990.000')), 12) as group_id,
  round(s.latitude) as lat_deg, round(s.longitude) as lon_deg, st.off_grid_flag as off_grid,
  (other.meta_id is not null)::int as other_techs, (gi.meta_id is not null and gi.max_kw > 0)::int as gen_allowed,
  (wi.meta_id is not null and wi.max_kw > 0)::int as wind_allowed,
  h.load_kwh, h.load_peak_kw, (select avg(v) from unnest(lo.monthly_peaks_kw) v) as avg_monthly_peak_kw,
  h.midday_share, h.evening_share, h.summer_share,
  r.rate_avg, r.rate_max, r.rate_min, r.rate_midday, r.rate_evening,
  tro.year_one_demand_cost_before_tax_bau + coalesce(tro.year_one_coincident_peak_cost_before_tax_bau, 0) as demand_cost_bau,
  tro.year_one_bill_before_tax_bau as bill_bau,
  coalesce((select avg(v) from unnest(ti.wholesale_rate) v), 0) as wholesale_rate, ui.net_metering_limit_kw as nem_limit_kw,
  fi.analysis_years, fi.elec_cost_escalation_rate_fraction as elec_escalation,
  fi.offtaker_discount_rate_fraction as offtaker_discount, fi.owner_discount_rate_fraction as owner_discount,
  fi.offtaker_tax_rate_fraction as offtaker_tax, fi.owner_tax_rate_fraction as owner_tax,
  coalesce(fi.third_party_ownership, false) as third_party, fo.lcc_bau,
  (pvi.meta_id is not null and pvi.max_kw > 0)::int as pv_allowed, pvi.min_kw as pv_min_kw, pvi.max_kw as pv_max_kw,
  pvi.existing_kw as pv_existing_kw,
  least(1e9, case when pvi.ground then coalesce(s.land_acres / nullif(pvi.acres_per_kw, 0), 1e9) else 0 end
           + case when pvi.roof then coalesce(s.roof_squarefeet * pvi.kw_per_sqft, 1e9) else 0 end) as pv_space_kw,
  coalesce(pvi.cost, pvo.cost) as pv_cost_per_kw, pvi.om as pv_om_per_kw, pvi.itc as pv_itc, pvi.macrs as pv_macrs_years,
  pvi.bonus as pv_macrs_bonus, pvi.sibi as pv_state_ibi, pvi.uibi as pv_utility_ibi, pvi.pbi as pv_pbi_per_kwh,
  pvi.nem as pv_can_net_meter, pvo.cf as pv_cf,
  (bi.meta_id is not null and bi.max_kw > 0 and bi.max_kwh > 0)::int as batt_allowed, bi.min_kw as batt_min_kw, bi.max_kw as batt_max_kw,
  bi.min_kwh as batt_min_kwh, bi.max_kwh as batt_max_kwh, bi.installed_cost_per_kw as batt_cost_per_kw,
  bi.installed_cost_per_kwh as batt_cost_per_kwh, bi.installed_cost_constant as batt_cost_constant,
  bi.replace_cost_per_kwh as batt_replace_per_kwh, bi.om_cost_fraction_of_installed_cost as batt_om_frac,
  bi.total_itc_fraction as batt_itc, bi.macrs_option_years as batt_macrs_years, bi.can_grid_charge as batt_grid_charge,
  greatest(coalesce(ui.outage_end_time_step - ui.outage_start_time_step + 1, 0),
           coalesce((select max(v) from unnest(ui.outage_durations) v), 0)) / coalesce(st.time_steps_per_hour, 1)::float as outage_hours,
  (select sum(v) from unnest(lo.critical_load_series_kw) v) / nullif(h.load_kwh * coalesce(st.time_steps_per_hour, 1), 0) as critical_share,
  fi.value_of_lost_load_per_kwh as voll, coalesce(s.renewable_electricity_min_fraction, 0) as re_min_frac,
  coalesce(s."CO2_emissions_reduction_min_fraction", 0) as co2_min_frac,
  st.include_climate_in_objective as climate_obj, st.include_health_in_objective as health_obj,
  coalesce(pvo.kw, 0) as pv_kw, coalesce(bo.size_kw, 0) as batt_kw, coalesce(bo.size_kwh, 0) as batt_kwh,
  fo.lcc, fo.initial_capital_costs as capex
from m
join reopt_api.reoptjl_siteinputs s on s.meta_id = m.id
join reopt_api.reoptjl_settings st on st.meta_id = m.id
left join reopt_api.reoptjl_financialinputs fi on fi.meta_id = m.id
left join reopt_api.reoptjl_financialoutputs fo on fo.meta_id = m.id
left join reopt_api.reoptjl_electricloadoutputs lo on lo.meta_id = m.id
left join reopt_api.reoptjl_electrictariffinputs ti on ti.meta_id = m.id
left join reopt_api.reoptjl_electrictariffoutputs tro on tro.meta_id = m.id
left join reopt_api.reoptjl_electricutilityinputs ui on ui.meta_id = m.id
left join reopt_api.reoptjl_electricstorageinputs bi on bi.meta_id = m.id
left join reopt_api.reoptjl_electricstorageoutputs bo on bo.meta_id = m.id
left join reopt_api.reoptjl_generatorinputs gi on gi.meta_id = m.id
left join reopt_api.reoptjl_windinputs wi on wi.meta_id = m.id
left join pvi on pvi.meta_id = m.id
left join pvo on pvo.meta_id = m.id
left join other on other.meta_id = m.id
left join lateral (
  select sum(v) / n as load_kwh, max(v) as load_peak_kw,
         sum(v) filter (where hr between 10 and 15) / nullif(sum(v), 0) as midday_share,
         sum(v) filter (where hr between 17 and 21) / nullif(sum(v), 0) as evening_share,
         sum(v) filter (where doy between 152 and 273) / nullif(sum(v), 0) as summer_share
  from (select v, coalesce(st.time_steps_per_hour, 1) as n,
               ((i - 1) / coalesce(st.time_steps_per_hour, 1)) % 24 as hr,
               (i - 1) / (24 * coalesce(st.time_steps_per_hour, 1)) + 1 as doy
        from unnest(lo.load_series_kw) with ordinality u(v, i)) q
  group by n
) h on true
left join lateral (
  select avg(v) as rate_avg, max(v) as rate_max, min(v) as rate_min,
         avg(v) filter (where hr between 10 and 15) as rate_midday, avg(v) filter (where hr between 17 and 21) as rate_evening
  from (select v, ((i - 1) / coalesce(st.time_steps_per_hour, 1)) % 24 as hr
        from unnest(tro.energy_rate_average_series) with ordinality u(v, i)) q
) r on true

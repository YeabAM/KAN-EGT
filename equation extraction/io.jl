using TOML
using MAT
using Random
using Lux
using ComponentArrays
using OrdinaryDiffEq
using JSON
using Dates
using Printf

#----------------------------------------------------------
# CONFIGURATION
#----------------------------------------------------------

function load_config(config_path::String)::Dict
    if !isfile(config_path)
        error("Config file not found: $config_path")
    end
    return TOML.parsefile(config_path)
end

function checkpoint_path(config::Dict)::String
    return joinpath(config["paths"]["checkpoint_dir"], config["paths"]["model_name"] * ".mat")
end

function ensure_output_dir(config::Dict)::String
    dir = config["paths"]["output_dir"]
    mkpath(dir)
    return dir
end

#----------------------------------------------------------
# MODEL LOADING
#----------------------------------------------------------

function load_kan_model(config::Dict, KDense, rbf, tanh_fast)::Dict
    path = checkpoint_path(config)

    if !isfile(path)
        error("Checkpoint file not found: $path")
    end

    println("Loading model from: $path")

    mat_data = matread(path)
    size_kan = mat_data["size_KAN"]
    p_list_  = mat_data["p_list"]

    num_layers  = Int(size_kan[1])
    layer_width = Int(size_kan[2])
    grid_size   = Int(size_kan[3])
    p = p_list_[end, :, 1]

    println("  Architecture: $layer_width hidden nodes, grid_size=$grid_size")

    kan_chain = Lux.Chain(
        KDense(2, layer_width, grid_size; use_base_act=true, basis_func=rbf, normalizer=tanh_fast),
        KDense(layer_width, 2, grid_size; use_base_act=true, basis_func=rbf, normalizer=tanh_fast),
    )

    rng = Random.default_rng()
    pM, stM = Lux.setup(rng, kan_chain)
    pM_axis = getaxes(ComponentArray(pM))
    pM_     = ComponentArray(p, pM_axis)
    pM_new  = [pM_.layer_1, pM_.layer_2]

    return Dict(
        "params"       => pM_,
        "layer_params" => pM_new,
        "chain"        => kan_chain,
        "states"       => stM,
        "layer_width"  => layer_width,
        "grid_size"    => grid_size
    )
end

#----------------------------------------------------------
# DATA GENERATION
# u0_override: optional keyword to use a different IC than config
#----------------------------------------------------------

function generate_data(config::Dict; u0_override=nothing)::Tuple{Matrix{Float64}, Vector{Float64}}
    system = config["data"]["system"]
    if system == "lotka_volterra"
        return generate_lotka_volterra(config; u0_override=u0_override)
    elseif system == "gompertz"
        return generate_gompertz(config; u0_override=u0_override)
    elseif system == "logistic"
        return generate_logistic(config; u0_override=u0_override)
    else
        error("Unknown system: $system. Supported: lotka_volterra, gompertz, logistic")
    end
end

function generate_lotka_volterra(config::Dict; u0_override=nothing)::Tuple{Matrix{Float64}, Vector{Float64}}
    params = config["data"]["system_params"]
    α, β, γ, δ = params[1], params[2], params[3], params[4]

    function lotka!(du, u, p, t)
        du[1] = α * u[1] - β * u[2] * u[1]
        du[2] = γ * u[1] * u[2] - δ * u[2]
    end

    u0       = u0_override !== nothing ? Float64.(u0_override) : Float64.(config["data"]["initial_conditions"])
    tspan    = (config["data"]["tspan_start"], config["data"]["tspan_end"])
    timestep = config["data"]["timestep"]

    prob = ODEProblem(lotka!, u0, tspan)
    sol  = solve(prob, Tsit5(); abstol=1e-12, reltol=1e-12, saveat=timestep)

    println("  Generated lotka_volterra data from u0=$u0: $(size(Array(sol), 2)) time points")
    return Array(sol), sol.t
end

function generate_gompertz(config::Dict; u0_override=nothing)::Tuple{Matrix{Float64}, Vector{Float64}}
    p = config["data"]["system_params"]
    rS, rR, K, aSS, aSR, aRR, aRS, ts = p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8]

    function gompertz!(du, u, p, t)
        du[1] = rS * u[1] * log(K / (aSS*u[1] + aSR*u[2]))
        du[2] = rR * u[2] * log(K / (aRS*u[1] + aRR*u[2]))
    end

    u0       = u0_override !== nothing ? Float64.(u0_override) : Float64.(config["data"]["initial_conditions"])
    tspan    = (config["data"]["tspan_start"], config["data"]["tspan_end"])
    timestep = config["data"]["timestep"]

    prob = ODEProblem(gompertz!, u0, tspan)
    sol  = solve(prob, Tsit5(); abstol=1e-12, reltol=1e-12, saveat=timestep)

    println("  Generated gompertz data from u0=$u0: $(size(Array(sol), 2)) time points")
    return Array(sol), sol.t
end

function generate_logistic(config::Dict; u0_override=nothing)::Tuple{Matrix{Float64}, Vector{Float64}}
    p = config["data"]["system_params"]
    rS, rR, K, aSS, aSR, aRR, aRS, ts = p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8]

    function logistic!(du, u, p, t)
        du[1] = rS * u[1] * (1 - (aSS * u[1] + aSR * u[2]))
        du[2] = rR * u[2] * (1 - (aRS * u[1] + aRR * u[2]))
    end

    u0       = u0_override !== nothing ? Float64.(u0_override) : Float64.(config["data"]["initial_conditions"])
    tspan    = (config["data"]["tspan_start"], config["data"]["tspan_end"])
    timestep = config["data"]["timestep"]

    prob = ODEProblem(logistic!, u0, tspan)
    sol  = solve(prob, Tsit5(); abstol=1e-12, reltol=1e-12, saveat=timestep)

    println("  Generated logistic data from u0=$u0: $(size(Array(sol), 2)) time points")
    return Array(sol), sol.t
end

#----------------------------------------------------------
# OUTPUT WRITING
#----------------------------------------------------------

function write_json_output(equations::Dict, importance::Dict, config::Dict)
    if !config["output"]["save_json"]
        return nothing
    end

    output_dir = ensure_output_dir(config)
    filename   = joinpath(output_dir, "extracted_equations.json")

    checkpoint_dir = config["paths"]["checkpoint_dir"]
    arch_match = match(r"g(\d+)w(\d+)s(\d+)", checkpoint_dir)
    if arch_match !== nothing
        grid_size   = parse(Int, arch_match.captures[1])
        layer_width = parse(Int, arch_match.captures[2])
        seed        = parse(Int, arch_match.captures[3])
    else
        grid_size = layer_width = seed = -1
        @warn "Could not parse architecture from checkpoint_dir: $checkpoint_dir"
    end

    output = Dict(
        "system_id" => config["paths"]["model_name"],
        "variables" => ["x", "y"],
        "equations" => Dict(
            "dx_dt" => equations["final_dx"],
            "dy_dt" => equations["final_dy"]
        ),
        "architecture" => Dict(
            "layer_width" => layer_width,
            "grid_size"   => grid_size,
            "seed"        => seed
        ),
        "extraction_config" => Dict(
            "variance_threshold" => get(get(config, "extraction", Dict()), "variance_threshold", 0.85),
            "sr_populations"     => config["symbolic_regression"]["populations"]
        ),
        "node_info" => Dict(
            "dx_contributors" => importance["dx_contributors"],
            "dy_contributors" => importance["dy_contributors"]
        ),
        "timestamp" => Dates.format(now(), "yyyy-mm-ddTHH:MM:SS")
    )

    open(filename, "w") do f
        JSON.print(f, output, 2)
    end

    println("JSON output saved to: $filename")
    return filename
end

function write_intermediate_output(equations::Dict, importance::Dict, config::Dict)
    if !config["output"]["save_intermediate"]
        return nothing
    end

    output_dir = ensure_output_dir(config)
    filename   = joinpath(output_dir, "extraction_details.txt")

    function write_frontier(io, frontier::Vector{Tuple{Int,Float64,Float64,String}}, label::String)
        println(io, "  Pareto frontier — $label ($(length(frontier)) candidates):")
        println(io, "  " * "-"^56)
        @printf(io, "  %-6s %-12s %-14s %s\n", "Rank", "Complexity", "Loss", "Equation")
        println(io, "  " * "-"^56)
        for (idx, cplx, loss, eq) in frontier
            @printf(io, "  %-6d %-12.1f %-14.8f %s\n", idx, cplx, loss, eq)
        end
        println(io, "")
    end

    open(filename, "w") do io
        println(io, "SYMBOLIC EXTRACTION RESULTS")
        println(io, "="^60)
        println(io, "Model: $(config["paths"]["model_name"])")
        println(io, "Timestamp: $(Dates.format(now(), "yyyy-mm-ddTHH:MM:SS"))")
        println(io, "")

        println(io, "NODE IMPORTANCE (Variance %)")
        println(io, "-"^40)
        println(io, "dx/dt contributors: $(importance["dx_contributors"])")
        for node in importance["dx_contributors"]
            pct = importance["dx_importance"][node]
            println(io, "  Node $node: $(round(pct, digits=2))%")
        end
        println(io, "")
        println(io, "dy/dt contributors: $(importance["dy_contributors"])")
        for node in importance["dy_contributors"]
            pct = importance["dy_importance"][node]
            println(io, "  Node $node: $(round(pct, digits=2))%")
        end
        println(io, "")

        println(io, "HIDDEN NODE EXPRESSIONS")
        println(io, "-"^40)
        if isempty(equations["hidden"])
            println(io, "  (skipped — skip_intermediate_sr = true)")
        else
            for node in sort(collect(keys(equations["hidden"])))
                println(io, "h$node = $(equations["hidden"][node])")
            end
        end
        println(io, "")

        println(io, "LAYER 2 EXPRESSIONS")
        println(io, "-"^40)
        println(io, "For dx/dt:")
        for node in importance["dx_contributors"]
            expr = get(equations["layer2_dx"], node, "N/A (skipped)")
            println(io, "  ψ_$node(h$node) = $expr")
        end
        println(io, "For dy/dt:")
        for node in importance["dy_contributors"]
            expr = get(equations["layer2_dy"], node, "N/A (skipped)")
            println(io, "  ψ_$node(h$node) = $expr")
        end
        println(io, "")

        println(io, "="^60)
        println(io, "FINAL EQUATIONS")
        println(io, "="^60)
        println(io, "dx/dt = $(equations["final_dx"])")
        println(io, "dy/dt = $(equations["final_dy"])")
        println(io, "")

        frontier_dx = get(equations, "frontier_final_dx", nothing)
        if frontier_dx !== nothing
            write_frontier(io, frontier_dx, "dx/dt = f(x,y)")
        end

        frontier_dy = get(equations, "frontier_final_dy", nothing)
        if frontier_dy !== nothing
            write_frontier(io, frontier_dy, "dy/dt = f(x,y)")
        end

        println(io, "="^60)
    end

    println("Intermediate output saved to: $filename")
    return filename
end

function write_outputs(equations::Dict, importance::Dict, config::Dict)
    write_json_output(equations, importance, config)
    write_intermediate_output(equations, importance, config)
end
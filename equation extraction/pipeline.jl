# Main orchestration and entry point

using Dates

# Include modules
include("io.jl")
include("analysis.jl")
include("visualizer.jl")

# Include KAN dependencies
include("../src/KolmogorovArnold.jl")
using .KolmogorovArnold
import .KolmogorovArnold: KDense, rbf, tanh_fast

# Globals required by Activation_getter.jl
stM = nothing
X   = nothing

include("../Activation_getter.jl")

#----------------------------------------------------------
# MAIN PIPELINE
#----------------------------------------------------------

function run_extraction(config_path::String)::Dict
    global stM, X

    println("="^60)
    println("SYMBOLIC EQUATION EXTRACTION PIPELINE")
    println("="^60)

    # 1. Load config
    println("\n[1/6] Loading configuration...")
    config = load_config(config_path)
    println("  System: $(config["data"]["system"])")
    println("  Model: $(config["paths"]["model_name"])")

    # 2. Load model
    println("\n[2/6] Loading trained KAN model...")
    model = load_kan_model(config, KDense, rbf, tanh_fast)

    # 3. Generate reference data (used for bounds and visualization)
    println("\n[3/6] Generating reference data...")
    X_data, t = generate_data(config)

    # 4. Extract activations
    println("\n[4/6] Extracting activations...")

    use_multi_ic = get(get(config, "extraction", Dict()), "use_multi_ic", false)
    use_grid     = get(get(config, "extraction", Dict()), "use_grid_sampling", false)

    if use_multi_ic
        # Multi-IC mode: concatenate activations across all ICs.
        # Breaks collinearity between xS·xR and xS² that occurs on single trajectory.
        ic_list = config["extraction"]["multi_ic_list"]
        println("  Mode: multi-IC concatenation ($(length(ic_list)) ICs)")

        X_parts       = Matrix{Float64}[]
        act_sec_parts = Matrix{Float64}[]
        hid_parts     = Matrix{Float64}[]

        for (i, ic) in enumerate(ic_list)
            println("  IC$i: $ic")
            X_ic, _ = generate_data(config; u0_override=ic)
            stM = model["states"]
            X   = X_ic
            _, _, asec, hid, _, _ = activation_getter(
                model["params"], model["layer_params"],
                model["chain"],  model["grid_size"]
            )
            push!(X_parts,       X_ic)
            push!(act_sec_parts, asec)
            push!(hid_parts,     hid)
        end

        X_sr       = hcat(X_parts...)
        act_sec_sr = hcat(act_sec_parts...)
        hid_sr     = hcat(hid_parts...)
        println("  Combined SR input: $(size(X_sr, 2)) points across $(length(ic_list)) ICs")

    elseif use_grid
        # Grid mode: evaluate KAN at uniform grid over visited state space.
        res      = get(get(config, "extraction", Dict()), "grid_resolution", 20)
        x1_min, x1_max = minimum(X_data[1, :]), maximum(X_data[1, :])
        x2_min, x2_max = minimum(X_data[2, :]), maximum(X_data[2, :])
        x1_grid  = range(x1_min, x1_max, length=res)
        x2_grid  = range(x2_min, x2_max, length=res)
        grid_pts = [(x1, x2) for x1 in x1_grid, x2 in x2_grid]
        X_sr     = hcat([[pt[1], pt[2]] for pt in vec(grid_pts)]...)
        println("  Mode: grid sampling ($(res)x$(res) = $(size(X_sr, 2)) points)")
        println("  x1 range: [$(round(x1_min, digits=3)), $(round(x1_max, digits=3))]")
        println("  x2 range: [$(round(x2_min, digits=3)), $(round(x2_max, digits=3))]")
        stM = model["states"]
        X   = X_sr
        _, _, act_sec_sr, hid_sr, _, _ = activation_getter(
            model["params"], model["layer_params"],
            model["chain"],  model["grid_size"]
        )

    else
        # Trajectory mode: default single IC behavior
        X_sr = X_data
        println("  Mode: trajectory ($(size(X_sr, 2)) points from single IC)")
        stM = model["states"]
        X   = X_sr
        _, _, act_sec_sr, hid_sr, _, _ = activation_getter(
            model["params"], model["layer_params"],
            model["chain"],  model["grid_size"]
        )
    end

    println("  activations_second: $(size(act_sec_sr))")
    println("  hidden_acts:        $(size(hid_sr))")

    # 5. Run analysis
    println("\n[5/6] Running symbolic analysis...")
    importance, equations = run_analysis(X_sr, hid_sr, act_sec_sr, config)

    # Optional visualization — always uses reference trajectory, not SR input
    if config["visualization"]["enabled"]
        _, _, asec_vis, hid_vis, _, _ = begin
            stM = model["states"]
            X   = X_data
            activation_getter(model["params"], model["layer_params"],
                              model["chain"],  model["grid_size"])
        end
        run_visualization(X_data, asec_vis, hid_vis, config)
    end

    # 6. Write outputs
    println("\n[6/6] Writing outputs...")
    write_outputs(equations, importance, config)

    println("\n" * "="^60)
    println("EXTRACTION COMPLETE")
    println("="^60)
    println("Final equations:")
    println("  dx/dt = $(equations["final_dx"])")
    println("  dy/dt = $(equations["final_dy"])")
    println("="^60)

    return Dict(
        "config"     => config,
        "importance" => importance,
        "equations"  => equations
    )
end

#----------------------------------------------------------
# ENTRY POINT
#----------------------------------------------------------

function main()
    config_path = length(ARGS) > 0 ? ARGS[1] : "config_gompertz.toml"

    if !isfile(config_path)
        error("Config file not found: $config_path\nUsage: julia pipeline_v2.jl [config.toml]")
    end

    return run_extraction(config_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
using Statistics
using Printf
import SymbolicRegression: Options, equation_search, calculate_pareto_frontier, string_tree, compute_complexity

#----------------------------------------------------------
# IMPORTANCE ANALYSIS
#----------------------------------------------------------

function compute_node_importance(activations_second::Matrix{Float64}, config::Dict)::Dict
    layer_width = size(activations_second, 1) ÷ 2

    println("\n" * "="^60)
    println("NODE IMPORTANCE VIA VARIANCE EXPLAINED")
    println("="^60)

    dx_total = sum(activations_second[1:2:end, :], dims=1)
    dy_total = sum(activations_second[2:2:end, :], dims=1)

    var_dx_total = var(vec(dx_total))
    var_dy_total = var(vec(dy_total))

    importance_dx = Dict{Int, Float64}()
    importance_dy = Dict{Int, Float64}()

    println("\nVariance Explained for dx/dt:")
    println("Node | Variance | % of Total")
    println("-----|----------|------------")
    for i in 1:layer_width
        var_node = var(activations_second[2*i-1, :])
        pct = 100 * var_node / var_dx_total
        importance_dx[i] = pct
        @printf("  %d  | %.4f   | %.2f%%\n", i, var_node, pct)
    end

    println("\nVariance Explained for dy/dt:")
    println("Node | Variance | % of Total")
    println("-----|----------|------------")
    for i in 1:layer_width
        var_node = var(activations_second[2*i, :])
        pct = 100 * var_node / var_dy_total
        importance_dy[i] = pct
        @printf("  %d  | %.4f   | %.2f%%\n", i, var_node, pct)
    end

    println("\n" * "="^60)
    println("NODE SELECTION (all nodes — variance decomposition unreliable for correlated nodes)")
    println("="^60)

    dx_contributors = collect(1:layer_width)
    dy_contributors = collect(1:layer_width)
    important_nodes = collect(1:layer_width)

    println("  → dx/dt contributors: $dx_contributors")
    println("  → dy/dt contributors: $dy_contributors")

    return Dict(
        "dx_importance"   => importance_dx,
        "dy_importance"   => importance_dy,
        "dx_contributors" => dx_contributors,
        "dy_contributors" => dy_contributors,
        "important_nodes" => important_nodes
    )
end

#----------------------------------------------------------
# SR HELPERS
#----------------------------------------------------------

function create_sr_options(config::Dict; final::Bool=false)::Options
    op_map    = Dict("+" => +, "-" => -, "*" => *, "/" => /)
    ops       = [op_map[op] for op in config["symbolic_regression"]["binary_operators"]]
    pops      = config["symbolic_regression"]["populations"]
    verb      = config["symbolic_regression"]["verbosity"]
    unary_map = Dict("log" => log, "exp" => exp, "sqrt" => sqrt)
    unary_cfg = get(config["symbolic_regression"], "unary_operators", String[])
    unary_ops = [unary_map[op] for op in unary_cfg]
    println("  SR options: populations=$pops, verbosity=$verb, final=$final")
    return Options(
        binary_operators = ops,
        unary_operators  = unary_ops,
        populations      = pops,
        verbosity        = verb,
    )
end

function select_pareto_knee(dom, opts)::Int
    n = length(dom)
    if n == 1
        return 1
    end

    complexities = Float64[compute_complexity(d, opts) for d in dom]
    losses       = Float64[d.loss                      for d in dom]

    c_min, c_max = minimum(complexities), maximum(complexities)
    l_min, l_max = minimum(losses),       maximum(losses)
    c_range = c_max - c_min
    l_range = l_max - l_min

    c_norm = c_range > 0 ? (complexities .- c_min) ./ c_range : zeros(n)
    l_norm = l_range > 0 ? (losses       .- l_min) ./ l_range : zeros(n)

    dx = c_norm[end] - c_norm[1]
    dy = l_norm[end] - l_norm[1]
    line_len = sqrt(dx^2 + dy^2)

    if line_len < 1e-10
        return 1
    end

    distances = Float64[
        abs(dx * (l_norm[i] - l_norm[1]) - dy * (c_norm[i] - c_norm[1])) / line_len
        for i in 1:n
    ]

    best_idx = argmax(distances)
    println("  Pareto knee at index $best_idx / $n  " *
            "(complexity=$(complexities[best_idx]), loss=$(round(losses[best_idx], digits=6)))")
    return best_idx
end

function run_sr(
    X_input::AbstractMatrix,
    y_output::AbstractMatrix,
    config::Dict;
    final::Bool=false,
    weights::Union{Vector{Float64}, Nothing}=nothing
)::Tuple{String, Vector{Tuple{Int,Float64,Float64,String}}}

    opts = create_sr_options(config; final=final)
    hof  = if weights !== nothing
        equation_search(X_input, y_output; weights=weights, options=opts)
    else
        equation_search(X_input, y_output; options=opts)
    end
    dom = calculate_pareto_frontier(hof)

    if isempty(dom)
        error("Symbolic regression returned empty Pareto frontier")
    end

    best_idx    = select_pareto_knee(dom, opts)
    selected_eq = string_tree(dom[best_idx].tree, opts)

    frontier_full = [
        (i, Float64(compute_complexity(d, opts)), Float64(d.loss), string_tree(d.tree, opts))
        for (i, d) in enumerate(dom)
    ]

    return selected_eq, frontier_full
end

#----------------------------------------------------------
# HIDDEN NODE SR
#----------------------------------------------------------

function sr_hidden_nodes(X::Matrix{Float64}, hidden_acts::Matrix{Float64}, importance::Dict, config::Dict)::Dict{Int, String}
    println("\n" * "="^60)
    println("SYMBOLIC REGRESSION - HIDDEN NODES h_i = f(x, y)")
    println("="^60)

    symbolic_hidden = Dict{Int, String}()
    X_both = X[1:2, :]

    for node in importance["important_nodes"]
        println("\n--- Node $node ---")
        dx_pct = round(importance["dx_importance"][node], digits=2)
        dy_pct = round(importance["dy_importance"][node], digits=2)
        println("  Variance contribution: dx/dt=$(dx_pct)%, dy/dt=$(dy_pct)%")

        h_output = hidden_acts[node, :]'
        selected_eq, frontier = run_sr(X_both, h_output, config)

        println("  Pareto frontier:")
        for (idx, cplx, loss, eq) in frontier[1:min(5, length(frontier))]
            @printf("    [%d] complexity=%.0f  loss=%.6f  %s\n", idx, cplx, loss, eq)
        end

        symbolic_hidden[node] = selected_eq
        println("  → SELECTED: h$node ≈ $selected_eq")
    end

    return symbolic_hidden
end

#----------------------------------------------------------
# LAYER 2 SR
#----------------------------------------------------------

function sr_layer2(hidden_acts::Matrix{Float64}, activations_second::Matrix{Float64}, importance::Dict, config::Dict)::Tuple{Dict{Int, String}, Dict{Int, String}}
    println("\n" * "="^60)
    println("SYMBOLIC REGRESSION - LAYER 2")
    println("="^60)

    symbolic_dx = Dict{Int, String}()
    symbolic_dy = Dict{Int, String}()

    println("\n--- Layer 2 for dx/dt ---")
    for node in importance["dx_contributors"]
        pct = round(importance["dx_importance"][node], digits=2)
        println("  ψ_$node(h$node) → dx/dt ($(pct)% variance):")
        h_input   = hidden_acts[node, :]'
        dx_output = activations_second[2*node-1, :]'
        selected_eq, frontier = run_sr(h_input, dx_output, config)
        println("    Pareto frontier:")
        for (idx, cplx, loss, eq) in frontier[1:min(5, length(frontier))]
            @printf("      [%d] complexity=%.0f  loss=%.6f  %s\n", idx, cplx, loss, eq)
        end
        symbolic_dx[node] = selected_eq
        println("    → SELECTED: $selected_eq")
    end

    println("\n--- Layer 2 for dy/dt ---")
    for node in importance["dy_contributors"]
        pct = round(importance["dy_importance"][node], digits=2)
        println("  ψ_$node(h$node) → dy/dt ($(pct)% variance):")
        h_input   = hidden_acts[node, :]'
        dy_output = activations_second[2*node, :]'
        selected_eq, frontier = run_sr(h_input, dy_output, config)
        println("    Pareto frontier:")
        for (idx, cplx, loss, eq) in frontier[1:min(5, length(frontier))]
            @printf("      [%d] complexity=%.0f  loss=%.6f  %s\n", idx, cplx, loss, eq)
        end
        symbolic_dy[node] = selected_eq
        println("    → SELECTED: $selected_eq")
    end

    return symbolic_dx, symbolic_dy
end

#----------------------------------------------------------
# FINAL SR + DIAGNOSTIC SAVE
#----------------------------------------------------------

function compose_and_simplify(
    X::Matrix{Float64},
    activations_second::Matrix{Float64},
    importance::Dict,
    config::Dict
)::Tuple{String, String, Vector{Tuple{Int,Float64,Float64,String}}, Vector{Tuple{Int,Float64,Float64,String}}}

    println("\n" * "="^60)
    println("COMPOSING EQUATIONS & FINAL SIMPLIFICATION")
    println("="^60)

    n_samples = size(X, 2)

    println("\n=== Computing dx/dt by composition ===")
    dx_composed = zeros(n_samples)
    for node in importance["dx_contributors"]
        dx_composed .+= activations_second[2*node-1, :]
        pct = round(importance["dx_importance"][node], digits=2)
        println("  Node $node contribution: $(pct)%")
    end

    println("\n=== Computing dy/dt by composition ===")
    dy_composed = zeros(n_samples)
    for node in importance["dy_contributors"]
        dy_composed .+= activations_second[2*node, :]
        pct = round(importance["dy_importance"][node], digits=2)
        println("  Node $node contribution: $(pct)%")
    end

    # Save composed signals + state variables for diagnostic analysis
    output_dir = get(get(config, "paths", Dict()), "output_dir", "outputs/")
    mkpath(output_dir)
    diag_path = joinpath(output_dir, "composed_signals.csv")
    open(diag_path, "w") do io
        println(io, "N1,N2,dx_composed,dy_composed")
        for i in 1:n_samples
            @printf(io, "%.8f,%.8f,%.8f,%.8f\n",
                X[1,i], X[2,i], dx_composed[i], dy_composed[i])
        end
    end
    println("  Composed signals saved to: $diag_path")

    X_both = X[1:2, :]

    # w_dx = abs.(dx_composed) ./ maximum(abs.(dx_composed))
    # w_dy = abs.(dy_composed) ./ maximum(abs.(dy_composed))

    weight_power = get(get(config, "symbolic_regression", Dict()), "weight_power", 1.0)
    w_dx = (abs.(dx_composed) ./ maximum(abs.(dx_composed))) .^ weight_power
    w_dy = (abs.(dy_composed) ./ maximum(abs.(dy_composed))) .^ weight_power

    println("\n=== Final SR: dx/dt = f(x, y) ===")
    final_dx, frontier_dx = run_sr(X_both, dx_composed', config; final=true, weights=w_dx)
    println("Pareto frontier for dx/dt:")
    for (idx, cplx, loss, eq) in frontier_dx[1:min(8, length(frontier_dx))]
        @printf("  [%d] complexity=%.0f  loss=%.6f  %s\n", idx, cplx, loss, eq)
    end

    println("\n=== Final SR: dy/dt = f(x, y) ===")
    final_dy, frontier_dy = run_sr(X_both, dy_composed', config; final=true, weights=w_dy)
    println("Pareto frontier for dy/dt:")
    for (idx, cplx, loss, eq) in frontier_dy[1:min(8, length(frontier_dy))]
        @printf("  [%d] complexity=%.0f  loss=%.6f  %s\n", idx, cplx, loss, eq)
    end

    println("\n" * "="^60)
    println("FINAL DISCOVERED EQUATIONS")
    println("="^60)
    println("dx/dt ≈ $final_dx")
    println("dy/dt ≈ $final_dy")
    println("="^60)

    return final_dx, final_dy, frontier_dx, frontier_dy
end

#----------------------------------------------------------
# MAIN
#----------------------------------------------------------

function run_analysis(X::Matrix{Float64}, hidden_acts::Matrix{Float64}, activations_second::Matrix{Float64}, config::Dict)::Tuple{Dict, Dict}
    importance = compute_node_importance(activations_second, config)

    skip_intermediate = get(get(config, "extraction", Dict()), "skip_intermediate_sr", false)

    symbolic_hidden = Dict{Int, String}()
    symbolic_dx     = Dict{Int, String}()
    symbolic_dy     = Dict{Int, String}()

    if !skip_intermediate
        symbolic_hidden = sr_hidden_nodes(X, hidden_acts, importance, config)
        symbolic_dx, symbolic_dy = sr_layer2(hidden_acts, activations_second, importance, config)
    else
        println("\n  Skipping intermediate SR (skip_intermediate_sr = true)")
    end

    final_dx, final_dy, frontier_final_dx, frontier_final_dy = compose_and_simplify(X, activations_second, importance, config)

    equations = Dict(
        "hidden"            => symbolic_hidden,
        "layer2_dx"         => symbolic_dx,
        "layer2_dy"         => symbolic_dy,
        "final_dx"          => final_dx,
        "final_dy"          => final_dy,
        "frontier_final_dx" => frontier_final_dx,
        "frontier_final_dy" => frontier_final_dy,
    )

    return importance, equations
end
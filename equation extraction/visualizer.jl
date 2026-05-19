# Optional visualization of activations (controlled by config)

using Plots

#----------------------------------------------------------
# LAYER 1 VISUALIZATION
#----------------------------------------------------------

function plot_layer1_activations(X::Matrix{Float64}, activations_x::Matrix{Float64}, activations_y::Matrix{Float64}, output_dir::String)::Vector{String}
    plot_dir = joinpath(output_dir, "activation_plots")
    mkpath(plot_dir)

    println("\n=== Layer 1: Input → Hidden Nodes ===")

    layer_width = size(activations_x, 2)
    saved_files = String[]

    for i in 1:layer_width
        max_x = maximum(abs.(activations_x[:, i]))
        max_y = maximum(abs.(activations_y[:, i]))

        println("  Node $i: max |φ_x| = $(round(max_x, digits=4)), max |φ_y| = $(round(max_y, digits=4))")

        if max_x > 0.01 || max_y > 0.01
            p = plot(title="Hidden Node $i", xlabel="Input value", ylabel="Activation", legend=:best, size=(600, 400))

            if max_x > 0.01
                plot!(X[1, :], activations_x[:, i], label="φ_x$i(x)", lw=2, alpha=0.7, marker=:circle, ms=2)
            end
            if max_y > 0.01
                plot!(X[2, :], activations_y[:, i], label="φ_y$i(y)", lw=2, alpha=0.7, marker=:circle, ms=2)
            end

            filename = joinpath(plot_dir, "layer1_node_$i.png")
            savefig(p, filename)
            push!(saved_files, filename)
            println("    → Saved: layer1_node_$i.png")
        end
    end

    return saved_files
end

#----------------------------------------------------------
# LAYER 2 VISUALIZATION
#----------------------------------------------------------

function plot_layer2_contributions(hidden_acts::Matrix{Float64}, activations_second::Matrix{Float64}, output_dir::String)::Vector{String}
    plot_dir = joinpath(output_dir, "activation_plots")
    mkpath(plot_dir)

    layer_width = size(hidden_acts, 1)
    saved_files = String[]

    # dx/dt
    println("\n=== Layer 2: Hidden → dx/dt ===")
    p_dx = plot(title="Contributions to dx/dt", xlabel="Hidden node value", ylabel="Activation", legend=:outertopright, size=(800, 500))

    for i in 1:layer_width
        max_contrib = maximum(abs.(activations_second[2*i-1, :]))
        if max_contrib > 0.01
            plot!(hidden_acts[i, :], activations_second[2*i-1, :], label="ψ_$i(h$i)", lw=2, alpha=0.7, marker=:circle, ms=2)
            println("  Node $i → dx/dt: max = $(round(max_contrib, digits=4))")
        end
    end

    filename_dx = joinpath(plot_dir, "layer2_dx_contributions.png")
    savefig(p_dx, filename_dx)
    push!(saved_files, filename_dx)
    println("  → Saved: layer2_dx_contributions.png")

    # dy/dt
    println("\n=== Layer 2: Hidden → dy/dt ===")
    p_dy = plot(title="Contributions to dy/dt", xlabel="Hidden node value", ylabel="Activation", legend=:outertopright, size=(800, 500))

    for i in 1:layer_width
        max_contrib = maximum(abs.(activations_second[2*i, :]))
        if max_contrib > 0.01
            plot!(hidden_acts[i, :], activations_second[2*i, :], label="ψ_$i(h$i)", lw=2, alpha=0.7, marker=:circle, ms=2)
            println("  Node $i → dy/dt: max = $(round(max_contrib, digits=4))")
        end
    end

    filename_dy = joinpath(plot_dir, "layer2_dy_contributions.png")
    savefig(p_dy, filename_dy)
    push!(saved_files, filename_dy)
    println("  → Saved: layer2_dy_contributions.png")

    return saved_files
end

#----------------------------------------------------------
# MAIN VISUALIZATION FUNCTION
#----------------------------------------------------------

function run_visualization(X::Matrix{Float64}, activations_x::Matrix{Float64}, activations_y::Matrix{Float64}, hidden_acts::Matrix{Float64}, activations_second::Matrix{Float64}, config::Dict)::Vector{String}

    if !config["visualization"]["enabled"]
        println("\nVisualization disabled in config, skipping plots.")
        return String[]
    end

    println("\n" * "="^60)
    println("GENERATING VISUALIZATIONS")
    println("="^60)

    output_dir = config["paths"]["output_dir"]

    all_files = String[]
    append!(all_files, plot_layer1_activations(X, activations_x, activations_y, output_dir))
    append!(all_files, plot_layer2_contributions(hidden_acts, activations_second, output_dir))

    println("\nAll plots saved to: $(joinpath(output_dir, "activation_plots/"))")

    return all_files
end
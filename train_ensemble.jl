#=
Ensemble Training Script for KAN-ODEs
Minimal wrapper around original training code - just loops through configurations.
=#

using Random, Lux, LinearAlgebra
using NNlib, ConcreteStructs, WeightInitializers, ChainRulesCore
using ComponentArrays
using OrdinaryDiffEq, Plots, DiffEqFlux
using Flux: Adam, mae, update!
using Flux
using Optimisers
using MAT
using ProgressBars
using Zygote: gradient as Zgrad
using Statistics: mean
using JSON
using CSV
using DataFrames
using Dates

# ============== SETUP ==============
const DIR = @__DIR__
cd(DIR)

# Load KAN package
include("src/KolmogorovArnold.jl")
using .KolmogorovArnold
import .KolmogorovArnold: rbf, tanh_fast, KDense

# ============== LOAD CONFIG ==============
config_file = length(ARGS) > 0 ? ARGS[1] : "ensemble_config.json"
config = JSON.parsefile(config_file)

# Setup paths
ensemble_dir = joinpath(DIR, config["paths"]["base_dir"], config["paths"]["ensemble_subdir"])
mkpath(ensemble_dir)
csv_path = joinpath(ensemble_dir, "ensemble_summary.csv")

# ============== DYNAMICAL SYSTEM (from original) ==============
function lotka!(du, u, p, t)
    α, β, γ, δ = p
    du[1] = α * u[1] - β * u[2] * u[1]
    du[2] = γ * u[1] * u[2] - δ * u[2]
end

# ============== DATA GENERATION (once, from original) ==============
data_cfg = config["data_generation"]
timestep = data_cfg["timestep"]
tspan = Tuple(data_cfg["tspan_full"])
tspan_train = Tuple(data_cfg["tspan_train"])
u0 = [1, 1]  # Hardcoded like original to ensure correct type
p_ = Float32[1.5, 1, 1, 3]  # Hardcoded like original

prob = ODEProblem(lotka!, u0, tspan, p_)
solution = solve(prob, Tsit5(), abstol=1e-12, reltol=1e-12, saveat=timestep)
end_index = Int64(floor(length(solution.t) * tspan_train[2] / tspan[2]))
t = solution.t
t_train = t[1:end_index]
X = Array(solution)
Xn = deepcopy(X)

println("Data generated: $(length(t)) points, $(end_index) for training")

# ============== BUILD MODEL LIST ==============
model_configs = []
short_name = config["system_short"]
for stratum in config["strata"]
    for seed in stratum["seeds"]
        push!(model_configs, Dict(
            "stratum_name" => stratum["name"],
            "grid_size" => stratum["grid_size"],
            "layer_width" => stratum["layer_width"],
            "learning_rate" => stratum["learning_rate"],
            "seed" => seed,
            "model_name" => "$(short_name)_g$(stratum["grid_size"])w$(stratum["layer_width"])s$(seed)"
        ))
    end
end

println("Prepared $(length(model_configs)) model configurations")

# ============== TRAINING SETTINGS ==============
train_cfg = config["training"]
N_iter = train_cfg["max_epochs"]
n_plot_save = train_cfg["plot_save_interval"]
early_stop_enabled = train_cfg["early_stopping"]["enabled"]
patience = train_cfg["early_stopping"]["patience"]
min_delta = train_cfg["early_stopping"]["min_delta"]

basis_func = rbf
normalizer = tanh_fast

# ============== CSV LOGGING ==============
function update_csv(results, csv_path)
    columns = [
        "model_name", "stratum", "grid_size", "layer_width", "seed",
        "learning_rate", "final_epoch", "mse_train_final", "mse_test_final",
        "mse_train_best", "mse_test_best", "status", "timestamp"
    ]

    if isfile(csv_path)
        df = CSV.read(csv_path, DataFrame, stringtype=String)
        push!(df, [results[c] for c in columns], promote=true)
    else
        df = DataFrame([c => [results[c]] for c in columns])
    end
    CSV.write(csv_path, df)
end

# ============== MAIN TRAINING LOOP ==============
println("\n" * "="^60)
println("STARTING ENSEMBLE TRAINING")
println("="^60)

successful = 0
failed = 0

for (model_idx, mc) in enumerate(model_configs)

    println("\n[$model_idx/$(length(model_configs))] Training: $(mc["model_name"])")
    println("  Architecture: grid=$(mc["grid_size"]), width=$(mc["layer_width"]), seed=$(mc["seed"])")

    # Create model directory
    model_dir = joinpath(ensemble_dir, mc["model_name"])
    mkpath(model_dir)

    try
        # ============== KAN SETUP (from original) ==============
        global rng = Random.default_rng()
        Random.seed!(rng, mc["seed"])

        global layer_width = mc["layer_width"]
        global grid_size = mc["grid_size"]
        global learn_rate = mc["learning_rate"]

        global kan1 = Lux.Chain(
            KDense(2, layer_width, grid_size; use_base_act=true, basis_func, normalizer),
            KDense(layer_width, 2, grid_size; use_base_act=true, basis_func, normalizer),
        )

        global pM, stM = Lux.setup(rng, kan1)
        global pM_axis = getaxes(ComponentArray(pM))

        # Initialize parameters (from original)
        pM_data = getdata(ComponentArray(pM))
        global p = ComponentArray(deepcopy(pM_data) ./ 1e5, pM_axis)

        # ============== NEURAL ODE (from original) ==============
        global train_node = NeuralODE(kan1, tspan_train, Tsit5(), saveat=t_train)
        global train_node_test = NeuralODE(kan1, tspan, Tsit5(), saveat=t)

        function predict(p)
            Array(train_node(u0, p, stM)[1])
        end

        function predict_test(p)
            Array(train_node_test(u0, p, stM)[1])
        end

        # ============== LOSS FUNCTIONS (from original) ==============
        function reg_loss(p, act_reg=1.0, entropy_reg=1.0)
            l1_temp = abs.(p)
            activation_loss = sum(l1_temp)
            entropy_temp = l1_temp / activation_loss
            entropy_loss = -sum(entropy_temp .* log.(entropy_temp))
            total_reg_loss = activation_loss * act_reg + entropy_loss * entropy_reg
            return total_reg_loss
        end

        function loss(p)
            loss_temp = mean(abs2, Xn[:, 1:end_index] .- predict(p))
            loss_temp += reg_loss(p, learn_rate, 0)
            return loss_temp
        end

        function loss_train(p)
            mean(abs2, Xn[:, 1:end_index] .- predict(ComponentArray(p, pM_axis)))
        end

        function loss_test(p)
            mean(abs2, Xn .- predict_test(ComponentArray(p, pM_axis)))
        end

        # ============== TRAINING (from original) ==============
        global opt = Flux.AdamW(learn_rate)
        global opt_state = Optimisers.setup(opt, p)

        global l = Float64[]
        global l_test = Float64[]
        global p_list = []

        global best_loss = Inf
        global epochs_since_improve = 0
        global final_epoch = 0

        iters = tqdm(1:N_iter)
        for i in iters
            # Compute gradient (from original)
            grad = Zgrad(loss, p)[1]

            # Update parameters
            global opt_state, p = Optimisers.update(opt_state, p, grad)

            if !(p isa ComponentArray)
                global p = ComponentArray(p, pM_axis)
            end

            # Record losses
            loss_curr = deepcopy(loss_train(p))
            loss_curr_test = deepcopy(loss_test(p))
            append!(l, [loss_curr])
            append!(l_test, [loss_curr_test])
            append!(p_list, [deepcopy(p)])

            set_description(iters, string("Loss:", loss_curr))
            global final_epoch = i

            # Periodic save
            if i % n_plot_save == 0
                # Loss plot
                plt = Plots.plot(l, yaxis=:log, label="Train", dpi=150)
                plot!(l_test, yaxis=:log, label="Test")
                xlabel!("Epoch")
                ylabel!("MSE Loss")
                title!("$(mc["model_name"]) Training")
                savefig(plt, joinpath(model_dir, "loss_curve.png"))
            end

            # Early stopping
            if early_stop_enabled
                if loss_curr_test < best_loss - min_delta
                    global best_loss = loss_curr_test
                    global epochs_since_improve = 0
                else
                    global epochs_since_improve += 1
                end

                if epochs_since_improve >= patience
                    println("\n[STOP] Early stopping at epoch $i")
                    break
                end
            end
        end

        # ============== SAVE RESULTS ==============
        # Convert p_list for MAT file
        p_list_ = zeros(length(p_list), length(p_list[1]), 1)
        for j = 1:length(p_list)
            p_list_[j, :, 1] = p_list[j]
        end

        # Generate predictions
        pred_sol = train_node_test(u0, p, stM)[1]

        # Save MAT file
        num_layers = 2  # Fixed for this architecture
        matopen(joinpath(model_dir, "model_results.mat"), "w") do file
            write(file, "p_list", p_list_)
            write(file, "p_final", getdata(p))
            write(file, "loss", l)
            write(file, "loss_test", l_test)
            write(file, "kan_pred_t", pred_sol.t)
            write(file, "kan_pred_u1", reduce(hcat, pred_sol.u)'[:, 1])
            write(file, "kan_pred_u2", reduce(hcat, pred_sol.u)'[:, 2])
            write(file, "size_KAN", [num_layers, layer_width, grid_size])
            write(file, "grid_size", grid_size)
            write(file, "layer_width", layer_width)
            write(file, "seed", mc["seed"])
            write(file, "final_epoch", final_epoch)
            write(file, "mse_train_final", l[end])
            write(file, "mse_test_final", l_test[end])
        end

        # Save final plots
        plt_loss = Plots.plot(l, yaxis=:log, label="Train", dpi=150)
        plot!(plt_loss, l_test, yaxis=:log, label="Test")
        xlabel!(plt_loss, "Epoch")
        ylabel!(plt_loss, "MSE Loss")
        title!(plt_loss, "$(mc["model_name"]) Training")
        savefig(plt_loss, joinpath(model_dir, "loss_curve.png"))

        # Trajectory plot
        true_sol = solve(ODEProblem(lotka!, u0, tspan, p_), Tsit5(), abstol=1e-12, reltol=1e-12, saveat=timestep)
        plt_traj = scatter(true_sol, alpha=0.6, label=["x (true)" "y (true)"], dpi=150)
        plot!(plt_traj, pred_sol, linewidth=2, label=["x (KAN)" "y (KAN)"])
        vline!(plt_traj, [tspan_train[2]], color=:black, linestyle=:dash, label="Train/Test split")
        xlabel!(plt_traj, "Time")
        ylabel!(plt_traj, "Population")
        title!(plt_traj, "$(mc["model_name"]) Fit")
        savefig(plt_traj, joinpath(model_dir, "trajectory_fit.png"))

        # Update CSV
        results = Dict(
            "model_name" => mc["model_name"],
            "stratum" => mc["stratum_name"],
            "grid_size" => mc["grid_size"],
            "layer_width" => mc["layer_width"],
            "seed" => mc["seed"],
            "learning_rate" => mc["learning_rate"],
            "final_epoch" => final_epoch,
            "mse_train_final" => l[end],
            "mse_test_final" => l_test[end],
            "mse_train_best" => minimum(l),
            "mse_test_best" => minimum(l_test),
            "status" => "success",
            "timestamp" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
        )
        update_csv(results, csv_path)

        global successful += 1
        println("[OK] Completed: $(mc["model_name"])")
        println("  Final MSE - Train: $(round(l[end], sigdigits=4)), Test: $(round(l_test[end], sigdigits=4))")

    catch e
        global failed += 1
        error_msg = sprint(showerror, e)
        println("[FAILED] $(mc["model_name"]): $(first(error_msg, 200))")

        # Log failure
        results = Dict(
            "model_name" => mc["model_name"],
            "stratum" => mc["stratum_name"],
            "grid_size" => mc["grid_size"],
            "layer_width" => mc["layer_width"],
            "seed" => mc["seed"],
            "learning_rate" => mc["learning_rate"],
            "final_epoch" => 0,
            "mse_train_final" => NaN,
            "mse_test_final" => NaN,
            "mse_train_best" => NaN,
            "mse_test_best" => NaN,
            "status" => "failed: $(first(error_msg, 50))",
            "timestamp" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
        )
        update_csv(results, csv_path)
        continue
    end
end

# ============== FINAL SUMMARY ==============
println("\n" * "="^60)
println("ENSEMBLE TRAINING COMPLETE")
println("="^60)
println("Successful: $successful")
println("Failed: $failed")
println("Results: $ensemble_dir")
println("Summary: $csv_path")